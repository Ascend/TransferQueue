# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The TransferQueue Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Contract tests for MooncakeTEPayloadTransfer (codec, protocol, concurrency, and DMA safety)."""

from __future__ import annotations

import asyncio
import ctypes
import gc
import json
import os
import socket
import threading
import time
import weakref
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from transfer_queue.storage.managers import base as mgr_base
from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager
from transfer_queue.storage.payload_transfer import (
    MooncakeTEPayloadTransfer,
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    PayloadTransferFactory,
    RequestHeader,
    TransferError,
    TransferTimeout,
)
from transfer_queue.storage.payload_transfer import buffer_pool as bp
from transfer_queue.storage.payload_transfer.codec import (
    PayloadAssembler,
    prepare_payload_plan,
)
from transfer_queue.storage.payload_transfer.mooncake_te import utils as mc_utils
from transfer_queue.storage.payload_transfer.mooncake_te.signaling import (
    GetReq,
    PutReq,
    WindowReady,
    read_signaling_frame,
    write_signaling_frame,
)
from transfer_queue.utils.affinity_utils import LocalAffinityPlan
from transfer_queue.utils.enum_utils import Role
from transfer_queue.utils.rdma_utils import RdmaDeviceInfo
from transfer_queue.utils.serial_utils import encode_bytes
from transfer_queue.utils.zmq_utils import ZMQServerInfo


@contextmanager
def _reap_test_retained_arenas():
    """Clean up arenas intentionally pinned by fatal-path tests so pytest stays leak-free."""
    with bp._RETAINED_ARENAS_LOCK:
        before = len(bp._RETAINED_ARENAS)
    try:
        yield
    finally:
        with bp._RETAINED_ARENAS_LOCK:
            new_entries = bp._RETAINED_ARENAS[before:]
            del bp._RETAINED_ARENAS[before:]
        for mm, view, _owner in new_entries:
            if view is not None:
                try:
                    view.release()
                except Exception:
                    pass
            try:
                mm.close()
            except Exception:
                pass


class FakeRdmaFabric:
    """In-process simulated RDMA fabric validating registered address bounds for WRITE and READ."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_port = 15000
        self._segments: dict[str, FakeTransferEngine] = {}
        self.ops: list[tuple[str, str, str, int, int]] = []
        self.op_hook: Any = None

    def register_engine(self, local_hostname: str, metadata_server: str, engine: FakeTransferEngine) -> tuple[int, str]:
        with self._lock:
            port = self._next_port
            self._next_port += 1
            host_only = local_hostname
            if (
                metadata_server.upper() == "P2PHANDSHAKE"
                and ":" in local_hostname
                and not local_hostname.startswith("[")
            ):
                h, p = local_hostname.rsplit(":", 1)
                if p.isdigit():
                    host_only = h
            seg = f"{host_only}:{port}"
            self._segments[seg] = engine
            return port, seg

    def execute_op(
        self,
        kind: str,
        initiator: FakeTransferEngine,
        target_seg: str,
        local_ptr: int,
        remote_ptr: int,
        length: int,
    ) -> int:
        if self.op_hook is not None:
            rc = self.op_hook(kind, initiator, target_seg, local_ptr, remote_ptr, length)
            if rc is not None:
                return int(rc)

        with self._lock:
            target = self._segments.get(target_seg)
            if target is None:
                return -1
            if not initiator._contains(local_ptr, length) or not target._contains(remote_ptr, length):
                return -2
            self.ops.append((kind, initiator.segment_name, target_seg, remote_ptr, length))

        if kind == "write":
            ctypes.memmove(remote_ptr, local_ptr, length)
        else:
            ctypes.memmove(local_ptr, remote_ptr, length)
        return 0


class FakeTransferEngine:
    """Strict mock matching ``mooncake.engine.TransferEngine`` WRITE and READ semantics."""

    def __init__(
        self,
        fabric: FakeRdmaFabric,
        *,
        unregister_rc: int = 0,
        topology_json: str | None = None,
    ) -> None:
        self._fabric = fabric
        self._unregister_rc = unregister_rc
        self._topology_json = topology_json
        self._lock = threading.Lock()
        self._rpc_port = 0
        self.segment_name = ""
        self.device_name = ""
        self.protocol = ""
        self.metadata_server = ""
        self.init_force_tcp: str | None = None
        self.register_calls: list[tuple[int, int]] = []
        self.unregister_calls: list[int] = []
        self._regions: dict[int, int] = {}

    def initialize(
        self,
        local_hostname: str,
        metadata_server: str,
        protocol: str,
        device_name: str,
    ) -> int:
        self.metadata_server = metadata_server
        self.protocol = protocol
        self.device_name = device_name
        self.init_force_tcp = os.environ.get("MC_FORCE_TCP")
        self._rpc_port, self.segment_name = self._fabric.register_engine(local_hostname, metadata_server, self)
        return 0

    def get_rpc_port(self) -> int:
        return self._rpc_port

    def get_local_topology(self, device_name: str | None = None) -> str:
        if self._topology_json is not None:
            return self._topology_json
        if self.protocol == "rdma":
            hcas = [d.strip() for d in (device_name or self.device_name or "mlx5_0").split(",") if d.strip()]
            return json.dumps({"cpu:0": [hcas, hcas]})
        return "{}"

    def register_memory(self, buffer_addr: int, capacity: int) -> int:
        with self._lock:
            self._regions[buffer_addr] = capacity
            self.register_calls.append((buffer_addr, capacity))
        return 0

    def unregister_memory(self, buffer_addr: int) -> int:
        with self._lock:
            self.unregister_calls.append(buffer_addr)
            if self._unregister_rc != 0:
                return self._unregister_rc
            self._regions.pop(buffer_addr, None)
        return 0

    def _contains(self, ptr: int, length: int) -> bool:
        with self._lock:
            return any(base <= ptr and ptr + length <= base + cap for base, cap in self._regions.items())

    def transfer_sync_write(self, target_hostname: str, buffer: int, peer_buffer_address: int, length: int) -> int:
        return self._fabric.execute_op("write", self, target_hostname, buffer, peer_buffer_address, length)

    def transfer_sync_read(self, target_hostname: str, buffer: int, peer_buffer_address: int, length: int) -> int:
        return self._fabric.execute_op("read", self, target_hostname, buffer, peer_buffer_address, length)


def _te(
    owner_id: str,
    fabric: FakeRdmaFabric,
    *,
    protocol: str = "tcp",
    local_hostname: str = "127.0.0.1",
    devices: str | None = None,
    buffer_pool_bytes: int = 256 * 1024,
    client_buffer_slot_bytes: int | None = None,
    server_buffer_bytes: int = 64 * 1024,
    inline_threshold_bytes: int = 1024,
    request_timeout_s: float = 10.0,
    confirm_grace_timeout_s: float | None = 1.0,
    max_isolated_windows: int = 8,
    affinity_plan: LocalAffinityPlan | None = None,
    unregister_rc: int = 0,
    topology_json: str | None = None,
) -> MooncakeTEPayloadTransfer:
    return MooncakeTEPayloadTransfer(
        owner_id=owner_id,
        config={
            "protocol": protocol,
            "local_hostname": local_hostname,
            "devices": devices,
            "client_buffer_pool_bytes": buffer_pool_bytes,
            "client_buffer_slot_bytes": client_buffer_slot_bytes,
            "server_buffer_bytes": server_buffer_bytes,
            "inline_threshold_bytes": inline_threshold_bytes,
            "request_timeout_s": request_timeout_s,
            "confirm_grace_timeout_s": confirm_grace_timeout_s,
            "max_isolated_windows": max_isolated_windows,
        },
        affinity_plan=affinity_plan,
        engine_factory=lambda: FakeTransferEngine(fabric, unregister_rc=unregister_rc, topology_json=topology_json),
    )


# =============================================================================
# 1. Streaming Codec
# =============================================================================


def test_codec_roundtrip_strided_packed_and_bounds(monkeypatch):
    """Streaming codec round-trips tensors, nested/packed lists, strided slices, and validates bounds."""
    base = torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64)
    strided = base[1::4]
    assert not strided.is_contiguous()

    # Row-contiguous strided tensors stream directly without calling .contiguous().
    orig_contiguous = torch.Tensor.contiguous

    def _forbid_contiguous(self, *args, **kwargs):
        if self.shape == strided.shape and self.stride() == strided.stride():
            raise AssertionError("strided tensor should stream without calling .contiguous()")
        return orig_contiguous(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "contiguous", _forbid_contiguous)

    backing = torch.arange(40, dtype=torch.float32)
    tlist_rows = [
        backing[4:10],  # non-zero storage_offset, adjacent to next row
        backing[10:18],  # coalesces with backing[4:10]
        torch.arange(12, dtype=torch.float32)[::2],  # non-contiguous row
        torch.empty((0, 4), dtype=torch.float32),  # zero-element row
    ]
    scalar_rows = [torch.tensor(float(i), dtype=torch.float32) for i in range(5)]
    chat_objs = [
        {"turn": i, "messages": [{"role": "user", "content": f"q-{i}"}, {"role": "assistant", "content": "x" * 200}]}
        for i in range(40)
    ]
    mixed_with_tensor = [torch.arange(8, dtype=torch.int64) if i == 0 else {"i": i} for i in range(20)]

    fields = {
        "dense_f32": torch.arange(24, dtype=torch.float32).reshape(4, 6),
        "strided_rows": strided,
        "tensor_list": tlist_rows,
        "scalar_list": scalar_rows,
        "nested": torch.nested.nested_tensor([torch.tensor([1, 2]), torch.tensor([3, 4, 5])], layout=torch.jagged),
        "np_arr": np.arange(12, dtype=np.int32).reshape(3, 4),
        "chat_objs": chat_objs,
        "mixed_with_tensor": mixed_with_tensor,
        "meta_objs": [{"k": "v"}, None, 42],
    }

    plan = prepare_payload_plan(fields)
    try:
        assert any(entry[0] == "tensor_list" for entry in plan.layout["tensor_lists"])
        assert any(entry[0] == "scalar_list" for entry in plan.layout["tensor_lists"])

        # Stream across tiny unaligned chunks (257 B) and one full chunk to stress boundary straddling.
        for chunk_size in (257, max(1, plan.total_bytes)):
            asm = PayloadAssembler(plan.layout, expected_total_bytes=plan.total_bytes)
            scratch = bytearray(chunk_size)
            off = 0
            while off < plan.total_bytes:
                take = min(len(scratch), plan.total_bytes - off)
                with memoryview(scratch)[:take] as mv:
                    plan.write_slice(mv, off, take)
                    asm.consume_slice(mv, off, take)
                    # Overwrite scratch right after consume_slice to prove zero aliasing to staging buffer.
                    mv[:] = b"\x00" * take
                off += take
            out = asm.finish()
            torch.testing.assert_close(out["dense_f32"], fields["dense_f32"])
            torch.testing.assert_close(out["strided_rows"], strided.clone())
            for got_t, exp_t in zip(out["tensor_list"], tlist_rows, strict=True):
                assert got_t.shape == exp_t.shape
                torch.testing.assert_close(got_t, exp_t.contiguous())
            for got_s, exp_s in zip(out["scalar_list"], scalar_rows, strict=True):
                assert got_s.shape == ()
                torch.testing.assert_close(got_s, exp_s)
            assert [t.tolist() for t in out["nested"].unbind()] == [[1, 2], [3, 4, 5]]
            np.testing.assert_array_equal(out["np_arr"], fields["np_arr"])
            assert out["chat_objs"] == chat_objs
            torch.testing.assert_close(out["mixed_with_tensor"][0], mixed_with_tensor[0])
            assert out["mixed_with_tensor"][1:] == mixed_with_tensor[1:]
            assert out["meta_objs"] == fields["meta_objs"]

        with pytest.raises(ValueError, match="total_bytes mismatch"):
            PayloadAssembler(plan.layout, expected_total_bytes=plan.total_bytes - 1)
        bad_asm = PayloadAssembler(plan.layout, expected_total_bytes=plan.total_bytes)
        buf = bytearray(plan.total_bytes)
        with memoryview(buf) as mv:
            with pytest.raises(ValueError, match="out of bounds"):
                bad_asm.consume_slice(mv, -1, 4)
            with pytest.raises(ValueError, match="out of bounds"):
                bad_asm.consume_slice(mv, plan.total_bytes - 4, 8)
            with pytest.raises(ValueError, match="smaller than requested"):
                bad_asm.consume_slice(mv[:4], 0, 8)
    finally:
        plan.close()


# =============================================================================
# 2. Inline Fast Path & Asymmetric Multi-Chunk Streaming
# =============================================================================


@pytest.mark.asyncio
async def test_inline_and_multichunk_put_update_get():
    """Small payloads skip RDMA inline; large payloads reuse one fixed SU window and unregister cleanly."""
    fabric = FakeRdmaFabric()
    stored: dict[int, dict[str, Any]] = {}
    started_cancel = threading.Event()
    release_cancel = threading.Event()

    def handle(h: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        if h.params.get("tag") == "cancel-me":
            started_cancel.set()
            release_cancel.wait(timeout=2.0)
            return PayloadReply(meta={"tag": "cancel-me"})
        if "tag" in h.params:
            return PayloadReply(meta={"tag": h.params["tag"]})
        idx = h.params["global_indexes"][0]
        if h.operation in (Operation.PUT, Operation.UPDATE) and data is not None:
            stored[idx] = data
            return PayloadReply(meta={"op": h.operation.value})
        return PayloadReply(meta={"ok": True}, payload=stored[idx])

    # Asymmetric windows: SU window = 64 KiB, Client slot = 16 KiB, inline threshold = 8 KiB.
    srv = _te(
        "srv-stream", fabric, buffer_pool_bytes=64 * 1024, server_buffer_bytes=64 * 1024, inline_threshold_bytes=8192
    )
    cli = _te(
        "cli-stream",
        fabric,
        buffer_pool_bytes=64 * 1024,
        client_buffer_slot_bytes=16 * 1024,
        inline_threshold_bytes=8192,
    )
    cli.start_client()
    srv_engine: FakeTransferEngine | None = None
    cli_engine: FakeTransferEngine | None = None
    try:
        peer = srv.listen(handle=handle, address="127.0.0.1")
        assert srv._server is not None
        srv_engine = srv.engine  # type: ignore[assignment]
        cli_engine = cli.engine  # type: ignore[assignment]
        fixed_addr = srv._server.window_address

        # 1. Small payload takes the inline 1-RTT path without invoking RDMA.
        small = {"x": torch.tensor([1, 2, 3, 4], dtype=torch.int64), "label": ["ok"]}
        rep = await cli.request(peer, RequestHeader(Operation.PUT, {"global_indexes": [0]}), send=small)
        assert rep.meta == {"op": "PUT"}
        got_small = await cli.request(
            peer, RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["x", "label"]})
        )
        assert got_small.payload is not None
        torch.testing.assert_close(got_small.payload["x"], small["x"])
        assert got_small.payload["label"] == ["ok"]
        assert fabric.ops == []

        # 2. Cancelling an in-flight inline PUT evicts the connection so the next request never reads a stale reply.
        t1 = asyncio.create_task(
            cli.request(
                peer,
                RequestHeader(Operation.PUT, {"tag": "cancel-me"}),
                send={"x": torch.tensor([1, 2], dtype=torch.int64)},
            )
        )
        assert await asyncio.to_thread(started_cancel.wait, 2.0)
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        release_cancel.set()
        await asyncio.sleep(0.05)

        rep_next = await cli.request(
            peer,
            RequestHeader(Operation.PUT, {"tag": "after-cancel"}),
            send={"x": torch.tensor([3, 4], dtype=torch.int64)},
        )
        assert rep_next.meta == {"tag": "after-cancel"}

        # 3. 192 KiB payload -> 3 SU windows x 4 client slices = 12 RDMA WRITEs targeting the same fixed SU window.
        tensor = torch.arange(48 * 1024, dtype=torch.float32)
        rep_put = await cli.request(peer, RequestHeader(Operation.PUT, {"global_indexes": [7]}), send={"x": tensor})
        assert rep_put.meta == {"op": "PUT"}
        write_ops = [op for op in fabric.ops if op[0] == "write"]
        assert len(write_ops) >= 12
        assert all(fixed_addr <= op[3] < fixed_addr + 64 * 1024 for op in write_ops)

        got = await cli.request(peer, RequestHeader(Operation.GET, {"global_indexes": [7], "fields": ["x"]}))
        assert got.payload is not None
        torch.testing.assert_close(got.payload["x"], tensor)

        updated = tensor + 1.0
        rep_upd = await cli.request(peer, RequestHeader(Operation.UPDATE, {"global_indexes": [7]}), send={"x": updated})
        assert rep_upd.meta == {"op": "UPDATE"}
        got_upd = await cli.request(peer, RequestHeader(Operation.GET, {"global_indexes": [7], "fields": ["x"]}))
        assert got_upd.payload is not None
        torch.testing.assert_close(got_upd.payload["x"], updated)

        assert cli.buffer_pool is not None and cli.buffer_pool.active_slots == 0
        assert srv._server.isolated_window_count == 0
    finally:
        release_cancel.set()
        cli.shutdown()
        srv.shutdown()

    assert srv_engine is not None and len(srv_engine.unregister_calls) == 1
    assert cli_engine is not None and len(cli_engine.unregister_calls) == 1


# =============================================================================
# 3. Config, Protocol Probing, Host Resolution & Factory Wiring
# =============================================================================


def test_mooncake_te_defaults_match_yaml():
    defaults = mc_utils.MooncakeTESettings.from_config(owner_id="defaults")
    config = OmegaConf.load(Path(__file__).resolve().parents[1] / "transfer_queue" / "config.yaml")
    te_config = config.backend.SimpleStorage.payload_transfer.mooncake_te
    assert mc_utils.MooncakeTESettings.from_config(owner_id="defaults", config=te_config) == defaults
    assert defaults.client_buffer_pool_bytes == 512 * 1024 * 1024
    assert defaults.client_buffer_slot_bytes is None
    assert defaults.client_slot_bytes == defaults.server_buffer_bytes == 32 * 1024 * 1024
    assert defaults.inline_threshold_bytes == 160 * 1024


@pytest.mark.parametrize(
    ("pool_mib", "window_mib", "slot_mib", "expected_mib"),
    [(128, 32, None, 32), (512, 64, None, 64), (8, 32, None, 8), (512, 32, 16, 16)],
)
def test_client_slot_size(pool_mib, window_mib, slot_mib, expected_mib):
    cfg = mc_utils.MooncakeTESettings.from_config(
        owner_id="slot-size",
        config={
            "client_buffer_pool_bytes": pool_mib << 20,
            "server_buffer_bytes": window_mib << 20,
            "client_buffer_slot_bytes": None if slot_mib is None else slot_mib << 20,
        },
    )
    assert cfg.client_slot_bytes == expected_mib << 20


def test_config_and_host_resolution(tmp_path, monkeypatch):
    """Verify nested config parsing, memlock hint, and Linux-guarded IPv6-to-RoCE IPv4 lookup."""
    nested_cfg = {
        "payload_transfer": {
            "backend": "mooncake_te",
            "mooncake_te": {
                "protocol": "rdma",
                "devices": ["mlx5_1:1", "mlx5_2:1"],
                "client_buffer_pool_bytes": 128 * 1024,
                "server_buffer_bytes": 32 * 1024,
                "max_isolated_windows": 4,
            },
        }
    }
    cfg = mc_utils.MooncakeTESettings.from_config(
        owner_id="nested-check", config=mc_utils.extract_mooncake_te_config(nested_cfg)
    )
    assert cfg.protocol == "rdma"
    assert cfg.devices == "mlx5_1,mlx5_2"
    assert cfg.server_buffer_bytes == 32 * 1024
    assert cfg.max_isolated_windows == 4
    assert cfg.client_buffer_slot_bytes is None
    assert cfg.client_slot_bytes == 32 * 1024

    with pytest.raises(ValueError, match="client_buffer_slot_bytes"):
        mc_utils.MooncakeTESettings.from_config(owner_id="bad-slot-zero", config={"client_buffer_slot_bytes": 0})
    with pytest.raises(ValueError, match="client_buffer_slot_bytes"):
        mc_utils.MooncakeTESettings.from_config(
            owner_id="bad-slot-gt-pool",
            config={"client_buffer_pool_bytes": 64 * 1024, "client_buffer_slot_bytes": 128 * 1024},
        )
    with pytest.raises(ValueError, match="server_buffer_bytes"):
        mc_utils.MooncakeTESettings.from_config(
            owner_id="bad-slot-gt-server",
            config={
                "client_buffer_pool_bytes": 512 * 1024 * 1024,
                "client_buffer_slot_bytes": 128 * 1024 * 1024,
                "server_buffer_bytes": 64 * 1024 * 1024,
            },
        )
    assert (
        mc_utils.extract_mooncake_te_config({"payload_transfer": {"backend": "mooncake_te", "protocol": "tcp"}}) == {}
    )

    monkeypatch.setattr(mc_utils.resource, "getrlimit", lambda _r: (64 * 1024, 64 * 1024))
    hint = mc_utils._memlock_hint(64 * 1024 * 1024)
    assert "RLIMIT_MEMLOCK" in hint and "ulimit -l unlimited" in hint

    # Linux-guarded RoCE IPv4 lookup for IPv6-only management hosts.
    net_dir = tmp_path / "mlx5_0" / "device" / "net" / "eth1"
    net_dir.mkdir(parents=True)
    (net_dir / "operstate").write_text("up\n", encoding="utf-8")
    (net_dir / "carrier").write_text("1\n", encoding="utf-8")

    monkeypatch.setattr(mc_utils.sys, "platform", "darwin")
    assert mc_utils._get_rdma_device_ipv4("mlx5_0:1", sys_ib_root=tmp_path) is None

    monkeypatch.setattr(mc_utils.sys, "platform", "linux")
    fake_addrs = {"eth1": [SimpleNamespace(family=socket.AF_INET, address="10.0.0.7")]}
    monkeypatch.setattr(mc_utils.psutil, "net_if_addrs", lambda: fake_addrs)
    assert mc_utils._get_rdma_device_ipv4("mlx5_0:1", sys_ib_root=tmp_path) == "10.0.0.7"
    monkeypatch.setattr(mc_utils, "_get_rdma_device_ipv4", lambda dev: "10.0.0.9" if "mlx5_0" in dev else None)
    assert (
        mc_utils.resolve_endpoint_host(
            explicit_host=None, default_host="2001:db8::1", protocol="rdma", device_name="mlx5_0"
        )
        == "10.0.0.9"
    )


@pytest.mark.asyncio
async def test_manager_diagnostics_and_init_rollback(monkeypatch):
    """Manager surfaces MooncakeTE diagnostics and rolls back ZMQ state when client creation fails."""
    fabric = FakeRdmaFabric()
    srv = _te("srv-diag", fabric, buffer_pool_bytes=64 * 1024, server_buffer_bytes=32 * 1024)
    try:
        peer = srv.listen(handle=lambda _h, _d: PayloadReply(meta={"ok": True}))
        mgr = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
        mgr.storage_unit_infos = {"su-diag": ZMQServerInfo(Role.STORAGE, "su-diag", "127.0.0.1", {"put_get_socket": 1})}
        mgr._payload_peers = {"su-diag": peer}
        mgr.payload_transfer = srv
        desc = mgr._describe_storage_unit("su-diag")
        assert "mooncake_te=" in desc and peer.address["segment"] in desc and "protocol=tcp" in desc

        mgr._probe_storage_unit = AsyncMock(
            return_value={"requests_arrived": 1, "arrivals_by_op": {}, "active_keys": 0, "process_rss_bytes": 0}
        )
        assert "mooncake_sig=up" in await mgr._diagnose_storage_unit("su-diag")
    finally:
        srv.shutdown()

    # AsyncSimpleStorageManager.__init__ rolls back ZMQ pools, notify thread, and context if create_client fails.
    ctrl = ZMQServerInfo(role=Role.CONTROLLER, id="ctrl-rb", ip="127.0.0.1", ports={"handshake_socket": 1})
    su = ZMQServerInfo(role=Role.STORAGE, id="su-rb", ip="127.0.0.1", ports={"put_get_socket": 2})
    closed_mgrs: list[AsyncSimpleStorageManager] = []
    orig_close = AsyncSimpleStorageManager.close

    def _track_close(self):
        closed_mgrs.append(self)
        return orig_close(self)

    monkeypatch.setattr(mgr_base.StorageManager, "_connect_to_controller", lambda self: None)
    monkeypatch.setattr(AsyncSimpleStorageManager, "close", _track_close)
    with (
        patch.object(PayloadTransferFactory, "create_client", side_effect=RuntimeError("boom-client-init")),
        pytest.raises(RuntimeError, match="boom-client-init"),
    ):
        AsyncSimpleStorageManager(ctrl, OmegaConf.create({"zmq_info": {"su-rb": su}}, flags={"allow_objects": True}))
    assert len(closed_mgrs) == 1
    assert not closed_mgrs[0]._notify_thread.is_alive()
    assert closed_mgrs[0].zmq_context.closed


@pytest.mark.asyncio
async def test_protocol_resolution_and_topology_verification(monkeypatch):
    """Strict RDMA fails fast on missing host/engine HCAs or MC_FORCE_TCP; TCP forces MC_FORCE_TCP during init."""
    fabric = FakeRdmaFabric()
    monkeypatch.delenv("MC_FORCE_TCP", raising=False)
    monkeypatch.delenv("MC_FORCE_HCA", raising=False)

    # 1. No host HCAs: 'rdma' raises; 'auto' degrades to 'tcp' with temporary MC_FORCE_TCP=1.
    monkeypatch.setattr(mc_utils, "discover_rdma_devices", lambda **_k: [])
    with pytest.raises(RuntimeError, match="no matching active RDMA devices"):
        _te("srv-no-hca", fabric, protocol="rdma").listen(handle=lambda _h, _d: PayloadReply())

    auto_srv = _te("srv-auto-tcp", fabric, protocol="auto", local_hostname="127.0.0.1:12345")
    try:
        peer = auto_srv.listen(handle=lambda _h, _d: PayloadReply(meta={"ok": True}))
        assert peer.address["protocol"] == "tcp"
        assert auto_srv.engine is not None and auto_srv.engine.init_force_tcp == "1"  # type: ignore[attr-defined]
        assert "MC_FORCE_TCP" not in os.environ
        assert peer.address["segment"] == f"127.0.0.1:{auto_srv.engine.get_rpc_port()}"  # type: ignore[union-attr]

        eager_cli = PayloadTransferFactory.create_client(
            owner_id="mgr-eager",
            config={
                "payload_transfer": {
                    "backend": "mooncake_te",
                    "mooncake_te": {"protocol": "auto", "local_hostname": "127.0.0.1"},
                }
            },
            peers={"u0": peer},
            engine_factory=lambda: FakeTransferEngine(fabric),
        )
        try:
            assert isinstance(eager_cli, MooncakeTEPayloadTransfer)
            assert eager_cli.buffer_pool is not None
            assert eager_cli.engine is not None and eager_cli.engine.protocol == "tcp"  # type: ignore[attr-defined]
        finally:
            eager_cli.shutdown()
    finally:
        auto_srv.shutdown()

    # 2. Host HCAs visible, but TE topology returns 0 HCAs: 'rdma' refuses fallback, 'auto' reports 'tcp'.
    two_hcas = [
        RdmaDeviceInfo("mlx5_0", numa_node=0, rate_gbps=400.0),
        RdmaDeviceInfo("mlx5_1", numa_node=1, rate_gbps=400.0),
    ]
    discover_calls: list[str | None] = []

    def _fake_discover(*, allowed_devices: str | None = None, **_k: Any) -> list[RdmaDeviceInfo]:
        discover_calls.append(allowed_devices)
        if not allowed_devices:
            return two_hcas
        allowed = {tok.strip() for tok in allowed_devices.split(",") if tok.strip()}
        return [d for d in two_hcas if d.name in allowed]

    monkeypatch.setattr(mc_utils, "discover_rdma_devices", _fake_discover)

    with pytest.raises(RuntimeError, match="reported 0 matching HCAs"):
        _te("srv-mismatch-rdma", fabric, protocol="rdma", topology_json="{}").listen(
            handle=lambda _h, _d: PayloadReply()
        )
    auto_mm = _te("srv-mismatch-auto", fabric, protocol="auto", topology_json="{}")
    try:
        assert auto_mm.listen(handle=lambda _h, _d: PayloadReply()).address["protocol"] == "tcp"
    finally:
        auto_mm.shutdown()

    # 3. MC_FORCE_TCP unconditionally blocks strict 'rdma' (even with MC_FORCE_HCA) and routes 'auto' to 'tcp'.
    monkeypatch.setenv("MC_FORCE_TCP", "1")
    monkeypatch.setenv("MC_FORCE_HCA", "1")
    with pytest.raises(RuntimeError, match="MC_FORCE_TCP"):
        _te("srv-force-tcp", fabric, protocol="rdma").listen(handle=lambda _h, _d: PayloadReply())
    auto_ftcp = _te("srv-auto-ftcp", fabric, protocol="auto")
    try:
        assert auto_ftcp.listen(handle=lambda _h, _d: PayloadReply()).address["protocol"] == "tcp"
    finally:
        auto_ftcp.shutdown()
    monkeypatch.delenv("MC_FORCE_TCP", raising=False)
    monkeypatch.delenv("MC_FORCE_HCA", raising=False)

    # 4. Explicit protocol='tcp' on an RDMA host forces MC_FORCE_TCP=1 during initialize() and restores env.
    tcp_on_rdma = _te("srv-explicit-tcp", fabric, protocol="tcp")
    try:
        tcp_peer = tcp_on_rdma.listen(handle=lambda _h, _d: PayloadReply())
        assert tcp_peer.address["protocol"] == "tcp"
        assert tcp_on_rdma.engine is not None and tcp_on_rdma.engine.init_force_tcp == "1"  # type: ignore[attr-defined]
        assert "MC_FORCE_TCP" not in os.environ
    finally:
        tcp_on_rdma.shutdown()

    # 5. Active HCAs: SU honors affinity_plan (including multi-NIC); Client hands all discovered HCAs to TE;
    #    explicit whitelists containing DOWN HCAs filter consistently on both sides in a single sysfs scan.
    discover_calls.clear()
    srv_rdma = _te(
        "srv-rdma",
        fabric,
        protocol="rdma",
        affinity_plan=LocalAffinityPlan(numa_node=1, cpu_set=frozenset({8, 9}), nic_devices=("mlx5_0", "mlx5_1")),
    )
    cli_rdma = _te("cli-rdma", fabric, protocol="auto")
    srv_filtered = _te("srv-filtered", fabric, protocol="rdma", devices="mlx5_down,mlx5_1")
    cli_filtered = _te("cli-filtered", fabric, protocol="rdma", devices="mlx5_down,mlx5_1")
    try:
        peer_ok = srv_rdma.listen(handle=lambda _h, _d: PayloadReply())
        assert peer_ok.address["protocol"] == "rdma"
        assert srv_rdma.engine is not None and srv_rdma.engine.init_force_tcp is None  # type: ignore[attr-defined]
        assert srv_rdma.engine.device_name == "mlx5_0,mlx5_1"  # type: ignore[attr-defined]

        cli_rdma.start_client()
        assert cli_rdma.engine is not None
        assert cli_rdma.engine.protocol == "rdma"  # type: ignore[attr-defined]
        assert cli_rdma.engine.device_name == "mlx5_0,mlx5_1"  # type: ignore[attr-defined]

        srv_filtered.listen(handle=lambda _h, _d: PayloadReply())
        cli_filtered.start_client()
        assert srv_filtered.engine is not None and srv_filtered.engine.device_name == "mlx5_1"  # type: ignore[attr-defined]
        assert cli_filtered.engine is not None and cli_filtered.engine.device_name == "mlx5_1"  # type: ignore[attr-defined]
        assert len(discover_calls) == 4
    finally:
        cli_filtered.shutdown()
        srv_filtered.shutdown()
        cli_rdma.shutdown()
        srv_rdma.shutdown()


def test_factory_validation_and_protocol_consistency(monkeypatch):
    """Factory rejects invalid configs, backend mismatches, mixed SU protocols, and client-vs-SU protocol mismatches."""
    fabric = FakeRdmaFabric()
    monkeypatch.delenv("MC_FORCE_TCP", raising=False)
    monkeypatch.delenv("MC_FORCE_HCA", raising=False)
    monkeypatch.setattr(mc_utils, "discover_rdma_devices", lambda **_k: [])

    with pytest.raises(TypeError, match="mapping or None"):
        MooncakeTEPayloadTransfer(owner_id="bad", config="bad-config")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires 'payload_peers'"):
        PayloadTransferFactory.create_client(
            owner_id="m",
            config={"payload_transfer": {"backend": "mooncake_te"}},
            peers=None,
        )
    with pytest.raises(ValueError, match="conflicts with"):
        PayloadTransferFactory.create_client(
            owner_id="m",
            config={"payload_transfer": {"backend": "mooncake_te"}},
            peers={"u0": PayloadPeerInfo("zmq", None)},
        )

    # Mixed RDMA + TCP storage units fail fast before initializing the client engine.
    rdma_peer = PayloadPeerInfo(
        "mooncake_te", {"host": "127.0.0.1", "port": 10001, "segment": "s0", "protocol": "rdma"}
    )
    tcp_peer = PayloadPeerInfo("mooncake_te", {"host": "127.0.0.1", "port": 10002, "segment": "s1", "protocol": "tcp"})
    with pytest.raises(ValueError, match="Mixed MooncakeTE protocols"):
        PayloadTransferFactory.create_client(
            owner_id="mgr-mixed",
            config={"payload_transfer": {"backend": "mooncake_te", "mooncake_te": {"protocol": "auto"}}},
            peers={"su0": rdma_peer, "su1": tcp_peer},
            engine_factory=lambda: FakeTransferEngine(fabric),
        )

    # Client auto-resolving to TCP against RDMA storage units fails fast and shuts down cleanly.
    created_engines: list[FakeTransferEngine] = []

    def _make_engine() -> FakeTransferEngine:
        eng = FakeTransferEngine(fabric)
        created_engines.append(eng)
        return eng

    with pytest.raises(ValueError, match="MooncakeTE protocol mismatch"):
        PayloadTransferFactory.create_client(
            owner_id="mgr-mismatch",
            config={
                "payload_transfer": {
                    "backend": "mooncake_te",
                    "mooncake_te": {
                        "protocol": "auto",
                        "local_hostname": "127.0.0.1",
                        "client_buffer_pool_bytes": 64 * 1024,
                        "server_buffer_bytes": 32 * 1024,
                    },
                }
            },
            peers={"su0": rdma_peer},
            engine_factory=_make_engine,
        )
    assert len(created_engines) == 1
    assert len(created_engines[0].unregister_calls) == 1


# =============================================================================
# 4. Tight-Pool Concurrency & DMA Memory Safety
# =============================================================================


@pytest.mark.asyncio
async def test_tight_pool_multi_client_multi_su_no_deadlock():
    """Tight single-slot client pools never deadlock on concurrent cross-SU GETs."""
    fabric = FakeRdmaFabric()
    payload = {"x": torch.arange(16 * 1024, dtype=torch.float32)}  # 64 KiB > 32 KiB inline threshold
    su0 = _te(
        "su-t0", fabric, buffer_pool_bytes=64 * 1024, server_buffer_bytes=64 * 1024, inline_threshold_bytes=32 * 1024
    )
    su1 = _te(
        "su-t1", fabric, buffer_pool_bytes=64 * 1024, server_buffer_bytes=64 * 1024, inline_threshold_bytes=32 * 1024
    )
    cli0 = _te(
        "cli-t0",
        fabric,
        buffer_pool_bytes=64 * 1024,
        server_buffer_bytes=64 * 1024,
        inline_threshold_bytes=32 * 1024,
        request_timeout_s=5.0,
    )
    cli1 = _te(
        "cli-t1",
        fabric,
        buffer_pool_bytes=64 * 1024,
        server_buffer_bytes=64 * 1024,
        inline_threshold_bytes=32 * 1024,
        request_timeout_s=5.0,
    )
    cli0.start_client()
    cli1.start_client()
    try:
        p0 = su0.listen(handle=lambda _h, _d: PayloadReply(payload=payload))
        p1 = su1.listen(handle=lambda _h, _d: PayloadReply(payload=payload))

        replies = await asyncio.wait_for(
            asyncio.gather(
                cli0.request(p0, RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["x"]})),
                cli1.request(p1, RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["x"]})),
                cli0.request(p1, RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["x"]})),
                cli1.request(p0, RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["x"]})),
            ),
            timeout=5.0,
        )
        for rep in replies:
            assert rep.payload is not None
            torch.testing.assert_close(rep.payload["x"], payload["x"])
        assert cli0.buffer_pool is not None and cli0.buffer_pool.active_slots == 0
        assert cli1.buffer_pool is not None and cli1.buffer_pool.active_slots == 0
    finally:
        cli0.shutdown()
        cli1.shutdown()
        su0.shutdown()
        su1.shutdown()


@pytest.mark.asyncio
async def test_rdma_failure_isolates_client_and_su_window():
    """Native TE failures isolate the client slot/endpoint; SU pins lost windows and replaces up to cap."""
    with _reap_test_retained_arenas():
        # 1. Client WRITE failure -> Client A isolates slot & enters fatal; SU isolates window #1 & serves Client B.
        fabric = FakeRdmaFabric()
        stored: dict[int, torch.Tensor] = {}

        def handle(h: RequestHeader, d: dict[str, Any] | None) -> PayloadReply:
            idx = h.params["global_indexes"][0]
            if h.operation == Operation.PUT and d is not None:
                stored[idx] = d["x"].clone()
                return PayloadReply(meta={"ok": True})
            return PayloadReply(payload={"x": stored[idx]})

        srv = _te(
            "srv-iso",
            fabric,
            buffer_pool_bytes=64 * 1024,
            server_buffer_bytes=32 * 1024,
            inline_threshold_bytes=0,
            confirm_grace_timeout_s=0.3,
            max_isolated_windows=2,
        )
        cli_a = _te(
            "cli-a", fabric, buffer_pool_bytes=64 * 1024, server_buffer_bytes=32 * 1024, inline_threshold_bytes=0
        )
        cli_b = _te(
            "cli-b", fabric, buffer_pool_bytes=64 * 1024, server_buffer_bytes=32 * 1024, inline_threshold_bytes=0
        )
        cli_a.start_client()
        cli_b.start_client()
        srv_engine: FakeTransferEngine | None = None
        try:
            peer = srv.listen(handle=handle)
            srv_engine = srv.engine  # type: ignore[assignment]
            addr_0 = srv._server.window_address  # type: ignore[union-attr]

            fabric.op_hook = lambda k, *_a: -11 if k == "write" else None
            with pytest.raises(TransferError, match="fatal"):
                await cli_a.request(
                    peer,
                    RequestHeader(Operation.PUT, {"global_indexes": [11]}),
                    send={"x": torch.full((1, 2048), 11.0, dtype=torch.float32)},
                )
            assert cli_a.fatal_error is not None
            assert cli_a.buffer_pool is not None and cli_a.buffer_pool.isolated is True
            # Repeated calls against a fatal client must not retain caller tensors via cached tracebacks.
            tensor_refs: list[weakref.ReferenceType[torch.Tensor]] = []
            for seq in range(5):
                payload_t = torch.full((256, 1024), float(seq), dtype=torch.float32)
                tensor_refs.append(weakref.ref(payload_t))
                with pytest.raises(TransferError, match="fatal"):
                    await cli_a.request(
                        peer,
                        RequestHeader(Operation.PUT, {"global_indexes": [100 + seq]}),
                        send={"x": payload_t},
                    )
                del payload_t
            gc.collect()
            assert sum(ref() is not None for ref in tensor_refs) == 0

            await asyncio.sleep(0.06)
            assert srv.fatal_error is None
            assert srv._server.isolated_window_count == 1  # type: ignore[union-attr]
            addr_1 = srv._server.window_address  # type: ignore[union-attr]
            assert addr_1 != addr_0

            # Client B uses the fresh replacement window without interference.
            fabric.op_hook = None
            await cli_b.request(
                peer,
                RequestHeader(Operation.PUT, {"global_indexes": [22]}),
                send={"x": torch.full((1, 2048), 22.0, dtype=torch.float32)},
            )
            rep_b = await cli_b.request(peer, RequestHeader(Operation.GET, {"global_indexes": [22], "fields": ["x"]}))
            assert rep_b.payload is not None and torch.all(rep_b.payload["x"] == 22.0)
            assert 11 not in stored

            # READ failure also isolates the failing client and replaces the SU window cleanly.
            cli_r = _te(
                "cli-r", fabric, buffer_pool_bytes=64 * 1024, server_buffer_bytes=32 * 1024, inline_threshold_bytes=0
            )
            cli_r.start_client()
            try:
                fabric.op_hook = lambda k, *_a: -12 if k == "read" else None
                with pytest.raises(TransferError, match="fatal"):
                    await cli_r.request(peer, RequestHeader(Operation.GET, {"global_indexes": [22], "fields": ["x"]}))
                assert cli_r.fatal_error is not None
                await asyncio.sleep(0.06)
                assert srv.fatal_error is None
                assert srv._server.isolated_window_count == 2  # type: ignore[union-attr]
                addr_2 = srv._server.window_address  # type: ignore[union-attr]
                assert addr_2 not in (addr_0, addr_1)
            finally:
                fabric.op_hook = None
                cli_r.shutdown()
        finally:
            cli_a.shutdown()
            cli_b.shutdown()
            srv.shutdown()
        # Only the final clean replacement window (addr_2) is unregistered; isolated addr_0/addr_1 stay pinned.
        assert srv_engine is not None and srv_engine.unregister_calls == [addr_2]


@pytest.mark.asyncio
async def test_su_exceeding_max_isolated_windows_enters_sticky_fatal():
    """Exceeding max_isolated_windows keeps isolated windows pinned, drains queue, and serves 1-RTT fatal ErrorResp."""
    with _reap_test_retained_arenas():
        fabric2 = FakeRdmaFabric()
        srv_cap = _te(
            "srv-cap",
            fabric2,
            buffer_pool_bytes=64 * 1024,
            server_buffer_bytes=32 * 1024,
            inline_threshold_bytes=0,
            request_timeout_s=0.08,
            confirm_grace_timeout_s=0.08,
            max_isolated_windows=1,
        )
        cli_queued = _te(
            "cli-queued",
            fabric2,
            buffer_pool_bytes=64 * 1024,
            server_buffer_bytes=32 * 1024,
            inline_threshold_bytes=0,
            request_timeout_s=2.0,
        )
        cli_after = _te(
            "cli-after",
            fabric2,
            buffer_pool_bytes=64 * 1024,
            server_buffer_bytes=32 * 1024,
            inline_threshold_bytes=0,
            request_timeout_s=2.0,
        )
        cli_queued.start_client()
        cli_after.start_client()
        srv_cap_engine: FakeTransferEngine | None = None
        try:
            peer_cap = srv_cap.listen(handle=lambda _h, _d: PayloadReply(meta={"ok": True}))
            srv_cap_engine = srv_cap.engine  # type: ignore[assignment]
            plan = prepare_payload_plan({"x": torch.full((1, 2048), 1.0, dtype=torch.float32)})
            addr_cap = peer_cap.address
            try:
                queued_task: asyncio.Task[PayloadReply] | None = None
                for idx in (11, 12):
                    r, w = await asyncio.open_connection(addr_cap["host"], addr_cap["port"])
                    try:
                        await write_signaling_frame(
                            w,
                            PutReq(
                                operation="PUT",
                                params=encode_bytes({"global_indexes": [idx]}),
                                stream_meta=plan.layout,
                                total_bytes=plan.total_bytes,
                                deadline_s=0.08,
                            ),
                        )
                        ready = await read_signaling_frame(r)
                        assert isinstance(ready, WindowReady)
                        if idx == 12:
                            # Queue a second client's request behind the window-exhausting connection.
                            queued_task = asyncio.create_task(
                                cli_queued.request(
                                    peer_cap,
                                    RequestHeader(Operation.GET, {"global_indexes": [12], "fields": ["x"]}),
                                )
                            )
                            await asyncio.sleep(0.02)
                    finally:
                        w.close()
                        await w.wait_closed()
                    await asyncio.sleep(0.06)
                assert srv_cap.fatal_error is not None
                assert queued_task is not None
                with pytest.raises(TransferError, match="isolated window cap exceeded") as queued_exc:
                    await queued_task
                assert queued_exc.value.transient is False
                assert cli_queued.fatal_error is None

                with pytest.raises(TransferError, match="isolated window cap exceeded") as after_exc:
                    await cli_after.request(
                        peer_cap,
                        RequestHeader(Operation.GET, {"global_indexes": [12], "fields": ["x"]}),
                    )
                assert after_exc.value.transient is False
                assert cli_after.fatal_error is None
            finally:
                plan.close()
        finally:
            cli_queued.shutdown()
            cli_after.shutdown()
            srv_cap.shutdown()
        assert srv_cap_engine is not None and srv_cap_engine.unregister_calls == []


@pytest.mark.asyncio
async def test_get_mid_stream_disconnect_is_transient_but_timeout_is_not():
    """Mid-GET TCP drop before next WindowReady is retryable (transient=True), while timeout stays transient=False."""
    fabric = FakeRdmaFabric()
    big = torch.arange(32 * 1024, dtype=torch.float32)  # 128 KiB -> 4 chunks of 32 KiB
    srv = _te(
        "srv-get-drop", fabric, buffer_pool_bytes=64 * 1024, server_buffer_bytes=32 * 1024, inline_threshold_bytes=0
    )
    cli = _te(
        "cli-get-drop", fabric, buffer_pool_bytes=64 * 1024, server_buffer_bytes=32 * 1024, inline_threshold_bytes=0
    )
    cli.start_client()
    try:
        peer = srv.listen(handle=lambda _h, _d: PayloadReply(meta={"ok": True}, payload={"x": big}))
        assert srv._server is not None

        # 1. Drop TCP right before exposing the 2nd WindowReady (no unconfirmed DMA in flight).
        orig_expose = srv._server._expose_and_wait_ack
        calls = 0

        async def _drop_before_second(conn, lease_id, ready_msg, deadline, confirm_grace_s):
            nonlocal calls
            calls += 1
            if calls == 2:
                srv._server._force_close_conn(conn)  # type: ignore[union-attr]
                return await orig_expose(conn, lease_id, ready_msg, deadline, confirm_grace_s)
            return await orig_expose(conn, lease_id, ready_msg, deadline, confirm_grace_s)

        srv._server._expose_and_wait_ack = _drop_before_second  # type: ignore[method-assign]
        with pytest.raises(TransferError) as exc_info:
            await cli.request(peer, RequestHeader(Operation.GET, {"global_indexes": [1], "fields": ["x"]}))
        assert exc_info.value.transient is True
        assert cli.fatal_error is None

        # Retry succeeds cleanly against the same healthy SU.
        srv._server._expose_and_wait_ack = orig_expose  # type: ignore[method-assign]
        rep = await cli.request(peer, RequestHeader(Operation.GET, {"global_indexes": [1], "fields": ["x"]}))
        assert rep.payload is not None and torch.equal(rep.payload["x"], big)

        # 2. Local timeout waiting for 2nd WindowReady stays transient=False (prevents window-isolation amplification).
        cli_slow = _te(
            "cli-get-slow",
            fabric,
            buffer_pool_bytes=64 * 1024,
            server_buffer_bytes=32 * 1024,
            inline_threshold_bytes=0,
            request_timeout_s=0.12,
        )
        cli_slow.start_client()
        try:

            async def _stall_second(conn, lease_id, ready_msg, deadline, confirm_grace_s):
                if ready_msg.stream_meta is None:
                    await asyncio.sleep(0.25)
                return await orig_expose(conn, lease_id, ready_msg, deadline, confirm_grace_s)

            srv._server._expose_and_wait_ack = _stall_second  # type: ignore[method-assign]
            with pytest.raises(TransferTimeout) as to_exc:
                await cli_slow.request(peer, RequestHeader(Operation.GET, {"global_indexes": [1], "fields": ["x"]}))
            assert to_exc.value.transient is False
        finally:
            srv._server._expose_and_wait_ack = orig_expose  # type: ignore[method-assign]
            cli_slow.shutdown()
    finally:
        cli.shutdown()
        srv.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["inline_timeout", "window_timeout", "window_shutdown"])
async def test_server_slow_client_reply_cleanup(monkeypatch, scenario):
    """A stalled reader must not keep the SU alive or pin a clean window on shutdown."""
    from transfer_queue.storage.payload_transfer.mooncake_te import server as mc_server

    inline = scenario == "inline_timeout"
    shutdown_during_send = scenario == "window_shutdown"
    large = torch.zeros(8 << 20, dtype=torch.uint8)
    small = torch.ones(32, dtype=torch.uint8)
    # The first WindowReady carries metadata. Make it large enough to stall without building many rows.
    meta = {} if inline else {"padding": bytes(1 << 20)}

    def handle(h: RequestHeader, _d: dict[str, Any] | None) -> PayloadReply:
        if h.params["kind"] == "large":
            return PayloadReply(meta=meta, payload={"x": large})
        return PayloadReply(payload={"x": small})

    backpressure_seen = threading.Event()
    stalled_writer: asyncio.StreamWriter | None = None
    orig_cfg_sock = mc_server.configure_tcp_socket

    def _small_buf_configure(writer: asyncio.StreamWriter) -> None:
        orig_cfg_sock(writer)
        writer.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 64 * 1024)
        drain = writer.drain

        async def _observe_drain() -> None:
            nonlocal stalled_writer
            transport = writer.transport
            if transport.get_write_buffer_size() > transport.get_write_buffer_limits()[1]:
                stalled_writer = writer
                backpressure_seen.set()
            await drain()

        monkeypatch.setattr(writer, "drain", _observe_drain)

    monkeypatch.setattr(mc_server, "configure_tcp_socket", _small_buf_configure)
    fabric = FakeRdmaFabric()
    srv = _te(
        "srv-slow-reply",
        fabric,
        inline_threshold_bytes=9 << 20 if inline else 64 << 10,
        confirm_grace_timeout_s=0.1,
    )
    cli_ok = _te("cli-healthy", fabric, request_timeout_s=2.0)
    slow = None
    with _reap_test_retained_arenas():
        try:
            peer = srv.listen(handle=handle)
            engine, initial_pool = srv.engine, srv.buffer_pool
            assert isinstance(engine, FakeTransferEngine) and initial_pool is not None
            assert srv._server is not None
            thread = srv._server._thread
            _, slow = await asyncio.open_connection(peer.address["host"], peer.address["port"])
            slow.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 * 1024)
            slow.transport.pause_reading()
            await write_signaling_frame(
                slow, GetReq(params=encode_bytes({"kind": "large"}), deadline_s=10.0 if shutdown_during_send else 0.25)
            )
            assert await asyncio.to_thread(backpressure_seen.wait, 2.0)

            expected_unregisters = []
            if not shutdown_during_send:
                cli_ok.start_client()
                rep = await cli_ok.request(peer, RequestHeader(Operation.GET, {"kind": "small"}))
                assert rep.payload is not None and torch.equal(rep.payload["x"], small)
                assert stalled_writer is not None and stalled_writer.is_closing()
                assert stalled_writer.transport.get_write_buffer_size() == 0
                expected_unregisters.append(srv._server.window_address)

            # Keep the peer open and paused until the SU has finished shutting down.
            t0 = time.monotonic()
            srv.shutdown()
            assert time.monotonic() - t0 < 1.0
            assert thread is not None and not thread.is_alive()
            assert initial_pool.isolated_slots == (0 if inline else 1)
            assert engine.unregister_calls == expected_unregisters
        finally:
            if slow is not None:
                slow.close()
                await slow.wait_closed()
            cli_ok.shutdown()
            srv.shutdown()
