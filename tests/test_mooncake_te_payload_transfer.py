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
import mmap
import os
import socket
import threading
import time
import weakref
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import cloudpickle
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorStack, TensorDict

from transfer_queue.metadata import BatchMeta, extract_field_schema
from transfer_queue.storage.managers import base as mgr_base
from transfer_queue.storage.managers.simple_storage_manager import (
    AsyncSimpleStorageManager,
    _preallocate_get_fields,
    _ReadMapping,
    _request_group_size,
    _RoutedGetRequest,
)
from transfer_queue.storage.payload_transfer import (
    DirectTensorDestination,
    MooncakeTEPayloadTransfer,
    Operation,
    OutputColumn,
    PayloadPeerInfo,
    PayloadReply,
    PayloadTransferFactory,
    RequestHeader,
    TransferError,
    TransferTimeout,
    WriteBatch,
    WriteShard,
)
from transfer_queue.storage.payload_transfer import buffer_pool as bp
from transfer_queue.storage.payload_transfer.codec import (
    PayloadAssembler,
    PayloadPlan,
    prepare_payload_plan,
    prepare_rdma_shard,
)
from transfer_queue.storage.payload_transfer.mooncake_te import utils as mc_utils
from transfer_queue.storage.payload_transfer.rdma import config as rdma_config
from transfer_queue.storage.payload_transfer.rdma import server as rdma_server
from transfer_queue.storage.payload_transfer.rdma.signaling import (
    GetReq,
    PutReq,
    WindowReady,
    read_signaling_frame,
    write_signaling_frame,
)
from transfer_queue.storage.simple_storage import StorageUnitData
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
    client_buffer_bytes: int | None = None,
    server_buffer_bytes: int = 64 * 1024,
    inline_threshold_bytes: int = 1024,
    request_timeout_s: float = 10.0,
    confirm_grace_timeout_s: float | None = 1.0,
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
            "client_buffer_bytes": client_buffer_bytes,
            "server_buffer_bytes": server_buffer_bytes,
            "inline_threshold_bytes": inline_threshold_bytes,
            "request_timeout_s": request_timeout_s,
            "confirm_grace_timeout_s": confirm_grace_timeout_s,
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
        backing[21:23:2],  # contiguous singleton with stride 2, as in a strided jagged column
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
        with pytest.raises(TypeError, match="writable"):
            plan.write_slice(memoryview(b"1234"), 0, 4)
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


@pytest.mark.parametrize("gather", [True, False], ids=["gather", "scatter"])
def test_codec_copy_error_releases_window(monkeypatch, gather):
    """The staging arena must close even while the caller holds the copy failure's traceback."""

    def fail_copy(*args, **kwargs):
        del args, kwargs  # The injected failure must not retain the staging buffer itself.
        raise RuntimeError("copy failed")

    rows = torch.arange(4)
    positions = (0, 1, 3)
    shard = (
        prepare_rdma_shard(WriteBatch({"x": rows}), list(positions))
        if gather
        else WriteShard.full({"x": list(rows[:3])})
    )
    with closing(prepare_payload_plan(shard.fields, selection=shard)) as plan:
        if gather:
            copy = plan.write_slice
            monkeypatch.setattr(torch, "index_select", fail_copy)
        else:
            dest = DirectTensorDestination(OutputColumn((4,), rows.dtype), positions)
            copy = PayloadAssembler(plan.layout, destinations={"x": dest}).consume_slice
            monkeypatch.setattr(torch, "split_with_sizes_copy", fail_copy)
        with mmap.mmap(-1, plan.total_bytes) as arena, memoryview(arena) as window:
            with pytest.raises(RuntimeError, match="copy failed") as error:
                copy(window, 0, plan.total_bytes)
        assert arena.closed and error.value.__traceback__ is not None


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

    # Asymmetric buffers: SU buffer = 64 KiB, Client buffer = 16 KiB, inline threshold = 8 KiB.
    srv = _te(
        "srv-stream", fabric, buffer_pool_bytes=64 * 1024, server_buffer_bytes=64 * 1024, inline_threshold_bytes=8192
    )
    cli = _te(
        "cli-stream",
        fabric,
        buffer_pool_bytes=64 * 1024,
        client_buffer_bytes=16 * 1024,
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
        loop_thread = threading.get_ident()
        write_slice = PayloadPlan.write_slice

        def check_worker(*args, **kwargs):
            # Gathering inline rows must not block other connections on the signaling loop.
            assert threading.get_ident() != loop_thread
            write_slice(*args, **kwargs)

        with patch.object(PayloadPlan, "write_slice", check_worker):
            for op in (Operation.PUT, Operation.UPDATE):
                rep = await cli.request(peer, RequestHeader(op, {"global_indexes": [0]}), send=WriteShard.full(small))
                assert rep.meta == {"op": op.value}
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
                send=WriteShard.full({"x": torch.tensor([1, 2], dtype=torch.int64)}),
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
            send=WriteShard.full({"x": torch.tensor([3, 4], dtype=torch.int64)}),
        )
        assert rep_next.meta == {"tag": "after-cancel"}

        # 3. 192 KiB payload -> 3 SU windows x 4 client slices = 12 RDMA WRITEs targeting the same fixed SU window.
        tensor = torch.arange(48 * 1024, dtype=torch.float32)
        rep_put = await cli.request(
            peer, RequestHeader(Operation.PUT, {"global_indexes": [7]}), send=WriteShard.full({"x": tensor})
        )
        assert rep_put.meta == {"op": "PUT"}
        write_ops = [op for op in fabric.ops if op[0] == "write"]
        assert len(write_ops) >= 12
        assert all(fixed_addr <= op[3] < fixed_addr + 64 * 1024 for op in write_ops)

        got = await cli.request(peer, RequestHeader(Operation.GET, {"global_indexes": [7], "fields": ["x"]}))
        assert got.payload is not None
        torch.testing.assert_close(got.payload["x"], tensor)

        updated = tensor + 1.0
        rep_upd = await cli.request(
            peer, RequestHeader(Operation.UPDATE, {"global_indexes": [7]}), send=WriteShard.full({"x": updated})
        )
        assert rep_upd.meta == {"op": "UPDATE"}
        got_upd = await cli.request(peer, RequestHeader(Operation.GET, {"global_indexes": [7], "fields": ["x"]}))
        assert got_upd.payload is not None
        torch.testing.assert_close(got_upd.payload["x"], updated)

        assert cli.buffer_pool is not None and cli.buffer_pool.active_slots == 0
        assert srv._server.isolated_buffer_count == 0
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
    assert defaults.client_buffer_bytes is None
    assert defaults.effective_client_buffer_bytes == defaults.server_buffer_bytes == 32 * 1024 * 1024
    assert defaults.inline_threshold_bytes == 160 * 1024


@pytest.mark.parametrize(
    ("pool_mib", "server_mib", "client_mib", "expected_mib"),
    [(128, 32, None, 32), (512, 64, None, 64), (8, 32, None, 8), (512, 32, 16, 16)],
)
def test_client_buffer_size(pool_mib, server_mib, client_mib, expected_mib):
    cfg = mc_utils.MooncakeTESettings.from_config(
        owner_id="buffer-size",
        config={
            "client_buffer_pool_bytes": pool_mib << 20,
            "server_buffer_bytes": server_mib << 20,
            "client_buffer_bytes": None if client_mib is None else client_mib << 20,
        },
    )
    assert cfg.effective_client_buffer_bytes == expected_mib << 20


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
            },
        }
    }
    cfg = mc_utils.MooncakeTESettings.from_config(
        owner_id="nested-check", config=rdma_config.extract_backend_config(nested_cfg, "mooncake_te")
    )
    assert cfg.protocol == "rdma"
    assert cfg.devices == "mlx5_1,mlx5_2"
    assert cfg.server_buffer_bytes == 32 * 1024
    assert cfg.client_buffer_bytes is None
    assert cfg.effective_client_buffer_bytes == 32 * 1024

    with pytest.raises(ValueError, match="client_buffer_bytes"):
        mc_utils.MooncakeTESettings.from_config(owner_id="bad-buf-zero", config={"client_buffer_bytes": 0})
    with pytest.raises(ValueError, match="client_buffer_bytes"):
        mc_utils.MooncakeTESettings.from_config(
            owner_id="bad-buf-gt-pool",
            config={"client_buffer_pool_bytes": 64 * 1024, "client_buffer_bytes": 128 * 1024},
        )
    with pytest.raises(ValueError, match="server_buffer_bytes"):
        mc_utils.MooncakeTESettings.from_config(
            owner_id="bad-buf-gt-server",
            config={
                "client_buffer_pool_bytes": 512 * 1024 * 1024,
                "client_buffer_bytes": 128 * 1024 * 1024,
                "server_buffer_bytes": 64 * 1024 * 1024,
            },
        )
    assert (
        rdma_config.extract_backend_config(
            {"payload_transfer": {"backend": "mooncake_te", "protocol": "tcp"}}, "mooncake_te"
        )
        == {}
    )

    monkeypatch.setattr(rdma_config.resource, "getrlimit", lambda _r: (64 * 1024, 64 * 1024))
    hint = rdma_config.memlock_hint(64 * 1024 * 1024)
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
                    send=WriteShard.full({"x": torch.full((1, 2048), 11.0, dtype=torch.float32)}),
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
                        send=WriteShard.full({"x": payload_t}),
                    )
                del payload_t
            gc.collect()
            assert sum(ref() is not None for ref in tensor_refs) == 0

            await asyncio.sleep(0.06)
            assert srv.fatal_error is None
            assert srv._server.isolated_buffer_count == 1  # type: ignore[union-attr]
            addr_1 = srv._server.window_address  # type: ignore[union-attr]
            assert addr_1 != addr_0

            # Client B uses the fresh replacement window without interference.
            fabric.op_hook = None
            await cli_b.request(
                peer,
                RequestHeader(Operation.PUT, {"global_indexes": [22]}),
                send=WriteShard.full({"x": torch.full((1, 2048), 22.0, dtype=torch.float32)}),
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
                assert srv._server.isolated_buffer_count == 2  # type: ignore[union-attr]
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
async def test_su_exceeding_max_isolated_buffers_enters_sticky_fatal(monkeypatch):
    """Exceeding SERVER_MAX_ISOLATED_BUFFERS keeps buffers pinned, drains queue, and returns 1-RTT fatal ErrorResp."""
    monkeypatch.setattr(rdma_server, "SERVER_MAX_ISOLATED_BUFFERS", 1)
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
                with pytest.raises(TransferError, match="isolated buffer cap exceeded") as queued_exc:
                    await queued_task
                assert queued_exc.value.transient is False
                assert cli_queued.fatal_error is None

                with pytest.raises(TransferError, match="isolated buffer cap exceeded") as after_exc:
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

        async def _drop_before_second(conn, lease_id, ready_msg, meta_version, deadline, confirm_grace_s):
            nonlocal calls
            calls += 1
            if calls == 2:
                srv._server._force_close_conn(conn)  # type: ignore[union-attr]
                return await orig_expose(conn, lease_id, ready_msg, meta_version, deadline, confirm_grace_s)
            return await orig_expose(conn, lease_id, ready_msg, meta_version, deadline, confirm_grace_s)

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

            async def _stall_second(conn, lease_id, ready_msg, meta_version, deadline, confirm_grace_s):
                if ready_msg.stream_meta is None:
                    await asyncio.sleep(0.25)
                return await orig_expose(conn, lease_id, ready_msg, meta_version, deadline, confirm_grace_s)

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
    orig_cfg_sock = rdma_server.configure_tcp_socket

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

    monkeypatch.setattr(rdma_server, "configure_tcp_socket", _small_buf_configure)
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


# =============================================================================
# 6. Direct-Into-Final-Field GET Assembly
# =============================================================================


def test_codec_direct_destinations_coalescing_and_fallback():
    """PayloadAssembler binds 1-D, 2-D strided, and scatter spans in place and falls back cleanly on mismatch."""
    src_strided = [torch.arange(i * 128, (i + 1) * 128, dtype=torch.bfloat16) for i in range(4)]
    src_ragged = [
        torch.arange(10, dtype=torch.int64),
        torch.empty((0,), dtype=torch.int64),
        torch.arange(10, 26, dtype=torch.int64),
    ]
    # Shuffled variable-length rows (with empty rows) exercise _ScatterSpan and split_with_sizes_copy.
    src_scattered = [
        torch.arange(100, 119, dtype=torch.int64),
        torch.empty((0,), dtype=torch.int64),
        torch.arange(200, 207, dtype=torch.int64),
        torch.arange(300, 331, dtype=torch.int64),
    ]
    # >= 2 MiB strided payload exercises the multi-threaded torch.copy_() path on receive.
    src_large = [torch.full((64, 4096), float(i + 1), dtype=torch.float32) for i in range(3)]
    src_bad_shape = [torch.arange(6, dtype=torch.float32), torch.arange(6, 12, dtype=torch.float32)]
    src_bad_dtype = [torch.arange(4, dtype=torch.int32), torch.arange(4, 8, dtype=torch.int32)]
    src_rev = [torch.arange(i * 16, (i + 1) * 16, dtype=torch.int32) for i in range(4)]
    src_oob = [torch.arange(i * 8, (i + 1) * 8, dtype=torch.float32) for i in range(3)]

    plan = prepare_payload_plan(
        {
            "strided": src_strided,
            "ragged": src_ragged,
            "scattered": src_scattered,
            "large_strided": src_large,
            "rev_range": src_rev,
            "bad_shape": src_bad_shape,
            "bad_dtype": src_bad_dtype,
            "oob_range": src_oob,
            "neg_tuple": src_oob,
        }
    )
    try:
        for chunk_size, readonly in ((257, False), (plan.total_bytes, False), (257, True), (plan.total_bytes, True)):
            strided_dest = DirectTensorDestination(OutputColumn((16, 128), torch.bfloat16), range(1, 16, 4))
            strided_backing = strided_dest.column.values.zero_()
            ragged_dest = DirectTensorDestination(OutputColumn((26,), torch.int64, (0, 10, 10, 26)), range(3))
            scatter_dest = DirectTensorDestination(
                OutputColumn((73,), torch.int64, (0, 31, 36, 43, 54, 73, 73)), (4, 5, 2, 0)
            )
            sp = scatter_dest.column.values.fill_(-9).split([31, 5, 7, 11, 19])
            large_dest = DirectTensorDestination(OutputColumn((9, 64, 4096), torch.float32), range(0, 9, 3))
            large_backing = large_dest.column.values.zero_()
            rev_dest = DirectTensorDestination(OutputColumn((4, 16), torch.int32), range(3, -1, -1))
            rev_dest.column.values.zero_()
            wrong_shape = OutputColumn((2, 5), torch.float32)
            wrong_dtype = OutputColumn((2, 4), torch.int64)
            oob_col = OutputColumn((4, 8), torch.float32)
            neg_col = OutputColumn((4, 8), torch.float32)
            wrong_shape.values.fill_(-1)
            wrong_dtype.values.fill_(-1)
            oob_col.values.fill_(-1)
            neg_col.values.fill_(-1)

            asm = PayloadAssembler(
                plan.layout,
                expected_total_bytes=plan.total_bytes,
                destinations={
                    "strided": strided_dest,
                    "ragged": ragged_dest,
                    "scattered": scatter_dest,
                    "large_strided": large_dest,
                    "rev_range": rev_dest,
                    "bad_shape": DirectTensorDestination(wrong_shape, range(2)),
                    "bad_dtype": DirectTensorDestination(wrong_dtype, range(2)),
                    "oob_range": DirectTensorDestination(oob_col, range(0, 6, 2)),
                    "neg_tuple": DirectTensorDestination(neg_col, (-1, 0, 1)),
                },
            )
            scratch = bytearray(chunk_size)
            for off in range(0, plan.total_bytes, chunk_size):
                take = min(chunk_size, plan.total_bytes - off)
                with memoryview(scratch)[:take] as mv:
                    plan.write_slice(mv, off, take)
                    if readonly:
                        with memoryview(bytes(mv)) as ro_mv:
                            asm.consume_slice(ro_mv, off, take)
                    else:
                        asm.consume_slice(mv, off, take)
                    mv[:] = b"\x00" * take
            reply = asm.finish_get({}, plan.total_bytes)
            assert reply.direct_fields == {"strided", "ragged", "scattered", "large_strided", "rev_range"}
            out = reply.payload
            assert out is not None and set(out) == {"bad_shape", "bad_dtype", "oob_range", "neg_tuple"}

            for key, dest, expected in (
                ("strided", strided_dest, src_strided),
                ("ragged", ragged_dest, src_ragged),
                ("scattered", scatter_dest, src_scattered),
                ("large_strided", large_dest, src_large),
                ("rev_range", rev_dest, src_rev),
            ):
                assert key in reply.direct_fields
                for pos, e in zip(dest.positions, expected, strict=True):
                    torch.testing.assert_close(dest.column.row(pos), e)
            assert torch.all(strided_backing[[r for r in range(16) if r not in (1, 5, 9, 13)]] == 0)
            assert torch.all(large_backing[[r for r in range(9) if r not in (0, 3, 6)]] == 0)
            assert torch.all(sp[1] == -9) and torch.all(sp[3] == -9)

            for key, bad_rows, expected in (
                ("bad_shape", wrong_shape.values, src_bad_shape),
                ("bad_dtype", wrong_dtype.values, src_bad_dtype),
                ("oob_range", oob_col.values, src_oob),
                ("neg_tuple", neg_col.values, src_oob),
            ):
                assert isinstance(out[key], list)
                assert all(torch.all(d == -1) for d in bad_rows)
                for g, e in zip(out[key], expected, strict=True):
                    torch.testing.assert_close(g, e)
    finally:
        plan.close()


def test_direct_get_nonpositive_batch_size():
    """Skip preallocation when there are no rows to receive."""
    assert OutputColumn.allocate({"dtype": torch.int64, "per_sample_shapes": []}, 0, 1) is None
    assert OutputColumn.allocate({"dtype": torch.int64, "shape": (4,)}, -1, 1) is None


@pytest.mark.parametrize("shapes", [[(0, 2)] * 3, [(2, 0), (0, 0), (5, 0)]])
def test_direct_get_empty_column(shapes):
    """Zero bytes still complete a field and preserve each row's shape."""
    column = OutputColumn.allocate({"dtype": torch.int64, "per_sample_shapes": shapes}, len(shapes), 1)
    assert column is not None
    rows = [torch.empty(shape, dtype=torch.int64) for shape in shapes]
    plan = prepare_payload_plan({"empty": rows})
    try:
        dest = DirectTensorDestination(column, range(len(rows)))
        asm = PayloadAssembler(plan.layout, destinations={"empty": dest}, expected_total_bytes=0)
        reply = asm.finish_get({}, 0)
        assert reply.direct_fields == {"empty"} and reply.payload == {}
        assert [tuple(t.shape) for t in column.finish().unbind()] == shapes
    finally:
        plan.close()


def test_direct_get_layout_gating():
    """Verify Direct-GET preallocation admits 1-to-1 and regular kv_link layouts while skipping ineligible schemas."""
    n = 8
    fields = ("dense", "scalar", "ragged", "one_d", "promoted_1d", "trailing", "incomplete", "non_tensor")
    schema: dict[str, dict[str, Any]] = {
        "dense": {"dtype": torch.float32, "shape": (4, 8), "is_nested": False, "is_non_tensor": False},
        "scalar": {"dtype": torch.int64, "shape": (), "is_nested": False, "is_non_tensor": False},
        "ragged": {
            "dtype": torch.float32,
            "shape": None,
            "is_nested": True,
            "is_non_tensor": False,
            "per_sample_shapes": [(i,) for i in range(n)],
        },
        "one_d": {"dtype": torch.float32, "shape": (1,), "is_nested": False, "is_non_tensor": False},
        "promoted_1d": {
            "dtype": torch.float32,
            "shape": None,
            "is_nested": True,
            "is_non_tensor": False,
            "per_sample_shapes": [(1,)] * n,
        },
        "trailing": {
            "dtype": torch.float32,
            "shape": None,
            "is_nested": True,
            "is_non_tensor": False,
            "per_sample_shapes": [(2, (i % 3) + 1) for i in range(n)],
        },
        "incomplete": {"dtype": torch.float32, "shape": (None, 4), "is_nested": False, "is_non_tensor": False},
        "non_tensor": {"dtype": None, "shape": None, "is_nested": False, "is_non_tensor": True},
    }
    meta = BatchMeta(global_indexes=list(range(n)), partition_ids=["p0"] * n, field_schema=schema)

    def _routed(pos_groups: list[list[list[int]]], req_fields: tuple[str, ...] = fields) -> list[_RoutedGetRequest]:
        reqs = []
        for idx, group in enumerate(pos_groups):
            rows = [_ReadMapping(p[0], None, p) for p in group]
            reqs.append(_RoutedGetRequest(f"su-{idx}", [r.global_index for r in rows], req_fields, rows))
        return reqs

    # Multi-SU strided and shuffled 1-to-1 both admit dense + scalar + ragged; ambiguous (1,) and trailing stay skipped.
    for routed in (
        _routed([[[0], [2], [4], [6]], [[1], [3], [5], [7]]]),
        _routed([[[7], [0], [4], [3]], [[5], [2], [1], [6]]]),
    ):
        packed = _preallocate_get_fields(meta, routed)
        assert set(packed) == {"dense", "scalar", "ragged"}

    # Aligned fixed-size contiguous kv_link groups (even in shuffled group order) admit uniform bulk broadcast
    # while skipping ragged kv_link; mixed, irregular, or interleaved fan-out groups fall back cleanly.
    regular_linked = _routed([[[4, 5], [0, 1]], [[6, 7], [2, 3]]], req_fields=("dense", "ragged"))
    packed_linked = _preallocate_get_fields(meta, regular_linked)
    assert set(packed_linked) == {"dense"} and packed_linked["dense"].group_size == 2

    # Each SU has aligned groups, but broadcasting the whole field requires a common group size.
    mixed_group_sizes = _routed([[[0, 1], [2, 3]], [[4, 5, 6, 7]]], req_fields=("dense",))
    assert all(_request_group_size(req.rows) > 0 for req in mixed_group_sizes)
    assert _preallocate_get_fields(meta, mixed_group_sizes) == {}

    irregular_linked = _routed([[[0, 1, 2], [5, 6, 7]], [[3, 4]]], req_fields=("dense",))
    interleaved_linked = _routed([[[0, 2], [4, 6]], [[1, 3], [5, 7]]], req_fields=("dense",))
    assert _preallocate_get_fields(meta, irregular_linked) == {}
    assert _preallocate_get_fields(meta, interleaved_linked) == {}


@pytest.mark.asyncio
async def test_manager_direct_get_e2e_fallbacks_and_retry(monkeypatch):
    """End-to-end 4-SU MooncakeTE GET: RDMA/inline direct unpack, key order, partial fallback, parser, and retry."""
    fabric = FakeRdmaFabric()
    num_su, batch_size = 4, 12
    su_stores = {f"su-{i}": StorageUnitData(storage_size=None) for i in range(num_su)}
    srvs: dict[str, MooncakeTEPayloadTransfer] = {}
    peers: dict[str, PayloadPeerInfo] = {}
    su1_hook: list[Any] = [None]

    def _make_handler(store: StorageUnitData, *, is_su1: bool = False):
        def _handle(h: RequestHeader, d: dict[str, Any] | None) -> PayloadReply:
            idxs = h.params["global_indexes"]
            if h.operation == Operation.PUT and d is not None:
                store.put_data(d, idxs)
                return PayloadReply(meta={"ok": True})
            res = store.get_data(h.params["fields"], idxs)
            if is_su1 and su1_hook[0] is not None:
                res = su1_hook[0](res)
            parser = h.params.get("data_parser")
            if parser is not None:
                res = cloudpickle.loads(parser)(res, h.params.get("parser_args"))
            return PayloadReply(meta={"ok": True}, payload=res)

        return _handle

    cli = _te("cli-direct-get", fabric, buffer_pool_bytes=256 * 1024, server_buffer_bytes=32 * 1024)
    cli.start_client()
    mgr: AsyncSimpleStorageManager | None = None
    try:
        for i in range(num_su):
            su_id = f"su-{i}"
            srv = _te(
                su_id,
                fabric,
                buffer_pool_bytes=64 * 1024,
                server_buffer_bytes=32 * 1024,
                inline_threshold_bytes=1024,
            )
            srvs[su_id] = srv
            peers[su_id] = srv.listen(
                handle=_make_handler(su_stores[su_id], is_su1=(su_id == "su-1")), address="127.0.0.1"
            )

        ctrl = ZMQServerInfo(role=Role.CONTROLLER, id="ctrl-direct-get", ip="127.0.0.1", ports={"handshake_socket": 1})
        su_infos = {
            su_id: ZMQServerInfo(Role.STORAGE, su_id, "127.0.0.1", {"put_get_socket": 1000 + i})
            for i, su_id in enumerate(srvs)
        }
        monkeypatch.setattr(mgr_base.StorageManager, "_connect_to_controller", lambda self: None)
        with patch.object(PayloadTransferFactory, "create_client", return_value=cli):
            mgr = AsyncSimpleStorageManager(
                ctrl,
                OmegaConf.create({"zmq_info": su_infos, "payload_peers": peers}, flags={"allow_objects": True}),
            )

        # 16 KiB/row x 3 rows/SU = 48 KiB/SU > 32 KiB server_buffer_bytes -> exercises multi-window RDMA.
        dense_2d = torch.arange(batch_size * 32 * 128, dtype=torch.float32).reshape(batch_size, 32, 128)
        ragged_rows = [
            torch.arange(i * 100, i * 100 + 256 + (i % 5) * 37, dtype=torch.int64) for i in range(batch_size)
        ]
        scalar_rows = [torch.tensor(100 + i, dtype=torch.int64) for i in range(batch_size)]
        str_rows = [f"sample-{i}" for i in range(batch_size)]
        field_schema = extract_field_schema(
            TensorDict(
                {
                    "a_strings": NonTensorStack(*str_rows),
                    "dense_2d": dense_2d,
                    "ragged_i64": torch.nested.as_nested_tensor(ragged_rows, layout=torch.jagged),
                },
                batch_size=batch_size,
            )
        )
        field_schema["scalar_i64"] = {"dtype": torch.int64, "shape": (), "is_nested": False, "is_non_tensor": False}
        for i in range(batch_size):
            su_stores[f"su-{i % num_su}"].put_data(
                {
                    "a_strings": [str_rows[i]],
                    "dense_2d": [dense_2d[i]],
                    "ragged_i64": [ragged_rows[i]],
                    "scalar_i64": [scalar_rows[i]],
                },
                [i],
            )

        packed_calls: list[int] = []
        orig_pack = AsyncSimpleStorageManager._pack_field_values
        monkeypatch.setattr(
            AsyncSimpleStorageManager,
            "_pack_field_values",
            staticmethod(lambda vals: (packed_calls.append(len(vals)), orig_pack(vals))[1]),
        )

        # 1. Multi-window RDMA direct GET (shuffled ragged + uniform + scalar + string fallback) preserves key order.
        order = [5, 0, 11, 2, 7, 1, 9, 4, 10, 3, 8, 6]
        shuffled_schema = {
            **field_schema,
            "ragged_i64": {
                **field_schema["ragged_i64"],
                "per_sample_shapes": [tuple(ragged_rows[idx].shape) for idx in order],
            },
        }
        meta = BatchMeta(global_indexes=order, partition_ids=["p0"] * batch_size, field_schema=shuffled_schema)
        # Inference mode belongs to the caller. The copy worker must still be able to write the scattered rows.
        for mode in (torch.enable_grad, torch.no_grad, torch.inference_mode):
            packed_calls.clear()
            with mode():
                inference_mode = torch.is_inference_mode_enabled()
                out = await mgr.get_data(meta)
                assert torch.is_inference_mode_enabled() == inference_mode
            assert not torch.is_inference_mode_enabled()
            for name in ("dense_2d", "scalar_i64", "ragged_i64"):
                assert out[name].is_inference() == inference_mode
            assert packed_calls == [batch_size]  # only a_strings
            assert list(out.keys()) == list(meta.field_names)
            torch.testing.assert_close(out["dense_2d"].to_padded_tensor(0), dense_2d[order])
            torch.testing.assert_close(out["scalar_i64"], torch.stack([scalar_rows[idx] for idx in order]))
            for got_r, idx in zip(out["ragged_i64"].unbind(), order, strict=True):
                torch.testing.assert_close(got_r, ragged_rows[idx])
            assert list(out["a_strings"]) == [str_rows[idx] for idx in order]

        # 2. Inline GET (<= 1 KiB/SU) and aligned fixed-size kv_link bulk broadcast (independent row storage).
        packed_calls.clear()
        inline_meta = BatchMeta(
            global_indexes=list(range(batch_size)),
            partition_ids=["p0"] * batch_size,
            field_schema={"scalar_i64": field_schema["scalar_i64"]},
        )
        out_inline = await mgr.get_data(inline_meta)
        assert packed_calls == []
        torch.testing.assert_close(out_inline["scalar_i64"], torch.stack(scalar_rows))

        packed_calls.clear()
        linked_meta = BatchMeta(
            global_indexes=list(range(batch_size)),
            partition_ids=["p0"] * batch_size,
            field_schema={"dense_2d": field_schema["dense_2d"], "scalar_i64": field_schema["scalar_i64"]},
            _links=[{"dense_2d": pos // 3, "scalar_i64": pos // 3} for pos in range(batch_size)],
        )
        out_linked = await mgr.get_data(linked_meta)
        assert packed_calls == []
        for pos in range(batch_size):
            torch.testing.assert_close(out_linked["dense_2d"][pos], dense_2d[pos // 3])
            assert int(out_linked["scalar_i64"][pos]) == int(scalar_rows[pos // 3])
        # Mutating one row in a broadcast group must not alias sibling rows.
        out_linked["dense_2d"][0].fill_(-7.0)
        torch.testing.assert_close(out_linked["dense_2d"][1], dense_2d[0])

        # 3. Partial-SU shape mismatch (su-2 falls back while su-0/1/3 unpack directly) + data_parser bypass.
        dense_meta = BatchMeta(
            global_indexes=list(range(batch_size)),
            partition_ids=["p0"] * batch_size,
            field_schema={"dense_2d": field_schema["dense_2d"]},
        )
        saved_row2 = su_stores["su-2"].field_data["dense_2d"][2]
        short_row2 = dense_2d[2, :20, :].clone()
        su_stores["su-2"].field_data["dense_2d"][2] = short_row2
        try:
            packed_calls.clear()
            out_partial = await mgr.get_data(dense_meta)
            assert len(packed_calls) == 1
            for idx, got in enumerate(out_partial["dense_2d"].unbind()):
                torch.testing.assert_close(got, short_row2 if idx == 2 else dense_2d[idx])
        finally:
            su_stores["su-2"].field_data["dense_2d"][2] = saved_row2

        packed_calls.clear()
        out_parsed = await mgr.get_data(
            BatchMeta(
                global_indexes=list(range(4)),
                partition_ids=["p0"] * 4,
                field_schema={"dense_2d": field_schema["dense_2d"]},
            ),
            data_parser=lambda data, _args: {"dense_2d": [t.mean(dim=0) for t in data["dense_2d"]]},
        )
        assert len(packed_calls) == 1
        for i in range(4):
            torch.testing.assert_close(out_parsed["dense_2d"][i], dense_2d[i].mean(dim=0))

        # 4. Mid-stream disconnect: attempt 1 writes sentinel bytes in window 1; retry overwrites them cleanly.
        packed_calls.clear()
        target_srv = srvs["su-1"]._server
        assert target_srv is not None
        orig_expose = target_srv._expose_and_wait_ack
        dropped_once, su1_attempts = False, 0

        def _sentinel_first(res: dict[str, list[Any]]) -> dict[str, list[Any]]:
            nonlocal su1_attempts
            su1_attempts += 1
            return {**res, "dense_2d": [t + 1000.0 for t in res["dense_2d"]]} if su1_attempts == 1 else res

        su1_hook[0] = _sentinel_first

        async def _drop_before_second_window(conn, lease_id, ready_msg, meta_version, deadline, confirm_grace_s):
            nonlocal dropped_once
            if not dropped_once and ready_msg.stream_meta is None:
                dropped_once = True
                target_srv._force_close_conn(conn)
                return rdma_server._ExposeStatus.NOT_EXPOSED, None
            return await orig_expose(conn, lease_id, ready_msg, meta_version, deadline, confirm_grace_s)

        monkeypatch.setattr(target_srv, "_expose_and_wait_ack", _drop_before_second_window)
        out_retry = await mgr.get_data(dense_meta)
        assert dropped_once is True and su1_attempts == 2 and packed_calls == []
        torch.testing.assert_close(out_retry["dense_2d"].to_padded_tensor(0), dense_2d)

        # The retry can also change to a slab. Bytes left in its old destination must be ignored.
        dropped_once, su1_attempts = False, 0

        def _short_on_retry(res):
            res = _sentinel_first(res)
            if su1_attempts == 2:
                res["dense_2d"][0] = res["dense_2d"][0][:10]
            return res

        su1_hook[0] = _short_on_retry
        mixed = await mgr.get_data(dense_meta)
        assert dropped_once and su1_attempts == 2 and packed_calls == [batch_size]
        for i, row in enumerate(mixed["dense_2d"].unbind()):
            torch.testing.assert_close(row, dense_2d[i, :10] if i == 1 else dense_2d[i])
        torch.testing.assert_close(out_retry["dense_2d"].to_padded_tensor(0), dense_2d)
    finally:
        if mgr is not None:
            mgr.close()
        else:
            cli.shutdown()
        for srv in srvs.values():
            srv.shutdown()
