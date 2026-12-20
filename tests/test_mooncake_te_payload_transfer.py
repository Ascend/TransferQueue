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

"""End-to-end lifecycle, safety, concurrency, and integration tests for MooncakeTEPayloadTransfer."""

from __future__ import annotations

import asyncio
import ctypes
import gc
import importlib.util
import json
import threading
import time
import weakref
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from transfer_queue.metadata import BatchMeta, extract_field_schema
from transfer_queue.storage.exceptions import StorageKeyNotFoundError
from transfer_queue.storage.managers import simple_storage_manager as ssm
from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager, StorageUnitTimeout
from transfer_queue.storage.payload_transfer import (
    MooncakeTEConfig,
    MooncakeTEPayloadTransfer,
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    RequestHeader,
    TransferError,
    TransferTimeout,
    _mooncake_client,
    _mooncake_common,
    _mooncake_server,
    create_payload_transfer,
    mooncake_te,
)
from transfer_queue.storage.payload_transfer import buffer_pool as bp
from transfer_queue.storage.payload_transfer.codec import (
    PayloadAssembler,
    encode_control_object,
    prepare_payload_plan,
)
from transfer_queue.storage.payload_transfer.signaling import (
    ErrorResp,
    FinalResp,
    GetReq,
    PutReq,
    WindowAck,
    WindowReady,
    read_signaling_frame,
    write_signaling_frame,
)
from transfer_queue.storage.simple_storage import SimpleStorageUnit
from transfer_queue.utils.affinity_utils import LocalAffinityPlan, RdmaDeviceInfo
from transfer_queue.utils.enum_utils import Role
from transfer_queue.utils.zmq_utils import ZMQServerInfo

_HAS_MOONCAKE = (
    importlib.util.find_spec("mooncake") is not None and importlib.util.find_spec("mooncake.engine") is not None
)


@contextmanager
def _reap_test_retained_arenas():
    """Clean up arenas intentionally pinned by fatal-path tests so pytest stays leak-free."""
    with bp._RETAINED_ARENAS_LOCK:
        start = len(bp._RETAINED_ARENAS)
    try:
        yield
    finally:
        extras: list[tuple[Any, Any, Any]] = []
        with bp._RETAINED_ARENAS_LOCK:
            if len(bp._RETAINED_ARENAS) > start:
                extras = bp._RETAINED_ARENAS[start:]
                del bp._RETAINED_ARENAS[start:]
        for mm, view, _unreg in extras:
            try:
                if view is not None:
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
        self._next_port = 18000
        self._segments: dict[str, FakeTransferEngine] = {}
        self.ops: list[tuple[str, str, str, int, int]] = []
        self.op_hook: Any = None

    def register_engine(self, host: str, metadata_server: str, engine: FakeTransferEngine) -> tuple[int, str]:
        with self._lock:
            port = self._next_port
            self._next_port += 1
            bind_host, engine_host, has_port = _mooncake_common._parse_bind_host_and_engine_host(host)
            seg = _mooncake_common._format_segment_name(
                bind_host,
                engine_host,
                port,
                has_explicit_port=has_port,
                metadata_server=metadata_server,
            )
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
            hook_rc = self.op_hook(kind, initiator.segment_name, target_seg, remote_ptr, length)
            if hook_rc is not None:
                return int(hook_rc)

        with self._lock:
            target = self._segments.get(target_seg)
            if target is None:
                return -1
            if not initiator.is_registered_range(local_ptr, length):
                return -2
            if not target.is_registered_range(remote_ptr, length):
                return -3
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
            if self._unregister_rc == 0:
                self._regions.pop(buffer_addr, None)
        return self._unregister_rc

    def is_registered_range(self, ptr: int, length: int) -> bool:
        with self._lock:
            return any(base <= ptr and ptr + length <= base + cap for base, cap in self._regions.items())

    def transfer_sync_write(
        self,
        target_hostname: str,
        buffer: int,
        peer_buffer_address: int,
        length: int,
    ) -> int:
        return self._fabric.execute_op("write", self, target_hostname, buffer, peer_buffer_address, length)

    def transfer_sync_read(
        self,
        target_hostname: str,
        buffer: int,
        peer_buffer_address: int,
        length: int,
    ) -> int:
        return self._fabric.execute_op("read", self, target_hostname, buffer, peer_buffer_address, length)


def _te(
    owner_id: str,
    fabric: FakeRdmaFabric,
    *,
    protocol: str = "tcp",
    local_hostname: str = "127.0.0.1",
    devices: str | None = None,
    buffer_pool_bytes: int = 256 * 1024,
    max_chunk_bytes: int = 64 * 1024,
    inline_threshold_bytes: int = 1024,
    request_timeout_s: float = 10.0,
    confirm_grace_timeout_s: float | None = 1.0,
    max_isolated_windows: int = 8,
    affinity_plan: LocalAffinityPlan | None = None,
    on_fatal: Any = None,
    unregister_rc: int = 0,
    topology_json: str | None = None,
) -> MooncakeTEPayloadTransfer:
    return MooncakeTEPayloadTransfer(
        MooncakeTEConfig(
            owner_id=owner_id,
            protocol=protocol,
            local_hostname=local_hostname,
            devices=devices,
            buffer_pool_bytes=buffer_pool_bytes,
            max_chunk_bytes=max_chunk_bytes,
            inline_threshold_bytes=inline_threshold_bytes,
            request_timeout_s=request_timeout_s,
            confirm_grace_timeout_s=confirm_grace_timeout_s,
            max_isolated_windows=max_isolated_windows,
            affinity_plan=affinity_plan,
            on_fatal=on_fatal,
            engine_factory=lambda: FakeTransferEngine(fabric, unregister_rc=unregister_rc, topology_json=topology_json),
        )
    )


def _make_unit_config(
    *,
    buffer_pool_bytes: int = 256 * 1024,
    max_chunk_bytes: int = 64 * 1024,
    inline_threshold_bytes: int = 0,
    request_timeout_s: float = 10.0,
    protocol: str = "tcp",
) -> dict[str, Any]:
    return {
        "affinity": {"enabled": False},
        "payload_transfer": {
            "backend": "mooncake_te",
            "mooncake_te": {
                "protocol": protocol,
                "metadata_server": "P2PHANDSHAKE",
                "local_hostname": "127.0.0.1",
                "client_buffer_pool_bytes": buffer_pool_bytes,
                "max_chunk_bytes": max_chunk_bytes,
                "inline_threshold_bytes": inline_threshold_bytes,
                "request_timeout_s": request_timeout_s,
            },
        },
    }


# =============================================================================
# 1. Codec & Inline Fast Path
# =============================================================================


def test_codec_roundtrip_strided_packed_and_bounds(monkeypatch):
    """Streaming codec round-trips tensors, nested/packed lists, strided slices, and validates bounds."""
    base = torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64)
    strided = base[1::4]
    assert not strided.is_contiguous()

    # Verify strided row-contiguous tensors stream directly without calling .contiguous().
    orig_contiguous = torch.Tensor.contiguous

    def _forbid_contiguous(self, *args, **kwargs):
        if self.shape == strided.shape and self.stride() == strided.stride():
            raise AssertionError("strided tensor should stream without calling .contiguous()")
        return orig_contiguous(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "contiguous", _forbid_contiguous)

    # Contiguous adjacent slice + non-contiguous slice + 0-D scalar + empty row in tensor_lists.
    backing = torch.arange(40, dtype=torch.float32)
    tlist_rows = [
        backing[4:10],  # non-zero storage_offset, adjacent to next row
        backing[10:18],  # coalesces with backing[4:10]
        torch.arange(12, dtype=torch.float32)[::2],  # non-contiguous row
        torch.empty((0, 4), dtype=torch.float32),  # zero-element row
    ]
    scalar_rows = [torch.tensor(float(i), dtype=torch.float32) for i in range(5)]
    # General non-tensor list (>= 16 items) with RL multi-turn chat dicts & bytes -> obj_chunks path.
    chat_objs = [
        {"turn": i, "messages": [{"role": "user", "content": f"q-{i}"}, {"role": "assistant", "content": "x" * 200}]}
        for i in range(40)
    ]
    # Mixed list containing a Tensor + dict + None -> must fall back safely to frames without aliasing staging mv.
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
        assert any(entry[0] == "chat_objs" for entry in plan.layout["obj_chunks"])
        assert not any(entry[0] == "mixed_with_tensor" for entry in plan.layout["obj_chunks"])

        # 1. Stream across tiny unaligned chunks (257 B) to stress boundary straddling.
        # 2. Also stream in one full chunk to exercise direct-from-staging obj_chunk decoding.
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

        # Bounds & metadata validation.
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


@pytest.mark.asyncio
async def test_inline_fast_path_and_post_commit_eof_non_transient(monkeypatch):
    """Small PUT/UPDATE/GET skip RDMA entirely; post-commit EOF is non-transient for inline and chunked PUT."""
    fabric = FakeRdmaFabric()
    stored: dict[int, dict[str, Any]] = {}

    def handle(h: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        idx = h.params["global_indexes"][0]
        if h.operation in (Operation.PUT, Operation.UPDATE) and data is not None:
            stored[idx] = data
            return PayloadReply(meta={"op": h.operation.value})
        return PayloadReply(meta={"ok": True}, payload=stored[idx])

    srv = _te("srv-inline", fabric, inline_threshold_bytes=8192)
    cli = _te("cli-inline", fabric, inline_threshold_bytes=8192)
    cli.start_client()
    try:
        peer = srv.listen(handle=handle, address="127.0.0.1")
        small = {"x": torch.tensor([1, 2, 3, 4], dtype=torch.int64), "label": ["ok"]}
        rep = await cli.request(peer, RequestHeader(Operation.PUT, {"global_indexes": [0]}), send=small)
        assert rep.meta == {"op": "PUT"}
        got = await cli.request(peer, RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["x", "label"]}))
        assert got.payload is not None
        torch.testing.assert_close(got.payload["x"], small["x"])
        assert got.payload["label"] == ["ok"]
        assert fabric.ops == []
    finally:
        cli.shutdown()
        srv.shutdown()

    # Post-commit EOF on FinalResp must be non-transient for both inline and chunked PUT so Manager never replays.
    for label, inline_thresh in [("inline", 128 * 1024), ("chunked", 0)]:
        srv2 = _te(f"srv-eof-{label}", fabric, inline_threshold_bytes=inline_thresh)
        cli2 = _te(f"cli-eof-{label}", fabric, inline_threshold_bytes=inline_thresh)
        try:
            commits: list[int] = []
            peer2 = srv2.listen(
                handle=lambda _h, _d, _c=commits: (_c.append(1), PayloadReply(meta={"ok": True}))[1],
                address="127.0.0.1",
            )
            srv_impl = srv2._server
            assert srv_impl is not None
            orig_try_send = srv_impl._try_send

            async def _drop_final(conn, msg, *, close_on_fail=False, _orig=orig_try_send, _srv=srv_impl):
                if isinstance(msg, FinalResp):
                    _srv._force_close_conn(conn)
                    return False
                return await _orig(conn, msg, close_on_fail=close_on_fail)

            monkeypatch.setattr(srv_impl, "_try_send", _drop_final)
            with pytest.raises(TransferError) as exc_info:
                await cli2.request(
                    peer2,
                    RequestHeader(Operation.PUT, {"global_indexes": [0]}),
                    send={"x": torch.arange(1024, dtype=torch.float32)},
                )
            assert commits == [1]
            assert exc_info.value.transient is False
        finally:
            cli2.shutdown()
            srv2.shutdown()


# =============================================================================
# 2. Config, Protocol Probing & Factory Wiring
# =============================================================================


@pytest.mark.asyncio
async def test_config_memlock_host_resolution_and_manager_diagnostics(monkeypatch):
    """Verify nested config, :port stripping, memlock hint, IPv6-to-RoCE IPv4, and manager probes."""
    cfg = MooncakeTEConfig.from_mapping(
        owner_id="nested-check",
        config={
            "payload_transfer": {
                "backend": "mooncake_te",
                "mooncake_te": {
                    "protocol": "rdma",
                    "devices": ["mlx5_1:1", "mlx5_2:1"],
                    "client_buffer_pool_bytes": 128 * 1024,
                    "max_chunk_bytes": 32 * 1024,
                    "max_isolated_windows": 4,
                },
            }
        },
    )
    assert cfg.protocol == "rdma"
    assert cfg.devices == "mlx5_1,mlx5_2"
    assert cfg.su_window_bytes == 32 * 1024
    assert cfg.max_isolated_windows == 4

    with pytest.raises(ValueError, match="Conflicting"):
        MooncakeTEConfig.from_mapping(
            owner_id="conflict",
            config={
                "payload_transfer": {
                    "backend": "mooncake_te",
                    "mooncake_te": {"devices": "mlx5_0", "device_name": "mlx5_1"},
                }
            },
        )

    monkeypatch.setattr(_mooncake_common.resource, "getrlimit", lambda _r: (64 * 1024, 64 * 1024))
    hint = _mooncake_common._memlock_hint(64 * 1024 * 1024)
    assert "RLIMIT_MEMLOCK" in hint and "ulimit -l unlimited" in hint

    monkeypatch.setattr(_mooncake_common, "get_rdma_device_ipv4", lambda dev: "10.0.0.9" if "mlx5_0" in dev else None)
    assert (
        _mooncake_common._resolve_endpoint_host(
            explicit_host=None, default_host="2001:db8::1", protocol="rdma", device_name="mlx5_0"
        )
        == "10.0.0.9"
    )

    dummy_srv = _mooncake_server._MooncakeTEServer.__new__(_mooncake_server._MooncakeTEServer)
    dummy_srv._cfg = MooncakeTEConfig(owner_id="host-check", protocol="tcp", local_hostname=None)
    zinfo = ZMQServerInfo(role=Role.STORAGE, id="su-1", ip="10.20.30.40", ports={"put_get_socket": 5555})
    assert dummy_srv._resolve_host(zinfo, "tcp", "") == "10.20.30.40"

    fabric = FakeRdmaFabric()
    srv = _te("srv-diag", fabric, buffer_pool_bytes=64 * 1024, max_chunk_bytes=32 * 1024)
    try:
        peer = srv.listen(handle=lambda _h, _d: PayloadReply(meta={"ok": True}))
        mgr = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
        mgr.storage_unit_infos = {"su-diag": ZMQServerInfo(Role.STORAGE, "su-diag", "127.0.0.1", {"put_get_socket": 1})}
        mgr._payload_peers = {"su-diag": peer}
        desc = mgr._describe_storage_unit("su-diag")
        assert "mooncake_te=" in desc and peer.address["segment"] in desc and "protocol=tcp" in desc

        mgr._probe_storage_unit = AsyncMock(
            return_value={"requests_arrived": 1, "arrivals_by_op": {}, "active_keys": 0, "process_rss_bytes": 0}
        )
        diag = await mgr._diagnose_storage_unit("su-diag")
        assert "mooncake_sig=up" in diag
    finally:
        srv.shutdown()


@pytest.mark.asyncio
async def test_protocol_resolution_topology_verification_and_factory(monkeypatch):
    """Strict RDMA fails fast on missing host/engine HCAs or MC_FORCE_TCP; client hands all HCAs to TE."""
    fabric = FakeRdmaFabric()
    monkeypatch.delenv("MC_FORCE_TCP", raising=False)
    monkeypatch.delenv("MC_FORCE_HCA", raising=False)

    # 1. No host HCAs: 'rdma' raises; 'auto' degrades to 'tcp' and eager client initializes on startup.
    monkeypatch.setattr(_mooncake_common, "discover_rdma_devices", lambda **_k: [])
    monkeypatch.setattr(_mooncake_client, "discover_rdma_devices", lambda **_k: [])
    monkeypatch.setattr(_mooncake_server, "discover_rdma_devices", lambda **_k: [])
    with pytest.raises(RuntimeError, match="no matching active RDMA devices"):
        _te("srv-no-hca", fabric, protocol="rdma").listen(handle=lambda _h, _d: PayloadReply())

    auto_srv = _te("srv-auto-tcp", fabric, protocol="auto", local_hostname="127.0.0.1:12345")
    try:
        peer = auto_srv.listen(handle=lambda _h, _d: PayloadReply(meta={"ok": True}))
        assert peer.address["protocol"] == "tcp"
        assert peer.address["segment"] == f"127.0.0.1:{auto_srv.engine.get_rpc_port()}"  # type: ignore[union-attr]

        eager_cli = create_payload_transfer(
            owner_id="mgr-eager",
            config={
                "payload_transfer": {
                    "backend": "mooncake_te",
                    "mooncake_te": {"protocol": "auto", "local_hostname": "127.0.0.1"},
                }
            },
            peers={"u0": peer},
            has_peer_discovery=True,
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
    monkeypatch.setattr(_mooncake_common, "discover_rdma_devices", lambda **_k: two_hcas)
    monkeypatch.setattr(_mooncake_client, "discover_rdma_devices", lambda **_k: two_hcas)
    monkeypatch.setattr(_mooncake_server, "discover_rdma_devices", lambda **_k: two_hcas)

    with pytest.raises(RuntimeError, match="reported 0 matching HCAs"):
        _te("srv-mismatch-rdma", fabric, protocol="rdma", topology_json="{}").listen(
            handle=lambda _h, _d: PayloadReply()
        )
    auto_mm = _te("srv-mismatch-auto", fabric, protocol="auto", topology_json="{}")
    try:
        assert auto_mm.listen(handle=lambda _h, _d: PayloadReply()).address["protocol"] == "tcp"
    finally:
        auto_mm.shutdown()

    # 3. MC_FORCE_TCP blocks strict 'rdma' and routes 'auto' to 'tcp'.
    monkeypatch.setenv("MC_FORCE_TCP", "1")
    with pytest.raises(RuntimeError, match="MC_FORCE_TCP"):
        _te("srv-force-tcp", fabric, protocol="rdma").listen(handle=lambda _h, _d: PayloadReply())
    auto_ftcp = _te("srv-auto-ftcp", fabric, protocol="auto")
    try:
        assert auto_ftcp.listen(handle=lambda _h, _d: PayloadReply()).address["protocol"] == "tcp"
    finally:
        auto_ftcp.shutdown()
    monkeypatch.delenv("MC_FORCE_TCP", raising=False)

    # 4. Active HCAs: SU honors affinity_plan/devices; Client hands all discovered HCAs to TE native topology.
    srv_rdma = _te(
        "srv-rdma",
        fabric,
        protocol="rdma",
        affinity_plan=LocalAffinityPlan(numa_node=1, cpu_set=frozenset({8, 9}), nic_devices=("mlx5_1",)),
    )
    cli_rdma = _te("cli-rdma", fabric, protocol="auto")
    try:
        peer_ok = srv_rdma.listen(handle=lambda _h, _d: PayloadReply())
        assert peer_ok.address["protocol"] == "rdma"
        assert srv_rdma.engine is not None and srv_rdma.engine.device_name == "mlx5_1"  # type: ignore[attr-defined]
        assert srv_rdma._server is not None
        assert srv_rdma._server._worker_executor.submit(torch.get_num_threads).result() <= 2

        cli_rdma.start_client()
        assert cli_rdma.engine is not None
        assert cli_rdma.engine.protocol == "rdma"  # type: ignore[attr-defined]
        assert cli_rdma.engine.device_name == "mlx5_0,mlx5_1"  # type: ignore[attr-defined]
        assert cli_rdma._client is not None
        assert cli_rdma._client._copy_executor.submit(torch.get_num_threads).result() <= 8
    finally:
        cli_rdma.shutdown()
        srv_rdma.shutdown()

    # 5. Facade and factory validation guards.
    with pytest.raises(TypeError, match="MooncakeTEConfig"):
        MooncakeTEPayloadTransfer("bad-config")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires 'payload_peers'"):
        create_payload_transfer(
            owner_id="m",
            config={"payload_transfer": {"backend": "mooncake_te"}},
            peers={"u0": PayloadPeerInfo("zmq", None)},
            has_peer_discovery=False,
        )
    with pytest.raises(ValueError, match="conflicts with"):
        create_payload_transfer(
            owner_id="m",
            config={"payload_transfer": {"backend": "mooncake_te"}},
            peers={"u0": PayloadPeerInfo("zmq", None)},
            has_peer_discovery=True,
        )


# =============================================================================
# 3. Streaming, Double-Buffering & Concurrency
# =============================================================================


@pytest.mark.asyncio
async def test_fixed_window_multichunk_and_double_buffered_put_get(monkeypatch):
    """SU reuses one fixed window across chunks; PUT/GET double-buffer cleanly and unregister once on shutdown."""
    fabric = FakeRdmaFabric()
    stored: dict[int, dict[str, Any]] = {}

    def handle(h: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        idx = h.params["global_indexes"][0]
        if h.operation in (Operation.PUT, Operation.UPDATE) and data is not None:
            stored[idx] = data
            return PayloadReply(meta={"op": h.operation.value})
        return PayloadReply(meta={"ok": True}, payload=stored[idx])

    # Asymmetric windows: SU window = 64 KiB, Client slot = 16 KiB (4 slots total -> PUT/GET double buffering active).
    srv = _te("srv-dbuf", fabric, buffer_pool_bytes=64 * 1024, max_chunk_bytes=64 * 1024, inline_threshold_bytes=0)
    cli = _te("cli-dbuf", fabric, buffer_pool_bytes=64 * 1024, max_chunk_bytes=16 * 1024, inline_threshold_bytes=0)
    cli.start_client()
    srv_engine: FakeTransferEngine | None = None
    cli_engine: FakeTransferEngine | None = None
    srv_impl: _mooncake_server._MooncakeTEServer | None = None
    try:
        peer = srv.listen(handle=handle, address="127.0.0.1")
        srv_impl = srv._server
        assert srv_impl is not None
        srv_engine = srv.engine  # type: ignore[assignment]
        cli_engine = cli.engine  # type: ignore[assignment]
        fixed_addr = srv_impl.window_address

        # 192 KiB payload -> 3 SU windows x 4 client slices = 12 RDMA WRITEs, all targeting the same SU base range.
        tensor = torch.arange(48 * 1024, dtype=torch.float32)
        rep = await cli.request(peer, RequestHeader(Operation.PUT, {"global_indexes": [7]}), send={"x": tensor})
        assert rep.meta == {"op": "PUT"}
        write_ops = [op for op in fabric.ops if op[0] == "write"]
        assert len(write_ops) >= 12
        assert all(fixed_addr <= op[3] < fixed_addr + 64 * 1024 for op in write_ops)

        # Verify GET overlaps slice 1 RDMA READ with slice 0 unpack (Window A / Window B overlap).
        orig_consume = PayloadAssembler.consume_slice
        orig_exec = fabric.execute_op
        slice0_entered = threading.Event()
        read1_started = threading.Event()
        read_count = 0

        def _track_read(op, *args, **kwargs):
            nonlocal read_count
            if op == "read":
                read_count += 1
                if read_count == 2:
                    read1_started.set()
            return orig_exec(op, *args, **kwargs)

        def _overlap_consume(self, mv, stream_offset, length):
            if stream_offset == 0:
                slice0_entered.set()
                assert read1_started.wait(timeout=2.0), "Slice 1 RDMA READ did not overlap slice 0 unpack"
            return orig_consume(self, mv, stream_offset, length)

        monkeypatch.setattr(fabric, "execute_op", _track_read)
        monkeypatch.setattr(PayloadAssembler, "consume_slice", _overlap_consume)

        got = await cli.request(peer, RequestHeader(Operation.GET, {"global_indexes": [7], "fields": ["x"]}))
        assert slice0_entered.is_set() and read1_started.is_set()
        assert got.payload is not None
        torch.testing.assert_close(got.payload["x"], tensor)
        assert cli.buffer_pool is not None and cli.buffer_pool.active_slots == 0
        assert srv._server is not None and srv._server.isolated_window_count == 0

        # Slice 0 unpack error must settle SU cleanly (0 isolated windows, 0 leaked client slots).
        monkeypatch.setattr(fabric, "execute_op", orig_exec)

        def _fail_slice0(self, mv, stream_offset, length):
            if stream_offset == 0:
                raise RuntimeError("simulated unpack failure")
            return orig_consume(self, mv, stream_offset, length)

        monkeypatch.setattr(PayloadAssembler, "consume_slice", _fail_slice0)
        with pytest.raises(RuntimeError, match="simulated unpack failure"):
            await cli.request(peer, RequestHeader(Operation.GET, {"global_indexes": [7], "fields": ["x"]}))
        await asyncio.sleep(0.05)
        assert srv._server.isolated_window_count == 0
        assert srv.fatal_error is None
        assert cli.buffer_pool.active_slots == 0
    finally:
        cli.shutdown()
        srv.shutdown()

    # Clean teardown unregisters each arena exactly once and raises TransferError on post-shutdown window_address.
    assert srv_engine is not None and len(srv_engine.unregister_calls) == 1
    assert cli_engine is not None and len(cli_engine.unregister_calls) == 1
    assert srv_impl is not None
    with pytest.raises(TransferError, match="staging window is not available"):
        _ = srv_impl.window_address


@pytest.mark.asyncio
async def test_tight_pool_multi_client_multi_su_concurrency_and_peer_slot():
    """Tight single-slot client pools never deadlock on cross-SU GETs; idle connection drop reopens transparently."""
    fabric = FakeRdmaFabric()
    payload = {"x": torch.arange(16 * 1024, dtype=torch.float32)}  # 64 KiB > 32 KiB inline threshold
    su0 = _te(
        "su-tight-0", fabric, buffer_pool_bytes=64 * 1024, max_chunk_bytes=64 * 1024, inline_threshold_bytes=32 * 1024
    )
    su1 = _te(
        "su-tight-1", fabric, buffer_pool_bytes=64 * 1024, max_chunk_bytes=64 * 1024, inline_threshold_bytes=32 * 1024
    )
    # 1-slot client pools (64 KiB pool, 64 KiB slot).
    cli0 = _te(
        "cli-tight-0",
        fabric,
        buffer_pool_bytes=64 * 1024,
        max_chunk_bytes=64 * 1024,
        inline_threshold_bytes=32 * 1024,
        request_timeout_s=5.0,
    )
    cli1 = _te(
        "cli-tight-1",
        fabric,
        buffer_pool_bytes=64 * 1024,
        max_chunk_bytes=64 * 1024,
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

        # Stale idle TCP connection (server closes socket while idle) must reopen transparently on next request.
        assert cli0._client is not None
        for st in cli0._client._loop_states.values():
            for conn in st.conns.values():
                conn.writer.close()
        await asyncio.sleep(0.02)
        reopened = await cli0.request(p0, RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["x"]}))
        assert reopened.payload is not None
        torch.testing.assert_close(reopened.payload["x"], payload["x"])
    finally:
        cli0.shutdown()
        cli1.shutdown()
        su0.shutdown()
        su1.shutdown()

    # _AsyncPeerSlot.close() must not clear _busy when waking a non-granted waiter.
    slot = _mooncake_client._AsyncPeerSlot()
    await slot.acquire(time.monotonic() + 2.0)
    assert slot._busy is True
    waiter = asyncio.create_task(slot.acquire(time.monotonic() + 2.0))
    await asyncio.sleep(0.02)
    slot.close()
    with pytest.raises(TransferError, match="shut down"):
        await waiter
    assert slot._busy is True


# =============================================================================
# 4. Fault Injection, Window Isolation & Memory Safety
# =============================================================================


@pytest.mark.asyncio
async def test_pre_wire_and_confirm_grace_timeouts_keep_endpoints_healthy(monkeypatch):
    """Pre-wire PUT timeout is transient with 0 isolations; propagated confirm_grace_s absorbs slow active TE."""
    fabric = FakeRdmaFabric()
    committed: list[int] = []

    def handle(h: RequestHeader, _d: dict[str, Any] | None) -> PayloadReply:
        if h.operation == Operation.PUT:
            committed.append(1)
            return PayloadReply(meta={"ok": True})
        return PayloadReply(meta={"ok": True}, payload={"x": torch.ones(4096, dtype=torch.float32)})

    # 1. Timeout before WindowAck hits wire keeps conn open for clean settlement and marks transient=True.
    srv = _te("srv-prewire", fabric, inline_threshold_bytes=0, max_chunk_bytes=64 * 1024)
    cli = _te("cli-prewire", fabric, inline_threshold_bytes=0, max_chunk_bytes=64 * 1024)
    try:
        peer = srv.listen(handle=handle, address="127.0.0.1")
        cli.start_client()
        orig_send = _mooncake_client.ClientSignalingConnection.send
        tripped = [False]

        async def _timeout_before_wire(self, msg, *, on_wire=None):
            if isinstance(msg, WindowAck) and not tripped[0]:
                tripped[0] = True
                raise asyncio.TimeoutError
            return await orig_send(self, msg, on_wire=on_wire)

        monkeypatch.setattr(_mooncake_client.ClientSignalingConnection, "send", _timeout_before_wire)
        data = {"x": torch.arange(4096, dtype=torch.float32)}
        with pytest.raises(TransferTimeout) as exc_info:
            await cli.request(peer, RequestHeader(Operation.PUT, {"k": 1}), send=data)
        assert exc_info.value.transient is True
        assert committed == []
        await asyncio.sleep(0.05)
        assert srv._server is not None and srv._server.isolated_window_count == 0
        assert srv.fatal_error is None

        # Immediate retry succeeds on the same SU.
        reply = await cli.request(peer, RequestHeader(Operation.PUT, {"k": 1}), send=data)
        assert reply.meta == {"ok": True} and committed == [1]

        # Pre-TE GET timeout must also be transient=True and never invoke TE.
        cli_impl = cli._client
        assert cli_impl is not None
        orig_rdma = cli_impl._rdma_transfer
        ops_before = len(fabric.ops)

        async def _expire_pre_te(**kwargs):
            kwargs["deadline"] = time.monotonic() - 1.0
            return await orig_rdma(**kwargs)

        monkeypatch.setattr(cli_impl, "_rdma_transfer", _expire_pre_te)
        with pytest.raises(TransferTimeout) as get_exc:
            await cli.request(peer, RequestHeader(Operation.GET, {"k": 1}))
        assert get_exc.value.transient is True
        assert len(fabric.ops) == ops_before
    finally:
        cli.shutdown()
        srv.shutdown()

    # 2. Client confirm_grace_s propagates to SU so an active TE finishing past request_timeout_s settles cleanly.
    srv2 = _te(
        "srv-grace",
        fabric,
        buffer_pool_bytes=64 * 1024,
        max_chunk_bytes=32 * 1024,
        inline_threshold_bytes=0,
        request_timeout_s=0.10,
        confirm_grace_timeout_s=0.05,
    )
    cli2 = _te(
        "cli-grace",
        fabric,
        buffer_pool_bytes=64 * 1024,
        max_chunk_bytes=32 * 1024,
        inline_threshold_bytes=0,
        request_timeout_s=0.10,
        confirm_grace_timeout_s=0.60,
    )
    cli2.start_client()
    try:
        peer2 = srv2.listen(handle=lambda _h, _d: PayloadReply(meta={"ok": True}))
        fabric.op_hook = lambda k, *_a: (time.sleep(0.20), None)[1] if k == "write" else None
        with pytest.raises(TransferTimeout):
            await cli2.request(
                peer2,
                RequestHeader(Operation.PUT, {"global_indexes": [1]}),
                send={"x": torch.full((1, 2048), 1.0, dtype=torch.float32)},
            )
        fabric.op_hook = None
        await asyncio.sleep(0.06)
        assert srv2.fatal_error is None
        assert srv2._server is not None and srv2._server.isolated_window_count == 0
    finally:
        cli2.shutdown()
        srv2.shutdown()


@pytest.mark.asyncio
async def test_slow_unpack_get_timeout_settles_next_ready_with_zero_isolation(monkeypatch):
    """Slow GET unpack exceeding deadline after non-final WindowAck settles in-flight next Ready cleanly."""
    fabric = FakeRdmaFabric()
    tensor = torch.arange(48 * 1024, dtype=torch.float32)  # 192 KiB -> 3x 64 KiB chunks
    srv_fatals: list[str] = []

    srv = _te(
        "srv-slow-unpack",
        fabric,
        buffer_pool_bytes=64 * 1024,
        max_chunk_bytes=64 * 1024,
        inline_threshold_bytes=0,
        request_timeout_s=1.0,
        confirm_grace_timeout_s=0.5,
        on_fatal=srv_fatals.append,
    )
    cli = _te(
        "cli-slow-unpack",
        fabric,
        buffer_pool_bytes=128 * 1024,
        max_chunk_bytes=64 * 1024,
        inline_threshold_bytes=0,
        request_timeout_s=0.15,
    )
    try:
        peer = srv.listen(handle=lambda _h, _d: PayloadReply(payload={"x": tensor}), address="127.0.0.1")
        cli.start_client()

        orig_consume = PayloadAssembler.consume_slice
        orig_srv_write = _mooncake_server.write_signaling_frame
        ready2_sent = threading.Event()
        ready_cnt = [0]

        async def _notify_ready2(writer, msg, *, check_before_wire=None, on_wire=None):
            await orig_srv_write(writer, msg, check_before_wire=check_before_wire, on_wire=on_wire)
            if isinstance(msg, WindowReady):
                ready_cnt[0] += 1
                if ready_cnt[0] == 2:
                    ready2_sent.set()

        slow_once = [True]

        def _slow_unpack(self, mv, stream_offset, length):
            if slow_once[0] and stream_offset == 0:
                slow_once[0] = False
                assert ready2_sent.wait(timeout=2.0)
                time.sleep(0.22)
            return orig_consume(self, mv, stream_offset, length)

        monkeypatch.setattr(_mooncake_server, "write_signaling_frame", _notify_ready2)
        monkeypatch.setattr(PayloadAssembler, "consume_slice", _slow_unpack)

        with pytest.raises(TransferTimeout) as exc_info:
            await cli.request(peer, RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["x"]}))
        assert exc_info.value.transient is False
        await asyncio.sleep(0.05)
        assert srv._server is not None and srv._server.isolated_window_count == 0
        assert srv_fatals == [] and srv.fatal_error is None
        assert cli.buffer_pool is not None and cli.buffer_pool.active_slots == 0

        monkeypatch.setattr(_mooncake_server, "write_signaling_frame", orig_srv_write)
        monkeypatch.setattr(PayloadAssembler, "consume_slice", orig_consume)
        ok = await cli.request(peer, RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["x"]}))
        assert ok.payload is not None
        torch.testing.assert_close(ok.payload["x"], tensor)
    finally:
        cli.shutdown()
        srv.shutdown()


@pytest.mark.asyncio
async def test_unconfirmed_rdma_failure_poisons_client_and_isolates_su_window_until_cap():
    """Native TE failure poisons client slot and enters sticky fatal; SU isolates & replaces until cap."""
    with _reap_test_retained_arenas():
        # 1. Failed client WRITE -> Client A poisons slot & enters fatal; SU isolates window #1 & serves Client B.
        fabric = FakeRdmaFabric()
        srv_fatals: list[str] = []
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
            max_chunk_bytes=32 * 1024,
            inline_threshold_bytes=0,
            confirm_grace_timeout_s=0.3,
            max_isolated_windows=2,
            on_fatal=srv_fatals.append,
        )
        cli_a = _te("cli-a", fabric, buffer_pool_bytes=64 * 1024, max_chunk_bytes=32 * 1024, inline_threshold_bytes=0)
        cli_b = _te("cli-b", fabric, buffer_pool_bytes=64 * 1024, max_chunk_bytes=32 * 1024, inline_threshold_bytes=0)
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
            assert cli_a.buffer_pool is not None
            assert cli_a.buffer_pool.poisoned_slots == 1
            assert cli_a.buffer_pool.poisoned is True
            with pytest.raises(TransferError, match="fatal"):
                await cli_a.request(peer, RequestHeader(Operation.GET, {"global_indexes": [11], "fields": ["x"]}))

            await asyncio.sleep(0.06)
            assert srv.fatal_error is None and srv_fatals == []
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
        finally:
            cli_a.shutdown()
            cli_b.shutdown()
            srv.shutdown()
        # Only the clean replacement window (addr_1) is unregistered; poisoned addr_0 stays pinned.
        assert srv_engine is not None and srv_engine.unregister_calls == [addr_1]

        # 2. Failed client READ -> poisons client slot; SU isolates & replaces cleanly.
        fabric2 = FakeRdmaFabric()
        srv2 = _te(
            "srv-r-iso", fabric2, buffer_pool_bytes=64 * 1024, max_chunk_bytes=32 * 1024, inline_threshold_bytes=0
        )
        cli_r = _te(
            "cli-r-err", fabric2, buffer_pool_bytes=64 * 1024, max_chunk_bytes=32 * 1024, inline_threshold_bytes=0
        )
        cli_r.start_client()
        try:
            peer2 = srv2.listen(
                handle=lambda _h, _d: PayloadReply(payload={"x": torch.ones(1, 2048, dtype=torch.float32)})
            )
            r_addr_0 = srv2._server.window_address  # type: ignore[union-attr]
            fabric2.op_hook = lambda k, *_a: -12 if k == "read" else None
            with pytest.raises(TransferError, match="fatal"):
                await cli_r.request(peer2, RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["x"]}))
            assert cli_r.fatal_error is not None
            assert cli_r.buffer_pool is not None and cli_r.buffer_pool.poisoned_slots == 1
            await asyncio.sleep(0.06)
            assert srv2.fatal_error is None
            assert srv2._server.isolated_window_count == 1  # type: ignore[union-attr]
            assert srv2._server.window_address != r_addr_0  # type: ignore[union-attr]
        finally:
            cli_r.shutdown()
            srv2.shutdown()

        # 3. Exceeding max_isolated_windows on grace expiry -> SU enters fatal and pins all windows.
        fabric3 = FakeRdmaFabric()
        srv3_fatals: list[str] = []
        srv3 = _te(
            "srv-grace-cap",
            fabric3,
            buffer_pool_bytes=64 * 1024,
            max_chunk_bytes=32 * 1024,
            inline_threshold_bytes=0,
            request_timeout_s=0.08,
            confirm_grace_timeout_s=0.08,
            max_isolated_windows=1,
            on_fatal=srv3_fatals.append,
        )
        srv3_engine: FakeTransferEngine | None = None
        try:
            peer3 = srv3.listen(handle=lambda _h, _d: PayloadReply(meta={"ok": True}))
            srv3_engine = srv3.engine  # type: ignore[assignment]
            plan = prepare_payload_plan({"x": torch.full((1, 2048), 1.0, dtype=torch.float32)})
            addr3 = peer3.address
            try:
                seen_addrs: list[int] = []
                for idx in (11, 12):
                    r, w = await asyncio.open_connection(addr3["host"], addr3["port"])
                    try:
                        await write_signaling_frame(
                            w,
                            PutReq(
                                operation="PUT",
                                params=encode_control_object({"global_indexes": [idx]}),
                                stream_meta=plan.layout,
                                total_bytes=plan.total_bytes,
                                deadline_s=0.08,
                            ),
                        )
                        ready = await read_signaling_frame(r)
                        assert isinstance(ready, WindowReady)
                        seen_addrs.append(ready.addr)
                        await asyncio.sleep(0.24)
                    finally:
                        w.close()
                        await w.wait_closed()
                assert seen_addrs[0] != seen_addrs[1]
                assert srv3.fatal_error is not None and len(srv3_fatals) == 1
            finally:
                plan.close()
        finally:
            srv3.shutdown()
        assert srv3_engine is not None and srv3_engine.unregister_calls == []


@pytest.mark.asyncio
async def test_stale_foreign_lease_rejected_and_stalled_su_shutdown_pins_engine(monkeypatch):
    """Foreign/stale WindowAck gets ErrorResp; SU shutdown with stalled signaling thread pins arena and engine."""
    with _reap_test_retained_arenas():
        fabric = FakeRdmaFabric()
        srv = _te(
            "srv-stalled-shut",
            fabric,
            buffer_pool_bytes=64 * 1024,
            max_chunk_bytes=32 * 1024,
            inline_threshold_bytes=0,
            request_timeout_s=5.0,
            confirm_grace_timeout_s=5.0,
        )
        peer = srv.listen(handle=lambda _h, _d: PayloadReply(payload={"x": torch.ones(1, 2048, dtype=torch.float32)}))
        addr = peer.address

        # Foreign / unknown lease_id receives ErrorResp without affecting the server.
        r_bad, w_bad = await asyncio.open_connection(addr["host"], addr["port"])
        try:
            await write_signaling_frame(w_bad, WindowAck(lease_id=999999, written_len=0, is_last=True, abort=False))
            resp = await read_signaling_frame(r_bad)
            assert isinstance(resp, ErrorResp) and "Unknown or foreign lease_id" in resp.message
        finally:
            w_bad.close()
            await w_bad.wait_closed()

        # Stall signaling thread after sending WindowReady, then shut down with a short join timeout.
        orig_write = _mooncake_server.write_signaling_frame
        resume_send = threading.Event()
        stalled_once = [True]

        async def _stall_after_ready(writer, msg, *, check_before_wire=None, on_wire=None):
            await orig_write(writer, msg, check_before_wire=check_before_wire, on_wire=on_wire)
            if isinstance(msg, WindowReady) and stalled_once[0]:
                stalled_once[0] = False
                resume_send.wait(timeout=5.0)

        monkeypatch.setattr(_mooncake_server, "write_signaling_frame", _stall_after_ready)
        srv_engine = srv.engine
        assert srv_engine is not None
        engine_ref = weakref.ref(srv_engine)
        sig_thread = srv._server._thread  # type: ignore[union-attr]
        assert sig_thread is not None

        r_raw, w_raw = await asyncio.open_connection(addr["host"], addr["port"])
        try:
            await write_signaling_frame(
                w_raw,
                GetReq(params=encode_control_object({"global_indexes": [0], "fields": ["x"]})),
            )
            ready = await read_signaling_frame(r_raw)
            assert isinstance(ready, WindowReady)

            orig_join = threading.Thread.join
            monkeypatch.setattr(
                threading.Thread,
                "join",
                lambda self, timeout=None: orig_join(self, timeout=0.05 if self is sig_thread else timeout),
            )
            before_retained = len(bp._RETAINED_ARENAS)
            srv.shutdown()

            assert sig_thread.is_alive()
            assert srv_engine.unregister_calls == []
            assert len(bp._RETAINED_ARENAS) == before_retained + 1

            # _unregister closure retained in _RETAINED_ARENAS must keep engine alive across GC.
            fabric._segments.clear()
            del srv_engine
            del srv
            gc.collect()
            assert engine_ref() is not None
        finally:
            resume_send.set()
            w_raw.close()
            await w_raw.wait_closed()
            sig_thread.join(timeout=3.0)
            assert not sig_thread.is_alive()


# =============================================================================
# 5. End-to-End SimpleStorageManager & Real Mooncake TCP Loopback
# =============================================================================


@pytest.mark.asyncio
async def test_end_to_end_manager_retry_missing_key_sibling_isolation_and_no_replay(monkeypatch):
    """Real SimpleStorageUnit + Manager: connect retry, sibling missing-key isolation, and non-replayed PUT."""
    fabric = FakeRdmaFabric()
    monkeypatch.setattr("transfer_queue.storage.simple_storage.get_node_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr(mooncake_te, "_default_mooncake_engine_factory", lambda: FakeTransferEngine(fabric))

    unit_cls = SimpleStorageUnit.__ray_metadata__.modified_class
    unit_cfg = _make_unit_config(
        buffer_pool_bytes=2 * 1024 * 1024,
        max_chunk_bytes=512 * 1024,
        inline_threshold_bytes=0,
        request_timeout_s=0.35,
    )
    units = [unit_cls(unit_cfg) for _ in range(2)]
    manager: AsyncSimpleStorageManager | None = None
    try:
        zmq_info = {f"su#{i}": u.get_zmq_server_info() for i, u in enumerate(units)}
        payload_peers = {u.get_zmq_server_info().id: u.get_payload_peer_info() for u in units}
        mgr_cfg = OmegaConf.create(
            {
                "zmq_info": zmq_info,
                "payload_peers": payload_peers,
                "payload_transfer": unit_cfg["payload_transfer"],
                "client_name": "e2e-mgr",
            },
            flags={"allow_objects": True},
        )
        ctrl_info = ZMQServerInfo(role=Role.CONTROLLER, id="ctrl-0", ip="127.0.0.1", ports={"x": "1"})
        with patch.object(AsyncSimpleStorageManager, "_connect_to_controller", lambda _self: None):
            manager = AsyncSimpleStorageManager(controller_info=ctrl_info, config=mgr_cfg)
        manager.notify_data_update = AsyncMock(return_value=True)
        assert isinstance(manager.payload_transfer, MooncakeTEPayloadTransfer)

        # 1. Transient connect error retries cleanly and delivers full dense/object payload.
        connect_attempts = 0
        orig_open = asyncio.open_connection

        async def _flaky_once(host, port, **kwargs):
            nonlocal connect_attempts
            connect_attempts += 1
            if connect_attempts == 1:
                raise ConnectionRefusedError("transient connect refused")
            return await orig_open(host, port, **kwargs)

        td = TensorDict(
            {
                "input_ids": torch.arange(8 * 128, dtype=torch.int64).view(8, 128),
                "scores": torch.linspace(0.0, 1.0, 8),
                "prompt": np.array([f"p-{i}" for i in range(8)], dtype=object),
            },
            batch_size=8,
        )
        meta = BatchMeta(
            global_indexes=list(range(8)),
            partition_ids=["p0"] * 8,
            field_schema=extract_field_schema(td),
            production_status=np.ones(8, dtype=np.int8),
        )
        with (
            patch.object(ssm, "TQ_SIMPLE_STORAGE_MAX_ATTEMPTS", 3),
            patch.object(asyncio, "open_connection", _flaky_once),
        ):
            await manager.put_data(td, meta)
        assert connect_attempts >= 3

        got = await manager.get_data(meta)
        torch.testing.assert_close(torch.stack(list(got["input_ids"].unbind())), td["input_ids"])
        torch.testing.assert_close(got["scores"], td["scores"])
        assert list(got["prompt"]) == [f"p-{i}" for i in range(8)]

        # 2. Missing key on SU 1 while SU 0 has an active RDMA READ must NOT cancel SU 0 or fatal the client.
        read_entered = threading.Event()
        release_read = threading.Event()
        orig_exec = fabric.execute_op

        def _hold_first_read(op, *args, **kwargs):
            if op == "read" and not read_entered.is_set():
                read_entered.set()
                release_read.wait(timeout=2.0)
            return orig_exec(op, *args, **kwargs)

        monkeypatch.setattr(fabric, "execute_op", _hold_first_read)
        releaser = threading.Thread(
            target=lambda: (read_entered.wait(timeout=2.0), time.sleep(0.05), release_read.set())
        )
        releaser.start()

        # Index 0 exists on SU 0; index 999 is missing on SU 1.
        both_meta = BatchMeta(
            global_indexes=[0, 999],
            partition_ids=["p0", "p0"],
            field_schema={"input_ids": meta.field_schema["input_ids"]},
            production_status=np.ones(2, dtype=np.int8),
        )
        with pytest.raises(StorageKeyNotFoundError):
            await manager.get_data(both_meta)
        releaser.join(timeout=3.0)
        monkeypatch.setattr(fabric, "execute_op", orig_exec)

        assert manager.payload_transfer.fatal_error is None
        assert (
            manager.payload_transfer.buffer_pool is not None and manager.payload_transfer.buffer_pool.active_slots == 0
        )
        assert units[0].payload_transfer._server.isolated_window_count == 0  # type: ignore[union-attr]

        # 3. Post-PutCommit timeout does NOT replay PUT (strictly 1 commit attempt).
        put_calls = 0
        release_slow = threading.Event()
        orig_handle = units[0]._handle_payload

        def _slow_put(header, data):
            nonlocal put_calls
            if header.operation == Operation.PUT:
                put_calls += 1
                release_slow.wait(timeout=2.0)
            return orig_handle(header, data)

        units[0].payload_transfer._server._handle = _slow_put  # type: ignore[union-attr]
        single_td = TensorDict({"input_ids": torch.ones(1, 128, dtype=torch.int64)}, batch_size=1)
        single_meta = BatchMeta(
            global_indexes=[0],
            partition_ids=["p0"],
            field_schema=extract_field_schema(single_td),
            production_status=np.ones(1, dtype=np.int8),
        )
        with (
            patch.object(ssm, "TQ_SIMPLE_STORAGE_MAX_ATTEMPTS", 3),
            patch.object(manager, "_diagnose_storage_unit", AsyncMock(return_value="diag")),
            pytest.raises(StorageUnitTimeout),
        ):
            await manager.put_data(single_td, single_meta)
        release_slow.set()
        await asyncio.sleep(0.05)
        assert put_calls == 1
        units[0].payload_transfer._server._handle = orig_handle  # type: ignore[union-attr]
    finally:
        if manager is not None:
            manager.close()
        for u in units:
            u.shutdown()


@pytest.mark.skipif(not _HAS_MOONCAKE, reason="mooncake.engine.TransferEngine not installed")
@pytest.mark.asyncio
async def test_real_mooncake_tcp_loopback_multi_su_mixed_end_to_end():
    """Integration test against real mooncake.engine.TransferEngine: multi-SU mixed ops and tight-pool cross-GET."""
    stored_by_su: list[dict[int, dict[str, Any]]] = [{}, {}]
    locks = [threading.Lock(), threading.Lock()]

    def make_handler(su_idx: int):
        def handle(header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
            idx = header.params["global_indexes"][0]
            with locks[su_idx]:
                if header.operation == Operation.PUT and data is not None:
                    stored_by_su[su_idx][idx] = data
                    return PayloadReply(meta={"ok": True})
                return PayloadReply(payload=stored_by_su[su_idx][idx])

        return handle

    servers = [
        MooncakeTEPayloadTransfer(
            MooncakeTEConfig(
                owner_id=f"real-srv-{i}",
                protocol="tcp",
                local_hostname="127.0.0.1:12345",
                buffer_pool_bytes=256 * 1024,
                max_chunk_bytes=64 * 1024,
                inline_threshold_bytes=64 * 1024,
            )
        )
        for i in range(2)
    ]
    clients = [
        MooncakeTEPayloadTransfer(
            MooncakeTEConfig(
                owner_id=f"real-cli-{i}",
                protocol="tcp",
                local_hostname="127.0.0.1:12346",
                buffer_pool_bytes=128 * 1024,
                max_chunk_bytes=128 * 1024,
                inline_threshold_bytes=64 * 1024,
                request_timeout_s=5.0,
            )
        )
        for i in range(2)
    ]
    for c in clients:
        c.start_client()
    try:
        peers = [srv.listen(handle=make_handler(i)) for i, srv in enumerate(servers)]
        for srv, peer in zip(servers, peers, strict=True):
            assert peer.address["protocol"] == "tcp"
            assert peer.address["segment"] == f"127.0.0.1:{srv.engine.get_rpc_port()}"  # type: ignore[union-attr]
            assert srv.buffer_pool is not None and srv.buffer_pool.capacity_bytes == 64 * 1024
            assert srv.buffer_pool.active_slots == 1

        small = {"x": torch.tensor([1, 2, 3], dtype=torch.int64), "s": ["hi"]}
        large = {"x": torch.arange(32 * 1024, dtype=torch.float32)}  # 128 KiB
        await asyncio.gather(
            clients[0].request(peers[0], RequestHeader(Operation.PUT, {"global_indexes": [0]}), send=small),
            clients[0].request(peers[0], RequestHeader(Operation.PUT, {"global_indexes": [1]}), send=large),
            clients[1].request(peers[1], RequestHeader(Operation.PUT, {"global_indexes": [1]}), send=large),
        )

        replies = await asyncio.wait_for(
            asyncio.gather(
                clients[0].request(peers[0], RequestHeader(Operation.GET, {"global_indexes": [1], "fields": ["x"]})),
                clients[1].request(peers[1], RequestHeader(Operation.GET, {"global_indexes": [1], "fields": ["x"]})),
                clients[0].request(peers[1], RequestHeader(Operation.GET, {"global_indexes": [1], "fields": ["x"]})),
                clients[1].request(peers[0], RequestHeader(Operation.GET, {"global_indexes": [1], "fields": ["x"]})),
            ),
            timeout=5.0,
        )
        for rep in replies:
            assert rep.payload is not None
            torch.testing.assert_close(rep.payload["x"], large["x"])
        for c in clients:
            assert c.buffer_pool is not None and c.buffer_pool.active_slots == 0
    finally:
        for c in clients:
            c.shutdown()
        for srv in servers:
            srv.shutdown()
