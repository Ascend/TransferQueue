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

"""Contract, fault-injection, and real NIXL/UCX integration tests for NixlPayloadTransfer."""

from __future__ import annotations

import asyncio
import ctypes
import gc
import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import msgspec
import pytest
import torch
from tensordict import NonTensorStack

from transfer_queue.client import TransferQueueClient
from transfer_queue.storage.payload_transfer import (
    DirectTensorDestination,
    NixlPayloadTransfer,
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    PayloadTransferFactory,
    RequestHeader,
    StorageRejected,
    TransferError,
    TransferTimeout,
)
from transfer_queue.storage.payload_transfer import buffer_pool as bp
from transfer_queue.storage.payload_transfer.codec import prepare_payload_plan
from transfer_queue.storage.payload_transfer.direct_get import Column
from transfer_queue.storage.payload_transfer.nixl import server as nixl_server
from transfer_queue.storage.payload_transfer.nixl import transfer as nixl_transfer
from transfer_queue.storage.payload_transfer.nixl import utils as nixl_utils
from transfer_queue.storage.payload_transfer.signaling import (
    PutReq,
    WindowReady,
    _decode_message,
    _encode_message,
    read_signaling_frame,
    write_signaling_frame,
)
from transfer_queue.utils import affinity_utils
from transfer_queue.utils.affinity_utils import LocalAffinityPlan
from transfer_queue.utils.enum_utils import Role
from transfer_queue.utils.rdma_utils import RdmaDeviceInfo
from transfer_queue.utils.serial_utils import encode_bytes
from transfer_queue.utils.zmq_utils import ZMQServerInfo


@contextmanager
def _reap_test_retained_arenas():
    """Clean up arenas intentionally pinned during fault-injection tests so test RSS stays bounded."""
    with bp._RETAINED_ARENAS_LOCK:
        before = len(bp._RETAINED_ARENAS)
    try:
        yield
    finally:
        with bp._RETAINED_ARENAS_LOCK:
            new_entries = bp._RETAINED_ARENAS[before:]
            del bp._RETAINED_ARENAS[before:]
        for mm, view, _unreg in new_entries:
            if view is not None:
                try:
                    view.release()
                except Exception:
                    pass
            try:
                mm.close()
            except Exception:
                pass


def _probe_real_nixl_ucx() -> bool:
    """Return True when real ``nixl`` with the ``UCX`` plugin is importable and usable."""
    try:
        from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t

        cfg = nixl_agent_config(
            backends=["UCX"],
            enable_prog_thread=True,
            enable_listen_thread=False,
            sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_STRICT,
        )
        ag = nixl_agent("tq_probe_ucx_availability", cfg)
        return "UCX" in getattr(ag, "backends", {})
    except Exception:
        return False


_HAS_REAL_NIXL_UCX = _probe_real_nixl_ucx()


@dataclass
class _FakeXferHandle:
    handle_id: int
    operation: str
    local_ptr: int
    remote_ptr: int
    length: int
    remote_agent: str
    state: str = "NEW"
    polls_remaining: int = 0
    final_state: str = "DONE"
    committed: bool = False
    released: bool = False


class FakeNixlFabric:
    """In-process simulated NIXL/UCX fabric enforcing metadata snapshots, bounds, and handle states."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._agents: dict[str, FakeNixlAgent] = {}
        self.ops: list[tuple[str, str, str, int, int]] = []
        # Optional hook: (op, initiator, remote_agent, local_ptr, remote_ptr, length) -> dict | None
        # Supported keys: "polls_remaining" (int), "final_state" (str), "stuck_proc" (bool), "raise" (Exception)
        self.op_hook: Any = None
        self.return_bytes_agent_name: bool = True

    def factory(self, agent_name: str, cfg: nixl_utils.NixlSettings) -> FakeNixlAgent:
        agent = FakeNixlAgent(self, agent_name, list(cfg.backends))
        with self._lock:
            self._agents[agent_name] = agent
        return agent

    def get_agent(self, name: str) -> FakeNixlAgent | None:
        with self._lock:
            return self._agents.get(name)


class FakeNixlAgent:
    """Strict in-process implementation of ``NixlAgentProtocol``."""

    def __init__(self, fabric: FakeNixlFabric, name: str, backends: list[str]) -> None:
        self.fabric = fabric
        self.name = name
        self.backends = list(backends)
        self.seen_ucx_net_devices = os.environ.get("UCX_NET_DEVICES")
        self.seen_roce_reachability_mode = os.environ.get("UCX_IB_ROCE_REACHABILITY_MODE")
        self._lock = threading.Lock()
        self._next_reg_id = 1
        self._next_handle_id = 1
        self._registrations: dict[int, tuple[int, int]] = {}  # reg_id -> (ptr, size)
        self._remote_regions: dict[str, list[tuple[int, int]]] = {}
        self._handles: dict[int, _FakeXferHandle] = {}
        self.register_calls: list[tuple[int, int]] = []
        self.deregister_calls: list[int] = []
        self.add_remote_calls: list[str] = []
        self.remove_remote_calls: list[str] = []
        self.released_handles: list[int] = []

    def _contains(self, ptr: int, length: int) -> bool:
        return any(base <= ptr and ptr + length <= base + size for base, size in self._registrations.values())

    def _remote_contains(self, remote_agent: str, ptr: int, length: int) -> bool:
        regions = self._remote_regions.get(remote_agent)
        if not regions:
            return False
        return any(base <= ptr and ptr + length <= base + size for base, size in regions)

    def register_memory(self, descs: Any, mem_type: str, backends: list[str] | None = None) -> int:
        assert mem_type == "DRAM"
        assert len(descs) == 1
        ptr, size, _dev_id, _info = descs[0]
        with self._lock:
            reg_id = self._next_reg_id
            self._next_reg_id += 1
            self._registrations[reg_id] = (int(ptr), int(size))
            self.register_calls.append((int(ptr), int(size)))
            return reg_id

    def deregister_memory(self, reg: Any, backends: list[str] | None = None) -> None:
        with self._lock:
            entry = self._registrations.pop(int(reg), None)
            if entry is None:
                raise RuntimeError(f"Unknown registration handle: {reg}")
            self.deregister_calls.append(entry[0])

    def get_agent_metadata(self) -> bytes:
        with self._lock:
            payload = {
                "agent": self.name,
                "backends": self.backends,
                "regions": [[ptr, size] for ptr, size in self._registrations.values()],
            }
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def add_remote_agent(self, metadata: bytes) -> str | bytes:
        parsed = json.loads(metadata.decode("utf-8"))
        peer_name = str(parsed["agent"])
        regions = [(int(p), int(s)) for p, s in parsed["regions"]]
        with self._lock:
            if peer_name in self._remote_regions:
                raise RuntimeError(f"NIXL_ERR_NOT_ALLOWED: remote agent {peer_name!r} already loaded")
            self._remote_regions[peer_name] = regions
            self.add_remote_calls.append(peer_name)
        return peer_name.encode("utf-8") if self.fabric.return_bytes_agent_name else peer_name

    def remove_remote_agent(self, agent_name: str) -> None:
        with self._lock:
            active = [h for h in self._handles.values() if h.remote_agent == agent_name and not h.released]
            if active:
                raise RuntimeError(f"Cannot remove remote agent {agent_name!r} with active transfer handles")
            if agent_name not in self._remote_regions:
                raise RuntimeError(f"Unknown remote agent {agent_name!r}")
            self._remote_regions.pop(agent_name)
            self.remove_remote_calls.append(agent_name)

    def get_xfer_descs(self, descs: Any, mem_type: str) -> list[tuple[int, int, int]]:
        assert mem_type == "DRAM"
        return [(int(ptr), int(length), int(dev_id)) for ptr, length, dev_id in descs]

    def initialize_xfer(
        self,
        operation: str,
        local_descs: Any,
        remote_descs: Any,
        remote_agent: str,
        backends: list[str] | None = None,
    ) -> _FakeXferHandle:
        if operation not in {"WRITE", "READ"}:
            raise ValueError(f"Unsupported NIXL op: {operation}")
        assert len(local_descs) == 1 and len(remote_descs) == 1
        local_ptr, local_len, _ = local_descs[0]
        remote_ptr, remote_len, _ = remote_descs[0]
        assert local_len == remote_len

        target = self.fabric.get_agent(remote_agent)
        if target is None:
            raise RuntimeError(f"Unknown target NIXL agent {remote_agent!r}")
        with self._lock:
            if not self._contains(local_ptr, local_len):
                raise RuntimeError(f"Unregistered local buffer ({hex(local_ptr)}, len={local_len})")
            if not self._remote_contains(remote_agent, remote_ptr, remote_len):
                raise RuntimeError(
                    f"Remote address ({hex(remote_ptr)}, len={remote_len}) not in loaded metadata for {remote_agent!r}"
                )
            hid = self._next_handle_id
            self._next_handle_id += 1
            handle = _FakeXferHandle(
                handle_id=hid,
                operation=operation,
                local_ptr=local_ptr,
                remote_ptr=remote_ptr,
                length=local_len,
                remote_agent=remote_agent,
            )
            self._handles[hid] = handle
        with target._lock:
            if not target._contains(remote_ptr, remote_len):
                raise RuntimeError(f"Unregistered remote buffer ({hex(remote_ptr)}, len={remote_len})")
        return handle

    def _commit_if_done(self, handle: _FakeXferHandle) -> None:
        if handle.committed or handle.state != "DONE":
            return
        target = self.fabric.get_agent(handle.remote_agent)
        assert target is not None
        with self._lock:
            assert self._contains(handle.local_ptr, handle.length)
        with target._lock:
            assert target._contains(handle.remote_ptr, handle.length)
        if handle.operation == "WRITE":
            ctypes.memmove(handle.remote_ptr, handle.local_ptr, handle.length)
        else:
            ctypes.memmove(handle.local_ptr, handle.remote_ptr, handle.length)
        handle.committed = True
        with self.fabric._lock:
            self.fabric.ops.append(
                (handle.operation.lower(), self.name, handle.remote_agent, handle.remote_ptr, handle.length)
            )

    def transfer(self, handle: _FakeXferHandle) -> str:
        spec = None
        if self.fabric.op_hook is not None:
            spec = self.fabric.op_hook(
                handle.operation, self, handle.remote_agent, handle.local_ptr, handle.remote_ptr, handle.length
            )
        if isinstance(spec, dict):
            if "raise" in spec:
                raise spec["raise"]
            if spec.get("stuck_proc"):
                handle.polls_remaining = 10**9
                handle.state = "PROC"
                return "PROC"
            handle.polls_remaining = int(spec.get("polls_remaining", 0))
            handle.final_state = str(spec.get("final_state", "DONE"))
            if handle.polls_remaining > 0:
                handle.state = "PROC"
                return "PROC"
            handle.state = handle.final_state
            self._commit_if_done(handle)
            return handle.state

        handle.state = "DONE"
        self._commit_if_done(handle)
        return "DONE"

    def check_xfer_state(self, handle: _FakeXferHandle) -> str:
        if handle.state != "PROC":
            return handle.state
        if handle.polls_remaining > 0:
            handle.polls_remaining -= 1
        if handle.polls_remaining > 0:
            return "PROC"
        handle.state = handle.final_state
        self._commit_if_done(handle)
        return handle.state

    def release_xfer_handle(self, handle: _FakeXferHandle) -> None:
        if handle.state == "PROC":
            raise AssertionError("Illegal release_xfer_handle() while transfer handle is still in PROC state")
        with self._lock:
            handle.released = True
            self._handles.pop(handle.handle_id, None)
            self.released_handles.append(handle.handle_id)


def _nixl(
    owner_id: str,
    fabric: FakeNixlFabric,
    *,
    buffer_pool_bytes: int = 256 * 1024,
    client_buffer_bytes: int | None = None,
    server_buffer_bytes: int = 64 * 1024,
    inline_threshold_bytes: int = 1024,
    request_timeout_s: float = 5.0,
    confirm_grace_timeout_s: float = 1.0,
    backends: list[str] | None = None,
    devices: str | None = None,
) -> NixlPayloadTransfer:
    cfg: dict[str, Any] = {
        "local_hostname": "127.0.0.1",
        "client_buffer_pool_bytes": buffer_pool_bytes,
        "server_buffer_bytes": server_buffer_bytes,
        "inline_threshold_bytes": inline_threshold_bytes,
        "request_timeout_s": request_timeout_s,
        "confirm_grace_timeout_s": confirm_grace_timeout_s,
    }
    if client_buffer_bytes is not None:
        cfg["client_buffer_bytes"] = client_buffer_bytes
    if backends is not None:
        cfg["backends"] = backends
    if devices is not None:
        cfg["devices"] = devices
    return NixlPayloadTransfer(owner_id=owner_id, config=cfg, agent_factory=fabric.factory)


async def _drop_exposed_put_window(peer: PayloadPeerInfo, tensor: torch.Tensor, *, confirm_grace_s: float) -> None:
    """Open a raw signaling connection, trigger WindowReady, then drop TCP without WindowAck."""
    plan = prepare_payload_plan({"t": tensor})
    try:
        stream_meta, total_bytes = plan.layout, plan.total_bytes
    finally:
        plan.close()
    reader, writer = await asyncio.open_connection(peer.address["host"], peer.address["port"])
    await write_signaling_frame(
        writer,
        PutReq(
            operation="PUT",
            params=encode_bytes({"key": "rogue"}),
            stream_meta=stream_meta,
            total_bytes=total_bytes,
            deadline_s=2.0,
            confirm_grace_s=confirm_grace_s,
        ),
    )
    ready = await read_signaling_frame(reader)
    assert isinstance(ready, WindowReady) and ready.remote_meta is not None
    writer.close()
    await writer.wait_closed()


# =============================================================================
# 1. Factory Contract, Wire Compatibility, and UCX Device / Env Scoping
# =============================================================================


@pytest.mark.asyncio
async def test_factory_wire_compat_and_peer_diagnostics():
    """Factory creates NIXL endpoints, enforces backend overlap, and keeps WindowReady wire compatibility."""
    fabric = FakeNixlFabric()
    srv_cfg = {
        "payload_transfer": {
            "backend": "nixl",
            "nixl": {
                "backends": ["UCX"],
                "local_hostname": "127.0.0.1",
                "server_buffer_bytes": 64 * 1024,
                "client_buffer_pool_bytes": 128 * 1024,
            },
        }
    }
    srv = PayloadTransferFactory.create_server(owner_id="su-factory", config=srv_cfg, agent_factory=fabric.factory)
    assert isinstance(srv, NixlPayloadTransfer)
    assert srv.supports_direct_get is True

    cli: NixlPayloadTransfer | None = None
    try:
        peer = srv.listen(handle=lambda h, d: PayloadReply(meta={"ok": True}))
        cli = PayloadTransferFactory.create_client(
            owner_id="cli-factory", config=srv_cfg, peers={"su-0": peer}, agent_factory=fabric.factory
        )
        assert isinstance(cli, NixlPayloadTransfer)
        desc = cli.describe_peer(peer)
        assert desc is not None and "nixl=127.0.0.1:" in desc and "backends=['UCX']" in desc
        assert await cli.diagnose_peer(peer) == "nixl_sig=up"

        # IPv6 peer formatting brackets the host.
        ipv6_peer = PayloadPeerInfo(
            backend="nixl", address={"host": "::1", "port": 12345, "agent": "a", "backends": ["UCX"]}
        )
        ipv6_desc = cli.describe_peer(ipv6_peer)
        assert ipv6_desc is not None and "nixl=[::1]:12345" in ipv6_desc

        # Incompatible NIXL plugin list fails fast at client startup.
        bad_cfg = {"payload_transfer": {"backend": "nixl", "nixl": {"backends": ["GDS"]}}}
        with pytest.raises(ValueError, match="NIXL backend mismatch"):
            PayloadTransferFactory.create_client(
                owner_id="cli-bad", config=bad_cfg, peers={"su-0": peer}, agent_factory=fabric.factory
            )

        # Rolling-upgrade wire compatibility: omit remote_meta when None (9-tuple), include when set (10-tuple).
        w_none = WindowReady(lease_id=1, segment="s", addr=4096, window_len=1024)
        assert len(msgspec.msgpack.decode(_encode_message(w_none))) == 9
        assert _decode_message(_encode_message(w_none)) == w_none
        w_meta = WindowReady(lease_id=1, segment="s", addr=4096, window_len=1024, remote_meta=b"meta")
        assert len(msgspec.msgpack.decode(_encode_message(w_meta))) == 10
        assert _decode_message(_encode_message(w_meta)) == w_meta
    finally:
        if cli is not None:
            cli.shutdown()
        srv.shutdown()

    probe = _nixl("cli-probe", fabric)
    try:
        diag = await probe.diagnose_peer(peer)
        assert diag is not None and diag.startswith("nixl_sig=down(")
    finally:
        probe.shutdown()

    with patch.dict("sys.modules", {"nixl": None, "nixl._api": None}):
        with pytest.raises(ImportError, match="NIXL is not installed"):
            nixl_utils.default_nixl_agent_factory("agent-x", nixl_utils.NixlSettings.from_config(owner_id="no-nixl"))


def test_ucx_device_formatting_affinity_and_env_scoping(tmp_path: Path, monkeypatch):
    """IB port detection, non-IB netdevs, dual-port overrides, and UCX env scoping preserve host/user settings."""
    # Port 1 is ACTIVE+Polling; port 2 is ACTIVE+LinkUp -> mlx5_0 must select :2.
    for dev, port, phys in (("mlx5_0", "1", "2: Polling"), ("mlx5_0", "2", "5: LinkUp"), ("mlx5_1", "1", "5: LinkUp")):
        pdir = tmp_path / dev / "ports" / port
        pdir.mkdir(parents=True)
        (pdir / "state").write_text("4: ACTIVE", encoding="utf-8")
        (pdir / "phys_state").write_text(phys, encoding="utf-8")

    # Non-IB netdevs ('eth0', 'lo') and 'all' must never get ':1' appended.
    assert (
        nixl_utils.format_ucx_net_devices("eth0, lo, all, mlx5_0, mlx5_1:1, mlx5_0", sys_ib_root=tmp_path)
        == "eth0,lo,all,mlx5_0:2,mlx5_1:1"
    )
    assert nixl_utils.apply_explicit_device_ports(("mlx5_0", "mlx5_1"), "mlx5_0:2") == ("mlx5_0:2", "mlx5_1")

    # affinity.enabled=false skips discovery; auto maps NUMA + NICs independently of host NUMA count.
    discover_mock = MagicMock()
    monkeypatch.setattr(nixl_transfer, "discover_rdma_devices", discover_mock)
    assert NixlPayloadTransfer.plan_server_affinity({"affinity": {"enabled": False}}) is None
    discover_mock.assert_not_called()

    fake_hcas = [
        RdmaDeviceInfo(name="mlx5_0", numa_node=0, rate_gbps=400.0),
        RdmaDeviceInfo(name="mlx5_1", numa_node=1, rate_gbps=400.0),
    ]
    monkeypatch.setattr(nixl_transfer, "discover_rdma_devices", lambda allowed_devices=None: fake_hcas)
    monkeypatch.setattr(affinity_utils, "discover_numa_cpus", lambda: {0: frozenset({0, 1}), 1: frozenset({2, 3})})
    monkeypatch.setattr(affinity_utils, "get_process_cpu_affinity", lambda: frozenset({0, 1, 2, 3}))
    plan = NixlPayloadTransfer.plan_server_affinity(
        {"affinity": {"enabled": "auto"}, "_local_rank": 1, "_local_world_size": 2}
    )
    assert plan is not None and plan.nic_devices == ("mlx5_1",)

    # Dual-port explicit ':2' is preserved even when affinity_plan carries bare 'mlx5_0'.
    fabric = FakeNixlFabric()
    monkeypatch.delenv("UCX_NET_DEVICES", raising=False)
    monkeypatch.delenv("TQ_RDMA_DEVICES", raising=False)
    srv_dual = NixlPayloadTransfer(
        owner_id="srv-dual",
        config={"local_hostname": "127.0.0.1", "devices": "mlx5_0:2", "server_buffer_bytes": 32 * 1024},
        affinity_plan=LocalAffinityPlan(numa_node=None, cpu_set=None, nic_devices=("mlx5_0",)),
        agent_factory=fabric.factory,
    )
    try:
        srv_dual.listen(handle=lambda h, d: PayloadReply(meta={"ok": True}))
        assert isinstance(srv_dual.agent, FakeNixlAgent)
        assert srv_dual.agent.seen_ucx_net_devices == "mlx5_0:2"
    finally:
        srv_dual.shutdown()

    # Client auto-discovers active RDMA HCAs when devices & UCX_NET_DEVICES are unset.
    monkeypatch.setattr(nixl_utils, "discover_rdma_devices", lambda allowed_devices=None: [fake_hcas[0]])
    orig_format = nixl_utils.format_ucx_net_devices
    monkeypatch.setattr(nixl_utils, "format_ucx_net_devices", lambda devs: orig_format(devs, sys_ib_root=tmp_path))
    cli_auto = _nixl("cli-auto-hca", fabric)
    try:
        cli_auto.start_client()
        assert isinstance(cli_auto.agent, FakeNixlAgent)
        assert cli_auto.agent.seen_ucx_net_devices == "mlx5_0:2"
    finally:
        cli_auto.shutdown()
    monkeypatch.setattr(nixl_utils, "format_ucx_net_devices", orig_format)
    monkeypatch.setattr(nixl_utils, "discover_rdma_devices", lambda allowed_devices=None: [])

    # IB/RoCE devices scope UCX_NET_DEVICES and default UCX_IB_ROCE_REACHABILITY_MODE='all', restoring afterward.
    monkeypatch.delenv("UCX_IB_ROCE_REACHABILITY_MODE", raising=False)
    monkeypatch.setenv("UCX_NET_DEVICES", "preexisting:1")
    cli = _nixl("cli-env", fabric, devices="mlx5_0:2,mlx5_1:1")
    try:
        cli.start_client()
        assert isinstance(cli.agent, FakeNixlAgent)
        assert cli.agent.seen_ucx_net_devices == "mlx5_0:2,mlx5_1:1"
        assert cli.agent.seen_roce_reachability_mode == "all"
        assert os.environ.get("UCX_NET_DEVICES") == "preexisting:1"
        assert "UCX_IB_ROCE_REACHABILITY_MODE" not in os.environ
    finally:
        cli.shutdown()

    # Explicit user UCX_IB_ROCE_REACHABILITY_MODE is honored; non-IB devices do not set it.
    monkeypatch.setenv("UCX_IB_ROCE_REACHABILITY_MODE", "route")
    monkeypatch.delenv("UCX_NET_DEVICES", raising=False)
    cli2 = _nixl("cli-env-route", fabric, devices="mlx5_1:1")
    try:
        cli2.start_client()
        assert isinstance(cli2.agent, FakeNixlAgent)
        assert cli2.agent.seen_roce_reachability_mode == "route"
        assert os.environ.get("UCX_IB_ROCE_REACHABILITY_MODE") == "route"
    finally:
        cli2.shutdown()

    monkeypatch.delenv("UCX_IB_ROCE_REACHABILITY_MODE", raising=False)
    cli3 = _nixl("cli-env-lo", fabric, devices="lo")
    try:
        cli3.start_client()
        assert isinstance(cli3.agent, FakeNixlAgent)
        assert cli3.agent.seen_ucx_net_devices == "lo"
        assert cli3.agent.seen_roce_reachability_mode is None
    finally:
        cli3.shutdown()


# =============================================================================
# 2. Inline vs Streaming RDMA, Lazy Remote Metadata, and Clean Retry
# =============================================================================


@pytest.mark.asyncio
async def test_inline_streaming_rdma_and_lazy_remote_meta(monkeypatch):
    """Inline stays off RDMA; multi-window RDMA lazily loads remote_meta once and recovers cleanly from early abort."""
    fabric = FakeNixlFabric()
    store: dict[str, dict[str, Any]] = {}

    def handle(header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        key = header.params["key"]
        if header.operation == Operation.PUT and data is not None:
            store[key] = data
            return PayloadReply(meta={"stored": key})
        if header.operation == Operation.UPDATE and data is not None:
            merge_fn = header.params["merge_fn"]
            store[key] = {k: merge_fn(store[key][k], v) for k, v in data.items()}
            return PayloadReply(meta={"updated": key})
        if key not in store:
            raise StorageRejected(f"missing {key}", missing_key=True)
        res = store[key]
        parser = header.params.get("data_parser")
        return PayloadReply(meta={"fetched": key}, payload=parser(res) if parser is not None else res)

    # client_buffer_bytes (16 KiB) < server_buffer_bytes (32 KiB) < payload (~100 KiB)
    srv = _nixl("srv-stream", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=1024)
    cli = _nixl(
        "cli-stream",
        fabric,
        buffer_pool_bytes=64 * 1024,
        client_buffer_bytes=16 * 1024,
        server_buffer_bytes=32 * 1024,
        inline_threshold_bytes=1024,
    )
    try:
        peer = srv.listen(handle=handle)
        cli.start_client()
        srv_name = srv.agent_name
        srv_agent, cli_agent = srv.agent, cli.agent
        assert isinstance(srv_agent, FakeNixlAgent) and isinstance(cli_agent, FakeNixlAgent)
        assert srv._server is not None

        # 1. Small inline PUT / UPDATE / GET: zero NIXL ops, zero metadata exchange; missing key -> StorageRejected.
        await cli.request(peer, RequestHeader(Operation.PUT, {"key": "s"}), send={"v": torch.tensor([1, 2, 3])})
        await cli.request(
            peer,
            RequestHeader(Operation.UPDATE, {"key": "s", "merge_fn": lambda old, new: old + new}),
            send={"v": torch.tensor([10, 20, 30])},
        )
        r_get = await cli.request(peer, RequestHeader(Operation.GET, {"key": "s"}))
        assert r_get.payload is not None
        torch.testing.assert_close(r_get.payload["v"], torch.tensor([11, 22, 33]))
        assert fabric.ops == [] and cli_agent.add_remote_calls == []
        with pytest.raises(StorageRejected) as exc_missing:
            await cli.request(peer, RequestHeader(Operation.GET, {"key": "nope"}))
        assert exc_missing.value.missing_key is True

        # 2. First RDMA metadata load failure aborts cleanly (no SU isolation) and retry receives remote_meta again.
        orig_add_remote = cli_agent.add_remote_agent
        fail_meta_once = True

        def _fail_first_add_remote(meta: bytes) -> str | bytes:
            nonlocal fail_meta_once
            if fail_meta_once:
                fail_meta_once = False
                raise RuntimeError("transient add_remote_agent failure")
            return orig_add_remote(meta)

        monkeypatch.setattr(cli_agent, "add_remote_agent", _fail_first_add_remote)
        large_payload = {
            "dense": torch.arange(24 * 1024, dtype=torch.float32).reshape(24, 1024),  # 96 KiB
            "nested": torch.nested.as_nested_tensor(
                [torch.arange(100, dtype=torch.int64), torch.arange(350, dtype=torch.int64)], layout=torch.jagged
            ),
            "meta_str": NonTensorStack("alpha", "beta"),
        }
        with pytest.raises(TransferError):
            await cli.request(peer, RequestHeader(Operation.PUT, {"key": "big"}), send=large_payload)
        assert srv._server.isolated_buffer_count == 0
        assert cli.fatal_error is None

        # 3. Retry + multi-window streaming RDMA with multi-poll PROC transitions and custom data_parser.
        fabric.op_hook = lambda *_args: {"polls_remaining": 2, "final_state": "DONE"}
        await cli.request(peer, RequestHeader(Operation.PUT, {"key": "big"}), send=large_payload)
        got = await cli.request(peer, RequestHeader(Operation.GET, {"key": "big"}))
        assert got.payload is not None
        torch.testing.assert_close(got.payload["dense"], large_payload["dense"])
        for a, b in zip(got.payload["nested"].unbind(), large_payload["nested"].unbind(), strict=True):
            torch.testing.assert_close(a, b)
        assert got.payload["meta_str"].tolist() == ["alpha", "beta"]

        got_parsed = await cli.request(
            peer,
            RequestHeader(Operation.GET, {"key": "big", "data_parser": lambda d: {"dense": d["dense"] * 2}}),
        )
        assert got_parsed.payload is not None
        torch.testing.assert_close(got_parsed.payload["dense"], large_payload["dense"] * 2)

        # Remote metadata loaded once, passive SU never loads clients, all transfer handles released.
        assert cli_agent.add_remote_calls == [srv_name]
        assert cli_agent.remove_remote_calls == []
        assert srv_agent.add_remote_calls == []
        assert len(fabric.ops) > 4
        assert cli_agent._handles == {}
    finally:
        cli.shutdown()
        srv.shutdown()

    assert cli_agent.remove_remote_calls == [srv_name]
    assert len(cli_agent.deregister_calls) == 1
    assert len(srv_agent.deregister_calls) == 1


# =============================================================================
# 3. Server Window Isolation, Replacement, Metadata Failure, and Fatal Cap
# =============================================================================


@pytest.mark.asyncio
async def test_server_window_isolation_replacement_and_fatal_cap(monkeypatch):
    """Unconfirmed drop isolates SU window, refreshes existing client metadata, and hits sticky fatal over cap."""
    fabric = FakeNixlFabric()
    store: dict[str, dict[str, Any]] = {}

    def handle(header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        if header.operation == Operation.PUT and data is not None:
            store[header.params["key"]] = data
            return PayloadReply(meta={"ok": True})
        return PayloadReply(meta={"ok": True}, payload=store[header.params["key"]])

    monkeypatch.setattr(nixl_server, "SERVER_MAX_ISOLATED_BUFFERS", 2)
    srv = _nixl(
        "srv-replace", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512, confirm_grace_timeout_s=0.1
    )
    cli = _nixl(
        "cli-replace", fabric, buffer_pool_bytes=64 * 1024, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512
    )

    with _reap_test_retained_arenas():
        try:
            peer = srv.listen(handle=handle)
            cli.start_client()
            srv_agent, cli_agent = srv.agent, cli.agent
            assert isinstance(srv_agent, FakeNixlAgent) and isinstance(cli_agent, FakeNixlAgent)
            assert srv._server is not None

            t1 = torch.arange(12 * 1024, dtype=torch.float32)  # 48 KiB
            await cli.request(peer, RequestHeader(Operation.PUT, {"key": "k1"}), send={"t": t1})
            old_addr = srv._server.window_address

            await _drop_exposed_put_window(peer, t1, confirm_grace_s=0.1)
            deadline = time.monotonic() + 2.0
            while srv._server.isolated_buffer_count < 1 or srv._server._window_lease is None:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)

            assert srv._server.window_address != old_addr
            assert srv_agent.deregister_calls == []  # isolated buffer stays registered

            # Existing client reloads refreshed remote_meta on its persistent TCP connection.
            rep = await cli.request(peer, RequestHeader(Operation.GET, {"key": "k1"}))
            assert rep.payload is not None
            torch.testing.assert_close(rep.payload["t"], t1)
            assert cli_agent.remove_remote_calls == [srv.agent_name]
            assert cli_agent.add_remote_calls == [srv.agent_name, srv.agent_name]

            # Exceeding SERVER_MAX_ISOLATED_BUFFERS (2) enters sticky fatal.
            await _drop_exposed_put_window(peer, t1, confirm_grace_s=0.1)
            deadline = time.monotonic() + 2.0
            while srv._server.isolated_buffer_count < 2 or srv._server._window_lease is None:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            await _drop_exposed_put_window(peer, t1, confirm_grace_s=0.1)
            deadline = time.monotonic() + 2.0
            while srv.fatal_error is None:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            assert "isolated buffer cap exceeded" in str(srv.fatal_error)
        finally:
            cli.shutdown()
            srv.shutdown()


@pytest.mark.asyncio
async def test_server_replacement_metadata_failure_releases_new_lease(monkeypatch):
    """If get_agent_metadata() fails during window replacement, new_lease is released rather than pinned."""
    fabric = FakeNixlFabric()
    t = torch.arange(16 * 1024, dtype=torch.float32)  # 64 KiB
    srv = _nixl("srv-meta-fail", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512)
    with _reap_test_retained_arenas():
        try:
            peer = srv.listen(handle=lambda h, d: PayloadReply(meta={"ok": True}))
            assert srv._server is not None and isinstance(srv.agent, FakeNixlAgent)
            srv_agent = srv.agent
            with bp._RETAINED_ARENAS_LOCK:
                retained_before = len(bp._RETAINED_ARENAS)

            monkeypatch.setattr(
                srv_agent,
                "get_agent_metadata",
                MagicMock(side_effect=RuntimeError("simulated metadata export failure")),
            )
            await _drop_exposed_put_window(peer, t, confirm_grace_s=0.1)

            deadline = time.monotonic() + 2.0
            while srv.fatal_error is None:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)

            assert srv._server.isolated_buffer_count == 1
            assert "simulated metadata export failure" in str(srv.fatal_error)
            with bp._RETAINED_ARENAS_LOCK:
                assert len(bp._RETAINED_ARENAS) - retained_before == 1
            assert len(srv_agent._registrations) == 1
            assert len(srv_agent.deregister_calls) == 1
        finally:
            srv.shutdown()


# =============================================================================
# 4. Client DMA Safety: Pre-DMA Recovery vs In-Flight Fatal Isolation
# =============================================================================


@pytest.mark.asyncio
async def test_client_dma_safety_pre_dma_recovery_and_inflight_fatal_isolation(monkeypatch):
    """Pre-DMA timeout/setup errors keep endpoints healthy; in-flight PROC timeout / ERR isolate slot and go fatal."""
    fabric = FakeNixlFabric()
    srv_delay = threading.Event()
    srv_delay.set()
    store: dict[str, dict[str, Any]] = {}

    def handle(header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        srv_delay.wait(timeout=2.0)
        if header.operation == Operation.PUT and data is not None:
            store[header.params["key"]] = data
            return PayloadReply(meta={"ok": True})
        return PayloadReply(meta={"ok": True}, payload=store.get(header.params["key"], data))

    srv = _nixl("srv-safety", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512)
    cli_ok = _nixl("cli-ok", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512, request_timeout_s=0.15)
    cli_stuck = _nixl(
        "cli-stuck", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512, request_timeout_s=0.15
    )
    cli_err = _nixl("cli-err", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512, request_timeout_s=2.0)

    with _reap_test_retained_arenas():
        try:
            peer = srv.listen(handle=handle)
            assert srv._server is not None
            t = torch.arange(4 * 1024, dtype=torch.float32)  # 16 KiB

            # 1. Pre-RDMA timeout waiting for WindowReady -> transient=True, client & SU stay healthy.
            cli_ok.start_client()
            srv_delay.clear()
            with pytest.raises(TransferTimeout) as exc_to:
                await cli_ok.request(peer, RequestHeader(Operation.GET, {"key": "slow"}))
            assert exc_to.value.transient is True and cli_ok.fatal_error is None
            srv_delay.set()

            # 2. Pre-DMA failure inside initialize_xfer -> non-fatal, zero slot/SU isolation, retry succeeds.
            ok_agent, ok_pool = cli_ok.agent, cli_ok.buffer_pool
            assert isinstance(ok_agent, FakeNixlAgent) and ok_pool is not None
            orig_init = ok_agent.initialize_xfer
            fail_init_once = True

            def _fail_first_init(*args: Any, **kwargs: Any) -> Any:
                nonlocal fail_init_once
                if fail_init_once:
                    fail_init_once = False
                    raise RuntimeError("simulated initialize_xfer rejection")
                return orig_init(*args, **kwargs)

            monkeypatch.setattr(ok_agent, "initialize_xfer", _fail_first_init)
            with pytest.raises(TransferError) as exc_pre:
                await cli_ok.request(peer, RequestHeader(Operation.PUT, {"key": "k"}), send={"t": t})
            assert exc_pre.value.transient is False
            assert cli_ok.fatal_error is None
            assert ok_pool.isolated_slots == 0 and srv._server.isolated_buffer_count == 0
            await cli_ok.request(peer, RequestHeader(Operation.PUT, {"key": "k"}), send={"t": t})
            rep = await cli_ok.request(peer, RequestHeader(Operation.GET, {"key": "k"}))
            assert rep.payload is not None
            torch.testing.assert_close(rep.payload["t"], t)

            # 3. In-flight stuck PROC timeout -> isolates slot, never releases active handle, enters sticky fatal.
            cli_stuck.start_client()
            stuck_agent, stuck_pool = cli_stuck.agent, cli_stuck.buffer_pool
            assert isinstance(stuck_agent, FakeNixlAgent) and stuck_pool is not None
            fabric.op_hook = lambda *_args: {"stuck_proc": True}
            with pytest.raises(TransferError) as exc_stuck:
                await cli_stuck.request(peer, RequestHeader(Operation.PUT, {"key": "stuck"}), send={"t": t})
            assert exc_stuck.value.transient is False
            assert cli_stuck.fatal_error is not None
            assert stuck_pool.isolated_slots == 1
            assert stuck_agent.released_handles == [] and stuck_agent.deregister_calls == []
            with pytest.raises(TransferError) as exc_again:
                await cli_stuck.request(peer, RequestHeader(Operation.PUT, {"key": "stuck2"}), send={"t": t})
            assert exc_again.value.transient is False

            # 4. Native ERR state -> releases settled handle, isolates slot, enters sticky fatal.
            cli_err.start_client()
            err_agent, err_pool = cli_err.agent, cli_err.buffer_pool
            assert isinstance(err_agent, FakeNixlAgent) and err_pool is not None
            fabric.op_hook = lambda *_args: {"polls_remaining": 1, "final_state": "ERR"}
            with pytest.raises(TransferError) as exc_err:
                await cli_err.request(peer, RequestHeader(Operation.PUT, {"key": "err"}), send={"t": t})
            assert exc_err.value.transient is False
            assert cli_err.fatal_error is not None
            assert err_pool.isolated_slots == 1
            assert len(err_agent.released_handles) == 1
        finally:
            fabric.op_hook = None
            srv_delay.set()
            cli_ok.shutdown()
            cli_stuck.shutdown()
            cli_err.shutdown()
            srv.shutdown()


# =============================================================================
# 5. TCP Connection Lifecycle Cleanup Without GC
# =============================================================================


def test_sync_client_close_and_closed_loop_release_tcp_connections_without_gc():
    """TransferQueueClient.close() and closed-loop shutdown drop SU TCP connections immediately without GC."""
    fabric = FakeNixlFabric()
    srv = _nixl("srv-close", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=1024)
    ctrl_info = ZMQServerInfo(
        role=Role.CONTROLLER, id="ctrl-close", ip="127.0.0.1", ports={"request_handle_socket": "1"}
    )
    peer = srv.listen(handle=lambda h, d: PayloadReply(meta={"ok": True}, payload={"t": torch.ones(4)}))
    assert srv._server is not None

    def _wait_conn_count(expected: int, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + timeout
        while len(srv._server._conn_tasks) != expected:
            assert time.monotonic() < deadline, (
                f"expected {expected} SU connections, still have {len(srv._server._conn_tasks)}"
            )
            time.sleep(0.01)

    was_gc_enabled = gc.isenabled()
    gc.disable()
    try:
        for idx in range(4):
            tq_cli = TransferQueueClient(client_id=f"sync-cli-{idx}", controller_info=ctrl_info)
            nixl_cli = _nixl(f"nixl-cli-{idx}", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=1024)
            nixl_cli.start_client()
            tq_cli.storage_manager = SimpleNamespace(payload_transfer=nixl_cli, close=nixl_cli.shutdown)
            rep = tq_cli._run_coroutine(nixl_cli.request(peer, RequestHeader(Operation.GET, {"key": "k"})))
            assert rep.payload is not None
            _wait_conn_count(1)
            tq_cli.close()
            _wait_conn_count(0)

        nixl_cli2 = _nixl("nixl-cli-closed-loop", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=1024)
        nixl_cli2.start_client()

        async def _one_get() -> None:
            rep = await nixl_cli2.request(peer, RequestHeader(Operation.GET, {"key": "k"}))
            assert rep.payload is not None

        asyncio.run(_one_get())
        _wait_conn_count(1)
        nixl_cli2.shutdown()
        _wait_conn_count(0)
    finally:
        if was_gc_enabled:
            gc.enable()
        srv.shutdown()


# =============================================================================
# 6. Real NIXL/UCX Integration Tests
# =============================================================================


@pytest.mark.skipif(not _HAS_REAL_NIXL_UCX, reason="real NIXL with UCX plugin not available")
@pytest.mark.asyncio
async def test_real_nixl_ucx_streaming_direct_get_and_invalid_backend():
    """Real NIXL/UCX: invalid plugin rejection, non-IB 'lo' device, multi-window PUT/UPDATE, and Direct-GET."""
    bad_cfg = nixl_utils.NixlSettings.from_config(owner_id="bad-plugin", config={"backends": ["NO_SUCH_PLUGIN"]})
    with pytest.raises(RuntimeError, match="NO_SUCH_PLUGIN"):
        nixl_utils.default_nixl_agent_factory("bad_plugin_agent", bad_cfg)

    store: dict[str, dict[str, Any]] = {}

    def handle(header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        key = header.params["key"]
        if header.operation == Operation.PUT and data is not None:
            store[key] = data
            return PayloadReply(meta={"ok": key})
        if header.operation == Operation.UPDATE and data is not None:
            store[key] = {k: [a + b for a, b in zip(store[key][k], v, strict=True)] for k, v in data.items()}
            return PayloadReply(meta={"ok": key})
        return PayloadReply(meta={"ok": key}, payload=store[key])

    cfg = {
        "local_hostname": "127.0.0.1",
        "backends": ["UCX"],
        "devices": "lo",
        "client_buffer_pool_bytes": 512 * 1024,
        "client_buffer_bytes": 64 * 1024,
        "server_buffer_bytes": 128 * 1024,
        "inline_threshold_bytes": 1024,
    }
    srv = NixlPayloadTransfer(owner_id="real-srv-1", config=cfg)
    cli = NixlPayloadTransfer(owner_id="real-cli-1", config=cfg)
    try:
        peer = srv.listen(handle=handle)
        cli.start_client()

        rows = [torch.arange(i * 1024, (i + 1) * 1024, dtype=torch.float32) for i in range(96)]
        await cli.request(peer, RequestHeader(Operation.PUT, {"key": "rows"}), send={"x": rows})
        ones = [torch.ones(1024, dtype=torch.float32) for _ in range(96)]
        await cli.request(peer, RequestHeader(Operation.UPDATE, {"key": "rows"}), send={"x": ones})

        col = Column((96, 1024), torch.float32)
        col.values.zero_()
        dest = DirectTensorDestination(col, range(96))
        reply = await cli.request(peer, RequestHeader(Operation.GET, {"key": "rows"}), destinations={"x": dest})
        assert reply.direct_fields == {"x"}
        for i, row in enumerate(rows):
            torch.testing.assert_close(col.row(i), row + 1.0)
    finally:
        cli.shutdown()
        srv.shutdown()


@pytest.mark.skipif(not _HAS_REAL_NIXL_UCX, reason="real NIXL with UCX plugin not available")
@pytest.mark.asyncio
async def test_real_nixl_ucx_window_replacement_metadata_refresh():
    """Real NIXL/UCX SU isolates unconfirmed window, allocates replacement, and existing client refreshes metadata."""
    store: dict[str, dict[str, Any]] = {}

    def handle(header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        key = header.params["key"]
        if header.operation == Operation.PUT and data is not None:
            store[key] = data
            return PayloadReply(meta={"ok": key})
        return PayloadReply(meta={"ok": key}, payload=store[key])

    cfg = {
        "local_hostname": "127.0.0.1",
        "backends": ["UCX"],
        "devices": "lo",
        "client_buffer_pool_bytes": 512 * 1024,
        "client_buffer_bytes": 128 * 1024,
        "server_buffer_bytes": 128 * 1024,
        "inline_threshold_bytes": 1024,
        "confirm_grace_timeout_s": 0.15,
    }
    srv = NixlPayloadTransfer(owner_id="real-srv-iso", config=cfg)
    cli = NixlPayloadTransfer(owner_id="real-cli-iso", config=cfg)
    with _reap_test_retained_arenas():
        try:
            peer = srv.listen(handle=handle)
            cli.start_client()
            assert srv._server is not None

            t1 = torch.arange(64 * 1024, dtype=torch.float32)  # 256 KiB
            await cli.request(peer, RequestHeader(Operation.PUT, {"key": "k1"}), send={"t": t1})
            old_addr = srv._server.window_address

            await _drop_exposed_put_window(peer, t1, confirm_grace_s=0.15)
            deadline = time.monotonic() + 3.0
            while srv._server.isolated_buffer_count < 1 or srv._server._window_lease is None:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            assert srv._server.window_address != old_addr

            rep = await cli.request(peer, RequestHeader(Operation.GET, {"key": "k1"}))
            assert rep.payload is not None
            torch.testing.assert_close(rep.payload["t"], t1)
        finally:
            cli.shutdown()
            srv.shutdown()
