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

"""Contract and integration tests for NixlPayloadTransfer."""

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
from omegaconf import OmegaConf
from tensordict import NonTensorStack, TensorDict

import transfer_queue.interface as tq_interface
from transfer_queue.client import TransferQueueClient
from transfer_queue.metadata import BatchMeta, extract_field_schema
from transfer_queue.storage.managers import base as mgr_base
from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager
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
from transfer_queue.storage.payload_transfer.nixl import client as nixl_client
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
from transfer_queue.storage.simple_storage import StorageUnitData
from transfer_queue.utils import affinity_utils
from transfer_queue.utils.affinity_utils import LocalAffinityPlan
from transfer_queue.utils.enum_utils import Role
from transfer_queue.utils.rdma_utils import RdmaDeviceInfo
from transfer_queue.utils.serial_utils import encode_bytes
from transfer_queue.utils.zmq_utils import ZMQServerInfo


@contextmanager
def _reap_test_retained_arenas():
    """Clean up arenas and fake xfer handles intentionally pinned by fatal-path tests."""
    with bp._RETAINED_ARENAS_LOCK:
        before = len(bp._RETAINED_ARENAS)
    with nixl_client._RETAINED_XFER_HANDLES_LOCK:
        before_handles = len(nixl_client._RETAINED_XFER_HANDLES)
    try:
        yield
    finally:
        with nixl_client._RETAINED_XFER_HANDLES_LOCK:
            del nixl_client._RETAINED_XFER_HANDLES[before_handles:]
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
    state: str = "INIT"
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


# =============================================================================
# 1. Factory Registration, Config Validation, Affinity & UCX Device Scoping
# =============================================================================


@pytest.mark.asyncio
async def test_factory_config_validation_and_peer_diagnostics():
    """Factory creates NIXL endpoints, validates config/backends, and reports peer diagnostics."""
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
        assert peer.backend == "nixl"
        assert peer.address["backends"] == ["UCX"]

        cli = PayloadTransferFactory.create_client(
            owner_id="cli-factory",
            config=srv_cfg,
            peers={"su-0": peer},
            agent_factory=fabric.factory,
        )
        assert isinstance(cli, NixlPayloadTransfer)
        desc = cli.describe_peer(peer)
        assert desc is not None and "nixl=127.0.0.1:" in desc and "backends=['UCX']" in desc
        assert await cli.diagnose_peer(peer) == "nixl_sig=up"

        # Incompatible NIXL backends fail fast on client startup.
        bad_cfg = {"payload_transfer": {"backend": "nixl", "nixl": {"backends": ["GDS"]}}}
        with pytest.raises(ValueError, match="NIXL backend mismatch"):
            PayloadTransferFactory.create_client(
                owner_id="cli-bad", config=bad_cfg, peers={"su-0": peer}, agent_factory=fabric.factory
            )

        # Invalid settings raise clear ValueErrors.
        with pytest.raises(ValueError, match="at least one backend"):
            nixl_utils.NixlSettings.from_config(owner_id="x", config={"backends": []})
        with pytest.raises(ValueError, match="client_buffer_bytes"):
            nixl_utils.NixlSettings.from_config(
                owner_id="x",
                config={
                    "client_buffer_pool_bytes": 128 * 1024,
                    "server_buffer_bytes": 32 * 1024,
                    "client_buffer_bytes": 64 * 1024,
                },
            )
        # Explicit None overrides fall back to defaults.
        parsed = nixl_utils.NixlSettings.from_config(
            owner_id="x",
            config={"server_buffer_bytes": None, "inline_threshold_bytes": None},
        )
        assert parsed.server_buffer_bytes == nixl_utils.DEFAULT_NIXL_SERVER_BUFFER_BYTES
        assert parsed.inline_threshold_bytes == nixl_utils.DEFAULT_NIXL_INLINE_THRESHOLD_BYTES

        # Signaling wire compatibility: omit remote_meta when None (9-tuple), include when set (10-tuple).
        w_none = WindowReady(lease_id=1, segment="s", addr=4096, window_len=1024)
        raw_none = msgspec.msgpack.decode(_encode_message(w_none))
        assert len(raw_none) == 9
        assert _decode_message(_encode_message(w_none)) == w_none
        w_meta = WindowReady(lease_id=1, segment="s", addr=4096, window_len=1024, remote_meta=b"meta")
        raw_meta = msgspec.msgpack.decode(_encode_message(w_meta))
        assert len(raw_meta) == 10
        assert _decode_message(_encode_message(w_meta)) == w_meta

        # IPv6 bracketed address formatting in describe_peer and bind host normalization.
        ipv6_peer = PayloadPeerInfo(
            backend="nixl", address={"host": "::1", "port": 12345, "agent": "a", "backends": ["UCX"]}
        )
        ipv6_desc = cli.describe_peer(ipv6_peer)
        assert ipv6_desc is not None and "nixl=[::1]:12345" in ipv6_desc
        srv_v6 = NixlPayloadTransfer(owner_id="su-v6", config={"local_hostname": "[::1]"}, agent_factory=fabric.factory)
        assert nixl_server.NixlServer._resolve_bind_host(SimpleNamespace(_cfg=srv_v6._cfg), None) == "::1"
    finally:
        if cli is not None:
            cli.shutdown()
        srv.shutdown()

    # After server shutdown, diagnose_peer reports down cleanly.
    probe = _nixl("cli-probe", fabric)
    try:
        diag = await probe.diagnose_peer(peer)
        assert diag is not None and diag.startswith("nixl_sig=down(")
    finally:
        probe.shutdown()

    # Default factory gives actionable ImportError when nixl._api is unavailable.
    with patch.dict("sys.modules", {"nixl": None, "nixl._api": None}):
        cfg = nixl_utils.NixlSettings.from_config(owner_id="no-nixl")
        with pytest.raises(ImportError, match="NIXL is not installed"):
            nixl_utils.default_nixl_agent_factory("agent-x", cfg)


def test_ucx_device_formatting_affinity_and_env_scoping(tmp_path: Path, monkeypatch):
    """Active IB port detection, non-IB netdevs, dual-port affinity, and UCX_NET_DEVICES scoping work cleanly."""
    # Mock /sys/class/infiniband/mlx5_0/ports/{1,2} (port 1 ACTIVE+POLLING, port 2 ACTIVE+LINKUP).
    p_down = tmp_path / "mlx5_0" / "ports" / "1"
    p_down.mkdir(parents=True)
    (p_down / "state").write_text("4: ACTIVE", encoding="utf-8")
    (p_down / "phys_state").write_text("2: Polling", encoding="utf-8")
    p_up = tmp_path / "mlx5_0" / "ports" / "2"
    p_up.mkdir(parents=True)
    (p_up / "state").write_text("4: ACTIVE", encoding="utf-8")
    (p_up / "phys_state").write_text("5: LinkUp", encoding="utf-8")
    p1 = tmp_path / "mlx5_1" / "ports" / "1"
    p1.mkdir(parents=True)
    (p1 / "state").write_text("4: ACTIVE", encoding="utf-8")
    (p1 / "phys_state").write_text("5: LinkUp", encoding="utf-8")

    # Non-IB netdevs ('eth0', 'lo') and 'all' must NEVER get ':1' appended.
    assert (
        nixl_utils.format_ucx_net_devices("eth0, lo, all, mlx5_0, mlx5_1:1, mlx5_0", sys_ib_root=tmp_path)
        == "eth0,lo,all,mlx5_0:2,mlx5_1:1"
    )
    assert nixl_utils.format_ucx_net_devices(["mlx5_1", "mlx5_0:1"], sys_ib_root=tmp_path) == "mlx5_1:1,mlx5_0:1"
    assert nixl_utils.format_ucx_net_devices(None, sys_ib_root=tmp_path) == ""

    # Dual-port HCA explicit ':2' is preserved even when affinity_plan supplies bare 'mlx5_0'.
    assert nixl_utils.apply_explicit_device_ports(("mlx5_0", "mlx5_1"), "mlx5_0:2") == ("mlx5_0:2", "mlx5_1")

    # affinity.enabled=false short-circuits before probing RDMA devices.
    discover_mock = MagicMock()
    monkeypatch.setattr(nixl_transfer, "discover_rdma_devices", discover_mock)
    assert NixlPayloadTransfer.plan_server_affinity({"affinity": {"enabled": False}}) is None
    discover_mock.assert_not_called()

    # affinity.enabled=auto with 2 active HCAs plans NUMA + NIC affinity (independent of host NUMA count).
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
    assert plan is not None
    assert plan.nic_devices == ("mlx5_1",)

    # Server with affinity_plan=('mlx5_0',) + explicit devices='mlx5_0:2' must bind to 'mlx5_0:2', not ':1'.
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

    # Client with devices=None & unset UCX_NET_DEVICES filters to discovered active RDMA HCAs.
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

    # init_agent_and_pool scopes UCX_NET_DEVICES and defaults UCX_IB_ROCE_REACHABILITY_MODE='all'
    # for IB/RoCE devices (restoring both afterward and honoring any explicit user override).
    monkeypatch.delenv("UCX_IB_ROCE_REACHABILITY_MODE", raising=False)
    monkeypatch.setenv("UCX_NET_DEVICES", "preexisting:1")
    cli = _nixl("cli-env", fabric, devices="mlx5_0:2,mlx5_1:1")
    try:
        cli.start_client()
        agent = cli.agent
        assert isinstance(agent, FakeNixlAgent)
        assert agent.seen_ucx_net_devices == "mlx5_0:2,mlx5_1:1"
        assert agent.seen_roce_reachability_mode == "all"
        assert os.environ.get("UCX_NET_DEVICES") == "preexisting:1"
        assert "UCX_IB_ROCE_REACHABILITY_MODE" not in os.environ
    finally:
        cli.shutdown()

    # Explicit user UCX_IB_ROCE_REACHABILITY_MODE is preserved; non-IB netdevs do not set it.
    monkeypatch.setenv("UCX_IB_ROCE_REACHABILITY_MODE", "route")
    monkeypatch.delenv("UCX_NET_DEVICES", raising=False)
    cli2 = _nixl("cli-env-unset", fabric, devices="mlx5_1:1")
    try:
        cli2.start_client()
        agent2 = cli2.agent
        assert isinstance(agent2, FakeNixlAgent)
        assert agent2.seen_ucx_net_devices == "mlx5_1:1"
        assert agent2.seen_roce_reachability_mode == "route"
        assert os.environ.get("UCX_IB_ROCE_REACHABILITY_MODE") == "route"
        assert "UCX_NET_DEVICES" not in os.environ
    finally:
        cli2.shutdown()

    monkeypatch.delenv("UCX_IB_ROCE_REACHABILITY_MODE", raising=False)
    cli3 = _nixl("cli-env-nonib", fabric, devices="lo")
    try:
        cli3.start_client()
        assert isinstance(cli3.agent, FakeNixlAgent)
        assert cli3.agent.seen_ucx_net_devices == "lo"
        assert cli3.agent.seen_roce_reachability_mode is None
    finally:
        cli3.shutdown()


# =============================================================================
# 2. Inline & Multi-Chunk Streaming RDMA + Lazy Remote Metadata
# =============================================================================


@pytest.mark.asyncio
async def test_put_update_get_inline_streaming_and_lazy_remote_meta():
    """Inline fast path skips RDMA; multi-chunk RDMA streams lazily loading server metadata once."""
    fabric = FakeNixlFabric()
    store: dict[str, dict[str, Any]] = {}

    def handle(header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        key = header.params["key"]
        if header.operation == Operation.PUT:
            assert data is not None
            store[key] = data
            return PayloadReply(meta={"stored": key})
        if header.operation == Operation.UPDATE:
            assert data is not None
            merge_fn = header.params["merge_fn"]
            store[key] = {k: merge_fn(store[key][k], v) for k, v in data.items()}
            return PayloadReply(meta={"updated": key})
        if key not in store:
            raise StorageRejected(f"missing {key}", missing_key=True)
        res = store[key]
        parser = header.params.get("data_parser")
        if parser is not None:
            res = parser(res)
        return PayloadReply(meta={"fetched": key}, payload=res)

    # client_buffer_bytes (16 KiB) < server_buffer_bytes (32 KiB) < payload (~100 KiB)
    # exercises multiple client RDMA slices per SU window and multiple SU windows per request.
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
        srv_agent = srv.agent
        cli_agent = cli.agent
        assert isinstance(srv_agent, FakeNixlAgent) and isinstance(cli_agent, FakeNixlAgent)

        # 1. Small inline PUT / UPDATE / GET: zero NIXL ops, zero add_remote_agent calls.
        small = {"v": torch.tensor([1, 2, 3], dtype=torch.int64)}
        r_put = await cli.request(peer, RequestHeader(Operation.PUT, {"key": "s"}), send=small)
        assert r_put.meta == {"stored": "s"}
        await cli.request(
            peer,
            RequestHeader(Operation.UPDATE, {"key": "s", "merge_fn": lambda old, new: old + new}),
            send={"v": torch.tensor([10, 20, 30], dtype=torch.int64)},
        )
        r_get = await cli.request(peer, RequestHeader(Operation.GET, {"key": "s"}))
        assert r_get.payload is not None
        torch.testing.assert_close(r_get.payload["v"], torch.tensor([11, 22, 33], dtype=torch.int64))
        assert fabric.ops == []
        assert cli_agent.add_remote_calls == []

        # 2. Missing key propagates StorageRejected(missing_key=True).
        with pytest.raises(StorageRejected) as exc_info:
            await cli.request(peer, RequestHeader(Operation.GET, {"key": "nope"}))
        assert exc_info.value.missing_key is True

        # 3. Multi-chunk streaming RDMA with multi-poll PROC transitions.
        fabric.op_hook = lambda *_args: {"polls_remaining": 2, "final_state": "DONE"}
        large_payload = {
            "dense": torch.arange(24 * 1024, dtype=torch.float32).reshape(24, 1024),  # 96 KiB
            "nested": torch.nested.as_nested_tensor(
                [torch.arange(100, dtype=torch.int64), torch.arange(350, dtype=torch.int64)], layout=torch.jagged
            ),
            "meta_str": NonTensorStack("alpha", "beta"),
        }
        await cli.request(peer, RequestHeader(Operation.PUT, {"key": "big"}), send=large_payload)
        got = await cli.request(peer, RequestHeader(Operation.GET, {"key": "big"}))
        assert got.payload is not None
        torch.testing.assert_close(got.payload["dense"], large_payload["dense"])
        for a, b in zip(got.payload["nested"].unbind(), large_payload["nested"].unbind(), strict=True):
            torch.testing.assert_close(a, b)
        assert got.payload["meta_str"].tolist() == ["alpha", "beta"]

        # Second large GET on same persistent TCP connection reuses loaded remote metadata.
        got_parsed = await cli.request(
            peer,
            RequestHeader(Operation.GET, {"key": "big", "data_parser": lambda d: {"dense": d["dense"] * 2}}),
        )
        assert got_parsed.payload is not None
        torch.testing.assert_close(got_parsed.payload["dense"], large_payload["dense"] * 2)

        # Verify lazy metadata exchange & passive server invariant.
        assert cli_agent.add_remote_calls == [srv_name]
        assert cli_agent.remove_remote_calls == []
        assert srv_agent.add_remote_calls == []
        assert len(fabric.ops) > 4
        assert cli_agent._handles == {}
    finally:
        cli.shutdown()
        srv.shutdown()

    # Shutdown cleanly unloads remote peer metadata and deregisters staging memory.
    assert cli_agent.remove_remote_calls == [srv_name]
    assert len(cli_agent.deregister_calls) == 1
    assert len(srv_agent.deregister_calls) == 1


# =============================================================================
# 3. Server Unconfirmed Window Isolation, Replacement & Metadata Refresh
# =============================================================================


@pytest.mark.asyncio
async def test_server_window_isolation_replacement_and_meta_refresh(monkeypatch):
    """Unconfirmed client drop isolates SU window, allocates a fresh one, and refreshes client metadata."""
    fabric = FakeNixlFabric()
    store: dict[str, dict[str, Any]] = {}

    def handle(header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        if header.operation == Operation.PUT and data is not None:
            store[header.params["key"]] = data
            return PayloadReply(meta={"ok": True})
        return PayloadReply(meta={"ok": True}, payload=store[header.params["key"]])

    monkeypatch.setattr(nixl_server, "SERVER_MAX_ISOLATED_BUFFERS", 2)
    srv = _nixl(
        "srv-replace",
        fabric,
        server_buffer_bytes=32 * 1024,
        inline_threshold_bytes=512,
        confirm_grace_timeout_s=0.1,
    )
    cli = _nixl(
        "cli-replace",
        fabric,
        buffer_pool_bytes=64 * 1024,
        server_buffer_bytes=32 * 1024,
        inline_threshold_bytes=512,
    )

    with _reap_test_retained_arenas():
        try:
            peer = srv.listen(handle=handle)
            cli.start_client()
            srv_agent = srv.agent
            cli_agent = cli.agent
            assert isinstance(srv_agent, FakeNixlAgent) and isinstance(cli_agent, FakeNixlAgent)
            assert srv._server is not None

            # Initial large PUT establishes persistent TCP connection and loads v1 remote_meta.
            t1 = torch.arange(12 * 1024, dtype=torch.float32)  # 48 KiB
            await cli.request(peer, RequestHeader(Operation.PUT, {"key": "k1"}), send={"t": t1})
            old_addr = srv._server.window_address
            assert cli_agent.add_remote_calls == [srv.agent_name]
            assert cli_agent.remove_remote_calls == []

            # Helper: rogue raw client triggers WindowReady then drops TCP without WindowAck.
            async def _drop_exposed_window() -> None:
                plan = prepare_payload_plan({"t": t1})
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
                        confirm_grace_s=0.1,
                    ),
                )
                ready = await read_signaling_frame(reader)
                assert isinstance(ready, WindowReady) and ready.remote_meta is not None
                writer.close()
                await writer.wait_closed()

            await _drop_exposed_window()
            # Wait for server to isolate old window and install replacement.
            deadline = time.monotonic() + 2.0
            while srv._server.isolated_buffer_count < 1 or srv._server._window_lease is None:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)

            new_addr = srv._server.window_address
            assert new_addr != old_addr
            assert srv._server.isolated_buffer_count == 1
            assert srv_agent.deregister_calls == []  # isolated buffer stays registered

            # Healthy client continues on its EXISTING TCP connection; server sends refreshed remote_meta.
            rep = await cli.request(peer, RequestHeader(Operation.GET, {"key": "k1"}))
            assert rep.payload is not None
            torch.testing.assert_close(rep.payload["t"], t1)
            assert cli_agent.remove_remote_calls == [srv.agent_name]
            assert cli_agent.add_remote_calls == [srv.agent_name, srv.agent_name]

            # Exceeding SERVER_MAX_ISOLATED_BUFFERS (2) enters sticky fatal.
            await _drop_exposed_window()  # isolated #2 (still allowed)
            deadline = time.monotonic() + 2.0
            while srv._server.isolated_buffer_count < 2 or srv._server._window_lease is None:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            await _drop_exposed_window()  # isolated #3 > cap -> fatal
            deadline = time.monotonic() + 2.0
            while srv.fatal_error is None:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            assert "isolated buffer cap exceeded" in str(srv.fatal_error)
        finally:
            cli.shutdown()
            srv.shutdown()


@pytest.mark.asyncio
async def test_client_pre_transfer_abort_resends_remote_meta_on_retry():
    """Clean abort before loading WindowReady.remote_meta must not poison metadata caching on retry."""
    fabric = FakeNixlFabric()
    store: dict[str, dict[str, Any]] = {}

    def handle(header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        if header.operation == Operation.PUT and data is not None:
            store[header.params["key"]] = data
            return PayloadReply(meta={"ok": True})
        return PayloadReply(meta={"ok": True}, payload=store[header.params["key"]])

    srv = _nixl("srv-preabort", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512)
    cli = _nixl("cli-preabort", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512)
    try:
        peer = srv.listen(handle=handle)
        cli.start_client()
        assert srv._server is not None and cli._client is not None

        # Inject a failure right before the first NIXL transfer (after WindowReady(remote_meta=...) arrived).
        orig_xfer = cli._client._nixl_transfer
        failed_once = False

        async def _fail_first_before_load(**kwargs: Any) -> None:
            nonlocal failed_once
            if not failed_once:
                failed_once = True
                assert kwargs["remote_meta"] is not None
                raise TransferTimeout("simulated pre-submit timeout", transient=True)
            await orig_xfer(**kwargs)

        cli._client._nixl_transfer = _fail_first_before_load  # type: ignore[method-assign]

        t = torch.arange(8 * 1024, dtype=torch.float32)  # 32 KiB
        with pytest.raises(TransferTimeout) as exc_info:
            await cli.request(peer, RequestHeader(Operation.PUT, {"key": "k"}), send={"t": t})
        assert exc_info.value.transient is True
        # Clean abort sent WindowAck, so SU did NOT isolate its window.
        assert srv._server.isolated_buffer_count == 0

        # Retry opens a fresh connection, receives remote_meta again, and succeeds.
        await cli.request(peer, RequestHeader(Operation.PUT, {"key": "k"}), send={"t": t})
        rep = await cli.request(peer, RequestHeader(Operation.GET, {"key": "k"}))
        assert rep.payload is not None
        torch.testing.assert_close(rep.payload["t"], t)
    finally:
        cli.shutdown()
        srv.shutdown()


# =============================================================================
# 4. Client DMA Safety, Fatal Isolation & UPDATE Non-Retryability
# =============================================================================


@pytest.mark.asyncio
async def test_client_inflight_dma_isolation_err_and_update_non_retryable():
    """Pre-submit timeout is transient; stuck PROC / ERR isolate client slot & go fatal; UPDATE post-wire is fatal."""
    fabric = FakeNixlFabric()
    srv_delay = threading.Event()
    srv_delay.set()
    drop_after_update = False

    def handle(header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        srv_delay.wait(timeout=2.0)
        return PayloadReply(meta={"ok": True}, payload=data)

    srv = _nixl("srv-safety", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512)
    cli_ok = _nixl(
        "cli-timeout", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512, request_timeout_s=0.15
    )
    cli_stuck = _nixl(
        "cli-stuck", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512, request_timeout_s=0.15
    )
    cli_err = _nixl("cli-err", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512, request_timeout_s=2.0)
    cli_upd = _nixl("cli-upd", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512, request_timeout_s=2.0)

    with _reap_test_retained_arenas():
        try:
            peer = srv.listen(handle=handle)
            t = torch.arange(4 * 1024, dtype=torch.float32)  # 16 KiB

            # 1. Pre-RDMA timeout while waiting for WindowReady -> transient=True, client remains healthy.
            cli_ok.start_client()
            srv_delay.clear()
            # Trigger inline request slowness? Use GET so server blocks in _exec_get_prepare before WindowReady.
            with pytest.raises(TransferTimeout) as exc_to:
                await cli_ok.request(peer, RequestHeader(Operation.GET, {"key": "slow"}))
            assert exc_to.value.transient is True
            assert cli_ok.fatal_error is None
            srv_delay.set()
            await cli_ok.request(peer, RequestHeader(Operation.PUT, {"key": "ok"}), send={"t": t})

            # 2. In-flight stuck PROC timeout -> isolates slot, NEVER releases active PROC handle, enters sticky fatal.
            cli_stuck.start_client()
            stuck_agent = cli_stuck.agent
            stuck_pool = cli_stuck.buffer_pool
            assert isinstance(stuck_agent, FakeNixlAgent) and stuck_pool is not None
            fabric.op_hook = lambda *_args: {"stuck_proc": True}
            with pytest.raises(TransferError) as exc_stuck:
                await cli_stuck.request(peer, RequestHeader(Operation.PUT, {"key": "stuck"}), send={"t": t})
            assert exc_stuck.value.transient is False
            assert cli_stuck.fatal_error is not None
            assert stuck_pool.isolated_slots == 1
            assert stuck_agent.released_handles == []
            assert stuck_agent.deregister_calls == []
            assert len(nixl_client._RETAINED_XFER_HANDLES) >= 1
            with pytest.raises(TransferError) as exc_again:
                await cli_stuck.request(peer, RequestHeader(Operation.PUT, {"key": "stuck2"}), send={"t": t})
            assert exc_again.value.transient is False

            # 3. Native ERR state -> releases settled handle, isolates slot, enters sticky fatal.
            cli_err.start_client()
            err_agent = cli_err.agent
            err_pool = cli_err.buffer_pool
            assert isinstance(err_agent, FakeNixlAgent) and err_pool is not None
            fabric.op_hook = lambda *_args: {"polls_remaining": 1, "final_state": "ERR"}
            with pytest.raises(TransferError) as exc_err:
                await cli_err.request(peer, RequestHeader(Operation.PUT, {"key": "err"}), send={"t": t})
            assert exc_err.value.transient is False
            assert cli_err.fatal_error is not None
            assert err_pool.isolated_slots == 1
            assert len(err_agent.released_handles) == 1
            fabric.op_hook = None

            # 4. UPDATE disconnect after final WindowAck hits wire is non-retryable (transient=False).
            assert srv._server is not None
            orig_try_send = srv._server._try_send

            async def _drop_final_resp(conn: Any, msg: Any, *, deadline: float | None = None) -> bool:
                nonlocal drop_after_update
                if drop_after_update and type(msg).__name__ == "FinalResp":
                    drop_after_update = False
                    srv._server._force_close_conn(conn)  # type: ignore[union-attr]
                    return False
                return await orig_try_send(conn, msg, deadline=deadline)

            srv._server._try_send = _drop_final_resp  # type: ignore[method-assign]
            cli_upd.start_client()
            drop_after_update = True
            with pytest.raises(TransferError) as exc_upd:
                await cli_upd.request(peer, RequestHeader(Operation.UPDATE, {"key": "u"}), send={"t": t})
            assert exc_upd.value.transient is False
        finally:
            srv_delay.set()
            cli_ok.shutdown()
            cli_stuck.shutdown()
            cli_err.shutdown()
            cli_upd.shutdown()
            srv.shutdown()


# =============================================================================
# 5. End-to-End Multi-SU Direct-GET via AsyncSimpleStorageManager
# =============================================================================


@pytest.mark.asyncio
async def test_manager_direct_get_e2e_multi_su_nixl(monkeypatch):
    """End-to-end 4-SU NIXL GET: RDMA/inline direct unpack, shuffled ragged, kv_link, fallback, and retry."""
    fabric = FakeNixlFabric()
    num_su, batch_size = 4, 12
    su_stores = {f"su-{i}": StorageUnitData(storage_size=None) for i in range(num_su)}
    srvs: dict[str, NixlPayloadTransfer] = {}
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
                res = parser(res, h.params.get("parser_args"))
            return PayloadReply(meta={"ok": True}, payload=res)

        return _handle

    cli = _nixl("cli-direct-nixl", fabric, buffer_pool_bytes=256 * 1024, server_buffer_bytes=32 * 1024)
    cli.start_client()
    mgr: AsyncSimpleStorageManager | None = None
    try:
        for i in range(num_su):
            su_id = f"su-{i}"
            srv = _nixl(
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

        ctrl = ZMQServerInfo(role=Role.CONTROLLER, id="ctrl-nixl-e2e", ip="127.0.0.1", ports={"handshake_socket": 1})
        su_infos = {
            su_id: ZMQServerInfo(Role.STORAGE, su_id, "127.0.0.1", {"put_get_socket": 2000 + i})
            for i, su_id in enumerate(srvs)
        }
        monkeypatch.setattr(mgr_base.StorageManager, "_connect_to_controller", lambda self: None)
        with patch.object(PayloadTransferFactory, "create_client", return_value=cli):
            mgr = AsyncSimpleStorageManager(
                ctrl,
                OmegaConf.create({"zmq_info": su_infos, "payload_peers": peers}, flags={"allow_objects": True}),
            )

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

        # 1. Multi-window RDMA direct GET (shuffled ragged + uniform + scalar + string fallback).
        order = [5, 0, 11, 2, 7, 1, 9, 4, 10, 3, 8, 6]
        shuffled_schema = {
            **field_schema,
            "ragged_i64": {
                **field_schema["ragged_i64"],
                "per_sample_shapes": [tuple(ragged_rows[idx].shape) for idx in order],
            },
        }
        meta = BatchMeta(global_indexes=order, partition_ids=["p0"] * batch_size, field_schema=shuffled_schema)
        out = await mgr.get_data(meta)
        assert packed_calls == [batch_size]  # only a_strings falls back
        assert list(out.keys()) == list(meta.field_names)
        torch.testing.assert_close(out["dense_2d"].to_padded_tensor(0), dense_2d[order])
        torch.testing.assert_close(out["scalar_i64"], torch.stack([scalar_rows[idx] for idx in order]))
        for got_r, idx in zip(out["ragged_i64"].unbind(), order, strict=True):
            torch.testing.assert_close(got_r, ragged_rows[idx])
        assert list(out["a_strings"]) == [str_rows[idx] for idx in order]

        # 2. Aligned kv_link bulk broadcast (independent row storage).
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
        out_linked["dense_2d"][0].fill_(-7.0)
        torch.testing.assert_close(out_linked["dense_2d"][1], dense_2d[0])

        # 3. Partial-SU shape mismatch cleanly falls back.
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
            for idx, got_row in enumerate(out_partial["dense_2d"].unbind()):
                torch.testing.assert_close(got_row, short_row2 if idx == 2 else dense_2d[idx])
        finally:
            su_stores["su-2"].field_data["dense_2d"][2] = saved_row2

        # 4. Mid-stream disconnect retry overwrites sentinel bytes cleanly.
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

        async def _drop_second_window(conn, lease_id, ready_msg, meta_version, deadline, confirm_grace_s):
            nonlocal dropped_once
            if not dropped_once and ready_msg.stream_meta is None:
                dropped_once = True
                target_srv._force_close_conn(conn)
                return nixl_server._ExposeStatus.NOT_EXPOSED, None
            return await orig_expose(conn, lease_id, ready_msg, meta_version, deadline, confirm_grace_s)

        monkeypatch.setattr(target_srv, "_expose_and_wait_ack", _drop_second_window)
        out_retry = await mgr.get_data(dense_meta)
        assert dropped_once is True and su1_attempts == 2 and packed_calls == []
        torch.testing.assert_close(out_retry["dense_2d"].to_padded_tensor(0), dense_2d)
    finally:
        if mgr is not None:
            mgr.close()
        else:
            cli.shutdown()
        for srv in srvs.values():
            srv.shutdown()


# =============================================================================
# 6. Interface Graceful Shutdown Ordering
# =============================================================================


def test_interface_close_closes_client_before_simple_storage_shutdown(monkeypatch):
    """tq.close() closes the SimpleStorage client before shutting down StorageUnit actors."""
    events: list[str] = []

    class _FakeClient:
        def close(self) -> None:
            events.append("client.close")

    class _FakeStorage:
        def __init__(self, name: str) -> None:
            self.name = name
            self.shutdown = SimpleNamespace(remote=lambda: f"shutdown:{name}")

    fake_storage = _FakeStorage("su-0")
    monkeypatch.setattr(tq_interface, "_TQ_CLIENT", _FakeClient())
    monkeypatch.setattr(
        tq_interface,
        "_TQ_STORAGE",
        SimpleNamespace(backend="SimpleStorage", handles={"su-0": fake_storage}),
    )
    monkeypatch.setattr(tq_interface, "_TQ_CONTROLLER", None)
    monkeypatch.setattr(tq_interface, "_TQ_IS_OWNER", False)
    monkeypatch.setattr(tq_interface, "_close_lock_managers", lambda: events.append("locks.close"))
    monkeypatch.setattr(tq_interface.ray, "get", lambda refs, timeout=None: events.append(f"ray.get:{refs}"))
    monkeypatch.setattr(tq_interface.ray, "kill", lambda actor: events.append(f"ray.kill:{actor.name}"))

    tq_interface.close()

    assert events == ["client.close", "ray.get:['shutdown:su-0']", "ray.kill:su-0", "locks.close"]
    assert tq_interface._TQ_CLIENT is None
    assert tq_interface._TQ_STORAGE is None


def test_sync_client_close_and_closed_loop_release_tcp_connections_without_gc():
    """TransferQueueClient.close() and closed-loop shutdown both drop SU TCP connections immediately without GC."""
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
        # 1. Sync TransferQueueClient closes payload_transfer while its background loop is alive.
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

        # 2. Closed-loop fallback (e.g. AsyncTransferQueueClient closed after asyncio.run() exits).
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


@pytest.mark.asyncio
async def test_server_replacement_metadata_failure_releases_new_lease(monkeypatch):
    """If get_agent_metadata() fails during window replacement, new_lease is released and not pinned."""
    fabric = FakeNixlFabric()
    t = torch.arange(16 * 1024, dtype=torch.float32)  # 64 KiB -> multi-window RDMA
    srv = _nixl("srv-meta-fail", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512)
    with _reap_test_retained_arenas():
        try:
            peer = srv.listen(handle=lambda h, d: PayloadReply(meta={"ok": True}))
            assert srv._server is not None and isinstance(srv.agent, FakeNixlAgent)
            srv_agent = srv.agent
            with bp._RETAINED_ARENAS_LOCK:
                retained_before = len(bp._RETAINED_ARENAS)

            # Fail the next get_agent_metadata() call during window replacement.
            monkeypatch.setattr(
                srv_agent,
                "get_agent_metadata",
                MagicMock(side_effect=RuntimeError("simulated metadata export failure")),
            )

            # Trigger an unconfirmed window drop so _fail_window_unconfirmed isolates the old window and replaces it.
            plan = prepare_payload_plan({"t": t})
            try:
                stream_meta, total_bytes = plan.layout, plan.total_bytes
            finally:
                plan.close()
            reader, writer = await asyncio.open_connection(peer.address["host"], peer.address["port"])
            await write_signaling_frame(
                writer,
                PutReq(
                    operation="PUT",
                    params=encode_bytes({"key": "k"}),
                    stream_meta=stream_meta,
                    total_bytes=total_bytes,
                    deadline_s=2.0,
                    confirm_grace_s=0.1,
                ),
            )
            ready = await read_signaling_frame(reader)
            assert isinstance(ready, WindowReady)
            writer.close()
            await writer.wait_closed()

            deadline = time.monotonic() + 2.0
            while srv.fatal_error is None:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)

            assert srv._server.isolated_buffer_count == 1
            assert "simulated metadata export failure" in str(srv.fatal_error)
            # Only the 1 isolated old window arena is retained; the failed replacement arena was released & closed.
            with bp._RETAINED_ARENAS_LOCK:
                assert len(bp._RETAINED_ARENAS) - retained_before == 1
            assert len(srv_agent._registrations) == 1
            assert len(srv_agent.deregister_calls) == 1
        finally:
            srv.shutdown()


# =============================================================================
# 7. Real NIXL/UCX Integration Tests (Skipped When NIXL Is Not Installed)
# =============================================================================


@pytest.mark.skipif(not _HAS_REAL_NIXL_UCX, reason="real NIXL with UCX plugin not available")
@pytest.mark.asyncio
async def test_real_nixl_ucx_streaming_direct_get_and_invalid_backend():
    """Exercise real NIXL/UCX agent registration, multi-window PUT/UPDATE/Direct-GET, and invalid backend rejection."""
    # Invalid NIXL plugin name fails fast during agent initialization instead of silent skip.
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

        # Multi-window streaming PUT + UPDATE (~384 KiB across 128 KiB SU window & 64 KiB client slot).
        rows = [torch.arange(i * 1024, (i + 1) * 1024, dtype=torch.float32) for i in range(96)]
        await cli.request(peer, RequestHeader(Operation.PUT, {"key": "rows"}), send={"x": rows})
        ones = [torch.ones(1024, dtype=torch.float32) for _ in range(96)]
        await cli.request(peer, RequestHeader(Operation.UPDATE, {"key": "rows"}), send={"x": ones})

        # Direct-GET unpack directly into preallocated Column over real NIXL/UCX.
        col = Column((96, 1024), torch.float32)
        col.values.zero_()
        dest = DirectTensorDestination(col, range(96))
        reply = await cli.request(
            peer,
            RequestHeader(Operation.GET, {"key": "rows"}),
            destinations={"x": dest},
        )
        assert reply.direct_fields == {"x"}
        for i, row in enumerate(rows):
            torch.testing.assert_close(col.row(i), row + 1.0)
    finally:
        cli.shutdown()
        srv.shutdown()


@pytest.mark.skipif(not _HAS_REAL_NIXL_UCX, reason="real NIXL with UCX plugin not available")
@pytest.mark.asyncio
async def test_real_nixl_ucx_window_replacement_metadata_refresh():
    """Real NIXL/UCX SU isolates unconfirmed window, allocates replacement, and client refreshes metadata live."""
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

            # Drop TCP after WindowReady so real SU isolates old UCX registration and registers a fresh window.
            plan = prepare_payload_plan({"t": t1})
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
                    confirm_grace_s=0.15,
                ),
            )
            ready = await read_signaling_frame(reader)
            assert isinstance(ready, WindowReady) and ready.remote_meta is not None
            writer.close()
            await writer.wait_closed()

            deadline = time.monotonic() + 3.0
            while srv._server.isolated_buffer_count < 1 or srv._server._window_lease is None:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            assert srv._server.window_address != old_addr

            # Existing client refreshes peer metadata via remove_remote_agent + add_remote_agent and succeeds.
            rep = await cli.request(peer, RequestHeader(Operation.GET, {"key": "k1"}))
            assert rep.payload is not None
            torch.testing.assert_close(rep.payload["t"], t1)
        finally:
            cli.shutdown()
            srv.shutdown()


@pytest.mark.asyncio
async def test_single_window_get_early_error_stale_lease_and_pre_dma_failure(monkeypatch):
    """Verify P1-1 (single-window GET early error), P1-2 (stale lease guard), and P2-1 (pre-DMA setup failure)."""
    fabric = FakeNixlFabric()
    t = torch.arange(4 * 1024, dtype=torch.float32)  # 16 KiB -> single-window RDMA (<= 32 KiB)
    store: dict[str, dict[str, Any]] = {"k1": {"t": t}}

    def handle(header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        if header.operation == Operation.PUT and data is not None:
            store[header.params["key"]] = data
            return PayloadReply(meta={"ok": True})
        return PayloadReply(meta={"ok": True}, payload=store[header.params["key"]])

    srv = _nixl("srv-edge", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512)
    cli = _nixl("cli-edge", fabric, server_buffer_bytes=32 * 1024, inline_threshold_bytes=512)
    try:
        peer = srv.listen(handle=handle)
        cli.start_client()
        assert srv._server is not None and cli._client is not None
        cli_agent = cli.agent
        cli_pool = cli.buffer_pool
        assert isinstance(cli_agent, FakeNixlAgent) and cli_pool is not None

        # 1. [P1-1] Single-window RDMA GET fails in PayloadAssembler before remote_meta is loaded.
        orig_assembler = nixl_client.PayloadAssembler
        fail_asm_once = True

        def _fail_first_assembler(*args: Any, **kwargs: Any) -> Any:
            nonlocal fail_asm_once
            if fail_asm_once:
                fail_asm_once = False
                raise MemoryError("simulated prealloc OOM")
            return orig_assembler(*args, **kwargs)

        monkeypatch.setattr(nixl_client, "PayloadAssembler", _fail_first_assembler)
        with pytest.raises(MemoryError, match="prealloc OOM"):
            await cli.request(peer, RequestHeader(Operation.GET, {"key": "k1"}))
        # SU did not isolate its window, and next GET succeeds instead of hitting Missing NIXL remote metadata.
        assert srv._server.isolated_buffer_count == 0
        rep = await cli.request(peer, RequestHeader(Operation.GET, {"key": "k1"}))
        assert rep.payload is not None
        torch.testing.assert_close(rep.payload["t"], t)

        # 2. [P1-2] Stale lease_id from an earlier window must NEVER overwrite newer loaded metadata.
        srv_name = srv.agent_name
        loaded_meta = cli._client._loaded_peers[srv_name]
        loaded_lid = cli._client._loaded_peer_lease_id[srv_name]
        assert loaded_lid >= 1
        with pytest.raises(TransferError) as exc_stale:
            cli._client._begin_peer_xfer(
                cli_agent, srv_name, loaded_lid - 1, b'{"agent":"stale","regions":[]}', time.monotonic() + 2.0
            )
        assert exc_stale.value.transient is True
        assert cli._client._loaded_peers[srv_name] == loaded_meta
        assert cli.fatal_error is None

        # 3. [P2-1] Pre-DMA failure inside initialize_xfer must NOT isolate client slot, go fatal, or isolate SU.
        orig_init_xfer = cli_agent.initialize_xfer
        fail_init_once = True

        def _fail_first_init(*args: Any, **kwargs: Any) -> Any:
            nonlocal fail_init_once
            if fail_init_once:
                fail_init_once = False
                raise RuntimeError("simulated initialize_xfer rejection")
            return orig_init_xfer(*args, **kwargs)

        monkeypatch.setattr(cli_agent, "initialize_xfer", _fail_first_init)
        with pytest.raises(TransferError) as exc_pre:
            await cli.request(peer, RequestHeader(Operation.PUT, {"key": "k2"}), send={"t": t})
        assert exc_pre.value.transient is False
        assert cli.fatal_error is None
        assert cli_pool.isolated_slots == 0
        assert srv._server.isolated_buffer_count == 0

        # Both client and SU remain fully usable after pre-DMA setup failure.
        await cli.request(peer, RequestHeader(Operation.PUT, {"key": "k2"}), send={"t": t * 2})
        rep2 = await cli.request(peer, RequestHeader(Operation.GET, {"key": "k2"}))
        assert rep2.payload is not None
        torch.testing.assert_close(rep2.payload["t"], t * 2)
    finally:
        cli.shutdown()
        srv.shutdown()


@pytest.mark.skipif(not _HAS_REAL_NIXL_UCX, reason="real NIXL with UCX plugin not available")
def test_real_nixl_ucx_non_ib_netdev_device_lo():
    """Real NIXL/UCX accepts non-IB netdev 'lo' without appending ':1'."""
    cli = NixlPayloadTransfer(
        owner_id="real-cli-lo",
        config={"backends": ["UCX"], "devices": "lo", "client_buffer_pool_bytes": 128 * 1024},
    )
    try:
        cli.start_client()
        assert cli.agent is not None
    finally:
        cli.shutdown()
