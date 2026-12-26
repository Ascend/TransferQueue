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

"""Contract, DMA fault-injection, and real NIXL/UCX integration tests for NixlPayloadTransfer."""

from __future__ import annotations

import asyncio
import ctypes
import gc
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

from transfer_queue.client import TransferQueueClient
from transfer_queue.storage.payload_transfer import (
    DirectTensorDestination,
    NixlPayloadTransfer,
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    PayloadTransferFactory,
    RequestHeader,
    TransferError,
    TransferTimeout,
)
from transfer_queue.storage.payload_transfer import buffer_pool as bp
from transfer_queue.storage.payload_transfer.codec import prepare_payload_plan
from transfer_queue.storage.payload_transfer.direct_get import Column
from transfer_queue.storage.payload_transfer.nixl import transfer as nixl_transfer
from transfer_queue.storage.payload_transfer.nixl import utils as nixl_utils
from transfer_queue.storage.payload_transfer.nixl.engine import NixlClientEngine
from transfer_queue.storage.payload_transfer.rdma import PreDmaTransferError
from transfer_queue.storage.payload_transfer.rdma import client as rdma_client
from transfer_queue.storage.payload_transfer.rdma import server as rdma_server
from transfer_queue.storage.payload_transfer.rdma.signaling import (
    FinalResp,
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
    """Release arenas intentionally pinned by fault-injection tests so test RSS stays bounded."""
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
class _StubHandle:
    op: str
    local_ptr: int
    remote_ptr: int
    length: int
    state: str = "NEW"


class _StubNixlAgent:
    """Minimal fault-injection stub implementing ``NixlAgentProtocol`` for non-UCX failure tests."""

    def __init__(self, name: str, backends: list[str], *, xfer_mode: str = "done") -> None:
        self.name = name
        self.backends = list(backends)
        self.xfer_mode = xfer_mode  # "done" | "stuck_proc" | "err"
        self.seen_ucx_net_devices = os.environ.get("UCX_NET_DEVICES")
        self.seen_roce_reachability_mode = os.environ.get("UCX_IB_ROCE_REACHABILITY_MODE")
        self._next_reg = 1
        self.registrations: set[int] = set()
        self.deregister_calls: list[int] = []
        self.released_handles: list[_StubHandle] = []

    def register_memory(self, descs: Any, mem_type: str, backends: list[str] | None = None) -> int:
        reg = self._next_reg
        self._next_reg += 1
        self.registrations.add(reg)
        return reg

    def deregister_memory(self, reg: Any, backends: list[str] | None = None) -> None:
        self.registrations.remove(int(reg))
        self.deregister_calls.append(int(reg))

    def get_agent_metadata(self) -> bytes:
        return self.name.encode("utf-8")

    def add_remote_agent(self, metadata: bytes) -> bytes:
        return metadata

    def remove_remote_agent(self, agent_name: str) -> None:
        return None

    def get_xfer_descs(self, descs: Any, mem_type: str) -> list[tuple[int, int, int]]:
        return [(int(ptr), int(length), int(dev_id)) for ptr, length, dev_id in descs]

    def initialize_xfer(
        self,
        operation: str,
        local_descs: Any,
        remote_descs: Any,
        remote_agent: str,
        backends: list[str] | None = None,
    ) -> _StubHandle:
        local_ptr, length, _ = local_descs[0]
        remote_ptr, _, _ = remote_descs[0]
        return _StubHandle(operation, local_ptr, remote_ptr, length)

    def transfer(self, handle: _StubHandle) -> str:
        if self.xfer_mode == "stuck_proc":
            handle.state = "PROC"
            return "PROC"
        if self.xfer_mode == "err":
            handle.state = "ERR"
            return "ERR"
        handle.state = "DONE"
        if handle.op == "WRITE":
            ctypes.memmove(handle.remote_ptr, handle.local_ptr, handle.length)
        else:
            ctypes.memmove(handle.local_ptr, handle.remote_ptr, handle.length)
        return "DONE"

    def check_xfer_state(self, handle: _StubHandle) -> str:
        return handle.state

    def release_xfer_handle(self, handle: _StubHandle) -> None:
        assert handle.state != "PROC", "Illegal release_xfer_handle() while handle is still PROC"
        self.released_handles.append(handle)


def _stub_factory(name: str, cfg: nixl_utils.NixlSettings) -> _StubNixlAgent:
    return _StubNixlAgent(name, list(cfg.backends))


def _nixl(
    owner_id: str,
    *,
    server_buffer_bytes: int = 32 * 1024,
    inline_threshold_bytes: int = 512,
    request_timeout_s: float = 5.0,
    confirm_grace_timeout_s: float = 0.2,
    devices: str | None = None,
) -> NixlPayloadTransfer:
    cfg: dict[str, Any] = {
        "local_hostname": "127.0.0.1",
        "client_buffer_pool_bytes": 128 * 1024,
        "server_buffer_bytes": server_buffer_bytes,
        "inline_threshold_bytes": inline_threshold_bytes,
        "request_timeout_s": request_timeout_s,
        "confirm_grace_timeout_s": confirm_grace_timeout_s,
    }
    if devices is not None:
        cfg["devices"] = devices
    return NixlPayloadTransfer(owner_id=owner_id, config=cfg, agent_factory=_stub_factory)


async def _drop_exposed_put_window(peer: PayloadPeerInfo, tensor: torch.Tensor, *, confirm_grace_s: float) -> None:
    """Open a raw signaling connection, receive WindowReady, then drop TCP without WindowAck."""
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
async def test_factory_wire_compat_and_ucx_env_scoping(tmp_path: Path, monkeypatch):
    """Factory checks, WindowReady wire compatibility, IB port resolution, and UCX env scoping work cleanly."""
    srv_cfg = {"payload_transfer": {"backend": "nixl", "nixl": {"backends": ["UCX"], "local_hostname": "127.0.0.1"}}}
    srv = PayloadTransferFactory.create_server(owner_id="su-fac", config=srv_cfg, agent_factory=_stub_factory)
    assert isinstance(srv, NixlPayloadTransfer) and srv.supports_direct_get is True
    cli: NixlPayloadTransfer | None = None
    try:
        peer = srv.listen(handle=lambda h, d: PayloadReply(meta={"ok": True}))
        cli = PayloadTransferFactory.create_client(
            owner_id="cli-fac", config=srv_cfg, peers={"su-0": peer}, agent_factory=_stub_factory
        )
        assert await cli.diagnose_peer(peer) == "nixl_sig=up"
        ipv6_peer = PayloadPeerInfo(
            backend="nixl", address={"host": "::1", "port": 12345, "agent": "a", "backends": ["UCX"]}
        )
        ipv6_desc = cli.describe_peer(ipv6_peer)
        assert ipv6_desc is not None and "nixl=[::1]:12345" in ipv6_desc

        with pytest.raises(ValueError, match="NIXL backend mismatch"):
            PayloadTransferFactory.create_client(
                owner_id="cli-bad",
                config={"payload_transfer": {"backend": "nixl", "nixl": {"backends": ["GDS"]}}},
                peers={"su-0": peer},
                agent_factory=_stub_factory,
            )

        # Rolling wire compatibility: omit remote_meta when None (9-tuple), include when set (10-tuple).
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

    with patch.dict("sys.modules", {"nixl": None, "nixl._api": None}):
        with pytest.raises(ImportError, match="NIXL is not installed"):
            nixl_utils.default_nixl_agent_factory("agent-x", nixl_utils.NixlSettings.from_config(owner_id="no-nixl"))

    # IB ACTIVE+LINKUP port detection; non-IB netdevs ('eth0', 'lo') and 'all' never get ':1' appended.
    for dev, port, phys in (("mlx5_0", "1", "2: Polling"), ("mlx5_0", "2", "5: LinkUp"), ("mlx5_1", "1", "5: LinkUp")):
        pdir = tmp_path / dev / "ports" / port
        pdir.mkdir(parents=True)
        (pdir / "state").write_text("4: ACTIVE", encoding="utf-8")
        (pdir / "phys_state").write_text(phys, encoding="utf-8")
    assert (
        nixl_utils.format_ucx_net_devices("eth0, lo, all, mlx5_0, mlx5_1:1, mlx5_0", sys_ib_root=tmp_path)
        == "eth0,lo,all,mlx5_0:2,mlx5_1:1"
    )
    assert nixl_utils.apply_explicit_device_ports(("mlx5_0", "mlx5_1"), "mlx5_0:2") == ("mlx5_0:2", "mlx5_1")

    # Affinity planning (independent of host NUMA count) and explicit dual-port ':2' preservation.
    fake_hcas = [
        RdmaDeviceInfo(name="mlx5_0", numa_node=0, rate_gbps=400.0),
        RdmaDeviceInfo(name="mlx5_1", numa_node=1, rate_gbps=400.0),
    ]
    monkeypatch.setattr(nixl_transfer, "discover_rdma_devices", lambda allowed_devices=None: fake_hcas)
    monkeypatch.setattr(affinity_utils, "discover_numa_cpus", lambda: {0: frozenset({0, 1}), 1: frozenset({2, 3})})
    monkeypatch.setattr(affinity_utils, "get_process_cpu_affinity", lambda: frozenset({0, 1, 2, 3}))
    assert NixlPayloadTransfer.plan_server_affinity({"affinity": {"enabled": False}}) is None
    plan = NixlPayloadTransfer.plan_server_affinity(
        {"affinity": {"enabled": "auto"}, "_local_rank": 1, "_local_world_size": 2}
    )
    assert plan is not None and plan.nic_devices == ("mlx5_1",)

    # UCX_NET_DEVICES + UCX_IB_ROCE_REACHABILITY_MODE scoping & restoration (explicit overrides and 'lo' respected).
    monkeypatch.delenv("TQ_RDMA_DEVICES", raising=False)
    monkeypatch.delenv("UCX_IB_ROCE_REACHABILITY_MODE", raising=False)
    monkeypatch.setenv("UCX_NET_DEVICES", "preexisting:1")
    srv_dual = NixlPayloadTransfer(
        owner_id="srv-dual",
        config={"local_hostname": "127.0.0.1", "devices": "mlx5_0:2", "server_buffer_bytes": 32 * 1024},
        affinity_plan=LocalAffinityPlan(numa_node=None, cpu_set=None, nic_devices=("mlx5_0",)),
        agent_factory=_stub_factory,
    )
    try:
        srv_dual.listen(handle=lambda h, d: PayloadReply(meta={"ok": True}))
        assert isinstance(srv_dual.agent, _StubNixlAgent)
        assert srv_dual.agent.seen_ucx_net_devices == "mlx5_0:2"
        assert srv_dual.agent.seen_roce_reachability_mode == "all"
        assert os.environ.get("UCX_NET_DEVICES") == "preexisting:1"
        assert "UCX_IB_ROCE_REACHABILITY_MODE" not in os.environ
    finally:
        srv_dual.shutdown()

    monkeypatch.setenv("UCX_IB_ROCE_REACHABILITY_MODE", "route")
    cli_route = _nixl("cli-route", devices="mlx5_1:1")
    try:
        cli_route.start_client()
        assert isinstance(cli_route.agent, _StubNixlAgent)
        assert cli_route.agent.seen_roce_reachability_mode == "route"
    finally:
        cli_route.shutdown()

    monkeypatch.delenv("UCX_IB_ROCE_REACHABILITY_MODE", raising=False)
    cli_lo = _nixl("cli-lo", devices="lo")
    try:
        cli_lo.start_client()
        assert isinstance(cli_lo.agent, _StubNixlAgent)
        assert cli_lo.agent.seen_ucx_net_devices == "lo"
        assert cli_lo.agent.seen_roce_reachability_mode is None
    finally:
        cli_lo.shutdown()


# =============================================================================
# 2. DMA Memory-Safety Fault Boundaries (Server & Client)
# =============================================================================


def _startup_endpoint() -> tuple[NixlPayloadTransfer, _StubNixlAgent]:
    agent = _StubNixlAgent("startup", ["UCX"])
    endpoint = NixlPayloadTransfer(
        owner_id="startup",
        config={"local_hostname": "127.0.0.1", "client_buffer_pool_bytes": 65536, "server_buffer_bytes": 32768},
        agent_factory=lambda *_: agent,
    )
    return endpoint, agent


@pytest.mark.parametrize("role,fail_at", [("client", 1), ("client", 2), ("server", 1)])
def test_executor_startup_failure_deregisters_pool(role, fail_at):
    """A partially constructed endpoint must release its registered pool before returning the error."""
    endpoint, agent = _startup_endpoint()
    first = MagicMock()
    outcomes = [first] * (fail_at - 1) + [RuntimeError("executor startup failed")]
    with (
        patch("concurrent.futures.ThreadPoolExecutor", side_effect=outcomes),
        pytest.raises(RuntimeError, match="executor startup failed"),
    ):
        if role == "client":
            endpoint.start_client()
        else:
            endpoint.listen(handle=MagicMock())
    assert not agent.registrations and len(agent.deregister_calls) == 1
    if fail_at == 2:
        first.shutdown.assert_called_once()
    endpoint.shutdown()


def test_signaling_loop_failure_wakes_listener_and_deregisters_pool():
    """Even a failure before the signaling loop starts must wake listen() for rollback."""
    endpoint, agent = _startup_endpoint()
    error = OSError("event loop creation failed")
    errors = []

    def listen():
        try:
            endpoint.listen(handle=MagicMock())
        except OSError as exc:
            errors.append(exc)

    with patch.object(asyncio, "new_event_loop", side_effect=error):
        caller = threading.Thread(target=listen, daemon=True)
        caller.start()
        caller.join(timeout=3)
    assert not caller.is_alive(), "listen() is still waiting for the failed signaling thread"
    assert errors == [error]
    assert not agent.registrations and len(agent.deregister_calls) == 1
    endpoint.shutdown()


@pytest.mark.parametrize("fail_at", ["initialize_xfer", "transfer"])
@pytest.mark.asyncio
async def test_cancel_after_native_failure_preserves_slot_ownership(fail_at):
    """Cancellation can hide the worker error from asyncio. Only a pre-DMA failure permits reuse."""
    cli = _nixl("cancel")
    cli.start_client()
    client, pool = cli._client, cli.buffer_pool
    assert client is not None and pool is not None
    may_have_posted = fail_at == "transfer"
    submit = client._rdma_executor.submit

    def finish_before_delivery(fn):
        # Hold asyncio until the worker finishes so cancellation wins over result delivery.
        future = submit(fn)
        error = future.exception(timeout=3)
        assert isinstance(error, TransferError)
        assert isinstance(error, PreDmaTransferError) == (not may_have_posted)
        assert lease.isolated == may_have_posted
        return future

    try:
        with (
            _reap_test_retained_arenas(),
            pool.acquire(timeout=0) as lease,
            patch("transfer_queue.storage.payload_transfer.nixl.engine._RETAINED_XFER_HANDLES", []),
            patch.object(cli.agent, fail_at, side_effect=RuntimeError(fail_at)) as failure,
            patch.object(client._rdma_executor, "submit", finish_before_delivery),
        ):
            task = asyncio.create_task(
                client._rdma_transfer(
                    op="READ",
                    remote_endpoint="peer",
                    lease_id=1,
                    remote_meta=b"peer",
                    local_lease=lease,
                    local_ptr=lease.ptr,
                    remote_addr=lease.ptr,
                    length=1,
                    deadline=time.monotonic() + 5,
                )
            )
            asyncio.get_running_loop().call_soon(task.cancel)
            with pytest.raises(asyncio.CancelledError):
                await task
            failure.assert_called_once()
        if may_have_posted:
            assert cli.fatal_error is not None and lease.isolated
        else:
            assert cli.fatal_error is None and not lease.isolated
            assert pool.free_slots == pool.num_slots and not pool.closed
    finally:
        cli.shutdown()


def test_unsubmitted_handle_cleanup_preserves_early_exit():
    """A release failure after setup must neither submit DMA nor replace the early exit."""
    agent = _StubNixlAgent("cleanup", ["UCX"])
    cfg = nixl_utils.NixlSettings.from_config(owner_id="cleanup", agent_factory=lambda *_: agent)
    engine = NixlClientEngine(cfg)
    with (
        patch.object(agent, "initialize_xfer", wraps=agent.initialize_xfer) as prepare,
        patch.object(agent, "release_xfer_handle", side_effect=RuntimeError("release failed")) as release,
        patch.object(agent, "transfer") as post,
    ):
        executed = engine.transfer_blocking(
            op="READ",
            remote_endpoint="peer",
            lease_id=1,
            remote_meta=b"peer",
            local_ptr=0,
            remote_addr=0,
            length=1,
            deadline=time.monotonic() + 5,
            is_stopped=lambda: prepare.called,
        )
        assert not executed
        post.assert_not_called()
        release.assert_called_once()
    engine.close()


@pytest.mark.parametrize("size", [8, 20_000], ids=["inline", "multi-window"])
@pytest.mark.asyncio
async def test_update_disconnect_after_commit_is_not_retryable(size):
    """Losing the final response must not invite a second non-idempotent UPDATE."""
    srv, cli = _nixl("update-server"), _nixl("update-client")
    value = torch.zeros(size)

    def handle(header, data):
        if header.operation == Operation.UPDATE:
            value.add_(data["x"])
            return PayloadReply()
        return PayloadReply(payload={"x": value})

    try:
        peer = srv.listen(handle=handle)
        cli.start_client()
        server = srv._server
        assert server is not None
        send = server._try_send

        async def drop_final(conn, msg, *, deadline=None):
            if isinstance(msg, FinalResp):
                server._force_close_conn(conn)
                return False
            return await send(conn, msg, deadline=deadline)

        with patch.object(server, "_try_send", drop_final), pytest.raises(TransferError) as exc:
            await cli.request(peer, RequestHeader(Operation.UPDATE), send={"x": torch.ones(size)})
        assert not exc.value.transient
        reply = await cli.request(peer, RequestHeader(Operation.GET))
        assert reply.payload is not None
        torch.testing.assert_close(reply.payload["x"], torch.ones(size))
    finally:
        cli.shutdown()
        srv.shutdown()


@pytest.mark.asyncio
async def test_first_get_setup_failure_refreshes_unconsumed_metadata():
    """An abort before the first READ must let the next request load the peer's window metadata."""
    srv, cli = _nixl("meta-server"), _nixl("meta-client")
    value = torch.arange(1024)
    try:
        peer = srv.listen(handle=lambda *_: PayloadReply(payload={"x": value}))
        cli.start_client()
        with patch.object(rdma_client, "PayloadAssembler", side_effect=MemoryError), pytest.raises(MemoryError):
            await cli.request(peer, RequestHeader(Operation.GET))
        reply = await cli.request(peer, RequestHeader(Operation.GET))
        assert reply.payload is not None
        torch.testing.assert_close(reply.payload["x"], value)
        assert srv._server is not None and srv._server.isolated_buffer_count == 0
    finally:
        cli.shutdown()
        srv.shutdown()


@pytest.mark.asyncio
async def test_server_isolation_metadata_failure_and_fatal_cap(monkeypatch):
    """Replacement get_agent_metadata() failure releases new_lease; exceeding SERVER_MAX_ISOLATED_BUFFERS goes fatal."""
    t = torch.arange(16 * 1024, dtype=torch.float32)  # 64 KiB

    with _reap_test_retained_arenas():
        # 1. get_agent_metadata() fails during replacement -> only the 1 isolated old arena is pinned.
        srv_meta = _nixl("srv-meta-fail", confirm_grace_timeout_s=0.1)
        try:
            peer = srv_meta.listen(handle=lambda h, d: PayloadReply(meta={"ok": True}))
            assert srv_meta._server is not None and isinstance(srv_meta.agent, _StubNixlAgent)
            with bp._RETAINED_ARENAS_LOCK:
                retained_before = len(bp._RETAINED_ARENAS)
            monkeypatch.setattr(
                srv_meta.agent,
                "get_agent_metadata",
                MagicMock(side_effect=RuntimeError("simulated metadata export failure")),
            )
            await _drop_exposed_put_window(peer, t, confirm_grace_s=0.1)
            deadline = time.monotonic() + 2.0
            while srv_meta.fatal_error is None:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            assert srv_meta._server.isolated_buffer_count == 1
            assert "simulated metadata export failure" in str(srv_meta.fatal_error)
            with bp._RETAINED_ARENAS_LOCK:
                assert len(bp._RETAINED_ARENAS) - retained_before == 1
            assert len(srv_meta.agent.registrations) == 1 and len(srv_meta.agent.deregister_calls) == 1
        finally:
            srv_meta.shutdown()

        # 2. Exceeding SERVER_MAX_ISOLATED_BUFFERS enters sticky fatal.
        monkeypatch.setattr(rdma_server, "SERVER_MAX_ISOLATED_BUFFERS", 1)
        srv_cap = _nixl("srv-cap", confirm_grace_timeout_s=0.1)
        try:
            peer2 = srv_cap.listen(handle=lambda h, d: PayloadReply(meta={"ok": True}))
            assert srv_cap._server is not None
            await _drop_exposed_put_window(peer2, t, confirm_grace_s=0.1)
            deadline = time.monotonic() + 2.0
            while srv_cap._server.isolated_buffer_count < 1 or srv_cap._server._window_lease is None:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            await _drop_exposed_put_window(peer2, t, confirm_grace_s=0.1)
            deadline = time.monotonic() + 2.0
            while srv_cap.fatal_error is None:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            assert "isolated buffer cap exceeded" in str(srv_cap.fatal_error)
        finally:
            srv_cap.shutdown()


@pytest.mark.asyncio
async def test_client_dma_safety_pre_dma_recovery_and_inflight_fatal_isolation(monkeypatch):
    """Pre-DMA errors keep endpoints usable; in-flight PROC timeout / ERR isolate client slot and go sticky fatal."""
    srv_delay = threading.Event()
    srv_delay.set()
    store: dict[str, dict[str, Any]] = {}

    def handle(header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        srv_delay.wait(timeout=2.0)
        if header.operation == Operation.PUT and data is not None:
            store[header.params["key"]] = data
            return PayloadReply(meta={"ok": True})
        return PayloadReply(meta={"ok": True}, payload=store.get(header.params["key"], data))

    srv = _nixl("srv-safety")
    cli_ok = _nixl("cli-ok", request_timeout_s=0.15)
    cli_stuck = _nixl("cli-stuck", request_timeout_s=0.15)
    cli_err = _nixl("cli-err", request_timeout_s=2.0)

    with _reap_test_retained_arenas():
        try:
            peer = srv.listen(handle=handle)
            assert srv._server is not None
            t = torch.arange(4 * 1024, dtype=torch.float32)  # 16 KiB

            # 1. Pre-RDMA timeout waiting for WindowReady -> transient=True, endpoints stay healthy.
            cli_ok.start_client()
            srv_delay.clear()
            with pytest.raises(TransferTimeout) as exc_to:
                await cli_ok.request(peer, RequestHeader(Operation.GET, {"key": "slow"}))
            assert exc_to.value.transient is True and cli_ok.fatal_error is None
            srv_delay.set()

            # 2. First add_remote_agent() error & pre-DMA initialize_xfer() error do not isolate slot or SU.
            ok_agent, ok_pool = cli_ok.agent, cli_ok.buffer_pool
            assert isinstance(ok_agent, _StubNixlAgent) and ok_pool is not None
            orig_add = ok_agent.add_remote_agent
            orig_init = ok_agent.initialize_xfer
            fail_add, fail_init = True, True

            def _fail_first_add(meta: bytes) -> bytes:
                nonlocal fail_add
                if fail_add:
                    fail_add = False
                    raise RuntimeError("transient add_remote_agent error")
                return orig_add(meta)

            def _fail_first_init(*args: Any, **kwargs: Any) -> _StubHandle:
                nonlocal fail_init
                if fail_init:
                    fail_init = False
                    raise RuntimeError("simulated initialize_xfer rejection")
                return orig_init(*args, **kwargs)

            monkeypatch.setattr(ok_agent, "add_remote_agent", _fail_first_add)
            monkeypatch.setattr(ok_agent, "initialize_xfer", _fail_first_init)
            for _ in range(2):
                with pytest.raises(TransferError):
                    await cli_ok.request(peer, RequestHeader(Operation.PUT, {"key": "k"}), send={"t": t})
                assert cli_ok.fatal_error is None
                assert ok_pool.isolated_slots == 0 and srv._server.isolated_buffer_count == 0
            await cli_ok.request(peer, RequestHeader(Operation.PUT, {"key": "k"}), send={"t": t})
            rep = await cli_ok.request(peer, RequestHeader(Operation.GET, {"key": "k"}))
            assert rep.payload is not None
            torch.testing.assert_close(rep.payload["t"], t)

            # 3. In-flight stuck PROC timeout -> isolates slot, never releases active handle, enters sticky fatal.
            cli_stuck.start_client()
            stuck_agent, stuck_pool = cli_stuck.agent, cli_stuck.buffer_pool
            assert isinstance(stuck_agent, _StubNixlAgent) and stuck_pool is not None
            stuck_agent.xfer_mode = "stuck_proc"
            with pytest.raises(TransferError) as exc_stuck:
                await cli_stuck.request(peer, RequestHeader(Operation.PUT, {"key": "stuck"}), send={"t": t})
            assert exc_stuck.value.transient is False and cli_stuck.fatal_error is not None
            assert stuck_pool.isolated_slots == 1
            assert stuck_agent.released_handles == [] and stuck_agent.deregister_calls == []
            with pytest.raises(TransferError) as exc_again:
                await cli_stuck.request(peer, RequestHeader(Operation.PUT, {"key": "stuck2"}), send={"t": t})
            assert exc_again.value.transient is False

            # 4. Native ERR state -> releases settled handle, isolates slot, enters sticky fatal.
            cli_err.start_client()
            err_agent, err_pool = cli_err.agent, cli_err.buffer_pool
            assert isinstance(err_agent, _StubNixlAgent) and err_pool is not None
            err_agent.xfer_mode = "err"
            with pytest.raises(TransferError) as exc_err:
                await cli_err.request(peer, RequestHeader(Operation.PUT, {"key": "err"}), send={"t": t})
            assert exc_err.value.transient is False and cli_err.fatal_error is not None
            assert err_pool.isolated_slots == 1 and len(err_agent.released_handles) == 1
        finally:
            srv_delay.set()
            cli_ok.shutdown()
            cli_stuck.shutdown()
            cli_err.shutdown()
            srv.shutdown()


# =============================================================================
# 3. TCP Connection Lifecycle Cleanup Without GC
# =============================================================================


def test_sync_client_close_and_closed_loop_release_tcp_connections_without_gc():
    """TransferQueueClient.close() and closed-loop shutdown drop SU TCP connections immediately without GC."""
    srv = _nixl("srv-close", inline_threshold_bytes=1024)
    ctrl_info = ZMQServerInfo(
        role=Role.CONTROLLER, id="ctrl-close", ip="127.0.0.1", ports={"request_handle_socket": "1"}
    )
    peer = srv.listen(handle=lambda h, d: PayloadReply(meta={"ok": True}, payload={"t": torch.ones(4)}))
    assert srv._server is not None

    def _wait_conn_count(expected: int, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + timeout
        while len(srv._server._conn_tasks) != expected:
            assert time.monotonic() < deadline, f"expected {expected} SU conns, got {len(srv._server._conn_tasks)}"
            time.sleep(0.01)

    was_gc_enabled = gc.isenabled()
    gc.disable()
    try:
        for idx in range(4):
            tq_cli = TransferQueueClient(client_id=f"sync-cli-{idx}", controller_info=ctrl_info)
            nixl_cli = _nixl(f"nixl-cli-{idx}", inline_threshold_bytes=1024)
            nixl_cli.start_client()
            tq_cli.storage_manager = SimpleNamespace(payload_transfer=nixl_cli, close=nixl_cli.shutdown)
            rep = tq_cli._run_coroutine(nixl_cli.request(peer, RequestHeader(Operation.GET, {"key": "k"})))
            assert rep.payload is not None
            _wait_conn_count(1)
            tq_cli.close()
            _wait_conn_count(0)

        nixl_cli2 = _nixl("nixl-cli-closed-loop", inline_threshold_bytes=1024)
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
# 4. Real NIXL/UCX Integration Tests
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
