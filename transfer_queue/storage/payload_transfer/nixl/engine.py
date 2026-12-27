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

"""Thin NIXL/UCX server and client engine adapters for ``RdmaServer`` and ``RdmaClient``."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from typing import Any, Literal

from transfer_queue.storage.payload_transfer.buffer_pool import RegisteredBufferPool
from transfer_queue.storage.payload_transfer.errors import TransferError
from transfer_queue.storage.payload_transfer.nixl.utils import (
    NixlAgentProtocol,
    NixlSettings,
    apply_explicit_device_ports,
    create_nixl_registered_pool,
    init_agent,
    normalize_agent_name,
)
from transfer_queue.storage.payload_transfer.rdma.client import PreDmaTransferError, PreDmaTransferTimeout
from transfer_queue.utils.logging_utils import get_logger
from transfer_queue.utils.zmq_utils import get_node_ip_address

logger = get_logger(__name__)

# Retains unreleased in-flight NIXL xfer handles after fatal isolation so nixl_xfer_handle.__del__
# does not invoke releaseXferReq() while DMA may still be active.
_RETAINED_XFER_HANDLES_LOCK = threading.Lock()
_RETAINED_XFER_HANDLES: list[Any] = []


def _resolve_bind_host(cfg: NixlSettings, address: Any) -> str:
    host: str | None = None
    if cfg.local_hostname and cfg.local_hostname.strip():
        host = cfg.local_hostname.strip()
    elif isinstance(address, str) and address.strip():
        host = address.strip()
    else:
        addr_ip = getattr(address, "ip", None)
        if isinstance(addr_ip, str) and addr_ip.strip():
            host = addr_ip.strip()
    if host is None:
        host = get_node_ip_address()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    return host


class NixlServerEngine:
    """``RdmaServerEngine`` implementation backed by ``nixl._api.nixl_agent``."""

    backend_name = "nixl"
    label = "NIXL"

    def __init__(self, cfg: NixlSettings, *, address: Any = None) -> None:
        self._cfg = cfg
        self.bind_host = _resolve_bind_host(cfg, address)

        explicit_devices = cfg.devices or os.environ.get("TQ_RDMA_DEVICES")
        device_hint: tuple[str, ...] | str | None = (
            apply_explicit_device_ports(cfg.affinity_plan.nic_devices, explicit_devices)
            if cfg.affinity_plan is not None and cfg.affinity_plan.nic_devices
            else cfg.devices
        )
        self.agent: NixlAgentProtocol | None
        self.agent, self.agent_name = init_agent(cfg, role="server", device_hint=device_hint)
        self.remote_endpoint_id = self.agent_name

    def allocate_pool(self) -> RegisteredBufferPool:
        """Register a fresh single-slot server window."""
        agent = self.agent
        if agent is None:
            raise TransferError("NIXL server agent is shut down", transient=False)
        return create_nixl_registered_pool(
            agent,
            backends=self._cfg.backends,
            capacity_bytes=self._cfg.server_buffer_bytes,
            numa_node=self._cfg.numa_node,
        )

    def export_window_metadata(self) -> bytes:
        """Export current NIXL agent + registered-window metadata for ``WindowReady.remote_meta``."""
        agent = self.agent
        if agent is None:
            raise TransferError("NIXL agent unavailable for metadata export", transient=False)
        return agent.get_agent_metadata()

    def peer_address(self, host: str, port: int) -> dict[str, Any]:
        """Build the ``PayloadPeerInfo.address`` dict advertised for this StorageUnit."""
        return {
            "host": host,
            "port": port,
            "agent": self.agent_name,
            "backends": list(self._cfg.backends),
        }

    def close(self) -> None:
        """Drop the agent reference once ``RdmaServer`` has closed or pinned all pools."""
        self.agent = None


class NixlClientEngine:
    """``RdmaClientEngine`` implementation managing NIXL remote metadata and one-sided async xfers."""

    backend_name = "nixl"
    label = "NIXL"

    def __init__(self, cfg: NixlSettings) -> None:
        self._cfg = cfg
        self._backends = list(cfg.backends)
        self.agent: NixlAgentProtocol | None
        self.agent, self.agent_name = init_agent(cfg, role="client", device_hint=cfg.devices)

        self._meta_lock = threading.Lock()
        self._meta_cond = threading.Condition(self._meta_lock)
        self._loaded_peers: dict[str, bytes] = {}
        self._loaded_peer_lease_id: dict[str, int] = {}
        self._active_xfers: dict[str, int] = {}

    def allocate_pool(self) -> RegisteredBufferPool:
        """Register the client's fixed-slot staging pool."""
        assert self.agent is not None
        return create_nixl_registered_pool(
            self.agent,
            backends=self._backends,
            capacity_bytes=self._cfg.client_buffer_pool_bytes,
            slot_bytes=self._cfg.effective_client_buffer_bytes,
            numa_node=None,
            max_isolated_slots=0,
        )

    def _begin_peer_xfer(
        self,
        agent: NixlAgentProtocol,
        server_agent: str,
        lease_id: int,
        remote_meta: bytes | None,
        deadline: float,
        is_stopped: Callable[[], bool],
    ) -> None:
        """Ensure ``server_agent`` metadata is loaded monotonically and refcount active transfers."""
        with self._meta_cond:
            loaded_lease_id = self._loaded_peer_lease_id.get(server_agent, 0)
            if lease_id < loaded_lease_id:
                raise PreDmaTransferError(
                    f"Stale NIXL lease_id={lease_id} < loaded {loaded_lease_id} for peer {server_agent!r}",
                    transient=True,
                )
            if remote_meta is not None and self._loaded_peers.get(server_agent) != remote_meta:
                if server_agent in self._loaded_peers:
                    while self._active_xfers.get(server_agent, 0) > 0:
                        if is_stopped():
                            raise PreDmaTransferError(
                                "NIXL client stopped while waiting to reload peer", transient=False
                            )
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise PreDmaTransferTimeout(
                                f"Timed out waiting for in-flight NIXL transfers before reloading peer {server_agent}",
                                transient=True,
                            )
                        self._meta_cond.wait(timeout=min(rem, 0.05))
                    if is_stopped():
                        raise PreDmaTransferError("NIXL client stopped while waiting to reload peer", transient=False)
                    # Re-check monotonic lease_id after waking up so a stale thread never overwrites a newer window.
                    loaded_lease_id = self._loaded_peer_lease_id.get(server_agent, 0)
                    if lease_id < loaded_lease_id:
                        raise PreDmaTransferError(
                            f"Stale NIXL lease_id={lease_id} < loaded {loaded_lease_id} for peer {server_agent!r}",
                            transient=True,
                        )
                    if self._loaded_peers.get(server_agent) != remote_meta:
                        try:
                            agent.remove_remote_agent(server_agent)
                        except Exception:
                            logger.warning("Failed to unload stale NIXL remote agent %s before reload", server_agent)
                        self._loaded_peers.pop(server_agent, None)
                        self._loaded_peer_lease_id.pop(server_agent, None)
                if self._loaded_peers.get(server_agent) != remote_meta:
                    loaded_name = normalize_agent_name(agent.add_remote_agent(remote_meta))
                    if loaded_name != server_agent:
                        raise PreDmaTransferError(
                            f"NIXL remote agent metadata mismatch: expected {server_agent!r}, got {loaded_name!r}",
                            transient=False,
                        )
                    self._loaded_peers[server_agent] = remote_meta
            if server_agent not in self._loaded_peers:
                raise PreDmaTransferError(
                    f"Missing NIXL remote metadata for peer {server_agent!r}",
                    transient=False,
                )
            if lease_id > self._loaded_peer_lease_id.get(server_agent, 0):
                self._loaded_peer_lease_id[server_agent] = lease_id
            self._active_xfers[server_agent] = self._active_xfers.get(server_agent, 0) + 1

    def _end_peer_xfer(self, server_agent: str) -> None:
        with self._meta_cond:
            rem = self._active_xfers.get(server_agent, 0) - 1
            if rem <= 0:
                self._active_xfers.pop(server_agent, None)
                self._meta_cond.notify_all()
            else:
                self._active_xfers[server_agent] = rem

    def transfer_blocking(
        self,
        *,
        op: Literal["WRITE", "READ"],
        remote_endpoint: str,
        lease_id: int,
        remote_meta: bytes | None,
        local_ptr: int,
        remote_addr: int,
        length: int,
        deadline: float,
        is_stopped: Callable[[], bool],
    ) -> bool:
        """Execute one one-sided NIXL ``WRITE`` or ``READ`` with pre-DMA vs in-flight safety."""
        agent = self.agent
        if agent is None or is_stopped() or time.monotonic() >= deadline:
            return False

        began_peer_xfer = False
        dma_posted = False
        handle: Any = None
        settled = False
        try:
            self._begin_peer_xfer(agent, remote_endpoint, lease_id, remote_meta, deadline, is_stopped)
            began_peer_xfer = True
            local_descs = agent.get_xfer_descs([(local_ptr, length, 0)], "DRAM")
            remote_descs = agent.get_xfer_descs([(remote_addr, length, 0)], "DRAM")
            handle = agent.initialize_xfer(op, local_descs, remote_descs, remote_endpoint, backends=self._backends)
            if is_stopped() or time.monotonic() >= deadline:
                return False

            dma_posted = True
            state = agent.transfer(handle)
            polls = 0
            while state == "PROC":
                if is_stopped():
                    raise RuntimeError("interrupted while in flight")
                if time.monotonic() >= deadline:
                    raise RuntimeError("timed out in flight")
                if polls < 4:
                    time.sleep(0)
                elif polls < 20:
                    time.sleep(0.00005)
                else:
                    time.sleep(0.0002)
                polls += 1
                state = agent.check_xfer_state(handle)

            settled = True
            if state != "DONE":
                try:
                    agent.release_xfer_handle(handle)
                except Exception:
                    logger.warning("Could not release NIXL %s handle after %s", op, state, exc_info=True)
                raise RuntimeError(f"entered terminal state {state!r}")

            agent.release_xfer_handle(handle)
            return True
        except PreDmaTransferError:
            raise
        except BaseException as exc:
            if dma_posted:
                raise
            raise PreDmaTransferError(
                f"NIXL {op} setup failed (peer={remote_endpoint}, len={length}): {exc}",
                transient=False,
            ) from exc
        finally:
            if dma_posted and not settled:
                with _RETAINED_XFER_HANDLES_LOCK:
                    _RETAINED_XFER_HANDLES.append(handle)
            elif began_peer_xfer:
                # A failed cleanup must not turn a pre-submission timeout into a permanent setup error.
                if not dma_posted and handle is not None:
                    try:
                        agent.release_xfer_handle(handle)
                    except Exception:
                        logger.warning(
                            "Failed to release unsubmitted NIXL %s handle for %s", op, remote_endpoint, exc_info=True
                        )
                self._end_peer_xfer(remote_endpoint)

    def wake_waiters(self) -> None:
        """Wake any threads blocked waiting to reload peer metadata."""
        with self._meta_cond:
            self._meta_cond.notify_all()

    def close(self) -> None:
        """Unload idle remote peers and drop the agent reference."""
        agent = self.agent
        self.agent = None
        if agent is not None:
            with self._meta_cond:
                for peer_name in list(self._loaded_peers):
                    if self._active_xfers.get(peer_name, 0) == 0:
                        try:
                            agent.remove_remote_agent(peer_name)
                        except Exception:
                            logger.debug("Failed to remove NIXL remote agent %s on shutdown", peer_name)
                        self._loaded_peers.pop(peer_name, None)
                        self._loaded_peer_lease_id.pop(peer_name, None)
