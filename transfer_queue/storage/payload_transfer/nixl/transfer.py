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

"""NIXL/UCX RDMA PayloadTransfer adapter for SimpleStorage.

Architecture:
- Reuses ``RegisteredBufferPool``, ``codec`` / ``direct_get``, shared 1-in-1-out TCP ``signaling``,
  and Linux NUMA/RDMA ``affinity_utils`` / ``rdma_utils``.
- ``NixlPayloadTransfer`` delegates to ``NixlServer`` (single-lane passive SU fixed window) and
  ``NixlClient`` (client-driven one-sided NIXL ``WRITE`` for PUT/UPDATE and ``READ`` for GET).
- Only StorageUnits expose registered RDMA addresses; clients never expose local memory to peers.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping
from typing import Any

from transfer_queue.storage.payload_transfer.base import (
    DirectTensorDestination,
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    PayloadTransfer,
    PayloadTransferFactory,
    RequestHeader,
    StorageHandler,
)
from transfer_queue.storage.payload_transfer.buffer_pool import RegisteredBufferPool
from transfer_queue.storage.payload_transfer.errors import TransferError
from transfer_queue.storage.payload_transfer.nixl.client import NixlClient
from transfer_queue.storage.payload_transfer.nixl.server import NixlServer
from transfer_queue.storage.payload_transfer.nixl.utils import (
    AgentFactory,
    NixlAgentProtocol,
    NixlSettings,
    extract_nixl_config,
)
from transfer_queue.utils.affinity_utils import (
    LocalAffinityPlan,
    plan_storage_unit_affinity,
    resolve_affinity_enabled,
)
from transfer_queue.utils.rdma_utils import discover_rdma_devices, normalize_device_filter

__all__ = ["NixlPayloadTransfer"]


@PayloadTransferFactory.register("nixl")
class NixlPayloadTransfer(PayloadTransfer):
    """Client-driven one-sided RDMA ``PayloadTransfer`` backed by NIXL (UCX plugin by default)."""

    supports_direct_get: bool = True

    def __init__(
        self,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        affinity_plan: LocalAffinityPlan | None = None,
        agent_factory: AgentFactory | None = None,
    ) -> None:
        """Create a NIXL transfer adapter from a ``payload_transfer.nixl`` config dict."""
        self._cfg: NixlSettings = NixlSettings.from_config(
            owner_id=owner_id,
            config=config,
            affinity_plan=affinity_plan,
            agent_factory=agent_factory,
        )
        self._lock = threading.Lock()
        self._closed = False
        self._server: NixlServer | None = None
        self._client: NixlClient | None = None

    @classmethod
    def plan_server_affinity(cls, config: Mapping[str, Any] | None) -> LocalAffinityPlan | None:
        """Plan StorageUnit NUMA CPU and RDMA NIC affinity for NIXL/UCX."""
        if not isinstance(config, Mapping):
            return None
        affinity_conf = config.get("affinity")
        if not resolve_affinity_enabled(affinity_conf, is_rdma_backend=True):
            return None

        nixl_conf = extract_nixl_config(config)
        device_filter = normalize_device_filter(nixl_conf.get("devices"))
        discovered = discover_rdma_devices(allowed_devices=device_filter)
        if not resolve_affinity_enabled(affinity_conf, is_rdma_backend=bool(discovered)):
            return None

        run_id = config.get("_run_id")
        return plan_storage_unit_affinity(
            local_rank=int(config.get("_local_rank", 0)),
            local_world_size=int(config.get("_local_world_size", 1)),
            run_id=str(run_id) if run_id else None,
            rdma_devices=discovered,
        )

    @classmethod
    def from_server_config(
        cls,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        affinity_plan: LocalAffinityPlan | None = None,
        agent_factory: AgentFactory | None = None,
        **kwargs: Any,
    ) -> NixlPayloadTransfer:
        """Create a server-side NIXL adapter from a SimpleStorage config."""
        return cls(
            owner_id=owner_id,
            config=extract_nixl_config(config),
            affinity_plan=affinity_plan,
            agent_factory=agent_factory,
        )

    @classmethod
    def from_client_config(
        cls,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        peers: Mapping[str, PayloadPeerInfo] | None = None,
        agent_factory: AgentFactory | None = None,
        **kwargs: Any,
    ) -> NixlPayloadTransfer:
        """Create and eagerly initialize a client-side NIXL adapter from a SimpleStorage config."""
        transfer = cls(
            owner_id=owner_id,
            config=extract_nixl_config(config),
            agent_factory=agent_factory,
        )
        cls._validate_peer_backends(peers, transfer._cfg.backends)
        try:
            transfer.start_client()
        except BaseException:
            transfer.shutdown()
            raise
        return transfer

    @staticmethod
    def _validate_peer_backends(peers: Mapping[str, PayloadPeerInfo] | None, client_backends: tuple[str, ...]) -> None:
        if not peers:
            return
        client_set = set(client_backends)
        for su_id, peer in peers.items():
            if peer.backend != "nixl" or not isinstance(peer.address, Mapping):
                continue
            raw_backends = peer.address.get("backends")
            if isinstance(raw_backends, list | tuple) and raw_backends:
                peer_set = {str(b) for b in raw_backends}
                if not (client_set & peer_set):
                    raise ValueError(
                        f"NIXL backend mismatch with storage unit {su_id}: client backends={list(client_backends)}, "
                        f"storage unit backends={list(raw_backends)}."
                    )

    @property
    def agent(self) -> NixlAgentProtocol | None:
        """Return the active NIXL agent (for inspection and testing)."""
        if self._server is not None:
            return self._server.agent
        if self._client is not None:
            return self._client.agent
        return None

    @property
    def agent_name(self) -> str:
        """Return this endpoint's NIXL agent name, or ``''`` if uninitialized."""
        if self._server is not None:
            return self._server.agent_name
        if self._client is not None:
            return self._client.agent_name
        return ""

    @property
    def buffer_pool(self) -> RegisteredBufferPool | None:
        """Return the active staging buffer pool for inspection and testing."""
        if self._server is not None:
            return self._server.buffer_pool
        if self._client is not None:
            return self._client.buffer_pool
        return None

    @property
    def fatal_error(self) -> BaseException | None:
        """Return the fatal endpoint error if this endpoint has failed permanently."""
        if self._server is not None and self._server.fatal_error is not None:
            return self._server.fatal_error
        if self._client is not None and self._client.fatal_error is not None:
            return self._client.fatal_error
        return None

    def describe_peer(self, peer_info: PayloadPeerInfo) -> str | None:
        """Describe a NIXL StorageUnit peer for diagnostic error messages."""
        if peer_info.backend != "nixl" or not isinstance(peer_info.address, Mapping):
            return None
        addr = peer_info.address
        host = addr.get("host")
        host_str = f"[{host}]" if isinstance(host, str) and ":" in host and not host.startswith("[") else str(host)
        return f"nixl={host_str}:{addr.get('port')} (agent={addr.get('agent')}, backends={addr.get('backends')})"

    async def diagnose_peer(self, peer_info: PayloadPeerInfo) -> str | None:
        """Check TCP reachability of a NIXL StorageUnit's signaling endpoint."""
        if peer_info.backend != "nixl" or not isinstance(peer_info.address, Mapping):
            return None
        host = peer_info.address.get("host")
        port = peer_info.address.get("port")
        if host is None or port is None:
            return None
        try:
            _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=5)
            writer.close()
            return "nixl_sig=up"
        except Exception as exc:
            return f"nixl_sig=down({type(exc).__name__})"

    def listen(self, *, handle: StorageHandler, address: Any = None) -> PayloadPeerInfo:
        """Start the dedicated server-side NIXL + TCP signaling endpoint."""
        with self._lock:
            if self._closed:
                raise TransferError("NixlPayloadTransfer is already shut down", transient=False)
            if self._server is not None:
                raise RuntimeError("NixlPayloadTransfer.listen() was already called")
            self._server = NixlServer(self._cfg, handle=handle, address=address)
            return self._server.peer_info

    def start_client(self) -> None:
        """Eagerly initialize the client-side NIXL agent and pre-registered staging pool."""
        with self._lock:
            if self._closed:
                raise TransferError("NixlPayloadTransfer is shut down", transient=False)
            if self._client is None:
                self._client = NixlClient(self._cfg)

    async def request(
        self,
        peer_info: PayloadPeerInfo,
        header: RequestHeader,
        *,
        send: dict[str, Any] | None = None,
        destinations: Mapping[str, DirectTensorDestination] | None = None,
    ) -> PayloadReply:
        """Execute one ``PUT``, ``UPDATE``, or ``GET`` against ``peer_info``."""
        client = self._client
        if client is None:
            raise TransferError("NIXL client is not started or already shut down", transient=False)
        if peer_info.backend != "nixl" or not isinstance(peer_info.address, Mapping):
            raise TransferError(f"Invalid NIXL peer descriptor: {peer_info!r}", transient=False)
        if header.operation == Operation.GET:
            if send is not None:
                raise ValueError("GET does not accept send field data")
        else:
            if send is None:
                raise ValueError(f"{header.operation.value} requires send field data")
            if destinations is not None:
                raise ValueError(f"{header.operation.value} does not accept GET destinations")

        addr = peer_info.address
        return await client.request(
            (str(addr["host"]), int(addr["port"])), header, send=send, destinations=destinations
        )

    def shutdown(self) -> None:
        """Shut down active server and/or client endpoints cleanly and idempotently."""
        with self._lock:
            self._closed = True
            server = self._server
            client = self._client
            self._server = None
            self._client = None

        if client is not None:
            client.shutdown()
        if server is not None:
            server.shutdown()
