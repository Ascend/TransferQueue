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

"""Mooncake TransferEngine RDMA PayloadTransfer adapter for SimpleStorage.

Architecture:
- ``MooncakeTEPayloadTransfer`` delegates to ``MooncakeTEServer`` (single-request StorageUnit
  lane backed by one fixed pre-registered window with per-chunk monotonic authorization IDs) and
  ``MooncakeTEClient`` (client-driven ``transfer_sync_write`` for PUT and ``transfer_sync_read``
  for GET over a fixed-slot pre-registered staging pool).
- Only the StorageUnit exposes registered RDMA addresses; clients never expose local memory to
  remote peers.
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
from transfer_queue.storage.payload_transfer.mooncake_te.client import MooncakeTEClient
from transfer_queue.storage.payload_transfer.mooncake_te.server import MooncakeTEServer
from transfer_queue.storage.payload_transfer.mooncake_te.utils import (
    EngineFactory,
    MooncakeTESettings,
    TransferEngineProtocol,
    extract_mooncake_te_config,
    probe_rdma_devices,
)
from transfer_queue.utils.affinity_utils import (
    LocalAffinityPlan,
    plan_storage_unit_affinity,
    resolve_affinity_enabled,
)
from transfer_queue.utils.rdma_utils import normalize_device_filter

__all__ = ["MooncakeTEPayloadTransfer"]


def _default_mooncake_engine_factory() -> TransferEngineProtocol:
    try:
        from mooncake.engine import TransferEngine
    except ImportError as exc:
        raise ImportError(
            "Mooncake TransferEngine is not installed. Install with: pip install mooncake-transfer-engine"
        ) from exc
    return TransferEngine()


@PayloadTransferFactory.register("mooncake_te")
class MooncakeTEPayloadTransfer(PayloadTransfer):
    """Client-driven one-sided RDMA ``PayloadTransfer`` backed by Mooncake ``TransferEngine``."""

    supports_direct_get: bool = True

    def __init__(
        self,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        affinity_plan: LocalAffinityPlan | None = None,
        engine_factory: EngineFactory | None = None,
    ) -> None:
        """Create a MooncakeTE transfer adapter from a ``payload_transfer.mooncake_te`` config dict."""
        self._cfg: MooncakeTESettings = MooncakeTESettings.from_config(
            owner_id=owner_id,
            config=config,
            affinity_plan=affinity_plan,
            engine_factory=engine_factory or _default_mooncake_engine_factory,
        )
        self._lock = threading.Lock()
        self._closed = False
        self._server: MooncakeTEServer | None = None
        self._client: MooncakeTEClient | None = None

    @classmethod
    def plan_server_affinity(cls, config: Mapping[str, Any] | None) -> LocalAffinityPlan | None:
        """Plan StorageUnit NUMA CPU and RDMA NIC affinity for MooncakeTE.

        Short-circuits before probing RDMA devices when ``affinity.enabled`` is explicitly ``false``,
        and scans ``/sys/class/infiniband`` at most once when RDMA affinity applies.
        """
        if not isinstance(config, Mapping):
            return None
        affinity_conf = config.get("affinity")
        # Short-circuit explicit affinity.enabled=false without touching RDMA sysfs.
        if not resolve_affinity_enabled(affinity_conf, is_rdma_backend=True):
            return None

        te_conf = extract_mooncake_te_config(config)
        protocol = str(te_conf.get("protocol", "auto")).strip().lower()
        device_filter = normalize_device_filter(te_conf.get("devices"))

        if protocol != "tcp":
            has_rdma, _force_tcp, discovered = probe_rdma_devices(device_filter)
        else:
            has_rdma, discovered = False, []
        is_rdma = protocol == "rdma" or (protocol == "auto" and has_rdma)
        if not resolve_affinity_enabled(affinity_conf, is_rdma_backend=is_rdma):
            return None

        run_id = config.get("_run_id")
        return plan_storage_unit_affinity(
            local_rank=int(config.get("_local_rank", 0)),
            local_world_size=int(config.get("_local_world_size", 1)),
            run_id=str(run_id) if run_id else None,
            rdma_devices=discovered if is_rdma else (),
        )

    @classmethod
    def from_server_config(
        cls,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        affinity_plan: LocalAffinityPlan | None = None,
        engine_factory: EngineFactory | None = None,
        **kwargs: Any,
    ) -> MooncakeTEPayloadTransfer:
        """Create a server-side MooncakeTE adapter from a SimpleStorage config."""
        return cls(
            owner_id=owner_id,
            config=extract_mooncake_te_config(config),
            affinity_plan=affinity_plan,
            engine_factory=engine_factory,
        )

    @classmethod
    def from_client_config(
        cls,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        peers: Mapping[str, PayloadPeerInfo] | None = None,
        engine_factory: EngineFactory | None = None,
        **kwargs: Any,
    ) -> MooncakeTEPayloadTransfer:
        """Create and eagerly initialize a client-side MooncakeTE adapter from a SimpleStorage config."""
        peer_protocol = cls._resolve_peer_protocol(peers)
        transfer = cls(
            owner_id=owner_id,
            config=extract_mooncake_te_config(config),
            engine_factory=engine_factory,
        )
        try:
            transfer.start_client()
            client_protocol = transfer.actual_protocol
            if peer_protocol is not None and client_protocol and client_protocol != peer_protocol:
                peer_summary = ", ".join(
                    f"{su_id}={peer.address.get('protocol')}"
                    for su_id, peer in (peers or {}).items()
                    if isinstance(peer.address, Mapping) and peer.address.get("protocol")
                )
                raise ValueError(
                    f"MooncakeTE protocol mismatch: client initialized protocol={client_protocol!r}, "
                    f"but storage units advertise protocol={peer_protocol!r} ({peer_summary}). "
                    "Set payload_transfer.mooncake_te.protocol='tcp' across all nodes or ensure RDMA "
                    "devices are available on both client and storage units."
                )
        except BaseException:
            transfer.shutdown()
            raise
        return transfer

    @staticmethod
    def _resolve_peer_protocol(peers: Mapping[str, PayloadPeerInfo] | None) -> str | None:
        if not peers:
            return None
        advertised: dict[str, str] = {}
        for su_id, peer in peers.items():
            if peer.backend != "mooncake_te" or not isinstance(peer.address, Mapping):
                continue
            raw_proto = peer.address.get("protocol")
            if raw_proto is not None and str(raw_proto).strip():
                advertised[su_id] = str(raw_proto).strip().lower()
        if not advertised:
            return None
        protocols = set(advertised.values())
        if len(protocols) > 1:
            summary = ", ".join(f"{su_id}={proto}" for su_id, proto in sorted(advertised.items()))
            raise ValueError(
                f"Mixed MooncakeTE protocols across storage units are not supported ({summary}). "
                "Configure payload_transfer.mooncake_te.protocol='tcp' explicitly or ensure uniform RDMA availability."
            )
        return next(iter(protocols))

    @property
    def actual_protocol(self) -> str:
        """Return the verified active transport protocol (``'rdma'`` or ``'tcp'``), or ``''`` if uninitialized."""
        if self._server is not None:
            return self._server.actual_protocol
        if self._client is not None:
            return self._client.actual_protocol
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
    def segment_name(self) -> str:
        """Return this endpoint's Mooncake segment name (``host:port`` or ``[ipv6]:port``)."""
        if self._server is not None:
            return self._server.segment_name
        if self._client is not None:
            return self._client.segment_name
        return ""

    @property
    def engine(self) -> TransferEngineProtocol | None:
        """Return the active TransferEngine instance (for inspection and testing)."""
        if self._server is not None:
            return self._server.engine
        if self._client is not None:
            return self._client.engine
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
        """Describe a MooncakeTE StorageUnit peer for diagnostic error messages."""
        if peer_info.backend != "mooncake_te" or not isinstance(peer_info.address, Mapping):
            return None
        addr = peer_info.address
        return (
            f"mooncake_te={addr.get('host')}:{addr.get('port')} "
            f"(protocol={addr.get('protocol')}, segment={addr.get('segment')})"
        )

    async def diagnose_peer(self, peer_info: PayloadPeerInfo) -> str | None:
        """Check TCP reachability of a MooncakeTE StorageUnit's signaling endpoint."""
        if peer_info.backend != "mooncake_te" or not isinstance(peer_info.address, Mapping):
            return None
        host = peer_info.address.get("host")
        port = peer_info.address.get("port")
        if host is None or port is None:
            return None
        try:
            _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=5)
            writer.close()
            return "mooncake_sig=up"
        except Exception as exc:
            return f"mooncake_sig=down({type(exc).__name__})"

    def listen(self, *, handle: StorageHandler, address: Any = None) -> PayloadPeerInfo:
        """Start the dedicated server-side Mooncake TE + TCP signaling endpoint."""
        with self._lock:
            if self._closed:
                raise TransferError("MooncakeTEPayloadTransfer is already shut down", transient=False)
            if self._server is not None:
                raise RuntimeError("MooncakeTEPayloadTransfer.listen() was already called")
            self._server = MooncakeTEServer(self._cfg, handle=handle, address=address)
            return self._server.peer_info

    def start_client(self) -> None:
        """Eagerly initialize the client-side TransferEngine and pre-registered staging pool."""
        with self._lock:
            if self._closed:
                raise TransferError("MooncakeTEPayloadTransfer is shut down", transient=False)
            if self._client is None:
                self._client = MooncakeTEClient(self._cfg)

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
            raise TransferError("MooncakeTE client is not started or already shut down", transient=False)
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
