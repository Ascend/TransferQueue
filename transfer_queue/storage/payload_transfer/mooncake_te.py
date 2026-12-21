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
- ``MooncakeTEPayloadTransfer`` delegates to ``_MooncakeTEServer`` (single-request StorageUnit
  lane backed by one fixed pre-registered window with per-chunk monotonic authorization IDs) and
  ``_MooncakeTEClient`` (client-driven ``transfer_sync_write`` for PUT and ``transfer_sync_read``
  for GET over a fixed-slot pre-registered staging pool).
- Only the StorageUnit exposes registered RDMA addresses; clients never expose local memory to
  remote peers.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping
from typing import Any

from transfer_queue.storage.payload_transfer._mooncake_client import _MooncakeTEClient
from transfer_queue.storage.payload_transfer._mooncake_common import (
    EngineFactory,
    FatalCallback,
    TransferEngineProtocol,
    _MooncakeTESettings,
    extract_mooncake_te_config,
    parse_mooncake_te_settings,
    probe_rdma_available,
)
from transfer_queue.storage.payload_transfer._mooncake_server import _MooncakeTEServer
from transfer_queue.storage.payload_transfer.base import (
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
from transfer_queue.utils.affinity_utils import LocalAffinityPlan, normalize_device_filter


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

    def __init__(
        self,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        affinity_plan: LocalAffinityPlan | None = None,
        engine_factory: EngineFactory | None = None,
        on_fatal: FatalCallback | None = None,
    ) -> None:
        """Create a MooncakeTE transfer adapter from a ``payload_transfer.mooncake_te`` config dict."""
        self._cfg: _MooncakeTESettings = parse_mooncake_te_settings(
            owner_id=owner_id,
            config=config,
            affinity_plan=affinity_plan,
            engine_factory=engine_factory or _default_mooncake_engine_factory,
            on_fatal=on_fatal,
        )
        self._lock = threading.Lock()
        self._closed = False
        self._server: _MooncakeTEServer | None = None
        self._client: _MooncakeTEClient | None = None

    @classmethod
    def uses_rdma(cls, config: Mapping[str, Any] | None) -> tuple[bool, str | None]:
        """Return ``(uses_rdma, device_filter)`` from ``payload_transfer.mooncake_te``."""
        te_conf = extract_mooncake_te_config(config)
        protocol = str(te_conf.get("protocol", "auto")).strip().lower()
        device_filter = normalize_device_filter(te_conf.get("devices"))
        has_rdma, _ = probe_rdma_available(device_filter)
        return protocol == "rdma" or (protocol == "auto" and has_rdma), device_filter

    @classmethod
    def from_server_config(
        cls,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        affinity_plan: LocalAffinityPlan | None = None,
        engine_factory: EngineFactory | None = None,
        on_fatal: FatalCallback | None = None,
        **kwargs: Any,
    ) -> MooncakeTEPayloadTransfer:
        """Create a server-side MooncakeTE adapter from a SimpleStorage config."""
        return cls(
            owner_id=owner_id,
            config=extract_mooncake_te_config(config),
            affinity_plan=affinity_plan,
            engine_factory=engine_factory,
            on_fatal=on_fatal,
        )

    @classmethod
    def from_client_config(
        cls,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        engine_factory: EngineFactory | None = None,
        on_fatal: FatalCallback | None = None,
        **kwargs: Any,
    ) -> MooncakeTEPayloadTransfer:
        """Create and eagerly initialize a client-side MooncakeTE adapter from a SimpleStorage config."""
        transfer = cls(
            owner_id=owner_id,
            config=extract_mooncake_te_config(config),
            engine_factory=engine_factory,
            on_fatal=on_fatal,
        )
        try:
            transfer.start_client()
        except BaseException:
            transfer.shutdown()
            raise
        return transfer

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
            self._server = _MooncakeTEServer(self._cfg, handle=handle, address=address)
            return self._server.peer_info

    def start_client(self) -> None:
        """Eagerly initialize the client-side TransferEngine and pre-registered staging pool."""
        self._ensure_client()

    def _ensure_client(self) -> _MooncakeTEClient:
        with self._lock:
            if self._closed:
                raise TransferError("MooncakeTEPayloadTransfer is shut down", transient=False)
            if self._client is None:
                self._client = _MooncakeTEClient(self._cfg)
            return self._client

    async def request(
        self,
        peer_info: PayloadPeerInfo,
        header: RequestHeader,
        *,
        send: dict[str, Any] | None = None,
    ) -> PayloadReply:
        """Execute one ``PUT``, ``UPDATE``, or ``GET`` against ``peer_info``."""
        if peer_info.backend != "mooncake_te":
            raise TransferError(
                f"MooncakeTEPayloadTransfer received peer for backend {peer_info.backend!r}",
                transient=False,
            )
        addr = peer_info.address
        if not isinstance(addr, dict) or "host" not in addr or "port" not in addr:
            raise TransferError(f"Invalid MooncakeTE peer address: {addr!r}", transient=False)

        if header.operation == Operation.GET:
            if send is not None:
                raise ValueError("GET does not accept send field data")
        elif send is None:
            raise ValueError(f"{header.operation.value} requires send field data")

        client = self._ensure_client()
        peer_key = (str(addr["host"]), int(addr["port"]))
        return await client.request(peer_key, header, send=send)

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
