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

"""Mooncake TransferEngine RDMA PayloadTransfer facade for SimpleStorage.

Architecture:
- ``MooncakeTEPayloadTransfer`` delegates to ``_MooncakeTEServer`` (single-request StorageUnit
  lane backed by one fixed pre-registered window with per-chunk monotonic authorization IDs) and
  ``_MooncakeTEClient`` (client-driven ``transfer_sync_write`` for PUT with local double-buffered
  prefetch, ``transfer_sync_read`` for GET with unpack overlap, and async buffer-pool waiting).
- Only the StorageUnit exposes registered RDMA addresses; clients never expose local memory to
  remote peers.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any

from transfer_queue.storage.payload_transfer._mooncake_client import _MooncakeTEClient
from transfer_queue.storage.payload_transfer._mooncake_common import (
    MooncakeTEConfig as MooncakeTEConfig,
)
from transfer_queue.storage.payload_transfer._mooncake_common import (
    TransferEngineProtocol as TransferEngineProtocol,
)
from transfer_queue.storage.payload_transfer._mooncake_server import _MooncakeTEServer
from transfer_queue.storage.payload_transfer.base import (
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    PayloadTransfer,
    RequestHeader,
    StorageHandler,
)
from transfer_queue.storage.payload_transfer.buffer_pool import RegisteredBufferPool
from transfer_queue.storage.payload_transfer.errors import TransferError


def _default_mooncake_engine_factory() -> TransferEngineProtocol:
    try:
        from mooncake.engine import TransferEngine
    except ImportError as exc:
        raise ImportError(
            "Mooncake TransferEngine is not installed. Install with: pip install mooncake-transfer-engine"
        ) from exc
    return TransferEngine()


class MooncakeTEPayloadTransfer(PayloadTransfer):
    """Client-driven one-sided RDMA ``PayloadTransfer`` backed by Mooncake ``TransferEngine``."""

    def __init__(self, config: MooncakeTEConfig) -> None:
        """Create a MooncakeTE transfer adapter from one validated ``MooncakeTEConfig``."""
        if not isinstance(config, MooncakeTEConfig):
            raise TypeError(f"MooncakeTEPayloadTransfer requires a MooncakeTEConfig instance, got {type(config)!r}")
        if config.engine_factory is None:
            config = replace(config, engine_factory=_default_mooncake_engine_factory)

        self._cfg = config
        self._lock = threading.Lock()
        self._closed = False
        self._server: _MooncakeTEServer | None = None
        self._client: _MooncakeTEClient | None = None

    @property
    def config(self) -> MooncakeTEConfig:
        """Return the validated endpoint configuration."""
        return self._cfg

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
