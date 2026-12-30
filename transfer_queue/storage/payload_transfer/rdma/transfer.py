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

"""Shared ``RdmaPayloadTransfer`` base class for one-sided RDMA SimpleStorage adapters."""

from __future__ import annotations

import asyncio
import threading
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

from transfer_queue.storage.payload_transfer.base import (
    DirectTensorDestination,
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    PayloadTransfer,
    RequestHeader,
    StorageHandler,
)
from transfer_queue.storage.payload_transfer.buffer_pool import RegisteredBufferPool
from transfer_queue.storage.payload_transfer.errors import TransferError
from transfer_queue.storage.payload_transfer.rdma.client import RdmaClient, RdmaClientEngine
from transfer_queue.storage.payload_transfer.rdma.config import RdmaSettings
from transfer_queue.storage.payload_transfer.rdma.server import RdmaServer, RdmaServerEngine
from transfer_queue.storage.payload_transfer.write_batch import WriteBatch
from transfer_queue.utils.affinity_utils import (
    LocalAffinityPlan,
    plan_storage_unit_affinity,
    resolve_affinity_enabled,
)
from transfer_queue.utils.rdma_utils import RdmaDeviceInfo


class RdmaPayloadTransfer(PayloadTransfer):
    """Shared base adapter for client-driven one-sided RDMA ``PayloadTransfer`` backends."""

    supports_direct_get: bool = True
    _backend_name: str = ""
    _diag_tag: str = "rdma_sig"

    def __init__(self, cfg: RdmaSettings) -> None:
        self._cfg = cfg
        self._lock = threading.Lock()
        self._closed = False
        self._server: RdmaServer | None = None
        self._client: RdmaClient | None = None

    @classmethod
    @abstractmethod
    def _resolve_server_rdma_devices(cls, config: Mapping[str, Any]) -> tuple[bool, Sequence[RdmaDeviceInfo]]:
        """Return ``(is_rdma, discovered_devices)`` for StorageUnit affinity planning."""

    @classmethod
    def plan_server_affinity(cls, config: Mapping[str, Any] | None) -> LocalAffinityPlan | None:
        """Plan StorageUnit NUMA CPU and RDMA NIC affinity before backend threads start.

        Short-circuits before probing RDMA sysfs when ``affinity.enabled`` is explicitly ``false``.
        """
        if not isinstance(config, Mapping):
            return None
        affinity_conf = config.get("affinity")
        if not resolve_affinity_enabled(affinity_conf, is_rdma_backend=True):
            return None

        is_rdma, discovered = cls._resolve_server_rdma_devices(config)
        if not resolve_affinity_enabled(affinity_conf, is_rdma_backend=is_rdma):
            return None

        run_id = config.get("_run_id")
        return plan_storage_unit_affinity(
            local_rank=int(config.get("_local_rank", 0)),
            local_world_size=int(config.get("_local_world_size", 1)),
            run_id=str(run_id) if run_id else None,
            rdma_devices=discovered if is_rdma else (),
        )

    @abstractmethod
    def _build_server_engine(self, *, address: Any = None) -> RdmaServerEngine:
        """Create and initialize the backend-specific server engine."""

    @abstractmethod
    def _build_client_engine(self) -> RdmaClientEngine:
        """Create and initialize the backend-specific client engine."""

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

    async def diagnose_peer(self, peer_info: PayloadPeerInfo) -> str | None:
        """Check TCP reachability of a StorageUnit's RDMA signaling endpoint."""
        if peer_info.backend != self._backend_name or not isinstance(peer_info.address, Mapping):
            return None
        host = peer_info.address.get("host")
        port = peer_info.address.get("port")
        if host is None or port is None:
            return None
        try:
            _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=5)
            writer.close()
            return f"{self._diag_tag}=up"
        except Exception as exc:
            return f"{self._diag_tag}=down({type(exc).__name__})"

    def listen(self, *, handle: StorageHandler, address: Any = None) -> PayloadPeerInfo:
        """Start the dedicated server-side RDMA + TCP signaling endpoint."""
        with self._lock:
            if self._closed:
                raise TransferError(f"{type(self).__name__} is already shut down", transient=False)
            if self._server is not None:
                raise RuntimeError(f"{type(self).__name__}.listen() was already called")
            engine = self._build_server_engine(address=address)
            self._server = RdmaServer(self._cfg, engine, handle=handle)
            return self._server.peer_info

    def start_client(self) -> None:
        """Eagerly initialize the client-side RDMA engine and pre-registered staging pool."""
        with self._lock:
            if self._closed:
                raise TransferError(f"{type(self).__name__} is shut down", transient=False)
            if self._client is None:
                engine = self._build_client_engine()
                self._client = RdmaClient(self._cfg, engine)

    @staticmethod
    def prepare_shard(batch: WriteBatch, positions: list[int]) -> dict[str, Any]:
        """Defer irregular dense gathers until the codec writes the staging window."""
        return batch.select(positions, indexed=True)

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
            raise TransferError(f"{type(self).__name__} client is not started or already shut down", transient=False)
        if peer_info.backend != self._backend_name or not isinstance(peer_info.address, Mapping):
            raise TransferError(f"Invalid {self._backend_name} peer descriptor: {peer_info!r}", transient=False)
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
