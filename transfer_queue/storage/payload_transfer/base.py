# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The TransferQueue Team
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

"""Transport contract for one SimpleStorage payload request."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeAlias

from transfer_queue.storage.payload_transfer.direct_get import DirectTensorDestination as DirectTensorDestination
from transfer_queue.storage.payload_transfer.write_batch import WriteBatch, WriteShard
from transfer_queue.utils.affinity_utils import (
    LocalAffinityPlan,
    plan_storage_unit_affinity,
    resolve_affinity_enabled,
)
from transfer_queue.utils.enum_utils import ExplicitEnum


class Operation(ExplicitEnum):
    """Logical data-plane storage operation."""

    PUT = "PUT"
    GET = "GET"
    UPDATE = "UPDATE"


class PayloadPeerInfo:
    """Opaque peer discovery descriptor for one StorageUnit's payload endpoint.

    Kept as a plain class rather than a ``dict`` or ``dataclass`` so OmegaConf
    (with ``allow_objects=True``) stores instances as atomic ``AnyNode`` objects
    without ``${...}`` interpolation or dumping binary descriptors into logs.
    """

    def __init__(self, backend: str, address: Any = None):
        self.backend = backend
        self.address = address

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PayloadPeerInfo):
            return NotImplemented
        return self.backend == other.backend and self.address == other.address

    def __repr__(self) -> str:
        if isinstance(self.address, bytes | bytearray | memoryview):
            addr_repr = f"<{len(self.address)} bytes>"
        else:
            text = repr(self.address) if isinstance(self.address, str) else str(self.address)
            addr_repr = text if len(text) <= 96 else f"{text[:93]}..."
        return f"PayloadPeerInfo(backend={self.backend!r}, address={addr_repr})"

    __str__ = __repr__


@dataclass(frozen=True)
class RequestHeader:
    """Control parameters for one logical storage operation.

    ``params`` may carry arbitrary serializable Python objects (such as ``data_parser``,
    ``merge_fn``, ``parser_args``, and per-sample metadata) and scales with sample count;
    backends must not assume a tiny fixed control-frame size ceiling.
    """

    operation: Operation
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PayloadReply:
    """Result of one storage payload operation."""

    meta: dict[str, Any] = field(default_factory=dict)
    payload: dict[str, Any] | None = None
    wire_bytes: int = 0
    direct_fields: frozenset[str] = frozenset()


StorageHandler: TypeAlias = Callable[[RequestHeader, dict[str, Any] | None], PayloadReply]


class PayloadTransfer(ABC):
    """Pluggable SimpleStorage data-plane transport.

    Each backend owns its own peer connection establishment, reuse, fault isolation,
    and teardown. When a failure occurs on a multiplexed endpoint or remote agent, the
    backend decides whether only that request failed or the peer handle must be retired
    after draining in-flight operations and retaining accessible memory.
    """

    # True when ``request(..., destinations=...)`` can unpack GET CPU tensor rows directly
    # into caller-preallocated buffers instead of allocating intermediate receive buffers.
    supports_direct_get: bool = False

    # ==================== Server-side (called by SimpleStorageUnit) ====================

    @abstractmethod
    def listen(self, *, handle: StorageHandler, address: Any = None) -> PayloadPeerInfo:
        """Bind ``handle`` to a server endpoint and return peer discovery metadata.

        A backend may either start its own dedicated listener or attach ``handle`` to a
        host-owned listener supplied via ``address`` (for example when control-plane RPCs
        share the same port). ``SimpleStorageUnit`` synchronizes storage state internally,
        so transport threads may invoke ``handle`` directly once request field data is ready.

        Server-side lifetime:
            ``SimpleStorageUnit`` retains decoded ``PUT`` / ``UPDATE`` field values by reference
            until overwritten or cleared, without mutating their underlying buffers in place.
            Backends must ensure backing memory stays valid for that storage lifetime rather
            than returning views into transport receive buffers reclaimed when ``handle`` exits
            (in-place mutability on the server is not required).
        """

    # ==================== Client-side (called by AsyncSimpleStorageManager) ====================

    @staticmethod
    def prepare_shard(batch: WriteBatch, positions: list[int]) -> WriteShard:
        """Select the peer's rows before dispatch so retries reuse the selection."""
        shard = WriteShard(batch, positions)
        shard.fields = {name: shard.select(value) for name, value in batch.fields.items()}
        # Eager selection is complete. Keeping the temporary index can pin pages between large row buffers.
        shard.indices = None
        return shard

    @abstractmethod
    async def request(
        self,
        peer_info: PayloadPeerInfo,
        header: RequestHeader,
        *,
        send: WriteShard | None = None,
        destinations: Mapping[str, DirectTensorDestination] | None = None,
    ) -> PayloadReply:
        """Send one storage request to ``peer_info`` and await its ``PayloadReply``.

        Write path (``PUT`` / ``UPDATE``):
            Pass the result of ``prepare_shard`` or ``WriteShard.full(fields)`` in
            ``send`` (``destinations`` must be ``None``). Only selected rows go on the wire. Returns
            ``PayloadReply(meta=..., payload=None)`` after the StorageUnit commits the write. Once
            returned, the backend no longer reads ``send`` and source buffers may be reused.

        Read path (``GET``, ``send=None``):
            Backend allocates receive buffers and returns decoded field values in ``reply.payload``.
            When ``supports_direct_get`` is True and ``destinations`` supplies a matching
            ``DirectTensorDestination`` for a field, the backend may unpack matching rows directly
            into the destination column. Only after all copies succeed, report those fields in
            ``reply.direct_fields`` locally. Return all other fields in ``reply.payload``. Returned
            field values must carry caller-owned, writable buffers safe to retain and mutate after
            ``request()`` returns (non-tensor / NumPy values are not repacked by
            ``AsyncSimpleStorageManager`` before reaching user code).

        Errors and in-flight memory:
            - ``StorageRejected``: StorageUnit rejected a delivered request; peer state stays usable.
            - ``TransferTimeout`` / ``TransferError``: set ``transient=True`` only when retrying on
              a healthy connection may succeed. Retain any ``send`` memory still accessed by
              in-flight native operations until safe.
        """

    # ==================== Shared Lifecycle ====================

    @abstractmethod
    def shutdown(self) -> None:
        """Stop admitting new requests and release resources created by this adapter.

        Called synchronously by ``SimpleStorageUnit`` or ``AsyncSimpleStorageManager``:
        - Server-side (``SimpleStorageUnit``): stop admitting new requests and wait for any
          active ``handle`` invocation to finish so ``handle`` is never called after return.
        - Client-side (``AsyncSimpleStorageManager``): matching ``AsyncTransferQueueClient.close()``,
          callers must finish or cancel in-flight ``request()`` coroutines first; requests queued
          behind internal concurrency gates must not be sent after ``shutdown()`` returns, and any
          buffers still referenced by cancelled native operations must be retained until safe.
        - Host-supplied listeners (passed via ``address``) and shared socket pools remain owned
          and closed by their creator rather than by ``shutdown()``.
        """

    # ==================== Optional Hooks (Discovery / Affinity / Diagnostics) ====================

    @classmethod
    def plan_server_affinity(cls, config: Mapping[str, Any] | None) -> LocalAffinityPlan | None:
        """Plan StorageUnit NUMA CPU (and optional RDMA NIC) affinity before backend threads start."""
        if not isinstance(config, Mapping):
            return None
        if not resolve_affinity_enabled(config.get("affinity"), is_rdma_backend=False):
            return None
        run_id = config.get("_run_id")
        return plan_storage_unit_affinity(
            local_rank=int(config.get("_local_rank", 0)),
            local_world_size=int(config.get("_local_world_size", 1)),
            run_id=str(run_id) if run_id else None,
        )

    @classmethod
    def from_server_config(
        cls,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> PayloadTransfer:
        """Instantiate a server-side adapter for a ``SimpleStorageUnit``."""
        raise NotImplementedError(f"{cls.__name__} does not implement from_server_config")

    @classmethod
    def from_client_config(
        cls,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> PayloadTransfer:
        """Instantiate a client-side adapter for an ``AsyncSimpleStorageManager``."""
        raise NotImplementedError(f"{cls.__name__} does not implement from_client_config")

    def describe_peer(self, peer_info: PayloadPeerInfo) -> str | None:
        """Return optional transport-specific endpoint details for error diagnostics."""
        return None

    async def diagnose_peer(self, peer_info: PayloadPeerInfo) -> str | None:
        """Return optional transport-specific reachability info for timeout diagnostics."""
        return None


class PayloadTransferFactory:
    """Decorator-based registry factory for SimpleStorage ``PayloadTransfer`` backends."""

    _registry: dict[str, type[PayloadTransfer]] = {}

    @classmethod
    def register(cls, backend: str) -> Callable[[type[PayloadTransfer]], type[PayloadTransfer]]:
        """Register a ``PayloadTransfer`` implementation under ``backend``."""
        name = backend.strip().lower()

        def decorator(transfer_cls: type[PayloadTransfer]) -> type[PayloadTransfer]:
            if not issubclass(transfer_cls, PayloadTransfer):
                raise TypeError(f"{transfer_cls!r} must be a subclass of PayloadTransfer")
            cls._registry[name] = transfer_cls
            return transfer_cls

        return decorator

    @staticmethod
    def _configured_backend(config: Mapping[str, Any] | None) -> str | None:
        if not isinstance(config, Mapping):
            return None
        raw_payload = config.get("payload_transfer")
        if not isinstance(raw_payload, Mapping):
            return None
        raw_backend = raw_payload.get("backend")
        if raw_backend is None or not str(raw_backend).strip():
            return None
        return str(raw_backend).strip().lower()

    @staticmethod
    def _resolve_peer_backend(peers: Mapping[str, PayloadPeerInfo] | None) -> str | None:
        if not peers:
            return None
        backends = {peer.backend.strip().lower() for peer in peers.values()}
        if len(backends) > 1:
            raise ValueError(
                f"Mixed payload_transfer backends across storage units are not supported: {sorted(backends)}"
            )
        return next(iter(backends))

    @classmethod
    def _get_backend_class(cls, backend: str) -> type[PayloadTransfer]:
        backend_cls = cls._registry.get(backend)
        if backend_cls is None:
            raise ValueError(f"Unsupported SimpleStorage payload_transfer backend: {backend!r}")
        return backend_cls

    @classmethod
    def plan_server_affinity(cls, config: Mapping[str, Any] | None) -> LocalAffinityPlan | None:
        """Plan StorageUnit affinity using the configured backend without hardcoding backend names."""
        backend = cls._configured_backend(config) or "zmq"
        backend_cls = cls._registry.get(backend)
        if backend_cls is None:
            return PayloadTransfer.plan_server_affinity(config)
        return backend_cls.plan_server_affinity(config)

    @classmethod
    def create_server(
        cls,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> PayloadTransfer:
        """Instantiate the configured server-side ``PayloadTransfer`` for one StorageUnit."""
        backend = cls._configured_backend(config) or "zmq"
        backend_cls = cls._get_backend_class(backend)
        return backend_cls.from_server_config(owner_id=owner_id, config=config, **kwargs)

    @classmethod
    def create_client(
        cls,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        peers: Mapping[str, PayloadPeerInfo] | None = None,
        **kwargs: Any,
    ) -> PayloadTransfer:
        """Instantiate the client-side ``PayloadTransfer`` matching ``config`` and advertised ``peers``."""
        configured = cls._configured_backend(config)
        advertised = cls._resolve_peer_backend(peers)
        if configured is not None:
            if configured != "zmq" and advertised is None:
                raise ValueError(
                    f"Configured payload_transfer.backend={configured!r} requires "
                    "'payload_peers' discovery info from storage units."
                )
            if advertised is not None and configured != advertised:
                raise ValueError(
                    f"Configured payload_transfer.backend={configured!r} conflicts with "
                    f"storage units advertising backend={advertised!r}."
                )
            backend = configured
        else:
            backend = advertised or "zmq"

        backend_cls = cls._get_backend_class(backend)
        return backend_cls.from_client_config(owner_id=owner_id, config=config, peers=peers, **kwargs)
