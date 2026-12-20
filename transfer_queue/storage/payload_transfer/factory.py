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

"""Factory for constructing SimpleStorage PayloadTransfer adapters from config."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from transfer_queue.storage.payload_transfer._mooncake_common import (
    EngineFactory,
    FatalCallback,
    MooncakeTEConfig,
    probe_rdma_available,
    resolve_mooncake_device_filter,
    resolve_mooncake_protocol_name,
)
from transfer_queue.storage.payload_transfer.base import PayloadPeerInfo, PayloadTransfer
from transfer_queue.storage.payload_transfer.mooncake_te import MooncakeTEPayloadTransfer
from transfer_queue.storage.payload_transfer.zmq import ZmqPayloadTransfer
from transfer_queue.utils.affinity_utils import LocalAffinityPlan
from transfer_queue.utils.zmq_utils import ZMQSocketPool


def is_rdma_payload_config(config: Mapping[str, Any] | None) -> tuple[bool, str | None]:
    """Return ``(uses_rdma, device_filter)`` so StorageUnit affinity stays decoupled from backend specifics."""
    if not isinstance(config, Mapping):
        return False, None
    raw_payload = config.get("payload_transfer")
    payload_conf = raw_payload if isinstance(raw_payload, Mapping) else {}
    backend_name = str(payload_conf.get("backend", "zmq")).strip().lower()
    device_filter = resolve_mooncake_device_filter(config)
    if backend_name != "mooncake_te":
        return False, device_filter

    protocol_name = resolve_mooncake_protocol_name(config)
    has_rdma, _ = probe_rdma_available(device_filter)
    uses_rdma = protocol_name == "rdma" or (protocol_name == "auto" and has_rdma)
    return uses_rdma, device_filter


def resolve_peer_backend(peers: Mapping[str, PayloadPeerInfo] | None) -> str | None:
    """Return the common backend advertised by ``peers``, or ``None`` if empty."""
    if not peers:
        return None
    backends = {peer.backend.strip().lower() for peer in peers.values()}
    if len(backends) > 1:
        raise ValueError(f"Mixed payload_transfer backends across storage units are not supported: {sorted(backends)}")
    return next(iter(backends))


def create_payload_transfer(
    *,
    owner_id: str,
    config: Mapping[str, Any] | None = None,
    pool: ZMQSocketPool | None = None,
    peers: Mapping[str, PayloadPeerInfo] | None = None,
    has_peer_discovery: bool | None = None,
    affinity_plan: LocalAffinityPlan | None = None,
    engine_factory: EngineFactory | None = None,
    on_fatal: FatalCallback | None = None,
) -> PayloadTransfer:
    """Instantiate the configured ``PayloadTransfer`` backend for a StorageUnit or Manager.

    When ``peers`` is supplied (Manager/client role), MooncakeTE eagerly initializes its client
    ``TransferEngine`` and staging buffer pool during startup so RDMA misconfiguration fails fast
    and first-request cold-start jitter is eliminated.
    """
    raw_payload_conf = config.get("payload_transfer") if isinstance(config, Mapping) else None
    payload_conf: Mapping[str, Any] = raw_payload_conf if isinstance(raw_payload_conf, Mapping) else {}

    raw_backend = payload_conf.get("backend")
    has_explicit_backend = raw_backend is not None and bool(str(raw_backend).strip())
    configured_backend = str(raw_backend).strip().lower() if has_explicit_backend else "zmq"
    advertised_backend = resolve_peer_backend(peers)

    if has_peer_discovery is False and has_explicit_backend and configured_backend != "zmq":
        raise ValueError(
            f"Configured payload_transfer.backend={configured_backend!r} requires "
            "'payload_peers' discovery info from storage units."
        )
    if (
        has_peer_discovery is True
        and has_explicit_backend
        and advertised_backend is not None
        and configured_backend != advertised_backend
    ):
        raise ValueError(
            f"Configured payload_transfer.backend={configured_backend!r} conflicts with "
            f"storage units advertising backend={advertised_backend!r}."
        )

    backend = advertised_backend if (advertised_backend and not has_explicit_backend) else configured_backend

    if backend == "zmq":
        return ZmqPayloadTransfer(owner_id=owner_id, pool=pool)

    if backend == "mooncake_te":
        te_config = MooncakeTEConfig.from_mapping(
            owner_id=owner_id,
            config=config,
            affinity_plan=affinity_plan,
            engine_factory=engine_factory,
            on_fatal=on_fatal,
        )
        transfer = MooncakeTEPayloadTransfer(te_config)
        if peers is not None:
            try:
                transfer.start_client()
            except BaseException:
                transfer.shutdown()
                raise
        return transfer

    raise ValueError(f"Unsupported SimpleStorage payload_transfer backend: {backend!r}")
