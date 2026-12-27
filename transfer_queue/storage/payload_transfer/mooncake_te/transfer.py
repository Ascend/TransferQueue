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

"""Mooncake TransferEngine RDMA PayloadTransfer adapter for SimpleStorage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from transfer_queue.storage.payload_transfer.base import PayloadPeerInfo, PayloadTransferFactory
from transfer_queue.storage.payload_transfer.mooncake_te.engine import (
    MooncakeTEClientEngine,
    MooncakeTEServerEngine,
)
from transfer_queue.storage.payload_transfer.mooncake_te.utils import (
    EngineFactory,
    MooncakeTESettings,
    TransferEngineProtocol,
    probe_rdma_devices,
)
from transfer_queue.storage.payload_transfer.rdma.config import extract_backend_config
from transfer_queue.storage.payload_transfer.rdma.transfer import RdmaPayloadTransfer
from transfer_queue.utils.affinity_utils import LocalAffinityPlan
from transfer_queue.utils.rdma_utils import RdmaDeviceInfo, normalize_device_filter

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
class MooncakeTEPayloadTransfer(RdmaPayloadTransfer):
    """Client-driven one-sided RDMA ``PayloadTransfer`` backed by Mooncake ``TransferEngine``."""

    _backend_name = "mooncake_te"
    _diag_tag = "mooncake_sig"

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
        super().__init__(self._cfg)

    @classmethod
    def _resolve_server_rdma_devices(cls, config: Mapping[str, Any]) -> tuple[bool, Sequence[RdmaDeviceInfo]]:
        te_conf = extract_backend_config(config, "mooncake_te")
        protocol = str(te_conf.get("protocol", "auto")).strip().lower()
        device_filter = normalize_device_filter(te_conf.get("devices"))
        if protocol != "tcp":
            has_rdma, _force_tcp, discovered = probe_rdma_devices(device_filter)
        else:
            has_rdma, discovered = False, []
        is_rdma = protocol == "rdma" or (protocol == "auto" and has_rdma)
        return is_rdma, discovered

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
            config=extract_backend_config(config, "mooncake_te"),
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
            config=extract_backend_config(config, "mooncake_te"),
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

    def _build_server_engine(self, *, address: Any = None) -> MooncakeTEServerEngine:
        return MooncakeTEServerEngine(self._cfg, address=address)

    def _build_client_engine(self) -> MooncakeTEClientEngine:
        return MooncakeTEClientEngine(self._cfg)

    def _active_engine(self) -> MooncakeTEServerEngine | MooncakeTEClientEngine | None:
        if self._server is not None:
            srv_adapter = self._server.engine_adapter
            assert isinstance(srv_adapter, MooncakeTEServerEngine)
            return srv_adapter
        if self._client is not None:
            cli_adapter = self._client.engine_adapter
            assert isinstance(cli_adapter, MooncakeTEClientEngine)
            return cli_adapter
        return None

    @property
    def actual_protocol(self) -> str:
        """Return the verified active transport protocol (``'rdma'`` or ``'tcp'``), or ``''`` if uninitialized."""
        eng = self._active_engine()
        return eng.actual_protocol if eng is not None else ""

    @property
    def segment_name(self) -> str:
        """Return this endpoint's Mooncake segment name (``host:port`` or ``[ipv6]:port``)."""
        eng = self._active_engine()
        return eng.segment_name if eng is not None else ""

    @property
    def engine(self) -> TransferEngineProtocol | None:
        """Return the active TransferEngine instance (for inspection and testing)."""
        eng = self._active_engine()
        return eng.engine if eng is not None else None

    def describe_peer(self, peer_info: PayloadPeerInfo) -> str | None:
        """Describe a MooncakeTE StorageUnit peer for diagnostic error messages."""
        if peer_info.backend != "mooncake_te" or not isinstance(peer_info.address, Mapping):
            return None
        addr = peer_info.address
        return (
            f"mooncake_te={addr.get('host')}:{addr.get('port')} "
            f"(protocol={addr.get('protocol')}, segment={addr.get('segment')})"
        )
