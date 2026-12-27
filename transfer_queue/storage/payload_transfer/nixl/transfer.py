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

"""NIXL/UCX RDMA PayloadTransfer adapter for SimpleStorage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from transfer_queue.storage.payload_transfer.base import PayloadPeerInfo, PayloadTransferFactory
from transfer_queue.storage.payload_transfer.nixl.engine import NixlClientEngine, NixlServerEngine
from transfer_queue.storage.payload_transfer.nixl.utils import (
    AgentFactory,
    NixlAgentProtocol,
    NixlSettings,
)
from transfer_queue.storage.payload_transfer.rdma.config import extract_backend_config
from transfer_queue.storage.payload_transfer.rdma.transfer import RdmaPayloadTransfer
from transfer_queue.utils.affinity_utils import LocalAffinityPlan
from transfer_queue.utils.rdma_utils import RdmaDeviceInfo, discover_rdma_devices, normalize_device_filter

__all__ = ["NixlPayloadTransfer"]


@PayloadTransferFactory.register("nixl")
class NixlPayloadTransfer(RdmaPayloadTransfer):
    """Client-driven one-sided RDMA ``PayloadTransfer`` backed by NIXL (UCX plugin by default)."""

    _backend_name = "nixl"
    _diag_tag = "nixl_sig"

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
        super().__init__(self._cfg)

    @classmethod
    def _resolve_server_rdma_devices(cls, config: Mapping[str, Any]) -> tuple[bool, Sequence[RdmaDeviceInfo]]:
        nixl_conf = extract_backend_config(config, "nixl")
        device_filter = normalize_device_filter(nixl_conf.get("devices"))
        discovered = discover_rdma_devices(allowed_devices=device_filter)
        return bool(discovered), discovered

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
            config=extract_backend_config(config, "nixl"),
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
            config=extract_backend_config(config, "nixl"),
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

    def _build_server_engine(self, *, address: Any = None) -> NixlServerEngine:
        return NixlServerEngine(self._cfg, address=address)

    def _build_client_engine(self) -> NixlClientEngine:
        return NixlClientEngine(self._cfg)

    def _active_engine(self) -> NixlServerEngine | NixlClientEngine | None:
        if self._server is not None:
            srv_adapter = self._server.engine_adapter
            assert isinstance(srv_adapter, NixlServerEngine)
            return srv_adapter
        if self._client is not None:
            cli_adapter = self._client.engine_adapter
            assert isinstance(cli_adapter, NixlClientEngine)
            return cli_adapter
        return None

    @property
    def agent(self) -> NixlAgentProtocol | None:
        """Return the active NIXL agent (for inspection and testing)."""
        eng = self._active_engine()
        return eng.agent if eng is not None else None

    @property
    def agent_name(self) -> str:
        """Return this endpoint's NIXL agent name, or ``''`` if uninitialized."""
        eng = self._active_engine()
        return eng.agent_name if eng is not None else ""

    def describe_peer(self, peer_info: PayloadPeerInfo) -> str | None:
        """Describe a NIXL StorageUnit peer for diagnostic error messages."""
        if peer_info.backend != "nixl" or not isinstance(peer_info.address, Mapping):
            return None
        addr = peer_info.address
        host = addr.get("host")
        host_str = f"[{host}]" if isinstance(host, str) and ":" in host and not host.startswith("[") else str(host)
        return f"nixl={host_str}:{addr.get('port')} (agent={addr.get('agent')}, backends={addr.get('backends')})"
