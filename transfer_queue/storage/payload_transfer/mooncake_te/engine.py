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

"""Thin Mooncake TransferEngine server/client engine adapters for ``RdmaServer`` and ``RdmaClient``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from transfer_queue.storage.payload_transfer.buffer_pool import RegisteredBufferPool
from transfer_queue.storage.payload_transfer.errors import TransferError
from transfer_queue.storage.payload_transfer.mooncake_te.utils import (
    MooncakeTESettings,
    TransferEngineProtocol,
    create_registered_pool,
    init_engine,
    parse_bind_host_and_engine_host,
    resolve_effective_protocol,
    resolve_endpoint_host,
)
from transfer_queue.utils.zmq_utils import get_node_ip_address


def _resolve_server_host(cfg: MooncakeTESettings, address: Any, protocol: str, device_str: str) -> str:
    if cfg.local_hostname and cfg.local_hostname.strip():
        return cfg.local_hostname.strip()
    if isinstance(address, str) and address.strip():
        return resolve_endpoint_host(
            explicit_host=address.strip(),
            default_host=address.strip(),
            protocol=protocol,
            device_name=device_str,
        )
    addr_ip = getattr(address, "ip", None)
    default_host = addr_ip.strip() if isinstance(addr_ip, str) and addr_ip.strip() else get_node_ip_address()
    return resolve_endpoint_host(
        explicit_host=None,
        default_host=default_host,
        protocol=protocol,
        device_name=device_str,
    )


class MooncakeTEServerEngine:
    """``RdmaServerEngine`` implementation backed by ``mooncake.engine.TransferEngine``."""

    backend_name = "mooncake_te"
    label = "MooncakeTE"

    def __init__(self, cfg: MooncakeTESettings, *, address: Any = None) -> None:
        self._cfg = cfg
        device_hint = (
            ",".join(cfg.affinity_plan.nic_devices)
            if cfg.affinity_plan is not None and cfg.affinity_plan.nic_devices
            else (cfg.devices or "")
        )
        probed_protocol, device_str = resolve_effective_protocol(cfg.protocol, device_hint)
        raw_host = _resolve_server_host(cfg, address, probed_protocol, device_str)
        self.bind_host, engine_host, has_explicit_port = parse_bind_host_and_engine_host(raw_host)

        self.engine: TransferEngineProtocol | None
        self.engine, self.segment_name, self.actual_protocol = init_engine(
            cfg,
            role="server",
            bind_host=self.bind_host,
            engine_host=engine_host,
            has_explicit_port=has_explicit_port,
            requested_protocol=cfg.protocol,
            probed_protocol=probed_protocol,
            device_name=device_str,
        )
        self.remote_endpoint_id = self.segment_name

    def allocate_pool(self) -> RegisteredBufferPool:
        """Register a fresh single-slot server window."""
        engine = self.engine
        if engine is None:
            raise TransferError("MooncakeTE server engine is shut down", transient=False)
        return create_registered_pool(
            engine, capacity_bytes=self._cfg.server_buffer_bytes, numa_node=self._cfg.numa_node
        )

    def export_window_metadata(self) -> bytes | None:
        """MooncakeTE uses stateless ``segment_name`` routing and needs no per-window metadata."""
        return None

    def peer_address(self, host: str, port: int) -> dict[str, Any]:
        """Build the ``PayloadPeerInfo.address`` dict advertised for this StorageUnit."""
        return {
            "host": host,
            "port": port,
            "segment": self.segment_name,
            "protocol": self.actual_protocol,
        }

    def close(self) -> None:
        """Drop the engine reference once ``RdmaServer`` has closed or pinned all pools."""
        self.engine = None


class MooncakeTEClientEngine:
    """``RdmaClientEngine`` implementation backed by ``mooncake.engine.TransferEngine``."""

    backend_name = "mooncake_te"
    label = "MooncakeTE"

    def __init__(self, cfg: MooncakeTESettings) -> None:
        self._cfg = cfg
        # Pass all matching active high-speed HCAs to Mooncake TE so its native topology matrix handles
        # NVIDIA GPU, K8s GPU UUID, Ascend NPU, and CPU hosts.
        probed_protocol, device_str = resolve_effective_protocol(cfg.protocol, cfg.devices or "")

        has_explicit_host = bool(cfg.local_hostname and cfg.local_hostname.strip())
        raw_host = resolve_endpoint_host(
            explicit_host=cfg.local_hostname,
            default_host="" if has_explicit_host else get_node_ip_address(),
            protocol=probed_protocol,
            device_name=device_str,
        )
        bind_host, engine_host, has_explicit_port = parse_bind_host_and_engine_host(raw_host)

        self.engine: TransferEngineProtocol | None
        self.engine, self.segment_name, self.actual_protocol = init_engine(
            cfg,
            role="client",
            bind_host=bind_host,
            engine_host=engine_host,
            has_explicit_port=has_explicit_port,
            requested_protocol=cfg.protocol,
            probed_protocol=probed_protocol,
            device_name=device_str,
        )

    def allocate_pool(self) -> RegisteredBufferPool:
        """Register the client's fixed-slot staging pool."""
        assert self.engine is not None
        return create_registered_pool(
            self.engine,
            capacity_bytes=self._cfg.client_buffer_pool_bytes,
            slot_bytes=self._cfg.effective_client_buffer_bytes,
            numa_node=None,
            max_isolated_slots=0,
        )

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
        """Run one blocking ``transfer_sync_write`` / ``transfer_sync_read`` call."""
        del lease_id, remote_meta, deadline
        if is_stopped():
            return False
        engine = self.engine
        if engine is None:
            raise RuntimeError("MooncakeTE client engine is shut down")
        fn = engine.transfer_sync_write if op == "WRITE" else engine.transfer_sync_read
        rc = fn(remote_endpoint, local_ptr, remote_addr, length)
        if rc != 0:
            raise RuntimeError(f"transfer_sync_{op.lower()} returned code {rc}")
        return True

    def wake_waiters(self) -> None:
        """No background condition variables to wake for MooncakeTE."""

    def close(self) -> None:
        """Drop the engine reference after executors drain."""
        self.engine = None
