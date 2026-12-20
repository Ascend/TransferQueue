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

"""Shared configuration, host/segment helpers, and engine bootstrap for MooncakeTEPayloadTransfer."""

from __future__ import annotations

import ipaddress
import json
import os
import resource
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from transfer_queue.storage.payload_transfer.buffer_pool import RegisteredBufferPool
from transfer_queue.storage.payload_transfer.signaling import DEFAULT_MAX_FRAME_BYTES
from transfer_queue.utils.affinity_utils import (
    LocalAffinityPlan,
    discover_rdma_devices,
    get_rdma_device_ipv4,
    normalize_device_filter,
)
from transfer_queue.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Default tuning parameters.
DEFAULT_TE_BUFFER_POOL_BYTES = 512 * 1024 * 1024  # 512 MiB client pool
DEFAULT_TE_MAX_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB chunk / SU single fixed window
DEFAULT_TE_INLINE_THRESHOLD_BYTES = 64 * 1024  # 64 KiB
DEFAULT_TE_MAX_PENDING_REQUESTS = 256
DEFAULT_TE_MAX_ISOLATED_WINDOWS = 8  # Max replacement windows per SU on unconfirmed client disconnects
_DEFAULT_MC_TRANSFER_TIMEOUT_S = 30.0
_CONFIRM_GRACE_SLACK_S = 5.0


def _extract_mooncake_te_mapping(config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Extract ``payload_transfer.mooncake_te`` (falling back to flat ``payload_transfer`` keys if absent)."""
    if not isinstance(config, Mapping):
        return {}
    raw_payload = config.get("payload_transfer")
    if not isinstance(raw_payload, Mapping):
        return {}
    nested = raw_payload.get("mooncake_te")
    if isinstance(nested, Mapping):
        return nested
    return raw_payload


def resolve_mooncake_protocol_name(config: Mapping[str, Any] | None) -> str:
    """Read normalized ``protocol`` from ``payload_transfer.mooncake_te`` (default ``'auto'``)."""
    te_conf = _extract_mooncake_te_mapping(config)
    return str(te_conf.get("protocol", "auto")).strip().lower()


def resolve_mooncake_device_filter(config: Mapping[str, Any] | None) -> str | None:
    """Resolve RDMA device filter from ``payload_transfer.mooncake_te.devices`` (or alias ``device_name``)."""
    te_conf = _extract_mooncake_te_mapping(config)
    devices_val = normalize_device_filter(te_conf.get("devices"))
    device_name_val = normalize_device_filter(te_conf.get("device_name"))
    if devices_val and device_name_val and devices_val != device_name_val:
        raise ValueError(
            f"Conflicting MooncakeTE device settings: devices={devices_val!r} vs device_name={device_name_val!r}; "
            "configure payload_transfer.mooncake_te.devices only."
        )
    return devices_val or device_name_val


def probe_rdma_available(device_filter: str | None = None) -> tuple[bool, bool]:
    """Return ``(has_rdma, force_tcp)`` for the current host, device filter, and environment overrides."""
    force_hca = "MC_FORCE_HCA" in os.environ
    force_tcp = "MC_FORCE_TCP" in os.environ and not force_hca
    allowed = normalize_device_filter(device_filter)
    has_rdma = force_hca or (not force_tcp and bool(discover_rdma_devices(allowed_devices=allowed)))
    return has_rdma, force_tcp


def resolve_default_request_timeout_s() -> float:
    """Read the default per-attempt payload timeout from ``TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT``."""
    return float(os.environ.get("TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT", 200))


def _init_worker_pytorch_threads(affinity_plan: LocalAffinityPlan | None, info: str) -> None:
    """Clamp PyTorch intra-op OpenMP threads on each executor thread (``libgomp`` stores it per-thread)."""
    from transfer_queue.utils.common import CPU_COUNT, set_pytorch_auto_parallel_threads

    tq_threads = int(os.environ.get("TQ_NUM_THREADS", 8))
    limit = min(tq_threads, CPU_COUNT)
    if affinity_plan is not None and affinity_plan.cpu_set:
        limit = min(limit, len(affinity_plan.cpu_set))
    set_pytorch_auto_parallel_threads(target_num_threads=max(1, limit), info=info)


def resolve_default_confirm_grace_timeout_s() -> float:
    """Derive server post-deadline confirmation grace timeout from Mooncake's ``MC_TRANSFER_TIMEOUT``."""
    raw = os.environ.get("MC_TRANSFER_TIMEOUT")
    if raw is not None:
        try:
            base = float(raw)
            if base > 0:
                return base + _CONFIRM_GRACE_SLACK_S
        except ValueError:
            pass
    return _DEFAULT_MC_TRANSFER_TIMEOUT_S + _CONFIRM_GRACE_SLACK_S


def _topology_json_has_hca(topo_json: str) -> bool:
    """Return True when Mooncake's serialized topology JSON lists at least one HCA name."""
    try:
        parsed = json.loads(topo_json)
    except Exception:
        return False
    if not isinstance(parsed, dict):
        return False
    for entry in parsed.values():
        if isinstance(entry, list):
            for group in entry:
                if isinstance(group, list) and any(isinstance(hca, str) and hca.strip() for hca in group):
                    return True
    return False


def resolve_effective_protocol(requested_protocol: str, device_name: str = "") -> str:
    """Probe host RDMA availability for ``auto`` / ``rdma`` / ``tcp`` before engine initialization.

    - ``tcp``: always returns ``"tcp"``.
    - ``rdma``: requires matching active RDMA HCA(s) and forbids ``MC_FORCE_TCP`` (unless
      ``MC_FORCE_HCA`` overrides it); raises ``RuntimeError`` rather than degrading to TCP.
    - ``auto``: returns ``"rdma"`` when matching active RDMA HCA(s) are discovered and
      ``MC_FORCE_TCP`` is unset; otherwise warns and falls back to ``"tcp"``.
    """
    norm = requested_protocol.strip().lower()
    if norm == "tcp":
        return "tcp"
    has_rdma, force_tcp = probe_rdma_available(device_name)
    if norm == "rdma":
        if force_tcp:
            raise RuntimeError(
                "Configured payload_transfer.mooncake_te.protocol='rdma', but MC_FORCE_TCP is set in the environment. "
                "Unset MC_FORCE_TCP or set protocol='auto' / 'tcp'."
            )
        if not has_rdma:
            raise RuntimeError(
                f"Configured payload_transfer.mooncake_te.protocol='rdma' (devices={device_name!r}), but no matching "
                "active RDMA devices were found on this host. Mount RDMA devices (/dev/infiniband) or set "
                "protocol='auto' / 'tcp'."
            )
        return "rdma"
    if norm == "auto":
        if has_rdma:
            return "rdma"
        if force_tcp:
            logger.warning(
                "payload_transfer.mooncake_te.protocol='auto' detected MC_FORCE_TCP; using Mooncake TE TCP transport."
            )
        else:
            logger.warning(
                "payload_transfer.mooncake_te.protocol='auto' found no matching active RDMA devices (devices=%r); "
                "falling back to Mooncake TE TCP transport.",
                device_name,
            )
        return "tcp"
    raise ValueError(f"Unsupported MooncakeTE protocol {requested_protocol!r}; expected 'auto', 'rdma', or 'tcp'")


class TransferEngineProtocol(Protocol):
    """Minimal protocol satisfied by ``mooncake.engine.TransferEngine`` and test fakes."""

    def initialize(
        self,
        local_hostname: str,
        metadata_server: str,
        protocol: str,
        device_name: str,
    ) -> int:
        """Initialize the transfer engine instance; returns 0 on success."""

    def get_rpc_port(self) -> int:
        """Return the RPC/P2P handshake port bound by this engine."""

    def register_memory(self, buffer_addr: int, capacity: int) -> int:
        """Register a local memory region for RDMA access; returns 0 on success."""

    def unregister_memory(self, buffer_addr: int) -> int:
        """Unregister a previously registered memory region; returns 0 on success."""

    def transfer_sync_write(
        self,
        target_hostname: str,
        buffer: int,
        peer_buffer_address: int,
        length: int,
    ) -> int:
        """Synchronously write ``length`` bytes from local ``buffer`` into remote ``peer_buffer_address``."""

    def transfer_sync_read(
        self,
        target_hostname: str,
        buffer: int,
        peer_buffer_address: int,
        length: int,
    ) -> int:
        """Synchronously read ``length`` bytes from remote ``peer_buffer_address`` into local ``buffer``."""


EngineFactory = Callable[[], TransferEngineProtocol]
FatalCallback = Callable[[str], None]


@dataclass(frozen=True)
class MooncakeTEConfig:
    """Immutable validated configuration shared by ``MooncakeTEPayloadTransfer`` endpoints."""

    owner_id: str
    protocol: str = "auto"
    metadata_server: str = "P2PHANDSHAKE"
    local_hostname: str | None = None
    devices: str | None = None
    affinity_plan: LocalAffinityPlan | None = None
    buffer_pool_bytes: int = DEFAULT_TE_BUFFER_POOL_BYTES
    max_chunk_bytes: int = DEFAULT_TE_MAX_CHUNK_BYTES
    inline_threshold_bytes: int = DEFAULT_TE_INLINE_THRESHOLD_BYTES
    request_timeout_s: float | None = None
    confirm_grace_timeout_s: float | None = None
    max_isolated_windows: int = DEFAULT_TE_MAX_ISOLATED_WINDOWS
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES
    max_pending_requests: int = DEFAULT_TE_MAX_PENDING_REQUESTS
    engine_factory: EngineFactory | None = None
    on_fatal: FatalCallback | None = None

    def __post_init__(self) -> None:
        norm_protocol = self.protocol.strip().lower()
        if norm_protocol not in {"auto", "rdma", "tcp"}:
            raise ValueError(f"Unsupported MooncakeTE protocol {self.protocol!r}; expected 'auto', 'rdma', or 'tcp'")
        object.__setattr__(self, "protocol", norm_protocol)
        object.__setattr__(self, "metadata_server", _normalize_metadata_server(self.metadata_server))
        object.__setattr__(self, "devices", normalize_device_filter(self.devices))
        if self.buffer_pool_bytes <= 0:
            raise ValueError(f"buffer_pool_bytes must be > 0, got {self.buffer_pool_bytes}")
        if self.max_chunk_bytes <= 0:
            raise ValueError(f"max_chunk_bytes must be > 0, got {self.max_chunk_bytes}")
        if self.inline_threshold_bytes < 0:
            raise ValueError(f"inline_threshold_bytes must be >= 0, got {self.inline_threshold_bytes}")
        if self.max_frame_bytes <= 0:
            raise ValueError(f"max_frame_bytes must be > 0, got {self.max_frame_bytes}")
        if self.max_pending_requests <= 0:
            raise ValueError(f"max_pending_requests must be > 0, got {self.max_pending_requests}")
        if self.max_isolated_windows < 0:
            raise ValueError(f"max_isolated_windows must be >= 0, got {self.max_isolated_windows}")
        timeout = (
            resolve_default_request_timeout_s() if self.request_timeout_s is None else float(self.request_timeout_s)
        )
        if timeout <= 0:
            raise ValueError(f"request_timeout_s must be > 0, got {timeout}")
        object.__setattr__(self, "request_timeout_s", timeout)
        if self.confirm_grace_timeout_s is not None:
            grace = float(self.confirm_grace_timeout_s)
            if grace <= 0:
                raise ValueError(f"confirm_grace_timeout_s must be > 0, got {grace}")
            object.__setattr__(self, "confirm_grace_timeout_s", grace)

    @property
    def effective_timeout_s(self) -> float:
        """Return the validated positive per-attempt timeout in seconds."""
        assert self.request_timeout_s is not None
        return self.request_timeout_s

    @property
    def effective_confirm_grace_timeout_s(self) -> float:
        """Return the post-deadline server grace window for receiving final transfer confirmation."""
        if self.confirm_grace_timeout_s is not None:
            return self.confirm_grace_timeout_s
        return resolve_default_confirm_grace_timeout_s()

    @property
    def su_window_bytes(self) -> int:
        """Return the StorageUnit's single fixed registered window size in bytes."""
        return min(self.max_chunk_bytes, self.buffer_pool_bytes)

    @property
    def client_slot_bytes(self) -> int:
        """Return the Client's fixed slot size in bytes (supports 16-SU concurrency at 512 MiB)."""
        if self.buffer_pool_bytes < 32 * 1024 * 1024:
            return min(self.max_chunk_bytes, self.buffer_pool_bytes)
        return min(self.max_chunk_bytes, max(16 * 1024 * 1024, self.buffer_pool_bytes // 16))

    @classmethod
    def from_mapping(
        cls,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        affinity_plan: LocalAffinityPlan | None = None,
        engine_factory: EngineFactory | None = None,
        on_fatal: FatalCallback | None = None,
    ) -> MooncakeTEConfig:
        """Parse and validate a ``MooncakeTEConfig`` from ``payload_transfer.mooncake_te``."""
        te_conf = _extract_mooncake_te_mapping(config)
        devices = resolve_mooncake_device_filter(config)

        raw_timeout = te_conf.get("request_timeout_s")
        timeout_val = None if raw_timeout is None else float(raw_timeout)
        raw_pool = te_conf.get("client_buffer_pool_bytes")
        if raw_pool is None:
            raw_pool = te_conf.get("buffer_pool_bytes")
        pool_bytes = DEFAULT_TE_BUFFER_POOL_BYTES if raw_pool is None else int(raw_pool)

        return cls(
            owner_id=owner_id,
            protocol=str(te_conf.get("protocol", "auto")),
            metadata_server=str(te_conf.get("metadata_server", "P2PHANDSHAKE")),
            local_hostname=te_conf.get("local_hostname"),
            devices=devices,
            affinity_plan=affinity_plan,
            buffer_pool_bytes=pool_bytes,
            max_chunk_bytes=int(te_conf.get("max_chunk_bytes", DEFAULT_TE_MAX_CHUNK_BYTES)),
            inline_threshold_bytes=int(te_conf.get("inline_threshold_bytes", DEFAULT_TE_INLINE_THRESHOLD_BYTES)),
            request_timeout_s=timeout_val,
            max_isolated_windows=int(te_conf.get("max_isolated_windows", DEFAULT_TE_MAX_ISOLATED_WINDOWS)),
            engine_factory=engine_factory,
            on_fatal=on_fatal,
        )


def _is_ipv6_literal(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).version == 6
    except ValueError:
        return False


def _parse_bind_host_and_engine_host(raw_host: str) -> tuple[str, str, bool]:
    """Split a host or ``host:port`` string into ``(tcp_bind_host, engine_hostname, has_explicit_port)``."""
    text = raw_host.strip()
    if text.startswith("["):
        end = text.find("]")
        if end != -1:
            inner = text[1:end]
            rest = text[end + 1 :]
            if rest.startswith(":") and rest[1:].isdigit():
                return inner, text, True
            return inner, f"[{inner}]", False

    if _is_ipv6_literal(text):
        return text, f"[{text}]", False

    if text.count(":") == 1:
        host_part, port_part = text.rsplit(":", 1)
        if port_part.isdigit():
            return host_part, text, True

    return text, text, False


def _format_segment_name(
    bind_host: str,
    engine_host: str,
    rpc_port: int,
    has_explicit_port: bool = False,
    *,
    metadata_server: str = "P2PHANDSHAKE",
) -> str:
    """Format the peer-addressable Mooncake ``segment_name`` (IPv4 and IPv6 safe)."""
    if has_explicit_port and (rpc_port <= 0 or metadata_server.upper() != "P2PHANDSHAKE"):
        return engine_host
    return f"[{bind_host}]:{rpc_port}" if _is_ipv6_literal(bind_host) else f"{bind_host}:{rpc_port}"


def _resolve_endpoint_host(
    *,
    explicit_host: str | None,
    default_host: str,
    protocol: str,
    device_name: str,
) -> str:
    """Resolve the local bind/engine host, preferring RoCE IPv4 when management IP is IPv6-only."""
    if explicit_host and explicit_host.strip():
        return explicit_host.strip()
    candidate = default_host.strip()
    if protocol == "rdma" and device_name and _is_ipv6_literal(candidate):
        rdma_ipv4 = get_rdma_device_ipv4(device_name)
        if rdma_ipv4:
            logger.info(
                "Management IP %s is IPv6-only; using RoCE netdev IPv4 %s for device(s) %r "
                "(Mooncake P2PHANDSHAKE compatibility; set payload_transfer.mooncake_te.local_hostname to override).",
                candidate,
                rdma_ipv4,
                device_name,
            )
            return rdma_ipv4
    return candidate


def _normalize_metadata_server(metadata_server: str) -> str:
    text = metadata_server.strip()
    if text.upper() == "P2PHANDSHAKE":
        return "P2PHANDSHAKE"
    return text


def _verify_engine_protocol(
    engine: TransferEngineProtocol,
    *,
    requested_protocol: str,
    probed_protocol: str,
    effective_device: str,
) -> str:
    """Cross-check Mooncake's own topology discovery when RDMA is expected."""
    if probed_protocol != "rdma" or "MC_FORCE_HCA" in os.environ:
        return probed_protocol

    get_topo = getattr(engine, "get_local_topology", None)
    if not callable(get_topo):
        return probed_protocol

    topo_json = get_topo(effective_device or None)
    if isinstance(topo_json, str) and _topology_json_has_hca(topo_json):
        return "rdma"

    if requested_protocol == "rdma":
        raise RuntimeError(
            f"Configured payload_transfer.mooncake_te.protocol='rdma' (devices={effective_device!r}), but Mooncake "
            "TransferEngine topology discovery reported 0 matching HCAs (refusing silent fallback to TCP). "
            "Check RDMA device visibility/permissions or set protocol='auto' / 'tcp'."
        )

    logger.warning(
        "payload_transfer.mooncake_te.protocol='auto' probed RDMA devices (devices=%r), but Mooncake TransferEngine "
        "topology discovery reported 0 matching HCAs; effective transport is TCP.",
        effective_device,
    )
    return "tcp"


def _memlock_hint(requested_bytes: int) -> str:
    """Return an actionable memlock hint if ``RLIMIT_MEMLOCK`` is below ``requested_bytes``."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    except (OSError, ValueError):
        return ""
    if soft != resource.RLIM_INFINITY and soft < requested_bytes:
        return (
            f" (RLIMIT_MEMLOCK soft={soft} B / hard={hard} B < requested {requested_bytes} B; "
            "configure `ulimit -l unlimited`, grant container IPC_LOCK, or lower client_buffer_pool_bytes / "
            "max_chunk_bytes)"
        )
    return ""


def _create_registered_pool(
    engine: TransferEngineProtocol,
    *,
    capacity_bytes: int,
    slot_bytes: int | None = None,
    numa_node: int | None,
    max_poisoned_slots: int | None = None,
) -> RegisteredBufferPool:
    """Allocate and register one fixed-slot ``RegisteredBufferPool`` with memlock diagnostics.

    The ``_unregister`` closure retains ``engine`` so ``RegisteredBufferPool`` automatically pins
    both the ``mmap`` arena and ``TransferEngine`` until process exit whenever a slot is poisoned.
    """

    def _register(ptr: int, size: int) -> None:
        rc = engine.register_memory(ptr, size)
        if rc != 0:
            raise RuntimeError(
                f"Mooncake TransferEngine.register_memory failed (code={rc}, ptr={hex(ptr)}, size={size})"
                f"{_memlock_hint(size)}"
            )

    def _unregister(ptr: int) -> None:
        rc = engine.unregister_memory(ptr)
        if rc != 0:
            raise RuntimeError(f"Mooncake TransferEngine.unregister_memory failed (code={rc}, ptr={hex(ptr)})")

    return RegisteredBufferPool(
        capacity_bytes=capacity_bytes,
        slot_bytes=slot_bytes,
        register_fn=_register,
        unregister_fn=_unregister,
        numa_node=numa_node,
        max_poisoned_slots=max_poisoned_slots,
    )


def _init_engine_and_pool(
    cfg: MooncakeTEConfig,
    *,
    role: str,
    bind_host: str,
    engine_host: str,
    has_explicit_port: bool,
    requested_protocol: str,
    probed_protocol: str,
    device_name: str,
    numa_node: int | None,
    pool_capacity_bytes: int,
    slot_bytes: int | None = None,
    max_poisoned_slots: int | None = None,
) -> tuple[TransferEngineProtocol, str, str, RegisteredBufferPool]:
    """Initialize one ``TransferEngine`` and its pre-registered ``RegisteredBufferPool``."""
    assert cfg.engine_factory is not None
    effective_device = device_name if probed_protocol == "rdma" else ""
    engine = cfg.engine_factory()
    ret = engine.initialize(engine_host, cfg.metadata_server, probed_protocol, effective_device)
    if ret != 0:
        raise RuntimeError(
            f"Mooncake TransferEngine.initialize failed (code={ret}, host={engine_host!r}, "
            f"protocol={probed_protocol!r}, device_name={effective_device!r})"
        )

    verified_protocol = _verify_engine_protocol(
        engine,
        requested_protocol=requested_protocol,
        probed_protocol=probed_protocol,
        effective_device=effective_device,
    )

    rpc_port = int(engine.get_rpc_port())
    segment = _format_segment_name(
        bind_host,
        engine_host,
        rpc_port,
        has_explicit_port=has_explicit_port,
        metadata_server=cfg.metadata_server,
    )
    pool = _create_registered_pool(
        engine,
        capacity_bytes=pool_capacity_bytes,
        slot_bytes=slot_bytes,
        numa_node=numa_node,
        max_poisoned_slots=max_poisoned_slots,
    )
    logger.info(
        "[%s]: initialized MooncakeTE %s (segment=%s, requested_protocol=%s, probed_protocol=%s, "
        "verified_protocol=%s, devices=%r, numa=%s, registered_mb=%.1f, chunk_mb=%.1f, inline_kb=%.1f)",
        cfg.owner_id,
        role,
        segment,
        requested_protocol,
        probed_protocol,
        verified_protocol,
        effective_device,
        numa_node,
        pool_capacity_bytes / (1024 * 1024),
        cfg.max_chunk_bytes / (1024 * 1024),
        cfg.inline_threshold_bytes / 1024,
    )
    return engine, segment, verified_protocol, pool
