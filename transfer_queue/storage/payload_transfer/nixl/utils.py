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

"""NIXL/UCX configuration, UCX device helpers, and agent/pool bootstrap."""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from transfer_queue.storage.payload_transfer.buffer_pool import RegisteredBufferPool
from transfer_queue.storage.payload_transfer.rdma.config import (
    RdmaSettings,
    memlock_hint,
    parse_common_rdma_settings,
)
from transfer_queue.utils.affinity_utils import LocalAffinityPlan
from transfer_queue.utils.logging_utils import get_logger
from transfer_queue.utils.rdma_utils import discover_rdma_devices

logger = get_logger(__name__)

# Serializes nixl_agent() bootstrap when scoping process-global UCX_NET_DEVICES to an affinity plan
# or device filter. NIXL 1.6.0's UCX plugin `device_list` init parameter unconditionally appends `:1`
# (breaking explicit `:2` IB ports and non-IB netdevs like `eth0`/`lo`), so env scoping under a lock
# is required; avoid racing independent external UCX initialization in the same process during startup.
_AGENT_INIT_LOCK = threading.Lock()

DEFAULT_NIXL_BACKENDS: tuple[str, ...] = ("UCX",)


def normalize_agent_name(value: str | bytes) -> str:
    """Normalize agent names returned as ``bytes`` or ``str`` by NIXL."""
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _active_ib_port(device_name: str, *, sys_ib_root: Path = Path("/sys/class/infiniband")) -> str:
    """Return the first active LINKUP port number for an InfiniBand/RoCE device on Linux, defaulting to ``'1'``."""
    if sys.platform != "linux":
        return "1"
    ports_dir = sys_ib_root / device_name / "ports"
    if not ports_dir.is_dir():
        return "1"
    for port_dir in sorted(ports_dir.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 9999):
        if not port_dir.name.isdigit():
            continue
        try:
            state = (port_dir / "state").read_text(encoding="utf-8").strip().upper()
        except OSError:
            continue
        if "ACTIVE" not in state:
            continue
        phys_path = port_dir / "phys_state"
        if phys_path.exists():
            try:
                phys_state = phys_path.read_text(encoding="utf-8").strip().upper()
            except OSError:
                continue
            if "LINKUP" not in phys_state:
                continue
        return port_dir.name
    return "1"


def _normalize_device_spec(devices: Sequence[str] | str | None) -> str | None:
    """Normalize a comma-separated device list while preserving optional UCX ``:port`` suffixes."""
    if devices is None:
        return None
    raw_items = devices.split(",") if isinstance(devices, str) else [str(d) for d in devices]
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        tok = raw.strip()
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return ",".join(out) if out else None


def apply_explicit_device_ports(devices: Sequence[str], explicit_spec: str | None) -> tuple[str, ...]:
    """Preserve user-configured ``<hca>:<port>`` overrides on HCA names selected by affinity planning."""
    if not explicit_spec:
        return tuple(devices)
    explicit_ports: dict[str, str] = {}
    for raw in explicit_spec.split(","):
        tok = raw.strip()
        if ":" in tok:
            hca, port = tok.rsplit(":", 1)
            hca, port = hca.strip(), port.strip()
            if hca and port and hca not in explicit_ports:
                explicit_ports[hca] = port
    if not explicit_ports:
        return tuple(devices)
    return tuple(f"{dev}:{explicit_ports[dev]}" if ":" not in dev and dev in explicit_ports else dev for dev in devices)


def format_ucx_net_devices(
    devices: Sequence[str] | str | None,
    *,
    sys_ib_root: Path = Path("/sys/class/infiniband"),
) -> str:
    """Format device names for ``UCX_NET_DEVICES``, appending ``:<active_port>`` only to IB/RoCE HCAs."""
    if devices is None:
        return ""
    tokens = devices.split(",") if isinstance(devices, str) else [str(d) for d in devices]
    out: list[str] = []
    seen: set[str] = set()
    for raw in tokens:
        tok = raw.strip()
        if not tok:
            continue
        if tok.lower() == "all":
            tok = "all"
        elif ":" not in tok and sys.platform == "linux" and (sys_ib_root / tok / "ports").is_dir():
            tok = f"{tok}:{_active_ib_port(tok, sys_ib_root=sys_ib_root)}"
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return ",".join(out)


class NixlAgentProtocol(Protocol):
    """Minimal protocol satisfied by ``nixl._api.nixl_agent`` and test fakes."""

    def register_memory(self, descs: Any, mem_type: str, backends: list[str] | None = None) -> Any:
        """Register local memory descriptors and return a registration handle."""

    def deregister_memory(self, reg: Any, backends: list[str] | None = None) -> Any:
        """Deregister a previously registered memory handle."""

    def get_agent_metadata(self) -> bytes:
        """Return serialized local agent connection + registered-memory metadata."""

    def add_remote_agent(self, metadata: bytes) -> str | bytes:
        """Load remote agent metadata and return the peer's agent name."""

    def remove_remote_agent(self, agent_name: str) -> Any:
        """Unload a previously added remote peer agent."""

    def get_xfer_descs(self, descs: Any, mem_type: str) -> Any:
        """Build transfer descriptors for ``initialize_xfer``."""

    def initialize_xfer(
        self,
        operation: str,
        local_descs: Any,
        remote_descs: Any,
        remote_agent: str,
        backends: list[str] | None = None,
    ) -> Any:
        """Prepare a one-sided ``READ`` or ``WRITE`` transfer handle."""

    def transfer(self, handle: Any) -> str:
        """Start a prepared transfer and return its initial state (``'PROC'``, ``'DONE'``, ``'ERR'``)."""

    def check_xfer_state(self, handle: Any) -> str:
        """Poll the state of an active transfer handle."""

    def release_xfer_handle(self, handle: Any) -> Any:
        """Release a completed or failed transfer handle."""


AgentFactory = Callable[[str, "NixlSettings"], NixlAgentProtocol]


@dataclass(frozen=True)
class NixlSettings(RdmaSettings):
    """Validated settings parsed from a ``payload_transfer.nixl`` config dict."""

    backends: tuple[str, ...] = DEFAULT_NIXL_BACKENDS
    agent_factory: AgentFactory | None = None

    @classmethod
    def from_config(
        cls,
        *,
        owner_id: str,
        config: Mapping[str, Any] | None = None,
        affinity_plan: LocalAffinityPlan | None = None,
        agent_factory: AgentFactory | None = None,
    ) -> NixlSettings:
        """Parse and validate a ``payload_transfer.nixl`` config dict in one pass."""
        if config is not None and not isinstance(config, Mapping):
            raise TypeError(f"NixlPayloadTransfer config must be a mapping or None, got {type(config)!r}")
        nixl_conf: Mapping[str, Any] = config if config is not None else {}

        raw_backends = nixl_conf.get("backends")
        if raw_backends is None:
            backends = DEFAULT_NIXL_BACKENDS
        elif isinstance(raw_backends, str):
            backends = tuple(tok.strip() for tok in raw_backends.split(",") if tok.strip())
        elif isinstance(raw_backends, Sequence):
            backends = tuple(str(tok).strip() for tok in raw_backends if str(tok).strip())
        else:
            raise TypeError(f"nixl.backends must be a sequence of backend names or str, got {type(raw_backends)!r}")
        if not backends:
            raise ValueError("nixl.backends must contain at least one backend name (e.g. ['UCX'])")

        common = parse_common_rdma_settings(nixl_conf)
        return cls(
            owner_id=owner_id,
            backends=backends,
            devices=_normalize_device_spec(nixl_conf.get("devices")),
            affinity_plan=affinity_plan,
            agent_factory=agent_factory,
            **common,
        )


def default_nixl_agent_factory(agent_name: str, cfg: NixlSettings) -> NixlAgentProtocol:
    """Create a real ``nixl_agent`` lazily so NIXL remains an optional dependency."""
    try:
        from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t
    except ImportError as exc:
        raise ImportError(
            "NIXL is not installed or lacks the UCX plugin. Install NIXL with UCX support before selecting "
            "payload_transfer.backend='nixl'."
        ) from exc

    # StorageUnits are passive RDMA targets waiting on TCP WindowAck without polling UCX,
    # so NIXL's background progress thread must always remain enabled.
    agent_cfg = nixl_agent_config(
        backends=list(cfg.backends),
        enable_prog_thread=True,
        enable_listen_thread=False,
        sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_STRICT,
    )
    agent = nixl_agent(agent_name, agent_cfg)
    instantiated = getattr(agent, "backends", None)
    if isinstance(instantiated, Mapping):
        missing = [b for b in cfg.backends if b not in instantiated]
        if missing:
            avail = agent.get_plugin_list() if hasattr(agent, "get_plugin_list") else []
            raise RuntimeError(
                f"Requested NIXL backend(s) {missing} could not be instantiated; available plugins: {avail}"
            )
    return agent


def create_nixl_registered_pool(
    agent: NixlAgentProtocol,
    *,
    backends: Sequence[str],
    capacity_bytes: int,
    slot_bytes: int | None = None,
    numa_node: int | None,
    max_isolated_slots: int | None = None,
) -> RegisteredBufferPool:
    """Allocate and register one fixed-slot ``RegisteredBufferPool`` with a NIXL agent.

    The ``unregister`` closure retains both ``agent`` and ``reg_handles`` so ``RegisteredBufferPool``
    automatically pins the ``mmap`` arena and NIXL agent until process exit whenever a slot is isolated.
    """
    backends_list = list(backends)
    reg_handles: dict[int, Any] = {}

    def register(ptr: int, size: int) -> None:
        try:
            reg = agent.register_memory([(ptr, size, 0, "")], "DRAM", backends=backends_list)
        except Exception as exc:
            raise RuntimeError(
                f"NIXL agent.register_memory failed (ptr={hex(ptr)}, size={size}, backends={backends_list}): "
                f"{exc}{memlock_hint(size)}"
            ) from exc
        reg_handles[ptr] = reg

    def unregister(ptr: int) -> None:
        reg = reg_handles.pop(ptr, None)
        if reg is None:
            return
        try:
            agent.deregister_memory(reg, backends=backends_list)
        except Exception as exc:
            raise RuntimeError(f"NIXL agent.deregister_memory failed (ptr={hex(ptr)}): {exc}") from exc

    return RegisteredBufferPool(
        capacity_bytes=capacity_bytes,
        slot_bytes=slot_bytes,
        register_fn=register,
        unregister_fn=unregister,
        numa_node=numa_node,
        max_isolated_slots=max_isolated_slots,
    )


def init_agent(
    cfg: NixlSettings,
    *,
    role: str,
    device_hint: Sequence[str] | str | None,
) -> tuple[NixlAgentProtocol, str]:
    """Initialize one NIXL agent with optional UCX device affinity."""
    factory = cfg.agent_factory or default_nixl_agent_factory
    agent_name = f"tq_{role}_{uuid4().hex}"
    effective_devices: Sequence[str] | str | None = (
        device_hint if device_hint is not None else os.environ.get("TQ_RDMA_DEVICES")
    )
    if "UCX" in cfg.backends and effective_devices is None and not os.environ.get("UCX_NET_DEVICES"):
        discovered = discover_rdma_devices()
        if discovered:
            effective_devices = [dev.name for dev in discovered]
    ucx_devices = format_ucx_net_devices(effective_devices) if "UCX" in cfg.backends else ""

    with _AGENT_INIT_LOCK:
        prev_ucx_devices = os.environ.get("UCX_NET_DEVICES")
        override_ucx = bool(ucx_devices)
        active_ucx_devices = ucx_devices or prev_ucx_devices or ""
        # On multi-rail RoCE clusters where each NIC has its own subnet and policy routing table,
        # UCX's default reachability mode ("route") queries only the main routing table and can fail
        # or segfault when a multi-NIC client connects to a single-NIC affinity-pinned StorageUnit.
        override_roce_reach = (
            "UCX" in cfg.backends
            and "UCX_IB_ROCE_REACHABILITY_MODE" not in os.environ
            and any(":" in tok for tok in active_ucx_devices.split(","))
        )
        if override_ucx:
            os.environ["UCX_NET_DEVICES"] = ucx_devices
        if override_roce_reach:
            os.environ["UCX_IB_ROCE_REACHABILITY_MODE"] = "all"
        try:
            agent = factory(agent_name, cfg)
        finally:
            if override_roce_reach:
                os.environ.pop("UCX_IB_ROCE_REACHABILITY_MODE", None)
            if override_ucx:
                if prev_ucx_devices is None:
                    os.environ.pop("UCX_NET_DEVICES", None)
                else:
                    os.environ["UCX_NET_DEVICES"] = prev_ucx_devices

    logger.info(
        "[%s]: initialized NIXL %s (agent=%s, backends=%s, ucx_devices=%r, numa=%s, "
        "server_buf_mb=%.1f, inline_kb=%.1f)",
        cfg.owner_id,
        role,
        agent_name,
        list(cfg.backends),
        ucx_devices or os.environ.get("UCX_NET_DEVICES") or "",
        cfg.numa_node,
        cfg.server_buffer_bytes / (1024 * 1024),
        cfg.inline_threshold_bytes / 1024,
    )
    return agent, agent_name
