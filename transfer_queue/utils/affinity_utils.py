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

"""Linux NUMA CPU affinity and RDMA NIC discovery utilities for SimpleStorage."""

from __future__ import annotations

import hashlib
import os
import re
import socket
import struct
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transfer_queue.utils.logging_utils import get_logger

logger = get_logger(__name__)

_SIOCGIFADDR = 0x8915
_RATE_PATTERN = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*Gb/sec", re.IGNORECASE)
_NATURAL_PART_PATTERN = re.compile(r"(\d+)")


@dataclass(frozen=True)
class RdmaDeviceInfo:
    """Discovered active RDMA device and its NUMA and link attributes."""

    name: str
    numa_node: int
    rate_gbps: float = 0.0
    netdev: str | None = None


@dataclass(frozen=True)
class LocalAffinityPlan:
    """Resolved NUMA node, CPU set, and optional RDMA NICs for one local StorageUnit."""

    numa_node: int | None
    cpu_set: frozenset[int]
    nic_devices: tuple[str, ...] = ()


def _natural_sort_key(text: str) -> tuple[Any, ...]:
    parts = _NATURAL_PART_PATTERN.split(text)
    return tuple(int(part) if part.isdigit() else part for part in parts)


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _strip_optional_port(name: str) -> str:
    """Strip an optional UCX/ibverbs ``:port`` suffix such as ``'mlx5_0:1'`` -> ``'mlx5_0'``."""
    base, sep, port = name.rpartition(":")
    if sep and base and port.isdigit():
        return base.strip()
    return name


def _split_device_names(
    devices: Sequence[str] | str | None,
    *,
    env_fallback: bool = False,
) -> list[str] | None:
    raw_items: list[str]
    if devices is None:
        if not env_fallback:
            return None
        env_val = os.environ.get("TQ_RDMA_DEVICES", "").strip()
        if not env_val:
            return None
        raw_items = env_val.split(",")
    elif isinstance(devices, str):
        raw_items = devices.split(",")
    else:
        raw_items = [str(item) for item in devices]

    seen: set[str] = set()
    result: list[str] = []
    for raw in raw_items:
        token = _strip_optional_port(raw.strip())
        if token and token not in seen:
            seen.add(token)
            result.append(token)
    return result or None


def normalize_device_filter(devices: Sequence[str] | str | None) -> str | None:
    """Normalize an RDMA device whitelist into a comma-separated string (stripping ``:port`` suffixes)."""
    items = _split_device_names(devices, env_fallback=False)
    return ",".join(items) if items else None


def parse_cpu_list(spec: str) -> frozenset[int]:
    """Parse a Linux cpulist string such as ``'0-3,8,10-11'`` into CPU IDs."""
    cpus: set[int] = set()
    for part in spec.strip().split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"Invalid CPU range in cpulist: {token!r}")
            cpus.update(range(start, end + 1))
        else:
            cpus.add(int(token))
    return frozenset(cpus)


def get_process_cpu_affinity() -> frozenset[int]:
    """Return the CPU IDs currently allowed for the calling thread."""
    if sys.platform == "linux" and hasattr(os, "sched_getaffinity"):
        try:
            return frozenset(os.sched_getaffinity(0))
        except OSError:
            pass
    count = os.cpu_count() or 1
    return frozenset(range(count))


def discover_numa_cpus(sys_node_root: Path = Path("/sys/devices/system/node")) -> dict[int, frozenset[int]]:
    """Discover ``{numa_node_id: cpu_set}`` from Linux sysfs."""
    numa_map: dict[int, frozenset[int]] = {}
    if sys_node_root.is_dir():
        for entry in sys_node_root.iterdir():
            if not entry.name.startswith("node"):
                continue
            suffix = entry.name[4:]
            if not suffix.isdigit():
                continue
            cpulist = _read_text(entry / "cpulist")
            if not cpulist:
                # Skip CPU-less memory nodes (e.g. CXL or HBM-only NUMA domains).
                continue
            try:
                cpus = parse_cpu_list(cpulist)
            except ValueError:
                continue
            if cpus:
                numa_map[int(suffix)] = cpus
    if not numa_map:
        return {0: get_process_cpu_affinity()}
    return dict(sorted(numa_map.items()))


def _read_device_numa(device_dir: Path) -> int | None:
    raw = _read_text(device_dir / "numa_node")
    if raw is None:
        return None
    try:
        numa = int(raw)
    except ValueError:
        return None
    # Virtualized or single-NUMA Linux kernels report -1; normalize to NUMA 0.
    return numa if numa >= 0 else 0


def _inspect_roce_netdev(device_dir: Path) -> tuple[str | None, bool]:
    """Return ``(netdev_name, is_up)`` for an RDMA device's associated netdev, if any."""
    net_dir = device_dir / "net"
    if not net_dir.is_dir():
        return None, False
    netdevs = sorted(net_dir.iterdir(), key=lambda p: _natural_sort_key(p.name))
    if not netdevs:
        return None, False
    for nd in netdevs:
        operstate = (_read_text(nd / "operstate") or "").lower()
        carrier = _read_text(nd / "carrier")
        if operstate == "up" or carrier == "1":
            return nd.name, True
    return netdevs[0].name, False


def get_netdev_ipv4(netdev: str) -> str | None:
    """Return the IPv4 address bound to Linux interface ``netdev``, or ``None`` if unavailable."""
    if sys.platform != "linux" or not netdev:
        return None
    import fcntl

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            ifreq = struct.pack("256s", netdev.encode("utf-8")[:15])
            res = fcntl.ioctl(sock.fileno(), _SIOCGIFADDR, ifreq)
            return socket.inet_ntoa(res[20:24])
    except OSError:
        return None


def get_rdma_device_ipv4(
    device_name: str | Sequence[str] | None,
    *,
    sys_ib_root: Path = Path("/sys/class/infiniband"),
) -> str | None:
    """Resolve an active IPv4 address for the RoCE/IPoIB netdev backing ``device_name`` on Linux."""
    if sys.platform != "linux":
        return None
    names = _split_device_names(device_name, env_fallback=False)
    if not names:
        return None
    for name in names:
        netdev, is_up = _inspect_roce_netdev(sys_ib_root / name / "device")
        if netdev and is_up:
            ip = get_netdev_ipv4(netdev)
            if ip:
                return ip
    return None


def discover_rdma_devices(
    sys_ib_root: Path = Path("/sys/class/infiniband"),
    *,
    allowed_devices: Sequence[str] | str | None = None,
    require_routable: bool = True,
) -> list[RdmaDeviceInfo]:
    """Discover active, routable RDMA HCAs and their NUMA locality from Linux sysfs.

    Accepts optional ``allowed_devices`` (falling back to ``TQ_RDMA_DEVICES``) and strips
    optional UCX-style ``:port`` suffixes (for example ``'mlx5_0:1'``). Filters out inactive
    ports, down RoCE netdevs (when ``require_routable=True``), and slower management NICs when
    high-speed fabric HCAs (>= 100 Gb/s) are present without an explicit whitelist.
    """
    explicit_allow = _split_device_names(allowed_devices, env_fallback=True)
    allow_set = set(explicit_allow) if explicit_allow is not None else None

    if not sys_ib_root.is_dir():
        if explicit_allow is not None:
            logger.warning(
                "Configured RDMA device filter %r matched no devices (%s does not exist).",
                ",".join(explicit_allow),
                sys_ib_root,
            )
        return []

    discovered: list[RdmaDeviceInfo] = []
    for dev_dir in sorted(sys_ib_root.iterdir(), key=lambda p: _natural_sort_key(p.name)):
        name = dev_dir.name
        if allow_set is not None and name not in allow_set:
            continue
        ports_dir = dev_dir / "ports"
        if not ports_dir.is_dir():
            continue

        active_rate = -1.0
        has_active_port = False
        has_ib_port = False
        has_eth_port = False

        for port_dir in sorted(ports_dir.iterdir(), key=lambda p: _natural_sort_key(p.name)):
            state = (_read_text(port_dir / "state") or "").upper()
            if "ACTIVE" not in state:
                continue
            phys_state = _read_text(port_dir / "phys_state")
            if phys_state is not None and "LINKUP" not in phys_state.upper():
                continue

            has_active_port = True
            link_layer = (_read_text(port_dir / "link_layer") or "").lower()
            if "infiniband" in link_layer:
                has_ib_port = True
            elif "ethernet" in link_layer:
                has_eth_port = True

            rate_text = _read_text(port_dir / "rate") or ""
            match = _RATE_PATTERN.search(rate_text)
            if match:
                active_rate = max(active_rate, float(match.group(1)))

        if not has_active_port:
            continue

        device_link = dev_dir / "device"
        netdev_name, netdev_up = _inspect_roce_netdev(device_link)
        if require_routable and has_eth_port and not has_ib_port and netdev_name is not None and not netdev_up:
            continue

        numa_raw = _read_device_numa(device_link)
        numa_node = 0 if numa_raw is None else numa_raw
        discovered.append(
            RdmaDeviceInfo(
                name=name,
                numa_node=numa_node,
                rate_gbps=max(active_rate, 0.0),
                netdev=netdev_name,
            )
        )

    # Without an explicit whitelist, exclude low-speed management NICs (e.g. 25 Gb/s)
    # when high-speed RDMA fabric NICs (>= 100 Gb/s) are present on the same host.
    if allow_set is None and len(discovered) > 1:
        known_rates = [d.rate_gbps for d in discovered if d.rate_gbps > 0.0]
        if known_rates:
            max_rate = max(known_rates)
            if max_rate >= 100.0:
                filtered = [d for d in discovered if d.rate_gbps == 0.0 or d.rate_gbps >= max_rate * 0.5]
                if filtered:
                    discovered = filtered

    if explicit_allow is not None and not discovered:
        logger.warning(
            "Configured RDMA device filter %r matched no active RDMA devices under %s.",
            ",".join(explicit_allow),
            sys_ib_root,
        )

    discovered.sort(key=lambda d: (d.numa_node, _natural_sort_key(d.name)))
    return discovered


def _interleave_devices_by_numa(devices: Sequence[RdmaDeviceInfo]) -> list[tuple[int, str]]:
    """Interleave ``(numa_node, nic_name)`` across NUMA nodes so ranks spread evenly."""
    by_numa: dict[int, list[str]] = defaultdict(list)
    for dev in sorted(devices, key=lambda d: (d.numa_node, _natural_sort_key(d.name))):
        by_numa[dev.numa_node].append(dev.name)

    numa_ids = sorted(by_numa)
    slots: list[tuple[int, str]] = []
    idx = 0
    while True:
        added = False
        for numa_id in numa_ids:
            nics = by_numa[numa_id]
            if idx < len(nics):
                slots.append((numa_id, nics[idx]))
                added = True
        if not added:
            break
        idx += 1
    return slots


def _compute_run_offset(run_id: str | None, local_world_size: int, num_slots: int) -> int:
    # Spread separate small jobs (e.g. 1 unit/host) across NUMA/NIC slots instead of
    # pinning every job's rank 0 to slot 0.
    if not run_id or num_slots <= 1 or local_world_size >= num_slots:
        return 0
    digest = hashlib.blake2b(run_id.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % num_slots


def plan_storage_unit_affinity(
    *,
    local_rank: int = 0,
    local_world_size: int = 1,
    run_id: str | None = None,
    include_rdma_nics: bool = False,
    allowed_devices: Sequence[str] | str | None = None,
    numa_cpus: Mapping[int, frozenset[int]] | None = None,
    rdma_devices: Sequence[RdmaDeviceInfo] | None = None,
    allowed_cpus: frozenset[int] | None = None,
) -> LocalAffinityPlan:
    """Assign a StorageUnit to one NUMA node, its allowed CPUs, and optionally one local RDMA NIC.

    Only NUMA nodes intersecting the current CPU affinity mask are considered so container
    ``cpuset`` limits are respected. When ``include_rdma_nics=True`` (or ``rdma_devices`` is
    provided), same-host units are interleaved across active ``(numa_node, nic)`` slots so each
    unit aligns its memory, CPUs, and RDMA NIC on the same socket.
    """
    if local_rank < 0:
        raise ValueError(f"local_rank must be non-negative, got {local_rank}")
    if local_world_size <= 0:
        raise ValueError(f"local_world_size must be positive, got {local_world_size}")

    cpu_pool = get_process_cpu_affinity() if allowed_cpus is None else frozenset(allowed_cpus)
    numa_map = discover_numa_cpus() if numa_cpus is None else dict(numa_cpus)
    eligible_numas = sorted(nid for nid, cpus in numa_map.items() if cpus & cpu_pool)
    accessible_numas = set(eligible_numas)

    if rdma_devices is not None:
        devices = list(rdma_devices)
    elif include_rdma_nics:
        devices = discover_rdma_devices(allowed_devices=allowed_devices)
    else:
        devices = []

    if devices:
        local_devices = [d for d in devices if d.numa_node in accessible_numas] if accessible_numas else devices
        candidate_devices = local_devices or devices
        slots = _interleave_devices_by_numa(candidate_devices)
        offset = _compute_run_offset(run_id, local_world_size, len(slots))
        target_numa, target_nic = slots[(local_rank + offset) % len(slots)]
        target_cpus = (numa_map.get(target_numa, frozenset()) & cpu_pool) or cpu_pool
        return LocalAffinityPlan(numa_node=target_numa, cpu_set=target_cpus, nic_devices=(target_nic,))

    if not eligible_numas:
        return LocalAffinityPlan(numa_node=None, cpu_set=cpu_pool)

    offset = _compute_run_offset(run_id, local_world_size, len(eligible_numas))
    target_numa = eligible_numas[(local_rank + offset) % len(eligible_numas)]
    target_cpus = numa_map[target_numa] & cpu_pool
    return LocalAffinityPlan(numa_node=target_numa, cpu_set=target_cpus)


def apply_numa_affinity(plan: LocalAffinityPlan) -> bool:
    """Bind the calling thread to ``plan.cpu_set`` on Linux; return True if applied.

    Running before worker, ZMQ, and RDMA threads start lets them inherit the mask, and Linux
    first-touch page allocation keeps memory on the local NUMA node while spilling if full.
    Non-Linux platforms and restricted containers (``OSError``) are skipped safely.
    """
    if sys.platform != "linux" or not plan.cpu_set or not hasattr(os, "sched_setaffinity"):
        return False
    try:
        os.sched_setaffinity(0, set(plan.cpu_set))
        return True
    except OSError as exc:
        logger.warning("Failed to apply NUMA CPU affinity (%d cores): %s", len(plan.cpu_set), exc)
        return False


def resolve_affinity_enabled(
    affinity_config: Mapping[str, Any] | None,
    *,
    is_rdma_backend: bool = False,
) -> bool:
    """Resolve whether StorageUnit NUMA/NIC affinity is enabled.

    ``enabled: auto`` (the default when omitted) enables affinity for RDMA payload backends and
    leaves it disabled for ZMQ.
    """
    if not affinity_config:
        return is_rdma_backend
    if not isinstance(affinity_config, Mapping):
        raise ValueError(f"Invalid affinity config: expected mapping or None, got {type(affinity_config).__name__}")
    raw = affinity_config.get("enabled", "auto")
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return is_rdma_backend
    text = str(raw).strip().lower()
    if text == "auto":
        return is_rdma_backend
    if text in {"true", "1", "yes", "on"}:
        return True
    if text in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"Invalid affinity.enabled value: {raw!r}; expected true, false, or 'auto'")
