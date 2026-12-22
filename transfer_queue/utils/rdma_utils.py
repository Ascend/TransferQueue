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

"""Linux RDMA HCA discovery and whitelist normalization utilities."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transfer_queue.utils.logging_utils import get_logger

logger = get_logger(__name__)

_RATE_PATTERN = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*Gb/sec", re.IGNORECASE)
_NATURAL_PART_PATTERN = re.compile(r"(\d+)")


@dataclass(frozen=True)
class RdmaDeviceInfo:
    """Discovered active RDMA device and its NUMA and link attributes."""

    name: str
    numa_node: int
    rate_gbps: float = 0.0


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


def list_active_rdma_netdevs(
    devices: Sequence[str] | str | None,
    *,
    sys_ib_root: Path = Path("/sys/class/infiniband"),
) -> list[str]:
    """Return active RoCE/IPoIB netdev names backing ``devices`` on Linux sysfs."""
    names = _split_device_names(devices, env_fallback=False)
    if not names:
        return []
    result: list[str] = []
    for name in names:
        netdev, is_up = _inspect_roce_netdev(sys_ib_root / name / "device")
        if netdev and is_up:
            result.append(netdev)
    return result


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
