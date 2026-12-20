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

"""NUMA, CPU-affinity, and RDMA-NIC topology utilities for SimpleStorage and PayloadTransfer."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import os
import platform
import re
import socket
import struct
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transfer_queue.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Linux memory policy and madvise constants.
_MPOL_PREFERRED = 1
_MADV_DONTFORK = 10
_MADV_HUGEPAGE = 14

# Linux syscall numbers for (mbind, set_mempolicy) by architecture.
_NUMA_SYSCALLS: dict[str, tuple[int, int]] = {
    "x86_64": (237, 238),
    "amd64": (237, 238),
    "aarch64": (235, 237),
    "arm64": (235, 237),
}

_RATE_PATTERN = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*Gb/sec", re.IGNORECASE)
_NATURAL_PART_PATTERN = re.compile(r"(\d+)")

_LIBC: ctypes.CDLL | None = None
_LIBC_LOADED = False
_MEMPOLICY_EPERM_WARNED = False


@dataclass(frozen=True)
class RdmaDeviceInfo:
    """Discovered active RDMA device and its NUMA/link/PCIe attributes."""

    name: str
    numa_node: int
    rate_gbps: float = 0.0
    netdev: str | None = None
    pci_bdf: str | None = None
    pci_sysfs_path: str | None = None


@dataclass(frozen=True)
class LocalAffinityPlan:
    """Resolved CPU, NUMA, and RDMA NIC assignment for one local process."""

    numa_node: int | None
    cpu_set: frozenset[int]
    nic_devices: tuple[str, ...] = ()
    pinned_cores: bool = False


def _natural_sort_key(text: str) -> tuple[Any, ...]:
    parts = _NATURAL_PART_PATTERN.split(text)
    return tuple(int(part) if part.isdigit() else part for part in parts)


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _get_libc() -> ctypes.CDLL | None:
    global _LIBC, _LIBC_LOADED
    if not _LIBC_LOADED:
        _LIBC_LOADED = True
        try:
            _LIBC = ctypes.CDLL(None, use_errno=True)
        except OSError:
            _LIBC = None
    return _LIBC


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
    try:
        return frozenset(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
        return frozenset(range(count))


def discover_numa_cpus(sys_node_root: Path = Path("/sys/devices/system/node")) -> dict[int, frozenset[int]]:
    """Discover ``{numa_node_id: cpu_set}`` from Linux sysfs."""
    numa_map: dict[int, frozenset[int]] = {}
    if sys_node_root.is_dir():
        for entry in sorted(sys_node_root.iterdir(), key=lambda p: _natural_sort_key(p.name)):
            if not entry.name.startswith("node"):
                continue
            suffix = entry.name[4:]
            if not suffix.isdigit():
                continue
            cpulist = _read_text(entry / "cpulist")
            if not cpulist:
                continue
            try:
                cpus = parse_cpu_list(cpulist)
            except ValueError:
                continue
            if cpus:
                numa_map[int(suffix)] = cpus
    if not numa_map:
        numa_map[0] = get_process_cpu_affinity()
    return numa_map


def _parse_allowed_devices(allowed_devices: Sequence[str] | str | None) -> list[str] | None:
    if allowed_devices is None:
        env_val = os.environ.get("TQ_RDMA_DEVICES", "").strip()
        if not env_val:
            return None
        return [item.strip() for item in env_val.split(",") if item.strip()]
    if isinstance(allowed_devices, str):
        items = [item.strip() for item in allowed_devices.split(",") if item.strip()]
        return items or None
    items = [str(item).strip() for item in allowed_devices if str(item).strip()]
    return items or None


def _read_device_numa(device_dir: Path) -> int | None:
    """Read a PCI/IB device's NUMA node, returning ``None`` if sysfs entry is missing."""
    raw = _read_text(device_dir / "numa_node")
    if raw is None:
        return None
    try:
        numa = int(raw)
    except ValueError:
        return None
    # Virtualized / single-NUMA Linux kernels report -1; normalize to NUMA 0.
    return numa if numa >= 0 else 0


def _read_device_pci_info(device_dir: Path) -> tuple[str | None, str | None]:
    try:
        resolved = device_dir.resolve()
    except OSError:
        return None, None
    name = resolved.name
    bdf = name.lower() if (":" in name and "." in name) else None
    return bdf, str(resolved)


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


_SIOCGIFADDR = 0x8915


def get_netdev_ipv4(netdev: str) -> str | None:
    """Return the IPv4 address bound to Linux interface ``netdev``, or ``None`` if unavailable."""
    if not netdev:
        return None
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
    """Resolve an active IPv4 address for the RoCE/IPoIB netdev backing ``device_name``."""
    names = _parse_allowed_devices(device_name)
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
    """Discover active, routable RDMA HCAs and their NUMA locality from sysfs.

    Filters out inactive ports, down RoCE netdevs (when ``require_routable=True``),
    and clearly slower management HCAs when high-speed fabric HCAs (>= 100 Gb/s) are
    present and no explicit device whitelist is supplied.
    """
    explicit_allow = _parse_allowed_devices(allowed_devices)
    allow_set = set(explicit_allow) if explicit_allow is not None else None

    if not sys_ib_root.is_dir():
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
        pci_bdf, pci_sysfs_path = _read_device_pci_info(device_link)
        discovered.append(
            RdmaDeviceInfo(
                name=name,
                numa_node=numa_node,
                rate_gbps=max(active_rate, 0.0),
                netdev=netdev_name,
                pci_bdf=pci_bdf,
                pci_sysfs_path=pci_sysfs_path,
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
    if not run_id or num_slots <= 1 or local_world_size >= num_slots:
        return 0
    digest = hashlib.blake2b(run_id.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % num_slots


def _partition_cpus_for_pinning(
    numa_cpus: frozenset[int],
    *,
    rank_within_numa: int,
    units_on_numa: int,
) -> frozenset[int]:
    sorted_cpus = sorted(numa_cpus)
    if not sorted_cpus or units_on_numa <= 1:
        return numa_cpus
    n = len(sorted_cpus)
    if units_on_numa >= n:
        return frozenset({sorted_cpus[rank_within_numa % n]})
    base, rem = divmod(n, units_on_numa)
    start = rank_within_numa * base + min(rank_within_numa, rem)
    size = base + (1 if rank_within_numa < rem else 0)
    return frozenset(sorted_cpus[start : start + size])


def plan_storage_unit_affinity(
    *,
    local_rank: int = 0,
    local_world_size: int = 1,
    run_id: str | None = None,
    pin_cores: bool = False,
    allowed_devices: Sequence[str] | str | None = None,
    numa_cpus: Mapping[int, frozenset[int]] | None = None,
    rdma_devices: Sequence[RdmaDeviceInfo] | None = None,
    allowed_cpus: frozenset[int] | None = None,
) -> LocalAffinityPlan:
    """Compute a deterministic NUMA, CPU-set, and single-NIC assignment for a StorageUnit.

    Restricts candidate RDMA devices to NUMA nodes reachable from the container's allowed
    CPU set (when any match), and interleaves across active ``(numa_node, nic)`` slots so
    units spread evenly without stranding on NIC-less or cross-socket NUMA nodes.
    """
    if local_rank < 0:
        raise ValueError(f"local_rank must be non-negative, got {local_rank}")
    if local_world_size <= 0:
        raise ValueError(f"local_world_size must be positive, got {local_world_size}")

    cpu_pool = get_process_cpu_affinity() if allowed_cpus is None else frozenset(allowed_cpus)
    numa_map = discover_numa_cpus() if numa_cpus is None else dict(numa_cpus)
    devices = discover_rdma_devices(allowed_devices=allowed_devices) if rdma_devices is None else list(rdma_devices)

    accessible_numas = {nid for nid, cpus in numa_map.items() if cpus & cpu_pool}

    if devices:
        # Respect container cpuset: prefer NICs whose NUMA node has allowed CPUs.
        local_devices = [d for d in devices if d.numa_node in accessible_numas] if accessible_numas else devices
        candidate_devices = local_devices or devices
        slots = _interleave_devices_by_numa(candidate_devices)
        offset = _compute_run_offset(run_id, local_world_size, len(slots))
        slot_index = (local_rank + offset) % len(slots)
        target_numa, target_nic = slots[slot_index]
        nic_devices: tuple[str, ...] = (target_nic,)
        numa_peers = [slots[(r + offset) % len(slots)][0] for r in range(local_world_size)]
    else:
        eligible_numas = sorted(accessible_numas) or sorted(numa_map) or [0]
        offset = _compute_run_offset(run_id, local_world_size, len(eligible_numas))
        target_numa = eligible_numas[(local_rank + offset) % len(eligible_numas)]
        nic_devices = ()
        numa_peers = [eligible_numas[(r + offset) % len(eligible_numas)] for r in range(local_world_size)]

    numa_allowed = (numa_map.get(target_numa, frozenset()) & cpu_pool) or cpu_pool

    if pin_cores:
        same_numa_ranks = [r for r, nid in enumerate(numa_peers) if nid == target_numa]
        if local_rank in same_numa_ranks:
            rank_within_numa = same_numa_ranks.index(local_rank)
            units_on_numa = len(same_numa_ranks)
        else:
            rank_within_numa = 0
            units_on_numa = 1
        final_cpus = _partition_cpus_for_pinning(
            numa_allowed,
            rank_within_numa=rank_within_numa,
            units_on_numa=units_on_numa,
        )
    else:
        final_cpus = numa_allowed

    return LocalAffinityPlan(
        numa_node=target_numa,
        cpu_set=final_cpus,
        nic_devices=nic_devices,
        pinned_cores=pin_cores,
    )


def _format_pci_bdf_from_props(props: Any) -> str | None:
    """Format a canonical ``DDDD:BB:DD.0`` PCI BDF from PyTorch CUDA device properties."""
    bus_id = getattr(props, "pci_bus_id", None)
    if bus_id is None:
        return None
    if isinstance(bus_id, str):
        text = bus_id.strip().lower()
        return text if (":" in text and "." in text) else None
    if isinstance(bus_id, int):
        domain_id = int(getattr(props, "pci_domain_id", 0))
        device_id = int(getattr(props, "pci_device_id", 0))
        return f"{domain_id:04x}:{bus_id:02x}:{device_id:02x}.0"
    return None


def _resolve_physical_cuda_ordinal(logical_ordinal: int) -> int:
    """Map a logical CUDA device index through ``CUDA_VISIBLE_DEVICES`` when numeric."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        return logical_ordinal
    entries = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if 0 <= logical_ordinal < len(entries) and entries[logical_ordinal].isdigit():
        return int(entries[logical_ordinal])
    return logical_ordinal


def _normalize_pci_bdf(raw: str) -> str | None:
    """Normalize a PCI BDF string (including 8-hex-digit nvidia procfs domains) to ``DDDD:BB:DD.F``."""
    text = raw.strip().lower()
    parts = text.split(":")
    if len(parts) != 3 or "." not in parts[2]:
        return None
    domain, bus, dev_fn = parts
    try:
        domain_int = int(domain, 16)
        bus_int = int(bus, 16)
        dev_str, fn_str = dev_fn.split(".", 1)
        dev_int = int(dev_str, 16)
        fn_int = int(fn_str, 16)
    except ValueError:
        return None
    return f"{domain_int:04x}:{bus_int:02x}:{dev_int:02x}.{fn_int:x}"


def _lookup_nvidia_pci_bdf_by_minor(
    physical_ordinal: int,
    proc_nvidia_root: Path = Path("/proc/driver/nvidia/gpus"),
) -> str | None:
    """Passively map a physical NVIDIA GPU minor ordinal to its PCI BDF without initializing CUDA."""
    if not proc_nvidia_root.is_dir():
        return None
    try:
        entries = sorted(proc_nvidia_root.iterdir(), key=lambda p: p.name)
    except OSError:
        return None
    for gpu_dir in entries:
        info = _read_text(gpu_dir / "information")
        if not info:
            continue
        minor: int | None = None
        bus_loc: str | None = None
        for line in info.splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            key = key.strip().lower()
            val = val.strip()
            if key == "device minor" and val.isdigit():
                minor = int(val)
            elif key == "bus location":
                bus_loc = val
        if minor == physical_ordinal:
            return _normalize_pci_bdf(bus_loc or gpu_dir.name)
    return None


def _detect_local_gpu_context(
    *,
    gpu_pci_bdf: str | None = None,
    sys_pci_root: Path = Path("/sys/bus/pci/devices"),
    proc_nvidia_root: Path = Path("/proc/driver/nvidia/gpus"),
) -> tuple[int | None, int | None, str | None, str | None]:
    """Passively detect ``(physical_ordinal, numa_node, pci_bdf, pci_sysfs_path)`` without initing CUDA."""
    if gpu_pci_bdf is not None:
        bdf = gpu_pci_bdf.strip().lower()
        dev_dir = sys_pci_root / bdf
        numa = _read_device_numa(dev_dir)
        _, sysfs_path = _read_device_pci_info(dev_dir)
        return 0, numa, bdf, sysfs_path

    try:
        import torch

        if torch.cuda.is_initialized():
            logical = int(torch.cuda.current_device())
            physical = _resolve_physical_cuda_ordinal(logical)
            props = torch.cuda.get_device_properties(logical)
            detected_bdf = _format_pci_bdf_from_props(props)
            if detected_bdf is not None:
                dev_dir = sys_pci_root / detected_bdf
                numa = _read_device_numa(dev_dir)
                _, sysfs_path = _read_device_pci_info(dev_dir)
                return physical, numa, detected_bdf, sysfs_path
            return physical, None, None, None
    except Exception:
        pass

    # Passive pre-CUDA-init detection for Ray / single-GPU actors exposing CUDA_VISIBLE_DEVICES="<k>".
    raw_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw_cvd:
        cvd_entries = [tok.strip() for tok in raw_cvd.split(",") if tok.strip()]
        if len(cvd_entries) == 1 and cvd_entries[0].isdigit():
            physical = int(cvd_entries[0])
            passive_bdf = _lookup_nvidia_pci_bdf_by_minor(physical, proc_nvidia_root=proc_nvidia_root)
            if passive_bdf is not None:
                dev_dir = sys_pci_root / passive_bdf
                numa = _read_device_numa(dev_dir)
                _, sysfs_path = _read_device_pci_info(dev_dir)
                return physical, numa, passive_bdf, sysfs_path
            return physical, None, None, None

    env_local_rank = os.environ.get("LOCAL_RANK")
    if env_local_rank is not None and env_local_rank.isdigit():
        return int(env_local_rank), None, None, None
    return None, None, None, None


def _select_closest_nic(
    candidates: Sequence[RdmaDeviceInfo],
    *,
    gpu_sysfs_path: str | None,
    gpu_bdf: str | None,
    physical_ordinal: int,
) -> RdmaDeviceInfo:
    """Pick the single RDMA NIC closest in PCIe topology, falling back to physical ordinal."""
    if len(candidates) == 1:
        return candidates[0]

    # Prefer the NIC sharing the deepest PCIe switch ancestor path with the GPU.
    if gpu_sysfs_path:
        gpu_parts = Path(gpu_sysfs_path).parts
        scored: list[tuple[int, RdmaDeviceInfo]] = []
        for dev in candidates:
            if not dev.pci_sysfs_path:
                continue
            dev_parts = Path(dev.pci_sysfs_path).parts
            common = 0
            for a, b in zip(gpu_parts, dev_parts, strict=False):
                if a == b:
                    common += 1
                else:
                    break
            scored.append((common, dev))
        if scored:
            max_common = max(score for score, _ in scored)
            tied = [dev for score, dev in scored if score == max_common]
            if len(tied) == 1:
                return tied[0]
            candidates = tied

    # If multiple NICs remain tied (or sysfs paths are unavailable), spread evenly using
    # physical GPU ordinal or PCI BDF hash so Ray single-GPU actors never pile onto NIC 0.
    if physical_ordinal == 0 and gpu_bdf is not None:
        digest = hashlib.blake2b(gpu_bdf.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest, "big") % len(candidates)
        return candidates[idx]
    return candidates[physical_ordinal % len(candidates)]


def plan_client_affinity(
    *,
    allowed_devices: Sequence[str] | str | None = None,
    gpu_pci_bdf: str | None = None,
    gpu_ordinal: int | None = None,
    numa_cpus: Mapping[int, frozenset[int]] | None = None,
    rdma_devices: Sequence[RdmaDeviceInfo] | None = None,
    allowed_cpus: frozenset[int] | None = None,
    sys_pci_root: Path = Path("/sys/bus/pci/devices"),
    proc_nvidia_root: Path = Path("/proc/driver/nvidia/gpus"),
) -> LocalAffinityPlan:
    """Passively resolve client NUMA locality and RDMA NIC selection without mutating CPU affinity.

    - Single-GPU workers bind to the 1 NIC closest to their GPU (limiting per-HCA QP fan-out).
    - Unpinned multi-NUMA ``LOCAL_RANK`` workers interleave across accessible NUMA NICs.
    - CPU-only / driver processes expose all active NICs on their accessible NUMA node(s) so
      single-process clients are not single-NIC throttled.
    """
    cpu_pool = get_process_cpu_affinity() if allowed_cpus is None else frozenset(allowed_cpus)
    numa_map = discover_numa_cpus() if numa_cpus is None else dict(numa_cpus)
    devices = discover_rdma_devices(allowed_devices=allowed_devices) if rdma_devices is None else list(rdma_devices)

    detected_ordinal, gpu_numa, detected_bdf, gpu_sysfs_path = _detect_local_gpu_context(
        gpu_pci_bdf=gpu_pci_bdf,
        sys_pci_root=sys_pci_root,
        proc_nvidia_root=proc_nvidia_root,
    )
    physical_ordinal = detected_ordinal if gpu_ordinal is None else gpu_ordinal
    overlapping_numas = [nid for nid in sorted(numa_map) if numa_map[nid] & cpu_pool]

    if not devices:
        inferred = gpu_numa if gpu_numa is not None else (overlapping_numas[0] if overlapping_numas else 0)
        return LocalAffinityPlan(numa_node=inferred, cpu_set=cpu_pool, nic_devices=(), pinned_cores=False)

    # Case 1: Known GPU NUMA locality -> pick 1 closest NIC on that GPU's NUMA.
    if gpu_numa is not None:
        local_nics = [d for d in devices if d.numa_node == gpu_numa]
        chosen = _select_closest_nic(
            local_nics or devices,
            gpu_sysfs_path=gpu_sysfs_path,
            gpu_bdf=detected_bdf,
            physical_ordinal=physical_ordinal or 0,
        )
        return LocalAffinityPlan(
            numa_node=chosen.numa_node,
            cpu_set=cpu_pool,
            nic_devices=(chosen.name,),
            pinned_cores=False,
        )

    # Case 2: Worker ordinal known (e.g. LOCAL_RANK / GPU without sysfs NUMA) -> spread evenly across
    # all accessible NUMA nodes rather than collapsing everyone onto NUMA 0.
    if physical_ordinal is not None:
        accessible_devices = [d for d in devices if d.numa_node in overlapping_numas] if overlapping_numas else devices
        slots = _interleave_devices_by_numa(accessible_devices or devices)
        target_numa, target_nic = slots[physical_ordinal % len(slots)]
        return LocalAffinityPlan(
            numa_node=target_numa,
            cpu_set=cpu_pool,
            nic_devices=(target_nic,),
            pinned_cores=False,
        )

    # Case 3: CPU-only / driver process -> expose all active NICs on accessible NUMA node(s)
    # (1-NUMA containers stay restricted to local NICs; unpinned multi-NUMA drivers use all HCAs).
    accessible_devices = [d for d in devices if d.numa_node in overlapping_numas] if overlapping_numas else devices
    chosen_devices = accessible_devices or devices
    target_numa = overlapping_numas[0] if len(overlapping_numas) == 1 else chosen_devices[0].numa_node
    return LocalAffinityPlan(
        numa_node=target_numa,
        cpu_set=cpu_pool,
        nic_devices=tuple(d.name for d in chosen_devices),
        pinned_cores=False,
    )


def _build_nodemask(numa_node: int) -> tuple[ctypes.Array[ctypes.c_ulong], int]:
    ulong_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    n_words = (numa_node // ulong_bits) + 1
    nodemask = (ctypes.c_ulong * n_words)()
    nodemask[numa_node // ulong_bits] = 1 << (numa_node % ulong_bits)
    return nodemask, n_words * ulong_bits + 1


def _log_mempolicy_error(op_name: str, numa_node: int, err: int) -> None:
    global _MEMPOLICY_EPERM_WARNED
    if err in (errno.EPERM, errno.ENOSYS):
        if not _MEMPOLICY_EPERM_WARNED:
            _MEMPOLICY_EPERM_WARNED = True
            logger.warning(
                "%s(MPOL_PREFERRED, node=%d) unavailable (%s); falling back to default page placement.",
                op_name,
                numa_node,
                os.strerror(err),
            )
    else:
        logger.debug("%s(MPOL_PREFERRED, node=%d) failed: %s", op_name, numa_node, os.strerror(err))


def _set_mempolicy_preferred(numa_node: int) -> bool:
    libc = _get_libc()
    syscalls = _NUMA_SYSCALLS.get(platform.machine().lower())
    if libc is None or syscalls is None or numa_node < 0:
        return False

    _, nr_set_mempolicy = syscalls
    nodemask, maxnode = _build_nodemask(numa_node)
    ctypes.set_errno(0)
    ret = libc.syscall(
        ctypes.c_long(nr_set_mempolicy),
        ctypes.c_int(_MPOL_PREFERRED),
        ctypes.byref(nodemask),
        ctypes.c_ulong(maxnode),
    )
    if ret == 0:
        return True
    _log_mempolicy_error("set_mempolicy", numa_node, ctypes.get_errno())
    return False


def _mbind_preferred(addr: int, size: int, numa_node: int) -> bool:
    libc = _get_libc()
    syscalls = _NUMA_SYSCALLS.get(platform.machine().lower())
    if libc is None or syscalls is None or numa_node < 0 or size <= 0:
        return False

    nr_mbind, _ = syscalls
    nodemask, maxnode = _build_nodemask(numa_node)
    ctypes.set_errno(0)
    ret = libc.syscall(
        ctypes.c_long(nr_mbind),
        ctypes.c_void_p(addr),
        ctypes.c_ulong(size),
        ctypes.c_int(_MPOL_PREFERRED),
        ctypes.byref(nodemask),
        ctypes.c_ulong(maxnode),
        ctypes.c_uint(0),
    )
    if ret == 0:
        return True
    _log_mempolicy_error("mbind", numa_node, ctypes.get_errno())
    return False


def apply_numa_affinity(plan: LocalAffinityPlan) -> bool:
    """Apply CPU affinity and preferred NUMA memory policy to the calling thread.

    Best-effort: container seccomp restrictions (``EPERM``) are logged once and ignored so
    startup never fails on restricted environments. Must be called early in process startup
    before worker threads or RDMA engines spawn child threads.
    """
    applied = False
    if plan.cpu_set and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, set(plan.cpu_set))
            applied = True
        except OSError as exc:
            logger.warning("Failed to apply CPU affinity (%d cores): %s", len(plan.cpu_set), exc)

    if plan.numa_node is not None and _set_mempolicy_preferred(plan.numa_node):
        applied = True

    return applied


def bind_buffer_memory(
    addr: int,
    size: int,
    numa_node: int | None,
    *,
    hugepage: bool = True,
    dontfork: bool = True,
) -> None:
    """Apply best-effort NUMA ``mbind``, THP (``MADV_HUGEPAGE``), and ``MADV_DONTFORK`` to a buffer.

    Safe to call on client processes without altering process-wide CPU affinity or memory policy.
    """
    if size <= 0 or addr <= 0:
        return

    libc = _get_libc()
    if libc is not None:
        for enabled, advice, label in (
            (hugepage, _MADV_HUGEPAGE, "MADV_HUGEPAGE"),
            (dontfork, _MADV_DONTFORK, "MADV_DONTFORK"),
        ):
            if not enabled:
                continue
            ctypes.set_errno(0)
            ret = libc.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(size), ctypes.c_int(advice))
            if ret != 0:
                logger.debug("madvise(%s) failed for %d bytes: %s", label, size, os.strerror(ctypes.get_errno()))

    if numa_node is not None:
        _mbind_preferred(addr, size, numa_node)


def resolve_affinity_enabled(affinity_config: Mapping[str, Any] | None, *, is_rdma_backend: bool) -> bool:
    """Resolve whether automatic StorageUnit NUMA/NIC affinity should be applied.

    Supports ``enabled: true | false | "auto"``. In ``"auto"`` mode (the default), affinity is
    enabled automatically for RDMA payload backends and left disabled for plain ZMQ unless opted in.
    """
    if not affinity_config:
        return is_rdma_backend
    raw = affinity_config.get("enabled", "auto")
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text == "auto":
        return is_rdma_backend
    if text in {"true", "1", "yes", "on"}:
        return True
    if text in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"Invalid affinity.enabled value: {raw!r}; expected true, false, or 'auto'")


def normalize_device_filter(raw: Any) -> str | None:
    """Normalize a string or sequence RDMA device filter into a comma-separated string or ``None``."""
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        return stripped or None
    if isinstance(raw, Sequence) and not isinstance(raw, bytes | bytearray):
        joined = ",".join(str(item).strip() for item in raw if str(item).strip())
        return joined or None
    raise ValueError(f"Invalid RDMA devices specification {raw!r}; expected str, sequence of str, or None")


def resolve_affinity_device_whitelist(config: Mapping[str, Any] | None) -> str | None:
    """Return optional RDMA device whitelist from ``config['affinity']['devices']`` (transport-agnostic)."""
    if not isinstance(config, Mapping):
        return None
    affinity_conf = config.get("affinity")
    if not isinstance(affinity_conf, Mapping):
        return None
    return normalize_device_filter(affinity_conf.get("devices"))
