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

"""Linux NUMA CPU and RDMA NIC affinity planning utilities for SimpleStorageUnit."""

from __future__ import annotations

import hashlib
import os
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transfer_queue.utils.common import set_pytorch_auto_parallel_threads
from transfer_queue.utils.logging_utils import get_logger
from transfer_queue.utils.rdma_utils import RdmaDeviceInfo, discover_rdma_devices

logger = get_logger(__name__)
_NATURAL_PART_PATTERN = re.compile(r"(\d+)")


def _natural_sort_key(text: str) -> tuple[Any, ...]:
    return tuple(int(part) if part.isdigit() else part for part in _NATURAL_PART_PATTERN.split(text))


@dataclass(frozen=True)
class LocalAffinityPlan:
    """Resolved NUMA node, CPU set, and optional RDMA NICs for one local StorageUnit."""

    numa_node: int | None
    cpu_set: frozenset[int]
    nic_devices: tuple[str, ...] = ()


def parse_cpu_list(spec: str) -> frozenset[int]:
    """Parse a Linux sysfs CPU list specification such as ``'0-3,8,10-11'``."""
    cpus: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"Invalid CPU range {token!r} in {spec!r}")
            cpus.update(range(start, end + 1))
        else:
            cpus.add(int(token))
    return frozenset(cpus)


def get_process_cpu_affinity() -> frozenset[int]:
    """Return the CPU IDs currently permitted for this process."""
    if hasattr(os, "sched_getaffinity"):
        try:
            cpus = os.sched_getaffinity(0)
            if cpus:
                return frozenset(cpus)
        except OSError:
            pass
    return frozenset(range(os.cpu_count() or 1))


def configure_storage_worker_threads(plan: LocalAffinityPlan | None, info: str) -> None:
    """Limit PyTorch intra-op parallelism on the calling SimpleStorage worker."""
    # Repeated small merges can spend more time synchronizing a large thread team than copying.
    threads = min(int(os.environ.get("TQ_NUM_THREADS", 4)), len(get_process_cpu_affinity()))
    if plan is not None and plan.cpu_set:
        threads = min(threads, len(plan.cpu_set))
    set_pytorch_auto_parallel_threads(target_num_threads=max(1, threads), info=info)


def discover_numa_cpus(sys_node_root: Path = Path("/sys/devices/system/node")) -> dict[int, frozenset[int]]:
    """Map each NUMA node ID with CPUs to its CPU set via Linux sysfs."""
    numa_map: dict[int, frozenset[int]] = {}
    if sys_node_root.is_dir():
        for entry in sorted(sys_node_root.iterdir(), key=lambda p: p.name):
            if not entry.name.startswith("node"):
                continue
            suffix = entry.name[4:]
            if not suffix.isdigit():
                continue
            try:
                cpulist = (entry / "cpulist").read_text(encoding="utf-8").strip()
            except OSError:
                continue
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
    """Assign a StorageUnit to its NUMA node, allowed CPUs, and optional RDMA NICs.

    Only NUMA nodes intersecting the current CPU affinity mask are considered so container
    ``cpuset`` limits are respected. When ``include_rdma_nics=True`` (or ``rdma_devices`` is
    provided), NIC assignment scales with ``local_world_size``:

    - ``local_world_size == 1``: expose all eligible high-speed NICs without locking the lone
      unit to a single NUMA socket or single NIC.
    - ``1 < local_world_size < len(nics)``: bind each unit to one NUMA node and partition that
      node's local NICs disjointly among the units placed on it.
    - ``local_world_size >= len(nics)``: interleave units across ``(numa_node, nic)`` slots so
      each unit aligns its memory, CPUs, and one local RDMA NIC on the same socket.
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
        by_numa: dict[int, list[str]] = defaultdict(list)
        for dev in sorted(candidate_devices, key=lambda d: (d.numa_node, _natural_sort_key(d.name))):
            by_numa[dev.numa_node].append(dev.name)

        if local_world_size == 1:
            all_nics = tuple(d.name for d in sorted(candidate_devices, key=lambda d: _natural_sort_key(d.name)))
            if len(by_numa) == 1:
                only_numa = next(iter(by_numa))
                target_cpus = (numa_map.get(only_numa, frozenset()) & cpu_pool) or cpu_pool
                return LocalAffinityPlan(numa_node=only_numa, cpu_set=target_cpus, nic_devices=all_nics)
            return LocalAffinityPlan(numa_node=None, cpu_set=cpu_pool, nic_devices=all_nics)

        slots = _interleave_devices_by_numa(candidate_devices)
        offset = _compute_run_offset(run_id, local_world_size, len(slots))
        if local_world_size < len(slots):
            eff_rank = local_rank % local_world_size
            rank_numas = [slots[(r + offset) % len(slots)][0] for r in range(local_world_size)]
            target_numa = rank_numas[eff_rank]
            numa_ranks = [r for r, nid in enumerate(rank_numas) if nid == target_numa]
            rank_in_numa = numa_ranks.index(eff_rank)
            numa_nics = by_numa[target_numa]
            start = (rank_in_numa * len(numa_nics)) // len(numa_ranks)
            end = ((rank_in_numa + 1) * len(numa_nics)) // len(numa_ranks)
            assigned_nics = tuple(numa_nics[start:end])
        else:
            target_numa, target_nic = slots[(local_rank + offset) % len(slots)]
            assigned_nics = (target_nic,)

        target_cpus = (numa_map.get(target_numa, frozenset()) & cpu_pool) or cpu_pool
        return LocalAffinityPlan(numa_node=target_numa, cpu_set=target_cpus, nic_devices=assigned_nics)

    if not eligible_numas:
        return LocalAffinityPlan(numa_node=None, cpu_set=cpu_pool)

    offset = _compute_run_offset(run_id, local_world_size, len(eligible_numas))
    target_numa = eligible_numas[(local_rank + offset) % len(eligible_numas)]
    return LocalAffinityPlan(numa_node=target_numa, cpu_set=numa_map[target_numa] & cpu_pool)


def apply_numa_affinity(plan: LocalAffinityPlan) -> bool:
    """Bind the calling thread to ``plan.cpu_set`` on Linux; return True if applied.

    Running before worker, ZMQ, and RDMA threads start lets them inherit the mask, and Linux
    first-touch page allocation keeps memory on the local NUMA node while spilling if full.
    Non-Linux platforms and restricted containers (``OSError``) are skipped safely.
    """
    if sys.platform != "linux" or not plan.cpu_set or not hasattr(os, "sched_setaffinity"):
        return False
    try:
        os.sched_setaffinity(0, plan.cpu_set)
        return True
    except OSError as exc:
        logger.debug("Skipping NUMA CPU affinity (%s): %s", plan, exc)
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
