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

"""Linux NUMA CPU affinity utilities for SimpleStorageUnit."""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transfer_queue.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class LocalAffinityPlan:
    """Resolved NUMA node and CPU set for one local StorageUnit process."""

    numa_node: int | None
    cpu_set: frozenset[int]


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


def _compute_run_offset(run_id: str | None, local_world_size: int, num_slots: int) -> int:
    # Spread separate small jobs (e.g. 1 unit/host) across NUMA nodes instead of
    # pinning every job's rank 0 to NUMA 0.
    if not run_id or num_slots <= 1 or local_world_size >= num_slots:
        return 0
    digest = hashlib.blake2b(run_id.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % num_slots


def plan_storage_unit_affinity(
    *,
    local_rank: int = 0,
    local_world_size: int = 1,
    run_id: str | None = None,
    numa_cpus: Mapping[int, frozenset[int]] | None = None,
    allowed_cpus: frozenset[int] | None = None,
) -> LocalAffinityPlan:
    """Assign a StorageUnit to one NUMA node and its allowed CPUs.

    Only NUMA nodes intersecting the current CPU affinity mask are considered so
    container ``cpuset`` limits are respected; same-host units are assigned
    round-robin across eligible NUMA nodes.
    """
    if local_rank < 0:
        raise ValueError(f"local_rank must be non-negative, got {local_rank}")
    if local_world_size <= 0:
        raise ValueError(f"local_world_size must be positive, got {local_world_size}")

    cpu_pool = get_process_cpu_affinity() if allowed_cpus is None else frozenset(allowed_cpus)
    numa_map = discover_numa_cpus() if numa_cpus is None else dict(numa_cpus)

    eligible_numas = sorted(nid for nid, cpus in numa_map.items() if cpus & cpu_pool)
    if not eligible_numas:
        return LocalAffinityPlan(numa_node=None, cpu_set=cpu_pool)

    offset = _compute_run_offset(run_id, local_world_size, len(eligible_numas))
    target_numa = eligible_numas[(local_rank + offset) % len(eligible_numas)]
    target_cpus = numa_map[target_numa] & cpu_pool
    return LocalAffinityPlan(numa_node=target_numa, cpu_set=target_cpus)


def apply_numa_affinity(plan: LocalAffinityPlan) -> bool:
    """Bind the calling thread to ``plan.cpu_set`` on Linux; return True if applied.

    Running before worker and ZMQ threads start lets them inherit the mask, and Linux
    first-touch page allocation keeps memory on the local NUMA node while spilling if
    full. Non-Linux platforms and restricted containers (``OSError``) are skipped safely.
    """
    if sys.platform != "linux" or not plan.cpu_set or not hasattr(os, "sched_setaffinity"):
        return False
    try:
        os.sched_setaffinity(0, set(plan.cpu_set))
        return True
    except OSError as exc:
        logger.warning("Failed to apply NUMA CPU affinity (%d cores): %s", len(plan.cpu_set), exc)
        return False


def resolve_affinity_enabled(affinity_config: Mapping[str, Any] | None) -> bool:
    """Resolve whether StorageUnit NUMA affinity is enabled (defaults to ``False``)."""
    if not affinity_config:
        return False
    if not isinstance(affinity_config, Mapping):
        raise ValueError(f"Invalid affinity config: expected mapping or None, got {type(affinity_config).__name__}")
    raw = affinity_config.get("enabled", False)
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    text = str(raw).strip().lower()
    if text in {"true", "1", "yes", "on"}:
        return True
    if text in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"Invalid affinity.enabled value: {raw!r}; expected true or false")
