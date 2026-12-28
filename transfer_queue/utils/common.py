# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The TransferQueue Team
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

import logging
import os
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import psutil
import ray
import torch
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from transfer_queue.utils.affinity_utils import LocalAffinityPlan, get_process_cpu_affinity
from transfer_queue.utils.logging_utils import get_logger

logger = get_logger(__name__)

DEFAULT_TORCH_NUM_THREADS = torch.get_num_threads()
CPU_COUNT = psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True) or os.cpu_count() or 1
TQ_NUM_THREADS = int(os.environ.get("TQ_NUM_THREADS", 8))


def get_placement_group(num_ray_actors: int, num_cpus_per_actor: int = 1):
    """
    Create a placement group with SPREAD strategy for Ray actors.

    Args:
        num_ray_actors (int): Number of Ray actors to create.
        num_cpus_per_actor (int): Number of CPUs to allocate per actor.

    Returns:
        placement_group: The created placement group.
    """
    bundle = {"CPU": num_cpus_per_actor}
    placement_group = ray.util.placement_group([bundle for _ in range(num_ray_actors)], strategy="SPREAD")
    ray.get(placement_group.ready())
    return placement_group


def get_node_round_robin_scheduling_strategies(
    num_actors: int, required_node_resource: str | None = None
) -> list[NodeAffinitySchedulingStrategy]:
    """
    Compute one scheduling strategy per actor that round-robins actors across
    eligible alive Ray nodes, in order.

    Unlike a placement group with SPREAD (best-effort) or STRICT_SPREAD (fails when
    num_actors > num_nodes), this guarantees each node is assigned floor(num_actors /
    num_nodes) or ceil(num_actors / num_nodes) actors, regardless of how num_actors
    compares to the number of nodes.

    Args:
        num_actors (int): Number of Ray actors to schedule.
        required_node_resource (str | None): Optional Ray custom resource required on eligible nodes.

    Returns:
        list[NodeAffinitySchedulingStrategy]: One scheduling strategy per actor.
    """
    nodes = ray.nodes()
    alive_node_ids = sorted(
        node["NodeID"]
        for node in nodes
        if node.get("Alive", False)
        and (required_node_resource is None or node.get("Resources", {}).get(required_node_resource, 0) > 0)
    )
    if not alive_node_ids:
        if required_node_resource is not None:
            raise ValueError(
                f"No alive Ray nodes provide custom resource {required_node_resource!r}. "
                "Start eligible nodes with a positive resource capacity or unset "
                "backend.SimpleStorage.required_node_resource."
            )
        raise RuntimeError("No alive Ray nodes found. Is Ray initialized?")

    return [
        NodeAffinitySchedulingStrategy(node_id=alive_node_ids[i % len(alive_node_ids)], soft=False)
        for i in range(num_actors)
    ]


def set_pytorch_auto_parallel_threads(target_num_threads: int | None = None, info: str = "") -> int:
    """Configure PyTorch intra-op CPU parallelism once for the calling thread/process."""
    pytorch_current_num_threads = torch.get_num_threads()
    available_cores = CPU_COUNT
    pid = os.getpid()
    if target_num_threads is None:
        target_num_threads = 16 if available_cores >= 16 else available_cores
    elif target_num_threads > available_cores:
        logger.warning(
            f"target_num_threads {target_num_threads} should not exceed available "
            f"CPU cores {available_cores}. Setting to {available_cores}."
        )
        target_num_threads = available_cores

    torch.set_num_threads(target_num_threads)
    logger.debug(
        f"{info} (pid={pid}): torch.get_num_threads() is {pytorch_current_num_threads}, "
        f"setting to {target_num_threads}."
    )
    return target_num_threads


def configure_storage_worker_threads(plan: LocalAffinityPlan | None, info: str) -> None:
    """Limit PyTorch intra-op parallelism on the calling SimpleStorage worker."""
    # Repeated small merges can spend more time synchronizing a large thread team than copying.
    threads = min(int(os.environ.get("TQ_NUM_THREADS", 4)), len(get_process_cpu_affinity()))
    if plan is not None and plan.cpu_set:
        threads = min(threads, len(plan.cpu_set))
    set_pytorch_auto_parallel_threads(target_num_threads=max(1, threads), info=info)


@contextmanager
def limit_pytorch_auto_parallel_threads(target_num_threads: int | None = None, info: str = ""):
    """Prevent PyTorch from overdoing the automatic parallelism during tensor aggregation operations."""
    pid = os.getpid()
    set_pytorch_auto_parallel_threads(target_num_threads=target_num_threads, info=info)
    try:
        yield
    finally:
        # Restore the original number of threads
        torch.set_num_threads(DEFAULT_TORCH_NUM_THREADS)
        logger.debug(
            f"{info} (pid={pid}): torch.get_num_threads() is {torch.get_num_threads()}, "
            f"restoring to {DEFAULT_TORCH_NUM_THREADS}."
        )


def ray_namespace() -> str:
    """Ray namespace of the TransferQueue named actors.

    Defaults to ``transfer_queue``, shared by every job on the Ray cluster (see #115). Set
    ``TQ_RAY_NAMESPACE`` in every process of a job to keep concurrent jobs apart.
    """
    return os.environ.get("TQ_RAY_NAMESPACE") or "transfer_queue"


def get_env_bool(env_key: str, default: bool = False) -> bool:
    """Robustly get a boolean from an environment variable."""
    env_value = os.getenv(env_key)

    if env_value is None:
        return default

    env_value_lower = env_value.strip().lower()

    true_values = {"true", "1", "yes", "y", "on"}
    return env_value_lower in true_values


# Thresholds above which a single request earns a log line. Both sit far above the normal range
# of single-digit milliseconds, so tripping either one is itself the finding.
TQ_STORAGE_SLOW_REQUEST_SECONDS = float(os.environ.get("TQ_STORAGE_SLOW_REQUEST_SECONDS", 5.0))
TQ_STORAGE_LARGE_PAYLOAD_MB = float(os.environ.get("TQ_STORAGE_LARGE_PAYLOAD_MB", 256))


def log_heavy_operation(
    component_id: str,
    operation: str,
    elapsed: float,
    payload_bytes: int,
    detail: str | Callable[..., str],
    *detail_args: Any,
) -> None:
    """Warn about one slow or unusually large request; stay silent otherwise.

    Args:
        component_id: Storage manager or storage unit reporting the request.
        operation: Operation name, e.g. ``put`` or ``get``.
        elapsed: Wall time spent on the request, in seconds.
        payload_bytes: Serialized size of the payload on the wire.
        detail: Request description or a formatter called only when logging a warning.
        *detail_args: Arguments for the formatter, avoiding a closure per request.
    """
    payload_mb = payload_bytes / 2**20
    if elapsed < TQ_STORAGE_SLOW_REQUEST_SECONDS and payload_mb < TQ_STORAGE_LARGE_PAYLOAD_MB:
        return
    if not logger.isEnabledFor(logging.WARNING):
        return
    if callable(detail):
        detail = detail(*detail_args)
    logger.warning(
        f"[{component_id}]: heavy {operation} {detail} serialized_mb={payload_mb:.1f} elapsed={elapsed:.2f}s"
    )
