# Copyright 2025 Huawei Technologies Co., Ltd.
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

import copy
import operator
import os
import pickle
import time
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import groupby
from operator import itemgetter
from threading import Event, Thread
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import numpy as np
import ray
import torch
import zmq
from omegaconf import DictConfig
from torch import Tensor

from transfer_queue.metadata import (
    BatchMeta,
)
from transfer_queue.sampler import BaseSampler, SequentialSampler, resolve_sampler
from transfer_queue.utils import serial_utils
from transfer_queue.utils.enum_utils import Role
from transfer_queue.utils.logging_utils import get_logger
from transfer_queue.utils.perf_utils import IntervalPerfMonitor
from transfer_queue.utils.zmq_utils import (
    ZMQMessage,
    ZMQRequestType,
    ZMQServerInfo,
    create_zmq_socket,
    format_zmq_address,
    get_free_port,
    get_node_ip_address,
)

if TYPE_CHECKING:
    from transfer_queue.metrics import TQMetricsExporter

logger = get_logger(__name__)

TQ_CONTROLLER_ZMQ_MAX_SOCKETS = int(os.environ.get("TQ_CONTROLLER_ZMQ_MAX_SOCKETS", 4096))

# Holds payloads that keys of other partitions read through kv_link, e.g. a prompt video
# shared by its n responses. Its rows are balanced over storage units like any partition's.
PUBLIC_PARTITION = "__public__"


def _fields_ready_in_all(partition: "DataPartitionStatus", global_indexes: list[int]) -> list[str]:
    """Return the fields every one of ``global_indexes`` has produced, all fields for no rows."""
    col_mask = (partition.production_status[global_indexes, :].sum(dim=0) == len(global_indexes)).tolist()
    return [name for name, col in partition.field_name_mapping.items() if col < len(col_mask) and col_mask[col]]


# Sample pre-allocation for StreamingDataLoader compatibility.
# By pre-allocating sample indices (typically global_batch_size), consumers can accurately
# determine consumption status even before producers have generated the samples.


class PartitionIndexManager:
    """
    Manages the mapping relationship between partitions and global indexes,
    responsible for index allocation and reuse.
    """

    def __init__(self):
        # Records the set of global_indexes used by each partition
        self.partition_to_indexes = defaultdict(set)

        # Global index counter for allocating new indexes
        self.global_index_counter = 0
        # One reference for the row (including reservations) and one per outstanding storage clear.
        self._refs = np.zeros(0, dtype=np.uint16)

        # Track all active indexes
        self.allocated_indexes = set()

        # SimpleStorage stores global_idx on unit global_idx % num_storage_units, so picking the
        # index picks the unit. Reusable indexes are kept FIFO per unit.
        self.set_num_storage_units(1, [])

    @property
    def reusable_indexes(self) -> list[int]:
        """Every reusable index, unit by unit and FIFO within each unit."""
        return [idx for pool in self.reusable_by_unit for idx in pool]

    def set_num_storage_units(self, num_storage_units: int, reusable_indexes: list[int] | None = None) -> None:
        """Regroup the reusable indexes and per-partition unit loads for ``num_storage_units`` units."""
        reusable = self.reusable_indexes if reusable_indexes is None else reusable_indexes
        self.num_storage_units = num_storage_units
        self.reusable_by_unit: list[deque[int]] = [deque() for _ in range(num_storage_units)]
        for idx in reusable:
            self.reusable_by_unit[idx % num_storage_units].append(idx)
        # partition_id -> rows of the partition on each unit
        self.unit_loads: dict[str, list[int]] = {}
        for partition_id, indexes in self.partition_to_indexes.items():
            loads = self.unit_loads[partition_id] = [0] * num_storage_units
            for idx in indexes:
                loads[idx % num_storage_units] += 1

    def allocate_indexes(self, partition_id, count=1) -> list[int]:
        """
        Allocate global_indexes for the specified partition, each on the unit where the
        partition has the fewest rows, so every partition stays balanced across units.
        Prioritizes obtaining from reusable pool, allocates new indexes when insufficient.

        Args:
            partition_id: Partition ID
            count: Number of indexes needed

        Returns:
            list: List of allocated global_indexes
        """
        if count <= 0:
            raise ValueError(f"Number of indexes needed must be larger than 0, but got {count}")
        units = self.num_storage_units
        loads = self.unit_loads.setdefault(partition_id, [0] * units)
        indexes = []
        for _ in range(count):
            # Among the least-loaded units, prefer reusing an index, then the counter's next one.
            unit = min(
                range(units),
                key=lambda u: (loads[u], not self.reusable_by_unit[u], u != self.global_index_counter % units),
            )
            if self.reusable_by_unit[unit]:
                idx = self.reusable_by_unit[unit].popleft()
            else:
                # Indexes skipped to reach this unit wait in their own unit's pool.
                while self.global_index_counter % units != unit:
                    self.reusable_by_unit[self.global_index_counter % units].append(self.global_index_counter)
                    self.global_index_counter += 1
                idx = self.global_index_counter
                self.global_index_counter += 1
            loads[unit] += 1
            indexes.append(idx)

        if self.global_index_counter > self._refs.size:
            self._refs.resize(max(self.global_index_counter, self._refs.size * 2), refcheck=False)
        self._refs[indexes] = 1
        self.allocated_indexes.update(indexes)
        # Record partition-index relationship
        self.partition_to_indexes[partition_id].update(indexes)

        return indexes

    def retain(self, batches: dict[str, np.ndarray]) -> None:
        """Retain each unique marked index until this storage operation finishes."""
        for indexes in batches.values():
            if np.any(self._refs[indexes] == np.iinfo(np.uint16).max):
                raise OverflowError("Too many overlapping clears for one index")
        for indexes in batches.values():
            self._refs[indexes] += 1

    def release(self, indexes: np.ndarray) -> None:
        """Only the last release can put an index back in its unit's FIFO."""
        remaining = self._refs[indexes]
        if np.any(remaining == 0):
            raise RuntimeError("Releasing an index with no outstanding references")
        remaining -= 1
        self._refs[indexes] = remaining
        for idx in indexes[remaining == 0].tolist():
            self.reusable_by_unit[idx % self.num_storage_units].append(idx)

    def release_partition(self, partition_id) -> list[int]:
        """
        Drop the partition's ownership of its global indexes. In-flight clears still hold their references.

        Args:
            partition_id: Partition ID

        Returns:
            list: List of released global_indexes
        """
        indexes = list(self.partition_to_indexes.pop(partition_id, ()))
        self.unit_loads.pop(partition_id, None)
        self.allocated_indexes.difference_update(indexes)
        self.release(np.asarray(indexes, dtype=np.intp))
        return indexes

    def release_indexes(self, partition_id: str, indexes_to_release: list[int]):
        """
        Drop the ownership of specific indexes, deferring reuse until all clears finish.

        Args:
            partition_id: Partition ID
            indexes_to_release: List of specific indexes to release
        """
        if partition_id not in self.partition_to_indexes:
            return []

        partition_indexes = self.partition_to_indexes[partition_id]

        if not set(indexes_to_release).issubset(partition_indexes):
            raise ValueError("Some indexes to release do not belong to the specified partition.")

        partition_indexes.difference_update(indexes_to_release)
        loads = self.unit_loads[partition_id]
        for idx in indexes_to_release:
            loads[idx % self.num_storage_units] -= 1
        self.release(np.asarray(indexes_to_release, dtype=np.intp))
        self.allocated_indexes.difference_update(indexes_to_release)

        # If partition has no more indexes, remove it from the mapping
        if not partition_indexes:
            self.partition_to_indexes.pop(partition_id, None)
            self.unit_loads.pop(partition_id, None)

    def get_indexes_for_partition(self, partition_id) -> list[int]:
        """
        Get all global_indexes for the specified partition.

        Args:
            partition_id: Partition ID

        Returns:
            list: List of global_indexes for this partition
        """
        return list(self.partition_to_indexes.get(partition_id, set()).copy())


@dataclass
class FieldMeta:
    """Metadata for one field in a partition.

    Regular tensors share a shape; nested tensors keep shapes by global index.
    """

    global_indexes: set[int] = field(default_factory=set)
    dtype: Any | None = None
    shape: tuple | None = None
    is_nested: bool = False
    is_non_tensor: bool = False

    per_sample_shapes: dict[int, tuple | None] = field(default_factory=dict)  # {global_idx: shape}

    def update(self, incoming: dict[str, Any], incoming_global_indexes: list[int]) -> None:
        """Merge a schema, expanding the shared shape only when per-sample shapes are needed.

        Args:
            incoming: Field types and tuple shapes, with per-sample shapes keyed by global index.
            incoming_global_indexes: Samples written by this update.

        Raises:
            ValueError: If dtypes conflict or tensor shape information is missing.
        """
        new_dtype = incoming.get("dtype")
        if new_dtype is not None:
            if self.dtype is not None and self.dtype != new_dtype:
                raise ValueError(
                    f"dtype mismatch: existing={self.dtype}, incoming={new_dtype}. "
                    f"All batches for the same field must have the same dtype."
                )
            self.dtype = new_dtype

        shapes = None
        if incoming.get("is_nested"):
            shapes = incoming.get("per_sample_shapes")
            if shapes is None:
                raise ValueError("Receiving a nested field without 'per_sample_shapes'!")
        elif not incoming.get("is_non_tensor"):
            shape = incoming.get("shape")
            if shape is None:
                raise ValueError("Receiving a regular tensor without 'shape'!")
            if self.is_nested or (not self.is_non_tensor and self.shape != shape):
                shapes = dict.fromkeys(incoming_global_indexes, shape)

        if shapes is not None:
            if not self.is_nested:
                assert self.shape is not None
                for gi in self.global_indexes:
                    self.per_sample_shapes[gi] = self.shape
                self.is_nested = True
                self.shape = None
            self.per_sample_shapes.update(shapes)

        self.global_indexes.update(incoming_global_indexes)

    def remove_samples(self, indexes: list[int]) -> None:
        """Remove samples, resetting metadata when none remain."""
        self.global_indexes.difference_update(indexes)
        if not self.global_indexes:
            self.dtype = None
            self.shape = None
            self.is_nested = False
            self.is_non_tensor = False
            self.per_sample_shapes.clear()
            return
        if not self.per_sample_shapes:
            return
        for idx in indexes:
            self.per_sample_shapes.pop(idx, None)

        if not self.is_nested or self.is_non_tensor or len(self.per_sample_shapes) != len(self.global_indexes):
            return
        remaining_shapes = iter(self.per_sample_shapes.values())
        shape = next(remaining_shapes, None)
        if shape is not None and all(other == shape for other in remaining_shapes):
            self.is_nested = False
            self.shape = shape
            self.per_sample_shapes.clear()

    def to_batch_schema(self, batch_global_indexes: list[int]) -> dict[str, Any]:
        """Export as a BatchMeta.field_schema-compatible dict for generate_batch_meta."""
        schema = {
            "dtype": self.dtype,
            "shape": self.shape,
            "is_nested": self.is_nested,
            "is_non_tensor": self.is_non_tensor,
        }
        if self.is_nested and self.per_sample_shapes:
            schema["per_sample_shapes"] = [self.per_sample_shapes.get(gi) for gi in batch_global_indexes]

        return schema


@dataclass
class DataPartitionStatus:
    """
    Robust status information for a data partition with dynamic expansion support.

    This class tracks the production and consumption status of data within a specific
    partition (e.g., "train@global_batch_0", "inference@kv_cache_1") with full support
    for dynamic row and column expansion.
    """

    partition_id: str
    created_at: float = field(default_factory=time.time)
    # A clear issued before this partition existed can only target an earlier use of its name.
    created_after_clear_id: int = field(default=0, kw_only=True)

    # Production status tensor - dynamically expandable
    # Values: 0 = not produced, 1 = ready for consumption
    TQ_PRE_ALLOC_SAMPLE_NUM = int(os.environ.get("TQ_PRE_ALLOC_SAMPLE_NUM", 1))

    production_status: Tensor = field(
        default_factory=lambda: torch.zeros(DataPartitionStatus.TQ_PRE_ALLOC_SAMPLE_NUM, 1, dtype=torch.int8)
    )

    # Consumption status per task - task_name -> consumption_tensor
    # Each tensor tracks which samples have been consumed by that task
    consumption_status: dict[str, Tensor] = field(default_factory=dict)

    # Global indexes
    global_indexes: set[int] = field(
        default_factory=set
    )  # set of global indexes that have been added to this partition

    pre_allocated_global_indexes: set[int] = field(
        default_factory=set
    )  # set of global indexes that pre-allocated, but not active in this partition

    # Metadata
    field_name_mapping: dict[str, int] = field(default_factory=dict)  # field_name -> column_index
    # O(F) columnar field metadata: field_name -> FieldMeta
    field_metadata: dict[str, FieldMeta] = field(default_factory=dict)
    field_custom_backend_meta: dict[int, dict[str, Any]] = field(
        default_factory=dict
    )  # global_idx -> {field: custom_backend_meta}
    # User-defined metadata that may not apply to field level
    custom_meta: dict[int, dict[str, Any]] = field(default_factory=dict)  # global_idx -> {}

    # User-defined Keys
    keys_mapping: dict[str, int] = field(default_factory=dict)  # key -> global_idx
    revert_keys_mapping: dict[int, str] = field(default_factory=dict)  # global_idx -> key

    # Linked fields hold no payload of their own and read a PUBLIC_PARTITION row's instead
    links: dict[int, dict[str, int]] = field(default_factory=dict)  # global_idx -> {field: public global_idx}
    linked_by: dict[int, set[int]] = field(default_factory=dict)  # public global_idx -> global_idxs linking to it
    # Public rows some key has linked to; kv_clear_unlinked_public frees only these, so a
    # payload put but not linked yet is safe from it.
    ever_linked: set[int] = field(default_factory=set)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Controller checkpoints pickle partitions; ones saved before kv_link have no links.
        self.__dict__.update({"links": {}, "linked_by": {}, "ever_linked": set(), **state})

    # Dynamic configuration - these are computed from the current state
    @property
    def total_samples_num(self) -> int:
        """Current number of samples in the partition."""
        return len(self.global_indexes)

    @property
    def total_fields_num(self) -> int:
        """Current number of fields (columns) in the partition."""
        return len(self.field_name_mapping)

    @property
    def allocated_fields_num(self) -> int:
        """Current number of allocated columns in the tensor."""
        return self.production_status.shape[1]

    @property
    def allocated_samples_num(self) -> int:
        """Current number of allocated rows in the tensor."""
        return self.production_status.shape[0]

    # ==================== Index Pre-Allocation Methods ====================
    def register_pre_allocated_indexes(self, allocated_indexes: list[int]):
        """
        Register pre-allocated sample indexes to this partition.

        These indexes are reserved before actual data production, allowing consumers
        to see the expected total sample count via get_consumption_status even when
        producers haven't generated all samples yet.

        Args:
            allocated_indexes: List of global indexes to pre-allocate
        """

        if len(allocated_indexes) < 1:
            logger.info("Trying to pre-allocate global_indexes with empty list!")
            return

        self.pre_allocated_global_indexes.update(allocated_indexes)

        # Expand the state matrices
        max_sample_idx = max(allocated_indexes)
        required_samples = max_sample_idx + 1

        self.ensure_samples_capacity(required_samples)

        logger.debug(f"Pre-allocated indexes in {self.partition_id}: {allocated_indexes}")

    def activate_pre_allocated_indexes(self, sample_num: int) -> list[int]:
        """
        Activate and retrieve pre-allocated indexes for use in data insertion.

        This method consumes pre-allocated indexes and marks them as active in global_indexes.
        If pre-allocated indexes are insufficient, returns all available ones.

        Args:
            sample_num: Number of indexes needed

        Returns:
            List of retrieved global indexes
        """
        available_indexes = len(self.pre_allocated_global_indexes)

        if available_indexes < sample_num:
            global_index_to_allocate = list(self.pre_allocated_global_indexes)
            logger.debug(
                f"Not enough pre-allocated indexes in partition {self.partition_id}. "
                f"Returning {available_indexes} of {sample_num} requested."
            )
        else:
            global_index_to_allocate = list(sorted(self.pre_allocated_global_indexes))[:sample_num]

        self.global_indexes.update(global_index_to_allocate)
        self.pre_allocated_global_indexes.difference_update(set(global_index_to_allocate))

        return global_index_to_allocate

    # ==================== Dynamic Expansion Methods ====================
    def ensure_samples_capacity(self, required_samples: int) -> None:
        """
        Ensure the production status tensor has enough rows for the required samples.

        Args:
            required_samples: Minimum number of samples needed
        """

        current_sample_space = self.allocated_samples_num
        if required_samples > current_sample_space:
            # Leave room for incremental inserts so they do not copy every status tensor on each append.
            new_samples = max(required_samples, 2 * max(current_sample_space, 1))
            new_fields = self.production_status.shape[1]

            expanded_tensor = torch.zeros(new_samples, new_fields, dtype=torch.int8)
            expanded_tensor[:current_sample_space, :] = self.production_status
            self.production_status = expanded_tensor

            # Update consumption tensors for all tasks
            for task_name, consumption_tensor in self.consumption_status.items():
                expanded_consumption = torch.zeros(new_samples, dtype=torch.int8)
                expanded_consumption[:current_sample_space] = consumption_tensor
                self.consumption_status[task_name] = expanded_consumption

            logger.debug(f"Expanded partition {self.partition_id} from {current_sample_space} to {new_samples} samples")

    def ensure_fields_capacity(self, required_fields: int) -> None:
        """
        Ensure the production status tensor has enough columns for the required fields.

        Args:
            required_fields: Minimum number of fields needed
        """

        current_fields = self.production_status.shape[1]
        if required_fields > current_fields:
            # Expand columns
            expansion_needed = required_fields - current_fields
            new_fields = current_fields + expansion_needed
            new_samples = self.production_status.shape[0]

            expanded_tensor = torch.zeros(new_samples, new_fields, dtype=torch.int8)
            expanded_tensor[:, :current_fields] = self.production_status
            self.production_status = expanded_tensor

            logger.debug(f"Expanded partition {self.partition_id} from {current_fields} to {new_fields} fields")

    # ==================== Production Status Interface ====================
    def update_production_status(
        self,
        global_indexes: list[int],
        field_schema: dict[str, dict[str, Any]],
        custom_backend_meta: dict[int, dict[str, Any]] | None = None,
        ready: bool = True,
    ) -> bool:
        """
        Update production status for specific samples and fields.
        Handles dynamic expansion of both samples and fields.

        Args:
            global_indexes: List of sample indices to update
            field_schema: Columnar field schema {field_name: {dtype, shape, is_nested, ...}}
            custom_backend_meta: Optional per-sample per-field
                custom metadata provided by storage backend
            ready: Whether consumers may see these cells. False records the stored
                value (field metadata) but hides it until a finalizing kv_update.

        Returns:
            True if update was successful, False on error

        Raises:
            ValueError: If a field's dtype conflicts with the partition's; metadata and readiness are unchanged.
        """
        # A dtype conflict must leave controller metadata and readiness unchanged.
        # Payloads are already stored, so this check cannot roll back the write.
        for name, incoming in field_schema.items():
            existing = self.field_metadata.get(name)
            dtype = incoming.get("dtype")
            if existing is not None and None not in (existing.dtype, dtype) and existing.dtype != dtype:
                raise ValueError(f"Field {name!r} dtype mismatch: {existing.dtype} != {dtype}")

        try:
            # Derive field_names from field_schema to guarantee consistency
            field_names = list(field_schema.keys())

            # Determine required capacity
            max_sample_idx = max(global_indexes) if global_indexes else -1
            required_samples = max_sample_idx + 1

            # Ensure we have enough rows
            self.ensure_samples_capacity(required_samples)

            # Register new fields if needed
            new_fields = [f for f in field_names if f not in self.field_name_mapping]
            if new_fields:
                # Add new fields to mapping
                for f in new_fields:
                    self.field_name_mapping[f] = len(self.field_name_mapping)

                required_fields = len(self.field_name_mapping)
                self.ensure_fields_capacity(required_fields)

            # Update production status
            if self.production_status is not None and global_indexes and field_names:
                field_indices = [self.field_name_mapping.get(f) for f in field_names]
                self.production_status[torch.tensor(global_indexes)[:, None], torch.tensor(field_indices)] = int(ready)

            # Update field metadata
            self._update_field_metadata(global_indexes, field_schema, custom_backend_meta)

            # Save these global_indexes and promote any pre-allocated slots now holding data.
            self.global_indexes.update(global_indexes)
            if self.pre_allocated_global_indexes:
                self.pre_allocated_global_indexes.difference_update(global_indexes)

            # A written value replaces the link it lands on; KV puts refuse linked fields up front.
            self._drop_links(global_indexes, field_names)

            return True

        except Exception as e:
            logger.error(f"Error updating production status for partition {self.partition_id}: {e}")
            return False

    def validate_field_schema(self, field_schema: dict[str, dict[str, Any]]) -> None:
        """Reject incompatible field types without changing metadata or readiness."""
        for name, incoming in field_schema.items():
            existing = self.field_metadata.get(name)
            if existing is None:
                continue
            if bool(existing.is_non_tensor) != bool(incoming.get("is_non_tensor", False)):
                raise ValueError(f"Field {name!r} tensor/non-tensor type mismatch")
            dtype = incoming.get("dtype")
            if dtype is not None and existing.dtype is not None and dtype != existing.dtype:
                raise ValueError(f"Field {name!r} dtype mismatch: {existing.dtype} != {dtype}")

    def validate_link_schema(self, field_schema: dict[str, dict[str, Any]]) -> None:
        """Reject only what linking would fail on: two tensor schemas of different dtypes.

        A link merges like a put does, so a non-tensor schema on either side makes the field non-tensor.
        """
        for name, incoming in field_schema.items():
            existing = self.field_metadata.get(name)
            if existing is None or existing.is_non_tensor or incoming.get("is_non_tensor", False):
                continue
            dtype = incoming.get("dtype")
            if dtype is not None and existing.dtype is not None and dtype != existing.dtype:
                raise ValueError(f"Field {name!r} dtype mismatch: {existing.dtype} != {dtype}")

    def _update_field_metadata(
        self,
        global_indexes: list[int],
        field_schema: dict[str, dict[str, Any]],
        custom_backend_meta: dict[int, dict[str, Any]] | None = None,
    ):
        """Update field metadata from columnar field_schema."""
        if not global_indexes:
            return

        for field_name, meta in field_schema.items():
            if field_name not in self.field_metadata:
                self.field_metadata[field_name] = FieldMeta(
                    global_indexes=set(global_indexes),
                    dtype=meta.get("dtype"),
                    shape=meta.get("shape"),
                    is_nested=meta.get("is_nested", False),
                    is_non_tensor=meta.get("is_non_tensor", False),
                    per_sample_shapes=meta.get("per_sample_shapes", {}),
                )
            else:
                self.field_metadata[field_name].update(meta, global_indexes)

        # custom_backend_meta remains row-oriented storage
        if custom_backend_meta:
            for global_idx, per_field_meta in custom_backend_meta.items():
                if global_idx not in self.field_custom_backend_meta:
                    self.field_custom_backend_meta[global_idx] = {}
                self.field_custom_backend_meta[global_idx].update(per_field_meta)

    def _get_consumption_tensor(self, task_name: str) -> Tensor:
        """Return a task's consumption tensor, creating it at the current sample capacity."""
        status = self.consumption_status.get(task_name)
        if status is None:
            status = torch.zeros(self.allocated_samples_num, dtype=torch.int8)
            self.consumption_status[task_name] = status
        return status

    def mark_consumed(self, task_name: str, global_indexes: list[int]):
        """
        Mark specific samples as consumed by a task.

        Args:
            task_name: Name of the consumer task
            global_indexes: List of sample indices to mark as consumed

        """
        try:
            consumption_status = self._get_consumption_tensor(task_name)

            if consumption_status.numel() > 0 and global_indexes:
                consumption_status[global_indexes] = 1
        except Exception as e:
            logger.error(
                f"Error marking samples consumed for partition {self.partition_id}, task {task_name}: {e}. "
                f"Target global_indexes {global_indexes}, but current consumption_status has "
                f"shape {consumption_status.shape}"
            )

    # ==================== Consumption Status Interface ====================
    def get_consumption_status(self, task_name: str, mask: bool = False) -> tuple[Tensor, Tensor]:
        """
        Get or create consumption status for a specific task.
        Handles dynamic expansion when new samples are added.

        Args:
            task_name: Name of the consumer task
            mask: Whether to return only the status for current partition samples

        Returns:
            Tuple of:
            - Partition global index tensor
            - Consumption status tensor for the specified task. 1 for consumed, 0 for not consumed.
        """

        consumption_status = self._get_consumption_tensor(task_name)

        # Get consumption status for requested task
        partition_global_index = torch.tensor(
            sorted(self.global_indexes | self.pre_allocated_global_indexes), dtype=torch.long
        )

        if mask:
            if partition_global_index.numel() == 0:
                empty_status = consumption_status.new_zeros(0)
                return partition_global_index, empty_status
            self.ensure_samples_capacity(int(partition_global_index[-1]) + 1)
            consumption_status = self.consumption_status[task_name][partition_global_index]
        return partition_global_index, consumption_status

    def reset_consumption(self, task_name: str | None = None):
        """
        Reset consumption status for a specific task or all tasks.

        This allows the same data to be re-consumed without clearing the actual data.
        Useful for debugging scenarios where the same rollout data needs to be
        trained multiple times.
        Args:
            task_name: Name of the task to reset consumption for.
                      If None, resets consumption status for all tasks.
        """
        if task_name is not None:
            # Reset specific task
            if task_name in self.consumption_status:
                self.consumption_status[task_name].zero_()
                logger.debug(f"Reset consumption status for task '{task_name}' in partition {self.partition_id}")
        else:
            # Reset all tasks
            for name, status_tensor in self.consumption_status.items():
                status_tensor.zero_()
            logger.debug(f"Reset consumption status for all tasks in partition {self.partition_id}")

    # ==================== Production Status Interface ====================
    def get_production_status_for_fields(
        self, field_names: list[str], mask: bool = False
    ) -> tuple[Tensor | None, Tensor | None]:
        """
        Check if all samples for specified fields are fully produced and ready.

        Args:
            field_names: List of field names to check production status for
            mask: Whether to return only the status for current partition samples

        Returns:
            Tuple of:
            - Partition global index tensor
            - Production status tensor for the specified task. 1 for ready, 0 for not ready.
        """
        if field_names is None or len(field_names) == 0:
            return None, None

        # Check if all requested fields are registered
        for field_name in field_names:
            if field_name not in self.field_name_mapping:
                return None, None

        # Status columns follow registration order, even when requested fields
        # are reordered or repeated.
        field_indices = sorted({self.field_name_mapping[field] for field in field_names})

        partition_global_index = torch.tensor(
            sorted(self.global_indexes | self.pre_allocated_global_indexes), dtype=torch.long
        )

        if mask:
            production_status = self.production_status[partition_global_index[:, None], field_indices]
        else:
            production_status = self.production_status[:, field_indices]

        return partition_global_index, production_status

    # ==================== Data Scanning and Query Methods ====================
    def scan_data_status(self, field_names: list[str], task_name: str) -> list[int]:
        """
        Scan data status to find samples ready for consumption.
        This replaces the original _scan_data_status functionality.

        Args:
            field_names: List of required field names
            task_name: Name of the consumer task

        Returns:
            List of sample indices that are ready for consumption
        """

        # Check if all requested fields are registered
        for field_name in field_names:
            if field_name not in self.field_name_mapping:
                return []

        consumption_status = self._get_consumption_tensor(task_name)

        if not self.global_indexes:
            return []

        # Scan active rows in index order so spare capacity never enters filtering or empty-field fetches.
        active = torch.tensor(sorted(self.global_indexes), dtype=torch.long)
        unconsumed = active[consumption_status[active] == 0]
        if not field_names or unconsumed.numel() == 0:
            return unconsumed.tolist()

        field_indices = [self.field_name_mapping[field] for field in field_names]
        relevant_status = self.production_status[unconsumed[:, None], field_indices]
        all_fields_ready = torch.all(relevant_status, dim=1)
        return unconsumed[all_fields_ready].tolist()

    # ==================== Metadata Methods ====================
    def get_field_schema(
        self, field_names: list[str], batch_global_indexes: list[int] | None = None
    ) -> dict[str, dict[str, Any]]:
        """Return field_schema from the FieldMeta store."""
        gi = batch_global_indexes or []
        return {f: self.field_metadata[f].to_batch_schema(gi) for f in field_names if f in self.field_metadata}

    def get_field_custom_backend_meta(
        self, global_indexes: list[int], field_names: list[str]
    ) -> dict[int, dict[str, Any]]:
        """
        Get custom_backend_meta for multiple samples and fields.

        This method retrieves backend-specific metadata stored at per-sample per-field level.
        The returned dictionary maps global_index to a dictionary of field_name to metadata.

        Args:
            global_indexes: List of global sample indices to retrieve metadata for
            field_names: List of field names to filter by. Only metadata for these
                        fields will be included in the result.

        Returns:
            Dictionary mapping global_index to field-name-to-metadata mapping.
            Only includes indices that have custom_backend_meta set.

        Example:
            >>> partition.get_field_custom_backend_meta([0, 1], ["field_a", "field_b"])
            {0: {'field_a': {'meta1': 'xxx'}, 'field_b': {'meta1': 'xxx'}}, 1: {...}}
        """

        wanted = set(field_names)
        return {
            idx: {f: v for f, v in self.field_custom_backend_meta[idx].items() if f in wanted}
            for idx in global_indexes
            if idx in self.field_custom_backend_meta
        }

    def get_custom_meta(self, global_indexes: list[int]) -> dict[int, dict]:
        """
        Get custom_meta for multiple samples.

        This method retrieves user-defined per-sample metadata.

        Args:
            global_indexes: List of global sample indices to retrieve metadata for

        Returns:
            Dictionary mapping global_index to custom metadata dict.
            Only includes indices that have custom_meta set.

        Example:
            >>> partition.get_custom_meta([0, 2])
            {0: {'score': 0.9}, 2: {'label': 'positive'}}
        """
        return {idx: self.custom_meta[idx] for idx in global_indexes if idx in self.custom_meta}

    def set_custom_meta(self, custom_meta: dict[int, dict]) -> None:
        """
        Set custom_meta for multiple samples.

        This method sets or updates user-defined per-sample metadata.

        Args:
            custom_meta: Dictionary mapping global_index to custom metadata dict.
                        Existing entries will be overwritten.
        """

        self.custom_meta.update(custom_meta)

    # ==================== Statistics and Monitoring ====================
    def get_statistics(self) -> dict[str, Any]:
        """Get detailed statistics for this partition."""
        stats = {
            "partition_id": self.partition_id,
            "created_at": self.created_at,
            "total_samples_num": self.total_samples_num,
            "total_fields_num": self.total_fields_num,
            "allocated_samples_num": self.allocated_samples_num,
            "allocated_fields_num": self.allocated_fields_num,
            "registered_tasks": list(self.consumption_status.keys()),
        }

        if self.production_status is not None:
            produced_samples = torch.any(self.production_status == 1, dim=1).sum().item()
            stats["produced_samples"] = produced_samples
            stats["production_progress"] = (
                produced_samples / self.total_samples_num if self.total_samples_num > 0 else 0
            )

            # Field-wise production statistics
            field_stats = {}
            for field_name, field_idx in self.field_name_mapping.items():
                field_produced = (self.production_status[:, field_idx] == 1).sum().item()
                field_stats[field_name] = {
                    "produced_samples": field_produced,
                    "production_progress": (
                        field_produced / self.total_samples_num if self.total_samples_num > 0 else 0
                    ),
                }
            stats["field_statistics"] = field_stats

        # Consumption statistics per task
        consumption_stats = {}
        for task_name, consumption_tensor in self.consumption_status.items():
            consumed_samples = (consumption_tensor == 1).sum().item()
            consumption_stats[task_name] = {
                "consumed_samples": consumed_samples,
                "consumption_progress": (
                    consumed_samples / self.total_samples_num if self.total_samples_num > 0 else 0
                ),
            }
        stats["consumption_statistics"] = consumption_stats

        return stats

    # ==================== Serialization ====================
    def to_snapshot(self):
        """
        Get a snapshot of partition status information.

        Returns:
            DataPartitionStatus object
        """

        cls = self.__class__
        snapshot = cls.__new__(cls)

        for name, value in self.__dict__.items():
            if isinstance(value, Tensor):
                new_val = value.clone().detach()
            else:
                new_val = copy.deepcopy(value)

            setattr(snapshot, name, new_val)
        return snapshot

    def clear_data(self, indexes_to_release: list[int], clear_consumption: bool = True):
        """Clear all production and optionally consumption data for given global_indexes."""
        try:
            if self.production_status is not None:
                self.production_status[indexes_to_release, :] = 0

            if clear_consumption:
                for consumption_tensor in self.consumption_status.values():
                    consumption_tensor[indexes_to_release] = 0

            self.global_indexes.difference_update(indexes_to_release)

            if not self.global_indexes:
                self.field_metadata.clear()
            else:
                empty_fields = []
                for field_name, field_meta in self.field_metadata.items():
                    field_meta.remove_samples(indexes_to_release)
                    if not field_meta.global_indexes:
                        empty_fields.append(field_name)
                for field_name in empty_fields:
                    self.field_metadata.pop(field_name)
            self._drop_links(indexes_to_release)
            self.ever_linked.difference_update(indexes_to_release)
            for idx in indexes_to_release:
                self.field_custom_backend_meta.pop(idx, None)
                self.custom_meta.pop(idx, None)

                if idx in self.revert_keys_mapping:
                    self.keys_mapping.pop(self.revert_keys_mapping[idx], None)
                    self.revert_keys_mapping.pop(idx, None)

        except Exception as e:
            logger.error(
                f"Error clearing data for partition {self.partition_id}: {e}. "
                f"Attempted to clear global_indexes: {indexes_to_release}"
            )

    def clear_fields(self, global_indexes: list[int], field_names: list[str]):
        """Mark fields as never written for these samples; keys, tags, consumption and indexes stay."""
        for field_name in field_names:
            col = self.field_name_mapping.get(field_name)
            if col is not None:
                self.production_status[global_indexes, col] = 0
            field_meta = self.field_metadata.get(field_name)
            if field_meta is not None:
                field_meta.remove_samples(global_indexes)
                if not field_meta.global_indexes:
                    self.field_metadata.pop(field_name)
        for idx in global_indexes:
            backend_meta = self.field_custom_backend_meta.get(idx, {})
            for field_name in field_names:
                backend_meta.pop(field_name, None)
        self._drop_links(global_indexes, field_names)

    # ==================== Field Links ====================
    def link_fields(
        self,
        global_indexes: list[int],
        public: "DataPartitionStatus",
        source: int,
        field_names: list[str],
        ready: bool = True,
    ) -> None:
        """Mark ``field_names`` of these rows as read from row ``source`` of the public partition.

        The rows take the source row's dtype and shape, and ``ready`` as their readiness.
        """
        schema = {}
        for name in field_names:
            meta = public.field_metadata[name]
            shape = meta.per_sample_shapes.get(source) if meta.is_nested else meta.shape
            schema[name] = {
                "dtype": meta.dtype,
                "shape": shape,
                "is_nested": False,
                "is_non_tensor": meta.is_non_tensor,
            }
        # Before recording links: update_production_status drops links on the cells it marks.
        if not self.update_production_status(global_indexes, schema, ready=ready):
            raise RuntimeError(f"failed to link fields {field_names} in partition {self.partition_id}")
        for idx in global_indexes:
            row_links = self.links.setdefault(idx, {})
            for name in field_names:
                row_links[name] = source
        self.linked_by.setdefault(source, set()).update(global_indexes)

    def linked_sources(self, sources: list[int], field_names: list[str] | None = None) -> set[int]:
        """The public rows among ``sources`` that rows here link ``field_names`` (all if None) to."""
        return {
            source
            for source in sources
            for idx in self.linked_by.get(source, ())
            if field_names is None or any(self.links[idx].get(name) == source for name in field_names)
        }

    def _drop_links(self, global_indexes: list[int], field_names: list[str] | None = None) -> None:
        """Drop the links of these rows on ``field_names`` (all fields if None)."""
        for idx in global_indexes:
            row_links = self.links.get(idx)
            if row_links is None:
                continue
            for name in list(row_links) if field_names is None else field_names:
                source = row_links.pop(name, None)
                if source is not None and source not in row_links.values():
                    self.linked_by[source].discard(idx)
                    if not self.linked_by[source]:
                        del self.linked_by[source]
            if not row_links:
                del self.links[idx]

    def kv_retrieve_indexes(self, keys: list[str]) -> list[int | None]:
        """Translate the user-specified keys to global_indexes"""
        global_indexes = [self.keys_mapping.get(k, None) for k in keys]
        return global_indexes

    def kv_retrieve_keys(self, global_indexes: list[int]) -> list[str | None]:
        """Translate the global_indexes to keys"""
        keys = [self.revert_keys_mapping.get(idx, None) for idx in global_indexes]
        return keys


class PartitionMetaView:
    """Read-only view of partition metadata passed as ``partition=`` to ``BaseSampler.sample``."""

    __slots__ = ("_partition_id", "_partition")

    def __init__(self, partition_id: str, partition: DataPartitionStatus | None) -> None:
        """Initialize a read-only metadata view over ``partition``.

        Args:
            partition_id: Identifier of the queried partition.
            partition: Backing ``DataPartitionStatus`` instance, or ``None`` if absent.
        """
        self._partition_id = partition_id
        self._partition = partition

    @property
    def partition_id(self) -> str:
        """Return the partition identifier."""
        return self._partition_id

    def get_custom_meta(self, global_indexes: list[int] | None = None) -> dict[int, dict[str, Any]]:
        """Return per-sample custom metadata tags for ``global_indexes`` (or all active rows if ``None``).

        Note:
            Per-sample tag dictionaries are shallow-copied to avoid ``deepcopy`` overhead on
            the sampling hot path. Treat returned dictionaries and any nested containers
            (``list``, ``dict``, etc.) as read-only; do not mutate them in place.

        Args:
            global_indexes: Optional sample indices to query; defaults to all active rows.

        Returns:
            Mapping from ``global_index`` to its custom metadata dictionary.
        """
        if self._partition is None or not self._partition.custom_meta:
            return {}
        active = self._partition.global_indexes
        targets = sorted(active) if global_indexes is None else global_indexes
        return {
            idx: self._partition.custom_meta[idx].copy()
            for idx in targets
            if idx in active and idx in self._partition.custom_meta
        }

    def get_keys(self, global_indexes: list[int] | None = None) -> dict[int, str]:
        """Return KV key names for ``global_indexes`` (or all active keyed rows if ``None``).

        Args:
            global_indexes: Optional sample indices to query; defaults to all active rows.

        Returns:
            Mapping from ``global_index`` to its registered KV key string.
        """
        if self._partition is None or not self._partition.revert_keys_mapping:
            return {}
        active = self._partition.global_indexes
        targets = sorted(active) if global_indexes is None else global_indexes
        return {
            idx: self._partition.revert_keys_mapping[idx]
            for idx in targets
            if idx in active and idx in self._partition.revert_keys_mapping
        }

    def get_field_names(self) -> list[str]:
        """Return registered field names in the partition.

        Returns:
            List of registered field names in registration order.
        """
        if self._partition is None:
            return []
        return list(self._partition.field_name_mapping.keys())

    def get_field_schema(
        self,
        field_names: list[str],
        batch_global_indexes: list[int] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Return field schema summaries for ``field_names``.

        Args:
            field_names: Field names to query.
            batch_global_indexes: Optional sample indices used to project nested ``per_sample_shapes``.

        Returns:
            Mapping from field name to its schema dictionary.
        """
        if self._partition is None:
            return {}
        return self._partition.get_field_schema(field_names, batch_global_indexes)

    def __repr__(self) -> str:
        """Return debug representation matching the Rust ``PartitionMetaView``."""
        return f"PartitionMetaView(partition_id={self._partition_id!r})"


@dataclass
class _PendingClear:
    # Capture exactly what storage was asked to delete. Another clear can remove the rows first.
    indexes: dict[str, np.ndarray]
    partition_id: str | None = None
    fields_only: bool = False


@ray.remote(num_cpus=1)
class TransferQueueController:
    """
    TransferQueue Controller with partition-based data management.

    This refactored controller manages data through dynamic partitions instead of
    fixed global batches. Each partition represents a logical data container
    (e.g., "train@global_batch_0", "inference@kv_cache_1") that can be created
    on-demand and managed independently.

    Key improvements:
    - Dynamic partition creation on-demand
    - No dependency on training-specific parameters (global_batch_size, etc.)
    - Support for diverse use cases (KV cache migration, model resharding, etc.)
    - Flexible data organization through partition-based addressing
    """

    def __init__(
        self,
        sampler: BaseSampler | type[BaseSampler] | str | None = SequentialSampler,
    ) -> None:
        """Initialize the TransferQueue Controller.

        Args:
            sampler: Sampler instance, subclass, built-in name, or ``None`` (defaults to ``SequentialSampler``).
        """
        self.sampler = resolve_sampler(sampler)

        self.controller_id = f"TQ_CONTROLLER_{uuid4().hex[:8]}"
        self.tq_config = None  # global config for TransferQueue system

        # Initialize ZMQ sockets for communication
        self._init_zmq_socket()

        # Partition management
        self.partitions: dict[str, DataPartitionStatus] = {}  # partition_id -> DataPartitionStatus

        # Partition-GlobalIndex management
        self.index_manager = PartitionIndexManager()  # partition_id -> global_indexes
        self._next_clear_id = 0
        self._pending_clears: dict[int, _PendingClear] = {}

        # Connected storage managers tracking
        self._connected_storage_managers: set[str] = set()

        # Prometheus metrics exporter (lazy-initialized when enabled)
        self._metrics: TQMetricsExporter | None = None
        self._metrics_endpoint: str = ""
        self._shutdown_event = Event()

        # Start background processing threads
        self._start_process_handshake()
        self._start_process_request()

        logger.info(f"TransferQueue Controller {self.controller_id} initialized")

    # ==================== Partition Management API ====================
    def create_partition(self, partition_id: str) -> bool:
        """
        Create a new data partition with pre-allocated sample indexes.

        Partitions dynamically expand as needed. Additionally, TQ_PRE_ALLOC_SAMPLE_NUM
        indexes are pre-allocated to allow consumers to determine consumption status
        before all samples are produced.

        Args:
            partition_id: Unique identifier for the partition (e.g., "train@global_batch_0")

        Returns:
            True if partition was created successfully, False if it already exists
        """
        TQ_PRE_ALLOC_SAMPLE_NUM = int(os.environ.get("TQ_PRE_ALLOC_SAMPLE_NUM", 1))

        if partition_id in self.partitions:
            logger.warning(f"Partition {partition_id} already exists")
            return False

        self.partitions[partition_id] = DataPartitionStatus(
            partition_id=partition_id, created_after_clear_id=self._next_clear_id
        )

        # Pre-allocate global indexes for consumer consumption tracking
        global_indexes = self.index_manager.allocate_indexes(partition_id, count=TQ_PRE_ALLOC_SAMPLE_NUM)
        self.partitions[partition_id].register_pre_allocated_indexes(global_indexes)

        logger.info(f"Created partition {partition_id} with {TQ_PRE_ALLOC_SAMPLE_NUM} pre-allocated indexes")
        return True

    def _get_partition(self, partition_id: str) -> DataPartitionStatus | None:
        """
        Get partition status information.

        Args:
            partition_id: ID of the partition to retrieve

        Returns:
            DataPartitionStatus object if partition exists, None otherwise
        """
        return self.partitions.get(partition_id)

    def get_partition_snapshot(self, partition_id: str) -> DataPartitionStatus | None:
        """
        Get a copy of partition status information.

        Args:
            partition_id: ID of the partition to retrieve

        Returns:
            DataPartitionStatus object if partition exists, None otherwise
        """

        partition = self._get_partition(partition_id)

        if partition is None:
            return None

        return partition.to_snapshot()

    def list_partitions(self) -> list[str]:
        """
        List all available partition IDs.

        Returns:
            List of partition IDs
        """
        return list(self.partitions.keys())

    # ==================== Partition Index Management API ====================
    def _allocate_partition_indexes(self, partition: DataPartitionStatus, count: int) -> list[int]:
        """Allocate active indexes and size their status tensors, using reserved indexes first."""
        indexes = partition.activate_pre_allocated_indexes(count)
        if len(indexes) < count:
            indexes.extend(self.index_manager.allocate_indexes(partition.partition_id, count - len(indexes)))

        partition.global_indexes.update(indexes)
        if indexes:
            partition.ensure_samples_capacity(max(indexes) + 1)
        return indexes

    def get_partition_index_range(self, partition_id: str) -> list[int]:
        """
        Get all indexes for a specific partition.

        Args:
            partition_id: Partition identifier

        Returns:
            List of indexes allocated to the partition
        """
        # Note: This includes the pre-allocated global_indexes for the partition.
        # i.e., partition.global_indexes + partition.pre_allocated_global_indexes
        return self.index_manager.get_indexes_for_partition(partition_id)

    # ==================== Data Production API ====================
    def update_production_status(
        self,
        partition_id: str,
        global_indexes: list[int],
        field_schema: dict[str, dict[str, Any]],
        custom_backend_meta: dict[int, dict[str, Any]] | None = None,
        ready: bool = True,
    ) -> bool:
        """
        Update production status for specific samples and fields in a partition.
        Delegates to the partition's own update_production_status method.

        Args:
            partition_id: ID of the partition
            global_indexes: List of sample indices to update
            field_schema: Columnar field schema {field_name: {dtype, shape, is_nested, ...}}
            custom_backend_meta: Optional custom backend metadata
            ready: False keeps the written cells hidden from consumers (unfinalized kv_update)

        Returns:
            True if update was successful, False otherwise

        Raises:
            ValueError: If a field's dtype conflicts with the partition's; metadata and readiness are unchanged.
        """
        partition = self._get_partition(partition_id)
        if not partition:
            logger.error(f"Partition {partition_id} not found")
            return False
        active = partition.global_indexes
        if not active.issuperset(global_indexes):
            reserved = partition.pre_allocated_global_indexes
            unallocated = [idx for idx in global_indexes if idx not in active and idx not in reserved]
            if unallocated:
                logger.error(
                    f"[{self.controller_id}]: Error updating production status for partition {partition_id}: "
                    f"unallocated global_indexes {unallocated}"
                )
                return False

        field_schema = serial_utils.decode_field_schema(field_schema)
        field_names = list(field_schema.keys())
        success = partition.update_production_status(global_indexes, field_schema, custom_backend_meta, ready=ready)
        if success and partition_id == PUBLIC_PARTITION:
            # Linking rows read the rewritten payload, so they take on its readiness (an
            # unfinalized kv_update stays hidden behind links too) and its shape.
            for other in self.partitions.values():
                for source in set(global_indexes) & other.linked_by.keys():
                    for idx in list(other.linked_by[source]):
                        names = [name for name in field_names if other.links[idx].get(name) == source]
                        if names:
                            other.link_fields([idx], partition, source, names, ready=ready)
        if success:
            logger.debug(
                f"[{self.controller_id}]: Updated production status for partition {partition_id}: "
                f"samples={global_indexes}, fields={field_names}, ready={ready}"
            )
        return success

    # ==================== Data Consumption API ====================
    def get_consumption_status(self, partition_id: str, task_name: str) -> tuple[Tensor | None, Tensor | None]:
        """
        Get or create consumption status for a specific task and partition.
        Delegates to the partition's own method.

        Args:
            partition_id: ID of the partition
            task_name: Name of the consumer task

        Returns:
            Tuple of:
            - Partition global index tensor
            - Consumption status tensor for the specified task. 1 for consumed, 0 for not consumed.
        """
        partition = self._get_partition(partition_id)
        if not partition:
            return None, None

        return partition.get_consumption_status(task_name, mask=True)

    def get_production_status(self, partition_id: str, data_fields: list[str]) -> tuple[Tensor | None, Tensor | None]:
        """
        Check if all samples for specified fields are fully produced in a partition.

        Args:
            partition_id: ID of the partition
            data_fields: List of field names to check production status for

        Returns:
            Tuple of:
            - Partition global index tensor
            - Production status tensor for the specified task. 1 for ready, 0 for not ready.
        """
        partition = self._get_partition(partition_id)
        if not partition:
            return None, None

        return partition.get_production_status_for_fields(data_fields, mask=True)

    def set_custom_meta(self, partition_custom_meta: dict[str, dict[int, dict]]) -> None:
        """
        Set custom_meta for samples in partitions.

        This method allows setting per-sample custom metadata (custom_meta) for samples
        identified by their global indexes within specific partitions. Custom metadata
        is stored per-sample and can be retrieved along with BatchMeta in subsequent
        get_meta calls.

        Args:
            partition_custom_meta: Dictionary mapping partition_id to custom metadata dict.
                                  Format: {partition_id: {global_index: {metadata_key: metadata_value}}}
                                  - partition_id: ID of the partition
                                  - global_index: Global index of the sample
                                  - metadata_key/value: User-defined metadata key-value pairs

        Example:
            >>> # Set custom metadata for samples in different partitions
            >>> controller.set_custom_meta({
            ...     "train_0": {
            ...         0: {"score": 0.9, "label": "positive"},
            ...         1: {"score": 0.8, "label": "negative"}
            ...     },
            ...     "train_1": {
            ...         10: {"score": 0.95, "label": "positive"}
            ...     }
            ... })
        """

        for partition_id, custom_meta in partition_custom_meta.items():
            partition = self._get_partition(partition_id)
            if partition:
                active = partition.global_indexes
                if custom_meta.keys() <= active:
                    partition.set_custom_meta(custom_meta)
                else:
                    reserved = partition.pre_allocated_global_indexes
                    owned_meta = {idx: meta for idx, meta in custom_meta.items() if idx in active or idx in reserved}
                    if owned_meta:
                        partition.set_custom_meta(owned_meta)
            else:
                logger.warning(
                    f"set_custom_meta: partition {partition_id}' not found; "
                    f"custom_metadata for this partition will be ignored"
                )

    def get_metadata(
        self,
        data_fields: list[str],
        partition_id: str,
        mode: str = "fetch",
        task_name: str | None = None,
        batch_size: int | None = None,
        sampling_config: dict[str, Any] | None = None,
        *args,
        **kwargs,
    ) -> BatchMeta:
        """
        Retrieve metadata with support for three modes.

        Args:
            data_fields: List of field names to include in metadata
            partition_id: Partition id for which to retrieve metadata
            mode: Operation mode - 'insert', 'fetch', or 'force_fetch'
                - mode="insert": Create metadata for new samples (for data insertion)
                - mode="fetch": Get metadata from ready samples using the configured sampler
                - mode="force_fetch": Get metadata for unconsumed samples without sampling
                                      (excludes already consumed samples)
            task_name: Name of the consumer task (required for fetch modes)
            batch_size: Number of samples to retrieve
            *args: Additional positional arguments
            **kwargs: Additional keyword arguments

        Returns:
            BatchMeta containing the requested metadata. A fetch returns an empty batch
            when no batch is available.
        """

        if mode == "insert":
            if partition_id not in self.partitions:
                self.create_partition(partition_id)

            partition = self._get_partition(partition_id)
            if data_fields is None:
                raise RuntimeError("Must provide data_fields for inserting new data")

            if batch_size is None:
                raise ValueError("must provide batch_size for inserting new data")

            assert partition is not None
            batch_global_indexes = self._allocate_partition_indexes(partition, batch_size)
            return self.generate_batch_meta(partition_id, batch_global_indexes, data_fields, mode)

        if mode == "fetch":
            assert task_name is not None
            # Find ready samples within current data partition and package into BatchMeta when reading

            if batch_size is None:
                raise ValueError("must provide batch_size in fetch mode")

            # ready_for_consume_indexes: samples where all required fields are produced
            # (production status is ready) and not yet consumed
            ready_for_consume_indexes = self.scan_data_status(partition_id, data_fields, task_name)

            is_default_fifo = type(self.sampler) is SequentialSampler and batch_size >= 0
            if len(ready_for_consume_indexes) < batch_size and (
                is_default_fifo or not self.sampler.has_cached_result(partition_id, task_name, sampling_config)
            ):
                logger.debug(
                    f"[{self.controller_id}]: Insufficient data for task {task_name}. Required: {batch_size} "
                    f"samples with fields {data_fields} in partition {partition_id}, but only have "
                    f"{len(ready_for_consume_indexes)} samples meeting the criteria. "
                )
                return BatchMeta.empty()

            partition = self._get_partition(partition_id)
            if is_default_fifo:
                if batch_size == 0:
                    return BatchMeta.empty()
                batch_global_indexes = ready_for_consume_indexes[:batch_size]
                if partition is None:
                    raise ValueError(f"Partition {partition_id} not found")
                partition.mark_consumed(task_name, batch_global_indexes)
            else:
                sampler_kwargs: dict[str, Any] = {
                    **kwargs,
                    **(sampling_config or {}),
                    "partition_id": partition_id,
                    "task_name": task_name,
                    "partition": PartitionMetaView(partition_id, partition),
                }

                raw_sampled, raw_consumed = self.sampler(
                    ready_for_consume_indexes,
                    batch_size,
                    **sampler_kwargs,
                )
                same_consumed = raw_consumed is raw_sampled or (
                    type(raw_sampled) is list and type(raw_consumed) is list and raw_sampled == raw_consumed
                )
                batch_global_indexes = [int(idx) for idx in raw_sampled]

                # Check if we got valid results from the sampler.
                # Some samplers (e.g. SeqlenBalancedSampler) may return variable-size
                # batches per DP rank, so we only check for empty results.
                if len(batch_global_indexes) == 0:
                    logger.debug(
                        f"Sampler returned no samples. Please check the sampler logic. "
                        f"Expected: {batch_size}, before sampling: {len(ready_for_consume_indexes)}, "
                        f"after sampling: {len(batch_global_indexes)}"
                    )

                    return BatchMeta.empty()

                if partition is None:
                    raise ValueError(f"Partition {partition_id} not found")
                is_ready_prefix = batch_global_indexes == ready_for_consume_indexes[: len(batch_global_indexes)]
                consumed_indexes = batch_global_indexes if same_consumed else [int(idx) for idx in raw_consumed]

                if not is_ready_prefix or not same_consumed:
                    active_indexes = partition.global_indexes
                    to_check: Sequence[int] = (
                        consumed_indexes
                        if is_ready_prefix
                        else (batch_global_indexes if same_consumed else (*batch_global_indexes, *consumed_indexes))
                    )
                    for idx in to_check:
                        if idx < 0 or idx not in active_indexes:
                            raise ValueError(
                                f"sampler returned unknown or inactive global_index {idx} in partition {partition_id}"
                            )
                if not is_ready_prefix and data_fields:
                    cols: list[int] = []
                    for field_name in data_fields:
                        col = partition.field_name_mapping.get(field_name)
                        if col is None:
                            raise ValueError(
                                f"sampler returned samples for unproduced field {field_name!r} "
                                f"in partition {partition_id}"
                            )
                        cols.append(col)
                    if partition.production_status is None:
                        raise ValueError(f"Partition {partition_id} has no production status")
                    ready_matrix = partition.production_status.numpy()[batch_global_indexes][:, cols] == 1
                    if not bool(ready_matrix.all()):
                        for row_pos, idx in enumerate(batch_global_indexes):
                            for col_pos, field_name in enumerate(data_fields):
                                if not bool(ready_matrix[row_pos, col_pos]):
                                    raise ValueError(
                                        f"sampler returned unready global_index {idx} "
                                        f"(missing field {field_name!r}) in partition {partition_id}"
                                    )

                # Mark samples as consumed if in fetch mode
                if consumed_indexes:
                    partition.mark_consumed(task_name, consumed_indexes)

        elif mode == "force_fetch":
            batch_global_indexes = self.index_manager.get_indexes_for_partition(partition_id)

        # Package into metadata
        metadata = self.generate_batch_meta(partition_id, batch_global_indexes, data_fields, mode)

        return metadata

    def scan_data_status(
        self,
        partition_id: str,
        data_fields: list[str],
        task_name: str,
    ) -> list[int]:
        """
        Find samples that are ready for consumption in a specific partition.
        Delegates scanning functionality to the partition's own method.

        Args:
            partition_id: ID of the partition
            data_fields: List of required field names
            task_name: Name of the consumer task

        Returns:
            List of global indices that are ready for consumption
        """

        partition = self._get_partition(partition_id)
        if not partition:
            return []

        # Use partition's own scanning method
        ready_sample_indices = partition.scan_data_status(data_fields, task_name)

        return ready_sample_indices

    # ==================== Metadata Generation API ====================
    def generate_batch_meta(
        self,
        partition_id: str,
        batch_global_indexes: list[int],
        data_fields: list[str],
        mode: str = "fetch",
        select_fields: list[str] | None = None,
    ) -> BatchMeta:
        """
        Generate BatchMeta for specific samples in a partition.

        O(F) optimized version that uses field_schema instead of per-sample metadata.

        This function is responsible only for metadata generation and does not
        modify consumption state. State management is handled by the calling function.

        Args:
            partition_id: ID of the partition
            batch_global_indexes: List of sample indices to include in the batch
            data_fields: List of field names to include
            mode: Operation mode - 'fetch', 'insert', or 'force_fetch'
            select_fields: Optional projection of the common ready fields for a KV read.

        Returns:
            BatchMeta object containing sample metadata

        Raises:
            ValueError: If partition doesn't exist or invalid mode
        """
        partition = self._get_partition(partition_id)
        if not partition:
            raise ValueError(f"Partition {partition_id} not found")

        if mode not in ["fetch", "insert", "force_fetch"]:
            raise ValueError(f"Invalid mode: {mode}")

        batch_size = len(batch_global_indexes)

        available = set(data_fields)
        if select_fields is not None:
            data_fields = list(dict.fromkeys(f for f in select_fields if f in available))
        field_schema = partition.get_field_schema(data_fields, batch_global_indexes)

        # In insert mode, create placeholder schema for unregistered fields so that
        # metadata.field_names is complete and update_production_status() can recognize them.
        if mode == "insert":
            for field_name in data_fields:
                if field_name not in field_schema:
                    field_schema[field_name] = {
                        "dtype": None,
                        "shape": None,
                        "is_nested": False,
                        "is_non_tensor": False,
                    }

        if mode == "fetch":
            production_status = np.ones(batch_size, dtype=np.int8)
        elif mode == "insert":
            production_status = np.zeros(batch_size, dtype=np.int8)
        else:  # force_fetch
            production_status = np.zeros(batch_size, dtype=np.int8)
            if (
                partition.production_status is not None
                and data_fields
                and all(field_name in partition.field_name_mapping for field_name in data_fields)
            ):
                field_indices = [partition.field_name_mapping[field_name] for field_name in data_fields]
                rows = np.fromiter(batch_global_indexes, dtype=np.int64, count=batch_size)
                in_range = rows < partition.production_status.shape[0]
                if in_range.any():
                    row_idx = torch.from_numpy(rows[in_range])
                    col_idx = torch.as_tensor(field_indices, dtype=torch.long)
                    ready = (
                        (partition.production_status[row_idx[:, None], col_idx] == 1).all(dim=1).to(torch.int8).numpy()
                    )
                    production_status[in_range] = ready

        custom_meta_list = None
        if partition.custom_meta:
            custom_meta_list = [partition.custom_meta.get(idx, {}) for idx in batch_global_indexes]

        backend_meta_by_index = partition.field_custom_backend_meta
        custom_backend_meta_list = None
        if backend_meta_by_index:
            # BatchMeta.select_fields also keeps reserved backend metadata.
            backend_fields = available
            if select_fields is not None:
                backend_fields = set(data_fields).union(f for f in available if f.startswith("_"))
            custom_backend_meta_list = [
                {name: value for name, value in backend_meta_by_index[idx].items() if name in backend_fields}
                if idx in backend_meta_by_index
                else {}
                for idx in batch_global_indexes
            ]
        links_list = None
        if partition.links:
            wanted = set(data_fields)
            links_list = [
                {name: source for name, source in partition.links.get(global_index, {}).items() if name in wanted}
                for global_index in batch_global_indexes
            ]

        batch_meta = BatchMeta(
            global_indexes=batch_global_indexes,
            partition_ids=[partition_id] * batch_size,
            field_schema=field_schema,
            production_status=production_status,
            custom_meta=custom_meta_list,
            _custom_backend_meta=custom_backend_meta_list,
            _links=links_list,
        )
        return batch_meta

    def mark_clearing(self, global_indexes: list[int], partition_ids: list[str]) -> list[BatchMeta]:
        """Mark samples unready and return their stored fields, grouped by partition.

        This prevents consumers from reading data that is about to be deleted from
        storage, closing the window between storage clear and controller clear.
        Direct actor calls do not retain index references; client clears use the
        ZMQ ``MARK_*`` + ``FINISH_CLEAR`` protocol so overlapping clears stay reserved.

        Args:
            global_indexes: global indexes to mark as pending deletion
            partition_ids: corresponding partition IDs for each global index
        """
        if global_indexes is None or partition_ids is None:
            raise ValueError("global_indexes and partition_ids cannot be None")

        if len(global_indexes) != len(partition_ids):
            raise ValueError(
                f"global_indexes and partition_ids must have the same length, "
                f"got {len(global_indexes)} and {len(partition_ids)}"
            )

        combined = list(zip(partition_ids, global_indexes, strict=True))
        combined.sort(key=itemgetter(0))

        # Validate first so a refused clear marks nothing.
        self._check_public_not_linked([idx for partition_id, idx in combined if partition_id == PUBLIC_PARTITION])

        batches = []
        for partition_id, group in groupby(combined, key=itemgetter(0)):
            partition = self._get_partition(partition_id)
            if not partition:
                logger.info(
                    f"[{self.controller_id}]: Trying to mark clearing in a non-existent partition {partition_id}. "
                    f"Skipping operation for this partition."
                )
                continue
            indexes = sorted(
                {
                    idx
                    for _, idx in group
                    if idx in partition.global_indexes or idx in partition.pre_allocated_global_indexes
                }
            )
            existing = sorted(set(indexes) & partition.global_indexes)
            # Reads use common ready fields; deletion must include every stored field,
            # including fields present in only some rows or not yet finalized.
            fields = [
                name for name, meta in partition.field_metadata.items() if not meta.global_indexes.isdisjoint(indexes)
            ]
            if existing and partition.production_status is not None:
                partition.production_status[existing, :] = 0
            batches.append(self.generate_batch_meta(partition_id, indexes, fields, mode="force_fetch"))
        return batches

    def _check_public_not_linked(self, global_indexes: list[int], field_names: list[str] | None = None) -> None:
        """Refuse to clear or rewrite public payloads that keys of other partitions still link to."""
        linked: set[int] = set()
        linkers: list[str] = []
        for p in self.partitions.values():
            for source in p.linked_sources(global_indexes, field_names):
                linked.add(source)
                linkers.extend(
                    f"{p.partition_id}:{p.revert_keys_mapping.get(idx, idx)}"
                    for idx in p.linked_by[source]
                    if field_names is None or any(p.links[idx].get(name) == source for name in field_names)
                )
        if linked:
            public = self.partitions[PUBLIC_PARTITION]
            keys = sorted(str(public.revert_keys_mapping.get(idx, idx)) for idx in linked)
            raise ValueError(
                f"keys {keys} in partition {PUBLIC_PARTITION!r} are linked by keys of other partitions "
                f"({len(linkers)} keys, e.g. {sorted(linkers)[:20]}); clear those keys first"
            )

    def _unlink_released_public(self, global_indexes: list[int]) -> None:
        """Mark fields linked to released public rows as never written.

        mark_clearing refuses linked rows, but a put during the clear makes a row ready
        again and lets kv_link through; such a link would point at a reusable index.
        """
        for other in self.partitions.values():
            for source in set(global_indexes) & other.linked_by.keys():
                for idx in list(other.linked_by[source]):
                    other.clear_fields([idx], [name for name, src in other.links[idx].items() if src == source])

    def clear_partition(self, partition_id: str, clear_consumption: bool = True):
        """
        Clear data for a specific partition (delete the whole partition).

        Args:
            partition_id: ID of the partition to clear
            clear_consumption: Whether to also clear consumption status
        """

        logger.debug(f"[{self.controller_id}]: Clearing metadata in partition {partition_id}.")

        partition = self._get_partition(partition_id)
        if not partition:
            logger.warning(
                f"[{self.controller_id}]: Trying to clear a non-existent partition {partition_id}. No action taken."
            )
            return

        global_indexes_range = list(self.index_manager.get_indexes_for_partition(partition_id))
        partition.clear_data(global_indexes_range, clear_consumption)
        if partition_id == PUBLIC_PARTITION:
            self._unlink_released_public(global_indexes_range)
        self.index_manager.release_partition(partition_id)
        self.partitions.pop(partition_id)
        self.sampler.clear_cache(partition_id)

    def reset_consumption(self, partition_id: str, task_name: str | None = None):
        """
        Reset consumption status for a partition without clearing the actual data.

        This allows the same data to be re-consumed, useful for debugging scenarios
        where the same rollout data needs to be trained multiple times.
        Args:
            partition_id: ID of the partition to reset consumption for
            task_name: Name of the task to reset. If None, resets all tasks.

        """
        logger.debug(f"[{self.controller_id}]: Resetting consumption for partition {partition_id}, task={task_name}")
        partition = self._get_partition(partition_id)
        if not partition:
            logger.warning(
                f"[{self.controller_id}]: Trying to reset consumption of a non-existent partition {partition_id}. "
                f"No action taken."
            )
            return
        partition.reset_consumption(task_name)

    def clear_meta(
        self,
        global_indexes: list[int],
        partition_ids: list[str],
        clear_consumption: bool = True,
    ):
        """
        Clear meta for individual samples (preserving the partition).

        Args:
            global_indexes: global_indexes to clear
            partition_ids: IDs of the partitions to clear
            clear_consumption: Whether to also clear consumption status
        """

        logger.debug(
            f"[{self.controller_id}]: Clearing meta with global_indexes {global_indexes} in partition {partition_ids}"
        )

        if global_indexes is None or partition_ids is None:
            raise ValueError("global_indexes and partition_ids cannot be None")

        if len(global_indexes) != len(partition_ids):
            raise ValueError(
                f"global_indexes and partition_ids must have the same length, "
                f"got {len(global_indexes)} and {len(partition_ids)}"
            )

        combined = list(zip(partition_ids, global_indexes, strict=True))
        combined.sort(key=itemgetter(0))

        for partition_id, group in groupby(combined, key=itemgetter(0)):
            self._clear_rows(partition_id, [idx for _, idx in group], clear_consumption)

    def _clear_rows(self, partition_id: str, indexes: list[int], clear_consumption: bool = True) -> int:
        """Remove the owner reference only for rows that still belong to this partition."""
        partition = self._get_partition(partition_id)
        if partition is None:
            return 0
        existing = list(partition.global_indexes.intersection(indexes))
        if not existing:
            return 0
        partition.clear_data(existing, clear_consumption)
        if partition_id == PUBLIC_PARTITION:
            self._unlink_released_public(existing)
        self.index_manager.release_indexes(partition_id, existing)
        return len(existing)

    def kv_retrieve_meta(
        self,
        keys: list[str],
        partition_id: str,
        create: bool = False,
        select_fields: list[str] | None = None,
    ) -> BatchMeta:
        """
        Retrieve BatchMeta from the controller using a list of keys.
        Missing keys are omitted unless create is set.

        Args:
            keys: List of keys to retrieve from the controller
            partition_id: Partition id to retrieve from the controller
            create: Whether to register new keys if not found.
            select_fields: Optional subset of fields ready for every returned key.

        Returns:
            metadata: BatchMeta of the requested keys
        """

        logger.debug(f"[{self.controller_id}] Retrieve keys {keys} in partition {partition_id}")

        # Ensure partition exists
        partition = self._get_partition(partition_id)
        if partition is None:
            if not create:
                logger.warning(
                    f"[{self.controller_id}]: Partition {partition_id} not found. Returning empty BatchMeta."
                )
                return BatchMeta.empty()

            self.create_partition(partition_id)
            partition = self._get_partition(partition_id)

        assert partition is not None
        global_indexes = partition.kv_retrieve_indexes(keys)
        if create and partition_id == PUBLIC_PARTITION:
            # create=True is the KV write path (kv_put, kv_update, restore); a linked public row
            # stays read-only so linking keys never see their shared payload change.
            self._check_public_not_linked([idx for idx in global_indexes if idx is not None])

        none_indexes = [idx for idx, value in enumerate(global_indexes) if value is None]
        if len(none_indexes) > 0:
            if not create:
                logger.warning(
                    f"Keys {[keys[i] for i in none_indexes]} were not found in partition {partition_id}. "
                    f"They will be excluded from the retrieved BatchMeta."
                )
            else:
                # Deduplicate missing keys so duplicate entries in `keys` do not leak orphan slots.
                unique_missing = list(dict.fromkeys(keys[i] for i in none_indexes))
                batch_global_indexes = self._allocate_partition_indexes(partition, len(unique_missing))

                for key, global_idx in zip(unique_missing, batch_global_indexes, strict=True):
                    partition.keys_mapping[key] = global_idx
                    partition.revert_keys_mapping[global_idx] = key
                for i in none_indexes:
                    global_indexes[i] = partition.keys_mapping[keys[i]]

        verified_global_indexes = [idx for idx in global_indexes if idx is not None]

        data_fields = _fields_ready_in_all(partition, verified_global_indexes)
        # An empty projection of a ready batch is still ready, unlike a batch with no common fields.
        mode = "fetch" if data_fields else "force_fetch"
        return self.generate_batch_meta(partition_id, verified_global_indexes, data_fields, mode, select_fields)

    def kv_exists(self, keys: list[str], partition_id: str) -> dict[str, list[str]]:
        """Map each existing key to its ready fields, linked ones included, without logging the missing.

        Unlike ``kv_retrieve_meta``, a missing key or partition is an expected answer here, so a
        caller can probe keys that are usually absent without flooding the controller log.

        Args:
            keys: Keys to look up.
            partition_id: Partition holding ``keys``.

        Returns:
            ``{key: sorted ready field names}`` for every key that exists; a missing key, or every
            key of a missing partition, is left out. A key with no ready field maps to ``[]``.
        """
        partition = self._get_partition(partition_id)
        if partition is None:
            return {}
        ready: dict[str, list[str]] = {}
        for key, global_index in zip(keys, partition.kv_retrieve_indexes(keys), strict=True):
            if global_index is None:
                continue
            row = partition.production_status[global_index].tolist()
            ready[key] = sorted(
                name for name, col in partition.field_name_mapping.items() if col < len(row) and row[col] == 1
            )
        return ready

    def kv_prepare_update(
        self, keys: list[str], partition_id: str, fields: list[str]
    ) -> tuple[BatchMeta, dict[str, dict[str, Any]]]:
        """Register missing keys and tell kv_update, per field, which rows to merge into.

        Storage units may keep values the controller no longer tracks (e.g. after a failed
        clear), so ``held`` comes from ``FieldMeta.global_indexes``, which covers hidden cells.

        Returns:
            The keys' BatchMeta and ``{field: {"dtype", "is_non_tensor", "held"}}``, where
            ``held`` is aligned with the BatchMeta rows. The types are None for a new field.

        Raises:
            ValueError: A key links one of ``fields`` by kv_link; nothing is registered.
        """
        partition = self._get_partition(partition_id)
        if partition is not None:
            # A unit merges into the old value on the sample's own row; a linked value lives on the source's.
            linked = [
                key
                for key, idx in zip(keys, partition.kv_retrieve_indexes(keys), strict=True)
                if idx is not None and any(name in partition.links.get(idx, {}) for name in fields)
            ]
            if linked:
                raise ValueError(
                    f"kv_update cannot merge into fields linked by kv_link on keys {linked}; "
                    "kv_clear those fields first to store private values"
                )
        metadata = self.kv_retrieve_meta(keys, partition_id, create=True)
        partition = self._get_partition(partition_id)
        assert partition is not None
        merge_plan = {}
        for name in fields:
            meta = partition.field_metadata.get(name)
            held = meta.global_indexes if meta is not None else set()
            merge_plan[name] = {
                "dtype": meta.dtype if meta is not None else None,
                "is_non_tensor": meta.is_non_tensor if meta is not None else None,
                "held": [idx in held for idx in metadata.global_indexes],
            }
        return metadata, merge_plan

    def kv_clear_fields(self, keys: list[str], partition_id: str, fields: list[str]) -> BatchMeta:
        """Clear fields of existing keys and return the cleared cells' metadata for storage deletion.

        Missing keys and fields are ignored. The metadata is captured before clearing so
        KV backends still receive the custom backend metadata needed to delete the values.
        """
        partition = self._get_partition(partition_id)
        if partition is None:
            return BatchMeta.empty()
        fields = [f for f in fields if f in partition.field_metadata]
        if not fields:
            return BatchMeta.empty()
        present = [partition.field_metadata[f].global_indexes for f in fields]
        global_indexes = [
            idx
            for idx in dict.fromkeys(partition.kv_retrieve_indexes(keys))
            if idx is not None and any(idx in rows for rows in present)
        ]
        if not global_indexes:
            return BatchMeta.empty()
        if partition_id == PUBLIC_PARTITION:
            self._check_public_not_linked(global_indexes, fields)

        metadata = self.generate_batch_meta(partition_id, global_indexes, fields, mode="force_fetch")
        partition.clear_fields(global_indexes, fields)
        return metadata

    def kv_retrieve_keys(
        self,
        global_indexes: list[int],
        partition_id: str,
    ) -> list[str | None]:
        """
        Retrieve keys from the controller using a list of global_indexes.

        Args:
            global_indexes: List of global_indexes to retrieve keys from the controller
            partition_id: Partition id to retrieve from the controller

        Returns:
            metadata: BatchMeta of the requested keys
        """

        logger.debug(f"[{self.controller_id}]: Retrieve global_indexes {global_indexes} in partition {partition_id}")

        partition = self._get_partition(partition_id)

        if partition is None:
            logger.warning(f"Partition {partition_id} were not found in controller!")
            return []

        assert partition is not None
        keys = partition.kv_retrieve_keys(global_indexes)

        none_indexes = [idx for idx, value in enumerate(global_indexes) if value is None]
        if len(none_indexes) > 0:
            logger.error(
                f"Key for global_index {[keys[i] for i in none_indexes]} were not found in partition {partition_id}!"
            )
            return []

        return keys

    def kv_describe(self, keys: list[str], partition_id: str) -> dict[str, Any]:
        """Describe each key's row and the declared types of its fields, without payloads.

        Unlike ``kv_retrieve_meta``, which keeps only the fields every row has produced and
        drops missing keys, this reports each row's own field set and fails on a missing
        key. Avoids ``to_snapshot``: a handful of lookups per key, not a partition copy.

        Args:
            keys: Keys to describe, already deduplicated by the caller.
            partition_id: Partition that owns ``keys``.

        Returns:
            ``{"rows": {key: {"global_index", "fields", "unfinalized", "links", "tag"}}, "field_schema":
            {field: {"is_nested", "is_non_tensor"}}}``. ``fields`` lists the row's readable fields, linked
            ones included, and is empty for a row with no produced field yet; ``unfinalized`` lists those
            not yet ready (written by ``kv_update(finalize=False)``); ``links`` maps each linked field to
            its key in ``PUBLIC_PARTITION``; ``field_schema`` covers the described rows' stored fields.

        Raises:
            KeyError: The partition or any key does not exist.
        """
        partition = self._get_partition(partition_id)
        if partition is None:
            raise KeyError(f"partition {partition_id!r} does not exist; existing partitions: {sorted(self.partitions)}")

        global_indexes = partition.kv_retrieve_indexes(keys)
        missing_keys = [key for key, index in zip(keys, global_indexes, strict=True) if index is None]
        if missing_keys:
            raise KeyError(f"keys not found in partition {partition_id!r}: {missing_keys}")

        public_keys = self.partitions[PUBLIC_PARTITION].revert_keys_mapping if partition.links else {}
        rows: dict[str, dict[str, Any]] = {}
        for key, global_index in zip(keys, cast(list[int], global_indexes), strict=True):
            links = partition.links.get(global_index, {})
            fields = sorted(
                field_name
                for field_name, field_meta in partition.field_metadata.items()
                if global_index in field_meta.global_indexes
            )
            rows[key] = {
                "global_index": global_index,
                "fields": fields,
                "unfinalized": [
                    name
                    for name in fields
                    if not partition.production_status[global_index, partition.field_name_mapping[name]]
                ],
                "links": {name: public_keys[source] for name, source in links.items()},
                "tag": partition.custom_meta.get(global_index, {}),
            }
        # Only the declared types: row dtypes and shapes live with the storage units.
        field_schema = {
            name: {"is_nested": bool(meta.is_nested), "is_non_tensor": bool(meta.is_non_tensor)}
            for name, meta in partition.field_metadata.items()
            if any(name in row["fields"] and name not in row["links"] for row in rows.values())
        }
        return {"rows": rows, "field_schema": field_schema}

    def kv_link(self, keys: list[str], partition_id: str, public_keys: list[str], fields: list[str]) -> None:
        """Make ``fields`` of each key read the payload of its key in ``PUBLIC_PARTITION``.

        ``public_keys`` is aligned with ``keys``. Missing ``keys`` are created. Every check
        runs before anything changes, so a refused call creates no key and links nothing.

        Raises:
            KeyError: A public key does not exist.
            ValueError: ``partition_id`` is ``PUBLIC_PARTITION``, ``keys`` or ``fields`` is empty,
                ``public_keys`` is not aligned with ``keys``, a public key has not produced all
                ``fields``, or a key stores one of them itself.
        """
        if partition_id == PUBLIC_PARTITION:
            raise ValueError(f"keys of partition {PUBLIC_PARTITION!r} hold shared payloads and cannot link")
        if not keys:
            raise ValueError("keys must not be empty")
        if len(public_keys) != len(keys):
            raise ValueError(f"{len(public_keys)} public keys for {len(keys)} keys")
        if len(set(keys)) != len(keys):
            raise ValueError(f"keys must be unique, got {len(keys) - len(set(keys))} repeats")
        public = self._get_partition(PUBLIC_PARTITION)
        absent = sorted({k for k in public_keys if public is None or k not in public.keys_mapping})
        if absent:
            raise KeyError(f"keys {absent[:20]} not found in partition {PUBLIC_PARTITION!r}")
        assert public is not None
        sources = [public.keys_mapping[k] for k in public_keys]
        partition = self._get_partition(partition_id)
        rows = [None] * len(keys) if partition is None else partition.kv_retrieve_indexes(keys)
        # Before creating keys, so an incompatible link leaves none behind.
        unproduced, stored = self._link_conflicts(partition, rows, public, sources, fields)
        if not fields or unproduced:
            raise ValueError(
                f"public keys {sorted({public_keys[i] for i in unproduced})[:20]} must have produced fields {fields}"
            )
        if stored:
            raise ValueError(
                f"keys {[keys[i] for i in stored][:20]} already store some of fields {fields}; "
                "kv_clear those fields before linking them"
            )
        metadata = self.kv_retrieve_meta(keys, partition_id, create=True)
        self._link_rows(partition_id, metadata.global_indexes, public, sources, fields)

    def link(
        self,
        global_indexes: list[int],
        partition_id: str,
        public_indexes: list[int],
        fields: list[str],
        data_fields: list[str],
    ) -> BatchMeta:
        """Make ``fields`` of these rows read the payload of the aligned rows of ``PUBLIC_PARTITION``.

        The BatchMeta counterpart of ``kv_link``: rows are named by global index, so neither side
        needs a key. Every check runs before anything changes, so a refused call links nothing.

        Returns:
            The linked rows' BatchMeta over ``data_fields``, carrying the new links.

        Raises:
            KeyError: A row is not in its partition.
            ValueError: ``partition_id`` is ``PUBLIC_PARTITION``, the rows are empty, repeated or not
                aligned, a public row has not produced all ``fields``, or a row stores one of them itself.
        """
        if partition_id == PUBLIC_PARTITION:
            raise ValueError(f"rows of partition {PUBLIC_PARTITION!r} hold shared payloads and cannot link")
        if not global_indexes:
            raise ValueError("rows must not be empty")
        global_indexes = list(map(operator.index, global_indexes))
        public_indexes = list(map(operator.index, public_indexes))
        if len(public_indexes) != len(global_indexes):
            raise ValueError(f"{len(public_indexes)} public rows for {len(global_indexes)} rows")
        if len(set(global_indexes)) != len(global_indexes):
            raise ValueError(f"rows must be unique, got {len(global_indexes) - len(set(global_indexes))} repeats")
        public = self._get_partition(PUBLIC_PARTITION)
        absent = sorted({idx for idx in public_indexes if public is None or idx not in public.global_indexes})
        if absent:
            raise KeyError(f"rows {absent[:20]} not found in partition {PUBLIC_PARTITION!r}")
        partition = self._get_partition(partition_id)
        missing = sorted({idx for idx in global_indexes if partition is None or idx not in partition.global_indexes})
        if missing:
            raise KeyError(f"rows {missing[:20]} not found in partition {partition_id!r}")
        assert public is not None and partition is not None
        unproduced, stored = self._link_conflicts(partition, global_indexes, public, public_indexes, fields)
        if not fields or unproduced:
            raise ValueError(
                f"public rows {sorted({public_indexes[i] for i in unproduced})[:20]} must have produced fields {fields}"
            )
        if stored:
            raise ValueError(
                f"rows {[global_indexes[i] for i in stored][:20]} already store some of fields {fields}; "
                "clear those fields before linking them"
            )
        self._link_rows(partition_id, global_indexes, public, public_indexes, fields)
        return self.generate_batch_meta(partition_id, global_indexes, data_fields, mode="force_fetch")

    def _link_conflicts(
        self,
        partition: "DataPartitionStatus | None",
        rows: Sequence[int | None],
        public: "DataPartitionStatus",
        sources: list[int],
        fields: list[str],
    ) -> tuple[list[int], list[int]]:
        """Return the positions whose source lacks a field, and those whose row stores one itself.

        Also refuses fields whose dtype the linking partition already holds differently.
        """
        # Production status, not field metadata: mark_clearing zeroes it before storage deletes the payload.
        unproduced = [
            pos
            for pos, source in enumerate(sources)
            if any(
                name not in public.field_name_mapping
                or public.production_status[source, public.field_name_mapping[name]] != 1
                for name in fields
            )
        ]
        if partition is None or unproduced or not fields:
            return unproduced, []
        # Linking only redirects reads, so a value the row stores itself would stay in storage unread.
        stored = [
            pos
            for pos, idx in enumerate(rows)
            if idx is not None
            and any(
                name not in partition.links.get(idx, {})
                and name in partition.field_metadata
                and idx in partition.field_metadata[name].global_indexes
                for name in fields
            )
        ]
        if not stored:
            metas = {name: public.field_metadata[name] for name in fields}
            partition.validate_link_schema(
                {name: {"dtype": meta.dtype, "is_non_tensor": meta.is_non_tensor} for name, meta in metas.items()}
            )
        return unproduced, stored

    def _link_rows(
        self, partition_id: str, rows: list[int], public: "DataPartitionStatus", sources: list[int], fields: list[str]
    ) -> None:
        partition = self._get_partition(partition_id)
        assert partition is not None
        rows_by_source: dict[int, list[int]] = defaultdict(list)
        for idx, source in zip(rows, sources, strict=True):
            rows_by_source[source].append(idx)
        for source, indexes in rows_by_source.items():
            partition.link_fields(indexes, public, source, fields)
            public.ever_linked.add(source)

    def mark_unlinked_public_clearing(self, stale_keys: list[str] | None = None) -> tuple[BatchMeta, list[str]]:
        """Mark every ``PUBLIC_PARTITION`` key that keys linked to before but none links to now as clearing.

        Selecting and marking in one controller call means a concurrent kv_link cannot link
        a row this clear deletes: kv_link refuses fields whose production status was zeroed.

        Args:
            stale_keys: Public keys the caller gave up waiting on; each one no key links to now
                is marked too, even if none ever linked it. Missing keys are ignored.

        Returns:
            The marked rows' BatchMeta, for storage deletion and clear_meta, and the keys of those
            rows; a row put through a BatchMeta has no key, so it is in the BatchMeta only.
        """
        public = self._get_partition(PUBLIC_PARTITION)
        if public is None:
            return BatchMeta.empty(), []
        linked = set().union(*(p.linked_by.keys() for p in self.partitions.values()))
        stale = {public.keys_mapping[key] for key in stale_keys or () if key in public.keys_mapping}
        indexes = sorted((public.ever_linked | stale) - linked)
        if not indexes:
            return BatchMeta.empty(), []
        [metadata] = self.mark_clearing(indexes, [PUBLIC_PARTITION] * len(indexes))
        return metadata, sorted(public.revert_keys_mapping[idx] for idx in indexes if idx in public.revert_keys_mapping)

    def _init_zmq_socket(self):
        """Initialize ZMQ sockets for communication."""
        self.zmq_context = zmq.Context()
        # Before any socket is opened on it: libzmq applies MAX_SOCKETS at socket creation.
        socket_limit = self.zmq_context.get(zmq.SOCKET_LIMIT)
        self.zmq_context.set(zmq.MAX_SOCKETS, min(TQ_CONTROLLER_ZMQ_MAX_SOCKETS, socket_limit))
        self._node_ip = get_node_ip_address()

        while True:
            try:
                self._handshake_socket_port = get_free_port(ip=self._node_ip)
                self._request_handle_socket_port = get_free_port(ip=self._node_ip)

                self.handshake_socket = create_zmq_socket(
                    ctx=self.zmq_context,
                    socket_type=zmq.ROUTER,
                    ip=self._node_ip,
                )
                self.handshake_socket.bind(format_zmq_address(self._node_ip, self._handshake_socket_port))

                self.request_handle_socket = create_zmq_socket(
                    ctx=self.zmq_context,
                    socket_type=zmq.ROUTER,
                    ip=self._node_ip,
                )
                self.request_handle_socket.bind(format_zmq_address(self._node_ip, self._request_handle_socket_port))

                break
            except zmq.ZMQError:
                logger.warning(f"[{self.controller_id}]: Try to bind ZMQ sockets failed, retrying...")
                continue

        self.zmq_server_info = ZMQServerInfo(
            role=Role.CONTROLLER,
            id=self.controller_id,
            ip=self._node_ip,
            ports={
                "handshake_socket": self._handshake_socket_port,
                "request_handle_socket": self._request_handle_socket_port,
            },
        )

    def _wait_connection(self):
        """Wait for storage instances to complete handshake with retransmission support."""
        poller = zmq.Poller()
        poller.register(self.handshake_socket, zmq.POLLIN)

        logger.debug(f"Controller {self.controller_id} started waiting for storage connections...")

        while not self._shutdown_event.is_set():
            socks = dict(poller.poll(200))

            if self.handshake_socket in socks:
                try:
                    messages = self.handshake_socket.recv_multipart(copy=False)
                    identity = messages.pop(0)
                    serialized_msg = messages
                    request_msg = ZMQMessage.deserialize(serialized_msg)

                    if request_msg.request_type == ZMQRequestType.HANDSHAKE:
                        storage_manager_id = request_msg.sender_id

                        # Always send ACK for HANDSHAKE
                        response_msg = ZMQMessage.create(
                            request_type=ZMQRequestType.HANDSHAKE_ACK,
                            sender_id=self.controller_id,
                            body={},
                        ).serialize()
                        self.handshake_socket.send_multipart([identity, *response_msg])

                        # Track new connections
                        if storage_manager_id not in self._connected_storage_managers:
                            self._connected_storage_managers.add(storage_manager_id)
                            storage_manager_type = request_msg.body.get("storage_manager_type", "Unknown")
                            logger.debug(
                                f"[{self.controller_id}]: received handshake from "
                                f"storage manager {storage_manager_id} (type: {storage_manager_type}). "
                                f"Total connected: {len(self._connected_storage_managers)}"
                            )
                        else:
                            logger.debug(
                                f"[{self.controller_id}]: received duplicate handshake from "
                                f"storage manager {storage_manager_id}. Resending ACK."
                            )

                except Exception as e:
                    logger.error(f"[{self.controller_id}]: error processing handshake: {e}")

    def _start_process_handshake(self):
        """Start the handshake process thread."""
        self.wait_connection_thread = Thread(
            target=self._wait_connection,
            name="TransferQueueControllerWaitConnectionThread",
            daemon=True,
        )
        self.wait_connection_thread.start()

    def _start_process_request(self):
        """Start the request processing thread."""
        self.process_request_thread = Thread(
            target=self._process_request,
            name="TransferQueueControllerProcessRequestThread",
            daemon=True,
        )
        self.process_request_thread.start()

    def _process_request(self):
        """Keep the request loop running for the controller's lifetime.

        Anything that escapes the per-request guards below would otherwise terminate this
        thread and leave the controller permanently unable to answer requests. The ROUTER
        socket stays bound across a restart, so the loop simply resumes with the next
        queued request.
        """

        logger.info(f"[{self.controller_id}]: start processing requests...")

        perf_monitor = IntervalPerfMonitor(caller_name=self.controller_id)

        while not self._shutdown_event.is_set():
            try:
                self._process_request_loop(perf_monitor)
            except zmq.ContextTerminated:
                logger.info(f"[{self.controller_id}]: stopped processing requests (context terminated)")
                return
            except Exception as e:
                if self.request_handle_socket.closed:
                    logger.info(f"[{self.controller_id}]: stopped processing requests (socket closed)")
                    return
                logger.exception(f"[{self.controller_id}]: request loop raised {type(e).__name__}: {e}; restarting")
                # Keep a persistent failure from turning into a busy log flood.
                time.sleep(0.1)

    def _process_request_loop(self, perf_monitor: IntervalPerfMonitor) -> None:
        """Main request processing loop - adapted for partition-based operations.

        Every decoded request gets exactly one reply: either its handler's response or a
        REQUEST_ERROR explaining why it could not be served. Requesters block on recv
        until a reply arrives, so silently dropping a request would hang the caller.
        """

        while not self._shutdown_event.is_set():
            if not self.request_handle_socket.poll(200):
                continue
            monitor = self._metrics if self._metrics is not None else perf_monitor

            messages = self.request_handle_socket.recv_multipart(copy=False)
            identity = messages.pop(0)
            serialized_msg = messages
            try:
                request_msg = ZMQMessage.deserialize(serialized_msg)
            except Exception as e:
                # ZMQMessageDecodeError carries the frame layout, which is what tells a
                # corrupt payload apart from shifted frame boundaries. The ROUTER identity
                # frame is prepended by the transport and survives such corruption, so the
                # requester can still get an error reply instead of hanging on recv.
                logger.error(
                    f"[{self.controller_id}]: undecodable request from "
                    f"identity={bytes(identity)!r}: {type(e).__name__}: {e}"
                )
                error_msg = self._make_error_response(
                    receiver_id=None,
                    message=f"undecodable request: {type(e).__name__}: {e}",
                )
                self.request_handle_socket.send_multipart([identity, *error_msg.serialize()])
                continue

            try:
                response_msg: ZMQMessage | None = self._handle_request(request_msg, monitor)
                if response_msg is None:
                    logger.error(
                        f"[{self.controller_id}]: no handler for request_type={request_msg.request_type} "
                        f"from sender={request_msg.sender_id}; request {request_msg.request_id}"
                    )
                    response_msg = self._make_error_response(
                        receiver_id=request_msg.sender_id,
                        message=f"no handler for request_type {request_msg.request_type}",
                    )
                response_frames = response_msg.serialize()
            except Exception as e:
                # Report errors from both the handler and response codec; the caller awaits a reply.
                logger.exception(
                    f"[{self.controller_id}]: request_type={request_msg.request_type} "
                    f"from sender={request_msg.sender_id} raised {type(e).__name__}: {e}"
                )
                response_msg = self._make_error_response(
                    receiver_id=request_msg.sender_id,
                    message=f"{request_msg.request_type} failed: {type(e).__name__}: {e}",
                )
                response_frames = response_msg.serialize()

            self.request_handle_socket.send_multipart([identity, *response_frames])

    def _make_error_response(self, receiver_id: str | None, message: str) -> ZMQMessage:
        """Build a generic error reply so the requester raises instead of hanging on recv."""
        return ZMQMessage.create(
            request_type=ZMQRequestType.REQUEST_ERROR,
            sender_id=self.controller_id,
            receiver_id=receiver_id,
            body={"success": False, "message": message},
        )

    def _handle_request(self, request_msg: ZMQMessage, monitor: Any) -> ZMQMessage | None:
        """Build the response for a decoded request, or None if no handler matches.

        Whatever the matching handler raises propagates to the caller, which turns it
        into an error response.
        """
        handlers = {
            ZMQRequestType.GET_META: self._handle_get_meta_request,
            ZMQRequestType.NOTIFY_DATA_UPDATE: self._handle_notify_data_update_request,
            ZMQRequestType.GET_PARTITION_META: self._handle_get_partition_meta_request,
            ZMQRequestType.SET_CUSTOM_META: self._handle_set_custom_meta_request,
            ZMQRequestType.MARK_CLEARING: self._handle_mark_clearing_request,
            ZMQRequestType.FINISH_CLEAR: self._handle_finish_clear_request,
            ZMQRequestType.GET_CONSUMPTION: self._handle_get_consumption_request,
            ZMQRequestType.RESET_CONSUMPTION: self._handle_reset_consumption_request,
            ZMQRequestType.GET_PRODUCTION: self._handle_get_production_request,
            ZMQRequestType.GET_LIST_PARTITIONS: self._handle_get_list_partitions_request,
            ZMQRequestType.KV_RETRIEVE_META: self._handle_kv_retrieve_meta_request,
            ZMQRequestType.KV_RETRIEVE_KEYS: self._handle_kv_retrieve_keys_request,
            ZMQRequestType.KV_LIST: self._handle_kv_list_request,
            ZMQRequestType.KV_DESCRIBE: self._handle_kv_describe_request,
            ZMQRequestType.KV_EXISTS: self._handle_kv_exists_request,
            ZMQRequestType.KV_PREPARE_UPDATE: self._handle_kv_prepare_update_request,
            ZMQRequestType.VALIDATE_DUMP_SCHEMA: self._handle_validate_dump_schema_request,
            ZMQRequestType.KV_MARK_CLEARING: self._handle_kv_mark_clearing_request,
            ZMQRequestType.KV_LINK: self._handle_kv_link_request,
            ZMQRequestType.MARK_UNLINKED_PUBLIC_CLEARING: self._handle_mark_unlinked_public_clearing_request,
            ZMQRequestType.LINK: self._handle_link_request,
            ZMQRequestType.CHECK_PUBLIC_WRITE: self._handle_check_public_write_request,
            ZMQRequestType.SAVE_CONTROLLER_CHECKPOINT: self._handle_save_controller_checkpoint_request,
            ZMQRequestType.LOAD_CONTROLLER_CHECKPOINT: self._handle_load_controller_checkpoint_request,
        }
        handler = handlers.get(request_msg.request_type)
        if handler is None:
            return None

        checkpoint_requests = {
            ZMQRequestType.SAVE_CONTROLLER_CHECKPOINT,
            ZMQRequestType.LOAD_CONTROLLER_CHECKPOINT,
        }
        if request_msg.request_type in checkpoint_requests:
            return handler(request_msg)

        with monitor.measure(op_type=request_msg.request_type.value):
            return handler(request_msg)

    def _make_response(
        self,
        request_msg: ZMQMessage,
        response_type: ZMQRequestType,
        body: dict[str, Any],
    ) -> ZMQMessage:
        """Build a controller response addressed to the request sender."""
        return ZMQMessage.create(
            request_type=response_type,
            sender_id=self.controller_id,
            receiver_id=request_msg.sender_id,
            body=body,
        )

    def _handle_get_meta_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        metadata = self.get_metadata(
            data_fields=params["data_fields"],
            batch_size=params["batch_size"],
            partition_id=params["partition_id"],
            mode=params.get("mode", "fetch"),
            task_name=params.get("task_name"),
            sampling_config=params.get("sampling_config", {}),
        )
        return self._make_response(request_msg, ZMQRequestType.GET_META_RESPONSE, {"metadata": metadata})

    def _handle_notify_data_update_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        partition_id = params["partition_id"]
        global_indexes = params.get("global_indexes", [])
        if self._get_partition(partition_id) is None:
            return self._make_response(request_msg, ZMQRequestType.NOTIFY_DATA_UPDATE_ACK, {"success": False})

        if not self.update_production_status(
            partition_id=partition_id,
            global_indexes=global_indexes,
            field_schema=params.get("field_schema", {}),
            custom_backend_meta=params.get("custom_backend_meta"),
            ready=params.get("ready", True),
        ):
            raise RuntimeError(f"Failed to record data for partition {partition_id!r}; see the controller log")
        if self._metrics is not None:
            self._metrics.record_samples("NOTIFY_DATA_UPDATE", len(global_indexes))
        logger.debug(f"[{self.controller_id}]: Updated production status for partition {partition_id}")

        return self._make_response(request_msg, ZMQRequestType.NOTIFY_DATA_UPDATE_ACK, {"success": True})

    def _handle_get_partition_meta_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        partition_id = request_msg.body["partition_id"]
        partition = self._get_partition(partition_id)
        if partition is None:
            metadata = None
        else:
            metadata = self.get_metadata(
                data_fields=list(partition.field_name_mapping.keys()),
                partition_id=partition_id,
                mode="force_fetch",
            )
        return self._make_response(
            request_msg,
            ZMQRequestType.GET_PARTITION_META_RESPONSE,
            {"metadata": metadata},
        )

    def _handle_set_custom_meta_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        self.set_custom_meta(partition_custom_meta=request_msg.body["partition_custom_meta"])
        return self._make_response(
            request_msg,
            ZMQRequestType.SET_CUSTOM_META_RESPONSE,
            {"message": "Successfully set custom_meta"},
        )

    def _begin_clear(
        self, batches: list[BatchMeta], *, partition_id: str | None = None, fields_only: bool = False
    ) -> dict[str, Any]:
        """Reserve marked rows and give the client one completion ID for the whole request."""
        batches = [batch for batch in batches if batch.size]
        # An empty but existing partition still owns its sampler cache.
        clear_partition = partition_id is not None and partition_id in self.partitions
        if not batches and not clear_partition:
            return {"metadata": [], "clear_id": None}

        indexes = {batch.partition_ids[0]: np.asarray(batch.global_indexes, dtype=np.intp) for batch in batches}
        self.index_manager.retain(indexes)
        self._next_clear_id += 1
        self._pending_clears[self._next_clear_id] = _PendingClear(
            indexes, partition_id if clear_partition else None, fields_only
        )
        return {"metadata": batches, "clear_id": self._next_clear_id}

    def _handle_mark_clearing_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        partition_id = params.get("partition_id")
        if partition_id is None:
            batches = self.mark_clearing(params["global_indexes"], params["partition_ids"])
        elif (partition := self._get_partition(partition_id)) is not None:
            indexes = sorted(partition.global_indexes | partition.pre_allocated_global_indexes)
            batches = self.mark_clearing(indexes, [partition_id] * len(indexes))
        else:
            batches = []
        body = self._begin_clear(batches, partition_id=partition_id)
        return self._make_response(request_msg, ZMQRequestType.MARK_CLEARING_RESPONSE, body)

    def _handle_finish_clear_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        clear_id = request_msg.body["clear_id"]
        pending = self._pending_clears.pop(clear_id, None)
        cleared = 0
        if pending is not None:
            try:
                if pending.partition_id is not None:
                    partition = self._get_partition(pending.partition_id)
                    if partition is not None and clear_id > partition.created_after_clear_id:
                        cleared = partition.total_samples_num
                        self.clear_partition(pending.partition_id)
                elif not pending.fields_only:
                    for name, indexes in pending.indexes.items():
                        cleared += self._clear_rows(name, indexes.tolist())
            finally:
                # Drop the operation's references even if another request already removed the rows.
                for indexes in pending.indexes.values():
                    self.index_manager.release(indexes)
        if cleared and self._metrics is not None:
            self._metrics.record_samples("FINISH_CLEAR", cleared)
        return self._make_response(request_msg, ZMQRequestType.FINISH_CLEAR_RESPONSE, {"cleared_samples": cleared})

    def _handle_get_consumption_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        global_index, consumption_status = self.get_consumption_status(params["partition_id"], params["task_name"])

        return self._make_response(
            request_msg,
            ZMQRequestType.CONSUMPTION_RESPONSE,
            {
                "partition_id": params["partition_id"],
                "global_index": None if global_index is None else global_index.tolist(),
                "consumption_status": None if consumption_status is None else consumption_status.numpy().tobytes(),
            },
        )

    def _handle_reset_consumption_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        partition_id = params["partition_id"]
        try:
            self.reset_consumption(partition_id, params.get("task_name"))
            success = True
            message = f"Consumption reset for partition {partition_id}"
        except Exception as e:
            success = False
            message = str(e)
        return self._make_response(
            request_msg,
            ZMQRequestType.RESET_CONSUMPTION_RESPONSE,
            {"partition_id": partition_id, "success": success, "message": message},
        )

    def _handle_get_production_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        global_index, production_status = self.get_production_status(params["partition_id"], params["data_fields"])
        return self._make_response(
            request_msg,
            ZMQRequestType.PRODUCTION_RESPONSE,
            {
                "partition_id": params["partition_id"],
                "global_index": None if global_index is None else global_index.tolist(),
                "production_status": None if production_status is None else production_status.numpy().tobytes(),
            },
        )

    def _handle_get_list_partitions_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        return self._make_response(
            request_msg,
            ZMQRequestType.LIST_PARTITIONS_RESPONSE,
            {"partition_ids": self.list_partitions()},
        )

    def _handle_kv_retrieve_meta_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        metadata = self.kv_retrieve_meta(
            keys=params["keys"],
            partition_id=params["partition_id"],
            create=params["create"],
            select_fields=params.get("select_fields"),
        )
        return self._make_response(
            request_msg,
            ZMQRequestType.KV_RETRIEVE_META_RESPONSE,
            {"metadata": metadata},
        )

    def _handle_kv_retrieve_keys_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        keys = self.kv_retrieve_keys(
            global_indexes=params["global_indexes"],
            partition_id=params["partition_id"],
        )
        return self._make_response(request_msg, ZMQRequestType.KV_RETRIEVE_KEYS_RESPONSE, {"keys": keys})

    def _handle_kv_describe_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        description = self.kv_describe(params["keys"], params["partition_id"])
        return self._make_response(request_msg, ZMQRequestType.KV_DESCRIBE_RESPONSE, description)

    def _handle_kv_exists_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        ready = self.kv_exists(keys=params["keys"], partition_id=params["partition_id"])
        return self._make_response(request_msg, ZMQRequestType.KV_EXISTS_RESPONSE, {"ready": ready})

    def _handle_kv_prepare_update_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        metadata, merge_plan = self.kv_prepare_update(params["keys"], params["partition_id"], params["fields"])
        merge_plan = serial_utils.encode_field_schema(merge_plan)
        return self._make_response(
            request_msg, ZMQRequestType.KV_PREPARE_UPDATE_RESPONSE, {"metadata": metadata, "merge_plan": merge_plan}
        )

    def _handle_kv_link_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        self.kv_link(params["keys"], params["partition_id"], params["public_keys"], params["fields"])
        return self._make_response(request_msg, ZMQRequestType.KV_LINK_RESPONSE, {})

    def _handle_link_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        metadata = self.link(
            params["global_indexes"],
            params["partition_id"],
            params["public_indexes"],
            params["fields"],
            params["data_fields"],
        )
        return self._make_response(request_msg, ZMQRequestType.LINK_RESPONSE, {"metadata": metadata})

    def _handle_check_public_write_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        # A BatchMeta put names its rows directly, so it must be refused here, before storage is written.
        self._check_public_not_linked(request_msg.body["global_indexes"])
        return self._make_response(request_msg, ZMQRequestType.CHECK_PUBLIC_WRITE_RESPONSE, {})

    def _handle_mark_unlinked_public_clearing_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        metadata, keys = self.mark_unlinked_public_clearing(request_msg.body.get("stale_keys"))
        body = self._begin_clear([metadata])
        body["keys"] = keys
        return self._make_response(request_msg, ZMQRequestType.MARK_UNLINKED_PUBLIC_CLEARING_RESPONSE, body)

    def _handle_kv_mark_clearing_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        partition_id = params["partition_id"]
        fields = params.get("fields")
        if fields is not None:
            # Field-only clears keep the row owner; drop field metadata now and hold row refs until FINISH_CLEAR.
            batches = [self.kv_clear_fields(params["keys"], partition_id, fields)]
        else:
            partition = self._get_partition(partition_id)
            indexes = (
                []
                if partition is None
                else [idx for idx in partition.kv_retrieve_indexes(params["keys"]) if idx is not None]
            )
            batches = self.mark_clearing(indexes, [partition_id] * len(indexes))
        body = self._begin_clear(batches, fields_only=fields is not None)
        return self._make_response(request_msg, ZMQRequestType.KV_MARK_CLEARING_RESPONSE, body)

    def _handle_kv_list_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        requested_partition_id = request_msg.body["partition_id"]
        partition_ids = list(self.partitions.keys()) if requested_partition_id is None else [requested_partition_id]
        message = "success"
        partition_info = {}
        for partition_id in partition_ids:
            partition = self._get_partition(partition_id)
            if partition is None:
                message = f"partition {partition_id} does not exist"
                continue
            partition_info[partition_id] = {
                key: partition.custom_meta.get(index, {}) for key, index in partition.keys_mapping.items()
            }

        return self._make_response(
            request_msg,
            ZMQRequestType.KV_LIST_RESPONSE,
            {"partition_info": partition_info, "message": message},
        )

    def _handle_save_controller_checkpoint_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        self.save_checkpoint(request_msg.body["path"])
        return self._make_response(
            request_msg,
            ZMQRequestType.SAVE_CONTROLLER_CHECKPOINT_RESPONSE,
            {"success": True},
        )

    def _handle_load_controller_checkpoint_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        self.load_checkpoint(request_msg.body["path"])
        return self._make_response(
            request_msg,
            ZMQRequestType.LOAD_CONTROLLER_CHECKPOINT_RESPONSE,
            {"success": True},
        )

    def _handle_validate_dump_schema_request(self, request_msg: ZMQMessage) -> ZMQMessage:
        params = request_msg.body
        partition = self._get_partition(params["partition_id"])
        if partition is not None:
            field_schema = serial_utils.decode_field_schema(params["field_schema"])
            partition.validate_field_schema(field_schema)
        return self._make_response(request_msg, ZMQRequestType.VALIDATE_DUMP_SCHEMA_RESPONSE, {"success": True})

    def get_zmq_server_info(self) -> ZMQServerInfo:
        """Get ZMQ server connection information."""
        return self.zmq_server_info

    def store_config(self, conf: DictConfig) -> None:
        """Store the global config of TransferQueue."""
        self.tq_config = conf
        if conf.backend.storage_backend == "SimpleStorage":
            self.index_manager.set_num_storage_units(int(conf.backend.SimpleStorage.num_data_storage_units))

    def get_config(self) -> DictConfig:
        """Retrieve the global config of TransferQueue."""
        return self.tq_config

    def save_checkpoint(self, path: str) -> None:
        """Serialize controller state directly to a file.

        Writes in-process to avoid transmitting the payload back over the
        Ray object store.

        Args:
            path: Absolute path for the output .pkl file.

        Raises:
            Exception: If serialization or file I/O fails.
        """
        try:
            state = {
                "controller_id": self.controller_id,
                "partitions": {pid: p.to_snapshot() for pid, p in self.partitions.items()},
                "index_manager": {
                    "partition_to_indexes": dict(copy.deepcopy(self.index_manager.partition_to_indexes)),
                    "reusable_indexes": list(self.index_manager.reusable_indexes),
                    "global_index_counter": self.index_manager.global_index_counter,
                    "allocated_indexes": set(self.index_manager.allocated_indexes),
                },
                "sampler": self.sampler.save_checkpoint(),
            }
            with open(path, "wb") as f:
                pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
            logger.info(f"[{self.controller_id}]: dumped to {path}")
        except Exception as e:
            raise RuntimeError(f"[{self.controller_id}]: save checkpoint failed: {e}") from e

    def load_checkpoint(self, path: str) -> None:
        """Restore controller state directly from a file.

        Args:
            path: Absolute path to a .pkl file previously written by save_checkpoint().

        Raises:
            Exception: If deserialization or file I/O fails.
        """
        try:
            with open(path, "rb") as f:
                state = pickle.load(f)

            self.controller_id = state["controller_id"]
            self.partitions = state["partitions"]

            im = state["index_manager"]
            self.index_manager.partition_to_indexes = defaultdict(set, im["partition_to_indexes"])
            self.index_manager.global_index_counter = im["global_index_counter"]
            self.index_manager.allocated_indexes = im["allocated_indexes"]
            self.index_manager.set_num_storage_units(self.index_manager.num_storage_units, im["reusable_indexes"])
            # A restored controller starts with row ownership only. RPCs belong to the old state.
            for partition in self.partitions.values():
                partition.created_after_clear_id = self._next_clear_id
            self.index_manager._refs = np.zeros(im["global_index_counter"], dtype=np.uint16)
            self.index_manager._refs[np.fromiter(im["allocated_indexes"], dtype=np.intp)] = 1
            self._pending_clears.clear()

            self.sampler.load_checkpoint(state["sampler"])

            logger.info(f"[{self.controller_id}]: restored from {path}")
        except Exception as e:
            raise RuntimeError(f"[{self.controller_id}]: load checkpoint failed: {e}") from e

    def register_sampler(
        self,
        sampler: BaseSampler | type[BaseSampler] | str | None = SequentialSampler,
    ) -> None:
        """Register a sampler instance, subclass, built-in name, or ``None`` after initialization.

        Args:
            sampler: Sampler instance, subclass, built-in name, or ``None`` (defaults to ``SequentialSampler``).
        """
        self.sampler = resolve_sampler(sampler)

    # ==================== Metrics API ====================

    def _build_metrics_snapshot(self) -> dict:
        """Build a plain-dict snapshot of controller state for the metrics exporter.

        The snapshot contains only primitive / dict values — no references to
        live controller objects — so the metrics thread can read it safely.
        """
        partitions_data: dict = {}
        for pid, partition in list(self.partitions.items()):
            try:
                stats = partition.get_statistics()
                # Build per-task production statistics from registered tasks.
                # Always emit an "all" entry so production progress is visible
                # even before any consumer tasks are registered.
                production_statistics: dict = {}
                if "production_progress" in stats:
                    production_statistics["all"] = {
                        "production_progress": stats["production_progress"],
                    }
                for task_name in stats.get("registered_tasks", []):
                    production_statistics[task_name] = {
                        "production_progress": stats.get("production_progress", 0),
                    }
                partitions_data[pid] = {
                    "total_samples_num": stats["total_samples_num"],
                    "production_statistics": production_statistics,
                    "consumption_statistics": {
                        task_name: {"consumption_progress": cstats.get("consumption_progress", 0)}
                        for task_name, cstats in stats.get("consumption_statistics", {}).items()
                    },
                }
            except Exception:
                pass

        return {
            "partitions": partitions_data,
            "global_index_allocated": len(self.index_manager.allocated_indexes),
            "global_index_reusable": len(self.index_manager.reusable_indexes),
        }

    def _push_metrics_snapshot(self) -> None:
        """Push a fresh metrics snapshot to the exporter (called from controller threads)."""
        if self._metrics is None:
            return
        try:
            snapshot = self._build_metrics_snapshot()
            self._metrics.update_controller_snapshot(snapshot)
        except Exception as e:
            logger.debug(f"[{self.controller_id}]: Failed to push metrics snapshot: {e}")

    def start_metrics(self, port: int = 0) -> str:
        """Initialize and start the Prometheus metrics exporter.

        This creates a ``TQMetricsExporter``, starts an HTTP ``/metrics``
        endpoint and a background collection thread.  The method is safe
        to call multiple times -- subsequent calls return the existing endpoint.

        Args:
            port: HTTP port for the /metrics endpoint (0 = auto-assign).

        Returns:
            The metrics endpoint address in ``host:port`` format.
        """
        if self._metrics is not None:
            return self._metrics_endpoint
        from transfer_queue.metrics import TQMetricsExporter

        # Lend the controller's context rather than let the exporter build a second one.
        self._metrics = TQMetricsExporter(zmq_context=self.zmq_context)
        self._metrics_endpoint = self._metrics.start(node_ip=self._node_ip, port=port)
        self._metrics_snapshot_thread = Thread(
            target=self._metrics_snapshot_loop,
            name="TQMetricsSnapshotThread",
            daemon=True,
        )
        self._metrics_snapshot_thread.start()
        logger.info(f"[{self.controller_id}]: Prometheus metrics exporter started on {self._metrics_endpoint}")
        return self._metrics_endpoint

    def _metrics_snapshot_loop(self) -> None:
        """Periodically push a metrics snapshot to the exporter."""
        from transfer_queue.metrics import TQ_METRICS_COLLECT_INTERVAL

        while not self._shutdown_event.is_set():
            self._push_metrics_snapshot()
            time.sleep(TQ_METRICS_COLLECT_INTERVAL)

    def register_storage_units_for_metrics(self, storage_unit_infos: dict) -> None:
        """Register storage unit ZMQ endpoints so the metrics collector can query them.

        Args:
            storage_unit_infos: Mapping of storage unit names/IDs to ``ZMQServerInfo``.
        """
        if self._metrics is not None:
            self._metrics.register_storage_units(storage_unit_infos)

    def shutdown(self) -> None:
        """Stop request processing and release controller ZMQ sockets."""
        self._shutdown_event.set()
        if self.wait_connection_thread.is_alive():
            self.wait_connection_thread.join()
        if self.process_request_thread.is_alive():
            self.process_request_thread.join()
        if not self.handshake_socket.closed:
            self.handshake_socket.close(linger=0)
        if not self.request_handle_socket.closed:
            self.request_handle_socket.close(linger=0)
        if self._metrics is None and not self.zmq_context.closed:
            self.zmq_context.term()
