# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Client-side KV read, write, and metadata operations for auxiliary references."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable, Iterable
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from omegaconf import DictConfig
from tensordict import NonTensorStack, TensorDict

from transfer_queue.aux_output.adapter import VllmAuxStoreAdapter, create_aux_store_adapter
from transfer_queue.aux_output.ref import AUX_SLOTS, AUX_VIRTUAL_FIELD_SCHEMA, AuxField, AuxRef
from transfer_queue.metadata import BatchMeta
from transfer_queue.utils.common import TQ_NUM_THREADS, limit_pytorch_auto_parallel_threads
from transfer_queue.utils.logging_utils import get_logger

if TYPE_CHECKING:
    from transfer_queue.client import AsyncTransferQueueClient

logger = get_logger(__name__)

_SLOT_TO_FIELDS = {slot: tuple(field.tq_name for field in fields) for slot, fields in AUX_SLOTS.items()}


class _CachedFieldSchema(NamedTuple):
    tail_shape: tuple[int, ...]
    vllm_dtype: torch.dtype


class AuxClientState:
    """Client-local lazy object-store connection and cached slot schemas."""

    def __init__(self, config: DictConfig, client_id: str) -> None:
        self.config = config
        self.client_id = client_id
        self._store: VllmAuxStoreAdapter | None = None
        self._lock = threading.Lock()
        self.field_schema_cache: dict[str, dict[str, _CachedFieldSchema]] = {}

    def get_store(self) -> VllmAuxStoreAdapter:
        """Lazily connect and return the configured store adapter."""
        if self._store is None:
            with self._lock:
                if self._store is None:
                    self._store = create_aux_store_adapter(
                        self.config.object_store, self.config.object_store_extra_config
                    )
        return self._store

    def close(self) -> None:
        """Close the object-store client if opened."""
        if self._store is not None:
            try:
                self._store.close()
            except Exception as error:
                logger.warning(f"[{self.client_id}]: Error closing aux object store: {error}")
            finally:
                self._store = None
        self.field_schema_cache.clear()


def strip_virtual_fields(metadata: BatchMeta) -> BatchMeta:
    """Remove virtual auxiliary slots before clearing physical storage backends."""
    physical_fields = [field_name for field_name in metadata.field_names if field_name not in AUX_SLOTS]
    return metadata.select_fields(physical_fields) if len(physical_fields) != len(metadata.field_names) else metadata


def expand_clear_fields(fields: list[str]) -> list[str]:
    """Include backing virtual slots when all resolved fields of a slot are cleared."""
    field_set = set(fields)
    extra_slots = [
        slot for slot, names in _SLOT_TO_FIELDS.items() if slot not in field_set and field_set.issuperset(names)
    ]
    return [*fields, *extra_slots]


def map_exists_fields(ready: dict[str, list[str]]) -> dict[str, list[str]]:
    """Expand stored virtual slot names into their resolved TransferQueue field names."""
    return {
        key: sorted({tq_name for name in stored_fields for tq_name in _SLOT_TO_FIELDS.get(name, (name,))})
        for key, stored_fields in ready.items()
    }


def _resolved_field_schema(slots: Iterable[str]) -> dict[str, dict[str, Any]]:
    return {name: dict(AUX_VIRTUAL_FIELD_SCHEMA) for slot in slots for name in _SLOT_TO_FIELDS[slot]}


def normalize_kv_meta(metadata: BatchMeta) -> BatchMeta:
    """Replace virtual slot schemas in ``metadata`` with resolved TransferQueue field schemas."""
    if metadata.size == 0:
        return metadata

    slots = [slot for slot in AUX_SLOTS if slot in metadata.field_schema]
    if slots:
        # A read must preserve readiness and links, unlike apply_field_schema on a write.
        for slot in slots:
            del metadata.field_schema[slot]
        metadata.field_schema.update(_resolved_field_schema(slots))
        metadata._field_names = sorted(metadata.field_schema)
    return metadata


async def put_with_aux(
    client: AsyncTransferQueueClient,
    data: TensorDict,
    metadata: BatchMeta,
    *,
    data_parser: Callable[[Any], Any] | None = None,
) -> BatchMeta:
    """Write physical columns first, then publish auxiliary references and sample tags."""
    data_fields = data.keys()
    slot_schema = {slot: dict(AUX_VIRTUAL_FIELD_SCHEMA) for slot in AUX_SLOTS if slot in data_fields}

    # Encode all references before the first storage write.
    reference_metadata_by_index: dict[int, dict[str, Any]] = {index: {} for index in metadata.global_indexes}
    for slot in slot_schema:
        for global_index, reference in zip(metadata.global_indexes, data.get(slot).tolist(), strict=True):
            reference_metadata_by_index[global_index][slot] = reference.to_meta()

    regular_fields = [field_name for field_name in data_fields if field_name not in slot_schema]
    regular_data = data.select(*regular_fields) if regular_fields else None
    if regular_data is not None:
        with limit_pytorch_auto_parallel_threads(
            target_num_threads=TQ_NUM_THREADS, info=f"[{client.client_id}] async_put"
        ):
            await client.storage_manager.put_data(regular_data, metadata, data_parser=data_parser)

    partition_id = metadata.partition_ids[0]
    await client.storage_manager.notify_data_update(
        partition_id,
        metadata.global_indexes,
        slot_schema,
        custom_backend_meta=reference_metadata_by_index,
        ready=True,
    )
    for global_index, row_metadata in zip(metadata.global_indexes, metadata._custom_backend_meta, strict=True):
        row_metadata.update(reference_metadata_by_index[global_index])

    await client.async_set_custom_meta(metadata, _validate_tags=False)
    logger.debug(
        f"[{client.client_id}]: partition {partition_id} put {metadata.size} samples with aux refs successfully."
    )

    for slot in slot_schema:
        metadata.field_schema.pop(slot, None)
    if regular_data is not None:
        metadata = metadata.add_fields(regular_data)
    return metadata.apply_field_schema(_resolved_field_schema(slot_schema), set_all_ready=True)


def _read_slot_sync(
    aux_state: AuxClientState,
    slot: str,
    selected_fields: list[AuxField],
    refs: list[AuxRef],
) -> dict[str, torch.Tensor]:
    vllm_fields = [field.vllm_name for field in selected_fields]
    spans_by_row = [reference.to_spans() for reference in refs]
    spans_list = [spans for spans in spans_by_row if spans]
    schemas = aux_state.field_schema_cache.setdefault(slot, {})

    rows_from_store: list[dict[str, torch.Tensor]] = []
    if not all(field_name in schemas for field_name in vllm_fields):
        # A padding-only first batch still needs the trailing dimensions of each field.
        probed_rows = aux_state.get_store().read_fields_batch(spans_list or [[refs[0].probe_span()]], vllm_fields)
        for field_name in vllm_fields:
            tensor = probed_rows[0][field_name]
            schemas[field_name] = _CachedFieldSchema(tuple(tensor.shape[1:]), tensor.dtype)
        if spans_list:
            rows_from_store = probed_rows

    sequence_lengths = [reference.seq_len for reference in refs]
    offsets = torch.tensor([0, *sequence_lengths], dtype=torch.int64, device="cpu").cumsum(0)
    total_tokens = int(offsets[-1].item())

    can_read_directly = not rows_from_store and all(
        field.tq_dtype is None
        or schemas[field.vllm_name].vllm_dtype == field.tq_dtype
        or (schemas[field.vllm_name].vllm_dtype == torch.uint16 and field.tq_dtype == torch.int16)
        for field in selected_fields
    )
    if spans_list and not can_read_directly and not rows_from_store:
        rows_from_store = aux_state.get_store().read_fields_batch(spans_list, vllm_fields)

    buffers: dict[str, torch.Tensor] = {}
    direct_targets: list[dict[str, torch.Tensor]] = [{} for _ in spans_list] if can_read_directly else []
    for field in selected_fields:
        schema = schemas[field.vllm_name]
        tq_dtype = field.tq_dtype or schema.vllm_dtype
        buffer = torch.empty((total_tokens, *schema.tail_shape), dtype=tq_dtype, device="cpu")
        buffers[field.tq_name] = buffer
        targets = []
        for sample, reference, spans in zip(buffer.split(sequence_lengths), refs, spans_by_row, strict=True):
            if not spans:
                sample.zero_()
                continue
            start, end = spans[0][1], spans[-1][2]
            if start > 0:
                sample[:start].zero_()
            if end < reference.seq_len:
                sample[end:].zero_()
            targets.append(sample[start:end])

        if can_read_directly:
            for target_row, target in zip(direct_targets, targets, strict=True):
                target_view = target if schema.vllm_dtype == tq_dtype else target.view(schema.vllm_dtype)
                target_row[field.vllm_name] = target_view
        else:
            for source_row, target in zip(rows_from_store, targets, strict=True):
                target.copy_(source_row[field.vllm_name])

    if direct_targets:
        aux_state.get_store().read_fields_batch(spans_list, vllm_fields, out=direct_targets)

    return {
        field_name: torch.nested.nested_tensor_from_jagged(buffer, offsets=offsets)
        for field_name, buffer in buffers.items()
    }


async def get_with_aux(
    aux_state: AuxClientState,
    metadata: BatchMeta,
    get_regular: Callable[[BatchMeta], Awaitable[TensorDict]],
) -> TensorDict:
    """Read auxiliary fields concurrently with regular storage columns."""
    raw_references: dict[str, list[AuxRef]] = {}
    slot_requests = []
    aux_fields: set[str] = set()
    for slot, fields in AUX_SLOTS.items():
        selected_fields = [field for field in fields if field.tq_name in metadata.field_schema]
        raw_references_requested = slot in metadata.field_schema
        if not selected_fields and not raw_references_requested:
            continue

        references = [
            AuxRef.from_meta(row_metadata[slot])
            for row_metadata in metadata._custom_backend_meta
            if slot in row_metadata
        ]
        if not references and not raw_references_requested:
            continue
        if len(references) != metadata.size:
            raise ValueError(f"Cannot mix {slot!r} AuxRef and inline rows in the same batch.")

        if raw_references_requested:
            raw_references[slot] = references
            aux_fields.add(slot)
        if selected_fields:
            slot_requests.append((slot, selected_fields, references))
            aux_fields.update(field.tq_name for field in selected_fields)

    if not aux_fields:
        return await get_regular(metadata)

    regular_fields = [field_name for field_name in metadata.field_names if field_name not in aux_fields]
    regular_read = get_regular(metadata.select_fields(regular_fields)) if regular_fields else None

    slot_reads = [
        asyncio.to_thread(_read_slot_sync, aux_state, slot, fields, references)
        for slot, fields, references in slot_requests
    ]
    if regular_read is not None:
        results, *slot_dicts = await asyncio.gather(regular_read, *slot_reads)
    else:
        results = TensorDict({}, batch_size=[metadata.size])
        slot_dicts = await asyncio.gather(*slot_reads)

    for field_map in slot_dicts:
        for field_name, tensor in field_map.items():
            results[field_name] = tensor
    for slot, references in raw_references.items():
        results[slot] = NonTensorStack(*references)
    return results
