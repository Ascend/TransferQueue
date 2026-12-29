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

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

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


def validate_aux_store_config(config: DictConfig) -> None:
    if not isinstance(config, DictConfig):
        raise ValueError("aux_object_store must be a mapping")
    for name in ("object_store", "restore_key_prefix"):
        value = config.get(name)
        if not isinstance(value, str) or not value:
            raise ValueError(f"aux_object_store.{name} must be a non-empty string")
    if not isinstance(config.get("extra_config"), DictConfig):
        raise ValueError("aux_object_store.extra_config must be a mapping")


class AuxClientState:
    """Client-local lazy object-store connection, reader pool, and cached slot schemas."""

    def __init__(self, config: DictConfig, client_id: str) -> None:
        self.config = config
        self.client_id = client_id
        self._store: VllmAuxStoreAdapter | None = None
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self.field_schema_cache: dict[str, dict[str, _CachedFieldSchema]] = {}

    def get_store(self) -> VllmAuxStoreAdapter:
        if self._store is None:
            with self._lock:
                if self._store is None:
                    self._store = create_aux_store_adapter(self.config.object_store, self.config.extra_config)
        return self._store

    def get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"{self.client_id}-aux")
        return self._executor

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

        if self._store is not None:
            try:
                self._store.close()
            except Exception as e:
                logger.warning(f"[{self.client_id}]: Error closing aux object store: {e}")
            finally:
                self._store = None
        self.field_schema_cache.clear()


def validate_aux_put(data: TensorDict) -> bool:
    """Reject conflicting inline fields and return whether the batch contains references."""
    data_fields = data.keys()
    has_aux = False
    for slot, fields in _SLOT_TO_FIELDS.items():
        if slot not in data_fields:
            continue
        has_aux = True
        for field in fields:
            if field in data_fields:
                raise ValueError(f"Cannot provide both {slot!r} and {field!r} in the same put.")
    return has_aux


def strip_virtual_fields(metadata: BatchMeta) -> BatchMeta:
    physical_fields = [field for field in metadata.field_names if field not in AUX_SLOTS]
    return metadata.select_fields(physical_fields) if len(physical_fields) != len(metadata.field_names) else metadata


def expand_clear_fields(fields: list[str]) -> list[str]:
    field_set = set(fields)
    extra_slots = []
    for slot, names in _SLOT_TO_FIELDS.items():
        if slot in field_set:
            continue
        overlap = field_set.intersection(names)
        if overlap:
            if len(overlap) != len(names):
                raise ValueError(f"Fields {list(names)} share auxiliary slot {slot!r} and must be cleared together.")
            extra_slots.append(slot)
    return list(dict.fromkeys([*fields, *extra_slots])) if extra_slots else list(fields)


def map_exists_fields(ready: dict[str, list[str]]) -> dict[str, list[str]]:
    resolved_fields_by_key = {}
    for key, stored_fields in ready.items():
        tq_field_names: set[str] = set()
        for name in stored_fields:
            tq_field_names.update(_SLOT_TO_FIELDS.get(name, (name,)))
        resolved_fields_by_key[key] = sorted(tq_field_names)
    return resolved_fields_by_key


async def put_with_aux(
    client: AsyncTransferQueueClient,
    data: TensorDict,
    metadata: BatchMeta,
    *,
    data_parser: Callable[[Any], Any] | None = None,
) -> BatchMeta:
    """Write ordinary columns first, then publish references and finally the sample tags."""
    data_fields = data.keys()
    slot_schema = {slot: dict(AUX_VIRTUAL_FIELD_SCHEMA) for slot in AUX_SLOTS if slot in data_fields}
    resolved_schema = _resolved_field_schema(slot_schema)
    linked = sorted({name for links in metadata._links for name in links if name in resolved_schema})
    if linked:
        raise ValueError(
            f"fields {linked} are linked by kv_link on some samples; leave them out of the put, "
            "or kv_clear those fields first to store private values"
        )

    # Encode all references before the first storage write.
    ref_metadata_by_index: dict[int, dict[str, Any]] = {index: {} for index in metadata.global_indexes}
    for slot in slot_schema:
        slot_refs = data.get(slot).tolist()
        for global_index, ref in zip(metadata.global_indexes, slot_refs, strict=True):
            ref_metadata_by_index[global_index][slot] = ref.to_meta()

    regular_fields = [field for field in data_fields if field not in slot_schema]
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
        custom_backend_meta=ref_metadata_by_index,
        ready=True,
    )
    for global_index, row in zip(metadata.global_indexes, metadata._custom_backend_meta, strict=True):
        row.update(ref_metadata_by_index[global_index])

    await client.async_set_custom_meta(metadata, _validate_tags=False)
    logger.debug(
        f"[{client.client_id}]: partition {partition_id} put {metadata.size} samples with aux refs successfully."
    )

    for slot in slot_schema:
        metadata.field_schema.pop(slot, None)
    if regular_data is not None:
        metadata = metadata.add_fields(regular_data)
    return metadata.apply_field_schema(resolved_schema, set_all_ready=True)


def _resolved_field_schema(slots: Iterable[str]) -> dict[str, dict[str, Any]]:
    return {name: dict(AUX_VIRTUAL_FIELD_SCHEMA) for slot in slots for name in _SLOT_TO_FIELDS[slot]}


def normalize_kv_meta(metadata: BatchMeta) -> BatchMeta:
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


def _read_slot_sync(
    aux_state: AuxClientState,
    slot: str,
    selected_fields: list[AuxField],
    refs: list[AuxRef],
) -> dict[str, torch.Tensor]:
    vllm_fields = [field.vllm_name for field in selected_fields]
    spans_list = [ref.to_spans() for ref in refs if not ref.is_empty]
    schemas = aux_state.field_schema_cache.setdefault(slot, {})

    rows_from_store = []
    if not all(name in schemas for name in vllm_fields):
        # A padding-only first batch still needs the trailing dimensions of each field.
        probed_rows = aux_state.get_store().read_fields_batch(spans_list or [[refs[0].probe_span()]], vllm_fields)
        for name in vllm_fields:
            tensor = probed_rows[0][name]
            schemas[name] = _CachedFieldSchema(tuple(tensor.shape[1:]), tensor.dtype)
        if spans_list:
            rows_from_store = probed_rows

    lengths = [ref.seq_len for ref in refs]
    offsets = torch.tensor([0, *lengths], dtype=torch.int64, device="cpu").cumsum(0)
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
        for sample, ref in zip(buffer.split(lengths), refs, strict=True):
            if ref.is_empty:
                sample.zero_()
                continue
            start, end = ref.span_bounds
            if start > 0:
                sample[:start].zero_()
            if end < ref.seq_len:
                sample[end:].zero_()
            targets.append(sample[start:end])

        if can_read_directly:
            for row, target in zip(direct_targets, targets, strict=True):
                row[field.vllm_name] = target if schema.vllm_dtype == tq_dtype else target.view(schema.vllm_dtype)
        else:
            for row, target in zip(rows_from_store, targets, strict=True):
                target.copy_(row[field.vllm_name])

    if direct_targets:
        aux_state.get_store().read_fields_batch(spans_list, vllm_fields, out=direct_targets)

    return {name: torch.nested.nested_tensor_from_jagged(buffer, offsets=offsets) for name, buffer in buffers.items()}


async def get_with_aux(
    aux_state: AuxClientState,
    metadata: BatchMeta,
    get_regular: Callable[[BatchMeta], Awaitable[TensorDict]],
) -> TensorDict:
    """Read auxiliary fields concurrently with the ordinary storage columns."""
    raw_refs: dict[str, list[AuxRef]] = {}
    slot_requests = []
    aux_fields: set[str] = set()
    for slot, fields in AUX_SLOTS.items():
        # select_fields keeps backend metadata even when the caller only requests ordinary fields.
        selected_fields = [field for field in fields if field.tq_name in metadata.field_schema]
        raw_refs_requested = slot in metadata.field_schema
        if not selected_fields and not raw_refs_requested:
            continue

        refs = [AuxRef.from_meta(row[slot]) for row in metadata._custom_backend_meta if slot in row]
        if not refs and not raw_refs_requested:
            # A same-named physical field, e.g. inline routed_experts when only teachers use AuxOutput.
            continue
        if len(refs) != metadata.size:
            missing_ref_indexes = [
                index
                for index, row in zip(metadata.global_indexes, metadata._custom_backend_meta, strict=True)
                if slot not in row
            ]
            raise ValueError(
                f"{len(missing_ref_indexes)}/{metadata.size} rows have no {slot!r} AuxRef "
                f"(global indexes {missing_ref_indexes[:8]}); "
                "a batch cannot mix AuxRef and inline rows, put AuxRef.zero_like() for rows without aux output"
            )

        if raw_refs_requested:
            raw_refs[slot] = refs
            aux_fields.add(slot)
        if selected_fields:
            slot_requests.append((slot, selected_fields, refs))
            aux_fields.update(field.tq_name for field in selected_fields)

    if not aux_fields:
        return await get_regular(metadata)

    regular_fields = [field for field in metadata.field_names if field not in aux_fields]
    regular_read = get_regular(metadata.select_fields(regular_fields)) if regular_fields else None

    # Validate every slot before starting any blocking reads in the executor.
    loop = asyncio.get_running_loop()
    slot_reads = [
        loop.run_in_executor(aux_state.get_executor(), _read_slot_sync, aux_state, slot, fields, refs)
        for slot, fields, refs in slot_requests
    ]
    if regular_read is not None:
        results, *slot_dicts = await asyncio.gather(regular_read, *slot_reads)
    else:
        results = TensorDict({}, batch_size=[metadata.size])
        slot_dicts = await asyncio.gather(*slot_reads)

    for field_map in slot_dicts:
        for field, tensor in field_map.items():
            results[field] = tensor
    for slot, refs in raw_refs.items():
        results[slot] = NonTensorStack(*refs)
    return results
