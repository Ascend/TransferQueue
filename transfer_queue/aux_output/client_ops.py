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
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

import torch
from omegaconf import DictConfig, OmegaConf
from tensordict import NonTensorData, NonTensorStack, TensorDict

from transfer_queue.aux_output.adapter import AuxStoreAdapter, create_aux_store_adapter
from transfer_queue.aux_output.ref import (
    AUX_SLOTS,
    AUX_SPECS,
    AUX_VIRTUAL_FIELD_SCHEMA,
    AuxField,
    AuxRef,
)
from transfer_queue.metadata import BatchMeta
from transfer_queue.utils.common import TQ_NUM_THREADS, limit_pytorch_auto_parallel_threads
from transfer_queue.utils.logging_utils import get_logger

if TYPE_CHECKING:
    from transfer_queue.client import AsyncTransferQueueClient

logger = get_logger(__name__)

_SLOT_TO_FIELDS = {spec.slot: tuple(field.field_name for field in spec.fields) for spec in AUX_SPECS}


class _CachedFieldSchema(NamedTuple):
    tail_shape: tuple[int, ...]
    src_dtype: torch.dtype


def normalize_aux_store_config(cfg: Any) -> dict[str, Any] | None:
    if cfg is None:
        return None
    if isinstance(cfg, DictConfig):
        cfg = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(cfg, Mapping) or not isinstance(cfg.get("object_store"), str) or not cfg["object_store"]:
        raise ValueError("aux_object_store must be a mapping with a non-empty 'object_store' string")
    extra_config = cfg.get("extra_config") or {}
    if not isinstance(extra_config, Mapping):
        raise ValueError("aux_object_store.extra_config must be a mapping")
    restore_prefix = cfg.get("restore_key_prefix") or "aux-ckpt/@ckpt:"
    return {
        "object_store": cfg["object_store"],
        "extra_config": dict(extra_config),
        "restore_key_prefix": str(restore_prefix),
    }


class AuxClientState:
    """Client-local lazy object-store connection, reader pool, and cached slot schemas."""

    def __init__(self, config: dict[str, Any], client_id: str) -> None:
        self.config = config
        self.client_id = client_id
        self._store: AuxStoreAdapter | None = None
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self.slot_specs: dict[str, dict[str, _CachedFieldSchema]] = {}

    @classmethod
    def from_config(cls, cfg: Any, client_id: str) -> AuxClientState | None:
        normalized = normalize_aux_store_config(cfg)
        return None if normalized is None else cls(normalized, client_id)

    def get_store(self) -> AuxStoreAdapter:
        if self._store is None:
            with self._lock:
                if self._store is None:
                    self._store = create_aux_store_adapter(self.config["object_store"], self.config["extra_config"])
        return self._store

    def get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            with self._lock:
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
        self.slot_specs.clear()


def _extract_aux_refs(column: Any) -> list[AuxRef]:
    items = column.tolist() if isinstance(column, NonTensorStack) else column
    return [item.data if isinstance(item, NonTensorData) else item for item in items]


def prepare_aux_put(data: TensorDict) -> bool:
    data_fields = set(data.keys())
    for slot, fields in _SLOT_TO_FIELDS.items():
        if slot not in data_fields:
            continue
        for field in fields:
            if field in data_fields:
                raise ValueError(f"Cannot provide both {slot!r} and {field!r} in the same put.")
    return bool(data_fields & AUX_SLOTS)


def strip_virtual_fields(metadata: BatchMeta) -> BatchMeta:
    physical_fields = [field for field in metadata.field_names if field not in AUX_SLOTS]
    return metadata.select_fields(physical_fields) if len(physical_fields) != len(metadata.field_names) else metadata


def expand_clear_fields(fields: list[str]) -> list[str]:
    extra_slots = [
        slot for slot, names in _SLOT_TO_FIELDS.items() if slot not in fields and set(names).issubset(fields)
    ]
    return list(dict.fromkeys([*fields, *extra_slots])) if extra_slots else list(fields)


def map_exists_fields(ready: dict[str, list[str]]) -> dict[str, list[str]]:
    return {
        key: sorted({out_field for field in fields for out_field in _SLOT_TO_FIELDS.get(field, (field,))})
        for key, fields in ready.items()
    }


async def put_with_aux(
    client: AsyncTransferQueueClient,
    data: TensorDict,
    metadata: BatchMeta,
    *,
    data_parser: Callable[[Any, Any], Any] | None = None,
) -> BatchMeta:
    present_slots = [slot for slot in _SLOT_TO_FIELDS if slot in data.keys()]
    resolved_schema = {
        field: dict(AUX_VIRTUAL_FIELD_SCHEMA) for slot in present_slots for field in _SLOT_TO_FIELDS[slot]
    }
    linked = sorted(field for field in resolved_schema if any(field in links for links in metadata._links))
    if linked:
        raise ValueError(
            f"fields {linked} are linked by kv_link on some samples; leave them out of the put, "
            "or kv_clear those fields first to store private values"
        )

    aux_backend_meta: dict[int, dict[str, Any]] = {global_idx: {} for global_idx in metadata.global_indexes}
    slot_schema: dict[str, dict[str, Any]] = {}
    for slot in present_slots:
        slot_schema[slot] = dict(AUX_VIRTUAL_FIELD_SCHEMA)
        for global_idx, ref in zip(metadata.global_indexes, _extract_aux_refs(data[slot]), strict=True):
            aux_backend_meta[global_idx][slot] = ref.to_meta()

    regular_fields = [field for field in data.keys() if field not in AUX_SLOTS]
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
        custom_backend_meta=aux_backend_meta,
        ready=True,
    )
    for row_idx, global_idx in enumerate(metadata.global_indexes):
        metadata._custom_backend_meta[row_idx].update(aux_backend_meta[global_idx])

    await client.async_set_custom_meta(metadata, _validate_tags=False)
    logger.debug(
        f"[{client.client_id}]: partition {partition_id} put {metadata.size} samples with aux refs successfully."
    )

    for slot in present_slots:
        metadata.field_schema.pop(slot, None)
    if regular_data is not None:
        metadata = metadata.add_fields(regular_data)
    return metadata.apply_field_schema(resolved_schema, set_all_ready=True)


def normalize_kv_meta(metadata: BatchMeta) -> BatchMeta:
    if metadata.size == 0:
        return metadata

    schema_updated = False
    for slot, fields in _SLOT_TO_FIELDS.items():
        if slot in metadata.field_schema:
            metadata.field_schema.pop(slot)
            for field in fields:
                metadata.field_schema[field] = dict(AUX_VIRTUAL_FIELD_SCHEMA)
            schema_updated = True

    if schema_updated:
        metadata._field_names = sorted(metadata.field_schema.keys())
    return metadata


async def _get_regular_data(
    client: AsyncTransferQueueClient,
    metadata: BatchMeta,
    data_parser: Callable[[Any, Any], Any] | None = None,
    parser_args: list | None = None,
) -> TensorDict:
    if data_parser is None:
        return await client.storage_manager.get_data(metadata)
    return await client.storage_manager.get_data(metadata, data_parser=data_parser, parser_args=parser_args)


def _can_direct_out(src_dtype: torch.dtype, target_dtype: torch.dtype) -> bool:
    return src_dtype == target_dtype or (src_dtype == torch.uint16 and target_dtype == torch.int16)


def _cache_slot_schemas(
    aux_state: AuxClientState,
    slot: str,
    sample_fields: Mapping[str, torch.Tensor],
    source_fields: list[str],
) -> dict[str, _CachedFieldSchema]:
    slot_cache = aux_state.slot_specs.setdefault(slot, {})
    for source_field in source_fields:
        tensor = sample_fields[source_field]
        slot_cache[source_field] = _CachedFieldSchema(tuple(tensor.shape[1:]), tensor.dtype)
    return slot_cache


def _zero_uncovered_regions(
    views_by_field: Mapping[str, tuple[torch.Tensor, ...]],
    selected_fields: list[str],
    lengths: list[int],
    active_positions: list[int],
    bounds_list: list[tuple[int, int]],
) -> None:
    for sample_idx, (span_start, span_end) in zip(active_positions, bounds_list, strict=True):
        for field in selected_fields:
            sample_view = views_by_field[field][sample_idx]
            if span_start > 0:
                sample_view[:span_start].zero_()
            if span_end < lengths[sample_idx]:
                sample_view[span_end:].zero_()
    if len(active_positions) < len(lengths):
        active_set = set(active_positions)
        for sample_idx in range(len(lengths)):
            if sample_idx not in active_set:
                for field in selected_fields:
                    views_by_field[field][sample_idx].zero_()


def _read_slot_sync(
    aux_state: AuxClientState,
    slot: str,
    selected: list[AuxField],
    refs: list[AuxRef],
) -> dict[str, torch.Tensor]:
    selected_fields = [sel.field_name for sel in selected]
    source_fields = [sel.source_field for sel in selected]

    lengths = [ref.seq_len for ref in refs]
    offsets = torch.tensor([0, *lengths], dtype=torch.int64, device="cpu").cumsum(0)
    total_tokens = int(offsets[-1].item())

    active_positions: list[int] = []
    spans_list: list[list[tuple[str, int, int]]] = []
    bounds_list: list[tuple[int, int]] = []
    for sample_idx, ref in enumerate(refs):
        if not ref.is_empty:
            active_positions.append(sample_idx)
            spans_list.append(ref.to_spans())
            bounds_list.append(ref.span_bounds)

    batch_res = None
    slot_cache = aux_state.slot_specs.get(slot)
    has_cached_spec = slot_cache is not None and all(sel.source_field in slot_cache for sel in selected)
    can_direct = (
        bool(active_positions)
        and has_cached_spec
        and all(_can_direct_out(slot_cache[sel.source_field].src_dtype, sel.target_dtype) for sel in selected)  # type: ignore[index]
    )

    if active_positions or not has_cached_spec:
        store = aux_state.get_store()
        if not active_positions:
            probe_ref = next((ref for ref in refs if ref.segs), None)
            if probe_ref is None:
                raise RuntimeError(f"Cannot infer schema for empty {slot!r} batch without a probe block")
            probe_res = store.read_fields_batch([[probe_ref.probe_span()]], source_fields)
            slot_cache = _cache_slot_schemas(aux_state, slot, probe_res[0], source_fields)
        elif not can_direct:
            batch_res = store.read_fields_batch(spans_list, source_fields)
            slot_cache = _cache_slot_schemas(aux_state, slot, batch_res[0], source_fields)

    assert slot_cache is not None
    flat_buffers: dict[str, torch.Tensor] = {}
    views_by_field: dict[str, tuple[torch.Tensor, ...]] = {}
    for sel in selected:
        tail_shape = slot_cache[sel.source_field].tail_shape
        if not active_positions:
            flat_buffers[sel.field_name] = torch.zeros(
                (total_tokens, *tail_shape), dtype=sel.target_dtype, device="cpu"
            )
        else:
            flat_buffers[sel.field_name] = torch.empty(
                (total_tokens, *tail_shape), dtype=sel.target_dtype, device="cpu"
            )
            views_by_field[sel.field_name] = flat_buffers[sel.field_name].split(lengths)

    if active_positions:
        if can_direct:
            direct_targets: list[dict[str, torch.Tensor]] = []
            for sample_idx, (span_start, span_end) in zip(active_positions, bounds_list, strict=True):
                target_row: dict[str, torch.Tensor] = {}
                for sel in selected:
                    slice_view = views_by_field[sel.field_name][sample_idx][span_start:span_end]
                    src_dtype = slot_cache[sel.source_field].src_dtype
                    target_row[sel.source_field] = (
                        slice_view if src_dtype == sel.target_dtype else slice_view.view(src_dtype)
                    )
                direct_targets.append(target_row)
            store.read_fields_batch(spans_list, source_fields, out=direct_targets)
        else:
            assert batch_res is not None
            for sample_idx, (span_start, span_end), fields_dict in zip(
                active_positions, bounds_list, batch_res, strict=True
            ):
                for sel in selected:
                    views_by_field[sel.field_name][sample_idx][span_start:span_end].copy_(fields_dict[sel.source_field])

        _zero_uncovered_regions(views_by_field, selected_fields, lengths, active_positions, bounds_list)

    return {
        field: torch.nested.nested_tensor_from_jagged(flat_buffers[field], offsets=offsets) for field in selected_fields
    }


async def _read_aux_slot(
    client: AsyncTransferQueueClient,
    metadata: BatchMeta,
    slot: str,
    selected: list[AuxField],
) -> dict[str, torch.Tensor]:
    aux_state = client._aux
    assert aux_state is not None
    refs = [AuxRef.from_meta(backend_meta[slot]) for backend_meta in metadata._custom_backend_meta]
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(aux_state.get_executor(), _read_slot_sync, aux_state, slot, selected, refs)


async def get_with_aux(
    client: AsyncTransferQueueClient,
    metadata: BatchMeta,
    *,
    data_parser: Callable[[Any, Any], Any] | None = None,
    parser_args: list | None = None,
) -> TensorDict:
    raw_slots = []
    slot_coros = []
    aux_fields: set[str] = set()
    for spec in AUX_SPECS:
        # select_fields keeps backend metadata even when the caller only requests ordinary fields.
        selected = [field for field in spec.fields if field.field_name in metadata.field_schema]
        raw_requested = spec.slot in metadata.field_schema
        if not selected and not raw_requested:
            continue
        if not all(spec.slot in row for row in metadata._custom_backend_meta):
            continue
        if raw_requested:
            raw_slots.append(spec.slot)
            aux_fields.add(spec.slot)
        if selected:
            slot_coros.append(_read_aux_slot(client, metadata, spec.slot, selected))
            aux_fields.update(field.field_name for field in selected)

    if not aux_fields:
        return await _get_regular_data(client, metadata, data_parser=data_parser, parser_args=parser_args)

    regular_fields = [field for field in metadata.field_names if field not in aux_fields]

    if regular_fields:
        gathered = await asyncio.gather(
            _get_regular_data(
                client, metadata.select_fields(regular_fields), data_parser=data_parser, parser_args=parser_args
            ),
            *slot_coros,
        )
        results, slot_dicts = gathered[0], gathered[1:]
    else:
        results = TensorDict({}, batch_size=[metadata.size])
        slot_dicts = await asyncio.gather(*slot_coros) if slot_coros else ()

    for field_map in slot_dicts:
        for field, tensor in field_map.items():
            results[field] = tensor
    for slot in raw_slots:
        results[slot] = NonTensorStack(
            *[AuxRef.from_meta(backend_meta[slot]) for backend_meta in metadata._custom_backend_meta]
        )
    return results
