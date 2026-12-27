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
from typing import TYPE_CHECKING, Any, Callable

import torch
from omegaconf import DictConfig, OmegaConf
from tensordict import NonTensorData, NonTensorStack, TensorDict

from transfer_queue.aux_output.ref import (
    AUX_SLOTS,
    AUX_SPECS,
    AUX_VIRTUAL_FIELD_SCHEMA,
    AuxRef,
    AuxSlotSpec,
)
from transfer_queue.metadata import BatchMeta
from transfer_queue.utils.common import TQ_NUM_THREADS, limit_pytorch_auto_parallel_threads
from transfer_queue.utils.logging_utils import get_logger

if TYPE_CHECKING:
    from transfer_queue.client import AsyncTransferQueueClient

logger = get_logger(__name__)

_SLOT_TO_FIELDS: dict[str, tuple[str, ...]] = {spec.slot: spec.fields for spec in AUX_SPECS}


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
        self._store: Any = None
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self.slot_specs: dict[str, dict[str, tuple[tuple[int, ...], torch.dtype]]] = {}

    @classmethod
    def from_config(cls, cfg: Any, client_id: str) -> AuxClientState | None:
        normalized = normalize_aux_store_config(cfg)
        return None if normalized is None else cls(normalized, client_id)

    def get_store(self) -> Any:
        if self._store is None:
            with self._lock:
                if self._store is None:
                    from vllm.distributed.aux_output_connector.object_store import create_aux_object_store

                    self._store = create_aux_object_store(self.config["object_store"], self.config["extra_config"])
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
    keys = set(data.keys())
    for spec in AUX_SPECS:
        if spec.slot in keys and (overlap := [f for f in spec.fields if f in keys]):
            raise ValueError(f"Cannot provide both {spec.slot!r} and {overlap[0]!r} in the same put.")
    return bool(keys & AUX_SLOTS)


def strip_virtual_fields(metadata: BatchMeta) -> BatchMeta:
    physical_fields = [f for f in metadata.field_names if f not in AUX_SLOTS]
    return metadata.select_fields(physical_fields) if len(physical_fields) != len(metadata.field_names) else metadata


def expand_clear_fields(fields: list[str]) -> list[str]:
    extra = [s.slot for s in AUX_SPECS if set(s.fields).issubset(fields) and s.slot not in fields]
    return list(dict.fromkeys([*fields, *extra])) if extra else list(fields)


def map_exists_fields(ready: dict[str, list[str]]) -> dict[str, list[str]]:
    return {
        key: sorted({out_f for field in fields for out_f in _SLOT_TO_FIELDS.get(field, (field,))})
        for key, fields in ready.items()
    }


async def put_with_aux(
    client: AsyncTransferQueueClient,
    data: TensorDict,
    metadata: BatchMeta,
    *,
    partition_id: str | None = None,
    data_parser: Callable[[Any, Any], Any] | None = None,
) -> BatchMeta:
    present_specs = [spec for spec in AUX_SPECS if spec.slot in data.keys()]
    linked = sorted({f for spec in present_specs for f in spec.fields if any(f in links for links in metadata._links)})
    if linked:
        raise ValueError(
            f"fields {linked} are linked by kv_link on some samples; leave them out of the put, "
            "or kv_clear those fields first to store private values"
        )

    aux_backend_meta: dict[int, dict[str, Any]] = {gidx: {} for gidx in metadata.global_indexes}
    virtual_schema: dict[str, dict[str, Any]] = {}
    for spec in present_specs:
        virtual_schema[spec.slot] = dict(AUX_VIRTUAL_FIELD_SCHEMA)
        for gidx, ref in zip(metadata.global_indexes, _extract_aux_refs(data[spec.slot]), strict=True):
            aux_backend_meta[gidx][spec.slot] = ref.to_meta()

    regular_fields = [k for k in data.keys() if k not in AUX_SLOTS]
    regular_data = data.select(*regular_fields) if regular_fields else None

    with limit_pytorch_auto_parallel_threads(target_num_threads=TQ_NUM_THREADS, info=f"[{client.client_id}] async_put"):
        if regular_data is not None:
            await client.storage_manager.put_data(regular_data, metadata, data_parser=data_parser)

    await client.storage_manager.notify_data_update(
        metadata.partition_ids[0],
        metadata.global_indexes,
        virtual_schema,
        custom_backend_meta=aux_backend_meta,
        ready=True,
    )
    for i, gidx in enumerate(metadata.global_indexes):
        metadata._custom_backend_meta[i].update(aux_backend_meta[gidx])

    await client.async_set_custom_meta(metadata, _validate_tags=False)
    logger.debug(
        f"[{client.client_id}]: partition {partition_id} put {metadata.size} samples with aux refs successfully."
    )

    for spec in present_specs:
        metadata.field_schema.pop(spec.slot, None)
    if regular_data is not None:
        metadata = metadata.add_fields(regular_data)
    return metadata.apply_field_schema(
        {f: dict(AUX_VIRTUAL_FIELD_SCHEMA) for spec in present_specs for f in spec.fields}, set_all_ready=True
    )


def normalize_kv_meta(metadata: BatchMeta) -> BatchMeta:
    if metadata.size == 0:
        return metadata

    schema_updated = False
    for spec in AUX_SPECS:
        if spec.slot in metadata.field_schema:
            metadata.field_schema.pop(spec.slot)
            for f in spec.fields:
                metadata.field_schema[f] = dict(AUX_VIRTUAL_FIELD_SCHEMA)
            schema_updated = True

    if schema_updated:
        metadata._field_names = sorted(metadata.field_schema.keys())
    return metadata


def _active_specs(metadata: BatchMeta) -> list[AuxSlotSpec]:
    if not metadata._custom_backend_meta:
        return []
    return [
        spec
        for spec in AUX_SPECS
        if any(f in metadata.field_schema for f in spec.fields)
        and all(spec.slot in m for m in metadata._custom_backend_meta)
    ]


def _raw_slots(metadata: BatchMeta) -> list[str]:
    if not metadata._custom_backend_meta:
        return []
    return [
        spec.slot
        for spec in AUX_SPECS
        if spec.slot in metadata.field_schema and all(spec.slot in m for m in metadata._custom_backend_meta)
    ]


def needs_aux_get(metadata: BatchMeta) -> bool:
    return bool(_active_specs(metadata) or _raw_slots(metadata))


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


def _read_slot_sync(
    aux_state: AuxClientState,
    spec: AuxSlotSpec,
    selected: list[tuple[str, str, torch.dtype]],
    refs: list[AuxRef],
) -> dict[str, torch.Tensor]:
    selected_fields = [f for f, _, _ in selected]
    vllm_fields = [vf for _, vf, _ in selected]

    lengths = [ref.seq_len for ref in refs]
    offsets = torch.tensor([0, *lengths], dtype=torch.int64, device="cpu").cumsum(0)
    total_tokens = int(offsets[-1].item())

    active_positions: list[int] = []
    spans_list: list[list[tuple[str, int, int]]] = []
    bounds_list: list[tuple[int, int]] = []
    for pos, ref in enumerate(refs):
        if not ref.is_empty:
            active_positions.append(pos)
            spans_list.append(ref.to_spans())
            bounds_list.append((ref.segs[0][1], ref.segs[-1][7]))

    batch_res = None
    slot_cache = aux_state.slot_specs.get(spec.slot)
    has_cached_spec = slot_cache is not None and all(vf in slot_cache for _, vf, _ in selected)
    can_direct = (
        bool(active_positions)
        and has_cached_spec
        and all(_can_direct_out(slot_cache[vf][1], dt) for _, vf, dt in selected)  # type: ignore[index]
    )

    if active_positions or not has_cached_spec:
        from vllm.distributed.aux_output_connector.object_store import read_aux_fields_batch

        store = aux_state.get_store()
        if not active_positions:
            probe_ref = next((r for r in refs if r.segs), None)
            if probe_ref is None:
                raise RuntimeError(f"Cannot infer schema for empty {spec.slot!r} batch without a probe block")
            probe_res = read_aux_fields_batch(store, [[probe_ref.probe_span()]], vllm_fields)
            slot_cache = aux_state.slot_specs.setdefault(spec.slot, {})
            for vf in vllm_fields:
                src = probe_res[0][0][vf]
                slot_cache[vf] = (tuple(src.shape[1:]), src.dtype)
        elif not can_direct:
            batch_res = read_aux_fields_batch(store, spans_list, vllm_fields)
            slot_cache = aux_state.slot_specs.setdefault(spec.slot, {})
            for vf in vllm_fields:
                src = batch_res[0][0][vf]
                slot_cache[vf] = (tuple(src.shape[1:]), src.dtype)

    assert slot_cache is not None
    flats: dict[str, torch.Tensor] = {}
    views_by_f: dict[str, tuple[torch.Tensor, ...]] = {}
    for f, vf, target_dt in selected:
        tail_shape = slot_cache[vf][0]
        if not active_positions:
            flats[f] = torch.zeros((total_tokens, *tail_shape), dtype=target_dt, device="cpu")
        else:
            flats[f] = torch.empty((total_tokens, *tail_shape), dtype=target_dt, device="cpu")
            views_by_f[f] = flats[f].split(lengths)

    if active_positions:
        if can_direct:
            out = [
                {
                    vf: (
                        views_by_f[f][pos][lo:hi]
                        if slot_cache[vf][1] == dt
                        else views_by_f[f][pos][lo:hi].view(slot_cache[vf][1])
                    )
                    for f, vf, dt in selected
                }
                for pos, (lo, hi) in zip(active_positions, bounds_list, strict=True)
            ]
            # Omit timeout_s to preserve vLLM's default wait semantics.
            read_aux_fields_batch(store, spans_list, vllm_fields, out=out)
        else:
            assert batch_res is not None
            for pos, (lo, hi), (fields_dict, _, _) in zip(active_positions, bounds_list, batch_res, strict=True):
                if hi > lo:
                    for f, vf, _ in selected:
                        views_by_f[f][pos][lo:hi].copy_(fields_dict[vf])

        active_set = set(active_positions)
        for pos, (lo, hi) in zip(active_positions, bounds_list, strict=True):
            for f in selected_fields:
                if lo > 0:
                    views_by_f[f][pos][:lo].zero_()
                if hi < lengths[pos]:
                    views_by_f[f][pos][hi:].zero_()
        if len(active_set) < len(refs):
            for pos in range(len(refs)):
                if pos not in active_set:
                    for f in selected_fields:
                        views_by_f[f][pos].zero_()

    return {f: torch.nested.nested_tensor_from_jagged(flats[f], offsets=offsets) for f in selected_fields}


async def _read_aux_slot(
    client: AsyncTransferQueueClient,
    metadata: BatchMeta,
    spec: AuxSlotSpec,
) -> dict[str, torch.Tensor]:
    aux_state = client._aux
    assert aux_state is not None
    selected = [
        (f, vf, dt)
        for f, vf, dt in zip(spec.fields, spec.vllm_fields, spec.target_dtypes, strict=True)
        if f in metadata.field_schema
    ]
    refs = [AuxRef.from_meta(m[spec.slot]) for m in metadata._custom_backend_meta]
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(aux_state.get_executor(), _read_slot_sync, aux_state, spec, selected, refs)


async def get_with_aux(
    client: AsyncTransferQueueClient,
    metadata: BatchMeta,
    *,
    data_parser: Callable[[Any, Any], Any] | None = None,
    parser_args: list | None = None,
) -> TensorDict:
    active_specs = _active_specs(metadata)
    raw_slots = _raw_slots(metadata)
    aux_fields = {f for spec in active_specs for f in spec.fields if f in metadata.field_schema} | set(raw_slots)
    regular_fields = [name for name in metadata.field_names if name not in aux_fields]
    slot_coros = [_read_aux_slot(client, metadata, spec) for spec in active_specs]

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
        for f, tensor in field_map.items():
            results[f] = tensor
    for slot in raw_slots:
        results[slot] = NonTensorStack(*[AuxRef.from_meta(m[slot]) for m in metadata._custom_backend_meta])
    return results
