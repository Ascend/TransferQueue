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
from tensordict import NonTensorStack, TensorDict

from transfer_queue.aux_output.ref import (
    AUX_FIELD,
    AUX_MIXED_META,
    AUX_SLOT,
    AUX_VIRTUAL_FIELD_SCHEMA,
    AuxRef,
)
from transfer_queue.metadata import BatchMeta
from transfer_queue.utils.common import TQ_NUM_THREADS, limit_pytorch_auto_parallel_threads
from transfer_queue.utils.logging_utils import get_logger

if TYPE_CHECKING:
    from transfer_queue.client import AsyncTransferQueueClient

logger = get_logger(__name__)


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
    return {"object_store": cfg["object_store"], "extra_config": dict(extra_config)}


class AuxClientState:
    """Client-local lazy object-store connection, reader pool, and cached route schema."""

    def __init__(self, config: dict[str, Any], client_id: str) -> None:
        self.config = config
        self.client_id = client_id
        self._store: Any = None
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self.route_spec: tuple[tuple[int, ...], torch.dtype] | None = None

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
        self.route_spec = None


def _extract_aux_refs(column: Any) -> list[AuxRef]:
    items = column.tolist() if isinstance(column, NonTensorStack) else column
    return [getattr(item, "data", item) for item in items]


def prepare_aux_put(data: TensorDict) -> bool:
    if AUX_SLOT not in data.keys():
        return False
    if AUX_FIELD in data.keys():
        raise ValueError(f"Cannot provide both {AUX_SLOT!r} and {AUX_FIELD!r} in the same put.")
    return True


def strip_virtual_fields(metadata: BatchMeta) -> BatchMeta:
    physical_fields = [f for f in metadata.field_names if f != AUX_SLOT]
    return metadata.select_fields(physical_fields) if len(physical_fields) != len(metadata.field_names) else metadata


def expand_clear_fields(fields: list[str]) -> list[str]:
    return list(dict.fromkeys([*fields, AUX_SLOT])) if AUX_FIELD in fields and AUX_SLOT not in fields else list(fields)


def map_exists_fields(ready: dict[str, list[str]]) -> dict[str, list[str]]:
    return {
        key: sorted({AUX_FIELD if field == AUX_SLOT else field for field in fields}) for key, fields in ready.items()
    }


async def put_with_aux(
    client: AsyncTransferQueueClient,
    data: TensorDict,
    metadata: BatchMeta,
    *,
    partition_id: str | None = None,
    data_parser: Callable[[Any, Any], Any] | None = None,
) -> BatchMeta:
    if any(AUX_FIELD in links for links in metadata._links):
        raise ValueError(
            f"fields {[AUX_FIELD]} are linked by kv_link on some samples; leave them out of the put, "
            "or kv_clear those fields first to store private values"
        )
    refs = _extract_aux_refs(data[AUX_SLOT])
    aux_backend_meta = {
        gidx: {AUX_SLOT: ref.to_meta()} for gidx, ref in zip(metadata.global_indexes, refs, strict=True)
    }
    regular_fields = [k for k in data.keys() if k != AUX_SLOT]
    regular_data = data.select(*regular_fields) if regular_fields else None

    with limit_pytorch_auto_parallel_threads(target_num_threads=TQ_NUM_THREADS, info=f"[{client.client_id}] async_put"):
        if regular_data is not None:
            await client.storage_manager.put_data(regular_data, metadata, data_parser=data_parser)

    await client.storage_manager.notify_data_update(
        metadata.partition_ids[0],
        metadata.global_indexes,
        {AUX_SLOT: dict(AUX_VIRTUAL_FIELD_SCHEMA)},
        custom_backend_meta=aux_backend_meta,
        ready=True,
    )

    for i, gidx in enumerate(metadata.global_indexes):
        metadata._custom_backend_meta[i][AUX_SLOT] = aux_backend_meta[gidx][AUX_SLOT]

    await client.async_set_custom_meta(metadata, _validate_tags=False)

    logger.debug(
        f"[{client.client_id}]: partition {partition_id} put {metadata.size} samples with aux refs successfully."
    )

    metadata.field_schema.pop(AUX_SLOT, None)
    if regular_data is not None:
        metadata = metadata.add_fields(regular_data)
    return metadata.apply_field_schema({AUX_FIELD: dict(AUX_VIRTUAL_FIELD_SCHEMA)}, set_all_ready=True)


async def normalize_kv_meta(
    client: AsyncTransferQueueClient,
    metadata: BatchMeta,
    keys: list[str],
    partition_id: str,
    *,
    write_fields: Any = None,
) -> BatchMeta:
    if metadata.size == 0:
        return metadata
    if AUX_SLOT in metadata.field_schema:
        metadata.field_schema[AUX_FIELD] = metadata.field_schema.pop(AUX_SLOT)
        metadata._field_names = sorted(metadata.field_schema.keys())
        return metadata
    check_mixed = write_fields is None or (AUX_SLOT not in write_fields and AUX_FIELD not in write_fields)
    if AUX_FIELD in metadata.field_schema or not check_mixed or len(set(metadata.global_indexes)) <= 1:
        return metadata

    unique_keys = list(dict.fromkeys(keys))
    ready_by_key = await client.async_kv_exists(unique_keys, partition_id, _raw=True)
    existing_keys = keys if metadata.size == len(keys) else [k for k in keys if k in ready_by_key]
    if len(existing_keys) != metadata.size:
        return metadata

    sources: list[str] = []
    has_ext_any = False
    has_inline_any = False
    for key in existing_keys:
        ready = set(ready_by_key.get(key, ()))
        has_ext = AUX_SLOT in ready
        has_inline = AUX_FIELD in ready
        if has_ext == has_inline:
            return metadata
        if has_ext:
            has_ext_any = True
            sources.append("aux")
        else:
            has_inline_any = True
            sources.append("inline")

    if not (has_ext_any and has_inline_any):
        return metadata

    had_no_physical_fields = len(metadata.field_schema) == 0
    for i, (key, source) in enumerate(zip(existing_keys, sources, strict=True)):
        metadata._custom_backend_meta[i][AUX_MIXED_META] = {"key": key, "source": source}
    metadata.field_schema[AUX_FIELD] = dict(AUX_VIRTUAL_FIELD_SCHEMA)
    metadata._field_names = sorted(metadata.field_schema.keys())
    if had_no_physical_fields and metadata.size == len(keys):
        metadata.production_status[:] = 1
        metadata._is_ready = True
    return metadata


def needs_aux_get(metadata: BatchMeta) -> bool:
    return AUX_FIELD in metadata.field_schema and any(
        AUX_SLOT in m or AUX_MIXED_META in m for m in metadata._custom_backend_meta
    )


async def _get_regular_data(
    client: AsyncTransferQueueClient,
    metadata: BatchMeta,
    data_parser: Callable[[Any, Any], Any] | None = None,
    parser_args: list | None = None,
) -> TensorDict:
    if data_parser is None:
        return await client.storage_manager.get_data(metadata)
    return await client.storage_manager.get_data(metadata, data_parser=data_parser, parser_args=parser_args)


def _read_aux_routes_sync(
    aux_state: AuxClientState,
    ext_positions: list[int],
    ext_refs: list[AuxRef],
    inline_positions: list[int],
    inline_rows: list[torch.Tensor],
    batch_size: int,
) -> torch.Tensor:
    lengths = [0] * batch_size
    for pos, ref in zip(ext_positions, ext_refs, strict=True):
        lengths[pos] = ref.seq_len
    for pos, tensor in zip(inline_positions, inline_rows, strict=True):
        lengths[pos] = int(tensor.size(0))
    offsets = torch.tensor([0, *lengths], dtype=torch.int64, device="cpu").cumsum(0)
    total_tokens = int(offsets[-1].item())

    if not ext_positions:
        tail_shape = tuple(inline_rows[0].shape[1:])
        flat = torch.empty((total_tokens, *tail_shape), dtype=torch.int16, device="cpu")
        views = flat.split(lengths)
        for pos, tensor in zip(inline_positions, inline_rows, strict=True):
            views[pos].copy_(tensor)
        return torch.nested.nested_tensor_from_jagged(flat, offsets=offsets)

    from vllm.distributed.aux_output_connector.object_store import read_aux_fields_batch

    spans_list = [ref.to_spans() for ref in ext_refs]
    covered_list = [ref.segs[-1][7] for ref in ext_refs]
    store = aux_state.get_store()
    spec = aux_state.route_spec

    if spec is not None and spec[1] == torch.uint16:
        tail_shape, _ = spec
        flat = torch.empty((total_tokens, *tail_shape), dtype=torch.int16, device="cpu")
        views = flat.split(lengths)
        out = [
            {AUX_FIELD: views[pos][:cov].view(torch.uint16)}
            for pos, cov in zip(ext_positions, covered_list, strict=True)
        ]
        # Omit timeout_s to preserve vLLM's default wait semantics.
        read_aux_fields_batch(store, spans_list, [AUX_FIELD], out=out)
        for pos, cov in zip(ext_positions, covered_list, strict=True):
            if cov < lengths[pos]:
                views[pos][cov:].zero_()
    else:
        batch_res = read_aux_fields_batch(store, spans_list, [AUX_FIELD])
        first_src = batch_res[0][0][AUX_FIELD]
        tail_shape = tuple(first_src.shape[1:])
        aux_state.route_spec = (tail_shape, first_src.dtype)
        flat = torch.empty((total_tokens, *tail_shape), dtype=torch.int16, device="cpu")
        views = flat.split(lengths)
        for pos, cov, (fields_dict, _, _) in zip(ext_positions, covered_list, batch_res, strict=True):
            src = fields_dict[AUX_FIELD]
            if cov > 0:
                views[pos][:cov].copy_(src)
            if cov < lengths[pos]:
                views[pos][cov:].zero_()

    for pos, tensor in zip(inline_positions, inline_rows, strict=True):
        views[pos].copy_(tensor)
    return torch.nested.nested_tensor_from_jagged(flat, offsets=offsets)


async def _read_aux_routed_experts(client: AsyncTransferQueueClient, metadata: BatchMeta) -> torch.Tensor:
    aux_state = client._aux
    assert aux_state is not None

    has_mixed = any(AUX_MIXED_META in m for m in metadata._custom_backend_meta)
    if not has_mixed:
        ext_positions = list(range(metadata.size))
        ext_refs = [AuxRef.from_meta(m[AUX_SLOT]) for m in metadata._custom_backend_meta]
        inline_positions: list[int] = []
        inline_rows: list[torch.Tensor] = []
    else:
        partition_id = metadata.partition_ids[0]
        ext_positions = []
        ext_keys: list[str] = []
        inline_positions = []
        inline_keys: list[str] = []
        for pos, m in enumerate(metadata._custom_backend_meta):
            info = m[AUX_MIXED_META]
            if info["source"] == "aux":
                ext_positions.append(pos)
                ext_keys.append(info["key"])
            else:
                inline_positions.append(pos)
                inline_keys.append(info["key"])

        async def _fetch_ext_refs() -> list[AuxRef]:
            if not ext_keys:
                return []
            unique_ext = list(dict.fromkeys(ext_keys))
            raw_ext = await client.async_kv_retrieve_meta(unique_ext, partition_id, create=False, _raw=True)
            by_key = {
                k: AuxRef.from_meta(m[AUX_SLOT]) for k, m in zip(unique_ext, raw_ext._custom_backend_meta, strict=True)
            }
            return [by_key[k] for k in ext_keys]

        async def _fetch_inline_rows() -> list[torch.Tensor]:
            if not inline_keys:
                return []
            raw_inline = await client.async_kv_retrieve_meta(inline_keys, partition_id, create=False, _raw=True)
            inline_td = await _get_regular_data(client, raw_inline.select_fields([AUX_FIELD]))
            val = inline_td[AUX_FIELD]
            return list(val.unbind()) if val.is_nested else [val[i] for i in range(val.size(0))]

        ext_refs, inline_rows = await asyncio.gather(_fetch_ext_refs(), _fetch_inline_rows())

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        aux_state.get_executor(),
        _read_aux_routes_sync,
        aux_state,
        ext_positions,
        ext_refs,
        inline_positions,
        inline_rows,
        metadata.size,
    )


async def get_with_aux(
    client: AsyncTransferQueueClient,
    metadata: BatchMeta,
    *,
    data_parser: Callable[[Any, Any], Any] | None = None,
    parser_args: list | None = None,
) -> TensorDict:
    regular_fields = [name for name in metadata.field_names if name != AUX_FIELD]
    if regular_fields:
        results, routes = await asyncio.gather(
            _get_regular_data(
                client,
                metadata.select_fields(regular_fields),
                data_parser=data_parser,
                parser_args=parser_args,
            ),
            _read_aux_routed_experts(client, metadata),
        )
    else:
        results = TensorDict({}, batch_size=[metadata.size])
        routes = await _read_aux_routed_experts(client, metadata)
    results[AUX_FIELD] = routes
    return results
