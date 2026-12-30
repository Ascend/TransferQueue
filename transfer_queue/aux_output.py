# Copyright 2026 Huawei Technologies Co., Ltd.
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

"""Auxiliary object-store references, engine store client, and TransferQueue KV hooks."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from omegaconf import DictConfig, OmegaConf
from tensordict import NonTensorStack, TensorDict

from transfer_queue.metadata import BatchMeta
from transfer_queue.utils.common import TQ_NUM_THREADS, limit_pytorch_auto_parallel_threads
from transfer_queue.utils.logging_utils import get_logger

if TYPE_CHECKING:
    from transfer_queue.client import AsyncTransferQueueClient, TransferQueueClient

logger = get_logger(__name__)

AUX_SLOT = "__aux__"
AUX_TEACHER_SLOT = "__aux_teacher__"
AUX_HIDDEN_SLOT = "__aux_hidden__"
AUX_TEACHER_HIDDEN_SLOT = "__aux_teacher_hidden__"

# slot -> {tq_field_name: (vllm_field_name, target_dtype or None to preserve stored dtype)}
_SLOT_SPECS: dict[str, dict[str, tuple[str, torch.dtype | None]]] = {
    AUX_SLOT: {"routed_experts": ("routed_experts", torch.int16)},
    AUX_TEACHER_SLOT: {
        "teacher_ids": ("topk_token_ids", torch.int32),
        "teacher_logprobs": ("topk_logprobs", torch.float32),
    },
    AUX_HIDDEN_SLOT: {"hidden_states": ("hidden_states", None)},
    AUX_TEACHER_HIDDEN_SLOT: {"teacher_hidden_states": ("hidden_states", None)},
}
SLOT_FIELDS: dict[str, tuple[str, ...]] = {slot: tuple(fields) for slot, fields in _SLOT_SPECS.items()}
_VIRTUAL_FIELD_SCHEMA: dict[str, Any] = {
    "dtype": None,
    "shape": None,
    "is_nested": False,
    "is_non_tensor": True,
}

_AUX_MANIFEST_FILE = "aux_manifest.json"
_AUX_OBJECTS_FILE = "aux_objects.bin"
_OBJECTS_PER_BATCH = 64


class AuxSegment(NamedTuple):
    """Contiguous auxiliary object-store blocks sharing one directory prefix."""
    dir_prefix: str
    names: tuple[str, ...]
    lengths: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class AuxRef:
    """Compact object-store reference for a sample's auxiliary-output spans."""
    seq_len: int
    start: int
    segments: tuple[AuxSegment, ...]

    @classmethod
    def from_spans(cls, spans: Sequence[tuple[str, int, int]], seq_len: int) -> AuxRef:
        """Compress contiguous ``(object_key, start, end)`` spans by shared directory prefix."""
        first_start = spans[0][1]
        segments: list[AuxSegment] = []
        current_dir = ""
        names: list[str] = []
        lengths: list[int] = []
        cursor = first_start

        for object_key, span_start, span_end in spans:
            if span_start != cursor:
                raise ValueError(f"Expected contiguous aux spans at {cursor}, got {span_start}")
            prefix, name = object_key.rsplit("/", 1)
            span_dir = f"{prefix}/"
            if current_dir and span_dir != current_dir:
                segments.append(AuxSegment(current_dir, tuple(names), tuple(lengths)))
                names.clear()
                lengths.clear()
            current_dir = span_dir
            names.append(name)
            lengths.append(span_end - span_start)
            cursor = span_end

        segments.append(AuxSegment(current_dir, tuple(names), tuple(lengths)))
        return cls(seq_len=seq_len, start=first_start, segments=tuple(segments))

    def zero_like(self, seq_len: int) -> AuxRef:
        """Return an all-zero reference of ``seq_len`` rows retaining the first object as a schema probe."""
        first_segment = self.segments[0]
        probe_segment = AuxSegment(first_segment.dir_prefix, (first_segment.names[0],), (0,))
        return AuxRef(seq_len=seq_len, start=self.start, segments=(probe_segment,))

    def iter_object_keys(self) -> Iterator[str]:
        """Yield referenced objects in order, including the schema probe retained by zero_like()."""
        for segment in self.segments:
            for name in segment.names:
                yield segment.dir_prefix + name

    def probe_span(self) -> tuple[str, int, int]:
        """Return a one-row span at the original token position, even for a shorter padding sample."""
        first_segment = self.segments[0]
        return (first_segment.dir_prefix + first_segment.names[0], self.start, self.start + 1)

    def remap_directories(self, directory_map: Mapping[str, str]) -> AuxRef:
        return AuxRef(
            seq_len=self.seq_len,
            start=self.start,
            segments=tuple(
                AuxSegment(directory_map[segment.dir_prefix], segment.names, segment.lengths)
                for segment in self.segments
            ),
        )

    def to_meta(self) -> dict[str, Any]:
        """Serialize this reference into a MessagePack-compatible dictionary."""
        return {
            "seq_len": self.seq_len,
            "start": self.start,
            "segments": [[segment.dir_prefix, list(segment.names), list(segment.lengths)] for segment in self.segments],
        }

    @classmethod
    def from_meta(cls, meta: Mapping[str, Any]) -> AuxRef:
        """Restore a reference from its serialized dictionary."""
        return cls(
            seq_len=meta["seq_len"],
            start=meta["start"],
            segments=tuple(
                AuxSegment(dir_prefix, tuple(names), tuple(lengths)) for dir_prefix, names, lengths in meta["segments"]
            ),
        )

    def to_spans(self) -> list[tuple[str, int, int]]:
        """Expand compressed segments back into ``(object_key, start, end)`` spans."""
        spans: list[tuple[str, int, int]] = []
        cursor = self.start
        for segment in self.segments:
            for name, length in zip(segment.names, segment.lengths, strict=True):
                if length > 0:
                    end = cursor + length
                    spans.append((segment.dir_prefix + name, cursor, end))
                    cursor = end
        return spans


class AuxStoreClient:
    """Lazy object-store connection and batch decoder for external auxiliary outputs."""

    def __init__(self, config: DictConfig, client_id: str) -> None:
        self.config = config
        self.client_id = client_id
        self._store: Any = None
        self._lock = threading.Lock()
        self._field_schemas: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}

    def get_store(self) -> Any:
        """Lazily connect and return the configured native AuxObjectStore."""
        if self._store is None:
            with self._lock:
                if self._store is None:
                    from vllm.distributed.aux_output_connector.object_store import create_aux_object_store

                    store_options = OmegaConf.to_container(self.config.object_store_extra_config, resolve=True)
                    assert isinstance(store_options, dict)
                    self._store = create_aux_object_store(self.config.object_store, store_options)
        return self._store

    def get_object_bytes(self, keys: Sequence[str], *, timeout_s: float = 600.0) -> dict[str, bytes]:
        """Fetch raw serialized object payloads for ``keys`` within ``timeout_s``."""
        from vllm.distributed.aux_output_connector.object_store import _get_batch

        return _get_batch(self.get_store(), keys, time.monotonic() + timeout_s, timeout_s)

    def read_slot(
        self,
        slot: str,
        field_names: Sequence[str],
        references: Sequence[AuxRef],
    ) -> dict[str, torch.Tensor]:
        """Decode ``field_names`` for ``slot`` into CPU jagged NestedTensors."""
        from vllm.distributed.aux_output_connector.object_store import read_aux_fields_batch

        store = self.get_store()
        slot_specs = _SLOT_SPECS[slot]
        selected_fields = [(name, *slot_specs[name]) for name in field_names]
        vllm_fields = [vllm_name for _, vllm_name, _ in selected_fields]
        spans_by_row = [reference.to_spans() for reference in references]
        non_empty_spans = [spans for spans in spans_by_row if spans]

        fetched_rows: list[dict[str, torch.Tensor]] = []
        if not all(name in self._field_schemas for name in field_names):
            # A padding-only first batch still needs the trailing dimensions of each field.
            probed = read_aux_fields_batch(store, non_empty_spans or [[references[0].probe_span()]], vllm_fields)
            first_row = probed[0][0]
            for name, vllm_name, _ in selected_fields:
                tensor = first_row[vllm_name]
                self._field_schemas[name] = (tuple(tensor.shape[1:]), tensor.dtype)
            if non_empty_spans:
                fetched_rows = [row_fields for row_fields, _, _ in probed]

        sequence_lengths = [reference.seq_len for reference in references]
        offsets = torch.tensor([0, *sequence_lengths], dtype=torch.int64, device="cpu").cumsum(0)
        total_tokens = int(offsets[-1].item())

        can_read_directly = not fetched_rows
        for name, _, target_dtype in selected_fields:
            _, stored_dtype = self._field_schemas[name]
            if target_dtype not in (None, stored_dtype) and (stored_dtype, target_dtype) != (torch.uint16, torch.int16):
                can_read_directly = False
                break
        if non_empty_spans and not can_read_directly and not fetched_rows:
            fetched_rows = [
                row_fields for row_fields, _, _ in read_aux_fields_batch(store, non_empty_spans, vllm_fields)
            ]

        buffers: dict[str, torch.Tensor] = {}
        direct_targets: list[dict[str, torch.Tensor]] = [{} for _ in non_empty_spans] if can_read_directly else []
        for name, vllm_name, target_dtype in selected_fields:
            tail_shape, stored_dtype = self._field_schemas[name]
            tq_dtype = target_dtype or stored_dtype
            buffer = torch.empty((total_tokens, *tail_shape), dtype=tq_dtype, device="cpu")
            buffers[name] = buffer
            targets = []
            for sample, reference, spans in zip(buffer.split(sequence_lengths), references, spans_by_row, strict=True):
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
                    target_row[vllm_name] = target if stored_dtype == tq_dtype else target.view(stored_dtype)
            else:
                for source_row, target in zip(fetched_rows, targets, strict=True):
                    target.copy_(source_row[vllm_name])

        if direct_targets:
            read_aux_fields_batch(store, non_empty_spans, vllm_fields, out=direct_targets)

        return {
            field_name: torch.nested.nested_tensor_from_jagged(buffer, offsets=offsets)
            for field_name, buffer in buffers.items()
        }

    def close(self) -> None:
        """Close the object-store connection if opened."""
        if self._store is not None:
            try:
                self._store.close()
            except Exception as error:
                logger.warning(f"[{self.client_id}]: Error closing aux object store: {error}")
            finally:
                self._store = None
        self._field_schemas.clear()


def strip_virtual_fields(metadata: BatchMeta) -> BatchMeta:
    """Remove virtual auxiliary slots before clearing physical storage backends."""
    physical_fields = [field_name for field_name in metadata.field_names if field_name not in SLOT_FIELDS]
    return metadata.select_fields(physical_fields) if len(physical_fields) != len(metadata.field_names) else metadata


def expand_clear_fields(fields: list[str]) -> list[str]:
    """Include backing virtual slots when all resolved fields of a slot are cleared."""
    field_set = set(fields)
    extra_slots = [slot for slot, names in SLOT_FIELDS.items() if slot not in field_set and field_set.issuperset(names)]
    return [*fields, *extra_slots]


def map_exists_fields(ready: dict[str, list[str]]) -> dict[str, list[str]]:
    """Expand stored virtual slot names into their resolved TransferQueue field names."""
    return {
        key: sorted({tq_name for name in stored_fields for tq_name in SLOT_FIELDS.get(name, (name,))})
        for key, stored_fields in ready.items()
    }


def _resolved_field_schema(slots: Iterable[str]) -> dict[str, dict[str, Any]]:
    return {name: dict(_VIRTUAL_FIELD_SCHEMA) for slot in slots for name in SLOT_FIELDS[slot]}


def normalize_kv_meta(metadata: BatchMeta) -> BatchMeta:
    """Replace virtual slot schemas in ``metadata`` with resolved TransferQueue field schemas."""
    if metadata.size == 0:
        return metadata

    slots = [slot for slot in SLOT_FIELDS if slot in metadata.field_schema]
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
    slot_schema = {slot: dict(_VIRTUAL_FIELD_SCHEMA) for slot in SLOT_FIELDS if slot in data_fields}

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


async def get_with_aux(
    aux_client: AuxStoreClient,
    metadata: BatchMeta,
    get_regular: Callable[[BatchMeta], Awaitable[TensorDict]],
) -> TensorDict:
    """Read auxiliary fields concurrently with regular storage columns."""
    raw_references: dict[str, list[AuxRef]] = {}
    slot_requests: list[tuple[str, list[str], list[AuxRef]]] = []
    aux_fields: set[str] = set()
    has_backend_meta = bool(metadata._custom_backend_meta)

    for slot, field_names in SLOT_FIELDS.items():
        selected_names = [name for name in field_names if name in metadata.field_schema]
        raw_references_requested = slot in metadata.field_schema
        if not selected_names and not raw_references_requested:
            continue
        if not (has_backend_meta and slot in metadata._custom_backend_meta[0]):
            continue

        references = [AuxRef.from_meta(row_metadata[slot]) for row_metadata in metadata._custom_backend_meta]
        if raw_references_requested:
            raw_references[slot] = references
            aux_fields.add(slot)
        if selected_names:
            slot_requests.append((slot, selected_names, references))
            aux_fields.update(selected_names)

    if not aux_fields:
        return await get_regular(metadata)

    regular_fields = [field_name for field_name in metadata.field_names if field_name not in aux_fields]
    regular_read = get_regular(metadata.select_fields(regular_fields)) if regular_fields else None

    slot_reads = [
        asyncio.to_thread(aux_client.read_slot, slot, names, references) for slot, names, references in slot_requests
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


async def _collect_aux_references(
    client: AsyncTransferQueueClient,
) -> tuple[list[str], dict[tuple[str, str], list[tuple[int, AuxRef]]]]:
    """Collect distinct object keys in first-seen order and live references grouped by (partition, slot)."""
    object_keys: dict[str, None] = {}
    rows_by_slot: dict[tuple[str, str], list[tuple[int, AuxRef]]] = {}
    partitions = await client.async_kv_list()
    for partition_id, key_tags in partitions.items():
        if not key_tags:
            continue
        ready = await client.async_kv_exists(list(key_tags), partition_id, resolve_aux=False)
        # KV metadata only includes fields shared by every key in the batch.
        keys_by_slots: dict[tuple[str, ...], list[str]] = {}
        for key, fields in ready.items():
            slots = tuple(slot for slot in SLOT_FIELDS if slot in fields)
            if slots:
                keys_by_slots.setdefault(slots, []).append(key)

        for slots, group_keys in keys_by_slots.items():
            metadata = await client.async_kv_retrieve_meta(group_keys, partition_id, resolve_aux=False)
            for index, row_metadata in zip(metadata.global_indexes, metadata._custom_backend_meta, strict=True):
                for slot in slots:
                    reference = AuxRef.from_meta(row_metadata[slot])
                    rows_by_slot.setdefault((partition_id, slot), []).append((index, reference))
                    for object_key in reference.iter_object_keys():
                        object_keys[object_key] = None
    return list(object_keys), rows_by_slot


def save_aux_checkpoint(client: TransferQueueClient, tmp_dir: Path) -> bool:
    """Archive referenced auxiliary objects into ``tmp_dir`` and report whether any were saved."""
    aux_client = client._aux_client
    assert aux_client is not None
    object_keys, _ = client._run_coroutine(_collect_aux_references(client))
    if not object_keys:
        return False

    directory_indexes: dict[str, int] = {}
    entries = []
    with open(tmp_dir / _AUX_OBJECTS_FILE, "wb") as objects_file:
        for start in range(0, len(object_keys), _OBJECTS_PER_BATCH):
            keys = object_keys[start : start + _OBJECTS_PER_BATCH]
            objects = aux_client.get_object_bytes(keys)
            for key in keys:
                prefix_end = key.rfind("/") + 1
                dir_prefix, name = key[:prefix_end], key[prefix_end:]
                dir_index = directory_indexes.setdefault(dir_prefix, len(directory_indexes))
                offset = objects_file.tell()
                length = objects_file.write(objects.pop(key))
                entries.append({"dir_index": dir_index, "name": name, "offset": offset, "length": length})

    with open(tmp_dir / _AUX_MANIFEST_FILE, "w") as manifest_file:
        json.dump({"dir_prefixes": list(directory_indexes), "objects": entries}, manifest_file)
    return True


def load_aux_checkpoint(client: TransferQueueClient, checkpoint_dir: Path) -> None:
    """Restore archived auxiliary objects under ``restore_key_prefix`` and rebind live references."""
    aux_client = client._aux_client
    assert aux_client is not None
    needed_keys, rows_by_slot = client._run_coroutine(_collect_aux_references(client))
    if not needed_keys:
        return

    with open(checkpoint_dir / _AUX_MANIFEST_FILE) as manifest_file:
        manifest = json.load(manifest_file)
    dir_prefixes = manifest["dir_prefixes"]
    # The live queue may have gained rows after the controller snapshot was taken.
    entries_by_key = {dir_prefixes[entry["dir_index"]] + entry["name"]: entry for entry in manifest["objects"]}
    entries = [entries_by_key[key] for key in needed_keys]

    restore_prefix = aux_client.config.restore_key_prefix
    restore_id = uuid.uuid4().hex[:8]
    restored_dirs = [f"{restore_prefix}{restore_id}_{index}/" for index in range(len(dir_prefixes))]
    store = aux_client.get_store()
    with open(checkpoint_dir / _AUX_OBJECTS_FILE, "rb") as objects_file:
        for start in range(0, len(entries), _OBJECTS_PER_BATCH):
            batch_keys = []
            batch_payloads = []
            for entry in entries[start : start + _OBJECTS_PER_BATCH]:
                objects_file.seek(entry["offset"])
                batch_keys.append(restored_dirs[entry["dir_index"]] + entry["name"])
                batch_payloads.append(objects_file.read(entry["length"]))
            store.put_batch(batch_keys, batch_payloads)

    # Publish the remapped references only after every object has been written.
    directory_map = dict(zip(dir_prefixes, restored_dirs, strict=True))
    for (partition_id, slot), references in rows_by_slot.items():
        remapped = {
            index: {slot: reference.remap_directories(directory_map).to_meta()} for index, reference in references
        }
        client._run_coroutine(
            client.storage_manager.notify_data_update(
                partition_id, list(remapped), {slot: dict(_VIRTUAL_FIELD_SCHEMA)}, remapped, ready=True
            )
        )
