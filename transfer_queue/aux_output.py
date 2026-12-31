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

"""Auxiliary object-store references, batch field resolution, and checkpoint persistence."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from omegaconf import DictConfig, OmegaConf
from tensordict import NonTensorStack, TensorDict

from transfer_queue.metadata import BatchMeta

if TYPE_CHECKING:
    from transfer_queue.client import AsyncTransferQueueClient, TransferQueueClient

AUX_MANIFEST_FILE = "aux_manifest.json"
_AUX_OBJECTS_FILE = "aux_objects.bin"
_OBJECTS_PER_BATCH = 64
_OBJECT_READ_TIMEOUT_S = 600.0


class AuxSegment(NamedTuple):
    """Contiguous auxiliary object-store blocks sharing one directory prefix."""

    dir_prefix: str
    names: tuple[str, ...]
    lengths: tuple[int, ...]


class AuxRef:
    """Compact object-store reference for a sample's auxiliary-output spans."""

    __slots__ = ("seq_len", "start", "segments")

    seq_len: int
    start: int
    segments: tuple[AuxSegment, ...]

    def __init__(self, seq_len: int, start: int, segments: tuple[AuxSegment, ...]) -> None:
        """Initialize a reference covering ``segments`` starting at token ``start`` within ``seq_len``."""
        self.seq_len = seq_len
        self.start = start
        self.segments = segments

    def __eq__(self, other: object) -> bool:
        """Return whether ``other`` describes the exact same sequence length, offset, and segments."""
        if not isinstance(other, AuxRef):
            return NotImplemented
        return (self.seq_len, self.start, self.segments) == (other.seq_len, other.start, other.segments)

    def __repr__(self) -> str:
        """Format the reference for debugging."""
        return f"AuxRef(seq_len={self.seq_len}, start={self.start}, segments={self.segments!r})"

    def __reduce__(self) -> tuple[type[AuxRef], tuple[int, int, tuple[AuxSegment, ...]]]:
        """Serialize compactly via positional constructor arguments."""
        return (AuxRef, (self.seq_len, self.start, self.segments))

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


def validate_aux_slots(slots: Mapping[str, Mapping[str, str]]) -> None:
    """Validate ``{slot: {tq_field: source_field}}`` mappings once at initialization."""
    slot_names = set(slots)
    seen_output_fields: set[str] = set()
    for slot, field_mapping in slots.items():
        if not field_mapping:
            raise ValueError(f"Auxiliary slot {slot!r} must map at least one field")
        seen_sources: set[str] = set()
        for field_name, source_name in field_mapping.items():
            if field_name in slot_names:
                raise ValueError(f"Auxiliary output field {field_name!r} collides with slot name {field_name!r}")
            if field_name in seen_output_fields:
                raise ValueError(f"Duplicate auxiliary output field {field_name!r} across slots")
            if source_name in seen_sources:
                raise ValueError(f"Duplicate source field {source_name!r} within auxiliary slot {slot!r}")
            seen_output_fields.add(field_name)
            seen_sources.add(source_name)


class AuxStoreClient:
    """Lazy object-store connection and batch decoder for external auxiliary outputs."""

    def __init__(self, config: DictConfig) -> None:
        """Initialize lazy auxiliary object-store state from validated configuration."""
        self.config = config
        self.slots: dict[str, dict[str, str]] = {
            slot: dict(field_mapping) for slot, field_mapping in config.slots.items()
        }
        self._store: Any = None
        self._field_schemas: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}

    def get_store(self) -> Any:
        """Lazily connect and return the configured native AuxObjectStore."""
        if self._store is None:
            from vllm.distributed.aux_output_connector.object_store import create_aux_object_store

            store_options = OmegaConf.to_container(self.config.object_store_extra_config, resolve=True)
            assert isinstance(store_options, dict)
            self._store = create_aux_object_store(self.config.object_store, store_options)
        return self._store

    def _read_slot(
        self,
        selected_fields: Sequence[tuple[str, str]],
        references: Sequence[AuxRef],
    ) -> dict[str, torch.Tensor]:
        """Decode ``(tq_field, source_field)`` pairs for ``references`` into CPU jagged NestedTensors."""
        from vllm.distributed.aux_output_connector.object_store import read_aux_fields_batch

        store = self.get_store()
        spans_by_row = [reference.to_spans() for reference in references]
        non_empty_spans = [spans for spans in spans_by_row if spans]

        missing_fields = [
            (field_name, source_name)
            for field_name, source_name in selected_fields
            if field_name not in self._field_schemas
        ]
        if missing_fields:
            if non_empty_spans:
                probe_key, probe_start, _ = non_empty_spans[0][0]
            else:
                first_reference = references[0]
                first_segment = first_reference.segments[0]
                probe_key = first_segment.dir_prefix + first_segment.names[0]
                probe_start = first_reference.start
            probe_row = read_aux_fields_batch(
                store,
                [[(probe_key, probe_start, probe_start + 1)]],
                [source_name for _, source_name in missing_fields],
            )[0][0]
            for field_name, source_name in missing_fields:
                tensor = probe_row[source_name]
                self._field_schemas[field_name] = (tuple(tensor.shape[1:]), tensor.dtype)

        sequence_lengths = [reference.seq_len for reference in references]
        offsets = torch.tensor([0, *sequence_lengths], dtype=torch.int64, device="cpu").cumsum(0)
        total_tokens = int(offsets[-1].item())

        buffers: dict[str, torch.Tensor] = {}
        direct_targets: list[dict[str, torch.Tensor]] = [{} for _ in non_empty_spans]
        for field_name, source_name in selected_fields:
            tail_shape, stored_dtype = self._field_schemas[field_name]
            # PyTorch jagged NestedTensor does not implement uint16 kernels.
            tq_dtype = torch.int16 if stored_dtype == torch.uint16 else stored_dtype
            if not non_empty_spans:
                buffers[field_name] = torch.zeros((total_tokens, *tail_shape), dtype=tq_dtype, device="cpu")
                continue
            buffer = torch.empty((total_tokens, *tail_shape), dtype=tq_dtype, device="cpu")
            buffers[field_name] = buffer
            target_index = 0
            for sample, reference, spans in zip(buffer.split(sequence_lengths), references, spans_by_row, strict=True):
                if not spans:
                    sample.zero_()
                    continue
                start, end = spans[0][1], spans[-1][2]
                if start > 0:
                    sample[:start].zero_()
                if end < reference.seq_len:
                    sample[end:].zero_()
                target_slice = sample[start:end]
                direct_targets[target_index][source_name] = (
                    target_slice if stored_dtype == tq_dtype else target_slice.view(stored_dtype)
                )
                target_index += 1

        if non_empty_spans:
            read_aux_fields_batch(
                store,
                non_empty_spans,
                [source_name for _, source_name in selected_fields],
                out=direct_targets,
            )

        min_seqlen = min(sequence_lengths)
        max_seqlen = max(sequence_lengths)
        return {
            field_name: torch.nested.nested_tensor_from_jagged(
                buffer,
                offsets=offsets,
                min_seqlen=min_seqlen,
                max_seqlen=max_seqlen,
            )
            for field_name, buffer in buffers.items()
        }

    def resolve_fields(
        self,
        data: TensorDict,
        *,
        fields: Collection[str] | None = None,
    ) -> TensorDict:
        """Replace auxiliary reference columns in ``data`` with CPU jagged NestedTensors in place."""
        wanted_fields = None if fields is None else set(fields)
        for slot, slot_fields in self.slots.items():
            if slot not in data.keys():
                continue
            column = data.pop(slot)
            if data.batch_size and data.batch_size[0] == 0:
                continue
            selected_fields = [
                (field_name, source_name)
                for field_name, source_name in slot_fields.items()
                if wanted_fields is None or field_name in wanted_fields
            ]
            if selected_fields:
                for field_name, tensor in self._read_slot(selected_fields, column.tolist()).items():
                    data[field_name] = tensor
        return data

    def close(self) -> None:
        """Close the object-store connection if opened."""
        if self._store is not None:
            store, self._store = self._store, None
            store.close()
        self._field_schemas.clear()


async def _collect_owned_aux_references(
    client: AsyncTransferQueueClient,
    slots: Iterable[str],
) -> tuple[list[str], list[tuple[str, BatchMeta, list[AuxRef]]]]:
    """Collect distinct referenced object keys and unlinked stored reference batches."""
    object_keys: dict[str, None] = {}
    batches: list[tuple[str, BatchMeta, list[AuxRef]]] = []
    slot_names = tuple(slots)
    for partition_id in await client.async_get_partition_list():
        for slot in slot_names:
            metadata = await client.async_get_meta(
                data_fields=[slot],
                batch_size=0,
                partition_id=partition_id,
                mode="force_fetch",
            )
            if metadata.size == 0 or slot not in metadata.field_schema:
                continue
            owned_positions = [
                position
                for position, (ready, links) in enumerate(
                    zip(metadata.production_status.tolist(), metadata._links, strict=True)
                )
                if ready == 1 and slot not in links
            ]
            if not owned_positions:
                continue
            owned_metadata = metadata.select_samples(owned_positions)
            stored = await client.storage_manager.get_data(owned_metadata)
            references: list[AuxRef] = stored.get(slot).tolist()
            for reference in references:
                for segment in reference.segments:
                    for name in segment.names:
                        object_keys[segment.dir_prefix + name] = None
            batches.append((slot, owned_metadata, references))
    return list(object_keys), batches


def save_aux_checkpoint(client: TransferQueueClient, aux_client: AuxStoreClient, tmp_dir: Path) -> bool:
    """Archive referenced auxiliary objects and report whether an archive was written."""
    object_keys, _ = client._run_coroutine(_collect_owned_aux_references(client, aux_client.slots))
    if not object_keys:
        return False

    from vllm.distributed.aux_output_connector.object_store import _get_batch

    store = aux_client.get_store()
    directory_indexes: dict[str, int] = {}
    entries = []
    with open(tmp_dir / _AUX_OBJECTS_FILE, "wb") as objects_file:
        for start in range(0, len(object_keys), _OBJECTS_PER_BATCH):
            keys = object_keys[start : start + _OBJECTS_PER_BATCH]
            objects = _get_batch(store, keys, time.monotonic() + _OBJECT_READ_TIMEOUT_S, _OBJECT_READ_TIMEOUT_S)
            for key in keys:
                prefix_end = key.rfind("/") + 1
                dir_prefix, name = key[:prefix_end], key[prefix_end:]
                dir_index = directory_indexes.setdefault(dir_prefix, len(directory_indexes))
                offset = objects_file.tell()
                length = objects_file.write(objects.pop(key))
                entries.append({"dir_index": dir_index, "name": name, "offset": offset, "length": length})

    with open(tmp_dir / AUX_MANIFEST_FILE, "w") as manifest_file:
        json.dump({"dir_prefixes": list(directory_indexes), "objects": entries}, manifest_file)
    return True


def load_aux_checkpoint(client: TransferQueueClient, aux_client: AuxStoreClient, checkpoint_dir: Path) -> None:
    """Restore archived auxiliary objects under ``restore_key_prefix`` and rebind stored references."""
    needed_keys, batches = client._run_coroutine(_collect_owned_aux_references(client, aux_client.slots))
    if not needed_keys:
        return

    with open(checkpoint_dir / AUX_MANIFEST_FILE) as manifest_file:
        manifest = json.load(manifest_file)
    dir_prefixes = manifest["dir_prefixes"]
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

    directory_map = dict(zip(dir_prefixes, restored_dirs, strict=True))
    for slot, owned_metadata, references in batches:
        remapped_column = NonTensorStack(
            *(
                AuxRef(
                    seq_len=reference.seq_len,
                    start=reference.start,
                    segments=tuple(
                        AuxSegment(directory_map[segment.dir_prefix], segment.names, segment.lengths)
                        for segment in reference.segments
                    ),
                )
                for reference in references
            )
        )
        remapped_data = TensorDict({slot: remapped_column}, batch_size=[len(references)])
        client._run_coroutine(client.storage_manager.put_data(remapped_data, owned_metadata))
