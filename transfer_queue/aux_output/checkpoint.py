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

import json
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from transfer_queue.aux_output.ref import AUX_SPECS, AUX_VIRTUAL_FIELD_SCHEMA, AuxRef

if TYPE_CHECKING:
    from transfer_queue.client import AsyncTransferQueueClient, TransferQueueClient

_AUX_MANIFEST_FILE = "aux_manifest.json"
_AUX_OBJECTS_FILE = "aux_objects.bin"
_AUX_CKPT_BATCH_KEYS = 1024
_AUX_CKPT_MAX_OBJECTS = 64
_AUX_CKPT_MAX_BYTES = 64 * 1024 * 1024
_AUX_CKPT_TIMEOUT_S = 600.0


async def _scan_alive_aux_rows(
    client: AsyncTransferQueueClient,
) -> tuple[dict[tuple[str, str], list[tuple[int, AuxRef]]], list[tuple[str, str]]]:
    partitions = await client.async_kv_list(partition_id=None) or {}
    alive_rows: dict[tuple[str, str], list[tuple[int, AuxRef]]] = {}
    unique_objs: list[tuple[str, str]] = []
    seen_objs: set[tuple[str, str]] = set()
    for partition_id, key_tags in partitions.items():
        all_keys = list(key_tags.keys())
        keys_by_slots: dict[tuple[str, ...], list[str]] = {}
        for batch_start in range(0, len(all_keys), _AUX_CKPT_BATCH_KEYS):
            key_batch = all_keys[batch_start : batch_start + _AUX_CKPT_BATCH_KEYS]
            ready_map = await client.async_kv_exists(key_batch, partition_id, resolve_aux=False)
            for sample_key, ready_fields in ready_map.items():
                ready_set = set(ready_fields)
                if slots := tuple(spec.slot for spec in AUX_SPECS if spec.slot in ready_set):
                    keys_by_slots.setdefault(slots, []).append(sample_key)
        for slots, group_keys in keys_by_slots.items():
            for batch_start in range(0, len(group_keys), _AUX_CKPT_BATCH_KEYS):
                batch_meta = await client.async_kv_retrieve_meta(
                    group_keys[batch_start : batch_start + _AUX_CKPT_BATCH_KEYS],
                    partition_id,
                    create=False,
                    resolve_aux=False,
                )
                for global_idx, backend_meta in zip(
                    batch_meta.global_indexes, batch_meta._custom_backend_meta, strict=True
                ):
                    for slot in slots:
                        if slot in backend_meta:
                            ref = AuxRef.from_meta(backend_meta[slot])
                            alive_rows.setdefault((partition_id, slot), []).append((global_idx, ref))
                            spans = [ref.probe_span()] if ref.is_empty and ref.segs else ref.to_spans()
                            for object_key, _, _ in spans:
                                dir_prefix, _, obj_name = object_key.rpartition("/")
                                obj_id = (dir_prefix, obj_name)
                                if obj_id not in seen_objs:
                                    seen_objs.add(obj_id)
                                    unique_objs.append(obj_id)
    return alive_rows, unique_objs


def save_aux_checkpoint(client: TransferQueueClient, tmp_dir: Path) -> bool:
    if client._aux is None:
        return False
    alive_rows, unique_objs = client._run_coroutine(_scan_alive_aux_rows(client))
    if not alive_rows:
        return False

    dir_prefixes = list(dict.fromkeys(dir_prefix for dir_prefix, _ in unique_objs))
    dir_to_idx = {dir_prefix: dir_idx for dir_idx, dir_prefix in enumerate(dir_prefixes)}
    from vllm.distributed.aux_output_connector.object_store import _get_batch

    store = client._aux.get_store()
    manifest_objects: list[dict[str, Any]] = []
    offset = 0
    with open(tmp_dir / _AUX_OBJECTS_FILE, "wb") as objects_file:
        for batch_start in range(0, len(unique_objs), _AUX_CKPT_MAX_OBJECTS):
            chunk = unique_objs[batch_start : batch_start + _AUX_CKPT_MAX_OBJECTS]
            chunk_keys = [f"{dir_prefix}/{obj_name}" for dir_prefix, obj_name in chunk]
            fetched = _get_batch(store, chunk_keys, time.monotonic() + _AUX_CKPT_TIMEOUT_S, _AUX_CKPT_TIMEOUT_S)
            for (dir_prefix, obj_name), full_key in zip(chunk, chunk_keys, strict=True):
                payload = fetched[full_key]
                objects_file.write(payload)
                length = len(payload)
                manifest_objects.append(
                    {"dir_idx": dir_to_idx[dir_prefix], "name": obj_name, "offset": offset, "length": length}
                )
                offset += length

    with open(tmp_dir / _AUX_MANIFEST_FILE, "w") as manifest_file:
        json.dump({"version": 1, "dir_prefixes": dir_prefixes, "objects": manifest_objects}, manifest_file)
    return True


def load_aux_checkpoint(client: TransferQueueClient, checkpoint_dir: Path, meta: Mapping[str, Any]) -> None:
    if not meta.get("aux_saved"):
        return
    if client._aux is None:
        raise RuntimeError(
            f"Checkpoint {checkpoint_dir} contains external auxiliary references, "
            "but aux_object_store is not configured."
        )
    alive_rows, unique_objs = client._run_coroutine(_scan_alive_aux_rows(client))
    if not alive_rows:
        return

    with open(checkpoint_dir / _AUX_MANIFEST_FILE) as manifest_file:
        manifest = json.load(manifest_file)
    dir_prefixes: list[str] = manifest["dir_prefixes"]
    needed_objs = set(unique_objs)
    selected_entries = [
        entry for entry in manifest["objects"] if (dir_prefixes[entry["dir_idx"]], entry["name"]) in needed_objs
    ]
    if len(selected_entries) < len(needed_objs):
        archived_objs = {(dir_prefixes[entry["dir_idx"]], entry["name"]) for entry in selected_entries}
        raise RuntimeError(f"Missing auxiliary object {(needed_objs - archived_objs).pop()!r} in {checkpoint_dir}")

    restore_prefix = client._aux.config["restore_key_prefix"]
    restore_id = uuid.uuid4().hex[:8]
    new_dirs = [f"{restore_prefix}{restore_id}_{dir_idx}" for dir_idx in range(len(dir_prefixes))]
    dir_slash_map = {f"{old_dir}/": f"{new_dir}/" for old_dir, new_dir in zip(dir_prefixes, new_dirs, strict=True)}

    store = client._aux.get_store()
    batch_keys: list[str] = []
    batch_payloads: list[bytes] = []
    batch_bytes = 0
    with open(checkpoint_dir / _AUX_OBJECTS_FILE, "rb") as objects_file:
        for entry in selected_entries:
            objects_file.seek(entry["offset"])
            payload = objects_file.read(int(entry["length"]))
            if batch_keys and (
                len(batch_keys) >= _AUX_CKPT_MAX_OBJECTS or batch_bytes + len(payload) > _AUX_CKPT_MAX_BYTES
            ):
                store.put_batch(batch_keys, batch_payloads)
                batch_keys.clear()
                batch_payloads.clear()
                batch_bytes = 0
            batch_keys.append(f"{new_dirs[entry['dir_idx']]}/{entry['name']}")
            batch_payloads.append(payload)
            batch_bytes += len(payload)
        if batch_keys:
            store.put_batch(batch_keys, batch_payloads)

    async def _rebind_all() -> None:
        for (partition_id, slot), row_refs in alive_rows.items():
            remapped_meta = {
                global_idx: {slot: ref.remap_dirs(dir_slash_map).to_meta()} for global_idx, ref in row_refs
            }
            updated = await client.storage_manager.notify_data_update(
                partition_id,
                [global_idx for global_idx, _ in row_refs],
                {slot: dict(AUX_VIRTUAL_FIELD_SCHEMA)},
                remapped_meta,
                ready=True,
            )
            if not updated:
                raise RuntimeError(
                    f"Failed to rebind auxiliary metadata for slot {slot!r} in partition {partition_id!r}"
                )

    client._run_coroutine(_rebind_all())
