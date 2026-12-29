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

"""Checkpoint archiving and restoration for external auxiliary objects."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from transfer_queue.aux_output.ref import AUX_SLOTS, AUX_VIRTUAL_FIELD_SCHEMA, AuxRef

if TYPE_CHECKING:
    from transfer_queue.client import AsyncTransferQueueClient, TransferQueueClient

_AUX_MANIFEST_FILE = "aux_manifest.json"
_AUX_OBJECTS_FILE = "aux_objects.bin"
_OBJECTS_PER_BATCH = 64
_OBJECT_READ_TIMEOUT_S = 600.0


async def _collect_object_keys(
    client: AsyncTransferQueueClient,
    *,
    rows_to_rebind: dict[tuple[str, str], list[tuple[int, AuxRef]]] | None = None,
) -> list[str]:
    """Return distinct object keys in first-seen order across all partitions."""
    object_keys: dict[str, None] = {}
    partitions = await client.async_kv_list()
    for partition_id, key_tags in partitions.items():
        if not key_tags:
            continue
        ready = await client.async_kv_exists(list(key_tags), partition_id, resolve_aux=False)
        # KV metadata only includes fields shared by every key in the batch.
        keys_by_slots: dict[tuple[str, ...], list[str]] = {}
        for key, fields in ready.items():
            slots = tuple(slot for slot in AUX_SLOTS if slot in fields)
            if slots:
                keys_by_slots.setdefault(slots, []).append(key)

        for slots, group_keys in keys_by_slots.items():
            metadata = await client.async_kv_retrieve_meta(group_keys, partition_id, resolve_aux=False)
            for index, row_metadata in zip(metadata.global_indexes, metadata._custom_backend_meta, strict=True):
                for slot in slots:
                    if slot not in row_metadata:
                        continue
                    reference = AuxRef.from_meta(row_metadata[slot])
                    if rows_to_rebind is not None:
                        rows_to_rebind.setdefault((partition_id, slot), []).append((index, reference))
                    for object_key in reference.iter_object_keys():
                        object_keys[object_key] = None
    return list(object_keys)


def save_aux_checkpoint(client: TransferQueueClient, tmp_dir: Path) -> bool:
    """Archive referenced auxiliary objects into ``tmp_dir`` and report whether any were saved."""
    if client._aux is None:
        return False
    object_keys = client._run_coroutine(_collect_object_keys(client))
    if not object_keys:
        return False

    store = client._aux.get_store()
    directory_indexes: dict[str, int] = {}
    entries = []
    with open(tmp_dir / _AUX_OBJECTS_FILE, "wb") as objects_file:
        for start in range(0, len(object_keys), _OBJECTS_PER_BATCH):
            keys = object_keys[start : start + _OBJECTS_PER_BATCH]
            objects = store.get_batch_bytes(keys, timeout_s=_OBJECT_READ_TIMEOUT_S)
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


def load_aux_checkpoint(client: TransferQueueClient, checkpoint_dir: Path, meta: Mapping[str, Any]) -> None:
    """Restore archived auxiliary objects under ``restore_key_prefix`` and rebind live references."""
    if not meta.get("aux_saved") or client._aux is None:
        return
    rows_to_rebind: dict[tuple[str, str], list[tuple[int, AuxRef]]] = {}
    needed_keys = set(client._run_coroutine(_collect_object_keys(client, rows_to_rebind=rows_to_rebind)))
    if not needed_keys:
        return

    with open(checkpoint_dir / _AUX_MANIFEST_FILE) as manifest_file:
        manifest = json.load(manifest_file)
    dir_prefixes = manifest["dir_prefixes"]
    # The live queue may have gained rows after the controller snapshot was taken.
    entries = []
    for entry in manifest["objects"]:
        key = dir_prefixes[entry["dir_index"]] + entry["name"]
        if key in needed_keys:
            entries.append(entry)
            needed_keys.remove(key)
    if needed_keys:
        raise RuntimeError(f"Missing auxiliary object {needed_keys.pop()!r} in {checkpoint_dir}")

    restore_prefix = client._aux.config.restore_key_prefix
    restore_id = uuid.uuid4().hex[:8]
    restored_dirs = [f"{restore_prefix}{restore_id}_{index}/" for index in range(len(dir_prefixes))]
    store = client._aux.get_store()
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
    for (partition_id, slot), references in rows_to_rebind.items():
        remapped = {index: {slot: reference.remap_dirs(directory_map).to_meta()} for index, reference in references}
        updated = client._run_coroutine(
            client.storage_manager.notify_data_update(
                partition_id, list(remapped), {slot: dict(AUX_VIRTUAL_FIELD_SCHEMA)}, remapped, ready=True
            )
        )
        if not updated:
            raise RuntimeError(f"Failed to rebind auxiliary metadata for slot {slot!r} in partition {partition_id!r}")
