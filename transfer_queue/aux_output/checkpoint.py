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
    alive: dict[tuple[str, str], list[tuple[int, AuxRef]]] = {}
    unique_objs: list[tuple[str, str]] = []
    seen_objs: set[tuple[str, str]] = set()
    for pid, key_tags in partitions.items():
        all_keys = list(key_tags.keys())
        by_slots: dict[tuple[str, ...], list[str]] = {}
        for i in range(0, len(all_keys), _AUX_CKPT_BATCH_KEYS):
            ready_map = await client.async_kv_exists(all_keys[i : i + _AUX_CKPT_BATCH_KEYS], pid, resolve_aux=False)
            for k, ready_fields in ready_map.items():
                ready_set = set(ready_fields)
                if slots := tuple(spec.slot for spec in AUX_SPECS if spec.slot in ready_set):
                    by_slots.setdefault(slots, []).append(k)
        for slots, group_keys in by_slots.items():
            for i in range(0, len(group_keys), _AUX_CKPT_BATCH_KEYS):
                raw = await client.async_kv_retrieve_meta(
                    group_keys[i : i + _AUX_CKPT_BATCH_KEYS], pid, create=False, resolve_aux=False
                )
                for gidx, m in zip(raw.global_indexes, raw._custom_backend_meta, strict=True):
                    for slot in slots:
                        if slot in m:
                            ref = AuxRef.from_meta(m[slot])
                            alive.setdefault((pid, slot), []).append((gidx, ref))
                            spans = [ref.probe_span()] if ref.is_empty and ref.segs else ref.to_spans()
                            for key, _, _ in spans:
                                obj_id = key.rpartition("/")[::2]
                                if obj_id not in seen_objs:
                                    seen_objs.add(obj_id)
                                    unique_objs.append(obj_id)
    return alive, unique_objs


def save_aux_checkpoint(client: TransferQueueClient, tmp_dir: Path) -> bool:
    if client._aux is None:
        return False
    alive, unique_objs = client._run_coroutine(_scan_alive_aux_rows(client))
    if not alive:
        return False

    dir_prefixes = list(dict.fromkeys(d for d, _ in unique_objs))
    dir_to_idx = {d: i for i, d in enumerate(dir_prefixes)}
    from vllm.distributed.aux_output_connector.object_store import _get_batch

    store = client._aux.get_store()
    manifest_objects: list[dict[str, Any]] = []
    offset = 0
    with open(tmp_dir / _AUX_OBJECTS_FILE, "wb") as bin_f:
        for i in range(0, len(unique_objs), _AUX_CKPT_MAX_OBJECTS):
            chunk = unique_objs[i : i + _AUX_CKPT_MAX_OBJECTS]
            chunk_keys = [f"{d}/{n}" for d, n in chunk]
            fetched = _get_batch(store, chunk_keys, time.monotonic() + _AUX_CKPT_TIMEOUT_S, _AUX_CKPT_TIMEOUT_S)
            for (d, n), full_key in zip(chunk, chunk_keys, strict=True):
                payload = fetched[full_key]
                bin_f.write(payload)
                length = len(payload)
                manifest_objects.append({"dir_idx": dir_to_idx[d], "name": n, "offset": offset, "length": length})
                offset += length

    with open(tmp_dir / _AUX_MANIFEST_FILE, "w") as mf:
        json.dump({"version": 1, "dir_prefixes": dir_prefixes, "objects": manifest_objects}, mf)
    return True


def load_aux_checkpoint(client: TransferQueueClient, checkpoint_dir: Path, meta: Mapping[str, Any]) -> None:
    if not meta.get("aux_saved"):
        return
    if client._aux is None:
        raise RuntimeError(
            f"Checkpoint {checkpoint_dir} contains external auxiliary references, "
            "but aux_object_store is not configured."
        )
    alive, unique_objs = client._run_coroutine(_scan_alive_aux_rows(client))
    if not alive:
        return

    with open(checkpoint_dir / _AUX_MANIFEST_FILE) as mf:
        manifest = json.load(mf)
    dir_prefixes: list[str] = manifest["dir_prefixes"]
    needed = set(unique_objs)
    selected_objs = [o for o in manifest["objects"] if (dir_prefixes[o["dir_idx"]], o["name"]) in needed]
    if len(selected_objs) < len(needed):
        archived = {(dir_prefixes[o["dir_idx"]], o["name"]) for o in selected_objs}
        raise RuntimeError(f"Missing auxiliary object {(needed - archived).pop()!r} in {checkpoint_dir}")

    restore_prefix = client._aux.config["restore_key_prefix"]
    restore_id = uuid.uuid4().hex[:8]
    new_dirs = [f"{restore_prefix}{restore_id}_{i}" for i in range(len(dir_prefixes))]
    dir_slash_map = {f"{old_d}/": f"{new_d}/" for old_d, new_d in zip(dir_prefixes, new_dirs, strict=True)}

    store = client._aux.get_store()
    batch_keys: list[str] = []
    batch_payloads: list[bytes] = []
    batch_bytes = 0
    with open(checkpoint_dir / _AUX_OBJECTS_FILE, "rb") as bin_f:
        for obj in selected_objs:
            bin_f.seek(obj["offset"])
            payload = bin_f.read(int(obj["length"]))
            if batch_keys and (
                len(batch_keys) >= _AUX_CKPT_MAX_OBJECTS or batch_bytes + len(payload) > _AUX_CKPT_MAX_BYTES
            ):
                store.put_batch(batch_keys, batch_payloads)
                batch_keys.clear()
                batch_payloads.clear()
                batch_bytes = 0
            batch_keys.append(f"{new_dirs[obj['dir_idx']]}/{obj['name']}")
            batch_payloads.append(payload)
            batch_bytes += len(payload)
        if batch_keys:
            store.put_batch(batch_keys, batch_payloads)

    async def _rebind_all() -> None:
        for (pid, slot), entries in alive.items():
            remapped = {gidx: {slot: ref.remap_dirs(dir_slash_map).to_meta()} for gidx, ref in entries}
            ok = await client.storage_manager.notify_data_update(
                pid, [gidx for gidx, _ in entries], {slot: dict(AUX_VIRTUAL_FIELD_SCHEMA)}, remapped, ready=True
            )
            if not ok:
                raise RuntimeError(f"Failed to rebind auxiliary metadata for slot {slot!r} in partition {pid!r}")

    client._run_coroutine(_rebind_all())
