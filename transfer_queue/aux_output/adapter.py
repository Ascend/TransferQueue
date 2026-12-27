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

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import torch


class AuxStoreAdapter(Protocol):
    """Minimal object-store adapter boundary used by TransferQueue AuxOutput."""

    def read_fields_batch(
        self,
        spans_list: Sequence[Sequence[tuple[str, int, int]]],
        fields: Sequence[str],
        *,
        out: Sequence[Mapping[str, torch.Tensor] | None] | None = None,
    ) -> list[dict[str, torch.Tensor]]: ...

    def get_batch_bytes(
        self,
        keys: Sequence[str],
        *,
        timeout_s: float,
    ) -> dict[str, bytes]: ...

    def put_batch(self, keys: Sequence[str], values: Sequence[bytes]) -> None: ...

    def remove_prefix(self, prefix: str) -> None: ...

    def close(self) -> None: ...


class VllmAuxStoreAdapter:
    """Adapter around vLLM's public AuxObjectStore and batch field reader."""

    def __init__(self, store: Any, read_fields_batch_fn: Callable[..., Any]) -> None:
        self._store = store
        self._read_fields_batch = read_fields_batch_fn

    def read_fields_batch(
        self,
        spans_list: Sequence[Sequence[tuple[str, int, int]]],
        fields: Sequence[str],
        *,
        out: Sequence[Mapping[str, torch.Tensor] | None] | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        # Omit timeout_s to preserve vLLM's default wait semantics.
        if out is None:
            raw = self._read_fields_batch(self._store, spans_list, fields)
        else:
            raw = self._read_fields_batch(self._store, spans_list, fields, out=out)
        return [row_fields for row_fields, _, _ in raw]

    def _get_object_bytes(self, key: str, deadline: float, timeout_s: float) -> bytes:
        sleep_s = 0.001
        while True:
            if (data := self._store.get(key)) is not None:
                return data
            if (reason := self._store.get(f"{key}.dropped")) is not None:
                if (data := self._store.get(key)) is not None:
                    return data
                detail = reason.decode(errors="replace")
                raise RuntimeError(f"auxiliary-output object {key!r} is missing, and the engine dropped it: {detail}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"auxiliary-output object {key!r} is missing after {timeout_s}s")
            time.sleep(min(sleep_s, remaining))
            sleep_s = min(sleep_s * 4.0, 0.05)

    def get_batch_bytes(
        self,
        keys: Sequence[str],
        *,
        timeout_s: float,
    ) -> dict[str, bytes]:
        deadline = time.monotonic() + timeout_s
        return {key: self._get_object_bytes(key, deadline, timeout_s) for key in dict.fromkeys(keys)}

    def put_batch(self, keys: Sequence[str], values: Sequence[bytes]) -> None:
        self._store.put_batch(keys, values)

    def remove_prefix(self, prefix: str) -> None:
        self._store.remove_prefix(prefix)

    def close(self) -> None:
        self._store.close()


def create_aux_store_adapter(object_store: str, extra_config: dict[str, Any]) -> AuxStoreAdapter:
    from vllm.distributed.aux_output_connector.object_store import (
        create_aux_object_store,
        read_aux_fields_batch,
    )

    return VllmAuxStoreAdapter(create_aux_object_store(object_store, extra_config), read_aux_fields_batch)
