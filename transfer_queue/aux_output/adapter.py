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
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf


class VllmAuxStoreAdapter:
    """Read decoded fields for training and raw vLLM objects for checkpoints."""

    def __init__(self, store: Any, read_fields_batch_fn: Callable[..., Any], get_batch_fn: Callable[..., Any]) -> None:
        self._store = store
        self._read_fields_batch = read_fields_batch_fn
        self._get_batch = get_batch_fn

    def read_fields_batch(
        self,
        spans_list: Sequence[Sequence[tuple[str, int, int]]],
        fields: Sequence[str],
        *,
        out: Sequence[Mapping[str, torch.Tensor] | None] | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        rows = self._read_fields_batch(self._store, spans_list, fields, out=out)
        return [row_fields for row_fields, _, _ in rows]

    def get_batch_bytes(self, keys: Sequence[str], *, timeout_s: float) -> dict[str, bytes | memoryview]:
        deadline = time.monotonic() + timeout_s
        return self._get_batch(self._store, keys, deadline, timeout_s)

    def put_batch(self, keys: Sequence[str], values: Sequence[bytes]) -> None:
        self._store.put_batch(keys, values)

    def remove_prefix(self, prefix: str) -> None:
        self._store.remove_prefix(prefix)

    def close(self) -> None:
        self._store.close()


def create_aux_store_adapter(object_store: str, extra_config: DictConfig) -> VllmAuxStoreAdapter:
    from vllm.distributed.aux_output_connector.object_store import (
        _get_batch,
        create_aux_object_store,
        read_aux_fields_batch,
    )

    store_options = OmegaConf.to_container(extra_config, resolve=True)
    store = create_aux_object_store(object_store, store_options)
    return VllmAuxStoreAdapter(store, read_aux_fields_batch, get_batch_fn=_get_batch)
