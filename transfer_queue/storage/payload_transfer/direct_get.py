# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Final CPU storage shared by the requests for one SimpleStorage GET."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from itertools import accumulate, pairwise
from threading import Lock
from typing import Any

import numpy as np
import torch


def _parse_shape(raw: Any) -> tuple[int, ...] | None:
    try:
        shape = tuple(int(d) for d in raw)
    except (TypeError, ValueError):
        return None
    return None if any(d < 0 for d in shape) else shape


@dataclass(eq=False)
class OutputColumn:
    """Preallocated CPU output column shared across one GET's per-SU requests.

    Layout by mode:
    - Uniform / 0-D scalar (``offsets is None``): ``shape`` is ``(batch_size, *row_shape)``.
    - Leading-dim ragged (``offsets is not None``): ``shape`` is ``(total_leading_elems, *tail_shape)``
      and ``offsets`` holds ``batch_size + 1`` cumulative leading-element counts (not bytes).
    """

    shape: tuple[int, ...]
    dtype: torch.dtype
    offsets: tuple[int, ...] | None = None
    group_size: int = 1
    buffer: np.ndarray = field(init=False, repr=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)
    _rows: tuple[torch.Tensor, ...] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # Workers and the caller each wrap these raw bytes in their own thread's PyTorch
        # context (avoiding cross-thread inference_mode errors without toggling global state).
        self.buffer = np.empty(math.prod(self.shape) * self.dtype.itemsize, dtype=np.uint8)

    def byte_rows(self) -> tuple[torch.Tensor, ...]:
        """Lazily split ``buffer`` into per-row 1-D ``uint8`` views when scatter is needed.

        Only the one-time split holds ``_lock``; copies run lock-free.
        """
        with self._lock:
            if self._rows is None:
                unit_bytes = math.prod(self.shape[1:]) * self.dtype.itemsize
                flat = torch.from_numpy(self.buffer)
                if self.offsets is None:
                    self._rows = flat.split(unit_bytes)
                else:
                    self._rows = flat.split([(b - a) * unit_bytes for a, b in pairwise(self.offsets)])
            return self._rows

    @cached_property
    def values(self) -> torch.Tensor:
        """Wrap received bytes on the caller thread, including partial fallback."""
        if not self.buffer.size:
            return torch.empty(self.shape, dtype=self.dtype, device="cpu")
        return torch.from_numpy(self.buffer).view(self.dtype).view(self.shape)

    @classmethod
    def allocate(cls, schema: Any, size: int, group_size: int) -> OutputColumn | None:
        """Accept scalars, uniform rows and rows varying only in the leading dimension."""
        if size <= 0 or not isinstance(schema, Mapping) or schema.get("is_non_tensor"):
            return None
        dtype = schema.get("dtype")
        if not isinstance(dtype, torch.dtype):
            return None
        rows = schema.get("per_sample_shapes")
        if rows is not None and len(rows) != size:
            return None
        first = _parse_shape(rows[0] if rows is not None else schema.get("shape"))
        if first is None:
            return None

        if rows is None or all(row == rows[0] for row in rows):
            # A 1-D [B] tensor may have schema (1,) even though the SU stores 0-D scalars ().
            if first == (1,):
                return None
            # 0-D scalars (first == ()) and non-empty uniform rows (first[0] > 0) use dense storage.
            if not first or first[0]:
                return cls((size, *first), dtype, group_size=group_size)
            # Zero-length uniform rows (0, *tail) need explicit offsets for nested_tensor_from_jagged.
            lengths = [0] * size
        else:
            # Ragged columns require a leading dimension to vary and skip kv_link bulk broadcast.
            if group_size > 1 or not first:
                return None
            lengths = []
            for raw in rows:
                shape = _parse_shape(raw)
                if not shape or shape[1:] != first[1:]:
                    return None
                lengths.append(shape[0])
        offsets = tuple(accumulate(lengths, initial=0))
        return cls((offsets[-1], *first[1:]), dtype, offsets)

    def row(self, i: int) -> torch.Tensor:
        """Read a successfully written row when another request fell back."""
        if self.offsets is None:
            return self.values[i]
        return self.values[self.offsets[i] : self.offsets[i + 1]]

    def finish(self) -> torch.Tensor:
        """Expand shared rows and wrap a fully written column without copying it."""
        values = self.values
        if self.group_size > 1 and values.numel():
            # Each aligned kv_link group only wrote slot 0; broadcast it into sibling slots.
            grouped = values.view(len(values) // self.group_size, self.group_size, -1)
            grouped[:, 1:].copy_(grouped[:, :1])
        if self.offsets is not None:
            lengths = [b - a for a, b in pairwise(self.offsets)]
            return torch.nested.nested_tensor_from_jagged(
                values,
                offsets=torch.tensor(self.offsets, dtype=torch.int64, device="cpu"),
                min_seqlen=min(lengths),
                max_seqlen=max(lengths),
            )
        if values.ndim == 1:
            return values
        return torch.nested.as_nested_tensor(values, layout=torch.jagged, device="cpu")


@dataclass(frozen=True)
class DirectTensorDestination:
    """Disjoint output rows for a single request in reply order."""

    column: OutputColumn
    positions: range | tuple[int, ...]
