# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The TransferQueue Team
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

"""Per-SU row selection for SimpleStorage PUT and UPDATE requests.

Evenly spaced row positions become zero-copy slice views. Irregular dense CPU
columns can either be gathered up front (ZMQ) or deferred via ``_IndexedRows``
until an RDMA copy worker writes into a staging window.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from operator import itemgetter
from typing import Any

import torch
from tensordict import NonTensorStack

from transfer_queue.utils.serial_utils import is_plain_cpu_tensor
from transfer_queue.utils.tensor_utils import JaggedColumn


def _regular_rows(rows: Sequence[int]) -> range | None:
    """Return a positive-stride ``range`` when ``rows`` is evenly spaced, else ``None``."""
    if not rows:
        raise ValueError("No positions specified for selection.")
    step = rows[1] - rows[0] if len(rows) > 1 else 1
    if step <= 0:
        return None
    for i in range(2, len(rows)):
        if rows[i] - rows[i - 1] != step:
            return None
    return range(rows[0], rows[-1] + 1, step)


@dataclass(slots=True)
class _IndexedRows:
    """Deferred gather descriptor for one irregular dense CPU column routed to one SU.

    ``tensor`` provides the original dtype and trailing row shape, ``indices`` is the
    1-D int64 row index tensor shared across fields in this SU shard, and ``matrix``
    is the ``(batch_rows, row_bytes)`` uint8 view shared across all SU shards.
    """

    tensor: torch.Tensor
    indices: torch.Tensor
    matrix: torch.Tensor


class WriteBatch:
    """Prepared columns for one PUT or UPDATE call, sliced per target SU via ``select()``.

    Caches ``(batch_rows, row_bytes)`` uint8 views in ``_matrices`` so irregular RDMA
    shards reuse one byte view per dense column across SUs.
    """

    def __init__(self, fields: dict[str, Any]):
        self._fields = fields
        self._matrices: dict[str, torch.Tensor] = {}

    def select(self, positions: list[int], *, indexed: bool = False) -> dict[str, Any]:
        """Select the rows routed to one storage unit, in request order."""
        shard: dict[str, Any] = {}
        rows = _regular_rows(positions)
        matrices = self._matrices
        indices = None
        for name, value in self._fields.items():
            if isinstance(value, JaggedColumn):
                shard[name] = value.select(positions)
            elif isinstance(value, torch.Tensor):
                if rows is not None:
                    shard[name] = value[rows.start : rows.stop : rows.step]
                    continue
                if indices is None:
                    indices = torch.tensor(positions, device="cpu")
                if indexed and is_plain_cpu_tensor(value) and value.is_contiguous() and value.numel():
                    if name not in matrices:
                        flat = value.detach().as_strided((value.numel(),), (1,))
                        matrices[name] = flat.view(torch.uint8).view(len(value), -1)
                    shard[name] = _IndexedRows(value, indices, matrices[name])
                else:
                    shard[name] = torch.index_select(value, 0, indices.to(value.device))
            elif isinstance(value, NonTensorStack):
                items = value.tolist()
                shard[name] = NonTensorStack(*(items[i] for i in positions))
            elif isinstance(value, list):
                shard[name] = [value[positions[0]]] if len(positions) == 1 else list(itemgetter(*positions)(value))
            else:
                shard[name] = value[positions]
        return shard
