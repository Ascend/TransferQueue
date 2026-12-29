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

"""Select one shard of a PUT or UPDATE without materializing rows the codec can gather."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import itemgetter
from typing import Any

import torch
from tensordict import NonTensorStack

from transfer_queue.utils.tensor_utils import JaggedColumn


def regular_rows(rows: Sequence[int]) -> range | None:
    """Return the positive-stride range shared by reads and writes, if one exists."""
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
class WriteBatch:
    """Source columns shared by the peers of one PUT or UPDATE."""

    fields: dict[str, Any]
    matrices: dict[str, torch.Tensor] = field(default_factory=dict, init=False)


class WriteShard:
    """Rows routed to one peer. Positions refer to the original batch, including on retry."""

    def __init__(self, batch: WriteBatch, positions: list[int] | None):
        self.batch = batch
        self.positions = positions
        self.rows = regular_rows(positions) if positions is not None else None
        self.indices: torch.Tensor | None = None
        self.fields: dict[str, Any] = batch.fields if positions is None else {}

    @classmethod
    def full(cls, fields: dict[str, Any]) -> "WriteShard":
        """Send all fields as supplied by a direct transport caller."""
        return cls(WriteBatch(fields), None)

    def index_tensor(self) -> torch.Tensor:
        """Share the same row index across columns."""
        if self.indices is None:
            self.indices = torch.tensor(self.positions, device="cpu")
        return self.indices

    def select(self, value: Any) -> Any:
        """Select ordinary rows for the multipart encoder or the RDMA fallback."""
        positions = self.positions
        if positions is None:
            return value
        if isinstance(value, JaggedColumn):
            return value.select(positions)
        if isinstance(value, torch.Tensor):
            rows = self.rows
            if rows is not None:
                return value[rows.start : rows.stop : rows.step]
            return torch.index_select(value, 0, self.index_tensor().to(value.device))
        if isinstance(value, NonTensorStack):
            items = value.tolist()
            return NonTensorStack(*(items[i] for i in positions))
        if isinstance(value, list):
            return [value[positions[0]]] if len(positions) == 1 else list(itemgetter(*positions)(value))
        return value[positions]
