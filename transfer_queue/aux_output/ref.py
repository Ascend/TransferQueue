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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class AuxSlotSpec:
    slot: str
    fields: tuple[str, ...]
    vllm_fields: tuple[str, ...]
    target_dtypes: tuple[torch.dtype, ...]


AUX_SLOT = "__aux__"
AUX_TEACHER_SLOT = "__aux_teacher__"
AUX_FIELD = "routed_experts"
AUX_SPECS: tuple[AuxSlotSpec, ...] = (
    AuxSlotSpec(
        slot=AUX_SLOT,
        fields=(AUX_FIELD,),
        vllm_fields=("routed_experts",),
        target_dtypes=(torch.int16,),
    ),
    AuxSlotSpec(
        slot=AUX_TEACHER_SLOT,
        fields=("teacher_ids", "teacher_logprobs"),
        vllm_fields=("topk_token_ids", "topk_logprobs"),
        target_dtypes=(torch.int32, torch.float32),
    ),
)
AUX_SLOTS: frozenset[str] = frozenset(spec.slot for spec in AUX_SPECS)
AUX_VIRTUAL_FIELD_SCHEMA: dict[str, Any] = {
    "dtype": None,
    "shape": None,
    "is_nested": False,
    "is_non_tensor": True,
}

# 8-tuple: (dir_prefix, seg_start, first_end, block_size, hash_nbytes, packed_hashes, tail_name, seg_end)
AuxSeg = tuple[str, int, int, int, int, bytes, str | None, int]


@dataclass(frozen=True, slots=True)
class AuxRef:
    """Compact object-store reference for a sample's auxiliary-output spans."""

    seq_len: int
    segs: tuple[AuxSeg, ...]

    @classmethod
    def from_spans(cls, spans: Sequence[tuple[str, int, int]], seq_len: int) -> "AuxRef":
        if not spans:
            raise ValueError("AuxRef requires at least one span")
        segs: list[AuxSeg] = []
        directory = ""
        start = first_end = stride = width = 0
        end = spans[0][1]
        hashes = bytearray()

        def flush(tail: str | None = None) -> None:
            nonlocal directory
            segs.append((directory, start, first_end, stride, width, bytes(hashes), tail, end))
            hashes.clear()
            directory = ""

        for key, lo, hi in spans:
            prefix, sep, name = key.rpartition("/")
            if not prefix or not sep or not name or lo != end or not (0 <= lo < hi <= seq_len):
                raise ValueError(f"Invalid aux span {(key, lo, hi)!r} after {end}")
            path = prefix + "/"
            tail = name.startswith("tail-")
            raw = b"" if tail else bytes.fromhex(name)

            if directory and (
                path != directory or (not tail and (len(raw) != width or (stride and hi - lo != stride)))
            ):
                flush()
            if not directory:
                directory, start = path, lo
                first_end, stride, width = (lo if tail else hi), 0, len(raw)
            elif not tail and not stride:
                stride = hi - lo

            end = hi
            if tail:
                flush(name)
            else:
                hashes.extend(raw)

        if directory:
            flush()
        return cls(seq_len=seq_len, segs=tuple(segs))

    @property
    def is_empty(self) -> bool:
        return not self.segs or self.segs[0][1] == self.segs[-1][7]

    def zero_like(self, seq_len: int) -> "AuxRef":
        if seq_len < 0:
            raise ValueError(f"Invalid seq_len {seq_len}")
        if not self.segs:
            return AuxRef(seq_len=seq_len, segs=())
        d, s, _, _, w, hashes, tail, _ = self.segs[0]
        first_seg: AuxSeg = (d, s, s, 0, w, hashes[:w], None, s) if w and hashes else (d, s, s, 0, 0, b"", tail, s)
        return AuxRef(seq_len=seq_len, segs=(first_seg,))

    def probe_span(self) -> tuple[str, int, int]:
        d, s, _, _, w, hashes, tail, _ = self.segs[0]
        name = hashes[:w].hex() if w and hashes else tail
        assert name is not None
        return (d + name, s, s + 1)

    def remap_dirs(self, dir_map: Mapping[str, str]) -> "AuxRef":
        return AuxRef(
            seq_len=self.seq_len,
            segs=tuple((dir_map[seg[0]], *seg[1:]) for seg in self.segs),
        )

    def to_meta(self) -> dict[str, Any]:
        return {"seq_len": self.seq_len, "segs": [list(seg) for seg in self.segs]}

    @classmethod
    def from_meta(cls, meta: Mapping[str, Any]) -> "AuxRef":
        return cls(seq_len=meta["seq_len"], segs=tuple(tuple(seg) for seg in meta["segs"]))

    def to_spans(self) -> list[tuple[str, int, int]]:
        out: list[tuple[str, int, int]] = []
        for directory, start, first_end, stride, width, hashes, tail, end in self.segs:
            cursor = start
            count = len(hashes) // width if width else 0
            for i in range(count):
                name = hashes[i * width : (i + 1) * width].hex()
                stop = first_end if i == 0 else cursor + stride
                if stop > cursor:
                    out.append((directory + name, cursor, stop))
                cursor = stop
            if tail is not None and end > cursor:
                out.append((directory + tail, cursor, end))
        return out
