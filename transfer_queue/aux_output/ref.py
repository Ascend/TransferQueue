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
from typing import Any, NamedTuple

import torch


@dataclass(frozen=True, slots=True)
class AuxSlotSpec:
    slot: str
    fields: tuple[str, ...]
    source_fields: tuple[str, ...]
    target_dtypes: tuple[torch.dtype, ...]


AUX_SLOT = "__aux__"
AUX_TEACHER_SLOT = "__aux_teacher__"
AUX_FIELD = "routed_experts"
AUX_SPECS: tuple[AuxSlotSpec, ...] = (
    AuxSlotSpec(
        slot=AUX_SLOT,
        fields=(AUX_FIELD,),
        source_fields=("routed_experts",),
        target_dtypes=(torch.int16,),
    ),
    AuxSlotSpec(
        slot=AUX_TEACHER_SLOT,
        fields=("teacher_ids", "teacher_logprobs"),
        source_fields=("topk_token_ids", "topk_logprobs"),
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


class AuxSeg(NamedTuple):
    """Run-length encoded segment of contiguous auxiliary object-store spans sharing one directory."""

    dir_prefix: str
    seg_start: int
    first_end: int
    block_size: int
    hash_nbytes: int
    packed_hashes: bytes
    tail_name: str | None
    seg_end: int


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
        dir_prefix = ""
        seg_start = first_end = block_size = hash_nbytes = 0
        seg_end = spans[0][1]
        packed_hashes = bytearray()

        def flush(tail_name: str | None = None) -> None:
            nonlocal dir_prefix
            segs.append(
                AuxSeg(
                    dir_prefix,
                    seg_start,
                    first_end,
                    block_size,
                    hash_nbytes,
                    bytes(packed_hashes),
                    tail_name,
                    seg_end,
                )
            )
            packed_hashes.clear()
            dir_prefix = ""

        for object_key, span_start, span_end in spans:
            prefix, sep, obj_name = object_key.rpartition("/")
            if (
                not prefix
                or not sep
                or not obj_name
                or span_start != seg_end
                or not (0 <= span_start < span_end <= seq_len)
            ):
                raise ValueError(f"Invalid aux span {(object_key, span_start, span_end)!r} after {seg_end}")
            span_dir = prefix + "/"
            is_tail = obj_name.startswith("tail-")
            hash_bytes = b"" if is_tail else bytes.fromhex(obj_name)

            if dir_prefix and (
                span_dir != dir_prefix
                or (
                    not is_tail
                    and (len(hash_bytes) != hash_nbytes or (block_size and span_end - span_start != block_size))
                )
            ):
                flush()
            if not dir_prefix:
                dir_prefix, seg_start = span_dir, span_start
                first_end = span_start if is_tail else span_end
                block_size = 0
                hash_nbytes = len(hash_bytes)
            elif not is_tail and not block_size:
                block_size = span_end - span_start

            seg_end = span_end
            if is_tail:
                flush(obj_name)
            else:
                packed_hashes.extend(hash_bytes)

        if dir_prefix:
            flush()
        return cls(seq_len=seq_len, segs=tuple(segs))

    @property
    def span_bounds(self) -> tuple[int, int]:
        return (self.segs[0].seg_start, self.segs[-1].seg_end)

    @property
    def is_empty(self) -> bool:
        return not self.segs or self.segs[0].seg_start == self.segs[-1].seg_end

    def zero_like(self, seq_len: int) -> "AuxRef":
        if seq_len < 0:
            raise ValueError(f"Invalid seq_len {seq_len}")
        if not self.segs:
            return AuxRef(seq_len=seq_len, segs=())
        first = self.segs[0]
        if first.hash_nbytes and first.packed_hashes:
            probe_seg = AuxSeg(
                first.dir_prefix,
                first.seg_start,
                first.seg_start,
                0,
                first.hash_nbytes,
                first.packed_hashes[: first.hash_nbytes],
                None,
                first.seg_start,
            )
        else:
            probe_seg = AuxSeg(
                first.dir_prefix,
                first.seg_start,
                first.seg_start,
                0,
                0,
                b"",
                first.tail_name,
                first.seg_start,
            )
        return AuxRef(seq_len=seq_len, segs=(probe_seg,))

    def probe_span(self) -> tuple[str, int, int]:
        first = self.segs[0]
        obj_name = (
            first.packed_hashes[: first.hash_nbytes].hex()
            if first.hash_nbytes and first.packed_hashes
            else first.tail_name
        )
        assert obj_name is not None
        return (first.dir_prefix + obj_name, first.seg_start, first.seg_start + 1)

    def remap_dirs(self, dir_map: Mapping[str, str]) -> "AuxRef":
        return AuxRef(
            seq_len=self.seq_len,
            segs=tuple(seg._replace(dir_prefix=dir_map[seg.dir_prefix]) for seg in self.segs),
        )

    def to_meta(self) -> dict[str, Any]:
        return {"seq_len": self.seq_len, "segs": [list(seg) for seg in self.segs]}

    @classmethod
    def from_meta(cls, meta: Mapping[str, Any]) -> "AuxRef":
        return cls(seq_len=meta["seq_len"], segs=tuple(AuxSeg(*seg) for seg in meta["segs"]))

    def to_spans(self) -> list[tuple[str, int, int]]:
        spans: list[tuple[str, int, int]] = []
        for seg in self.segs:
            cursor = seg.seg_start
            num_blocks = len(seg.packed_hashes) // seg.hash_nbytes if seg.hash_nbytes else 0
            for block_idx in range(num_blocks):
                hash_offset = block_idx * seg.hash_nbytes
                block_hash = seg.packed_hashes[hash_offset : hash_offset + seg.hash_nbytes].hex()
                block_end = seg.first_end if block_idx == 0 else cursor + seg.block_size
                if block_end > cursor:
                    spans.append((seg.dir_prefix + block_hash, cursor, block_end))
                cursor = block_end
            if seg.tail_name is not None and seg.seg_end > cursor:
                spans.append((seg.dir_prefix + seg.tail_name, cursor, seg.seg_end))
        return spans
