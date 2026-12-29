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

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch


class AuxField(NamedTuple):
    """Map a vLLM object field to the name and dtype returned by TransferQueue (``None`` keeps stored dtype)."""

    tq_name: str
    vllm_name: str
    tq_dtype: torch.dtype | None = None


AUX_SLOT = "__aux__"
AUX_TEACHER_SLOT = "__aux_teacher__"
AUX_HIDDEN_SLOT = "__aux_hidden__"
AUX_TEACHER_HIDDEN_SLOT = "__aux_teacher_hidden__"
AUX_SLOTS: dict[str, tuple[AuxField, ...]] = {
    AUX_SLOT: (AuxField(tq_name="routed_experts", vllm_name="routed_experts", tq_dtype=torch.int16),),
    AUX_TEACHER_SLOT: (
        AuxField(tq_name="teacher_ids", vllm_name="topk_token_ids", tq_dtype=torch.int32),
        AuxField(tq_name="teacher_logprobs", vllm_name="topk_logprobs", tq_dtype=torch.float32),
    ),
    AUX_HIDDEN_SLOT: (AuxField(tq_name="hidden_states", vllm_name="hidden_states", tq_dtype=None),),
    AUX_TEACHER_HIDDEN_SLOT: (AuxField(tq_name="teacher_hidden_states", vllm_name="hidden_states", tq_dtype=None),),
}
AUX_VIRTUAL_FIELD_SCHEMA: dict[str, Any] = {
    "dtype": None,
    "shape": None,
    "is_nested": False,
    "is_non_tensor": True,
}


class AuxSegment(NamedTuple):
    """Contiguous auxiliary object-store blocks sharing one directory prefix."""

    dir_prefix: str
    names: tuple[str, ...]
    lengths: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class AuxRef:
    """Compact object-store reference for a sample's auxiliary-output spans."""

    seq_len: int
    start: int
    segments: tuple[AuxSegment, ...]

    @classmethod
    def from_spans(cls, spans: Sequence[tuple[str, int, int]], seq_len: int) -> "AuxRef":
        if not spans:
            raise ValueError("AuxRef requires at least one span")
        segments: list[AuxSegment] = []
        current_dir = ""
        names: list[str] = []
        lengths: list[int] = []
        cursor = spans[0][1]

        for object_key, span_start, span_end in spans:
            prefix, separator, name = object_key.rpartition("/")
            if (
                not prefix
                or not separator
                or not name
                or span_start != cursor
                or not (0 <= span_start < span_end <= seq_len)
            ):
                raise ValueError(f"Invalid aux span {(object_key, span_start, span_end)!r} after {cursor}")
            span_dir = prefix + "/"
            if current_dir and span_dir != current_dir:
                segments.append(AuxSegment(current_dir, tuple(names), tuple(lengths)))
                names.clear()
                lengths.clear()
            current_dir = span_dir
            names.append(name)
            lengths.append(span_end - span_start)
            cursor = span_end

        segments.append(AuxSegment(current_dir, tuple(names), tuple(lengths)))
        return cls(seq_len=seq_len, start=spans[0][1], segments=tuple(segments))

    @property
    def span_bounds(self) -> tuple[int, int]:
        end = self.start
        for segment in self.segments:
            end += sum(segment.lengths)
        return (self.start, end)

    @property
    def is_empty(self) -> bool:
        return self.segments[0].lengths == (0,)

    def zero_like(self, seq_len: int) -> "AuxRef":
        """Return an all-zero ref of ``seq_len`` rows that keeps this ref's first object as a schema probe."""
        if seq_len < 0:
            raise ValueError(f"Invalid seq_len {seq_len}")
        first_segment = self.segments[0]
        probe_segment = AuxSegment(first_segment.dir_prefix, (first_segment.names[0],), (0,))
        return AuxRef(seq_len=seq_len, start=self.start, segments=(probe_segment,))

    def iter_object_keys(self) -> Iterator[str]:
        """Yield referenced objects in order, including the schema probe retained by zero_like()."""
        for segment in self.segments:
            for name in segment.names:
                yield segment.dir_prefix + name

    def probe_span(self) -> tuple[str, int, int]:
        """Return a one-row span at the original token position, even for a shorter padding sample."""
        first_segment = self.segments[0]
        return (first_segment.dir_prefix + first_segment.names[0], self.start, self.start + 1)

    def remap_dirs(self, dir_map: Mapping[str, str]) -> "AuxRef":
        return AuxRef(
            seq_len=self.seq_len,
            start=self.start,
            segments=tuple(
                AuxSegment(dir_map[segment.dir_prefix], segment.names, segment.lengths) for segment in self.segments
            ),
        )

    def to_meta(self) -> dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "start": self.start,
            "segments": [[segment.dir_prefix, list(segment.names), list(segment.lengths)] for segment in self.segments],
        }

    @classmethod
    def from_meta(cls, meta: Mapping[str, Any]) -> "AuxRef":
        return cls(
            seq_len=meta["seq_len"],
            start=meta["start"],
            segments=tuple(
                AuxSegment(dir_prefix, tuple(names), tuple(lengths)) for dir_prefix, names, lengths in meta["segments"]
            ),
        )

    def to_spans(self) -> list[tuple[str, int, int]]:
        if self.is_empty:
            return []
        spans: list[tuple[str, int, int]] = []
        cursor = self.start
        for segment in self.segments:
            for name, length in zip(segment.names, segment.lengths, strict=True):
                end = cursor + length
                spans.append((segment.dir_prefix + name, cursor, end))
                cursor = end
        return spans
