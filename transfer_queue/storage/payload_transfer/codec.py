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

"""Streaming chunk codec built on ``transfer_queue.utils.serial_utils``.

Standard fields are encoded and decoded through ``serial_utils.encode`` / ``serial_utils.decode``
so TransferQueue maintains a single serialization format, with two tensor streaming fast paths
tailored to RDMA staging windows:

1. Dense CPU rows selected by stride or index stream into the window without
   materializing the whole shard.
2. Jagged CPU columns and homogeneous lists of CPU tensors share the same tensor-list
   layout. The sender merges adjacent ranges and the receiver can reconstruct bounded
   contiguous slabs via ``serial_utils.split_tensor_list``.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeAlias, TypedDict

import numpy as np
import torch

from transfer_queue.storage.payload_transfer.base import DirectTensorDestination, PayloadReply
from transfer_queue.utils import serial_utils
from transfer_queue.utils.tensor_utils import JaggedColumn

# Target contiguous slab size when reconstructing homogeneous tensor lists on the receiver.
# Keeps whole rows intact while bounding memory pinned if a subset of rows is later cleared.
_TENSOR_LIST_SLAB_BYTES = 16 * 1024 * 1024


def _try_row_contiguous_2d_u8(tensor: torch.Tensor) -> torch.Tensor | None:
    """Return a zero-copy 2-D ``(N, row_bytes)`` strided ``uint8`` view when dim 1.. are contiguous."""
    if (
        not serial_utils.is_plain_cpu_tensor(tensor)
        or tensor.is_contiguous()
        or tensor.ndim < 2
        or tensor.shape[0] <= 0
        or tensor.numel() <= 0
        or tensor.stride(0) <= 0
        or tensor.stride(-1) != 1
        or not tensor[0].is_contiguous()
    ):
        return None
    itemsize = tensor.dtype.itemsize
    row_bytes = tensor[0].numel() * itemsize
    t_u8 = tensor.detach().view(torch.uint8)
    return torch.as_strided(
        t_u8,
        (tensor.shape[0], row_bytes),
        (tensor.stride(0) * itemsize, 1),
        t_u8.storage_offset(),
    )


def _try_homogeneous_cpu_tensor_list(rows: list[Any]) -> tuple[torch.dtype, list[torch.Tensor]] | None:
    """Return ``(dtype, rows)`` if ``rows`` is a non-empty list of same-dtype plain CPU tensors."""
    if not rows:
        return None
    first = rows[0]
    if not serial_utils.is_plain_cpu_tensor(first):
        return None
    dtype = first.dtype
    for row in rows:
        if not serial_utils.is_plain_cpu_tensor(row) or row.dtype != dtype:
            return None
    return dtype, rows


@dataclass(slots=True)
class IndexedRows:
    """A dense CPU column and the rows to gather into one shard, in wire order."""

    tensor: torch.Tensor
    indices: torch.Tensor
    matrix: torch.Tensor

    @staticmethod
    def byte_matrix(tensor: torch.Tensor) -> torch.Tensor:
        """View the original dense column as byte rows, shared across all shards."""
        flat = tensor.detach().as_strided((tensor.numel(),), (1,))
        return flat.view(torch.uint8).view(len(tensor), -1)


def _window_bounds(ends: list[int], offset: int, length: int) -> tuple[int, int, int, int]:
    """Locate a nonempty window's [first, stop) parts and bytes to trim at either end."""
    first = bisect.bisect_right(ends, offset)
    stop = bisect.bisect_left(ends, offset + length, first) + 1
    skip = offset - (ends[first - 1] if first else 0)
    trim = ends[stop - 1] - (offset + length)
    return first, stop, skip, trim


def _copy_rows(
    rows: torch.Tensor, offset: int, window: memoryview, *, gather: bool, indices: torch.Tensor | None = None
) -> None:
    """Copy a byte window of a row matrix. Only the two boundary rows can be partial."""
    width = rows.shape[1]
    first, skip = divmod(offset, width)
    head = min(width - skip, len(window)) if skip else 0
    count, tail = divmod(len(window) - head, width)
    stop = len(window) - tail

    def partial(row: int, row_off: int, pos: int, size: int) -> None:
        if indices is not None:
            row = int(indices[row])
        with rows[row].numpy().data as buf:
            if gather:
                serial_utils.copy_bytes_into(window, pos, buf, row_off, size, allow_torch=False)
            else:
                serial_utils.copy_bytes_into(buf, row_off, window, pos, size)

    if head:
        partial(first, skip, 0, head)
        first += 1
    if count:
        # Use bytes even for the aligned rows. Previous fields can end inside a dtype element.
        middle = np.frombuffer(window, dtype=np.uint8, count=stop - head, offset=head).reshape(count, width)
        try:
            if indices is not None:
                selected = indices if count == indices.numel() else indices[first : first + count]
                torch.index_select(rows, 0, selected, out=torch.from_numpy(middle))
            elif gather:
                np.copyto(middle, rows.numpy()[first : first + count])
            elif not window.readonly and middle.nbytes >= serial_utils.TORCH_COPY_MIN_BYTES:
                rows[first : first + count].copy_(torch.from_numpy(middle))
            else:
                np.copyto(rows.numpy()[first : first + count], middle)
        finally:
            # A failed copy can keep this frame alive after the staging lease ends.
            del middle
    if tail:
        partial(first + count, 0, stop, tail)


@dataclass(slots=True)
class _ScatterSpan:
    """Non-empty Direct-GET row views and their exclusive stream ends."""

    rows: list[torch.Tensor]
    ends: list[int]

    def scatter(self, offset: int, window: memoryview) -> None:
        first, stop, skip, trim = _window_bounds(self.ends, offset, len(window))
        views = self.rows[first:stop]
        if skip:
            views[0] = views[0][skip:]
        if trim:
            views[-1] = views[-1][:-trim]
        if len(views) == 1:
            with views[0].numpy().data as dst:
                serial_utils.copy_bytes_into(dst, 0, window, 0, len(window))
            return
        sizes = [row.numel() for row in views]
        # Inline replies are read-only. Stage the slice once for the batched Torch operation.
        src = torch.frombuffer(bytearray(window) if window.readonly else window, dtype=torch.uint8)
        try:
            torch.split_with_sizes_copy(src, sizes, dim=0, out=views)
        finally:
            del src


class StreamMeta(TypedDict, total=False):
    """Payload layout shared by planning and decoding. Tuple shapes avoid tracking a list per row."""

    frames: list[int]
    strided: list[tuple[str, str, tuple[int, ...], int]]
    tensor_lists: list[tuple[str, str, list[tuple[int, ...]], int]]


_Part: TypeAlias = memoryview | torch.Tensor | IndexedRows | _ScatterSpan


class _ByteStream:
    """Map a contiguous wire stream to buffers in payload order, in either direction."""

    def __init__(self) -> None:
        self.parts: list[_Part] = []
        self.ends: list[int] = []
        self.offsets: list[int] = []
        self.size = 0

    def add(self, part: _Part, length: int, offset: int = 0) -> None:
        if length:
            self.size += length
            self.parts.append(part)
            self.ends.append(self.size)
            self.offsets.append(offset)

    def add_destination(self, target: torch.Tensor | _ScatterSpan, length: int) -> None:
        if isinstance(target, torch.Tensor) and target.ndim == 1:
            self.add(target.numpy().data, length)
        else:
            self.add(target, length)

    def copy(self, window: memoryview, offset: int, length: int, *, gather: bool) -> None:
        if offset < 0 or length < 0 or offset + length > self.size:
            raise ValueError(f"Slice [{offset}, {offset + length}) out of bounds for total_bytes={self.size}")
        if window.nbytes < length:
            raise ValueError(f"Window length {window.nbytes} is smaller than requested {length}")
        if not length:
            return
        first, stop, skip, trim = _window_bounds(self.ends, offset, length)
        pos = 0
        with window.cast("B") as buf:
            for i in range(first, stop):
                part = self.parts[i]
                start = self.offsets[i] + (skip if i == first else 0)
                end = self.ends[i] - offset - (trim if i == stop - 1 else 0)
                if isinstance(part, memoryview):
                    if gather:
                        serial_utils.copy_bytes_into(buf, pos, part, start, end - pos)
                    else:
                        serial_utils.copy_bytes_into(part, start, buf, pos, end - pos)
                else:
                    with buf[pos:end] as chunk:
                        if isinstance(part, IndexedRows):
                            _copy_rows(part.matrix, start, chunk, gather=True, indices=part.indices)
                        elif isinstance(part, _ScatterSpan):
                            part.scatter(start, chunk)
                        else:
                            _copy_rows(part, start, chunk, gather=gather)
                pos = end

    def clear(self) -> None:
        self.parts.clear()
        self.ends.clear()
        self.offsets.clear()
        self.size = 0


class PayloadPlan:
    """Zero-intermediate-copy streaming plan built on ``serial_utils.encode``."""

    def __init__(self) -> None:
        self.layout = StreamMeta(frames=[], strided=[], tensor_lists=[])
        self._stream = _ByteStream()

    @property
    def total_bytes(self) -> int:
        """Number of bytes in the planned stream."""
        return self._stream.size

    def write_slice(self, dst: memoryview, stream_offset: int, length: int) -> None:
        """Write stream bytes into a staging window."""
        # Torch can write through a read-only NumPy view, so reject it before wrapping the window.
        if length and dst.readonly:
            raise TypeError("The destination window must be writable")
        self._stream.copy(dst, stream_offset, length, gather=True)

    def close(self) -> None:
        """Drop the plan's references to all source buffers."""
        self._stream.clear()


def prepare_payload_plan(data: dict[str, Any]) -> PayloadPlan:
    """Build a ``PayloadPlan`` using ``serial_utils.encode`` plus zero-copy tensor fast paths."""
    serial_dict: dict[str, Any] = {}
    strided_entries: list[tuple[str, torch.Tensor, torch.Tensor | IndexedRows]] = []
    tensor_list_entries: list[tuple[str, torch.dtype, list[torch.Tensor] | JaggedColumn]] = []

    for name, value in data.items():
        if isinstance(value, IndexedRows):
            strided_entries.append((name, value.tensor, value))
            continue
        if isinstance(value, torch.Tensor):
            row_2d = _try_row_contiguous_2d_u8(value)
            if row_2d is not None:
                strided_entries.append((name, value, row_2d))
                continue
        elif isinstance(value, JaggedColumn):
            tensor_list_entries.append((name, value.dtype, value))
            continue
        elif type(value) is list:
            tlist = _try_homogeneous_cpu_tensor_list(value)
            if tlist is not None:
                tensor_list_entries.append((name, tlist[0], tlist[1]))
                continue
        serial_dict[name] = value

    raw_frames = serial_utils.encode(serial_dict) if serial_dict else []
    plan = PayloadPlan()
    try:
        for item in raw_frames:
            raw_mv = memoryview(item)
            mv = raw_mv if (raw_mv.format == "B" and raw_mv.ndim == 1) else raw_mv.cast("B")
            if mv is not raw_mv:
                raw_mv.release()
            if isinstance(item, memoryview):
                item.release()
            plan.layout["frames"].append(mv.nbytes)
            plan._stream.add(mv, mv.nbytes)

        for name, tensor, rows_2d in strided_entries:
            count = len(rows_2d.indices) if isinstance(rows_2d, IndexedRows) else len(tensor)
            shape = (count, *tensor.shape[1:])
            nb = math.prod(shape) * tensor.element_size()
            dtype_name = str(tensor.dtype).removeprefix("torch.")
            plan.layout["strided"].append((name, dtype_name, shape, nb))
            plan._stream.add(rows_2d, nb)

        for name, dtype, rows in tensor_list_entries:
            start = plan.total_bytes
            if isinstance(rows, JaggedColumn):
                shapes = rows.shapes
                for offset, nb in rows.byte_ranges():
                    plan._stream.add(rows.values, nb, offset)
            else:
                shapes = [tuple(r.shape) for r in rows]
                for tensor in serial_utils.merge_adjacent_cpu_tensors(rows):
                    mv = tensor.view(torch.uint8).numpy().data
                    plan._stream.add(mv, mv.nbytes)
            dtype_name = str(dtype).removeprefix("torch.")
            plan.layout["tensor_lists"].append((name, dtype_name, shapes, plan.total_bytes - start))
    except BaseException:
        plan.close()
        raise

    return plan


def _build_tensor_list_slabs(
    name: str,
    dtype: torch.dtype,
    shapes: list[tuple[int, ...]],
    raw_len: int,
    stream: _ByteStream,
) -> list[tuple[torch.Tensor, list[tuple[int, ...]]]]:
    """Allocate bounded contiguous slabs for a streamed homogeneous CPU tensor list."""
    itemsize = dtype.itemsize
    max_slab_elems = max(1, _TENSOR_LIST_SLAB_BYTES // itemsize)
    slabs: list[tuple[torch.Tensor, list[tuple[int, ...]]]] = []
    slab_shapes: list[tuple[int, ...]] = []
    slab_elems = 0
    total_bytes = 0

    def flush() -> None:
        nonlocal slab_shapes, slab_elems
        if not slab_shapes:
            return
        slab_t = torch.empty(slab_elems, dtype=dtype)
        slabs.append((slab_t, slab_shapes))
        if slab_elems > 0:
            slab_nb = slab_elems * itemsize
            stream.add_destination(slab_t.view(torch.uint8), slab_nb)
        slab_shapes = []
        slab_elems = 0

    for shape in shapes:
        if any(d < 0 for d in shape):
            raise ValueError(f"Invalid negative dimension in tensor_list {name!r}: {shape}")
        numel = math.prod(shape)
        if slab_elems > 0 and numel > 0 and slab_elems + numel > max_slab_elems:
            flush()
        slab_shapes.append(shape)
        slab_elems += numel
        total_bytes += numel * itemsize
    flush()

    if raw_len != total_bytes:
        raise ValueError(f"Tensor list {name!r} byte mismatch: {raw_len} != {total_bytes}")
    return slabs


def _bind_destination_rows(
    name: str,
    dtype: torch.dtype,
    shapes: list[tuple[int, ...]],
    raw_len: int,
    dest: DirectTensorDestination,
) -> torch.Tensor | _ScatterSpan | None:
    """Match the stored rows to known output coordinates, falling back on schema drift."""
    column, offsets = dest.column, dest.column.offsets
    positions = dest.positions
    if dtype != column.dtype or len(shapes) != len(positions):
        return None
    num_rows = column.shape[0] if offsets is None else len(offsets) - 1
    if isinstance(positions, range):
        if positions and not (0 <= positions[0] < num_rows and 0 <= positions[-1] < num_rows):
            return None
    elif any(i < 0 or i >= num_rows for i in positions):
        return None

    # Uniform: tail is full row_shape and unit_bytes is bytes/row.
    # Ragged:  tail is row_shape[1:] and unit_bytes is bytes per leading-dim element.
    tail = column.shape[1:]
    unit_bytes = math.prod(tail) * dtype.itemsize
    if offsets is None:
        if any(shape != tail for shape in shapes):
            return None
        total = len(positions) * unit_bytes
    else:
        total = 0
        for i, shape in zip(positions, shapes, strict=True):
            length = offsets[i + 1] - offsets[i]
            if shape != (length, *tail):
                return None
            total += length * unit_bytes
    if raw_len != total:
        raise ValueError(f"Tensor list {name!r} byte mismatch: {raw_len} != {total}")

    if not total:
        # Return a non-None sentinel so valid zero-byte matches stay direct without adding a span.
        return torch.from_numpy(column.buffer)[:0]

    # Fast path: contiguous 1-D slice (step == 1) or constant-stride 2-D slice (uniform step > 1).
    if isinstance(positions, range) and positions.step > 0 and (offsets is None or positions.step == 1):
        flat = torch.from_numpy(column.buffer)
        start, stop, step = positions.start, positions.stop, positions.step
        if offsets is None:
            matrix = flat.view(-1, unit_bytes)[start:stop:step]
            return matrix.view(-1) if step == 1 else matrix
        return flat[offsets[start] * unit_bytes : offsets[stop] * unit_bytes]

    # General path: arbitrary shuffled, reverse-range, or multi-SU ragged positions via batched scatter.
    views = column.byte_rows()
    rows, ends = [], []
    cursor = 0
    for i in positions:
        lo, hi = (i, i + 1) if offsets is None else (offsets[i], offsets[i + 1])
        if hi > lo:
            rows.append(views[i])
            cursor += (hi - lo) * unit_bytes
            ends.append(cursor)
    return _ScatterSpan(rows, ends)


class PayloadAssembler:
    """Reconstructs caller-owned ``dict[str, Any]`` payloads via ``serial_utils.decode``."""

    def __init__(
        self,
        stream_meta: StreamMeta,
        *,
        expected_total_bytes: int | None = None,
        destinations: Mapping[str, DirectTensorDestination] | None = None,
    ) -> None:
        if not isinstance(stream_meta, dict) or "frames" not in stream_meta or "strided" not in stream_meta:
            raise ValueError(f"Unsupported payload stream metadata: {stream_meta!r}")

        self._recv_frames: list[torch.Tensor | None] = []
        self._strided_tensors: dict[str, torch.Tensor] = {}
        self._tensor_list_slabs: dict[str, list[tuple[torch.Tensor, list[tuple[int, ...]]]]] = {}
        self._direct_fields: set[str] = set()
        self._stream = _ByteStream()

        for nb in stream_meta["frames"]:
            if nb < 0:
                raise ValueError(f"Invalid negative frame length {nb}")
            if nb == 0:
                self._recv_frames.append(None)
            else:
                buf = torch.empty(nb, dtype=torch.uint8)
                self._recv_frames.append(buf)
                self._stream.add_destination(buf, nb)

        for name, dtype_name, shape, nb in stream_meta["strided"]:
            dtype = serial_utils.parse_torch_dtype(dtype_name, name)
            expected = math.prod(shape) * dtype.itemsize
            if nb != expected:
                raise ValueError(f"Strided tensor {name!r} byte mismatch: {nb} != {expected}")
            tensor = torch.empty(shape, dtype=dtype)
            self._strided_tensors[name] = tensor
            if nb > 0:
                self._stream.add_destination(tensor.reshape(-1).view(torch.uint8), nb)

        for field_name, dtype_name, shapes, nb in stream_meta.get("tensor_lists", ()):
            dtype = serial_utils.parse_torch_dtype(dtype_name, field_name)
            dest = destinations.get(field_name) if destinations is not None else None
            target = _bind_destination_rows(field_name, dtype, shapes, nb, dest) if dest else None
            if target is not None:
                self._direct_fields.add(field_name)
                self._stream.add_destination(target, nb)
            else:
                self._tensor_list_slabs[field_name] = _build_tensor_list_slabs(
                    field_name, dtype, shapes, nb, self._stream
                )

        self.total_bytes = self._stream.size
        if expected_total_bytes is not None and self.total_bytes != expected_total_bytes:
            raise ValueError(
                f"Payload stream total_bytes mismatch: metadata expects {self.total_bytes} B, "
                f"declared {expected_total_bytes} B"
            )

    def consume_slice(self, src: memoryview, stream_offset: int, length: int) -> None:
        """Copy received bytes ``[stream_offset, stream_offset + length)`` into pre-allocated receive spans."""
        self._stream.copy(src, stream_offset, length, gather=False)

    def finish(self) -> dict[str, Any]:
        """Finalize decoded frames, strided tensors, and tensor-list slabs."""
        self._stream.clear()
        result: dict[str, Any] = {}
        if self._recv_frames:
            decode_bufs: list[bytes | memoryview] = [
                b"" if buf is None else buf.numpy().data for buf in self._recv_frames
            ]
            self._recv_frames.clear()
            decoded = serial_utils.decode(decode_bufs)
            if not isinstance(decoded, dict):
                raise ValueError(f"Expected dict payload, got {type(decoded).__name__}")
            result.update(decoded)
        if self._strided_tensors:
            result.update(self._strided_tensors)
            self._strided_tensors.clear()
        if self._tensor_list_slabs:
            for name, slabs in self._tensor_list_slabs.items():
                rows: list[torch.Tensor] = []
                for slab_t, shapes in slabs:
                    rows.extend(serial_utils.split_tensor_list(slab_t, shapes))
                result[name] = rows
            self._tensor_list_slabs.clear()
        return result

    def finish_get(self, meta: dict[str, Any], wire_bytes: int) -> PayloadReply:
        """Publish completed direct fields alongside the remaining decoded values."""
        return PayloadReply(
            meta=meta, payload=self.finish(), wire_bytes=wire_bytes, direct_fields=frozenset(self._direct_fields)
        )
