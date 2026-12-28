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

1. Row-contiguous strided CPU tensors (such as ``field[su::N]`` from ``SimpleStorageManager``)
   stream directly by row without allocating a full ``.contiguous()`` copy.
2. Jagged CPU columns and homogeneous lists of CPU tensors share the same tensor-list
   layout. The sender merges adjacent ranges and the receiver can reconstruct bounded
   contiguous slabs via ``serial_utils.split_tensor_list``.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping
from typing import Any, TypedDict

import msgspec
import numpy as np
import torch

from transfer_queue.storage.payload_transfer.base import DirectTensorDestination, Operation, PayloadReply
from transfer_queue.utils import serial_utils
from transfer_queue.utils.tensor_utils import JaggedColumn

# Target contiguous slab size when reconstructing homogeneous tensor lists on the receiver.
# Keeps whole rows intact while bounding memory pinned if a subset of rows is later cleared.
_TENSOR_LIST_SLAB_BYTES = 16 * 1024 * 1024


class _StoredField(msgspec.Struct, forbid_unknown_fields=True):
    # Defer dtype extensions until we know the entire reply matches the storage schema.
    dtype: msgspec.Raw
    shapes: list[tuple[int, ...]] | None


class _UpdateMeta(msgspec.Struct, forbid_unknown_fields=True):
    stored_shapes: dict[str, _StoredField]


_update_decoder = msgspec.msgpack.Decoder(_UpdateMeta)


def decode_write_reply(operation: str, raw: bytes, wire_bytes: int) -> PayloadReply:
    """Decode stored shapes directly as tuples for the manager, preserving custom replies."""
    frames = serial_utils.unpack_from(raw)
    if operation == Operation.UPDATE and len(frames) == 1:
        try:
            update = _update_decoder.decode(frames[0])
        except msgspec.ValidationError:
            pass  # Custom handlers may return unrelated or additional metadata.
        else:
            fields = {
                name: {"dtype": serial_utils.decode([field.dtype]), "shapes": field.shapes}
                for name, field in update.stored_shapes.items()
            }
            return PayloadReply(meta={"stored_shapes": fields}, wire_bytes=wire_bytes)
    return PayloadReply(meta=serial_utils.decode(frames), wire_bytes=wire_bytes)


def _try_row_contiguous_2d_u8(tensor: torch.Tensor) -> tuple[np.ndarray, int] | None:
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
    t_2d = torch.as_strided(
        t_u8,
        (tensor.shape[0], row_bytes),
        (tensor.stride(0) * itemsize, 1),
        t_u8.storage_offset(),
    )
    return t_2d.numpy(), row_bytes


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


def _copy_into_tensor_u8(target_u8: torch.Tensor, dst_off: int, src_b: memoryview, src_off: int, length: int) -> None:
    """Copy ``length`` bytes from ``src_b[src_off:]`` into ``target_u8[dst_off:]``."""
    if length <= 0:
        return
    if not src_b.readonly and length >= serial_utils.TORCH_COPY_MIN_BYTES:
        src_t = torch.frombuffer(src_b, dtype=torch.uint8, count=length, offset=src_off)
        try:
            target_u8[dst_off : dst_off + length].copy_(src_t)
        finally:
            del src_t
    else:
        src_np = np.frombuffer(src_b, dtype=np.uint8, count=length, offset=src_off)
        np.copyto(target_u8[dst_off : dst_off + length].numpy(), src_np)


def _copy_into_strided_u8(
    target_2d: torch.Tensor,
    dst_off: int,
    src_b: memoryview,
    src_off: int,
    length: int,
) -> None:
    """Copy ``length`` bytes from ``src_b[src_off:]`` into a 2-D strided ``(rows, row_bytes)`` uint8 view."""
    if length <= 0:
        return
    row_b = target_2d.shape[1]
    pos = 0
    row_idx, in_row = divmod(dst_off, row_b)
    if in_row > 0:
        head = min(row_b - in_row, length)
        _copy_into_tensor_u8(target_2d[row_idx], in_row, src_b, src_off, head)
        pos += head
        row_idx += 1
    rem = length - pos
    full_rows = rem // row_b
    if full_rows > 0:
        mid = full_rows * row_b
        if not src_b.readonly and mid >= serial_utils.TORCH_COPY_MIN_BYTES:
            src_t = torch.frombuffer(src_b, dtype=torch.uint8, count=mid, offset=src_off + pos).reshape(
                full_rows, row_b
            )
            try:
                target_2d[row_idx : row_idx + full_rows].copy_(src_t)
            finally:
                del src_t
        else:
            src_np = np.frombuffer(src_b, dtype=np.uint8, count=mid, offset=src_off + pos).reshape(full_rows, row_b)
            np.copyto(target_2d[row_idx : row_idx + full_rows].numpy(), src_np)
        pos += mid
        row_idx += full_rows
    tail = length - pos
    if tail > 0:
        _copy_into_tensor_u8(target_2d[row_idx], 0, src_b, src_off + pos, tail)


class _ScatterSpan:
    """Single-span scatter target backed by pre-sliced non-empty 1-D contiguous ``uint8`` row views."""

    __slots__ = ("u8_rows", "row_ends")

    def __init__(self, u8_rows: list[torch.Tensor], row_ends: list[int]) -> None:
        self.u8_rows = u8_rows
        self.row_ends = row_ends


def _copy_into_scatter_u8(
    target: _ScatterSpan,
    dst_off: int,
    src_b: memoryview,
    src_off: int,
    length: int,
) -> None:
    """Copy ``length`` bytes from ``src_b[src_off:]`` into scattered 1-D ``uint8`` row views."""
    if length <= 0:
        return
    u8_rows = target.u8_rows
    row_ends = target.row_ends
    # Jump to the first row overlapping [dst_off, dst_off + length) and collect full/partial views.
    idx = bisect.bisect_right(row_ends, dst_off)
    row_skip = dst_off - (0 if idx == 0 else row_ends[idx - 1])
    left = length
    out_views: list[torch.Tensor] = []
    sizes: list[int] = []
    while left > 0:
        row_u8 = u8_rows[idx]
        row_len = row_u8.numel()
        take = min(left, row_len - row_skip)
        out_views.append(row_u8 if (row_skip == 0 and take == row_len) else row_u8[row_skip : row_skip + take])
        sizes.append(take)
        left -= take
        row_skip = 0
        idx += 1

    if len(out_views) == 1:
        _copy_into_tensor_u8(out_views[0], 0, src_b, src_off, sizes[0])
        return
    if src_b.readonly:
        # Stage this slice once so a read-only reply can use the same batched scatter.
        src_t = torch.frombuffer(bytearray(src_b[src_off : src_off + length]), dtype=torch.uint8)
    else:
        src_t = torch.frombuffer(src_b, dtype=torch.uint8, count=length, offset=src_off)
    try:
        torch.split_with_sizes_copy(src_t, sizes, dim=0, out=out_views)
    finally:
        del src_t


def _copy_strided_into(
    dst: memoryview,
    dst_off: int,
    arr_2d: np.ndarray,
    row_b: int,
    seg_off: int,
    length: int,
) -> None:
    """Stream bytes ``[seg_off, seg_off + length)`` of a 2-D strided ``uint8`` tensor into ``dst``."""
    if length <= 0:
        return
    dst_u8 = np.frombuffer(dst, dtype=np.uint8, count=length, offset=dst_off)
    pos = 0
    row_idx, in_row = divmod(seg_off, row_b)
    if in_row > 0:
        head = min(row_b - in_row, length)
        np.copyto(dst_u8[:head], arr_2d[row_idx, in_row : in_row + head])
        pos += head
        row_idx += 1
    rem = length - pos
    full_rows = rem // row_b
    if full_rows > 0:
        mid = full_rows * row_b
        np.copyto(dst_u8[pos : pos + mid].reshape(full_rows, row_b), arr_2d[row_idx : row_idx + full_rows])
        pos += mid
        row_idx += full_rows
    tail = length - pos
    if tail > 0:
        np.copyto(dst_u8[pos:], arr_2d[row_idx, :tail])


class StreamMeta(TypedDict, total=False):
    """Payload layout shared by planning and decoding. Tuple shapes avoid tracking a list per row."""

    frames: list[int]
    strided: list[tuple[str, str, tuple[int, ...], int]]
    tensor_lists: list[tuple[str, str, list[tuple[int, ...]], int]]


_Source = memoryview | tuple[torch.Tensor, np.ndarray, int]


class PayloadPlan:
    """Zero-intermediate-copy streaming plan built on ``serial_utils.encode``."""

    def __init__(self) -> None:
        self.layout = StreamMeta(frames=[], strided=[], tensor_lists=[])
        self.total_bytes = 0
        self._sources: list[_Source] = []
        # The stream is contiguous even when its sources have gaps. Store only the
        # exclusive ends and source locations, without allocating a tuple per range.
        self._seg_ends: list[int] = []
        self._src_indices: list[int] = []
        self._src_offsets: list[int] = []

    def add_source(self, source: _Source) -> int:
        """Keep a source alive for all segments that reference it."""
        self._sources.append(source)
        return len(self._sources) - 1

    def add_segment(self, src_idx: int, length: int, src_offset: int = 0) -> None:
        """Append a source range to the stream in wire order."""
        if not length:
            return
        self.total_bytes += length
        self._seg_ends.append(self.total_bytes)
        self._src_indices.append(src_idx)
        self._src_offsets.append(src_offset)

    def write_slice(self, dst: memoryview, stream_offset: int, length: int) -> None:
        """Write stream bytes ``[stream_offset, stream_offset + length)`` into ``dst[:length]``."""
        if length == 0:
            return
        if stream_offset < 0 or stream_offset + length > self.total_bytes:
            raise ValueError(f"Invalid slice [{stream_offset}, {stream_offset + length}) for total={self.total_bytes}")
        if dst.nbytes < length:
            raise ValueError(f"Destination buffer has {dst.nbytes} B, requires {length} B")

        slice_end = stream_offset + length
        idx = bisect.bisect_right(self._seg_ends, stream_offset)
        seg_start = self._seg_ends[idx - 1] if idx else 0
        pos = stream_offset
        with dst.cast("B") as dst_b:
            while pos < slice_end:
                seg_end = self._seg_ends[idx]
                take = min(seg_end, slice_end) - pos
                src = self._sources[self._src_indices[idx]]
                src_off = self._src_offsets[idx] + (pos - seg_start)
                dst_off = pos - stream_offset
                if isinstance(src, memoryview):
                    serial_utils.copy_bytes_into(dst_b, dst_off, src, src_off, take)
                else:
                    _tensor, arr_2d, row_b = src
                    _copy_strided_into(dst_b, dst_off, arr_2d, row_b, src_off, take)
                pos += take
                seg_start = seg_end
                idx += 1

    def close(self) -> None:
        """Release all held source ``memoryview`` objects immediately."""
        for src in self._sources:
            if isinstance(src, memoryview):
                src.release()
        self._sources.clear()
        self._seg_ends.clear()
        self._src_indices.clear()
        self._src_offsets.clear()


def prepare_payload_plan(data: dict[str, Any]) -> PayloadPlan:
    """Build a ``PayloadPlan`` using ``serial_utils.encode`` plus zero-copy tensor fast paths."""
    serial_dict: dict[str, Any] = {}
    strided_entries: list[tuple[str, torch.Tensor, np.ndarray, int]] = []
    tensor_list_entries: list[tuple[str, torch.dtype, list[torch.Tensor] | JaggedColumn]] = []

    for name, value in data.items():
        if isinstance(value, torch.Tensor):
            row_2d = _try_row_contiguous_2d_u8(value)
            if row_2d is not None:
                strided_entries.append((name, value, row_2d[0], row_2d[1]))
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
            src_idx = plan.add_source(mv)
            if isinstance(item, memoryview):
                item.release()
            plan.layout["frames"].append(mv.nbytes)
            plan.add_segment(src_idx, mv.nbytes)

        for name, tensor, arr_2d, row_b in strided_entries:
            nb = arr_2d.shape[0] * row_b
            dtype_name = str(tensor.dtype).removeprefix("torch.")
            plan.layout["strided"].append((name, dtype_name, tuple(tensor.shape), nb))
            src_idx = plan.add_source((tensor, arr_2d, row_b))
            plan.add_segment(src_idx, nb)

        for name, dtype, rows in tensor_list_entries:
            start = plan.total_bytes
            if isinstance(rows, JaggedColumn):
                shapes = rows.shapes
                # Each plan can release its view independently of other SUs and retries.
                src_idx = plan.add_source(rows.values[:])
                for offset, nb in rows.byte_ranges():
                    plan.add_segment(src_idx, nb, offset)
            else:
                shapes = [tuple(r.shape) for r in rows]
                for tensor in serial_utils.merge_adjacent_cpu_tensors(rows):
                    mv = memoryview(tensor.view(torch.uint8).numpy())
                    src_idx = plan.add_source(mv)
                    plan.add_segment(src_idx, mv.nbytes)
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
    cursor: int,
    spans: list[tuple[int, int, torch.Tensor | _ScatterSpan]],
) -> tuple[int, list[tuple[torch.Tensor, list[tuple[int, ...]]]]]:
    """Allocate bounded contiguous slabs for a streamed homogeneous CPU tensor list."""
    itemsize = dtype.itemsize
    max_slab_elems = max(1, _TENSOR_LIST_SLAB_BYTES // itemsize)
    slabs: list[tuple[torch.Tensor, list[tuple[int, ...]]]] = []
    slab_shapes: list[tuple[int, ...]] = []
    slab_elems = 0
    total_bytes = 0

    def flush() -> None:
        nonlocal cursor, slab_shapes, slab_elems
        if not slab_shapes:
            return
        slab_t = torch.empty(slab_elems, dtype=dtype)
        slabs.append((slab_t, slab_shapes))
        if slab_elems > 0:
            slab_nb = slab_elems * itemsize
            spans.append((cursor, slab_nb, slab_t.view(torch.uint8)))
            cursor += slab_nb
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
    return cursor, slabs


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
        self._spans: list[tuple[int, int, torch.Tensor | _ScatterSpan]] = []
        cursor = 0

        for nb in stream_meta["frames"]:
            if nb < 0:
                raise ValueError(f"Invalid negative frame length {nb}")
            if nb == 0:
                self._recv_frames.append(None)
            else:
                buf = torch.empty(nb, dtype=torch.uint8)
                self._recv_frames.append(buf)
                self._spans.append((cursor, nb, buf))
                cursor += nb

        for name, dtype_name, shape, nb in stream_meta["strided"]:
            dtype = serial_utils.parse_torch_dtype(dtype_name, name)
            expected = math.prod(shape) * dtype.itemsize
            if nb != expected:
                raise ValueError(f"Strided tensor {name!r} byte mismatch: {nb} != {expected}")
            tensor = torch.empty(shape, dtype=dtype)
            self._strided_tensors[name] = tensor
            if nb > 0:
                self._spans.append((cursor, nb, tensor.reshape(-1).view(torch.uint8)))
                cursor += nb

        for field_name, dtype_name, shapes, nb in stream_meta.get("tensor_lists", ()):
            dtype = serial_utils.parse_torch_dtype(dtype_name, field_name)
            dest = destinations.get(field_name) if destinations is not None else None
            target = _bind_destination_rows(field_name, dtype, shapes, nb, dest) if dest else None
            if target is not None:
                self._direct_fields.add(field_name)
                if nb:
                    self._spans.append((cursor, nb, target))
                    cursor += nb
            else:
                cursor, slabs = _build_tensor_list_slabs(field_name, dtype, shapes, nb, cursor, self._spans)
                self._tensor_list_slabs[field_name] = slabs

        self._span_ends = [off + nb for off, nb, _ in self._spans]
        self.total_bytes = cursor
        if expected_total_bytes is not None and self.total_bytes != expected_total_bytes:
            raise ValueError(
                f"Payload stream total_bytes mismatch: metadata expects {self.total_bytes} B, "
                f"declared {expected_total_bytes} B"
            )

    def consume_slice(self, src: memoryview, stream_offset: int, length: int) -> None:
        """Copy received bytes ``[stream_offset, stream_offset + length)`` into pre-allocated receive spans."""
        if length < 0 or stream_offset < 0 or stream_offset + length > self.total_bytes:
            raise ValueError(
                f"Slice [{stream_offset}, {stream_offset + length}) out of bounds for total_bytes={self.total_bytes}"
            )
        if src.nbytes < length:
            raise ValueError(f"Source buffer length {src.nbytes} is smaller than requested {length}")
        if length == 0:
            return
        slice_end = stream_offset + length
        idx = bisect.bisect_right(self._span_ends, stream_offset)
        with src.cast("B") as src_b:
            while idx < len(self._spans):
                span_start, span_len, target = self._spans[idx]
                if span_start >= slice_end:
                    break
                span_end = span_start + span_len
                if span_len > 0 and span_end > stream_offset:
                    ov_start = max(span_start, stream_offset)
                    ov_end = min(span_end, slice_end)
                    if isinstance(target, _ScatterSpan):
                        _copy_into_scatter_u8(
                            target, ov_start - span_start, src_b, ov_start - stream_offset, ov_end - ov_start
                        )
                    elif target.ndim == 2:
                        _copy_into_strided_u8(
                            target, ov_start - span_start, src_b, ov_start - stream_offset, ov_end - ov_start
                        )
                    else:
                        _copy_into_tensor_u8(
                            target, ov_start - span_start, src_b, ov_start - stream_offset, ov_end - ov_start
                        )
                idx += 1

    def finish(self) -> dict[str, Any]:
        """Finalize decoded frames, strided tensors, and tensor-list slabs."""
        self._spans.clear()
        self._span_ends.clear()
        result: dict[str, Any] = {}
        if self._recv_frames:
            decode_bufs: list[bytes | memoryview] = [
                b"" if buf is None else memoryview(buf.numpy()) for buf in self._recv_frames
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
