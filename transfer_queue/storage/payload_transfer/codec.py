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
2. Homogeneous CPU ``list[torch.Tensor]`` columns (variable-length ``NestedTensor`` rows and
   ``GET`` tensor columns) stream zero-copy without ``torch.cat`` or per-row ``pickle`` headers,
   coalescing adjacent runs on send and reconstructing bounded contiguous slabs via
   ``serial_utils._split_tensor_list`` on receive.
"""

from __future__ import annotations

import bisect
import math
from typing import Any

import numpy as np
import torch

from transfer_queue.utils import serial_utils

# Use PyTorch multi-threaded copy_ only for >= 2 MiB transfers; below 2 MiB, GIL-releasing
# np.copyto avoids OpenMP barrier contention across concurrent client copy workers.
_TORCH_COPY_MIN_BYTES = 2 * 1024 * 1024

# Target contiguous slab size when reconstructing homogeneous tensor lists on the receiver.
# Keeps whole rows intact while bounding memory pinned if a subset of rows is later cleared.
_TENSOR_LIST_SLAB_BYTES = 16 * 1024 * 1024


def _is_plain_cpu_tensor(value: Any) -> bool:
    return type(value) is torch.Tensor and value.layout == torch.strided and not value.is_nested and value.is_cpu


def _try_row_contiguous_2d_u8(tensor: torch.Tensor) -> tuple[np.ndarray, int] | None:
    """Return a zero-copy 2-D ``(N, row_bytes)`` strided ``uint8`` view when dim 1.. are contiguous."""
    if (
        not _is_plain_cpu_tensor(tensor)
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
    if not _is_plain_cpu_tensor(first):
        return None
    dtype = first.dtype
    for row in rows:
        if not _is_plain_cpu_tensor(row) or row.dtype != dtype:
            return None
    return dtype, rows


def _copy_bytes_into(dst: memoryview, dst_off: int, src: memoryview, src_off: int, length: int) -> None:
    """Copy ``length`` bytes from ``src[src_off:]`` into writable ``dst[dst_off:]``."""
    if length <= 0:
        return
    if not dst.readonly and length >= _TORCH_COPY_MIN_BYTES:
        dst_t = torch.frombuffer(dst, dtype=torch.uint8, count=length, offset=dst_off)
        src_t = torch.frombuffer(src, dtype=torch.uint8, count=length, offset=src_off)
        try:
            dst_t.copy_(src_t)
            return
        finally:
            del dst_t, src_t
    dst_np = np.frombuffer(dst, dtype=np.uint8, count=length, offset=dst_off)
    src_np = np.frombuffer(src, dtype=np.uint8, count=length, offset=src_off)
    np.copyto(dst_np, src_np)


def _copy_into_tensor_u8(target_u8: torch.Tensor, dst_off: int, src_b: memoryview, src_off: int, length: int) -> None:
    """Copy ``length`` bytes from ``src_b[src_off:]`` into ``target_u8[dst_off:]``."""
    if length <= 0:
        return
    if length >= _TORCH_COPY_MIN_BYTES:
        src_t = torch.frombuffer(src_b, dtype=torch.uint8, count=length, offset=src_off)
        try:
            target_u8[dst_off : dst_off + length].copy_(src_t)
        finally:
            del src_t
    else:
        src_np = np.frombuffer(src_b, dtype=np.uint8, count=length, offset=src_off)
        np.copyto(target_u8[dst_off : dst_off + length].numpy(), src_np)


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


def _append_coalesced_tensor_segments(
    rows: list[torch.Tensor],
    cursor: int,
    segments: list[tuple[int, int, Any]],
    owned_views: list[memoryview],
) -> tuple[int, int]:
    """Append contiguous zero-copy ``uint8`` views for ``rows``, merging adjacent runs in one storage."""
    start_cursor = cursor
    i = 0
    n = len(rows)
    while i < n:
        first = rows[i]
        i += 1
        if first.numel() == 0:
            continue
        if not first.is_contiguous():
            first = first.contiguous()
        run_bytes = first.nbytes
        storage = first.untyped_storage()
        base_ptr = first.data_ptr()
        elem_size = first.element_size()

        while i < n:
            nxt = rows[i]
            if nxt.numel() == 0:
                i += 1
                continue
            if (
                nxt.is_contiguous()
                and nxt.untyped_storage().data_ptr() == storage.data_ptr()
                and nxt.data_ptr() == base_ptr + run_bytes
            ):
                run_bytes += nxt.nbytes
                i += 1
            else:
                break

        flat = first.detach().as_strided((run_bytes // elem_size,), (1,))
        mv = memoryview(flat.view(torch.uint8).numpy())
        owned_views.append(mv)
        segments.append((cursor, run_bytes, mv))
        cursor += run_bytes

    return cursor, cursor - start_cursor


class PayloadPlan:
    """Zero-intermediate-copy streaming plan built on ``serial_utils.encode``."""

    def __init__(
        self,
        *,
        stream_meta: dict[str, Any],
        total_bytes: int,
        segments: list[tuple[int, int, Any]],
        owned_views: list[memoryview],
    ) -> None:
        self.layout = stream_meta
        self.total_bytes = total_bytes
        self._segments = segments  # (offset, nbytes, memoryview | (tensor, arr_2d, row_bytes))
        self._seg_ends = [off + nb for off, nb, _ in segments]
        self._owned_views = owned_views
        self._closed = False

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
        with dst.cast("B") as dst_b:
            while idx < len(self._segments):
                seg_start, seg_len, src = self._segments[idx]
                if seg_start >= slice_end:
                    break
                seg_end = seg_start + seg_len
                if seg_len > 0 and seg_end > stream_offset:
                    ov_start = max(seg_start, stream_offset)
                    ov_end = min(seg_end, slice_end)
                    take = ov_end - ov_start
                    dst_rel = ov_start - stream_offset
                    seg_rel = ov_start - seg_start
                    if isinstance(src, memoryview):
                        _copy_bytes_into(dst_b, dst_rel, src, seg_rel, take)
                    else:
                        _tensor, arr_2d, row_b = src
                        _copy_strided_into(dst_b, dst_rel, arr_2d, row_b, seg_rel, take)
                idx += 1

    def close(self) -> None:
        """Release all held source ``memoryview`` objects immediately."""
        if self._closed:
            return
        self._closed = True
        for mv in self._owned_views:
            mv.release()
        self._owned_views.clear()
        self._segments.clear()
        self._seg_ends.clear()


def prepare_payload_plan(data: dict[str, Any]) -> PayloadPlan:
    """Build a ``PayloadPlan`` using ``serial_utils.encode`` plus zero-copy tensor fast paths."""
    serial_dict: dict[str, Any] = {}
    strided_entries: list[tuple[str, torch.Tensor, np.ndarray, int]] = []
    tensor_list_entries: list[tuple[str, torch.dtype, list[torch.Tensor]]] = []

    for name, value in data.items():
        if isinstance(value, torch.Tensor):
            row_2d = _try_row_contiguous_2d_u8(value)
            if row_2d is not None:
                strided_entries.append((name, value, row_2d[0], row_2d[1]))
                continue
        elif type(value) is list:
            tlist = _try_homogeneous_cpu_tensor_list(value)
            if tlist is not None:
                tensor_list_entries.append((name, tlist[0], tlist[1]))
                continue
        serial_dict[name] = value

    raw_frames = serial_utils.encode(serial_dict) if serial_dict else []
    owned_views: list[memoryview] = []
    segments: list[tuple[int, int, Any]] = []
    frame_sizes: list[int] = []
    cursor = 0

    try:
        for item in raw_frames:
            raw_mv = memoryview(item)
            mv = raw_mv if (raw_mv.format == "B" and raw_mv.ndim == 1) else raw_mv.cast("B")
            if mv is not raw_mv:
                raw_mv.release()
            owned_views.append(mv)
            if isinstance(item, memoryview):
                item.release()
            nb = mv.nbytes
            frame_sizes.append(nb)
            if nb > 0:
                segments.append((cursor, nb, mv))
                cursor += nb

        strided_meta: list[list[Any]] = []
        for name, tensor, arr_2d, row_b in strided_entries:
            nb = arr_2d.shape[0] * row_b
            dtype_name = str(tensor.dtype).removeprefix("torch.")
            strided_meta.append([name, dtype_name, list(tensor.shape), nb])
            if nb > 0:
                segments.append((cursor, nb, (tensor, arr_2d, row_b)))
                cursor += nb

        tlist_meta: list[list[Any]] = []
        for name, dtype, rows in tensor_list_entries:
            cursor, total_nb = _append_coalesced_tensor_segments(rows, cursor, segments, owned_views)
            dtype_name = str(dtype).removeprefix("torch.")
            shapes = [list(r.shape) for r in rows]
            tlist_meta.append([name, dtype_name, shapes, total_nb])
    except BaseException:
        for mv in owned_views:
            mv.release()
        raise

    stream_meta: dict[str, Any] = {
        "frames": frame_sizes,
        "strided": strided_meta,
        "tensor_lists": tlist_meta,
    }
    return PayloadPlan(stream_meta=stream_meta, total_bytes=cursor, segments=segments, owned_views=owned_views)


def _build_tensor_list_slabs(
    name: str,
    dtype: torch.dtype,
    shape_lists: list[Any],
    raw_len: int,
    cursor: int,
    spans: list[tuple[int, int, torch.Tensor]],
) -> tuple[int, list[tuple[torch.Tensor, list[tuple[int, ...]]]]]:
    """Allocate bounded contiguous slabs for a streamed homogeneous CPU tensor list."""
    itemsize = dtype.itemsize
    max_slab_elems = max(1, _TENSOR_LIST_SLAB_BYTES // itemsize)
    slabs: list[tuple[torch.Tensor, list[tuple[int, ...]]]] = []
    slab_shapes: list[tuple[int, ...]] = []
    slab_elems = 0
    total_bytes = 0

    def _flush() -> None:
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

    for shape_list in shape_lists:
        shape = tuple(int(d) for d in shape_list)
        if any(d < 0 for d in shape):
            raise ValueError(f"Invalid negative dimension in tensor_list {name!r}: {shape}")
        numel = math.prod(shape)
        if slab_elems > 0 and numel > 0 and slab_elems + numel > max_slab_elems:
            _flush()
        slab_shapes.append(shape)
        slab_elems += numel
        total_bytes += numel * itemsize
    _flush()

    if int(raw_len) != total_bytes:
        raise ValueError(f"Tensor list {name!r} byte mismatch: {raw_len} != {total_bytes}")
    return cursor, slabs


class PayloadAssembler:
    """Reconstructs caller-owned ``dict[str, Any]`` payloads via ``serial_utils.decode``."""

    def __init__(self, stream_meta: dict[str, Any], *, expected_total_bytes: int | None = None) -> None:
        if not isinstance(stream_meta, dict) or "frames" not in stream_meta or "strided" not in stream_meta:
            raise ValueError(f"Unsupported payload stream metadata: {stream_meta!r}")

        self._recv_frames: list[torch.Tensor | None] = []
        self._strided_tensors: dict[str, torch.Tensor] = {}
        self._tensor_list_slabs: dict[str, list[tuple[torch.Tensor, list[tuple[int, ...]]]]] = {}
        self._spans: list[tuple[int, int, torch.Tensor]] = []
        cursor = 0

        for raw_len in stream_meta["frames"]:
            nb = int(raw_len)
            if nb < 0:
                raise ValueError(f"Invalid negative frame length {nb}")
            if nb == 0:
                self._recv_frames.append(None)
            else:
                buf = torch.empty(nb, dtype=torch.uint8)
                self._recv_frames.append(buf)
                self._spans.append((cursor, nb, buf))
                cursor += nb

        for entry in stream_meta["strided"]:
            name, dtype_name, shape_list, raw_len = entry
            dtype = serial_utils.parse_torch_dtype(str(dtype_name), str(name))
            shape = tuple(int(d) for d in shape_list)
            nb = int(raw_len)
            expected = math.prod(shape) * dtype.itemsize
            if nb != expected:
                raise ValueError(f"Strided tensor {name!r} byte mismatch: {nb} != {expected}")
            tensor = torch.empty(shape, dtype=dtype)
            self._strided_tensors[str(name)] = tensor
            if nb > 0:
                self._spans.append((cursor, nb, tensor.reshape(-1).view(torch.uint8)))
                cursor += nb

        for entry in stream_meta.get("tensor_lists", ()):
            name, dtype_name, shape_lists, raw_len = entry
            dtype = serial_utils.parse_torch_dtype(str(dtype_name), str(name))
            cursor, slabs = _build_tensor_list_slabs(str(name), dtype, shape_lists, raw_len, cursor, self._spans)
            self._tensor_list_slabs[str(name)] = slabs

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
                    rows.extend(serial_utils._split_tensor_list(slab_t, shapes))
                result[name] = rows
            self._tensor_list_slabs.clear()
        return result


def encode_control_object(obj: Any) -> bytes:
    """Encode control-plane metadata or callables (e.g. ``params``, ``meta``) via ``serial_utils``."""
    items = serial_utils.encode(obj)
    try:
        out = bytearray(serial_utils.calc_packed_size(items))
        serial_utils.pack_into(out, items)
        return bytes(out)
    finally:
        for item in items:
            if isinstance(item, memoryview):
                item.release()


def decode_control_object(raw: bytes | bytearray | memoryview) -> Any:
    """Decode bytes produced by ``encode_control_object``."""
    views = serial_utils.unpack_from(raw)
    try:
        return serial_utils.decode(views)
    finally:
        for v in views:
            v.release()
