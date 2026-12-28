# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The TransferQueue Team
# Copyright 2025 The vLLM project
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

# This implementation is inspired by https://github.com/vllm-project/vllm/blob/main/vllm/v1/serial_utils.py


import math
import pickle
import struct
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from typing import Any, TypeAlias, TypedDict

import cloudpickle
import msgspec
import numpy as np
import torch
import zmq
from msgspec import msgpack
from tensordict import NonTensorData, TensorDict

from transfer_queue.metadata import BatchMeta
from transfer_queue.utils.logging_utils import get_logger
from transfer_queue.utils.tensor_utils import JaggedColumn

CUSTOM_TYPE_PICKLE = 1
CUSTOM_TYPE_CLOUDPICKLE = 2
CUSTOM_TYPE_TENSOR = 3  # For tensor with buffer reference
CUSTOM_TYPE_NESTED_TENSOR = 4  # For nested tensor (strided or jagged)
CUSTOM_TYPE_NUMPY = 5  # For numpy ndarray with buffer reference
CUSTOM_TYPE_BATCH_META = 6  # Plain MessagePack metadata in the extension payload
CUSTOM_TYPE_TENSOR_LIST = 7  # Row shapes and frame references for one column

# 0xC1 is permanently reserved (invalid) in msgpack spec — safe to use as pickle fallback sentinel.
_PICKLE_FALLBACK_SENTINEL = b"\xc1\xfe\xed"
_PICKLE_FALLBACK_SENTINEL_SIZE = len(_PICKLE_FALLBACK_SENTINEL)

bytestr: TypeAlias = bytes | bytearray | memoryview | zmq.Frame

logger = get_logger(__name__)

# Ignore warnings about non-writable buffers from torch.frombuffer. Upper codes will ensure
# the tensors are writable to users.
warnings.filterwarnings(action="ignore", message=r"The given buffer is not writable*", category=UserWarning)

# ContextVar for thread/coroutine-safe buffer storage during serialization/deserialization
# This enables the global _encoder/_decoder instances to be safely used across threads
_encoder_aux_buffers: ContextVar[list[bytestr] | None] = ContextVar("encoder_aux_buffers", default=None)
_decoder_aux_buffers: ContextVar[Sequence[bytestr] | None] = ContextVar("decoder_aux_buffers", default=None)


# Adaptive host byte-copy thresholds shared by pack_into() and RDMA codec streaming:
# - < 64 KiB: direct CPython memoryview slice copy avoids NumPy wrapper overhead
# - 64 KiB..2 MiB: np.copyto releases the GIL for concurrent workers without OpenMP contention
# - >= 2 MiB (writable buffers): torch.copy_ parallelizes across CPU threads
_NUMPY_COPY_MIN_BYTES = 64 * 1024
TORCH_COPY_MIN_BYTES = 2 * 1024 * 1024


def copy_bytes_into(
    dst: memoryview,
    dst_off: int,
    src: memoryview,
    src_off: int,
    length: int,
    *,
    allow_torch: bool = True,
) -> None:
    """Copy ``length`` bytes from 1-D byte ``memoryview`` ``src[src_off:]`` into ``dst[dst_off:]``.

    Set ``allow_torch=False`` inside caller-managed Python thread pools where
    ``torch.get_num_threads()`` is uncapped to avoid nested OpenMP contention.
    """
    if length <= 0:
        return
    if length < _NUMPY_COPY_MIN_BYTES:
        dst[dst_off : dst_off + length] = src[src_off : src_off + length]
        return
    if allow_torch and not dst.readonly and not src.readonly and length >= TORCH_COPY_MIN_BYTES:
        dst_t = torch.frombuffer(dst, dtype=torch.uint8, count=length, offset=dst_off)
        src_t = torch.frombuffer(src, dtype=torch.uint8, count=length, offset=src_off)
        try:
            dst_t.copy_(src_t)
            return
        finally:
            del dst_t, src_t
    dst_np = np.frombuffer(dst, dtype=np.uint8, count=length, offset=dst_off)
    src_np = np.frombuffer(src, dtype=np.uint8, count=length, offset=src_off)
    try:
        np.copyto(dst_np, src_np)
    finally:
        del dst_np, src_np


def is_plain_cpu_tensor(value: Any) -> bool:
    """Return whether ``value`` is a plain strided CPU ``torch.Tensor`` (not nested or subclass)."""
    return type(value) is torch.Tensor and value.layout == torch.strided and not value.is_nested and value.is_cpu


def merge_adjacent_cpu_tensors(rows: Sequence[torch.Tensor]) -> Iterator[torch.Tensor]:
    """Yield non-empty 1-D contiguous CPU views, merging adjacent rows in the same storage."""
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
        dtype = first.dtype
        storage = first.untyped_storage()
        base_ptr = first.data_ptr()

        while i < n:
            nxt = rows[i]
            if nxt.numel() == 0:
                i += 1
                continue
            if (
                nxt.dtype == dtype
                and nxt.is_contiguous()
                and nxt.untyped_storage() is storage
                and nxt.data_ptr() == base_ptr + run_bytes
            ):
                run_bytes += nxt.nbytes
                i += 1
            else:
                break

        # A contiguous singleton can still have a non-unit stride. Byte views require stride 1.
        yield first.detach().as_strided((run_bytes // first.element_size(),), (1,))


def split_tensor_list(flat: torch.Tensor, shapes: list[tuple[int, ...]]) -> list[torch.Tensor]:
    """Split a 1-D contiguous tensor back into zero-copy row views matching ``shapes``."""
    if not shapes:
        return []
    if shapes.count(shapes[0]) == len(shapes):
        return list(flat.view(len(shapes), *shapes[0]).unbind())
    rows = flat.split([math.prod(shape) for shape in shapes])
    return [row if row.shape == shape else row.view(shape) for row, shape in zip(rows, shapes, strict=True)]


class PackedCallable:
    """Share a callable's serialized bytes across the peers of one request."""

    def __init__(self, fn: Callable):
        self.fn = fn
        try:
            self.data = cloudpickle.dumps(fn)
        except _ENCODE_FALLBACK_ERRORS:
            self.data = pickle.dumps(fn, protocol=pickle.HIGHEST_PROTOCOL)

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def __reduce__(self):
        # Whole-message pickle bypasses the MessagePack extension decoder.
        return cloudpickle.loads, (self.data,)


class PackedTensorList:
    """Internal opt-in for one column. Ordinary lists still use the per-item codec."""

    __slots__ = ("flat", "shapes")
    FRAME_BYTES = 8 * 1024 * 1024

    def __init__(self, flat: torch.Tensor, shapes: list[tuple[int, ...]]):
        self.flat = flat
        self.shapes = shapes

    def chunks(self):
        """Keep whole rows together while avoiding large receive buffers."""
        if self.flat.nbytes <= self.FRAME_BYTES:
            yield self.flat, self.shapes
            return
        limit = self.FRAME_BYTES // self.flat.element_size()
        start = offset = count = 0
        for i, shape in enumerate(self.shapes):
            length = math.prod(shape)
            if count and length and count + length > limit:
                yield self.flat.narrow(0, offset, count), self.shapes[start:i]
                start = i
                offset += count
                count = 0
            count += length
        yield self.flat.narrow(0, offset, count), self.shapes[start:]

    def __reduce__(self):
        # The whole message can fall back to pickle. A slice may share storage
        # with rows outside this reply, so serialize only the selected elements.
        return split_tensor_list, (self.flat.clone(), self.shapes)


class MsgpackEncoder:
    """Encoder with custom tensor, NumPy array, and BatchMeta serialization.

    This implementation uses ContextVar for thread-safe buffer storage,
    allowing the global encoder instance to be safely used across multiple
    threads and async coroutines.

    """

    def __init__(self):
        self.encoder = msgpack.Encoder(enc_hook=self.enc_hook)

    @property
    def aux_buffers(self) -> list[bytestr]:
        """Get the current context's aux_buffers."""
        buffers = _encoder_aux_buffers.get()
        assert buffers is not None, "aux_buffers accessed outside of encode() context"
        return buffers

    def encode(self, obj: Any) -> Sequence[bytestr]:
        """Encode a given object to a byte array."""

        bufs: list[bytestr] = [b""]
        token = _encoder_aux_buffers.set(bufs)
        try:
            bufs[0] = self.encoder.encode(obj)
            # This `bufs` list allows us to collect direct pointers to backing
            # buffers of tensors and np arrays, and return them along with the
            # top-level encoded buffer instead of copying their data into the
            # new buffer.
            return bufs
        finally:
            _encoder_aux_buffers.reset(token)

    def enc_hook(self, obj: Any) -> Any:
        """Custom encoding hook for types msgspec doesn't natively support.

        For zero-copy tensor serialization, we need to handle:
        - torch.Tensor: Extract buffer, store metadata
        - TensorDict: Convert to dict structure for recursive processing
        - numpy.ndarray: Convert to tensor for unified handling

        """
        if isinstance(obj, torch.Tensor):
            return self._encode_tensor(obj)

        if isinstance(obj, JaggedColumn):
            # Keep independent row frames for checkpointing and partial clears.
            dtype = str(obj.dtype).removeprefix("torch.")
            buffers = self.aux_buffers
            rows = []
            for buf, shape in obj.row_buffers():
                meta = (dtype, shape, len(buffers))
                rows.append(msgpack.Ext(CUSTOM_TYPE_TENSOR, pickle.dumps(meta, protocol=pickle.HIGHEST_PROTOCOL)))
                buffers.append(buf)
            return rows

        if isinstance(obj, PackedTensorList):
            chunks = []
            for flat, shapes in obj.chunks():
                dtype, _, idx = self._encode_regular_tensor_meta(flat)
                chunks.append((dtype, shapes, idx))
            return msgpack.Ext(CUSTOM_TYPE_TENSOR_LIST, msgpack.encode(chunks))

        # Handle plain TensorDict explicitly for recursive zero-copy; specialized TensorDictBase
        # subclasses (NonTensorStack, LazyStackedTensorDict, SubTensorDict, @tensorclass) fall
        # through to pickle so their concrete type and heterogeneous contents round-trip intact.
        if type(obj) is TensorDict:
            return self._encode_tensordict(obj)

        # Numpy arrays: serialize natively unless the dtype contains Python objects.
        if isinstance(obj, np.ndarray):
            if obj.dtype.kind != "O" and not obj.dtype.hasobject:
                try:
                    return self._encode_numpy(obj)
                except (TypeError, RuntimeError, ValueError):
                    # Fallback to pickle for platforms that don't support the view
                    pass
            # Only true object arrays (or structured dtypes with object fields) reach here
            return msgpack.Ext(CUSTOM_TYPE_PICKLE, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))

        if isinstance(obj, BatchMeta):
            try:
                return msgpack.Ext(CUSTOM_TYPE_BATCH_META, msgpack.encode(_batch_meta_to_wire(obj)))
            except _ENCODE_FALLBACK_ERRORS as e:
                raise RuntimeError(f"Failed to encode BatchMeta as native MessagePack: {e}") from e

        if callable(obj):
            # cloudpickle for arbitrary callables (functions, lambdas, functools.partial,
            # callable class instances, bound methods, etc.)
            data = obj.data if isinstance(obj, PackedCallable) else cloudpickle.dumps(obj)
            return msgpack.Ext(CUSTOM_TYPE_CLOUDPICKLE, data)

        # Fallback to pickle for unknown types
        return msgpack.Ext(CUSTOM_TYPE_PICKLE, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))

    def _encode_tensordict(self, obj: Any) -> dict:
        """Convert TensorDict to a dict structure for recursive msgpack processing.

        This allows msgpack to recursively call enc_hook for each tensor inside,
        enabling zero-copy serialization of nested tensors.
        """
        # NonTensorData is a dataclass, so msgspec would flatten it into a plain dict
        # without calling enc_hook; pickle it explicitly to preserve TensorDict round-trip.
        data_dict = {
            k: (
                msgpack.Ext(CUSTOM_TYPE_PICKLE, pickle.dumps(v, protocol=pickle.HIGHEST_PROTOCOL))
                if isinstance(v, NonTensorData)
                else v
            )
            for k, v in obj.items()
        }

        # Return a marked dict that decoder will recognize
        return {
            "__tq_tensordict__": True,
            "batch_size": list(obj.batch_size),  # torch.Size -> list for msgpack
            "data": data_dict,
        }

    def _encode_tensor(self, obj: torch.Tensor) -> msgpack.Ext:
        """Encode tensor with zero-copy buffer extraction (handles GPU, non-contiguous, nested)."""
        assert len(self.aux_buffers) > 0

        # Handle nested tensors (strided or jagged) via unbind
        if obj.is_nested:
            return self._encode_nested_tensor(obj)

        return self._encode_regular_tensor(obj)

    def _encode_nested_tensor(self, obj: torch.Tensor) -> msgpack.Ext:
        """Encode nested tensor by unbinding into sub-tensors for zero-copy."""
        # Unbind nested tensor into list of regular tensors
        sub_tensors = obj.unbind()

        # Encode each sub-tensor with zero-copy
        encoded_sub_tensors = []
        for t in sub_tensors:
            # Get tensor metadata (dtype, shape, buffer_idx)
            meta = self._encode_regular_tensor_meta(t)
            encoded_sub_tensors.append(meta)

        # Pack: layout type + list of tensor metas
        layout = "jagged" if obj.layout == torch.jagged else "strided"
        nested_meta = {
            "layout": layout,
            "tensors": encoded_sub_tensors,
        }
        return msgpack.Ext(CUSTOM_TYPE_NESTED_TENSOR, pickle.dumps(nested_meta, protocol=pickle.HIGHEST_PROTOCOL))

    def _encode_regular_tensor_meta(self, obj: torch.Tensor) -> tuple:
        """Encode a regular tensor and return its metadata tuple."""
        if not obj.is_contiguous():
            obj = obj.contiguous()

        if obj.device.type != "cpu":
            obj = obj.cpu()

        # Zero-copy byte-level view; force stride 1 so contiguous singletons with non-unit
        # stride (e.g. x[5:7:2]) can still be viewed as uint8.
        numel = obj.numel()
        flat = obj.detach().as_strided((numel,), (1,)) if numel else obj.detach().reshape(0)
        arr = flat.view(torch.uint8).numpy()
        buf = memoryview(arr)
        idx = len(self.aux_buffers)
        self.aux_buffers.append(buf)

        dtype = str(obj.dtype).removeprefix("torch.")
        return (dtype, tuple(obj.shape), idx)

    def _encode_regular_tensor(self, obj: torch.Tensor) -> msgpack.Ext:
        """Encode a regular (non-nested) tensor with zero-copy."""
        if obj.is_sparse:
            if obj.device.type != "cpu":
                obj = obj.cpu()
            return msgpack.Ext(CUSTOM_TYPE_PICKLE, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))

        meta = self._encode_regular_tensor_meta(obj)
        return msgpack.Ext(CUSTOM_TYPE_TENSOR, pickle.dumps(meta, protocol=pickle.HIGHEST_PROTOCOL))

    def _encode_numpy(self, obj: np.ndarray) -> msgpack.Ext:
        """Encode numpy array with zero-copy buffer extraction."""
        # Ensure C-contiguous layout; no-op when already contiguous
        if not obj.flags["C_CONTIGUOUS"]:
            obj = np.ascontiguousarray(obj)

        # Byte-level view as uint8 then ravel → 1-D C-contiguous raw-bytes array
        buf = memoryview(obj.view(np.uint8).ravel())
        idx = len(self.aux_buffers)
        self.aux_buffers.append(buf)

        meta = (str(obj.dtype), tuple(obj.shape), idx)
        return msgpack.Ext(CUSTOM_TYPE_NUMPY, pickle.dumps(meta, protocol=pickle.HIGHEST_PROTOCOL))


class MsgpackDecoder:
    """Decoder with custom tensor, NumPy array, and BatchMeta serialization.

    This implementation uses ContextVar for thread-safe buffer storage,
    allowing the global decoder instance to be safely used across multiple
    threads and async coroutines.
    """

    def __init__(self):
        self.decoder = msgpack.Decoder(ext_hook=self.ext_hook)

    @property
    def aux_buffers(self) -> Sequence[bytestr]:
        """Get the current context's aux_buffers."""
        buffers = _decoder_aux_buffers.get()
        assert buffers is not None, "aux_buffers accessed outside of decode() context"
        return buffers

    def decode(self, bufs: bytestr | Sequence[bytestr]) -> Any:
        """Decode a list of bytes."""
        if isinstance(bufs, bytestr):
            result = self.decoder.decode(bufs)
        else:
            token = _decoder_aux_buffers.set(bufs)
            try:
                result = self.decoder.decode(bufs[0])  # type: ignore[index]
            finally:
                _decoder_aux_buffers.reset(token)

        return self._reconstruct_special_types(result)

    def _reconstruct_special_types(self, obj: Any) -> Any:
        """Recursively restore TensorDict from its marked dict representation."""
        if isinstance(obj, dict):
            # Check if this is a TensorDict marker
            if obj.get("__tq_tensordict__") is True:
                return self._reconstruct_tensordict(obj)
            # Recursively process dict values
            return {k: self._reconstruct_special_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._reconstruct_special_types(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(self._reconstruct_special_types(item) for item in obj)
        return obj

    def _reconstruct_tensordict(self, obj: dict) -> Any:
        """Reconstruct TensorDict from marked dict structure."""
        try:
            from tensordict import TensorDict

            batch_size = obj["batch_size"]
            data = obj["data"]
            # Recursively process nested data
            processed_data = self._reconstruct_special_types(data)
            return TensorDict(processed_data, batch_size=batch_size)
        except ImportError:
            # If tensordict not available, return as dict
            return obj

    def _decode_tensor(self, meta: tuple, *, writable: bool = False) -> torch.Tensor:
        """Decode tensor from (dtype, shape, buffer_idx) tuple."""
        dtype, shape, idx = meta
        buffer = self.aux_buffers[idx]
        torch_dtype = getattr(torch, dtype)

        if not buffer:  # Handle empty tensors
            return torch.empty(shape, dtype=torch_dtype)

        if writable and memoryview(buffer).readonly:
            buffer = bytearray(buffer)

        # Create uint8 tensor from buffer, then view as original dtype and reshape
        arr = torch.frombuffer(buffer, dtype=torch.uint8)
        # Convert back to proper shape & type
        return arr.view(torch_dtype).view(shape)

    def _decode_tensor_rows(self, dtype: str, shapes: list[tuple[int, ...]], idx: int) -> list[torch.Tensor]:
        if not 0 < idx < len(self.aux_buffers):
            raise ValueError(f"Invalid tensor list frame index {idx}")
        if not shapes or any(dim < 0 for shape in shapes for dim in shape):
            raise ValueError("Invalid tensor list shapes")
        count = sum(map(math.prod, shapes))
        torch_dtype = parse_torch_dtype(dtype, "tensor list")
        expected = count * torch_dtype.itemsize
        actual = memoryview(self.aux_buffers[idx]).nbytes
        if actual != expected:
            raise ValueError(f"Tensor list frame {idx} has {actual} bytes, expected {expected}")
        canonical_dtype = str(torch_dtype).removeprefix("torch.")
        flat = self._decode_tensor((canonical_dtype, (count,), idx), writable=True)
        return split_tensor_list(flat, shapes)

    def _decode_nested_tensor(self, nested_meta: dict) -> torch.Tensor:
        """Decode nested tensor from serialized sub-tensors."""
        layout = nested_meta["layout"]
        tensor_metas = nested_meta["tensors"]

        # Decode each sub-tensor
        sub_tensors = [self._decode_tensor(meta) for meta in tensor_metas]

        # Reconstruct nested tensor with appropriate layout
        if layout == "jagged":
            return torch.nested.as_nested_tensor(sub_tensors, layout=torch.jagged)
        else:  # strided
            return torch.nested.as_nested_tensor(sub_tensors, layout=torch.strided)

    def _decode_numpy(self, meta: tuple) -> np.ndarray:
        """Decode numpy array from (dtype_str, shape, buffer_idx) tuple."""
        dtype_str, shape, idx = meta
        buffer = self.aux_buffers[idx]
        np_dtype = np.dtype(dtype_str)

        if not buffer:  # empty array
            return np.empty(shape, dtype=np_dtype)

        # Reconstruct from raw bytes: uint8 view → reinterpret as original dtype
        arr = np.frombuffer(buffer, dtype=np.uint8)
        return arr.view(np_dtype).reshape(shape)

    def ext_hook(self, code: int, data: memoryview) -> Any:
        """Custom decoding hook for types msgspec doesn't natively support.

        For zero-copy tensor serialization, we need to handle:
        - torch.Tensor: Extract buffer, store metadata
        - TensorDict: Convert to dict structure for recursive processing
        - numpy.ndarray: Convert to tensor for unified handling
        """
        if code == CUSTOM_TYPE_PICKLE:
            return pickle.loads(data)
        if code == CUSTOM_TYPE_CLOUDPICKLE:
            return cloudpickle.loads(data)
        if code == CUSTOM_TYPE_TENSOR:
            meta = pickle.loads(data)
            return self._decode_tensor(meta)
        if code == CUSTOM_TYPE_TENSOR_LIST:
            chunks = msgpack.decode(data, type=list[tuple[str, list[tuple[int, ...]], int]])
            if not chunks:
                raise ValueError("Empty tensor list extension")
            rows = []
            for chunk in chunks:
                rows.extend(self._decode_tensor_rows(*chunk))
            return rows
        if code == CUSTOM_TYPE_NESTED_TENSOR:
            nested_meta = pickle.loads(data)
            return self._decode_nested_tensor(nested_meta)
        if code == CUSTOM_TYPE_NUMPY:
            meta = pickle.loads(data)
            return self._decode_numpy(meta)
        if code == CUSTOM_TYPE_BATCH_META:
            return _decode_batch_meta(data)

        raise NotImplementedError(f"Extension type code {code} is not supported")


def parse_torch_dtype(dtype: Any, field_name: str) -> torch.dtype:
    """Resolve a Torch dtype or a name used in a schema or checkpoint."""
    resolved = getattr(torch, dtype.removeprefix("torch."), None) if isinstance(dtype, str) else dtype
    if not isinstance(resolved, torch.dtype):
        # Report invalid schemas before the whole-message pickle fallback.
        raise RuntimeError(f"Invalid Torch dtype {dtype!r} for field {field_name!r}")
    return resolved


def encode_field_schema(fields: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Prepare a field schema with canonical dtype names."""
    encoded = {}
    for name, field in fields.items():
        field = dict(field)
        dtype = field.get("dtype")
        if dtype is not None:
            field["dtype"] = str(parse_torch_dtype(dtype, name)).removeprefix("torch.")
        encoded[name] = field
    return encoded


def decode_field_schema(fields: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Restore Torch dtypes and shape tuples while preserving per-sample indexing."""
    decoded = {}
    for name, field in fields.items():
        field = dict(field)
        dtype = field.get("dtype")
        if dtype is not None:
            field["dtype"] = parse_torch_dtype(dtype, name)
        shape = field.get("shape")
        if shape is not None:
            field["shape"] = tuple(shape)
        per_sample_shapes = field.get("per_sample_shapes")
        if isinstance(per_sample_shapes, dict):
            field["per_sample_shapes"] = {
                index: tuple(shape) if shape is not None else None for index, shape in per_sample_shapes.items()
            }
        elif per_sample_shapes is not None:
            field["per_sample_shapes"] = [tuple(shape) if shape is not None else None for shape in per_sample_shapes]
        decoded[name] = field
    return decoded


def _batch_meta_to_wire(metadata: BatchMeta) -> dict[str, Any]:
    wire: dict[str, Any] = {
        "global_indexes": metadata.global_indexes,
        "partition_ids": metadata.partition_ids,
        "field_schema": encode_field_schema(metadata.field_schema),
        "production_status": metadata.production_status.tobytes(),
    }
    if any(metadata.custom_meta):
        wire["custom_meta"] = metadata.custom_meta
    if any(metadata._custom_backend_meta):
        wire["custom_backend_meta"] = metadata._custom_backend_meta
    if any(metadata._links):
        wire["links"] = metadata._links
    return wire


class _BatchField(msgspec.Struct, forbid_unknown_fields=True):
    """Decode controller shapes as tuples without allocating a temporary list per row."""

    dtype: str | None
    shape: tuple[int, ...] | None
    is_nested: bool
    is_non_tensor: bool
    per_sample_shapes: list[tuple[int, ...] | None] | None | msgspec.UnsetType = msgspec.UNSET


class _BatchMetaWire(TypedDict, total=False):
    global_indexes: list[int]
    partition_ids: list[str]
    field_schema: dict[str, _BatchField]
    production_status: bytes
    custom_meta: list[dict[str, Any]]
    custom_backend_meta: list[dict[str, Any]]
    links: list[dict[str, int]]


_batch_meta_decoder = msgpack.Decoder(_BatchMetaWire)


def _decode_batch_meta(data: memoryview) -> BatchMeta:
    try:
        wire = _batch_meta_decoder.decode(data)
    except msgspec.ValidationError:
        # User-created BatchMeta fields can omit controller keys or carry extra attributes.
        wire = msgpack.decode(data)
        fields = decode_field_schema(wire["field_schema"])
    else:
        fields = {}
        for name, field in wire["field_schema"].items():
            meta = msgspec.structs.asdict(field)
            if field.per_sample_shapes is msgspec.UNSET:
                del meta["per_sample_shapes"]
            if field.dtype is not None:
                meta["dtype"] = parse_torch_dtype(field.dtype, name)
            fields[name] = meta

    return BatchMeta(
        global_indexes=wire["global_indexes"],
        partition_ids=wire["partition_ids"],
        field_schema=fields,
        production_status=np.frombuffer(wire["production_status"], dtype=np.int8),
        custom_meta=wire.get("custom_meta"),
        _custom_backend_meta=wire.get("custom_backend_meta"),
        _links=wire.get("links"),
    )


_encoder = MsgpackEncoder()
_decoder = MsgpackDecoder()


# Values msgpack cannot represent. None of these derive from ValueError: OverflowError is
# an ArithmeticError, RecursionError a RuntimeError, and msgspec's own errors subclass
# Exception directly. pickle handles all of them (arbitrary-precision ints,
# self-referential containers, ...), so they are degradation paths rather than failures.
_ENCODE_FALLBACK_ERRORS = (
    TypeError,
    ValueError,
    OverflowError,
    RecursionError,
    msgspec.MsgspecError,
)


_SCALAR_METADATA_TYPES = {type(None), bool, float, str, bytes}


def validate_metadata_dicts(rows: Iterable[Any], name: str = "metadata") -> None:
    """Validate that ``rows`` are ``str``-keyed ``dict``s of lossless native MessagePack values."""
    non_empty: list[dict[str, Any]] = []
    stack: list[tuple[Any, bool]] = []
    active: set[int] = set()
    for row in rows:
        if type(row) is not dict:
            raise ValueError(f"{name} entries must be dicts, got {type(row).__name__}")
        if not row:
            continue
        non_empty.append(row)
        stack.append((row, True))
        while stack:
            cur, entering = stack.pop()
            obj_id = id(cur)
            if not entering:
                active.remove(obj_id)
                continue
            if obj_id in active:
                raise ValueError(f"{name} cannot contain circular references for native MessagePack")
            if type(cur) is dict:
                if cur.get("__tq_tensordict__") is True:
                    raise ValueError(f"{name} dicts cannot set reserved marker '__tq_tensordict__': True")
                for key in cur:
                    if type(key) is not str:
                        raise ValueError(
                            f"{name} dict keys must be str for native MessagePack, got {type(key).__name__}"
                        )
                values: Iterable[Any] = cur.values()
            else:
                values = cur
            has_nested = False
            for value in values:
                value_type = type(value)
                if value_type in _SCALAR_METADATA_TYPES:
                    continue
                if value_type is int:
                    if -(1 << 63) <= value < (1 << 64):
                        continue
                    raise ValueError(f"{name} int out of 64-bit native MessagePack range: {value}")
                if value_type is list or value_type is dict:
                    if value:
                        if not has_nested:
                            active.add(obj_id)
                            stack.append((cur, False))
                            has_nested = True
                        stack.append((value, True))
                    continue
                raise ValueError(f"{name} values must be native MessagePack types, got {value_type.__name__}")
    if non_empty:
        try:
            msgpack.encode(non_empty)
        except _ENCODE_FALLBACK_ERRORS as error:
            raise ValueError(f"{name} must be native MessagePack: {error}") from error


def _is_pickle_fallback(frame: bytestr) -> bool:
    """Whether ``frame`` is the pickle fallback marker.

    Compares buffer contents rather than using ``==``: every receiver calls
    ``recv_multipart(copy=False)`` and so holds ``zmq.Frame`` objects, which do not
    implement ``__eq__`` against ``bytes``. Testing the size first keeps the msgpack
    path copy-free.
    """
    try:
        view = memoryview(frame)
    except TypeError:
        return False
    return view.nbytes == _PICKLE_FALLBACK_SENTINEL_SIZE and view.tobytes() == _PICKLE_FALLBACK_SENTINEL


def encode(obj: Any) -> list[bytestr]:
    """Encode an object via msgpack zero-copy; falls back to pickle on failure.

    The pickle path is a normal degradation path (e.g. body contains torch.dtype
    objects). Use this as the single entry point for all ZMQ message serialization.
    """
    try:
        return list(_encoder.encode(obj))
    except _ENCODE_FALLBACK_ERRORS as e:
        logger.warning(
            "encode: msgpack failed (%s), falling back to pickle.",
            type(e).__name__,
        )
        return [_PICKLE_FALLBACK_SENTINEL, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)]


def decode(frames: list) -> Any:
    """Decode frames produced by encode.

    Transparently handles both the msgpack zero-copy path and the pickle
    fallback path based on the leading sentinel frame.
    """
    if len(frames) >= 2 and _is_pickle_fallback(frames[0]):
        return pickle.loads(frames[1])
    return _decoder.decode(frames)


# Packed buffer layout:
#     [item_count: uint32 LE]
#     [N × (payload_offset: uint32 LE, payload_size: uint32 LE)]
#     [payload_0 ... payload_{N-1}]
_PACK_HEADER_FMT = "<I"
_PACK_HEADER_SIZE = struct.calcsize(_PACK_HEADER_FMT)
_PACK_ENTRY_FMT = "<II"
_PACK_ENTRY_SIZE = struct.calcsize(_PACK_ENTRY_FMT)


def calc_packed_size(items: Sequence[bytestr]) -> int:
    """Total bytes required to pack ``items`` into one buffer."""
    return _PACK_HEADER_SIZE + len(items) * _PACK_ENTRY_SIZE + sum(memoryview(item).nbytes for item in items)


def pack_into(target_buffer: bytestr, items: Sequence[bytestr]) -> None:
    """Concatenate ``items`` into ``target_buffer``, which must be at least ``calc_packed_size(items)`` bytes."""
    with memoryview(target_buffer) as raw_mv, raw_mv.cast("B") as target_mv:
        # Materialise the views once: they are needed for both the size check and the
        # copy, and calc_packed_size would otherwise walk every item a second time.
        item_mvs = [memoryview(item).cast("B") for item in items]
        try:
            count = len(item_mvs)
            required = _PACK_HEADER_SIZE + count * _PACK_ENTRY_SIZE + sum(mv.nbytes for mv in item_mvs)
            if target_mv.nbytes < required:
                raise ValueError(f"pack_into: target buffer has {target_mv.nbytes} bytes, requires {required}")
            struct.pack_into(_PACK_HEADER_FMT, target_mv, 0, count)

            entry_offset = _PACK_HEADER_SIZE
            payload_offset = _PACK_HEADER_SIZE + count * _PACK_ENTRY_SIZE

            for item_mv in item_mvs:
                nbytes = item_mv.nbytes
                struct.pack_into(_PACK_ENTRY_FMT, target_mv, entry_offset, payload_offset, nbytes)
                # Callers (including batch_encode_into inside KVStorageManager._io_executor)
                # run in thread pools with uncapped torch threads; release the GIL via NumPy
                # rather than launching nested OpenMP torch.copy_ teams.
                copy_bytes_into(target_mv, payload_offset, item_mv, 0, nbytes, allow_torch=False)
                entry_offset += _PACK_ENTRY_SIZE
                payload_offset += nbytes
        finally:
            for item_mv in item_mvs:
                item_mv.release()


def unpack_from(source_buffer: bytestr) -> list[memoryview]:
    """Split a packed buffer back into N memoryview slices over ``source_buffer``."""
    mv = memoryview(source_buffer)
    item_count = struct.unpack_from(_PACK_HEADER_FMT, mv, 0)[0]
    result: list[memoryview] = []
    for i in range(item_count):
        offset, length = struct.unpack_from(_PACK_ENTRY_FMT, mv, _PACK_HEADER_SIZE + i * _PACK_ENTRY_SIZE)
        result.append(mv[offset : offset + length])
    return result


def encode_bytes(obj: Any) -> bytes:
    """Encode a single object into one packed ``bytes`` buffer via ``encode`` and ``pack_into``."""
    items = encode(obj)
    try:
        out = bytearray(calc_packed_size(items))
        pack_into(out, items)
        return bytes(out)
    finally:
        for item in items:
            if isinstance(item, memoryview):
                item.release()


def decode_bytes(raw: bytestr) -> Any:
    """Decode a packed buffer produced by ``encode_bytes``."""
    return decode(unpack_from(raw))


def batch_encode_into(
    objs: list[Any],
    alloc_buff_func: Callable[[list[int]], list[Any]],
    *,
    num_workers: int = 1,
) -> tuple[list[np.ndarray | memoryview], list[int]]:
    """Encode multiple objects in-place into caller-allocated buffers.

    Each object is msgpack-encoded (with zero-copy tensor/ndarray extraction)
    and packed into a buffer slot supplied by ``alloc_buff_func``. Buffers are
    written in place; the function returns the same buffer list along with
    each slot's packed byte length.

    Args:
        objs: Objects to encode, one per output buffer slot.
        alloc_buff_func: Callable taking per-object packed sizes and returning
            the corresponding buffer list. ``buffers[i]`` must be an
            ``np.ndarray`` or ``memoryview`` holding at least ``sizes[i]``
            bytes.
        num_workers: Thread count for parallel packing. Default 1 (serial).

    Returns:
        tuple[list[np.ndarray | memoryview], list[int]]: The buffers returned by
            ``alloc_buff_func`` with packed bytes written, paired with each
            object's packed length (``<=`` buffer capacity).

    Note:
        Lifetime is caller-owned: this function holds no references to the
        buffers after return. Whatever backs the allocation must outlive all
        downstream consumers.

    Example:
        >>> # Pack two tensors into pre-allocated pinned uint8 tensor buffers
        >>> def alloc(sizes):
        ...     return [torch.empty(s, dtype=torch.uint8, pin_memory=True) for s in sizes]
        >>> objs = [torch.tensor([1, 2, 3]), torch.tensor([4.0, 5.0])]
        >>> bufs, lengths = batch_encode_into(objs, alloc)
        >>> print(f"packed sizes: {lengths}")
    """
    batch_items = [encode(obj) for obj in objs]
    batch_sizes = [calc_packed_size(items) for items in batch_items]
    buffers = alloc_buff_func(batch_sizes)

    def _pack_one(pair: tuple[Any, list[bytestr]]) -> None:
        buf, items = pair
        mv = buf.numpy().data if hasattr(buf, "numpy") else memoryview(buf)
        pack_into(mv, items)

    if num_workers <= 1:
        for pair in zip(buffers, batch_items, strict=True):
            _pack_one(pair)
    else:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            list(executor.map(_pack_one, zip(buffers, batch_items, strict=True)))

    return buffers, batch_sizes


def batch_decode_from(source_buffers: Sequence[np.ndarray | memoryview]) -> list[Any]:
    """Reverse of ``batch_encode_into``: unpack and decode each filled buffer.

    Args:
        source_buffers: Per-object receive buffers in order. Each must be an
            ``np.ndarray`` or ``memoryview``.

    Returns:
        list[Any]: Decoded objects, one per input buffer, in the same order.

    Note:
        Tensors and ndarrays in the result are zero-copy views over the
        source buffers. The Python reference chain (``torch.frombuffer`` ->
        ``Py_buffer`` -> memoryview slice -> parent memoryview -> numpy array
        -> original buffer) keeps the source alive as long as the decoded
        object is reachable; the caller does NOT need to retain the source
        buffer separately.

    Example:
        >>> # Round-trip: encode then decode
        >>> def alloc(sizes):
        ...     return [torch.empty(s, dtype=torch.uint8) for s in sizes]
        >>> objs = [torch.tensor([1, 2, 3]), torch.tensor([4.0, 5.0])]
        >>> bufs, _ = batch_encode_into(objs, alloc)
        >>> decoded = batch_decode_from(bufs)
    """
    return [
        decode(unpack_from(buf.numpy().data if hasattr(buf, "numpy") else memoryview(buf))) for buf in source_buffers
    ]
