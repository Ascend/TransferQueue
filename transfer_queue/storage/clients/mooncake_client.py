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

import contextlib
import time
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Any

import torch
from torch import Tensor

from transfer_queue.storage.clients.base import StorageClientFactory, StorageKVClient
from transfer_queue.utils import serial_utils
from transfer_queue.utils.logging_utils import get_logger
from transfer_queue.utils.mooncake_utils import (
    GdrStaging,
    _aligned_offsets,
    chunk_subkeys,
    split_by_bytes,
)
from transfer_queue.utils.tensor_utils import allocate_empty_tensors, get_nbytes, merge_contiguous_memory

logger = get_logger(__name__)

try:
    import torch_npu  # noqa: F401

    NPU_IMPORTED: bool = True
except Exception:  # pragma: no cover - accelerator optional
    NPU_IMPORTED = False


def _resolve_npu_device() -> int | None:
    """Return the NPU device this process is bound to, or ``None`` if it uses no NPU.

    Ascend ACL contexts are thread-local, so this must run on the thread that owns
    the device (``__init__``). Resolving it on a context-less pool worker would
    always report device 0. Gating on ``is_initialized()`` (rather than
    ``is_available()``) keeps a process that never touches the NPU from allocating
    device memory and contending for device 0.
    """
    if not NPU_IMPORTED:
        return None
    try:
        if not torch.npu.is_initialized():
            return None
        return int(torch.npu.current_device())
    except Exception:
        logger.warning("Failed to resolve the current NPU device.", exc_info=True)
        return None


MOONCAKE_STORE_IMPORTED: bool = True
try:
    from mooncake.store import MooncakeDistributedStore, ReplicateConfig

except ImportError:
    MOONCAKE_STORE_IMPORTED = False

MOONCAKE_BUFFER_POOL_IMPORTED: bool = True
try:
    from mooncake.store import BufferPool
except ImportError:
    # Older mooncake builds have no lease API; those fall back to registering per transfer.
    MOONCAKE_BUFFER_POOL_IMPORTED = False

BATCH_SIZE_LIMIT: int = 400
MAX_BATCH_WORKER_THREADS = 4
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 1.0


@contextlib.contextmanager
def _leased_buffer(lease: Any, role: str) -> Iterator[None]:
    """Release a pooled buffer on exit without masking an in-flight failure."""
    try:
        yield
    except BaseException:
        # A failed transfer can leave the buffer unreturnable; keep the original cause.
        try:
            lease.release()
        except Exception as release_error:
            logger.warning(f"Returning the pooled {role} buffer failed: {release_error}")
        raise
    lease.release()


def _release_encoded_items(encoded_batch: Iterable[list[serial_utils.bytestr]]) -> None:
    """Release views produced by ``serial_utils.encode`` so tracebacks cannot pin source buffers."""
    for encoded in encoded_batch:
        for item in encoded:
            if isinstance(item, memoryview):
                item.release()
        encoded.clear()


def _copy_tensors_into_buffer(lease, tensors: list[Tensor], offsets: list[int]) -> None:
    """Pack tensors into the pooled send buffer, one ``copy_`` per run of adjacent rows.

    Rows a caller slices out of one batch tensor stay adjacent and share a width, so
    ``_aligned_offsets`` spaces them evenly and a whole field moves in a single strided copy.
    A batch spanning several fields would otherwise copy row by row, and building those views
    dominates the transfer once worker threads contend for the GIL.

    Views are dropped even when a copy raises: the pool refuses to return a buffer while an
    exported view of it is alive, and an exception would otherwise keep it in its frame.
    """
    start = 0
    while start < len(tensors):
        first, end = tensors[start], start + 1
        width = first.nbytes
        if width:
            base, storage, dtype = first.data_ptr(), first.untyped_storage(), first.dtype
            while end < len(tensors):
                row = tensors[end]
                if (
                    row.nbytes != width
                    or row.data_ptr() != base + (end - start) * width
                    or row.dtype is not dtype
                    or row.untyped_storage() is not storage
                ):
                    break
                end += 1
            rows, cols, data = end - start, first.numel(), first
            if rows == 1:
                staged = torch.frombuffer(lease.buffer, dtype=dtype, count=cols, offset=offsets[start]).view_as(first)
            else:
                stride = (offsets[start + 1] - offsets[start]) // first.element_size()
                data = first.as_strided((rows, cols), (cols, 1))
                staged = torch.frombuffer(
                    lease.buffer, dtype=dtype, count=(rows - 1) * stride + cols, offset=offsets[start]
                ).as_strided((rows, cols), (stride, 1))
            try:
                staged.copy_(data)
            finally:
                del staged
        start = end


def _copy_buffer_into_tensors(lease, tensors: list[Tensor], offsets: list[int]) -> None:
    """Copy a pooled receive buffer back into caller-owned tensors.

    Reads allocate their own destinations, so a whole group is usually one uniform block and
    needs no run scan.

    Views are dropped even when a copy raises: the pool refuses to return a buffer while an
    exported view of it is alive, and an exception would otherwise keep it in its frame.
    """
    # torch.frombuffer rejects count=0, and an empty tensor has nothing to copy.
    staged = [(t, off) for t, off in zip(tensors, offsets, strict=True) if t.numel()]
    if not staged:
        return
    tensors = [t for t, _ in staged]
    offsets = [off for _, off in staged]

    t0 = tensors[0]
    numel = t0.numel()
    # A uniform, tightly packed group copies in one strided pass; ragged groups copy per tensor.
    uniform = len(tensors) > 1
    if uniform:
        base_off = t0.storage_offset()
        base_ptr = t0.untyped_storage().data_ptr()
        for j, t in enumerate(tensors):
            if (
                t.dtype != t0.dtype
                or t.shape != t0.shape
                or not t.is_contiguous()
                or t.storage_offset() != base_off + j * numel
                or t.untyped_storage().data_ptr() != base_ptr
            ):
                uniform = False
                break

    if uniform:
        k = len(tensors)
        stride_elems = (offsets[1] - offsets[0]) // t0.element_size()
        staged = torch.frombuffer(lease.buffer, dtype=t0.dtype, count=(k - 1) * stride_elems + numel).as_strided(
            (k, numel), (stride_elems, 1)
        )
        try:
            t0.as_strided((k, numel), (numel, 1), t0.storage_offset()).copy_(staged)
        finally:
            del staged
        return

    for tensor, off in zip(tensors, offsets, strict=True):
        staged = torch.frombuffer(lease.buffer, dtype=tensor.dtype, count=tensor.numel(), offset=off)
        try:
            tensor.copy_(staged.view(tensor.shape))
        finally:
            del staged


@StorageClientFactory.register("MooncakeStoreClient")
class MooncakeStoreClient(StorageKVClient):
    """
    Storage client for MooncakeStore.
    """

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        if not MOONCAKE_STORE_IMPORTED:
            raise ImportError("Mooncake Store not installed. Please install via: pip install mooncake-transfer-engine")

        # Required: Address of local host
        self.local_hostname = config.get("local_hostname", "")
        # Required: Address of the HTTP metadata server (e.g., "localhost:8080")
        self.metadata_server = config.get("metadata_server", None)
        # Required: Address of the master server RPC endpoint (e.g., "localhost:8081")
        self.master_server_address = config.get("master_server_address")

        self.global_segment_size = int(config.get("global_segment_size", 4096 * 1024 * 1024))
        self.local_buffer_size = int(config.get("local_buffer_size", 1024 * 1024 * 1024))
        self.use_put_buffer_pool = bool(config.get("use_put_buffer_pool", False))
        self.protocol = config.get("protocol", "tcp")
        self.device_name = config.get("device_name", "")
        if self.device_name is None:
            self.device_name = ""

        self.use_gdr = bool(config.get("use_gdr", False))
        if self.use_gdr and self.protocol != "rdma":
            raise ValueError(
                f"use_gdr=True requires protocol='rdma', but got protocol='{self.protocol}'. "
                "GDR writes directly into GPU memory via RDMA and is incompatible with TCP transport."
            )
        # gdr_staging_buffer_mb > 0: use persistent staging buffer (GDR path).
        # gdr_staging_buffer_mb = 0: fall back to CPU RDMA path even if use_gdr=True.
        self.gdr_staging_buffer_mb = int(config.get("gdr_staging_buffer_mb", 1024))
        buffer_bytes = self.gdr_staging_buffer_mb * 1024 * 1024
        # GdrStaging instance created eagerly but cudaMalloc is deferred to first use.
        # Skip GDR if CUDA context is not initialized in this process (e.g. CPU-only workers)
        gdr_eligible = self.use_gdr and buffer_bytes > 0 and torch.cuda.is_initialized()
        self._gdr_staging: GdrStaging | None = GdrStaging(buffer_bytes) if gdr_eligible else None

        if self.local_hostname is None or self.local_hostname == "":
            from transfer_queue.utils.zmq_utils import get_node_ip_address

            ip = get_node_ip_address()
            logger.info(f"Try to use Ray IP ({ip}) as local hostname for MooncakeStore.")
            self.local_hostname = ip

        if self.metadata_server is None or not isinstance(self.metadata_server, str):
            raise ValueError("Missing or invalid 'metadata_server' in config")
        if self.master_server_address is None or not isinstance(self.master_server_address, str):
            raise ValueError("Missing or invalid 'master_server_address' in config")

        # Support P2PHANDSHAKE mode: if metadata_server is "P2PHANDSHAKE" (case-insensitive),
        # normalize to the exact string "P2PHANDSHAKE" and pass it directly without adding
        # http:// prefix. This avoids IP detection issues in multi-NIC environments.
        if str(self.metadata_server).strip().upper() == "P2PHANDSHAKE":
            self.metadata_server = "P2PHANDSHAKE"
        else:
            if not self.metadata_server.startswith("http://") and not self.metadata_server.startswith("etcd://"):
                self.metadata_server = f"http://{self.metadata_server}"
            if not self.metadata_server.startswith("etcd://") and not self.metadata_server.endswith("/metadata"):
                self.metadata_server = self.metadata_server + "/metadata"

        self.replica_config = ReplicateConfig()
        # When offload is enabled, hard_pin must be disabled so that objects can be evicted
        # and offloaded to SSD. Hard-pinned objects are never evicted by Mooncake.
        offload_conf = config.get("offload", {})
        offload_enabled = bool(offload_conf.get("enabled", False)) if isinstance(offload_conf, Mapping) else False
        hard_pin = config.get("hard_pin", None)
        if hard_pin is None:
            # Auto-manage: disable hard_pin when offload is enabled
            hard_pin = not offload_enabled
        self.replica_config.with_hard_pin = bool(hard_pin)

        # Capture on the owning thread; pool workers reuse it via _bind_npu_device.
        self._npu_device = _resolve_npu_device()

        self._store = MooncakeDistributedStore()
        ret = self._store.setup(
            self.local_hostname,
            self.metadata_server,
            self.global_segment_size,
            self.local_buffer_size,
            self.protocol,
            self.device_name,
            self.master_server_address,
        )
        if ret != 0:
            raise RuntimeError(f"Mooncake store setup failed with error code: {ret}")

        # Only RDMA transfers pay for register_buffer (a kernel op far slower than the transfer it
        # enables); TCP transfers would pay the extra staging copy for no gain, so leave them unpooled.
        # See https://github.com/Ascend/TransferQueue/issues/169
        use_pool = MOONCAKE_BUFFER_POOL_IMPORTED and self.protocol == "rdma"
        self._buffer_pool = (
            BufferPool(self._store, max_bytes=self.local_buffer_size, max_regions=MAX_BATCH_WORKER_THREADS)
            if use_pool
            else None
        )
        self._pool_fallback_warned = False
        if not MOONCAKE_BUFFER_POOL_IMPORTED and self.protocol == "rdma" and self._gdr_staging is None:
            logger.warning(
                "mooncake.store.BufferPool is unavailable, so every CPU read and put registers and "
                "unregisters its own buffer. Upgrade to mooncake-transfer-engine >= 0.3.13 "
                "to lease pre-registered buffers instead."
            )
        # Claim at most half the registered buffer: mooncake stages its own reads from the
        # same region, so splitting all of it across the read and put workers would starve those reads.
        self._pool_share_bytes = self.local_buffer_size // (2 * MAX_BATCH_WORKER_THREADS)

    def _bind_npu_device(self) -> None:
        """``ThreadPoolExecutor`` initializer: bind a worker to ``self._npu_device``."""
        if self._npu_device is None:
            return
        try:
            torch.npu.set_device(self._npu_device)
        except Exception:
            logger.warning(
                f"Failed to bind NPU device {self._npu_device} on a worker thread; "
                "Mooncake buffer register/unregister may fail.",
                exc_info=True,
            )

    def put(self, keys: list[str], values: list[Any]) -> list[dict | None]:
        """Stores multiple key-value pairs to MooncakeStore.

        Args:
            keys (List[str]): List of unique string identifiers.
            values (List[Any]): List of values to store (tensors, scalars, dicts, etc.).

        Returns:
            Per-key metadata aligned with ``keys``. Tensor entries are ``None``;
            non-tensor entries carry ``{"packed_size": int}`` so the get-side
            can pre-allocate the receive buffer.
        """

        if not isinstance(keys, list) or not isinstance(values, list):
            raise ValueError("keys and values must be lists")
        if len(keys) != len(values):
            raise ValueError("Number of keys must match number of values")

        use_gdr_path = self.use_gdr and self._gdr_staging is not None

        tensor_keys: list[str] = []
        tensor_values: list[Tensor] = []
        non_tensor_keys: list[str] = []
        non_tensor_values: list[Any] = []

        for key, value in zip(keys, values, strict=True):
            if isinstance(value, torch.Tensor):
                tensor_keys.append(key)
                tensor_values.append(value)
            else:
                non_tensor_keys.append(key)
                non_tensor_values.append(value)

        gdr_meta: dict[str, dict | None] = {}
        if use_gdr_path and tensor_keys:
            gdr_meta = dict(zip(tensor_keys, self._put_tensors_gdr(tensor_keys, tensor_values), strict=True))

        tensor_futures: list[Future[None]] = []
        bytes_futures: list[Future[list[int]]] = []
        with ThreadPoolExecutor(
            max_workers=MAX_BATCH_WORKER_THREADS,
            initializer=self._bind_npu_device,
        ) as executor:
            if not use_gdr_path:
                for i in range(0, len(tensor_keys), BATCH_SIZE_LIMIT):
                    batch_keys = tensor_keys[i : i + BATCH_SIZE_LIMIT]
                    batch_tensors = tensor_values[i : i + BATCH_SIZE_LIMIT]
                    tensor_futures.append(executor.submit(self._put_tensors_thread_worker, batch_keys, batch_tensors))

            for i in range(0, len(non_tensor_keys), BATCH_SIZE_LIMIT):
                batch_keys = non_tensor_keys[i : i + BATCH_SIZE_LIMIT]
                batch_values = non_tensor_values[i : i + BATCH_SIZE_LIMIT]
                bytes_futures.append(executor.submit(self._put_bytes_thread_worker, batch_keys, batch_values))

            packed_sizes: list[int] = []
            for bf in bytes_futures:
                packed_sizes.extend(bf.result())

            for tf in tensor_futures:
                tf.result()

        # Walk keys/values once to scatter results back to original slots.
        sizes_iter = iter(packed_sizes)
        custom_backend_meta: list[dict | None] = [
            gdr_meta.get(key) if isinstance(value, torch.Tensor) else {"packed_size": next(sizes_iter)}
            for key, value in zip(keys, values, strict=True)
        ]

        return custom_backend_meta

    def _put_tensors_gdr(self, batch_keys: list[str], batch_tensors: list[Tensor]) -> list[dict | None]:
        """GDR tensor PUT path using the persistent pre-registered staging buffer.

        split_by_bytes() groups tensors so each group's aligned total fits within the
        staging buffer. Oversized tensors (nbytes > buffer_size) get a singleton group
        and are stored as :c{i} sub-keys. Normal groups are packed and upserted together.

        Returns per-key meta: None for normal tensors, {"n_chunks": n} for oversized
        tensors that were split into :c{i} sub-keys. clear() uses this to expand keys.
        """
        assert self._gdr_staging is not None
        self._gdr_staging.lazy_init(self._store)
        staging = self._gdr_staging
        buffer_size = staging.size

        # Tensors may be on CPU or CUDA; make contiguous outside the lock.
        contiguous_tensors = [t.contiguous() for t in batch_tensors]
        nbytes = [t.nbytes for t in contiguous_tensors]
        groups = split_by_bytes(nbytes, buffer_size)

        meta: list[dict | None] = [None] * len(batch_keys)

        with staging.acquire():
            # Ensure all pending GPU work in this process is done before the staging stream reads.
            torch.cuda.synchronize()
            for idxs in groups:
                g_keys = [batch_keys[i] for i in idxs]
                g_tensors = [contiguous_tensors[i] for i in idxs]

                if len(idxs) == 1 and g_tensors[0].nbytes > buffer_size:
                    # Oversized tensor: split into :c{i} sub-keys.
                    tensor = g_tensors[0]
                    key = g_keys[0]
                    sub_keys = chunk_subkeys(key, tensor.nbytes, buffer_size)
                    memcpy_chunk = staging.memcpy_d2d_async if tensor.is_cuda else staging.memcpy_h2d_async
                    for i, sub_key in enumerate(sub_keys):
                        chunk_size = min(buffer_size, tensor.nbytes - i * buffer_size)
                        memcpy_chunk(staging.ptr, tensor.data_ptr() + i * buffer_size, chunk_size)
                        staging.synchronize()
                        self._batch_upsert_with_retry([sub_key], [staging.ptr], [chunk_size])
                    meta[idxs[0]] = {"n_chunks": len(sub_keys)}
                else:
                    # Normal group: aligned total fits in buffer; pack and upsert together.
                    sub_ptrs, sizes = staging.pack(g_tensors)
                    self._batch_upsert_with_retry(g_keys, sub_ptrs, sizes)

        return meta

    def _put_tensors_thread_worker(self, batch_keys: list[str], batch_tensors: list[Tensor]) -> None:
        """Pool only CPU-backed batches so NPU tensors can be registered directly."""

        batch_ptrs, batch_sizes, batch_tensors, all_cpu = self._preprocess_tensors_for_put(batch_tensors)
        if (
            self.use_put_buffer_pool
            and self._buffer_pool is not None
            and all_cpu
            and len(set(batch_keys)) == len(batch_keys)
        ):
            fallback: list[int] = []
            for group in split_by_bytes(batch_sizes, self._pool_share_bytes):
                fallback += self._write_via_buffer_pool(group, batch_keys, batch_sizes, batch_tensors)
            if not fallback:
                return
            batch_keys = [batch_keys[i] for i in fallback]
            batch_ptrs = [batch_ptrs[i] for i in fallback]
            batch_sizes = [batch_sizes[i] for i in fallback]

        self._write_from_registered_tensors(batch_keys, batch_ptrs, batch_sizes)

    def _write_from_registered_tensors(self, keys: list[str], ptrs: list[int], nbytes: list[int]) -> None:
        """Register the send regions for one transfer, upsert from them, then unregister."""
        region_ptrs, region_sizes = merge_contiguous_memory(ptrs, nbytes)
        self._register_all_buffers(region_ptrs, region_sizes)
        try:
            self._batch_upsert_with_retry(keys, ptrs, nbytes)
        finally:
            self._unregister_all_buffers(region_ptrs)

    def _write_via_buffer_pool(
        self,
        group: list[int],
        batch_keys: list[str],
        batch_nbytes: list[int],
        batch_tensors: list[Tensor],
    ) -> list[int]:
        """Copy one group into a pooled buffer and upsert it from there.

        Returns the group unwritten when the pool cannot serve it, so the caller can register
        those tensors in one batch. As on the read path, a group larger than one worker's share
        is never leased.
        """
        nbytes = [batch_nbytes[i] for i in group]
        offsets, total = _aligned_offsets(nbytes)
        lease = self._acquire_buffer(total) if total <= self._pool_share_bytes else None
        if lease is None:
            return group

        with _leased_buffer(lease, "send"):
            _copy_tensors_into_buffer(lease, [batch_tensors[i] for i in group], offsets)
            keys = [batch_keys[i] for i in group]
            self._batch_upsert_with_retry(keys, [lease.ptr + off for off in offsets], nbytes)
        return []

    def _write_bytes_via_buffer_pool(
        self,
        group: list[int],
        batch_keys: list[str],
        batch_sizes: list[int],
        batch_items: list[list[serial_utils.bytestr]],
    ) -> list[int]:
        """Pack one group directly into a pooled buffer and upsert it from there.

        Returns the group unwritten when the pool cannot serve it, so the caller can register
        those keys in one batch. As on the tensor paths, a group larger than one worker's
        share is never leased.
        """
        sizes = [batch_sizes[i] for i in group]
        offsets, total = _aligned_offsets(sizes)
        lease = self._acquire_buffer(total) if total <= self._pool_share_bytes else None
        if lease is None:
            return group

        with _leased_buffer(lease, "send"):
            with memoryview(lease.buffer) as region:
                for off, size, i in zip(offsets, sizes, group, strict=True):
                    with region[off : off + size] as view:
                        serial_utils.pack_into(view, batch_items[i])
            _release_encoded_items(batch_items[i] for i in group)
            keys = [batch_keys[i] for i in group]
            self._batch_upsert_with_retry(keys, [lease.ptr + off for off in offsets], sizes)
        return []

    def _put_bytes_registered(
        self,
        keys: list[str],
        sizes: list[int],
        batch_items: list[list[serial_utils.bytestr]],
    ) -> None:
        # All uint8 views share one allocation so the fallback registers a single region.
        buffers, batch_ptrs, _, _ = allocate_empty_tensors([torch.uint8] * len(sizes), [(size,) for size in sizes])
        try:
            for buf, items in zip(buffers, batch_items, strict=True):
                with buf.numpy().data as view:
                    serial_utils.pack_into(view, items)
        finally:
            _release_encoded_items(batch_items)
        self._write_from_registered_tensors(keys, batch_ptrs, sizes)

    def _put_bytes_thread_worker(self, batch_keys: list[str], batch_values: list[Any]) -> list[int]:
        """Pack non-tensors into pooled buffers when possible; register the rest in one batch."""
        if not batch_values:
            return []

        batch_items: list[list[serial_utils.bytestr]] = []
        try:
            for value in batch_values:
                batch_items.append(serial_utils.encode(value))
            batch_sizes = [serial_utils.calc_packed_size(items) for items in batch_items]

            if self.use_put_buffer_pool and self._buffer_pool is not None and len(set(batch_keys)) == len(batch_keys):
                fallback: list[int] = []
                for group in split_by_bytes(batch_sizes, self._pool_share_bytes):
                    fallback += self._write_bytes_via_buffer_pool(group, batch_keys, batch_sizes, batch_items)
                if not fallback:
                    return batch_sizes
                self._put_bytes_registered(
                    [batch_keys[i] for i in fallback],
                    [batch_sizes[i] for i in fallback],
                    [batch_items[i] for i in fallback],
                )
                return batch_sizes

            self._put_bytes_registered(batch_keys, batch_sizes, batch_items)
            return batch_sizes
        finally:
            _release_encoded_items(batch_items)

    def get(
        self,
        keys: list[str],
        shapes: list[Any] | None = None,
        dtypes: list[Any] | None = None,
        custom_backend_meta: list[dict | None] | None = None,
    ) -> list[Any]:
        """Get multiple key-value pairs from MooncakeStore.

        Args:
            keys: Keys to fetch.
            shapes: Expected tensor shapes (use [] for scalars).
            dtypes: Expected dtypes; use None for non-tensor data.
            custom_backend_meta: Per-key dicts; non-tensor entries must carry
                ``{"packed_size": int}`` so the receive buffer can be sized.

        Returns:
            Retrieved values in the same order as input keys.
        """

        if shapes is None or dtypes is None:
            raise ValueError("MooncakeStoreClient needs shapes and dtypes for zero-copy transfer.")
        if not (len(keys) == len(shapes) == len(dtypes)):
            raise ValueError("Lengths of keys, shapes, dtypes must match")

        use_gdr_path = self.use_gdr and self._gdr_staging is not None

        tensor_indices = [i for i, dtype in enumerate(dtypes) if dtype is not None]
        non_tensor_indices = [i for i, dtype in enumerate(dtypes) if dtype is None]

        if (tensor_indices and use_gdr_path) or non_tensor_indices:
            if custom_backend_meta is None or len(custom_backend_meta) != len(keys):
                raise ValueError(
                    "custom_backend_meta is required when GDR is enabled (for n_chunks) "
                    "or when any dtype is None (for packed_size)."
                )

        packed_sizes = []
        if non_tensor_indices:
            assert custom_backend_meta is not None
            for i in non_tensor_indices:
                meta = custom_backend_meta[i]
                assert meta is not None
                packed_sizes.append(meta["packed_size"])

        results = [None] * len(keys)
        if tensor_indices and use_gdr_path:
            assert custom_backend_meta is not None
            retrieved, indexes = self._get_tensors_gdr(
                [keys[i] for i in tensor_indices],
                [shapes[i] for i in tensor_indices],
                [dtypes[i] for i in tensor_indices],
                tensor_indices,
                [custom_backend_meta[i] for i in tensor_indices],
            )
            for idx, value in zip(indexes, retrieved, strict=True):
                results[idx] = value

        futures = []
        with ThreadPoolExecutor(
            max_workers=MAX_BATCH_WORKER_THREADS,
            initializer=self._bind_npu_device,
        ) as executor:
            if not use_gdr_path:
                for start in range(0, len(tensor_indices), BATCH_SIZE_LIMIT):
                    indexes = tensor_indices[start : start + BATCH_SIZE_LIMIT]
                    futures.append(
                        executor.submit(
                            self._get_tensors_thread_worker,
                            [keys[i] for i in indexes],
                            [shapes[i] for i in indexes],
                            [dtypes[i] for i in indexes],
                            indexes,
                        )
                    )
            for start in range(0, len(non_tensor_indices), BATCH_SIZE_LIMIT):
                indexes = non_tensor_indices[start : start + BATCH_SIZE_LIMIT]
                futures.append(
                    executor.submit(
                        self._get_bytes_thread_worker,
                        [keys[i] for i in indexes],
                        packed_sizes[start : start + BATCH_SIZE_LIMIT],
                        indexes,
                    )
                )

            for future in as_completed(futures):
                retrieved_values, indexes = future.result()
                for idx, value in zip(indexes, retrieved_values, strict=True):
                    results[idx] = value

        return results

    def _get_tensors_thread_worker(
        self, batch_keys: list[str], batch_shapes: list[tuple], batch_dtypes: list[torch.dtype], indexes: list[int]
    ) -> tuple[list[Tensor], list[int]]:
        """Read a batch into caller-owned CPU tensors, leasing from BufferPool when available.

        Also reused by ``_get_bytes_thread_worker`` over 1-D ``uint8`` buffers before decoding,
        so returned tensors must stay CPU-resident and independent of pooled memory.
        """
        batch_nbytes = get_nbytes(batch_dtypes, batch_shapes)
        batch_buffer_tensors, batch_buffer_ptrs, _, _ = allocate_empty_tensors(batch_dtypes, batch_shapes)

        if self._buffer_pool is None:
            self._read_into_registered_tensors(batch_keys, batch_buffer_ptrs, batch_nbytes)
            return batch_buffer_tensors, indexes

        # Read what the pool can serve; register the rest in one pass after the loop, so
        # oversized tensors and pool exhaustion keep the pre-pool cost (one register + one
        # transfer) instead of paying it per group.
        fallback: list[int] = []
        for group in split_by_bytes(batch_nbytes, self._pool_share_bytes):
            fallback += self._read_via_buffer_pool(group, batch_keys, batch_nbytes, batch_buffer_tensors)
        if fallback:
            self._read_into_registered_tensors(
                [batch_keys[i] for i in fallback],
                [batch_buffer_ptrs[i] for i in fallback],
                [batch_nbytes[i] for i in fallback],
            )

        return batch_buffer_tensors, indexes

    def _read_into_registered_tensors(self, keys: list[str], ptrs: list[int], nbytes: list[int]) -> None:
        """Register the receive regions for one transfer, read into them, then unregister."""
        region_ptrs, region_sizes = merge_contiguous_memory(ptrs, nbytes)
        self._register_all_buffers(region_ptrs, region_sizes)
        try:
            self._batch_get_into_with_retry(keys, ptrs, nbytes)
        finally:
            self._unregister_all_buffers(region_ptrs)

    def _read_via_buffer_pool(
        self,
        group: list[int],
        batch_keys: list[str],
        batch_nbytes: list[int],
        batch_tensors: list[Tensor],
    ) -> list[int]:
        """Read one group into a pooled buffer and copy into the caller's tensors.

        Returns the group unread when the pool cannot serve it, so the caller can register
        those keys in one batch. A group larger than one worker's share is never leased:
        that headroom belongs to the other workers and to mooncake's own staging.
        """
        nbytes = [batch_nbytes[i] for i in group]
        offsets, total = _aligned_offsets(nbytes)
        lease = self._acquire_buffer(total) if total <= self._pool_share_bytes else None
        if lease is None:
            return group

        keys = [batch_keys[i] for i in group]
        with _leased_buffer(lease, "receive"):
            self._batch_get_into_with_retry(keys, [lease.ptr + off for off in offsets], nbytes)
            _copy_buffer_into_tensors(lease, [batch_tensors[i] for i in group], offsets)
        return []

    def _acquire_buffer(self, nbytes: int):
        """Lease ``nbytes`` of pre-registered memory, or None when the pool cannot serve it.

        Never block: a busy pool means registering a transfer buffer beats waiting. mooncake
        reports both the per-worker cap and an over-capacity request as an exception.
        """
        assert self._buffer_pool is not None
        try:
            return self._buffer_pool.acquire(nbytes, block=False)
        except Exception as e:
            logger.debug(f"Leasing {nbytes} B of pre-registered memory failed ({e}); registering own buffer.")
            if not self._pool_fallback_warned:
                self._pool_fallback_warned = True
                logger.warning(
                    f"Falling back to registering transfer buffers per call ({e}). Raise local_buffer_size "
                    "or lower read and put concurrency to stay on the pre-registered fast path."
                )
            return None

    def _get_tensors_gdr(
        self,
        batch_keys: list[str],
        batch_shapes: list[tuple],
        batch_dtypes: list[torch.dtype],
        indexes: list[int],
        batch_meta: list[dict | None],
    ) -> tuple[list[Tensor], list[int]]:
        """GDR tensor GET path using the persistent pre-registered staging buffer.

        split_by_bytes() groups tensors so each group's aligned total fits within the
        staging buffer. Oversized singleton groups reassemble from :c{i} sub-keys.
        Normal groups use a single batch_get_into + unpack.

        NOTE: An alternative design is to skip the staging buffer entirely: for each group,
        cudaMalloc a fresh buffer, register it, RDMA GET directly into it, unregister it,
        then slice into tensors via torch.from_blob (eliminating the D2D copy and the staging
        buffer lock). However, all tensors in a group would share one underlying buffer via
        PyTorch's storage refcount — the buffer is freed only when the last tensor in the
        group is GC'd. A single long-lived tensor silently keeps the entire batch allocation
        alive, which is a hard-to-debug memory leak. We keep the D2D copy for now to give
        each returned tensor an independent PyTorch-managed lifetime.
        """
        assert self._gdr_staging is not None
        self._gdr_staging.lazy_init(self._store)
        staging = self._gdr_staging
        device = torch.device("cuda", torch.cuda.current_device())
        buffer_size = staging.size
        batch_nbytes = get_nbytes(batch_dtypes, batch_shapes)

        # Grouping happens outside the lock.
        groups = split_by_bytes(batch_nbytes, buffer_size)

        tensors: list[torch.Tensor] = [None] * len(batch_keys)  # type: ignore[list-item]

        with staging.acquire():
            for idxs in groups:
                g_keys = [batch_keys[i] for i in idxs]
                g_nbytes = [batch_nbytes[i] for i in idxs]
                g_dtypes = [batch_dtypes[i] for i in idxs]
                g_shapes = [batch_shapes[i] for i in idxs]

                if len(idxs) == 1 and g_nbytes[0] > buffer_size:
                    # Oversized tensor: reassemble from :c{i} sub-keys.
                    key = g_keys[0]
                    total = g_nbytes[0]
                    meta_entry = batch_meta[idxs[0]]
                    assert meta_entry is not None
                    n_chunks = meta_entry["n_chunks"]
                    sub_keys = [f"{key}:c{i}" for i in range(n_chunks)]
                    final_tensor = torch.empty(tuple(g_shapes[0]), dtype=g_dtypes[0], device=device)
                    for i, sub_key in enumerate(sub_keys):
                        chunk_size = min(buffer_size, total - i * buffer_size)
                        self._batch_get_into_with_retry([sub_key], [staging.ptr], [chunk_size])
                        staging.memcpy_d2d_async(final_tensor.data_ptr() + i * buffer_size, staging.ptr, chunk_size)
                        staging.synchronize()
                    tensors[idxs[0]] = final_tensor
                else:
                    # Normal group: aligned total fits; batch_get_into then unpack.
                    offsets, _ = _aligned_offsets(g_nbytes)
                    sub_ptrs = [staging.ptr + off for off in offsets]
                    self._batch_get_into_with_retry(g_keys, sub_ptrs, g_nbytes)
                    unpacked = staging.unpack(sub_ptrs, g_nbytes, g_dtypes, g_shapes, device)
                    for pos, t in zip(idxs, unpacked, strict=True):
                        tensors[pos] = t

        return tensors, indexes

    def _get_bytes_thread_worker(
        self, batch_keys: list[str], batch_packed_sizes: list[int], indexes: list[int]
    ) -> tuple[list[Any], list[int]]:
        # Reuse the tensor read path over 1-D uint8 buffers so RDMA reads lease from
        # BufferPool and copy into caller-owned storage before batch_decode_from creates
        # zero-copy views (tensors/ndarrays inside decoded values outlive the lease).
        batch_shapes = [(sz,) for sz in batch_packed_sizes]
        batch_dtypes = [torch.uint8] * len(batch_keys)
        batch_buffer_tensors, _ = self._get_tensors_thread_worker(batch_keys, batch_shapes, batch_dtypes, indexes)
        return serial_utils.batch_decode_from(batch_buffer_tensors), indexes

    def clear(self, keys: list[str], custom_backend_meta: list[Any] | None = None) -> None:
        """Deletes multiple keys from MooncakeStore.

        Args:
            keys (List[str]): List of keys to remove.
            custom_backend_meta (List[Any], optional): ...
        """
        if self._gdr_staging is not None and custom_backend_meta is not None:
            actual_keys: list[str] = []
            for key, meta in zip(keys, custom_backend_meta, strict=True):
                if isinstance(meta, dict) and "n_chunks" in meta:
                    actual_keys.extend(f"{key}:c{i}" for i in range(meta["n_chunks"]))
                else:
                    actual_keys.append(key)
        else:
            if self._gdr_staging is not None:
                logger.warning(
                    "GDR is enabled but custom_backend_meta is None; chunked sub-keys (if any) will not be removed."
                )
            actual_keys = keys

        ret_codes = self._store.batch_remove(actual_keys, force=True)
        for i, ret in enumerate(ret_codes):
            if not (ret == 0 or ret == -704):
                logger.error(f"remove failed for key `{actual_keys[i]}` with error code: {ret}")

    def close(self, *, unmount: bool = True) -> None:
        """Release transfer buffers and optionally unmount the store.

        Callers must have finished their reads and puts first: the pool refuses to close while a
        buffer is still leased, and the store owns the memory those buffers point into.
        Managers keep the segment mounted because it may hold other clients' data.
        """
        if self._buffer_pool is not None:
            self._buffer_pool.close()
            self._buffer_pool = None
        if self._gdr_staging is not None:
            self._gdr_staging.close(self._store)
            self._gdr_staging = None
        if unmount and self._store:
            self._store.close()
            self._store = None

    def _batch_upsert_with_retry(self, batch_keys: list[str], batch_ptrs: list[int], batch_sizes: list[int]) -> None:
        """Run ``batch_upsert_from`` with per-key retry; raise on permanent failure.

        Caller owns the memory regions (register/unregister and lifetime of the
        backing tensors/buffers).
        """
        self._transfer_with_retry(batch_keys, batch_ptrs, batch_sizes, write=True)

    def _batch_get_into_with_retry(
        self, batch_keys: list[str], batch_buffer_ptrs: list[int], batch_nbytes: list[int]
    ) -> None:
        """Read with per-key retry, reusing the caller's registered receive buffers."""
        self._transfer_with_retry(batch_keys, batch_buffer_ptrs, batch_nbytes, write=False)

    def _transfer_with_retry(self, keys: list[str], ptrs: list[int], sizes: list[int], *, write: bool) -> None:
        """Retry only failed positions without changing their registered buffers."""
        operation = self._store.batch_upsert_from if write else self._store.batch_get_into
        name = "batch_upsert_from" if write else "batch_get_into"
        kwargs = {"config": self.replica_config} if write else {}
        pending = list(range(len(keys)))
        current_keys = keys
        for attempt in range(MAX_RETRIES + 1):
            results = operation(
                current_keys,
                ptrs if attempt == 0 else [ptrs[i] for i in pending],
                sizes if attempt == 0 else [sizes[i] for i in pending],
                **kwargs,
            )
            if attempt == 0 and len(results) != len(keys):
                raise RuntimeError(f"{name} returned {len(results)} results, expected {len(keys)}")
            failed = [(pending[i], code) for i, code in enumerate(results) if (code != 0 if write else code < 0)]
            if not failed:
                if attempt:
                    logger.info(f"{name} succeeded after retransmission.")
                return
            pending = [i for i, _ in failed]
            current_keys = [keys[i] for i in pending]
            codes = [code for _, code in failed]
            if attempt == 0:
                logger.error(
                    f"{name} failed for keys {current_keys} with error codes {codes}. "
                    f"Retrying up to {MAX_RETRIES} times..."
                )
            else:
                logger.error(
                    f"{name} retry {attempt}/{MAX_RETRIES} failed for {len(current_keys)} keys "
                    f"with error codes {codes}."
                )
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY_SECONDS)
        raise RuntimeError(
            f"{name} failed for keys {current_keys} with error codes {codes} after retrying {MAX_RETRIES} times."
        )

    @staticmethod
    def _preprocess_tensors_for_put(values: list[Tensor]) -> tuple[list[int], list[int], list[Tensor], bool]:
        ptr_list: list[int] = []
        size_list: list[int] = []
        tensor_list: list[Tensor] = []  # hold reference for the contiguous tensor
        all_cpu = True
        for t in values:
            if t.device.type == "cuda":
                t = t.cpu()
            elif t.device.type != "cpu":
                all_cpu = False
            t = t.contiguous()
            tensor_list.append(t)
            ptr_list.append(t.data_ptr())
            size_list.append(t.nbytes)
        return ptr_list, size_list, tensor_list, all_cpu

    def _register_all_buffers(self, ptrs, sizes):
        for ptr, size in zip(ptrs, sizes, strict=True):
            self._store.register_buffer(ptr, size)

    def _unregister_all_buffers(self, ptrs):
        for ptr in ptrs:
            self._store.unregister_buffer(ptr)
