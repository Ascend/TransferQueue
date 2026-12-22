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

"""Pooled receive and send buffers on the MooncakeStore read and put paths.

The store and the buffer pool are faked, so these tests need neither mooncake nor RDMA.
The fake pool keeps the upstream properties this path depends on: buffers are carved out
of one fixed arena and reused, exhaustion raises, a buffer cannot be returned while an
exported view of it is alive, and the pool cannot close while a buffer is out on loan.
"""

import asyncio
import ctypes
import logging
import threading
import weakref

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from transfer_queue.metadata import BatchMeta
from transfer_queue.storage.clients import mooncake_client as mcc
from transfer_queue.storage.managers.mooncake_manager import MooncakeStorageManager

LOGGER_NAME = "transfer_queue.storage.clients.mooncake_client"
ALIGN = 256

DTYPES = [torch.float32, torch.int64, torch.float32, torch.int16]
SHAPES = [(4, 3), (5,), (), (2, 8)]
KEYS = ["k0", "k1", "k2", "k3"]


def expected_tensors():
    """Deterministic payloads, one per key in KEYS."""
    out = []
    for seed, (dtype, shape) in enumerate(zip(DTYPES, SHAPES, strict=True)):
        numel = torch.empty(shape).numel()
        values = torch.arange(seed * 100, seed * 100 + numel)
        out.append(values.to(dtype).reshape(shape))
    return out


class FakeStore:
    """Writes the stored payload into whatever pointer batch_get_into is given."""

    def __init__(self):
        self.objects = {
            key: bytes(t.contiguous().numpy().tobytes()) for key, t in zip(KEYS, expected_tensors(), strict=True)
        }
        self.registered: list[tuple[int, int]] = []
        self.unregistered: list[int] = []
        self.closed = False
        self.transfer_error: Exception | None = None
        self.on_transfer = None
        self.put_calls: list[tuple[list[str], list[int], list[int]]] = []
        self.get_calls: list[list[str]] = []

    def setup(self, *args):
        return 0

    def register_buffer(self, ptr, size):
        self.registered.append((ptr, size))
        return 0

    def unregister_buffer(self, ptr):
        self.unregistered.append(ptr)
        return 0

    def batch_get_into(self, keys, ptrs, sizes):
        self.get_calls.append(list(keys))
        if self.transfer_error is not None:
            raise self.transfer_error
        if self.on_transfer is not None:
            self.on_transfer()
        for key, ptr, size in zip(keys, ptrs, sizes, strict=True):
            ctypes.memmove(ptr, self.objects[key], size)
        return list(sizes)

    def batch_upsert_from(self, keys, ptrs, sizes, config):
        self.put_calls.append((list(keys), list(ptrs), list(sizes)))
        if self.transfer_error is not None:
            raise self.transfer_error
        if self.on_transfer is not None:
            self.on_transfer()
        for key, ptr, size in zip(keys, ptrs, sizes, strict=True):
            self.objects[key] = ctypes.string_at(ptr, size)
        return [0] * len(keys)

    def close(self):
        self.closed = True


class FakeBuffer:
    """One region carved out of the pool's arena."""

    def __init__(self, pool, offset, nbytes):
        self._pool = pool
        self._offset = offset
        self.nbytes = nbytes
        self.ptr = pool.arena.data_ptr() + offset
        self._views: list[weakref.ref] = []
        self.returned = False

    @property
    def buffer(self):
        # Mooncake hands out a fresh view per access and counts it as an export.
        view = self._pool.arena_bytes[self._offset : self._offset + max(self.nbytes, 1)]
        self._views.append(weakref.ref(view))
        return view

    def has_live_views(self):
        return any(ref() is not None for ref in self._views)

    def release(self):
        if self.has_live_views():
            raise RuntimeError("cannot release buffer while exported views exist")
        self._pool._give_back(self._offset)
        self.returned = True


class FakePool:
    """Sub-allocates one arena, the way mooncake carves up its registered local buffer."""

    def __init__(self, capacity, max_regions=None):
        self.capacity = capacity
        self.max_regions = max_regions
        self.arena = torch.empty(max(capacity, 1), dtype=torch.uint8)
        self.arena_bytes = self.arena.numpy()
        self.acquired: list[int] = []
        self.offsets: list[int] = []
        self.returned = 0
        self.active: dict[int, int] = {}
        self.peak_bytes = 0
        self.peak_regions = 0
        self.closed = False
        self._lock = threading.Lock()

    def acquire(self, nbytes, block=True):
        with self._lock:
            if self.closed:
                raise RuntimeError("buffer pool is closed")
            size = max(nbytes, 1)
            if size > self.capacity:
                raise RuntimeError("requested buffer size exceeds pool capacity")
            if self.max_regions is not None and len(self.active) >= self.max_regions:
                raise RuntimeError("buffer pool is exhausted")
            offset = self._first_fit(size)
            if offset is None:
                raise RuntimeError("buffer pool is exhausted")
            self.active[offset] = size
            self.acquired.append(nbytes)
            self.offsets.append(offset)
            self.peak_bytes = max(self.peak_bytes, sum(self.active.values()))
            self.peak_regions = max(self.peak_regions, len(self.active))
            return FakeBuffer(self, offset, nbytes)

    def _first_fit(self, size):
        cursor = 0
        for offset in sorted(self.active):
            if offset - cursor >= size:
                return cursor
            cursor = -(-(offset + self.active[offset]) // ALIGN) * ALIGN
        return cursor if self.capacity - cursor >= size else None

    def _give_back(self, offset):
        with self._lock:
            del self.active[offset]
            self.returned += 1

    def close(self):
        with self._lock:
            if self.active:
                raise RuntimeError("cannot close buffer pool with active leases")
            self.closed = True


class PoolFactory:
    """Stands in for mooncake.store.BufferPool, recording how the client configured it."""

    def __init__(self, capacity=None):
        self._capacity = capacity
        self.kwargs: dict | None = None
        self.pool: FakePool | None = None

    def __call__(self, store, max_bytes=0, max_regions=None):
        self.kwargs = {"max_bytes": max_bytes, "max_regions": max_regions}
        self.pool = FakePool(max_bytes if self._capacity is None else self._capacity, max_regions)
        return self.pool


@pytest.fixture
def store(monkeypatch):
    fake = FakeStore()
    monkeypatch.setattr(mcc, "MOONCAKE_STORE_IMPORTED", True)
    # raising=False: these symbols are absent unless mooncake is installed.
    monkeypatch.setattr(mcc, "MooncakeDistributedStore", lambda: fake, raising=False)
    monkeypatch.setattr(mcc, "ReplicateConfig", type("ReplicateConfig", (), {}), raising=False)
    return fake


def make_client(local_buffer_size=1 << 30, **extra):
    config = {
        "local_hostname": "127.0.0.1",
        "metadata_server": "127.0.0.1:8080",
        "master_server_address": "127.0.0.1:8081",
        "local_buffer_size": local_buffer_size,
        # The pool only runs on RDMA; default to it so the pooled-path tests exercise it.
        "protocol": "rdma",
    }
    config.update(extra)
    return mcc.MooncakeStoreClient(config)


def install_pool(monkeypatch, capacity=None):
    """Make the client believe mooncake provides a buffer pool, and hand it a fake one."""
    factory = PoolFactory(capacity)
    monkeypatch.setattr(mcc, "MOONCAKE_BUFFER_POOL_IMPORTED", True)
    monkeypatch.setattr(mcc, "BufferPool", factory, raising=False)
    return factory


def make_client_and_pool(monkeypatch, local_buffer_size=1 << 30, capacity=None, **extra):
    factory = install_pool(monkeypatch, capacity)
    client = make_client(local_buffer_size, **extra)
    return client, factory.pool


def read(client, keys, shapes, dtypes):
    tensors, indexes = client._get_tensors_thread_worker(keys, shapes, dtypes, list(range(len(keys))))
    assert indexes == list(range(len(keys)))
    return tensors


def read_all(client):
    return read(client, KEYS, SHAPES, DTYPES)


def assert_payloads(tensors):
    for got, want in zip(tensors, expected_tensors(), strict=True):
        assert got.dtype == want.dtype
        assert got.shape == want.shape
        assert torch.equal(got, want)


def test_reads_land_in_pooled_buffer(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch)

    tensors = read_all(client)

    # Mixed dtypes and a scalar all round-trip through the staged copy-out.
    assert_payloads(tensors)
    # The whole point: no registration on the data path, and no buffer left on loan.
    assert store.registered == []
    assert len(pool.acquired) == 1 and pool.returned == 1 and pool.active == {}


@pytest.mark.parametrize("capacity", [None, 1], ids=["pooled", "pool_miss"])
@pytest.mark.parametrize("with_grid", [False, True], ids=["all_packed", "mixed"])
def test_get_reads_into_final_fields(store, monkeypatch, capacity, with_grid):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096, capacity=capacity)
    monkeypatch.setattr(mcc.StorageClientFactory, "create", lambda *_: client)
    monkeypatch.setattr(MooncakeStorageManager, "_connect_to_controller", lambda self: None)
    get = client.get
    received_rows = {}

    def record_rows(*args, **kwargs):
        keys = kwargs["keys"] if "keys" in kwargs else args[0]
        values = get(*args, **kwargs)
        received_rows.update(zip(keys, values, strict=True))
        return values

    monkeypatch.setattr(client, "get", record_rows)
    data = TensorDict(
        {
            "matrix": torch.arange(24).reshape(2, 3, 4),
            "score": torch.tensor([0.5, 1.5]),
            "scalar": torch.nested.nested_tensor([torch.tensor(7), torch.tensor(9)], layout=torch.strided),
            "tokens": torch.nested.nested_tensor([[1, 2], [3]], layout=torch.jagged),
        },
        batch_size=2,
    )
    if with_grid:
        data["grid"] = torch.nested.nested_tensor([torch.arange(4).view(2, 2), torch.arange(3).view(1, 3)])

    metadata = BatchMeta(global_indexes=[5, 2], partition_ids=["p", "p"]).add_fields(data)
    for name, column in data.items():
        for index, row in zip(metadata.global_indexes, column.unbind(), strict=True):
            store.objects[f"{index}@{name}"] = row.numpy().tobytes()

    manager = MooncakeStorageManager(None, {})
    try:
        result = asyncio.run(manager.get_data(metadata))
    finally:
        manager.close()

    assert result["matrix"].offsets().tolist() == [0, 3, 6]
    # PUT records dense 1-D columns as length-one rows, while nested scalars keep shape ().
    assert result["score"].offsets().tolist() == [0, 1, 2]
    assert not result["scalar"].is_nested
    assert result["tokens"].offsets().tolist() == [0, 2, 3]
    for name, column in data.items():
        expected = column.unsqueeze(-1) if name == "score" else column
        for index, got, want in zip(metadata.global_indexes, result[name].unbind(), expected.unbind(), strict=True):
            assert torch.equal(got, want)
            # Only grid needs the regular packer because its trailing dimension varies.
            if name != "grid":
                assert got.data_ptr() == received_rows[f"{index}@{name}"].data_ptr()
    assert bool(store.registered) == (capacity == 1)
    assert pool.closed and len(pool.acquired) == pool.returned


def test_pool_budget_is_capped_by_the_registered_local_buffer(store, monkeypatch):
    factory = install_pool(monkeypatch)
    client = make_client(local_buffer_size=1 << 20)

    # max_bytes=0 would let mooncake register fresh memory per lease once the local
    # buffer is full, which is exactly the cost this path removes.
    assert factory.kwargs == {"max_bytes": 1 << 20, "max_regions": mcc.MAX_BATCH_WORKER_THREADS}
    # Half of an equal per-thread share, leaving the store room for its own staging.
    assert client._pool_share_bytes == (1 << 20) // (2 * mcc.MAX_BATCH_WORKER_THREADS)


def test_pool_is_disabled_on_tcp(store, monkeypatch):
    # TCP has no registration cost to save, so the pool would only add the copy-out.
    install_pool(monkeypatch)
    client = make_client(protocol="tcp")

    assert client._buffer_pool is None
    tensors = read_all(client)

    assert_payloads(tensors)
    assert store.registered and len(store.unregistered) == len(store.registered)


def test_batch_larger_than_share_is_read_in_rounds(store, monkeypatch):
    # Small local buffer: each thread's share holds only part of the batch.
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=512)

    tensors = read_all(client)

    assert_payloads(tensors)
    assert len(pool.acquired) > 1
    assert all(nbytes <= client._pool_share_bytes for nbytes in pool.acquired)
    assert pool.returned == len(pool.acquired)
    assert store.registered == []


def test_tensor_larger_than_share_registers_its_own_buffer(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096)
    keys, shapes, dtypes = ["big", "small"], [(256,), (4,)], [torch.float32, torch.float32]
    payloads = [torch.arange(256, dtype=torch.float32), torch.arange(4, dtype=torch.float32)]
    store.objects = {k: bytes(t.numpy().tobytes()) for k, t in zip(keys, payloads, strict=True)}

    tensors = read(client, keys, shapes, dtypes)

    for got, want in zip(tensors, payloads, strict=True):
        assert torch.equal(got, want)
    # The oversized tensor must not lease the headroom the other readers need; the
    # small one still takes the pooled path.
    assert pool.acquired and all(nbytes <= client._pool_share_bytes for nbytes in pool.acquired)
    assert store.registered and len(store.unregistered) == len(store.registered)
    assert pool.active == {}


def test_fallback_registers_everything_in_one_pass(store, monkeypatch):
    # Pool exhausted up front: every group falls back, but a single same-dtype batch must
    # register one merged region, not one per group (the pre-pool cost, not N times it).
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096)
    held = pool.acquire(pool.capacity)

    n = 8
    keys = [f"f{i}" for i in range(n)]
    payloads = [torch.arange(i, i + 32, dtype=torch.float32) for i in range(n)]
    store.objects = {k: bytes(t.numpy().tobytes()) for k, t in zip(keys, payloads, strict=True)}

    tensors = read(client, keys, [(32,)] * n, [torch.float32] * n)

    for got, want in zip(tensors, payloads, strict=True):
        assert torch.equal(got, want)
    assert len(store.registered) == 1 and len(store.unregistered) == 1
    held.release()


def test_falls_back_to_own_buffers_when_pool_is_exhausted(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096)
    # Mooncake's own staging holds the arena, so acquire() raises instead of returning None.
    held = pool.acquire(pool.capacity)

    tensors = read_all(client)

    assert_payloads(tensors)
    assert pool.acquired == [pool.capacity]
    assert store.registered and len(store.unregistered) == len(store.registered)
    held.release()


def test_exhaustion_warns_once(store, monkeypatch, caplog):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096)
    held = pool.acquire(pool.capacity)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        read_all(client)
        read_all(client)

    # Every group of every read falls back here; the hot path must not flood the log.
    fallbacks = [r for r in caplog.records if "Falling back to registering" in r.message]
    assert len(fallbacks) == 1
    held.release()


def test_registers_receive_regions_without_pool_support(store, monkeypatch):
    monkeypatch.setattr(mcc, "MOONCAKE_BUFFER_POOL_IMPORTED", False)

    tensors = read_all(make_client())

    assert_payloads(tensors)
    assert store.registered and len(store.unregistered) == len(store.registered)


def test_uniform_group_copied_in_one_strided_pass(store, monkeypatch):
    # Many identical small tensors (the fragmented-read case) take the single strided
    # copy-out path instead of a per-tensor loop; the payloads must still round-trip.
    client, pool = make_client_and_pool(monkeypatch)
    n = 8
    keys = [f"u{i}" for i in range(n)]
    payloads = [torch.arange(i, i + 16, dtype=torch.float32) for i in range(n)]
    store.objects = {k: bytes(t.numpy().tobytes()) for k, t in zip(keys, payloads, strict=True)}

    tensors = read(client, keys, [(16,)] * n, [torch.float32] * n)

    for got, want in zip(tensors, payloads, strict=True):
        assert torch.equal(got, want)
    assert pool.acquired and pool.returned == len(pool.acquired)
    assert store.registered == []


def test_returned_tensors_survive_buffer_reuse(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096)

    first = read_all(client)
    rounds = len(pool.acquired)
    second = read_all(client)

    # The second read gets the same arena offsets back, so the first read's tensors
    # prove the copy-out really handed ownership to the caller.
    assert pool.offsets[rounds:] == pool.offsets[:rounds]
    assert pool.returned == len(pool.acquired)
    assert_payloads(first)
    assert_payloads(second)


@pytest.mark.parametrize("operation", ["get", "put"])
def test_failed_transfer_returns_the_buffer_and_keeps_the_cause(store, monkeypatch, operation):
    client, pool = make_client_and_pool(monkeypatch, use_put_buffer_pool=operation == "put")
    store.transfer_error = RuntimeError("transport is down")

    with pytest.raises(RuntimeError, match="transport is down") as exc:
        if operation == "get":
            read_all(client)
        else:
            client._put_tensors_thread_worker(KEYS, expected_tensors())

    assert exc.value is store.transfer_error
    assert pool.active == {} and pool.returned == len(pool.acquired) == 1


@pytest.mark.parametrize("operation", ["get", "put"])
@pytest.mark.parametrize("coalesced", [False, True], ids=["single", "run"])
def test_failed_copy_returns_the_buffer_and_keeps_the_cause(store, monkeypatch, operation, coalesced):
    client, pool = make_client_and_pool(monkeypatch, use_put_buffer_pool=operation == "put")
    error = RuntimeError("copy failed")

    if coalesced:
        batch = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        keys, tensors = ["r0", "r1", "r2"], list(batch)
        store.objects = {k: t.numpy().tobytes() for k, t in zip(keys, tensors, strict=True)}
    else:
        keys, tensors = KEYS, expected_tensors()

    def boom(self, source, *args, **kwargs):
        # A real copy_ failure leaves no Python mock frame holding either tensor.
        # Drop both references so the mock does not keep pooled memory alive.
        del self, source
        raise error

    monkeypatch.setattr(torch.Tensor, "copy_", boom)

    with pytest.raises(RuntimeError, match="copy failed") as exc:
        if operation == "get":
            read(client, keys, [tuple(t.shape) for t in tensors], [t.dtype for t in tensors])
        else:
            client._put_tensors_thread_worker(keys, tensors)

    assert exc.value is error
    assert pool.active == {} and pool.returned == len(pool.acquired) == 1


@pytest.mark.parametrize("mixed", [False, True], ids=["get_only", "mixed"])
def test_concurrent_transfers_stay_within_the_local_buffer(store, monkeypatch, mixed):
    local_buffer_size = 8192
    workers = 8
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=local_buffer_size, use_put_buffer_pool=mixed)
    barrier = threading.Barrier(workers)
    # Hold every worker inside its transfer, so all of them need memory at the same time.
    store.on_transfer = lambda: barrier.wait(timeout=30)
    failures: list[Exception] = []

    def transfer(slot):
        try:
            if mixed and slot % 2:
                client._put_tensors_thread_worker([f"put{slot}/{key}" for key in KEYS], expected_tensors())
            else:
                assert_payloads(read_all(client))
        except Exception as e:  # reported after the join below
            failures.append(e)

    threads = [threading.Thread(target=transfer, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=35)

    assert not any(t.is_alive() for t in threads)
    assert not failures
    if mixed:
        for slot in range(1, workers, 2):
            for key, tensor in zip(KEYS, expected_tensors(), strict=True):
                assert store.objects[f"put{slot}/{key}"] == tensor.numpy().tobytes()
    # Workers past the region cap fall back instead of eating into the store's headroom.
    assert pool.peak_regions <= mcc.MAX_BATCH_WORKER_THREADS
    assert pool.peak_bytes <= local_buffer_size // 2
    assert pool.active == {} and pool.returned == len(pool.acquired)


@pytest.mark.parametrize(
    ("config", "warns"),
    [
        ({"protocol": "rdma"}, True),
        ({"protocol": "tcp"}, False),
        ({"protocol": "rdma", "use_gdr": True}, False),
    ],
)
def test_missing_pool_support_warns_only_for_cpu_rdma_reads(store, monkeypatch, caplog, config, warns):
    monkeypatch.setattr(mcc, "MOONCAKE_BUFFER_POOL_IMPORTED", False)
    # GDR staging defers cudaMalloc, so it can stand in without a CUDA device here.
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        make_client(**config)

    assert any("BufferPool is unavailable" in r.message for r in caplog.records) is warns


def test_close_returns_the_pool_before_the_store(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch)

    read_all(client)
    client.close()

    assert pool.closed and store.closed and client._buffer_pool is None


def test_close_keeps_the_store_open_while_a_buffer_is_out(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch)
    held = pool.acquire(1024)

    # The store owns the memory the buffer points into, so a refused pool close must not
    # tear it down underneath an active lease.
    with pytest.raises(RuntimeError, match="cannot close buffer pool with active leases"):
        client.close()

    assert not store.closed and client._buffer_pool is pool
    held.release()
    client.close()
    assert pool.closed and store.closed


def test_empty_tensor_reads_like_the_register_path(store, monkeypatch):
    # mooncake rejects a 0-byte put, so this is unreachable in practice; the guard only keeps
    # the pooled path from raising where the register path returns, should it ever be hit.
    keys, shapes, dtypes = ["empty", "normal"], [(0,), (4,)], [torch.float32, torch.float32]
    payloads = [torch.empty(0), torch.arange(4, dtype=torch.float32)]
    store.objects = {k: bytes(t.numpy().tobytes()) for k, t in zip(keys, payloads, strict=True)}

    monkeypatch.setattr(mcc, "MOONCAKE_BUFFER_POOL_IMPORTED", False)
    registered = read(make_client(), keys, shapes, dtypes)
    client, pool = make_client_and_pool(monkeypatch)
    pooled = read(client, keys, shapes, dtypes)

    for got, want in zip(pooled, registered, strict=True):
        assert got.shape == want.shape and torch.equal(got, want)
    assert pool.returned == len(pool.acquired)


def test_public_put_get_and_overwrite_mixed_values(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch, use_put_buffer_pool=True)
    keys = ["matrix", "metadata", "scalar", "tokens", "payload"]
    matrix = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    assert not matrix.is_contiguous()
    values = [matrix, {"step": 1, "labels": ["a", "b"]}, torch.tensor(17), torch.arange(5, dtype=torch.int16), b"v1"]
    shapes = [tuple(matrix.shape), None, (), (5,), None]
    dtypes = [torch.float32, None, torch.int64, torch.int16, None]
    pack_into = mcc.serial_utils.pack_into
    packed_ptrs = []

    def record_destination(target, items):
        packed_ptrs.append(ctypes.addressof(ctypes.c_ubyte.from_buffer(target)))
        pack_into(target, items)

    monkeypatch.setattr(mcc.serial_utils, "pack_into", record_destination)
    meta = client.put(keys, values)

    assert meta[0] is None and meta[2:4] == [None, None]
    for index in [1, 4]:
        assert meta[index] == {"packed_size": len(store.objects[keys[index]])}
    assert not store.registered
    for batch_keys, ptrs, sizes in store.put_calls:
        if "metadata" in batch_keys:
            assert set(batch_keys) == {"metadata", "payload"}
            assert ptrs == packed_ptrs
        for ptr, size in zip(ptrs, sizes, strict=True):
            assert pool.arena.data_ptr() <= ptr < ptr + size <= pool.arena.data_ptr() + pool.capacity

    registered_after_put = len(store.registered)
    first = client.get(keys, shapes, dtypes, meta)
    assert len(store.registered) == registered_after_put
    for index in [0, 2, 3]:
        assert first[index].dtype == values[index].dtype
        assert first[index].shape == values[index].shape
        assert torch.equal(first[index], values[index])
    assert first[1] == values[1] and first[4] == values[4]

    updated = [matrix + 10, {"step": 2, "labels": []}, torch.tensor(-3), values[3] + 4, b"updated"]
    meta = client.put(keys, updated)
    registered_after_second_put = len(store.registered)
    second = client.get(keys, shapes, dtypes, meta)
    assert len(store.registered) == registered_after_second_put
    for index in [0, 2, 3]:
        assert torch.equal(second[index], updated[index])
        # Reusing pooled memory must not overwrite tensors returned by an earlier read.
        assert torch.equal(first[index], values[index])
    assert second[1] == updated[1] and second[4] == updated[4]
    assert pool.active == {} and pool.returned == len(pool.acquired)


def test_non_tensor_reads_use_buffer_pool_and_preserve_zero_copy_views(store, monkeypatch):
    # Small pool forces buffer reuse across two reads; embedded tensors and ndarrays decoded
    # via batch_decode_from must reference caller-owned uint8 buffers, not the leased slab.
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096)
    keys = ["text", "embedded", "raw"]
    first_values = [
        "alpha" * 20,
        {"tensor": torch.arange(8, dtype=torch.float32), "array": np.arange(6, dtype=np.int32)},
        b"first-payload",
    ]
    second_values = [
        "omega" * 20,
        {"tensor": torch.arange(100, 108, dtype=torch.float32), "array": np.arange(50, 56, dtype=np.int32)},
        b"second-payload",
    ]

    meta1 = client.put(keys, first_values)
    store.registered.clear()
    store.unregistered.clear()
    first = client.get(keys, [None] * len(keys), [None] * len(keys), meta1)
    first_rounds = len(pool.acquired)
    assert first_rounds >= 1 and store.registered == [] and pool.active == {}

    meta2 = client.put(keys, second_values)
    store.registered.clear()
    store.unregistered.clear()
    second = client.get(keys, [None] * len(keys), [None] * len(keys), meta2)
    assert store.registered == []
    assert pool.offsets[first_rounds:] == pool.offsets[:first_rounds]
    assert pool.active == {} and pool.returned == len(pool.acquired)

    assert first[0] == first_values[0] and first[2] == first_values[2]
    assert torch.equal(first[1]["tensor"], first_values[1]["tensor"])
    assert np.array_equal(first[1]["array"], first_values[1]["array"])

    assert second[0] == second_values[0] and second[2] == second_values[2]
    assert torch.equal(second[1]["tensor"], second_values[1]["tensor"])
    assert np.array_equal(second[1]["array"], second_values[1]["array"])

    client.close()
    assert pool.closed and store.closed


def test_non_tensor_reads_split_rounds_and_register_only_oversized_or_exhausted(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096)
    keys = ["big", "s0", "s1", "s2", "s3"]
    values = ["B" * 1024, "a" * 160, "b" * 160, "c" * 160, "d" * 160]
    meta = client.put(keys, values)
    store.registered.clear()
    store.unregistered.clear()

    result = client.get(keys, [None] * len(keys), [None] * len(keys), meta)

    assert result == values
    # Small values span multiple pooled rounds; only the oversized value registers its own buffer.
    assert len(pool.acquired) >= 2
    assert all(nbytes <= client._pool_share_bytes for nbytes in pool.acquired)
    assert len(store.registered) == 1 and len(store.unregistered) == 1
    assert pool.active == {} and pool.returned == len(pool.acquired)

    # When the pool is exhausted, the whole non-tensor batch falls back in one merged registration.
    store.registered.clear()
    store.unregistered.clear()
    held = pool.acquire(pool.capacity)
    try:
        fallback_result = client.get(keys[1:], [None] * 4, [None] * 4, meta[1:])
        assert fallback_result == values[1:]
        assert len(store.registered) == 1 and len(store.unregistered) == 1
    finally:
        held.release()


@pytest.mark.parametrize("mode", ["tcp", "missing_pool"])
def test_non_tensor_reads_fall_back_without_pool(store, monkeypatch, mode):
    if mode == "missing_pool":
        monkeypatch.setattr(mcc, "MOONCAKE_BUFFER_POOL_IMPORTED", False)
        client = make_client(protocol="rdma")
    else:
        install_pool(monkeypatch)
        client = make_client(protocol="tcp")
    keys = ["k0", "k1"]
    values = [{"msg": "hello"}, b"world"]
    meta = client.put(keys, values)
    store.registered.clear()
    store.unregistered.clear()

    assert client._buffer_pool is None
    result = client.get(keys, [None, None], [None, None], meta)

    assert result == values
    assert len(store.registered) == 1 and len(store.unregistered) == 1


def test_non_tensor_failed_read_returns_buffer(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch)
    keys = ["k0", "k1"]
    meta = client.put(keys, ["hello", {"v": 1}])
    store.transfer_error = RuntimeError("transport is down")

    with pytest.raises(RuntimeError, match="transport is down") as exc:
        client.get(keys, [None, None], [None, None], meta)

    assert exc.value is store.transfer_error
    assert pool.active == {} and pool.returned == len(pool.acquired) == 1


@pytest.mark.parametrize("fallback", ["missing_pool", "tcp", "exhausted"])
def test_put_falls_back_to_registered_buffers(store, monkeypatch, fallback):
    held = None
    if fallback == "missing_pool":
        monkeypatch.setattr(mcc, "MOONCAKE_BUFFER_POOL_IMPORTED", False)
        client = make_client(use_put_buffer_pool=True)
        pool = None
    else:
        protocol = "tcp" if fallback == "tcp" else "rdma"
        client, pool = make_client_and_pool(monkeypatch, protocol=protocol, use_put_buffer_pool=True)
        if fallback == "exhausted":
            held = pool.acquire(pool.capacity)
    tensor = torch.arange(12, dtype=torch.int16).reshape(3, 4).t()
    assert not tensor.is_contiguous()
    values = [tensor, {"fallback": fallback}]

    try:
        meta = client.put(["tensor", "object"], values)

        assert store.registered and len(store.unregistered) == len(store.registered)
        assert store.objects["tensor"] == values[0].numpy().tobytes()
        assert meta == [None, {"packed_size": len(store.objects["object"])}]
        result = client.get(["tensor", "object"], [(4, 3), None], [torch.int16, None], meta)
        assert torch.equal(result[0], tensor) and result[1] == values[1]
        if pool is not None:
            assert pool.acquired == [pool.capacity]
    finally:
        if held is not None:
            held.release()


def test_put_splits_groups_and_registers_only_oversized_values(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096, use_put_buffer_pool=True)
    keys = ["big", "small0", "small1", "small2", "object"]
    values = [
        torch.arange(256, dtype=torch.float32),
        torch.arange(24),
        torch.arange(28),
        torch.arange(32),
        {"text": "x" * 1024},
    ]

    meta = client.put(keys, values)

    assert len(pool.acquired) == 2
    assert all(nbytes <= client._pool_share_bytes for nbytes in pool.acquired)
    assert store.registered and len(store.registered) == len(store.unregistered)
    for key, value in zip(keys[:4], values[:4], strict=True):
        assert store.objects[key] == value.numpy().tobytes()
    assert meta[4] == {"packed_size": len(store.objects["object"])}
    assert pool.active == {} and pool.returned == len(pool.acquired)


def test_interleaved_oversized_tensors_do_not_split_pooled_transfers(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=8192, use_put_buffer_pool=True)
    keys = ["small0", "big0", "small1", "big1", "small2"]
    # Views of one allocation guarantee alternating 256 B and 2048 B rows in address order.
    lengths = [64, 512, 64, 512, 64]
    rows = list(torch.arange(sum(lengths), dtype=torch.float32).split(lengths))

    client.put(keys, rows)
    result = client.get(keys, [row.shape for row in rows], [row.dtype for row in rows])

    expected = [["small0", "small1", "small2"], ["big0", "big1"]]
    assert [batch_keys for batch_keys, _, _ in store.put_calls] == expected
    assert store.get_calls == expected
    assert pool.acquired == [768, 768] and pool.returned == 2
    for got, want in zip(result, rows, strict=True):
        assert torch.equal(got, want)


def test_tightly_packed_variable_length_roundtrip(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=8192, use_put_buffer_pool=True)
    data = torch.tensor([0.1, 1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    keys = ["prefix", "long", "short"]

    # Separate dtype allocations can put FP32 first. Keep the three-byte prefix
    # before both FP32 rows on each side so packing removes the one-byte gap.
    def row_views(tensor):
        return [tensor[:1].view(torch.uint8)[:3], tensor[1:4], tensor[4:]]

    def allocate_rows(dtypes, shapes):
        dest = torch.empty_like(data)
        views = row_views(dest)
        return views, [row.data_ptr() for row in views], [dest.data_ptr()], [dest.nbytes]

    def check_layout(keys, ptrs, sizes):
        base = pool.arena.data_ptr()
        assert base % 4 == 0
        layout = {key: (ptr - base, size) for key, ptr, size in zip(keys, ptrs, sizes, strict=True)}
        assert layout == {"prefix": (0, 3), "long": (3, 12), "short": (15, 4)}

    rows = row_views(data)
    client.put(keys, rows)
    [put_call] = store.put_calls
    check_layout(*put_call)

    get_into = store.batch_get_into

    def checked_get(keys, ptrs, sizes):
        check_layout(keys, ptrs, sizes)
        return get_into(keys, ptrs, sizes)

    monkeypatch.setattr(mcc, "allocate_empty_tensors", allocate_rows)
    monkeypatch.setattr(store, "batch_get_into", checked_get)
    pool.arena.zero_()
    result = client.get(keys, [row.shape for row in rows], [row.dtype for row in rows])
    for key, got, want in zip(keys, result, rows, strict=True):
        assert store.objects[key] == want.numpy().tobytes()
        assert got.dtype == want.dtype and torch.equal(got, want)
    assert pool.acquired == [19, 19] and pool.returned == 2
    assert not store.registered


def test_merges_adjacent_rows_into_one_copy(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch, use_put_buffer_pool=True)
    fields = [torch.arange(12, dtype=torch.float32).reshape(3, 4), torch.arange(6, dtype=torch.int16).reshape(3, 2)]
    gapped = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    singleton = torch.arange(5, dtype=torch.int64)
    empty = torch.empty(0, dtype=torch.float32)

    keys = ["f0_0", "f0_1", "f0_2", "f1_0", "f1_1", "f1_2", "g0", "g2", "single", "empty"]
    values = [*fields[0], *fields[1], gapped[0], gapped[2], singleton, empty]
    copies = 0
    uncounted = torch.Tensor.copy_

    def counting_copy(self, source, *args, **kwargs):
        nonlocal copies
        copies += 1
        return uncounted(self, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", counting_copy)

    assert client.put(keys, values) == [None] * len(keys)
    # 2 field runs + 2 non-adjacent rows + 1 singleton + 0 for the empty tensor.
    assert copies == 5

    copies = 0
    got = client.get(keys, [tuple(v.shape) for v in values], [v.dtype for v in values])
    # GET allocates one block per dtype. The shorter g0 and g2 rows now sit
    # directly after the f0 rows, so all float32 rows share one copy.
    assert copies == 3
    for actual, expected in zip(got, values, strict=True):
        assert actual.shape == expected.shape and torch.equal(actual, expected)
    assert not store.registered
    assert pool.active == {} and pool.returned == len(pool.acquired) == 2


def test_put_repeated_key_preserves_input_order(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096, use_put_buffer_pool=True)
    values = [torch.arange(256, dtype=torch.float32), torch.arange(4, dtype=torch.float32)]

    assert client.put(["repeated", "repeated"], values) == [None, None]

    assert store.objects["repeated"] == values[-1].numpy().tobytes()
    assert pool.active == {}


def test_put_keeps_the_same_lease_during_partial_retry(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch, use_put_buffer_pool=True)
    upsert = store.batch_upsert_from

    def retry_once(keys, ptrs, sizes, config):
        assert len(pool.active) == 1 and pool.returned == 0
        results = upsert(keys, ptrs, sizes, config)
        return [-1, 0] if len(store.put_calls) == 1 else results

    monkeypatch.setattr(store, "batch_upsert_from", retry_once)
    tensors = list(torch.arange(9).split([4, 5]))

    client._put_tensors_thread_worker(["retry", "done"], tensors)

    initial, retry = store.put_calls
    assert retry == (["retry"], [initial[1][0]], [initial[2][0]])
    assert store.objects["retry"] == tensors[0].numpy().tobytes()
    assert pool.active == {} and pool.returned == len(pool.acquired) == 1


class TestPutBufferPoolGuards:
    @pytest.mark.parametrize("config", [{}, {"use_put_buffer_pool": False}], ids=["omitted", "disabled"])
    def test_opt_out_registers_put_and_still_pools_get(self, store, monkeypatch, config):
        client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096, **config)
        tensor = torch.arange(4)
        payload = {"step": 1}

        assert client.use_put_buffer_pool is False
        meta = client.put(["tensor", "object"], [tensor, payload])
        assert pool.acquired == []
        # Tensor and non-tensor chunks run on separate workers, so registration order is unspecified.
        obj_ptr = next(ptrs[0] for keys, ptrs, _ in store.put_calls if keys == ["object"])
        assert len(store.registered) == len(store.unregistered) == 2
        assert set(store.registered) == {(tensor.data_ptr(), tensor.nbytes), (obj_ptr, meta[1]["packed_size"])}
        assert set(store.unregistered) == {tensor.data_ptr(), obj_ptr}

        got_tensor, got_payload = client.get(["tensor", "object"], [tensor.shape, None], [tensor.dtype, None], meta)
        assert torch.equal(got_tensor, tensor)
        assert got_payload == payload
        assert len(pool.acquired) == pool.returned == 2

    def test_non_cpu_tensor_registers_the_whole_batch(self, store, monkeypatch):
        class NonCPUTensor(torch.Tensor):
            """Report a device tensor while keeping its storage readable by FakeStore."""

            device = torch.device("privateuseone")

        client, pool = make_client_and_pool(monkeypatch, local_buffer_size=8192, use_put_buffer_pool=True)
        batch = torch.arange(12).reshape(3, 4)
        keys = ["first", "device", "last"]
        client.put(keys, [batch[0], batch[1].as_subclass(NonCPUTensor), batch[2]])

        assert pool.acquired == []
        assert store.registered == [(batch.data_ptr(), batch.nbytes)]
        assert store.unregistered == [batch.data_ptr()]
        for key, row in zip(keys, batch, strict=True):
            assert store.objects[key] == row.numpy().tobytes()


@pytest.mark.parametrize("pooled", [False, True], ids=["registered", "pooled"])
def test_failed_put_bytes_releases_source_views_and_lease(store, monkeypatch, pooled):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096, use_put_buffer_pool=pooled)
    source = bytearray(b"payload")
    monkeypatch.setattr(mcc.serial_utils, "encode", lambda value: [memoryview(value)])
    store.transfer_error = RuntimeError("transport is down")

    with pytest.raises(RuntimeError) as exc:
        client.put(["key"], [source])

    assert exc.value is store.transfer_error
    assert pool.returned == len(pool.acquired) == int(pooled)
    # Resizing the source catches any encoded view still owned by the
    # traceback, even though the caller already received the transfer error.
    source.clear()


def test_put_bytes_over_one_share_pools_in_multiple_rounds(store, monkeypatch):
    # Two items in one round exercise non-zero offsets inside a leased buffer.
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096, use_put_buffer_pool=True)
    keys = ["a", "b", "c", "d"]
    values = ["a" * 300, "b" * 10, "c" * 10, "d" * 10]
    meta = client.put(keys, values)

    assert [sent_keys for sent_keys, _, _ in store.put_calls] == [["b", "c"], ["d"], ["a"]]
    assert pool.acquired == [512, 256, 512]
    assert pool.returned == len(pool.acquired) and pool.active == {}
    assert not store.registered
    assert client.get(keys, [None] * len(keys), [None] * len(keys), meta) == values


def test_put_bytes_coalesces_oversized_and_pools_small_values(store, monkeypatch):
    # Non-adjacent small items share one lease; non-adjacent oversized items share one registration.
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096, use_put_buffer_pool=True)
    keys = ["big0", "small0", "big1", "small1"]
    values = ["x" * 600, "s0", "y" * 600, "s1"]

    meta = client.put(keys, values)

    assert [sent_keys for sent_keys, _, _ in store.put_calls] == [["small0", "small1"], ["big0", "big1"]]
    assert len(pool.acquired) == pool.returned == 1 and pool.active == {}
    assert all(nbytes <= client._pool_share_bytes for nbytes in pool.acquired)
    _, big_ptrs, big_sizes = store.put_calls[1]
    assert store.registered == [(big_ptrs[0], sum(big_sizes))]
    assert store.unregistered == [big_ptrs[0]]
    assert client.get(keys, [None] * len(keys), [None] * len(keys), meta) == values


@pytest.mark.parametrize(
    "values",
    [
        ["a" * 300, "b" * 300],
        ["x" * 600, "small"],
        ["small", "x" * 600],
    ],
    ids=["pooled_rounds", "oversized_then_small", "small_then_oversized"],
)
def test_put_bytes_repeated_key_preserves_input_order(store, monkeypatch, values):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096, use_put_buffer_pool=True)

    meta = client.put(["dup", "dup"], values)

    assert client.get(["dup"], [None], [None], [meta[-1]]) == [values[-1]]
    assert pool.active == {} and pool.returned == len(pool.acquired)
    assert len(store.registered) == len(store.unregistered)


@pytest.mark.parametrize(
    ("capacity", "expected_batches"),
    [(0, [["a", "b", "c"]]), (ALIGN, [["a"], ["b", "c"]])],
    ids=["upfront", "mid_batch"],
)
def test_put_bytes_registers_fallback_once_on_lease_failure(store, monkeypatch, capacity, expected_batches):
    client, pool = make_client_and_pool(
        monkeypatch, local_buffer_size=4096, capacity=capacity, use_put_buffer_pool=True
    )
    keys = ["a", "b", "c"]
    # The smallest item fits a 256-byte pool; the two 512-byte items miss and coalesce into one registration.
    values = ["first", "b" * 300, "c" * 300]

    meta = client.put(keys, values)

    assert [sent_keys for sent_keys, _, _ in store.put_calls] == expected_batches
    _, ptrs, sizes = store.put_calls[-1]
    assert store.registered == [(ptrs[0], sum(sizes))]
    assert store.unregistered == [ptrs[0]]
    assert not pool.active
    assert pool.returned == len(pool.acquired) == len(expected_batches) - 1
    assert client.get(keys, [None] * len(keys), [None] * len(keys), meta) == values


def test_put_bytes_round_failure_releases_later_round_views_and_lease(store, monkeypatch):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096, use_put_buffer_pool=True)
    sources = [bytearray(b"a" * 300), bytearray(b"b" * 300), bytearray(b"c" * 300)]
    monkeypatch.setattr(mcc.serial_utils, "encode", lambda value: [memoryview(value)])
    store.transfer_error = RuntimeError("transport is down")

    with pytest.raises(RuntimeError) as exc:
        client.put(["k0", "k1", "k2"], sources)

    assert exc.value is store.transfer_error
    assert pool.active == {} and pool.returned == len(pool.acquired) == 1
    for source in sources:
        source.clear()


@pytest.mark.parametrize("pooled", [False, True], ids=["registered", "pooled"])
def test_put_bytes_releases_views_and_lease_when_packing_fails(store, monkeypatch, pooled):
    client, pool = make_client_and_pool(monkeypatch, use_put_buffer_pool=pooled)
    first = bytearray(b"x")
    second = bytearray(b"y" * 128)
    # The first value fits in its slot. The second reaches pack_into's size check
    # after the worker has written the first value into the destination buffer.
    monkeypatch.setattr(mcc.serial_utils, "encode", lambda value: [memoryview(value)])
    monkeypatch.setattr(mcc.serial_utils, "calc_packed_size", lambda _: 64)
    with pytest.raises(ValueError, match="target buffer") as exc:
        client.put(["small", "large"], [first, second])

    # Keep exc (and its traceback) alive while resizing the source buffers.
    assert exc.value is not None
    assert not store.put_calls
    assert pool.returned == len(pool.acquired) == int(pooled)
    first.clear()
    second.clear()


@pytest.mark.parametrize("pooled", [False, True], ids=["registered", "pooled"])
def test_put_bytes_empty_batch_is_a_noop(store, monkeypatch, pooled):
    client, pool = make_client_and_pool(monkeypatch, local_buffer_size=4096, use_put_buffer_pool=pooled)

    assert client._put_bytes_thread_worker([], []) == []
    assert not pool.acquired
    assert not store.put_calls
    assert not store.registered
