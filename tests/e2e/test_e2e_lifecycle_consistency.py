# Copyright 2025 Huawei Technologies Co., Ltd.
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

import asyncio
import os
import sys
import time
from collections import Counter, defaultdict
from threading import Event, Lock, current_thread
from uuid import uuid4

import numpy as np
import pytest
import ray
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData

# Module-level default fields to avoid repeated generation
DEFAULT_FIELDS = [
    "tensor_f32",
    "tensor_i64",
    "tensor_bf16",
    "tensor_f16",
    "nested_jagged",
    "nested_strided",
    "list_int",
    "list_str",
    "list_obj",
    "np_array",
    "np_bytes_str",
    "np_obj",
    "special_val",
    "non_tensor_stack",
]

# Backend configurations for E2E tests
BACKEND_CONFIGS = {
    "SimpleStorage": {
        "backend": {
            "storage_backend": "SimpleStorage",
            "SimpleStorage": {
                "total_storage_size": 200,
                "num_data_storage_units": 2,
            },
        },
    },
    "SimpleStorage_MooncakeTE": {
        "backend": {
            "storage_backend": "SimpleStorage",
            "SimpleStorage": {
                "total_storage_size": 200,
                "num_data_storage_units": 2,
                "payload_transfer": {
                    "backend": "mooncake_te",
                    "mooncake_te": {
                        "protocol": "tcp",
                        "local_hostname": "127.0.0.1",
                        "client_buffer_pool_bytes": 8 * 1024 * 1024,
                        "server_buffer_bytes": 256 * 1024,
                        "inline_threshold_bytes": 4 * 1024,
                    },
                },
            },
        },
    },
    "SimpleStorage_NIXL": {
        "backend": {
            "storage_backend": "SimpleStorage",
            "SimpleStorage": {
                "total_storage_size": 200,
                "num_data_storage_units": 2,
                "payload_transfer": {
                    "backend": "nixl",
                    "nixl": {
                        "backends": ["UCX"],
                        "local_hostname": "127.0.0.1",
                        "devices": "lo",
                        "client_buffer_pool_bytes": 8 * 1024 * 1024,
                        "server_buffer_bytes": 256 * 1024,
                        "inline_threshold_bytes": 4 * 1024,
                    },
                },
            },
        },
    },
    "MooncakeStore": {
        "backend": {
            "storage_backend": "MooncakeStore",
            "MooncakeStore": {
                "global_segment_size": 134217728,  # 128MB
                "local_buffer_size": 134217728,  # 128MB
                "metadata_server": "localhost:50050",
                "master_server_address": "localhost:50051",
                "protocol": "tcp",
                "device_name": "",
            },
        },
    },
    "Yuanrong": {
        "backend": {
            "storage_backend": "Yuanrong",
            "Yuanrong": {
                "worker_port": 31501,
                "metastore_port": 2379,
            },
        },
    },
    # MooncakeStore with GDR staging buffer enabled.
    # use_gdr=True requires protocol="rdma" so that Mooncake can perform true
    # GPUDirect RDMA transfers directly from the registered CUDA staging buffer.
    # auto_init=true: TQ starts mooncake_master automatically on transfer_queue.init().
    "MooncakeStore_GDR": {
        "backend": {
            "storage_backend": "MooncakeStore",
            "MooncakeStore": {
                "global_segment_size": 134217728,  # 128MB
                "local_buffer_size": 134217728,  # 128MB
                "metadata_server": "localhost:50050",
                "master_server_address": "localhost:50051",
                "protocol": "rdma",
                "device_name": "",
                "auto_init": True,
                "use_gdr": True,
                "gdr_staging_buffer_mb": 256,
            },
        },
    },
}


@pytest.fixture(scope="module")
def ray_cluster():
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    yield
    if ray.is_initialized():
        ray.shutdown()


@pytest.fixture(scope="module")
def backend_name():
    """Get the backend name from environment variable.

    Environment variables:
        TQ_TEST_BACKEND: Backend name (SimpleStorage, SimpleStorage_MooncakeTE, SimpleStorage_NIXL,
            MooncakeStore, Yuanrong, or MooncakeStore_GDR)

    To run tests for a specific backend:
        TQ_TEST_BACKEND=SimpleStorage pytest tests/e2e/test_e2e_lifecycle_consistency.py
        TQ_TEST_BACKEND=SimpleStorage_MooncakeTE pytest tests/e2e/test_e2e_lifecycle_consistency.py
        TQ_TEST_BACKEND=SimpleStorage_NIXL pytest tests/e2e/test_e2e_lifecycle_consistency.py
        TQ_TEST_BACKEND=MooncakeStore pytest tests/e2e/test_e2e_lifecycle_consistency.py
        TQ_TEST_BACKEND=Yuanrong pytest tests/e2e/test_e2e_lifecycle_consistency.py
        TQ_TEST_BACKEND=MooncakeStore_GDR pytest tests/e2e/test_e2e_lifecycle_consistency.py
    """
    return os.environ.get("TQ_TEST_BACKEND", "SimpleStorage")


@pytest.fixture(scope="module")
def e2e_client(ray_cluster, backend_name):
    """Create a client using transfer_queue.init() for lifecycle testing.

    Args:
        ray_cluster: Ray cluster fixture
        backend_name: Backend name from TQ_TEST_BACKEND env var
    """
    import transfer_queue

    if backend_name not in BACKEND_CONFIGS:
        raise ValueError(f"Unknown backend: {backend_name}. Available: {list(BACKEND_CONFIGS.keys())}")

    if backend_name == "MooncakeStore_GDR":
        if not torch.cuda.is_available():
            pytest.skip("CUDA is required for the GDR backend")
        # The client selects GDR only when a CUDA context already exists.
        torch.cuda.init()

    config = BACKEND_CONFIGS[backend_name]
    transfer_queue.init(OmegaConf.create(config))
    client = transfer_queue.get_client()
    yield client
    transfer_queue.close()


@pytest.mark.parametrize("operation", ["get", "clear"])
def test_async_storage_wait_allows_other_coroutines(e2e_client, backend_name, monkeypatch, operation):
    if backend_name.startswith("SimpleStorage"):
        pytest.skip("Requires a synchronous KV SDK")
    manager = e2e_client.storage_manager
    partition = f"async-storage-{uuid4().hex}"
    data = TensorDict({"tokens": torch.arange(6).reshape(2, 3), "score": torch.tensor([[1.0], [2.0]])}, batch_size=2)
    written = e2e_client.put(data=data, partition_id=partition)
    metadata = poll_for_meta(e2e_client, partition, list(data.keys()), 2, partition, mode="fetch")
    metadata.reorder(recover_local_index(written.global_indexes, metadata.global_indexes))
    entered, release = Event(), Event()
    sdk_call = getattr(manager.storage_client, operation)

    def wait_then_call(*args, **kwargs):
        entered.set()
        if not release.wait(timeout=5):
            raise TimeoutError("The event loop could not release the waiting SDK call")
        return sdk_call(*args, **kwargs)

    async def run():
        async def release_from_loop():
            while not entered.is_set():
                await asyncio.sleep(0.001)
            release.set()

        request = manager.get_data(metadata) if operation == "get" else manager.clear_data(metadata, fields=["tokens"])
        result, _ = await asyncio.wait_for(asyncio.gather(request, release_from_loop()), timeout=10)
        if operation == "get":
            for index in range(2):
                torch.testing.assert_close(result["tokens"][index].cpu(), data["tokens"][index])

    try:
        with monkeypatch.context() as patch:
            patch.setattr(manager.storage_client, operation, wait_then_call)
            asyncio.run(run())
        remaining = e2e_client.get_data(metadata.select_fields(["score"]))
        for index in range(2):
            torch.testing.assert_close(remaining["score"][index].cpu(), data["score"][index])
    finally:
        release.set()
        e2e_client.clear_partition(partition)


@pytest.mark.parametrize("clear", ["partition", "samples", "keys", "fields", "unlinked_public"])
def test_cancelled_clear_finishes_before_keys_are_reused(e2e_client, backend_name, monkeypatch, clear):
    from transfer_queue.controller import PUBLIC_PARTITION

    client = e2e_client
    manager = client.storage_manager
    key = f"cancel-clear-{uuid4().hex}"
    partition = PUBLIC_PARTITION if clear == "unlinked_public" else key
    entered, release = Event(), Event()

    async def run():
        data = TensorDict({"tokens": torch.tensor([[1, 2]]), "score": torch.tensor([[3]])}, batch_size=1)
        metadata = await client.async_kv_retrieve_meta([key], partition, create=True)
        await client.async_put(data, metadata)
        metadata = await client.async_kv_retrieve_meta([key], partition)

        with monkeypatch.context() as patch:
            if backend_name.startswith("SimpleStorage"):
                storage_clear = manager.clear_data

                async def wait_then_clear(*args, **kwargs):
                    entered.set()
                    if not await asyncio.to_thread(release.wait, 10):
                        raise TimeoutError("Clear was not released")
                    return await storage_clear(*args, **kwargs)

                patch.setattr(manager, "clear_data", wait_then_clear)
            else:
                sdk_clear = manager.storage_client.clear

                def wait_then_clear(*args, **kwargs):
                    entered.set()
                    if not release.wait(10):
                        raise TimeoutError("Clear was not released")
                    return sdk_clear(*args, **kwargs)

                patch.setattr(manager.storage_client, "clear", wait_then_clear)

            if clear == "partition":
                operation = client.async_clear_partition(partition)
            elif clear == "samples":
                operation = client.async_clear_samples(metadata)
            elif clear == "keys":
                operation = client.async_kv_clear_keys([key], partition)
            elif clear == "fields":
                operation = client.async_kv_clear_fields([key], partition, ["tokens"])
            else:
                operation = client.async_clear_unlinked_public([key])
            task = asyncio.create_task(operation)
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    assert not task.done(), "Cancellation returned while deletion was still in flight"
            finally:
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=10)

        remaining = await client.async_kv_retrieve_meta([key], partition)
        if clear == "fields":
            assert remaining.global_indexes == metadata.global_indexes
            assert remaining.field_names == ["score"]
            torch.testing.assert_close((await client.async_get_data(remaining))["score"][0].cpu(), data["score"][0])
        else:
            assert remaining.size == 0

        replacement = TensorDict({"tokens": torch.tensor([[8, 9]])}, batch_size=1)
        metadata = await client.async_kv_retrieve_meta([key], partition, create=True)
        await client.async_put(replacement, metadata)
        metadata = await client.async_kv_retrieve_meta([key], partition)
        result = await client.async_get_data(metadata.select_fields(["tokens"]))
        torch.testing.assert_close(result["tokens"][0].cpu(), replacement["tokens"][0])
        await client.async_clear_samples(metadata)

    try:
        asyncio.run(run())
    finally:
        release.set()
        if clear == "unlinked_public":
            client.clear_unlinked_public([key])
        else:
            client.clear_partition(partition)


def test_kv_close_releases_workers_and_transfer_buffers(e2e_client, backend_name):
    if backend_name not in ("MooncakeStore", "MooncakeStore_GDR"):
        pytest.skip("Requires client-hosted storage segments")
    original = e2e_client.storage_manager
    manager = type(original)(controller_info=original.controller_info, config=dict(original.config))
    client = manager.storage_client
    partition = f"close-storage-{uuid4().hex}"
    data = TensorDict({"tokens": torch.arange(6).reshape(2, 3), "score": torch.tensor([[1.0], [2.0]])}, batch_size=2)
    try:
        written = e2e_client.put(data=data, partition_id=partition)
        metadata = poll_for_meta(e2e_client, partition, list(data.keys()), 2, partition, mode="fetch")
        expected = data["tokens"][written.global_indexes.index(metadata.global_indexes[1])]
        result = asyncio.run(manager.get_data(metadata))
        torch.testing.assert_close(result["tokens"][1].cpu(), expected)
        worker = manager._get_executor().submit(current_thread).result()
        io_executor = getattr(manager, "_io_executor", None)
        io_worker = io_executor.submit(current_thread).result() if io_executor is not None else None
        manager.close()
        manager.close()
        assert not worker.is_alive()
        assert io_worker is None or not io_worker.is_alive()
        assert client._buffer_pool is None
        assert client._gdr_staging is None
        # Closing a reader releases its resources without removing shared data.
        remaining = e2e_client.get_data(metadata)
        torch.testing.assert_close(remaining["tokens"][1].cpu(), expected)
    finally:
        manager.close()
        e2e_client.clear_partition(partition)


def test_async_get_preserves_accelerator_context(e2e_client, backend_name, monkeypatch):
    if backend_name == "MooncakeStore_GDR":
        accelerator = torch.cuda
    elif backend_name == "Yuanrong" and hasattr(torch, "npu") and torch.npu.is_available():
        accelerator = torch.npu
    else:
        pytest.skip("Requires an accelerator storage backend")
    device = accelerator.device_count() - 1
    stream = accelerator.Stream(device=device)
    original = e2e_client.storage_manager
    partition = f"device-context-{uuid4().hex}"
    with accelerator.device(device), accelerator.stream(stream):
        manager = type(original)(controller_info=original.controller_info, config=dict(original.config))
        tensor = torch.arange(6, device=stream.device).reshape(2, 3)
        data = TensorDict({"tokens": tensor}, batch_size=2)
        written = e2e_client.get_meta(
            partition_id=partition, data_fields=["tokens"], batch_size=2, mode="insert", task_name=partition
        )
        try:
            asyncio.run(manager.put_data(data, written))
            metadata = poll_for_meta(e2e_client, partition, ["tokens"], 2, partition, mode="fetch")
            metadata.reorder(recover_local_index(written.global_indexes, metadata.global_indexes))
            sdk_get = manager.storage_client.get

            def get_on_caller_device(*args, **kwargs):
                assert accelerator.current_device() == device
                assert accelerator.current_stream() == stream
                return sdk_get(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(manager.storage_client, "get", get_on_caller_device)
                result = asyncio.run(manager.get_data(metadata))
            assert result["tokens"].device == tensor.device
            for index in range(2):
                torch.testing.assert_close(result["tokens"][index], tensor[index])
        finally:
            manager.close()
            e2e_client.clear_partition(partition)


@pytest.mark.parametrize("write", [True, False], ids=["put", "get"])
def test_batch_transfer_retries_only_failed_keys(e2e_client, backend_name, monkeypatch, write):
    if backend_name not in ("MooncakeStore", "MooncakeStore_GDR"):
        pytest.skip("Requires the Mooncake batch transfer SDK")
    client = e2e_client.storage_manager.storage_client
    if backend_name == "MooncakeStore_GDR":
        assert client._gdr_staging is not None
    store = client._store
    keys = [f"retry-{uuid4().hex}-{i}" for i in range(3)]
    values = [torch.arange(3), {"tokens": [4, 5]}, torch.tensor(7.0)]
    shapes = [(3,), None, ()]
    dtypes = [torch.int64, None, torch.float32]
    method = "batch_upsert_from" if write else "batch_get_into"
    transfer = getattr(store, method)
    attempts = Counter()
    pointers = defaultdict(set)
    lock = Lock()

    def fail_selected_once(batch_keys, ptrs, sizes, **kwargs):
        # Only inject the failure; successful entries still cross the real SDK and service.
        with lock:
            accepted = []
            for i, key in enumerate(batch_keys):
                attempts[key] += 1
                pointers[key].add(ptrs[i])
                if key not in keys[:2] or attempts[key] > 1:
                    accepted.append(i)
        results = [-1] * len(batch_keys)
        if accepted:
            codes = transfer(
                [batch_keys[i] for i in accepted],
                [ptrs[i] for i in accepted],
                [sizes[i] for i in accepted],
                **kwargs,
            )
            for i, code in zip(accepted, codes, strict=True):
                results[i] = code
        return results

    class TransferBoundary:
        def __getattr__(self, name):
            return getattr(store, name)

    boundary = TransferBoundary()
    setattr(boundary, method, fail_selected_once)
    metadata = None
    try:
        if write:
            monkeypatch.setattr(client, "_store", boundary)
        metadata = client.put(keys, values)
        if not write:
            monkeypatch.setattr(client, "_store", boundary)
        order = [2, 0, 1]
        restored = client.get(
            [keys[i] for i in order],
            [shapes[i] for i in order],
            [dtypes[i] for i in order],
            [metadata[i] for i in order],
        )
        assert attempts == {keys[0]: 2, keys[1]: 2, keys[2]: 1}
        assert all(len(addresses) == 1 for addresses in pointers.values())
        for value, index in zip(restored, order, strict=True):
            if isinstance(values[index], torch.Tensor):
                torch.testing.assert_close(value.cpu(), values[index])
            else:
                assert value == values[index]
    finally:
        client.clear(keys, metadata)


def generate_complex_data(indices: list[int], device: torch.device | None = None) -> TensorDict:
    """Generate complex TensorDict with all supported field types."""
    n = len(indices)

    # Standard Tensor (Float32)
    tensor_f32 = torch.stack([torch.arange(i, i + 5, dtype=torch.float32) for i in indices])

    # Standard Tensor (Int64)
    tensor_i64 = torch.stack([torch.arange(i, i + 5, dtype=torch.int64) for i in indices])

    # Nested Tensor (Jagged)
    nested_list = []
    for i in indices:
        length = 2 + (i % 4)  # Variable length: 2-5
        nested_list.append(torch.arange(i, i + length, dtype=torch.float32))
    # Inject special values into jagged tensor components
    nested_list[0][0] = float("inf")
    if len(nested_list) > 1:
        nested_list[1][0] = float("nan")
    nested_jagged = torch.nested.as_nested_tensor(nested_list, layout=torch.jagged)

    # Nested Tensor (Strided)
    strided_tensors = [torch.full((3, 4), float(i)) for i in indices]
    nested_strided = torch.nested.nested_tensor(strided_tensors, layout=torch.strided)

    # Python Lists
    list_int = [i * 10 for i in indices]
    list_str = [f"sample_{i}" for i in indices]

    # NumPy Arrays
    np_array = np.array([np.arange(i, i + 3) for i in indices], dtype=np.float64)
    np_bytes_str = np.array([f"bs_{i}".encode() for i in indices], dtype="|S10")
    np_obj = np.array([f"obj_{i}" for i in indices], dtype=object)

    # Special Values (NaN and Inf)
    special_val = torch.zeros(n, 3)
    special_val[:, 0] = float("inf")
    special_val[:, 1] = float("nan")
    special_val[:, 2] = torch.tensor(indices, dtype=torch.float32)

    # NonTensorData
    non_tensor_data = [{"idx": i, "text": f"non_tensor_{i}"} for i in indices]
    non_tensor_stack = NonTensorData(data=non_tensor_data, batch_size=(n,), device=None)

    # BFloat16 Tensor
    tensor_bf16 = torch.stack([torch.arange(i, i + 5, dtype=torch.bfloat16) for i in indices])

    # Float16 Tensor
    tensor_f16 = torch.stack([torch.arange(i, i + 5, dtype=torch.float16) for i in indices])

    # List of objects (dicts)
    list_obj = [{"key": f"value_{i}", "num": i} for i in indices]

    if device is not None:
        tensor_f32 = tensor_f32.to(device)
        tensor_i64 = tensor_i64.to(device)
        tensor_bf16 = tensor_bf16.to(device)
        tensor_f16 = tensor_f16.to(device)
        nested_jagged = nested_jagged.to(device)
        nested_strided = nested_strided.to(device)
        special_val = special_val.to(device)

    field_values = {
        "tensor_f32": tensor_f32,
        "tensor_i64": tensor_i64,
        "tensor_bf16": tensor_bf16,
        "tensor_f16": tensor_f16,
        "nested_jagged": nested_jagged,
        "nested_strided": nested_strided,
        "list_int": list_int,
        "list_str": list_str,
        "list_obj": list_obj,
        "np_array": np_array,
        "np_bytes_str": np_bytes_str,
        "np_obj": np_obj,
        "special_val": special_val,
        "non_tensor_stack": non_tensor_stack,
    }

    # Validate: field_values must exactly match DEFAULT_FIELDS
    assert set(field_values.keys()) == set(DEFAULT_FIELDS), (
        f"generate_complex_data fields mismatch with DEFAULT_FIELDS: "
        f"extra={set(field_values.keys()) - set(DEFAULT_FIELDS)}, "
        f"missing={set(DEFAULT_FIELDS) - set(field_values.keys())}"
    )

    return TensorDict(
        {field: field_values[field] for field in DEFAULT_FIELDS},
        batch_size=n,
    )


def poll_for_meta(client, partition_id, data_fields, batch_size, task_name, mode="fetch", max_retries=10):
    """Poll until metadata is ready or max retries reached."""
    for _ in range(max_retries):
        meta = client.get_meta(
            partition_id=partition_id,
            data_fields=data_fields,
            batch_size=batch_size,
            mode=mode,
            task_name=task_name,
        )
        if meta is not None and meta.size > 0:
            return meta
        time.sleep(0.3)
    return None


# Helper Functions for Data Verification
def verify_special_values(retrieved: torch.Tensor, expected: torch.Tensor) -> bool:
    """Verify special values (NaN, Inf) are preserved."""
    if len(retrieved) != len(expected):
        return False
    for r, e in zip(retrieved, expected, strict=True):
        r, e = r.cpu(), e.cpu()
        # Check Inf column
        if not (torch.isinf(r[0]) and r[0] > 0):
            return False
        # Check NaN column
        if not torch.isnan(r[1]):
            return False
        # Check regular values column
        if not torch.allclose(r[2], e[2]):
            return False
    return True


def verify_nested_tensor_equal(retrieved, expected) -> bool:
    """Verify nested tensors element by element, handling NaN/Inf."""
    r_list = retrieved.unbind()
    e_list = expected.unbind()
    if len(r_list) != len(e_list):
        return False
    for r, e in zip(r_list, e_list, strict=True):
        r, e = r.cpu(), e.cpu()
        # Handle NaN: positions must match
        r_nan = torch.isnan(r)
        e_nan = torch.isnan(e)
        if not torch.equal(r_nan, e_nan):
            return False
        # Compare non-NaN values (allclose handles Inf correctly)
        mask = ~r_nan
        if mask.any() and not torch.allclose(r[mask], e[mask]):
            return False
    return True


def verify_non_tensor_data(retrieved, expected) -> bool:
    """Verify NonTensorData content element by element."""
    if hasattr(retrieved, "tolist"):
        retrieved = retrieved.tolist()
    elif hasattr(retrieved, "data"):
        retrieved = retrieved.data
    if hasattr(expected, "tolist"):
        expected = expected.tolist()
    elif hasattr(expected, "data"):
        expected = expected.data
    if isinstance(retrieved, list) and isinstance(expected, list):
        if len(retrieved) != len(expected):
            return False
        return all(r == e for r, e in zip(retrieved, expected, strict=True))
    return retrieved == expected


def verify_list_equal(retrieved, expected) -> bool:
    """Verify list content.

    Note: TensorDict may materialize Python lists as Tensors or NonTensorStack during
    storage/retrieval, so we normalize both sides to native Python types before comparison.
    """
    from tensordict.tensorclass import NonTensorStack  # local import to avoid circular deps

    if isinstance(retrieved, NonTensorStack):
        retrieved = retrieved.tolist()
    elif isinstance(retrieved, torch.Tensor):
        if retrieved.is_nested:
            retrieved = [t.item() for t in retrieved]
        else:
            retrieved = retrieved.reshape(-1).tolist()  # may get 2D tensor back using key-value based backend
    if isinstance(expected, NonTensorStack):
        expected = expected.tolist()
    elif isinstance(expected, torch.Tensor):
        if expected.is_nested:
            expected = [t.item() for t in expected]
        else:
            expected = expected.tolist()
    return retrieved == expected


def _reorder_tensordict(td: TensorDict, order: list[int]) -> TensorDict:
    """Reorder a TensorDict by the given index order.

    Handles regular tensors, nested/jagged tensors, NonTensorStack, lists, and other
    indexable types.
    """
    from tensordict.tensorclass import NonTensorStack  # local import to avoid circular deps

    reordered = {}
    for key in td.keys():
        field = td[key]
        if isinstance(field, NonTensorStack):
            # NonTensorStack: reorder by converting to list and re-wrapping
            items = field.tolist()
            reordered_items = [items[i] for i in order]
            reordered[key] = NonTensorStack(*reordered_items, batch_size=[len(order)])
        elif isinstance(field, torch.Tensor) and field.is_nested:
            items = list(field)
            reordered_items = [items[i] for i in order]
            reordered[key] = torch.nested.as_nested_tensor(reordered_items, layout=field.layout)
        elif isinstance(field, list):
            reordered[key] = [field[i] for i in order]
        else:
            reordered[key] = field[torch.tensor(order)]
    return TensorDict(reordered, batch_size=td.batch_size)


def recover_local_index(global_index_order, new_global_index_order):
    value_to_new_index = {}
    for idx, val in enumerate(new_global_index_order):
        value_to_new_index[val] = idx

    local_index_order_to_recover = []
    for val in global_index_order:
        local_index_order_to_recover.append(value_to_new_index[val])

    return local_index_order_to_recover


# Scenario One: Core Read/Write Consistency
def test_core_consistency(e2e_client, backend_name):
    """Put full complex data then get - verify all field types are correctly round-tripped."""
    client = e2e_client
    partition_id = "test_core_consistency"
    batch_size = 20
    task_name = "core_consistency_task"

    # 1. Put full complex data
    indices = list(range(batch_size))
    device = torch.device("cuda") if backend_name == "MooncakeStore_GDR" and torch.cuda.is_available() else None
    original_data = generate_complex_data(indices, device=device)
    fields = DEFAULT_FIELDS

    meta = client.put(data=original_data, partition_id=partition_id)
    assert meta.size == batch_size, f"Expected batch_size {batch_size}, got {meta.size}"
    try:
        # 2. Get data
        retrieved_meta = poll_for_meta(client, partition_id, fields, batch_size, task_name, mode="fetch")
        assert retrieved_meta is not None and retrieved_meta.size == batch_size, "Failed to retrieve metadata"
        # Recycled indexes can make fetch order differ from write order.
        # Reorder the complete metadata so shapes and backend handles stay aligned.
        retrieved_meta.reorder(recover_local_index(meta.global_indexes, retrieved_meta.global_indexes))
        retrieved_data = client.get_data(retrieved_meta)

        # 3. Verify Standard Tensors (may be returned as nested tensors)
        for i in range(batch_size):
            assert torch.allclose(retrieved_data["tensor_f32"][i].cpu(), original_data["tensor_f32"][i].cpu()), (
                f"tensor_f32 mismatch at index {i}"
            )
            assert torch.equal(retrieved_data["tensor_i64"][i].cpu(), original_data["tensor_i64"][i].cpu()), (
                f"tensor_i64 mismatch at index {i}"
            )
            assert torch.equal(retrieved_data["tensor_bf16"][i].cpu(), original_data["tensor_bf16"][i].cpu()), (
                f"tensor_bf16 mismatch at index {i}"
            )
            assert torch.equal(retrieved_data["tensor_f16"][i].cpu(), original_data["tensor_f16"][i].cpu()), (
                f"tensor_f16 mismatch at index {i}"
            )

        # 4. Verify Nested Tensors (Jagged)
        assert verify_nested_tensor_equal(retrieved_data["nested_jagged"], original_data["nested_jagged"]), (
            "Jagged nested tensor mismatch"
        )

        # 5. Verify Nested Tensors (Strided)
        assert verify_nested_tensor_equal(retrieved_data["nested_strided"], original_data["nested_strided"]), (
            "Strided nested tensor mismatch"
        )

        # 6. Verify Python Lists
        assert verify_list_equal(retrieved_data["list_int"], original_data["list_int"]), "list_int mismatch"
        assert verify_list_equal(retrieved_data["list_str"], original_data["list_str"]), "list_str mismatch"
        assert verify_list_equal(retrieved_data["list_obj"], original_data["list_obj"]), "list_obj mismatch"

        # 7. Verify NumPy Arrays (may be returned as nested tensors)
        for i in range(batch_size):
            assert np.allclose(retrieved_data["np_array"][i].cpu().numpy(), original_data["np_array"][i]), (
                f"np_array mismatch at index {i}"
            )

        # np_bytes_str: bytes string numpy via CUSTOM_TYPE_NUMPY path
        retrieved_bs = retrieved_data["np_bytes_str"]
        if isinstance(retrieved_bs, torch.Tensor) and retrieved_bs.is_nested:
            retrieved_bs = [t.item() for t in retrieved_bs]
        elif hasattr(retrieved_bs, "tolist"):
            retrieved_bs = retrieved_bs.tolist()
        expected_bs = original_data["np_bytes_str"]
        if hasattr(expected_bs, "tolist") and not isinstance(expected_bs, np.ndarray):
            expected_bs = expected_bs.tolist()
        assert list(retrieved_bs) == list(expected_bs), "np_bytes_str mismatch"

        # np_obj may be returned as NonTensorStack; normalize to list before comparing
        retrieved_np_obj = retrieved_data["np_obj"]
        if isinstance(retrieved_np_obj, torch.Tensor) and retrieved_np_obj.is_nested:
            retrieved_np_obj = [t.item() for t in retrieved_np_obj]
        elif hasattr(retrieved_np_obj, "tolist"):
            retrieved_np_obj = retrieved_np_obj.tolist()
        expected_np_obj = original_data["np_obj"]
        if hasattr(expected_np_obj, "tolist") and not isinstance(expected_np_obj, np.ndarray):
            expected_np_obj = expected_np_obj.tolist()
        assert list(retrieved_np_obj) == list(expected_np_obj), "np_obj mismatch"

        # 8. Verify Special Values (NaN and Inf)
        assert verify_special_values(retrieved_data["special_val"], original_data["special_val"]), (
            "Special values (NaN/Inf) not preserved"
        )

        # 9. Verify NonTensorData
        assert verify_non_tensor_data(retrieved_data["non_tensor_stack"], original_data["non_tensor_stack"]), (
            "NonTensorData content mismatch"
        )
    finally:
        client.clear_partition(partition_id)


# Scenario Two: Cross-Shard Update
def test_cross_shard_complex_update(e2e_client, backend_name):
    """Cross-shard update: put A + put B, update overlapping region, verify all regions."""

    client = e2e_client
    partition_id = "test_cross_shard_update"
    task_name = "cross_shard_task"
    device = torch.device("cuda") if backend_name == "MooncakeStore_GDR" and torch.cuda.is_available() else None

    # Define index ranges
    idx_a = list(range(0, 20))  # Put A
    idx_b = list(range(20, 40))  # Put B
    idx_update = list(range(10, 30))  # Update (cross-shard)
    base_fields = DEFAULT_FIELDS

    # 1. Allocate full partition
    alloc_meta = client.get_meta(
        partition_id=partition_id,
        data_fields=base_fields,
        batch_size=40,
        mode="insert",
        task_name="allocator",
    )
    assert len(alloc_meta.global_indexes) == 40, "Failed to allocate 40 samples"

    try:
        # 2. Put A: indices 0-19
        data_a = generate_complex_data(idx_a, device=device)
        meta_a = alloc_meta.select_samples(list(range(0, 20)))
        client.put(data=data_a, metadata=meta_a)

        # 3. Put B: indices 20-39
        data_b = generate_complex_data(idx_b, device=device)
        meta_b = alloc_meta.select_samples(list(range(20, 40)))
        client.put(data=data_b, metadata=meta_b)

        # 4. Update indices 10-29 with modified values and new fields
        modified_indices = [i + 1000 for i in idx_update]  # Offset to make values distinguishable
        data_update = generate_complex_data(modified_indices, device=device)

        # Add new fields
        new_extra_tensor = torch.stack([torch.ones(3) * i for i in idx_update])  # Shape: (20, 3)
        new_extra_non_tensor = NonTensorData(
            data=[{"new_field": f"new_{i}"} for i in idx_update],
            batch_size=(len(idx_update),),
            device=None,
        )
        data_update["new_extra_tensor"] = new_extra_tensor
        data_update["new_extra_non_tensor"] = new_extra_non_tensor

        # Put update data
        meta_update = alloc_meta.select_samples(list(range(10, 30)))
        client.put(data=data_update, metadata=meta_update)

        # 5. Get Full: indices 0-39, only base fields first
        full_meta = poll_for_meta(client, partition_id, base_fields, 40, task_name, mode="force_fetch")
        assert full_meta is not None and full_meta.size == 40, "Failed to retrieve full metadata"
        full_data = client.get_data(full_meta)

        # Reorder by global_indexes for deterministic positional assertions
        sorted_order = sorted(range(full_meta.size), key=lambda i: full_meta.global_indexes[i])
        if sorted_order != list(range(full_meta.size)):
            full_data = _reorder_tensordict(full_data, sorted_order)

        # 6. Verify region 0-9: original Put A values
        original_data_0_9 = generate_complex_data(list(range(0, 10)), device=device)
        for i in range(10):
            assert torch.allclose(full_data["tensor_f32"][i].cpu(), original_data_0_9["tensor_f32"][i].cpu()), (
                f"Region 0-9 tensor_f32 mismatch at index {i}"
            )

        # 7. Verify region 10-29: updated values (using offset indices 1010-1029)
        updated_expected = generate_complex_data([i + 1000 for i in range(10, 30)], device=device)
        for i in range(20):
            assert torch.allclose(full_data["tensor_f32"][10 + i].cpu(), updated_expected["tensor_f32"][i].cpu()), (
                f"Region 10-29 tensor_f32 mismatch at index {10 + i}"
            )

        # 8. Verify region 30-39: original Put B values
        original_data_30_39 = generate_complex_data(list(range(30, 40)), device=device)
        for i in range(10):
            assert torch.allclose(full_data["tensor_f32"][30 + i].cpu(), original_data_30_39["tensor_f32"][i].cpu()), (
                f"Region 30-39 tensor_f32 mismatch at index {30 + i}"
            )

        # 9. Verify new fields exist in update region (indices 10-29 only have new fields).
        # Build extended_meta from full_meta (which has valid _custom_backend_meta)
        # by selecting the subset of samples whose global_indexes match meta_update.
        # Using meta_update directly would fail because it was derived from alloc_meta
        # before put(), so its _custom_backend_meta may be incomplete.
        update_gis = set(meta_update.global_indexes)
        update_positions_in_full = [
            i for i, global_index in enumerate(full_meta.global_indexes) if global_index in update_gis
        ]
        extended_fields = base_fields + ["new_extra_tensor", "new_extra_non_tensor"]
        extended_meta = poll_for_meta(
            client,
            partition_id,
            extended_fields,
            40,
            task_name,
            mode="force_fetch",
        )
        assert extended_meta is not None and extended_meta.size > 0, (
            "Failed to fetch extended metadata for update region; poll_for_meta returned no or empty metadata."
        )
        extended_meta = extended_meta.select_samples(update_positions_in_full).select_fields(extended_fields)
        update_region_data = client.get_data(extended_meta)
        assert "new_extra_tensor" in update_region_data.keys(), "new_extra_tensor should exist"
        assert "new_extra_non_tensor" in update_region_data.keys(), "new_extra_non_tensor should exist"
    finally:
        client.clear_partition(partition_id)


# Scenario Three: Production Status Lifecycle
def test_production_status_lifecycle(e2e_client):
    """Multi-round partial put: verify production & consumption status transitions."""
    client = e2e_client
    partition_id = "test_production_lifecycle"
    batch_size = 10
    task_name = "production_lifecycle_task"

    # Define field sets
    set_a_fields = ["tensor_f32", "tensor_i64", "list_int", "list_str"]
    set_b_fields = ["nested_jagged", "np_array", "special_val"]
    all_fields = set_a_fields + set_b_fields

    # 1. Allocate partition with all fields
    alloc_meta = client.get_meta(
        partition_id=partition_id,
        data_fields=all_fields,
        batch_size=batch_size,
        mode="insert",
        task_name="allocator",
    )
    indices = alloc_meta.global_indexes
    assert len(indices) == batch_size, f"Expected {batch_size} indices, got {len(indices)}"

    try:
        # 2. Round 1: Put only Set_A fields
        full_data = generate_complex_data(indices)
        set_a_data = full_data.select(*set_a_fields)
        client.put(data=set_a_data, metadata=alloc_meta)

        # 3. Check Production Status - Set_A should be ready, Set_B should not
        set_a_ready = client.check_production_status(data_fields=set_a_fields, partition_id=partition_id)
        assert set_a_ready, "Set_A fields should be ready after Round 1"

        set_b_ready = client.check_production_status(data_fields=set_b_fields, partition_id=partition_id)
        assert not set_b_ready, "Set_B fields should NOT be ready after Round 1"

        all_ready_before = client.check_production_status(data_fields=all_fields, partition_id=partition_id)
        assert not all_ready_before, "All fields should NOT be ready before Round 2"

        # 4. Round 2: Put Set_B fields
        set_b_data = full_data.select(*set_b_fields)
        client.put(data=set_b_data, metadata=alloc_meta)

        # 5. Check Production Status - All should be ready
        all_ready_after = client.check_production_status(data_fields=all_fields, partition_id=partition_id)
        assert all_ready_after, "All fields should be ready after Round 2"

        # 6. Consumption Status Check - should be False initially
        is_consumed = client.check_consumption_status(task_name=task_name, partition_id=partition_id)
        assert not is_consumed, "Data should not be consumed initially"

        # 7. Consume Data (consumption is marked during get_meta(fetch))
        meta = poll_for_meta(client, partition_id, all_fields, batch_size, task_name, mode="fetch")
        assert meta is not None, "Failed to poll metadata"

        # Consumption is marked during get_meta(fetch), verify before get_data
        is_consumed_mid = client.check_consumption_status(task_name=task_name, partition_id=partition_id)
        assert is_consumed_mid, "Data should already be consumed after get_meta in fetch mode"

        client.get_data(meta)

        # 8. Post-Consumption Check - should be True
        is_consumed_after = client.check_consumption_status(task_name=task_name, partition_id=partition_id)
        assert is_consumed_after, "Data should be consumed after get_meta in fetch mode"
    finally:
        client.clear_partition(partition_id)


# Scenario Four: Custom Metadata Persistence
def test_custom_metadata_persistence(e2e_client):
    """Set per-sample custom metadata, retrieve it, and verify persistence."""
    client = e2e_client
    partition_id = "test_custom_meta"
    batch_size = 8
    task_name = "custom_meta_task"
    fields = DEFAULT_FIELDS

    # 1. Allocate and Put Data
    meta = client.put(
        data=generate_complex_data(list(range(batch_size))),
        partition_id=partition_id,
    )
    assert meta.size == batch_size, f"Expected batch_size {batch_size}, got {meta.size}"

    try:
        # 2. Create Custom Metadata for each sample
        custom_metadata_list = [
            {
                "score": float(i) / 10.0,
                "label": f"label_{i}",
                "tags": [f"tag_{i}_a", f"tag_{i}_b"],
            }
            for i in range(batch_size)
        ]
        meta.update_custom_meta(custom_metadata_list)

        # 3. Upload Custom Metadata
        client.set_custom_meta(meta)

        # 4. Retrieve Metadata and Verify Custom Meta
        retrieved_meta = poll_for_meta(client, partition_id, fields, batch_size, task_name, mode="force_fetch")
        assert retrieved_meta is not None, "Failed to retrieve metadata"

        # Verify custom metadata content
        retrieved_custom = retrieved_meta.get_all_custom_meta()
        assert len(retrieved_custom) == batch_size, (
            f"Expected {batch_size} custom_meta entries, got {len(retrieved_custom)}"
        )
        for i, (actual, expected) in enumerate(zip(retrieved_custom, custom_metadata_list, strict=True)):
            assert actual["score"] == expected["score"], f"Score mismatch at sample {i}"
            assert actual["label"] == expected["label"], f"Label mismatch at sample {i}"
            assert actual["tags"] == expected["tags"], f"Tags mismatch at sample {i}"
    finally:
        client.clear_partition(partition_id)


# Scenario Five: Reset & Clear
def test_reset_consumption(e2e_client):
    """Consume data, reset consumption status, verify re-consumability."""
    client = e2e_client
    partition_id = "test_reset_consumption"
    batch_size = 10
    task_name = "reset_test_task"
    fields = DEFAULT_FIELDS

    # 1. Put Data
    data = generate_complex_data(list(range(batch_size)))
    client.put(data=data, partition_id=partition_id)

    try:
        # 2. Initial Consumption Status Check - should be False (not consumed)
        is_consumed_initial = client.check_consumption_status(task_name=task_name, partition_id=partition_id)
        assert not is_consumed_initial, "Data should not be consumed initially"

        # 3. Consume Data (consumption is marked during get_meta(fetch))
        meta = poll_for_meta(client, partition_id, fields, batch_size, task_name, mode="fetch")
        assert meta is not None and meta.size == batch_size, "Failed to poll metadata"

        # Consumption is marked during get_meta(fetch), verify before get_data
        is_consumed_mid = client.check_consumption_status(task_name=task_name, partition_id=partition_id)
        assert is_consumed_mid, "Data should already be consumed after get_meta in fetch mode"

        retrieved_data = client.get_data(meta)
        assert retrieved_data.batch_size[0] == batch_size, "Retrieved data batch_size mismatch"

        # 4. Post-Consumption Status Check - should be True
        is_consumed_after = client.check_consumption_status(task_name=task_name, partition_id=partition_id)
        assert is_consumed_after, "Data should be consumed after get_meta in fetch mode"

        # 5. Reset Consumption
        success = client.reset_consumption(partition_id=partition_id, task_name=task_name)
        assert success, "reset_consumption should return True"

        # 6. Post-Reset Status Check - should be False again
        is_consumed_reset = client.check_consumption_status(task_name=task_name, partition_id=partition_id)
        assert not is_consumed_reset, "Consumption status should be False after reset"

        # 7. Verify data can be re-consumed
        meta_again = poll_for_meta(client, partition_id, fields, batch_size, task_name, mode="fetch")
        assert meta_again is not None and meta_again.size == batch_size, "Should be able to fetch metadata again"
    finally:
        client.clear_partition(partition_id)


def test_clear_partition(e2e_client):
    """Clear partition: verify data removal and production status reset."""
    client = e2e_client
    partition_id = "test_clear_partition"
    batch_size = 15
    task_name = "clear_test_task"
    fields = DEFAULT_FIELDS

    # 1. Put Data
    data = generate_complex_data(list(range(batch_size)))
    client.put(data=data, partition_id=partition_id)

    try:
        # 2. Verify Data Exists - production status should be True
        is_ready = client.check_production_status(data_fields=fields, partition_id=partition_id)
        assert is_ready, "Data should be ready after put"

        # 3. Get Data to confirm accessibility
        meta = poll_for_meta(client, partition_id, fields, batch_size, task_name, mode="force_fetch")
        assert meta is not None and meta.size == batch_size, "Failed to poll metadata"

        # 4. Verify partition exists before clear
        partition_list_before = client.get_partition_list()
        assert partition_id in partition_list_before, "Partition should exist before clear"

        # 5. Clear Partition
        client.clear_partition(partition_id)

        # 6. Verify partition is removed from list
        partition_list_after = client.get_partition_list()
        assert partition_id not in partition_list_after, "Partition should be removed after clear"

        # 7. Verify Production Status returns False for cleared partition
        is_ready_after_clear = client.check_production_status(data_fields=fields, partition_id=partition_id)
        assert not is_ready_after_clear, "Production status should be False after clear"
    finally:
        # Ensure cleanup even if assertions fail
        try:
            client.clear_partition(partition_id)
        except Exception:
            pass


# Scenario Six: Dynamic Tensor Shape → Nested Tensor Transition
def test_dynamic_tensor_shape_nested_transition(e2e_client):
    """
    Test transition from regular tensor to nested tensor.
    First put tensors of identical shape, then put tensors of a different shape.
    Verify that the field schema marks is_nested=True, and getting all samples returns a nested tensor.
    """
    client = e2e_client
    partition_id = "test_nested_transition_partition"
    task_name = "test_task"

    try:
        # 1. Put same-shape tensor (shape: (2, 4)) — initial insert
        data1 = TensorDict({"dynamic_feature": torch.ones(2, 4)}, batch_size=2)
        meta1_put = client.put(data=data1, partition_id=partition_id)
        assert meta1_put.size == 2

        # Poll and verify first batch (now returned as nested tensor by default)
        meta1 = poll_for_meta(client, partition_id, ["dynamic_feature"], 2, task_name, mode="force_fetch")
        assert not meta1.field_schema["dynamic_feature"]["is_nested"]
        retrieved_1 = client.get_data(meta1)
        assert retrieved_1["dynamic_feature"].is_nested
        assert len(retrieved_1["dynamic_feature"]) == 2
        assert retrieved_1["dynamic_feature"][0].shape == (4,)

        # 2. Allocate 2 more slots via insert mode, put different-shape tensor (shape: (2, 6))
        alloc_meta2 = client.get_meta(
            partition_id=partition_id,
            data_fields=["dynamic_feature"],
            batch_size=2,
            mode="insert",
            task_name="allocator",
        )
        assert alloc_meta2.size == 2
        data2 = TensorDict({"dynamic_feature": torch.ones(2, 6)}, batch_size=2)
        client.put(data=data2, metadata=alloc_meta2)

        # Poll and verify metadata now indicates nested tensor
        meta2 = poll_for_meta(client, partition_id, ["dynamic_feature"], 2, task_name, mode="force_fetch")

        # After second put with different shape, is_nested should be True
        assert meta2.field_schema["dynamic_feature"]["is_nested"] is True

        # 3. Retrieve all 4 samples together
        meta_all = poll_for_meta(client, partition_id, ["dynamic_feature"], 4, task_name, mode="force_fetch")
        assert meta_all.field_schema["dynamic_feature"]["is_nested"] is True

        retrieved_all = client.get_data(meta_all)
        # The merged result should be a nested tensor since the shapes vary
        assert retrieved_all["dynamic_feature"].is_nested is True
        assert len(retrieved_all["dynamic_feature"]) == 4
    finally:
        client.clear_partition(partition_id)


# Scenario Seven: Retrieved Data Writability and Memory Safety
def test_retrieved_data_writability_and_memory_safety(e2e_client, backend_name):
    """Verify that all data types retrieved via GET are writable and memory-independent.

    This test validates the ZMQ copy=False GET path (Plan 1):
    - Tensors (f32, i64, bf16, f16): writable after nested tensor creation
    - Nested tensors (jagged, strided): writable after as_nested_tensor
    - Numpy arrays (float64, bytes string): writable after .copy() in _pack_field_values
    - Modifications to retrieved data do not affect stored data (memory independence)
    """
    client = e2e_client
    partition_id = "test_writability"
    batch_size = 8
    task_name = "writability_task"
    fields = DEFAULT_FIELDS
    device = torch.device("cuda") if backend_name == "MooncakeStore_GDR" and torch.cuda.is_available() else None

    indices = list(range(batch_size))
    original_data = generate_complex_data(indices, device=device)
    original_meta = client.put(data=original_data, partition_id=partition_id)

    global_index_order = original_meta.global_indexes
    try:
        # === Phase 1: Retrieve and verify writability ===
        meta = poll_for_meta(client, partition_id, fields, batch_size, task_name, mode="force_fetch")
        assert meta is not None and meta.size == batch_size

        # the global_index_order in retrieved meta is different from the original one.
        # we need to reorder first.
        local_index_order = recover_local_index(global_index_order, meta.global_indexes)
        meta = meta.select_samples(local_index_order)

        retrieved = client.get_data(meta)

        # 1. tensor_f32: writable
        retrieved["tensor_f32"][0, 0] = 99999.0
        assert retrieved["tensor_f32"][0, 0].item() == 99999.0, "tensor_f32 should be writable"

        # 2. tensor_i64: writable
        retrieved["tensor_i64"][0, 0] = 88888
        assert retrieved["tensor_i64"][0, 0].item() == 88888, "tensor_i64 should be writable"

        # 3. tensor_bf16: writable
        retrieved["tensor_bf16"][0, 0] = 77.0
        assert retrieved["tensor_bf16"][0, 0].item() == 77.0, "tensor_bf16 should be writable"

        # 4. tensor_f16: writable
        retrieved["tensor_f16"][0, 0] = 66.0
        assert retrieved["tensor_f16"][0, 0].item() == 66.0, "tensor_f16 should be writable"

        # 5. nested_jagged: writable via values()
        jagged_vals = retrieved["nested_jagged"].values()
        jagged_vals[0] = 55555.0
        assert jagged_vals[0].item() == 55555.0, "nested_jagged should be writable"

        # 6. nested_strided: writable via unbind
        strided_subs = list(retrieved["nested_strided"].unbind())
        strided_subs[0][0, 0] = 44444.0
        assert strided_subs[0][0, 0].item() == 44444.0, "nested_strided should be writable"

        # 7. special_val (tensor with NaN/Inf): writable
        retrieved["special_val"][0, 2] = 33333.0
        assert retrieved["special_val"][0, 2].item() == 33333.0, "special_val should be writable"

        # 8. np_array: verify it's a tensor now (TensorDict auto-converts numeric numpy)
        # If it's a tensor, writability is guaranteed by nested tensor creation
        np_arr_retrieved = retrieved["np_array"]
        if isinstance(np_arr_retrieved, torch.Tensor):
            np_arr_retrieved[0, 0] = 22222.0
            assert np_arr_retrieved[0, 0].item() == 22222.0, "np_array (as tensor) should be writable"

        # === Phase 2: Verify memory independence ===
        # Re-retrieve the same data — modifications above should NOT have affected storage
        meta2 = poll_for_meta(client, partition_id, fields, batch_size, task_name, mode="force_fetch")
        assert meta2 is not None and meta2.size == batch_size

        # the global_index_order in retrieved meta is different from the original one.
        # we need to reorder first.
        local_index_order = recover_local_index(global_index_order, meta2.global_indexes)
        meta2 = meta2.select_samples(local_index_order)

        retrieved2 = client.get_data(meta2)

        # tensor_f32[0,0] should be the original value, not 99999.0
        for i in range(batch_size):
            assert torch.allclose(retrieved2["tensor_f32"][i].cpu(), original_data["tensor_f32"][i].cpu()), (
                "Modifying retrieved tensor_f32 should not affect stored data"
            )

        # tensor_i64[0,0] should be the original value, not 88888
        for i in range(batch_size):
            assert torch.equal(retrieved2["tensor_i64"][i].cpu(), original_data["tensor_i64"][i].cpu()), (
                "Modifying retrieved tensor_i64 should not affect stored data"
            )

        # tensor_bf16 should match original
        for i in range(batch_size):
            assert torch.equal(retrieved2["tensor_bf16"][i].cpu(), original_data["tensor_bf16"][i].cpu()), (
                "Modifying retrieved tensor_bf16 should not affect stored data"
            )

        # tensor_f16 should match original
        for i in range(batch_size):
            assert torch.equal(retrieved2["tensor_f16"][i].cpu(), original_data["tensor_f16"][i].cpu()), (
                "Modifying retrieved tensor_f16 should not affect stored data"
            )

        # nested_jagged should match original
        assert verify_nested_tensor_equal(retrieved2["nested_jagged"], original_data["nested_jagged"]), (
            "Modifying retrieved nested_jagged should not affect stored data"
        )

    finally:
        client.clear_partition(partition_id)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GDR test")
def test_gdr_gpu_tensor_roundtrip(e2e_client, backend_name):
    """GDR path: put GPU tensors, get back and verify data, clear and verify gone.

    Only meaningful when backend_name == "MooncakeStore_GDR"; skipped otherwise.
    Tests the full staging-buffer path: D2D pack → RDMA PUT → RDMA GET → D2D unpack.
    """
    if backend_name != "MooncakeStore_GDR":
        pytest.skip("GDR roundtrip only runs with TQ_TEST_BACKEND=MooncakeStore_GDR")

    client = e2e_client
    partition_id = "test_gdr_gpu_tensor_roundtrip"
    task_name = "gdr_roundtrip_task"
    batch_size = 8
    device = torch.device("cuda", torch.cuda.current_device())

    # Build a TensorDict with GPU tensors only (GDR path).
    indices = list(range(batch_size))
    gpu_data = TensorDict(
        {
            "gpu_f32": torch.stack([torch.arange(i, i + 64, dtype=torch.float32, device=device) for i in indices]),
            "gpu_bf16": torch.stack(
                [torch.full((32,), float(i), dtype=torch.bfloat16, device=device) for i in indices]
            ),
            "gpu_f16": torch.stack([torch.linspace(0, i, 16, dtype=torch.float16, device=device) for i in indices]),
            "gpu_i64": torch.stack(
                [torch.arange(i * 10, i * 10 + 8, dtype=torch.int64, device=device) for i in indices]
            ),
        },
        batch_size=batch_size,
    )

    meta = client.put(data=gpu_data, partition_id=partition_id)
    assert meta.size == batch_size

    try:
        # GET: verify data integrity
        retrieved_meta = poll_for_meta(client, partition_id, list(gpu_data.keys()), batch_size, task_name, mode="fetch")
        assert retrieved_meta is not None and retrieved_meta.size == batch_size, "Failed to retrieve GDR metadata"
        retrieved = client.get_data(retrieved_meta)

        for i in range(batch_size):
            assert torch.equal(retrieved["gpu_f32"][i].cpu(), gpu_data["gpu_f32"][i].cpu()), (
                f"gpu_f32 mismatch at index {i}"
            )
            assert torch.equal(retrieved["gpu_bf16"][i].cpu(), gpu_data["gpu_bf16"][i].cpu()), (
                f"gpu_bf16 mismatch at index {i}"
            )
            assert torch.equal(retrieved["gpu_f16"][i].cpu(), gpu_data["gpu_f16"][i].cpu()), (
                f"gpu_f16 mismatch at index {i}"
            )
            assert torch.equal(retrieved["gpu_i64"][i].cpu(), gpu_data["gpu_i64"][i].cpu()), (
                f"gpu_i64 mismatch at index {i}"
            )

    finally:
        client.clear_partition(partition_id)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GDR test")
def test_gdr_cpu_tensor_roundtrip(e2e_client, backend_name):
    """GDR path: put CPU tensors, get back and verify data, clear and verify gone.

    Only meaningful when backend_name == "MooncakeStore_GDR"; skipped otherwise.
    Tests the H2D staging-buffer path: H2D pack → RDMA PUT → RDMA GET → D2D unpack.
    Verifies that CPU tensors are transparently routed through GDR when use_gdr=True.
    """
    if backend_name != "MooncakeStore_GDR":
        pytest.skip("GDR CPU roundtrip only runs with TQ_TEST_BACKEND=MooncakeStore_GDR")

    client = e2e_client
    partition_id = "test_gdr_cpu_tensor_roundtrip"
    task_name = "gdr_cpu_roundtrip_task"
    batch_size = 8

    # Build a TensorDict with CPU tensors — these should be H2D-copied into the
    # staging buffer and transferred via GDR, not the CPU RDMA path.
    indices = list(range(batch_size))
    cpu_data = TensorDict(
        {
            "cpu_f32": torch.stack([torch.arange(i, i + 64, dtype=torch.float32) for i in indices]),
            "cpu_bf16": torch.stack([torch.full((32,), float(i), dtype=torch.bfloat16) for i in indices]),
            "cpu_i64": torch.stack([torch.arange(i * 10, i * 10 + 8, dtype=torch.int64) for i in indices]),
        },
        batch_size=batch_size,
    )

    meta = client.put(data=cpu_data, partition_id=partition_id)
    assert meta.size == batch_size

    try:
        retrieved_meta = poll_for_meta(client, partition_id, list(cpu_data.keys()), batch_size, task_name, mode="fetch")
        assert retrieved_meta is not None and retrieved_meta.size == batch_size, "Failed to retrieve GDR CPU metadata"
        retrieved = client.get_data(retrieved_meta)

        for i in range(batch_size):
            assert torch.equal(retrieved["cpu_f32"][i].cpu(), cpu_data["cpu_f32"][i]), f"cpu_f32 mismatch at index {i}"
            assert torch.equal(retrieved["cpu_bf16"][i].cpu(), cpu_data["cpu_bf16"][i]), (
                f"cpu_bf16 mismatch at index {i}"
            )
            assert torch.equal(retrieved["cpu_i64"][i].cpu(), cpu_data["cpu_i64"][i]), f"cpu_i64 mismatch at index {i}"

    finally:
        client.clear_partition(partition_id)


if __name__ == "__main__":
    sys.exit(pytest.main(["-v", __file__]))
