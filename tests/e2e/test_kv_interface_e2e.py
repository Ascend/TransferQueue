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

"""End-to-end tests for KV interface in transfer_queue.interface.

This test module validates the KV interface functionality by:
1. Using external interfaces (kv_put, kv_batch_put, kv_batch_get, kv_list, kv_clear) for read/write
2. Verifying correctness by calling TransferQueueController's internal methods directly
"""

import asyncio
import logging
import os

import pytest
import ray
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorStack, TensorDict

import transfer_queue as tq
from transfer_queue.controller import PUBLIC_PARTITION
from transfer_queue.metadata import BatchMeta


class TQAPIWrapper:
    """Wrapper that routes kv_* calls to sync or async interface based on use_async flag."""

    def __init__(self, use_async: bool):
        self.use_async = use_async

    def __getattr__(self, name):
        if name.startswith("kv_"):
            if self.use_async:
                async_func = getattr(tq, f"async_{name}")
                return lambda *args, **kwargs: asyncio.run(async_func(*args, **kwargs))
            else:
                return getattr(tq, name)
        # For non-kv_ attributes (init, close), pass through directly
        return getattr(tq, name)


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def tq_api(request):
    """Returns a unified TQ API handle that routes to sync or async interface.

    When use_async=False (sync mode), calls tq.kv_* directly.
    When use_async=True (async mode), calls tq.async_kv_* via asyncio.run().
    """
    return TQAPIWrapper(use_async=request.param)


# Configure Ray for tests
os.environ["RAY_DEDUP_LOGS"] = "0"

# Backend configurations for E2E tests
# Adjust values for GitHub CI environment (smaller memory footprint)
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
                # Reduced memory sizes for CI/testing environment
                "global_segment_size": 134217728,  # 128MB
                "local_buffer_size": 134217728,  # 128MB
                "metadata_server": os.environ.get("TQ_MOONCAKE_METADATA_SERVER", "localhost:50050"),
                "master_server_address": os.environ.get("TQ_MOONCAKE_MASTER_SERVER", "localhost:50051"),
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
}


@pytest.fixture(scope="module")
def ray_init():
    """Initialize Ray for the test module."""
    if not ray.is_initialized():
        ray.init(namespace="TestKVInterfaceE2E")
    yield
    if ray.is_initialized():
        ray.shutdown()


@pytest.fixture(scope="module")
def backend_name():
    """Get the backend name from environment variable.

    Environment variables:
        TQ_TEST_BACKEND: Backend name (SimpleStorage, SimpleStorage_MooncakeTE, SimpleStorage_NIXL,
            MooncakeStore, or Yuanrong)

    To run tests for a specific backend:
        TQ_TEST_BACKEND=SimpleStorage pytest tests/e2e/test_kv_interface_e2e.py
        TQ_TEST_BACKEND=SimpleStorage_MooncakeTE pytest tests/e2e/test_kv_interface_e2e.py
        TQ_TEST_BACKEND=SimpleStorage_NIXL pytest tests/e2e/test_kv_interface_e2e.py
        TQ_TEST_BACKEND=MooncakeStore pytest tests/e2e/test_kv_interface_e2e.py
        TQ_TEST_BACKEND=Yuanrong pytest tests/e2e/test_kv_interface_e2e.py
    """
    return os.environ.get("TQ_TEST_BACKEND", "SimpleStorage")


@pytest.fixture(scope="module")
def tq_system(ray_init, backend_name):
    """Initialize TransferQueue system for the test module.

    Args:
        ray_init: Ray cluster fixture
        backend_name: Backend name from TQ_TEST_BACKEND env var
    """
    if backend_name not in BACKEND_CONFIGS:
        raise ValueError(f"Unknown backend: {backend_name}. Available: {list(BACKEND_CONFIGS.keys())}")

    config = BACKEND_CONFIGS[backend_name]
    tq.init(OmegaConf.create(config))
    yield
    tq.close()


@pytest.fixture
def controller(tq_system):
    """Get the TransferQueueController actor for direct verification."""
    controller = ray.get_actor("TransferQueueController", namespace="transfer_queue")
    yield controller


@pytest.fixture(autouse=True)
def cleanup_partition(controller):
    """Cleanup partition after each test."""
    yield
    try:
        partition_ids = ray.get(controller.list_partitions.remote())
        for partition_id in partition_ids:
            ray.get(controller.clear_partition.remote(partition_id))
    except Exception:
        pass


def get_controller_partition(controller, partition_id: str):
    """Get partition snapshot from controller for verification."""
    return ray.get(controller.get_partition_snapshot.remote(partition_id))


def assert_tensor_equal(tensor_a, tensor_b, msg=""):
    """Assert two tensors are equal, handling nested vs dense comparisons."""
    if (isinstance(tensor_a, torch.Tensor) and tensor_a.is_nested) or (
        isinstance(tensor_b, torch.Tensor) and tensor_b.is_nested
    ):
        seq_a = list(tensor_a)
        seq_b = list(tensor_b)
        assert len(seq_a) == len(seq_b), f"{msg} Length mismatch: {len(seq_a)} vs {len(seq_b)}"
        for t1, t2 in zip(seq_a, seq_b, strict=True):
            assert torch.equal(t1, t2), f"{msg} Tensors are not equal: {tensor_a} vs {tensor_b}"
    else:
        assert torch.equal(tensor_a, tensor_b), f"{msg} Tensors are not equal: {tensor_a} vs {tensor_b}"


def assert_payload_removed(client, metadata, backend_name):
    # Check each field separately so a missing field cannot hide another field's leaked payload.
    for field in metadata.field_names:
        selected = metadata.select_fields([field])
        with pytest.raises((KeyError, RuntimeError), match="Key not found" if backend_name == "Yuanrong" else None):
            client.get_data(selected)


def assert_tensor_close(tensor_a, tensor_b, rtol=1e-5, atol=1e-8, msg=""):
    """Assert two tensors are close, handling nested vs dense comparisons."""
    if (isinstance(tensor_a, torch.Tensor) and tensor_a.is_nested) or (
        isinstance(tensor_b, torch.Tensor) and tensor_b.is_nested
    ):
        seq_a = list(tensor_a)
        seq_b = list(tensor_b)
        assert len(seq_a) == len(seq_b), f"{msg} Length mismatch: {len(seq_a)} vs {len(seq_b)}"
        for t1, t2 in zip(seq_a, seq_b, strict=True):
            assert torch.allclose(t1, t2, rtol=rtol, atol=atol), f"{msg} Tensors are not close"
    else:
        assert torch.allclose(tensor_a, tensor_b, rtol=rtol, atol=atol), f"{msg} Tensors are not close"


def assert_nested_tensor_equal(nested_a, nested_b, msg=""):
    """Assert two nested (jagged) tensors are equal component-wise."""
    components_a = list(nested_a)
    components_b = list(nested_b)
    assert len(components_a) == len(components_b), f"{msg} Length mismatch: {len(components_a)} vs {len(components_b)}"
    for i, (a, b) in enumerate(zip(components_a, components_b, strict=True)):
        assert torch.equal(a, b), f"{msg} Component {i} not equal: {a} vs {b}"


class TestRayWorkerKVInterfaceE2E:
    @pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
    def test_kv_api_inside_remote_worker(self, tq_system, use_async):
        # Pytest test modules are not importable on Ray workers, so keep this local
        # and let cloudpickle serialize the function by value.
        @ray.remote
        def run_kv_api_in_worker(partition_id: str, key: str, use_async: bool) -> dict:
            import asyncio

            import torch

            import transfer_queue as tq

            tq.init()

            def call(api_name, *args, **kwargs):
                api = getattr(tq, f"async_{api_name}" if use_async else api_name)
                result = api(*args, **kwargs)
                return asyncio.run(result) if use_async else result

            meta = call(
                "kv_put",
                key=key,
                partition_id=partition_id,
                fields={"data": torch.tensor([1, 2, 3])},
                tag={"source": "ray_worker"},
            )
            data = call("kv_batch_get", keys=key, partition_id=partition_id)
            keys_before_clear = call("kv_list", partition_id=partition_id)
            call("kv_clear", keys=key, partition_id=partition_id)
            keys_after_clear = call("kv_list", partition_id=partition_id)

            return {
                "fields": meta.fields,
                "data": list(data["data"])[0].tolist(),
                "listed_before_clear": key in keys_before_clear.get(partition_id, {}),
                "listed_after_clear": key in keys_after_clear.get(partition_id, {}),
            }

        mode = "async" if use_async else "sync"
        result = ray.get(
            run_kv_api_in_worker.remote(
                partition_id=f"ray_worker_{mode}_partition",
                key=f"ray_worker_{mode}_key",
                use_async=use_async,
            ),
            timeout=60,
        )

        assert result["fields"] == ["data"]
        assert result["data"] == [1, 2, 3]
        assert result["listed_before_clear"] is True
        assert result["listed_after_clear"] is False


class TestKVPutE2E:
    """End-to-end tests for kv_put functionality."""

    def test_kv_put_with_dict_fields(self, controller, tq_api):
        """Test kv_put with dict fields (auto-converted to TensorDict)."""
        partition_id = "test_partition"
        key = "sample_0"

        # Put with dict fields - will be auto-unsqueezed
        tq_api.kv_put(
            key=key, partition_id=partition_id, fields={"data": torch.tensor([1, 2, 3, 4])}, tag={"type": "dict_test"}
        )

        # Verify - retrieved data will have batch dimension
        retrieved = tq_api.kv_batch_get(keys=key, partition_id=partition_id)
        expected = torch.tensor([[1, 2, 3, 4]])  # unsqueezed
        assert_tensor_equal(retrieved["data"], expected)

        tq_api.kv_clear(keys=key, partition_id=partition_id)

    def test_kv_put_with_tensordict_fields(self, controller, tq_api):
        """Test kv_put with tensordict fields."""
        partition_id = "test_partition"
        key = "sample_1"

        tensordict_data = TensorDict(
            {
                "input_ids": torch.tensor([[1, 2, 3, 4]]),
            },
            batch_size=1,
        )
        # Put with dict fields - will be auto-unsqueezed
        tq_api.kv_put(key=key, partition_id=partition_id, fields=tensordict_data, tag={"type": "tensordict_test"})

        # Verify - retrieved data will have batch dimension
        retrieved = tq_api.kv_batch_get(keys=key, partition_id=partition_id)
        expected = torch.tensor([[1, 2, 3, 4]])  # unsqueezed
        assert_tensor_equal(retrieved["input_ids"], expected)

        tq_api.kv_clear(keys=key, partition_id=partition_id)

    def test_kv_put_single_sample_with_fields_and_tag(self, controller, tq_api):
        """Test putting a single sample with fields and tag."""
        partition_id = "test_partition"
        key = "sample_2"
        # Use 1D tensors - kv_put with dict will auto-unsqueeze to add batch dimension
        input_ids = torch.tensor([1, 2, 3])
        attention_mask = torch.ones(3)
        tag = {"global_steps": 0, "status": "running"}

        # Put data using interface
        tq_api.kv_put(
            key=key,
            partition_id=partition_id,
            fields={"input_ids": input_ids, "attention_mask": attention_mask},
            tag=tag,
        )

        # Verify via controller internal state
        partition = get_controller_partition(controller, partition_id)
        assert partition is not None, "Partition should exist"

        # Check key->global_index mapping
        assert key in partition.keys_mapping, f"Key {key} should be in keys_mapping"
        global_idx = partition.keys_mapping[key]
        assert global_idx in partition.global_indexes, f"Global index {global_idx} should be in global_indexes"

        # Check custom_meta (tag)
        assert global_idx in partition.custom_meta, f"Custom meta should exist for global index {global_idx}"
        assert partition.custom_meta[global_idx]["global_steps"] == 0
        assert partition.custom_meta[global_idx]["status"] == "running"

        # Check production status - fields should be marked as produced
        assert "input_ids" in partition.field_name_mapping, "input_ids field should be registered"
        assert "attention_mask" in partition.field_name_mapping, "attention_mask field should be registered"
        input_ids_col_idx = partition.field_name_mapping["input_ids"]
        assert partition.production_status[global_idx, input_ids_col_idx] == 1, "input_ids should be marked as produced"

        # Retrieve and verify data via kv_batch_get - tensors will have batch dimension
        retrieved = tq_api.kv_batch_get(keys=key, partition_id=partition_id)
        assert "input_ids" in retrieved.keys()
        assert "attention_mask" in retrieved.keys()
        # After unsqueeze, tensors become 2D [batch_size=1, original_size]
        expected_input_ids = input_ids.unsqueeze(0)
        expected_attention_mask = attention_mask.unsqueeze(0)
        assert_tensor_equal(retrieved["input_ids"], expected_input_ids)
        assert_tensor_equal(retrieved["attention_mask"], expected_attention_mask)

        tq_api.kv_clear(keys=key, partition_id=partition_id)

    def test_kv_put_update_tag_only(self, controller, tq_api):
        """Test updating only tag without providing fields."""
        partition_id = "test_partition"
        key = "sample_3"

        # First put with fields - use TensorDict as another example
        single_data = TensorDict({"value": torch.tensor([[10]])}, batch_size=1)
        tq_api.kv_put(key=key, partition_id=partition_id, fields=single_data, tag={"version": 1})

        # Update only tag
        new_tag = {"version": 2, "status": "updated"}
        tq_api.kv_put(key=key, partition_id=partition_id, fields=None, tag=new_tag)

        # Verify via controller
        partition = get_controller_partition(controller, partition_id)
        global_idx = partition.keys_mapping[key]
        assert partition.custom_meta[global_idx]["version"] == 2
        assert partition.custom_meta[global_idx]["status"] == "updated"

        # Data should still be accessible
        retrieved = tq_api.kv_batch_get(keys=key, partition_id=partition_id)
        assert_tensor_equal(retrieved["value"], torch.tensor([[10]]))

        tq_api.kv_clear(keys=key, partition_id=partition_id)

    def test_kv_put_partial_update(self, controller, tq_api):
        """Test adding new fields to existing sample."""
        partition_id = "test_partition"
        key = "sample_4"

        # First put initial data
        initial_data = TensorDict(
            {
                "input_ids": torch.tensor([[1, 2, 3, 4]]),
            },
            batch_size=1,
        )
        tq_api.kv_put(key=key, partition_id=partition_id, fields=initial_data, tag={"v": 1})

        # Add new fields to subset of keys
        new_fields = TensorDict(
            {
                "response": torch.tensor([[5, 6]]),
            },
            batch_size=1,
        )
        tq_api.kv_put(key=key, partition_id=partition_id, fields=new_fields, tag={"v": 2})

        # Verify via controller - only keys[1] should have response field
        partition = get_controller_partition(controller, partition_id)
        global_idx = partition.keys_mapping[key]

        # Check that fields were added
        assert "response" in partition.field_name_mapping
        response_col_idx = partition.field_name_mapping["response"]

        # key should have response marked as produced
        assert partition.production_status[global_idx, response_col_idx] == 1, "Key should have response"

        tq_api.kv_clear(keys=key, partition_id=partition_id)

    def test_kv_put_returns_cumulative_fields(self, controller, tq_api):
        """Test that kv_put returns KVBatchMeta with cumulative fields (previous + new)."""
        partition_id = "test_partition"
        key = "sample_cumulative"

        # First put: only input_ids
        first_data = TensorDict(
            {
                "input_ids": torch.tensor([[1, 2, 3]]),
            },
            batch_size=1,
        )
        first_meta = tq_api.kv_put(key=key, partition_id=partition_id, fields=first_data, tag={"step": 1})

        # Verify first meta contains only input_ids
        assert first_meta.fields is not None
        assert "input_ids" in first_meta.fields
        assert len(first_meta.fields) == 1

        # Second put: add attention_mask
        second_data = TensorDict(
            {
                "attention_mask": torch.tensor([[1, 1, 1]]),
            },
            batch_size=1,
        )
        second_meta = tq_api.kv_put(key=key, partition_id=partition_id, fields=second_data, tag={"step": 2})

        # Verify second meta contains BOTH previous (input_ids) and new (attention_mask) fields
        assert second_meta.fields is not None
        assert "input_ids" in second_meta.fields, "Previous field 'input_ids' should be in returned fields"
        assert "attention_mask" in second_meta.fields, "New field 'attention_mask' should be in returned fields"
        assert len(second_meta.fields) == 2, f"Expected 2 fields, got {second_meta.fields}"

        # Third put: add response field
        third_data = TensorDict(
            {
                "response": torch.tensor([[10, 20]]),
            },
            batch_size=1,
        )
        third_meta = tq_api.kv_put(key=key, partition_id=partition_id, fields=third_data, tag={"step": 3})

        # Verify third meta contains ALL three fields
        assert third_meta.fields is not None
        assert "input_ids" in third_meta.fields, "Previous field 'input_ids' should still be present"
        assert "attention_mask" in third_meta.fields, "Previous field 'attention_mask' should still be present"
        assert "response" in third_meta.fields, "New field 'response' should be present"
        assert len(third_meta.fields) == 3, f"Expected 3 fields, got {third_meta.fields}"

        tq_api.kv_clear(keys=key, partition_id=partition_id)

    def test_kv_put_can_retry_after_dtype_rejection(self, tq_api):
        partition_id = "test_partition"
        tq_api.kv_put(key="float_x", partition_id=partition_id, fields={"x": torch.tensor([1.0, 2.0])})

        with pytest.raises(RuntimeError, match=r"Field 'x' dtype mismatch: torch.float32 != torch.int64"):
            tq_api.kv_put(key="int_x", partition_id=partition_id, fields={"x": torch.tensor([3, 4])})

        stored = tq_api.kv_batch_get(keys="float_x", partition_id=partition_id, select_fields="x")
        assert_tensor_equal(stored["x"][0], torch.tensor([1.0, 2.0]))

        tq_api.kv_put(key="int_x", partition_id=partition_id, fields={"x": torch.tensor([3.0, 4.0])})
        stored = tq_api.kv_batch_get(keys="int_x", partition_id=partition_id, select_fields="x")
        assert_tensor_equal(stored["x"][0], torch.tensor([3.0, 4.0]))
        tq_api.kv_clear(keys=["float_x", "int_x"], partition_id=partition_id)

    def test_rejected_overwrite_stays_readable_until_corrected(self, tq_api, backend_name):
        if not backend_name.startswith("SimpleStorage"):
            pytest.skip("Reading the overwritten value with stale dtype metadata depends on the backend")

        partition_id = "test_partition"
        tq_api.kv_put(key="a", partition_id=partition_id, fields={"x": torch.tensor([1.0, 2.0])})
        with pytest.raises(RuntimeError, match="dtype mismatch"):
            tq_api.kv_put(key="a", partition_id=partition_id, fields={"x": torch.tensor([3, 4])})

        stored = tq_api.kv_batch_get(keys="a", partition_id=partition_id, select_fields="x")
        assert stored["x"][0].dtype == torch.int64
        assert_tensor_equal(stored["x"][0], torch.tensor([3, 4]))

        tq_api.kv_put(key="a", partition_id=partition_id, fields={"x": torch.tensor([5.0, 6.0])})
        stored = tq_api.kv_batch_get(keys="a", partition_id=partition_id, select_fields="x")
        assert stored["x"][0].dtype == torch.float32
        assert_tensor_equal(stored["x"][0], torch.tensor([5.0, 6.0]))
        tq_api.kv_clear(keys="a", partition_id=partition_id)

    def test_notify_for_a_cleared_partition_warns_instead_of_raising(self, tq_system, caplog):
        # A writer that finishes after its partition was cleared must not fail.
        manager = tq.get_client().storage_manager
        schema = {"x": {"dtype": torch.float32, "shape": (2,), "is_nested": False, "is_non_tensor": False}}
        with caplog.at_level(logging.WARNING):
            assert asyncio.run(manager.notify_data_update("no_such_partition", [0], schema)) is False
        assert "no longer exists" in caplog.text


class TestKVBatchPutE2E:
    """End-to-end tests for kv_batch_put functionality."""

    def test_tags_only_rows_keep_tags_when_payload_arrives(self, tq_api):
        """Publishing payload after tags must retain the existing row metadata."""
        keys = ["pending_0", "pending_1"]
        tags = [{"length": 2}, {"length": 3}]
        tq_api.kv_batch_put(keys, "pending", tags=tags)
        assert tq_api.kv_list("pending")["pending"] == dict(zip(keys, tags, strict=True))
        assert tq.get_client().get_meta(["tokens"], 2, "pending", task_name="consumer").size == 0

        fields = TensorDict({"tokens": torch.tensor([[1, 2], [3, 4]])}, [2])
        tq_api.kv_batch_put(keys, "pending", fields)
        assert tq_api.kv_list("pending")["pending"] == dict(zip(keys, tags, strict=True))
        ready = tq.get_client().get_meta(["tokens"], 2, "pending", task_name="consumer")
        assert ready.size == 2
        assert ready.custom_meta == tags
        assert_tensor_equal(tq_api.kv_batch_get(keys, "pending")["tokens"], fields["tokens"])
        tq_api.kv_clear(keys, "pending")

    def test_kv_batch_put_multiple_samples(self, controller, tq_api):
        """Test batch putting multiple samples."""
        partition_id = "test_partition"
        keys = ["batch_0", "batch_1", "batch_2", "batch_3"]
        batch_input_ids = torch.tensor(
            [
                [4, 5, 6],
                [7, 8, 9],
                [10, 11, 12],
                [13, 14, 15],
            ]
        )
        batch_attention_mask = torch.ones_like(batch_input_ids)

        fields = TensorDict(
            {
                "input_ids": batch_input_ids,
                "attention_mask": batch_attention_mask,
            },
            batch_size=4,
        )

        tags = [{"idx": i, "batch": True} for i in range(4)]

        # Batch put using interface
        tq_api.kv_batch_put(keys=keys, partition_id=partition_id, fields=fields, tags=tags)

        # Verify via controller
        partition = get_controller_partition(controller, partition_id)
        assert partition is not None

        # All keys should be registered
        for key in keys:
            assert key in partition.keys_mapping, f"Key {key} should be in keys_mapping"

        # Verify tags
        for i, key in enumerate(keys):
            global_idx = partition.keys_mapping[key]
            assert partition.custom_meta[global_idx]["idx"] == i
            assert partition.custom_meta[global_idx]["batch"] is True

        # Verify all data via kv_batch_get
        retrieved = tq_api.kv_batch_get(keys=keys, partition_id=partition_id)
        assert_tensor_equal(retrieved["input_ids"], batch_input_ids)
        assert_tensor_equal(retrieved["attention_mask"], batch_attention_mask)

        tq_api.kv_clear(keys=keys, partition_id=partition_id)

    def test_kv_batch_put_partial_update(self, controller, tq_api):
        """Test adding new fields to existing samples."""
        partition_id = "test_partition"
        keys = ["partial_0", "partial_1"]

        # First put initial data
        initial_data = TensorDict(
            {
                "input_ids": torch.tensor([[1, 2], [3, 4]]),
            },
            batch_size=2,
        )
        tq_api.kv_batch_put(keys=keys, partition_id=partition_id, fields=initial_data, tags=[{"v": 1}, {"v": 1}])

        # Add new fields to subset of keys
        new_fields = TensorDict(
            {
                "response": torch.tensor([[5, 6]]),  # Only for 1 sample
            },
            batch_size=1,
        )
        tq_api.kv_batch_put(keys=[keys[1]], partition_id=partition_id, fields=new_fields, tags=[{"v": 2}])

        # Verify via controller - only keys[1] should have response field
        partition = get_controller_partition(controller, partition_id)
        global_idx_1 = partition.keys_mapping[keys[1]]

        # Check that fields were added
        assert "response" in partition.field_name_mapping
        response_col_idx = partition.field_name_mapping["response"]

        # keys[0] should NOT have response marked as produced
        global_idx_0 = partition.keys_mapping[keys[0]]
        assert partition.production_status[global_idx_0, response_col_idx] == 0, "Keys[0] should not have response"

        # keys[1] should have response marked as produced
        assert partition.production_status[global_idx_1, response_col_idx] == 1, "Keys[1] should have response"

        tq_api.kv_clear(keys=keys, partition_id=partition_id)

    def test_kv_batch_put_returns_cumulative_fields(self, controller, tq_api):
        """Test that kv_batch_put returns KVBatchMeta with cumulative fields (previous + new)."""
        partition_id = "test_partition"
        keys = ["batch_cumulative_0", "batch_cumulative_1"]

        # First batch put: only input_ids
        first_data = TensorDict(
            {
                "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
            },
            batch_size=2,
        )
        first_meta = tq_api.kv_batch_put(
            keys=keys, partition_id=partition_id, fields=first_data, tags=[{"step": 1}, {"step": 1}]
        )

        # Verify first meta contains only input_ids
        assert first_meta.fields is not None
        assert "input_ids" in first_meta.fields
        assert len(first_meta.fields) == 1

        # Second batch put: add attention_mask for both keys
        second_data = TensorDict(
            {
                "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 1]]),
            },
            batch_size=2,
        )
        second_meta = tq_api.kv_batch_put(
            keys=keys, partition_id=partition_id, fields=second_data, tags=[{"step": 2}, {"step": 2}]
        )

        # Verify second meta contains BOTH previous (input_ids) and new (attention_mask) fields
        assert second_meta.fields is not None
        assert "input_ids" in second_meta.fields, "Previous field 'input_ids' should be in returned fields"
        assert "attention_mask" in second_meta.fields, "New field 'attention_mask' should be in returned fields"
        assert len(second_meta.fields) == 2, f"Expected 2 fields, got {second_meta.fields}"

        tq_api.kv_clear(keys=keys, partition_id=partition_id)

    def test_kv_batch_put_rejects_duplicate_keys_before_writing(self, controller, tq_api):
        partition_id = "test_partition"
        fields = TensorDict({"x": torch.tensor([[1], [2]])}, batch_size=2)

        with pytest.raises(ValueError, match=r"keys must be unique, got duplicates: \['dup_put'\]"):
            tq_api.kv_batch_put(keys=["dup_put", "dup_put"], partition_id=partition_id, fields=fields)

        assert "dup_put" not in tq_api.kv_list(partition_id=partition_id).get(partition_id, {})


class TestKVGetE2E:
    """End-to-end tests for kv_batch_get functionality."""

    def test_kv_batch_get_nested_tensor(self, controller, tq_api):
        """Read varying shapes and keep the field regular after clearing the larger shapes."""
        partition_id = "test_partition"
        keys = []
        data_list = []

        for i in range(1, 4):
            key = f"nested_tensor_{i}"
            keys.append(key)
            data = torch.randn(size=(i,))
            data_list.append(data)
            fields = TensorDict({"data": data.unsqueeze(0)}, batch_size=1)
            tq_api.kv_put(key=key, partition_id=partition_id, fields=fields, tag=None)

        retrieved = tq_api.kv_batch_get(keys=keys, partition_id=partition_id)

        assert_nested_tensor_equal(retrieved["data"], torch.nested.as_nested_tensor(data_list, layout=torch.jagged))

        tq_api.kv_clear(keys=keys[1:], partition_id=partition_id)
        tq_api.kv_put(key=keys[1], partition_id=partition_id, fields={"data": data_list[0]})
        field_meta = get_controller_partition(controller, partition_id).field_metadata["data"]
        assert field_meta.is_nested is False
        assert field_meta.shape == (1,)

        tq_api.kv_clear(keys=keys, partition_id=partition_id)

    def test_kv_batch_get_single_key(self, controller, tq_api):
        """Test getting data for a single key."""
        partition_id = "test_partition"
        key = "get_single"
        # Use TensorDict to avoid auto-unsqueeze issue with dict input
        expected_data = torch.tensor([[100, 200, 300]])
        fields = TensorDict({"data": expected_data}, batch_size=1)

        tq_api.kv_put(key=key, partition_id=partition_id, fields=fields, tag=None)

        retrieved = tq_api.kv_batch_get(keys=key, partition_id=partition_id)
        assert_tensor_equal(retrieved["data"], expected_data)

        tq_api.kv_clear(keys=key, partition_id=partition_id)

    @pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 2]], ids=["write_order", "reordered_duplicates"])
    def test_kv_batch_get_multiple_keys(self, controller, tq_api, order):
        """GET preserves requested order, including repeated keys."""
        partition_id = "test_partition"
        keys = ["get_multi_0", "get_multi_1", "get_multi_2"]
        expected_data = torch.tensor([[1, 2], [3, 4], [5, 6]])

        fields = TensorDict({"data": expected_data}, batch_size=3)
        tq_api.kv_batch_put(keys=keys, partition_id=partition_id, fields=fields, tags=[{}, {}, {}])

        retrieved = tq_api.kv_batch_get(keys=[keys[i] for i in order], partition_id=partition_id)
        assert_tensor_equal(retrieved["data"], expected_data[order])

        tq_api.kv_clear(keys=keys, partition_id=partition_id)

    def test_selective_get_preserves_detached_scalar_and_object_columns(self, tq_api):
        """Selecting mixed fields preserves scalar dtype and non-tensor values."""
        fields = TensorDict(
            {
                "tokens": torch.tensor([[1, 2], [3, 4]]),
                "length": torch.tensor([2, 3], dtype=torch.int32),
                "attributes": NonTensorStack({"images": ["image_a"], "size": 16}, {"images": [], "size": 0}),
            },
            batch_size=[2],
        )
        tq_api.kv_batch_put(["a", "b"], "mixed_fields", fields.detach())
        result = tq_api.kv_batch_get(["b", "a"], "mixed_fields", select_fields=["length", "attributes"])
        assert set(result.keys()) == {"length", "attributes"}
        assert result["length"].dtype == torch.int32
        assert [value.item() for value in result["length"]] == [3, 2]
        assert list(result["attributes"]) == [{"images": [], "size": 0}, {"images": ["image_a"], "size": 16}]
        tq_api.kv_clear(["a", "b"], "mixed_fields")

    def test_kv_batch_get_partial_keys(self, controller, tq_api):
        """Test getting data for partial keys."""
        partition_id = "test_partition"
        keys = ["get_multi_3", "get_multi_4", "get_multi_5"]
        partial_keys = ["get_multi_3", "get_multi_5"]
        input_data = torch.tensor([[1, 2], [3, 4], [5, 6]])
        nested_data = torch.nested.nested_tensor([[10, 11, 12], [20], [30, 31]])
        three_d_nested_data = torch.nested.nested_tensor(
            [[[10, 11], [12, 13]], [[20, 21], [22, 23]], [[30, 31], [32, 33]]]
        )
        expected_three_d_nested_data = [torch.tensor([[10, 11], [12, 13]]), torch.tensor([[30, 31], [32, 33]])]
        expected_data = torch.tensor([[1, 2], [5, 6]])
        expected_nested_data = [torch.tensor([10, 11, 12]), torch.tensor([30, 31])]

        fields = TensorDict(
            {"data": input_data, "nested_data": nested_data, "three_d_nested_data": three_d_nested_data}, batch_size=3
        )
        tq_api.kv_batch_put(keys=keys, partition_id=partition_id, fields=fields, tags=[{}, {}, {}])

        retrieved = tq_api.kv_batch_get(keys=partial_keys, partition_id=partition_id)
        assert_tensor_equal(retrieved["data"], expected_data)

        assert_nested_tensor_equal(retrieved["nested_data"], expected_nested_data)
        assert_nested_tensor_equal(retrieved["three_d_nested_data"], expected_three_d_nested_data)

        tq_api.kv_clear(keys=keys, partition_id=partition_id)

    def test_kv_batch_get_partial_fields(self, controller, tq_api):
        """Test getting only partial fields."""
        partition_id = "test_partition"
        key = "get_fields"
        # Use TensorDict to avoid auto-unsqueeze issue
        input_ids = torch.tensor([[1, 2, 3]])
        attention_mask = torch.ones(1, 3)
        response = torch.tensor([[10, 20]])

        fields = TensorDict(
            {"input_ids": input_ids, "attention_mask": attention_mask, "response": response}, batch_size=1
        )

        # Put all fields
        tq_api.kv_put(key=key, partition_id=partition_id, fields=fields, tag=None)

        # Get only input_ids
        retrieved = tq_api.kv_batch_get(keys=key, partition_id=partition_id, select_fields="input_ids")
        assert "input_ids" in retrieved.keys()
        assert "attention_mask" not in retrieved.keys()
        assert "response" not in retrieved.keys()
        assert_tensor_equal(retrieved["input_ids"], input_ids)

        # Get multiple specific fields
        retrieved = tq_api.kv_batch_get(keys=key, partition_id=partition_id, select_fields=["input_ids", "response"])
        assert "input_ids" in retrieved.keys()
        assert "response" in retrieved.keys()
        assert "attention_mask" not in retrieved.keys()
        assert_tensor_equal(retrieved["input_ids"], input_ids)
        assert_tensor_equal(retrieved["response"], response)

        tq_api.kv_clear(keys=key, partition_id=partition_id)

    def test_kv_batch_get_nonexistent_key(self, controller, tq_api):
        """Test that getting data for non-existent key returns empty result."""
        partition_id = "test_partition"

        # Try to get data for a key that doesn't exist - should return empty or raise error
        try:
            retrieved = tq_api.kv_batch_get(keys="nonexistent_key", partition_id=partition_id)
            # If it returns, it should be empty
            assert retrieved.batch_size[0] == 0
        except ValueError as e:
            # Or it might raise an error about keys not found
            assert "not found" in str(e).lower() or "empty" in str(e).lower()

    def test_kv_batch_get_raises_when_some_keys_are_missing(self, controller, tq_api):
        """A partial miss must not return fewer rows than keys."""
        partition_id = "test_partition"
        keys = ["partial_0", "partial_1"]
        fields = TensorDict({"x": torch.tensor([[1], [2]])}, batch_size=2)
        tq_api.kv_batch_put(keys=keys, partition_id=partition_id, fields=fields)

        with pytest.raises(ValueError, match=r"1 of 3 keys were not found in partition 'test_partition': \['absent'\]"):
            tq_api.kv_batch_get(keys=["partial_0", "absent", "partial_1"], partition_id=partition_id)

        tq_api.kv_clear(keys=keys, partition_id=partition_id)

    def test_kv_batch_get_data_parser_parses_each_field_with_per_key_args(self, tq_api, backend_name):
        if not backend_name.startswith("SimpleStorage"):
            pytest.skip("kv_batch_get data_parser is implemented only for SimpleStorage")

        partition_id = "test_partition"
        keys = ["parse_0", "parse_1", "parse_2"]
        input_ids = torch.tensor([[1, 2, 0, 0], [3, 4, 5, 0], [6, 0, 0, 0]])
        scores = torch.tensor([1.0, 2.0, 3.0])
        tq_api.kv_batch_put(
            keys=keys, partition_id=partition_id, fields=TensorDict({"input_ids": input_ids, "scores": scores}, 3)
        )

        def parse(data, args):
            data["input_ids"] = [ids[:n] for ids, n in zip(data["input_ids"], args, strict=True)]
            data["scores"] = [score * 10 for score in data["scores"]]
            return data

        retrieved = tq_api.kv_batch_get(keys=keys, partition_id=partition_id, data_parser=parse, parser_args=[2, 3, 1])
        assert_nested_tensor_equal(retrieved["input_ids"], [input_ids[0, :2], input_ids[1, :3], input_ids[2, :1]])
        assert_tensor_equal(retrieved["scores"], scores * 10)

        # A repeated key reads its own argument, and the keys after it keep theirs.
        retrieved = tq_api.kv_batch_get(
            keys=["parse_0", "parse_0", "parse_1"], partition_id=partition_id, data_parser=parse, parser_args=[1, 2, 3]
        )
        assert_nested_tensor_equal(retrieved["input_ids"], [input_ids[0, :1], input_ids[0, :2], input_ids[1, :3]])

        retrieved = tq_api.kv_batch_get(keys=keys, partition_id=partition_id)
        assert_tensor_equal(retrieved["input_ids"], input_ids)
        assert_tensor_equal(retrieved["scores"], scores)

        with pytest.raises(ValueError, match="2 entries for 3 samples"):
            tq_api.kv_batch_get(keys=keys, partition_id=partition_id, data_parser=parse, parser_args=[2, 3])
        with pytest.raises(ValueError, match="requires data_parser"):
            tq_api.kv_batch_get(keys=keys, partition_id=partition_id, parser_args=[2, 3, 1])
        with pytest.raises(ValueError, match="1 of 2 keys were not found"):
            tq_api.kv_batch_get(
                keys=["parse_0", "absent"], partition_id=partition_id, data_parser=parse, parser_args=[1, 1]
            )

        tq_api.kv_clear(keys=keys, partition_id=partition_id)


class TestKVBatchGetByMetaE2E:
    """End-to-end tests for kv_batch_get_by_meta functionality."""

    def test_async_metadata_roundtrip_preserves_order_and_in_place_updates(self):
        """Keys -> metadata -> appended fields -> keys retains row identity."""
        rows = [torch.arange(i + 1, dtype=torch.int64) + i * 10 for i in range(4)]
        keys = [f"sample_{i}" for i in range(4)]
        tags = [{"sample_id": i} for i in range(4)]
        tq.kv_batch_put(
            keys,
            "metadata_roundtrip",
            TensorDict({"tokens": torch.nested.as_nested_tensor(rows, layout=torch.jagged)}, [4]),
            tags=tags,
        )

        async def roundtrip():
            client = tq.get_client()
            order = [2, 0, 3, 1]
            ordered_keys = [keys[i] for i in order]
            meta = await client.async_kv_retrieve_meta(ordered_keys, "metadata_roundtrip", create=False)
            meta = meta.select_fields(["tokens"])
            meta.extra_info = {"step": 3}
            original_fields = meta.select_fields(["tokens"])
            assert meta.custom_meta == [tags[i] for i in order]
            selected = await client.async_get_data(meta)
            for actual, index in zip(selected["tokens"].unbind(), order, strict=True):
                torch.testing.assert_close(actual, rows[index])

            output_rows = [rows[i].float() / 10 for i in order]
            output = TensorDict(
                {"scores": torch.nested.as_nested_tensor(output_rows, layout=torch.jagged)}, batch_size=[4]
            )
            updated = await client.async_put(output, metadata=meta)
            assert updated is meta
            assert updated.extra_info == {"step": 3}
            assert updated.custom_meta == [tags[i] for i in order]
            assert set(updated.field_names) == {"tokens", "scores"}
            assert original_fields.field_names == ["tokens"]
            assert await client.async_kv_retrieve_keys(updated.global_indexes, "metadata_roundtrip") == ordered_keys
            result = await client.async_get_data(updated.select_fields(["scores"]))
            for actual, expected in zip(result["scores"].unbind(), output_rows, strict=True):
                torch.testing.assert_close(actual, expected)

        asyncio.run(roundtrip())
        tq.kv_clear(keys, "metadata_roundtrip")

    def test_kv_batch_get_by_meta_select_fields_override(self, controller, tq_api):
        """Test kv_batch_get_by_meta with select_fields to override meta.fields."""
        partition_id = "test_partition"
        keys = ["meta_override_0", "meta_override_1", "meta_override_2"]
        expected_input_ids = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        expected_attention_mask = torch.ones_like(expected_input_ids)
        expected_response = torch.tensor([[10, 20], [30, 40], [50, 60]])

        fields = TensorDict(
            {
                "input_ids": expected_input_ids,
                "attention_mask": expected_attention_mask,
                "response": expected_response,
            },
            batch_size=3,
        )
        tags = [{"idx": i} for i in range(3)]

        # Batch put all fields
        meta = tq_api.kv_batch_put(keys=keys, partition_id=partition_id, fields=fields, tags=tags)

        # Verify meta.fields contains all fields
        assert "input_ids" in meta.fields
        assert "attention_mask" in meta.fields
        assert "response" in meta.fields
        assert len(meta.fields) == 3

        # Retrieve using kv_batch_get_by_meta with select_fields override - only input_ids
        retrieved = tq_api.kv_batch_get_by_meta(meta, select_fields="input_ids")
        assert "input_ids" in retrieved.keys()
        assert "attention_mask" not in retrieved.keys()
        assert "response" not in retrieved.keys()
        assert_tensor_equal(retrieved["input_ids"], expected_input_ids)

        # Retrieve using kv_batch_get_by_meta with select_fields override - subset of fields
        retrieved = tq_api.kv_batch_get_by_meta(meta, select_fields=["attention_mask", "response"])
        assert "input_ids" not in retrieved.keys()
        assert "attention_mask" in retrieved.keys()
        assert "response" in retrieved.keys()
        assert_tensor_equal(retrieved["attention_mask"], expected_attention_mask)
        assert_tensor_equal(retrieved["response"], expected_response)

        # Retrieve without select_fields - should get all fields from meta
        retrieved = tq_api.kv_batch_get_by_meta(meta)
        assert "input_ids" in retrieved.keys()
        assert "attention_mask" in retrieved.keys()
        assert "response" in retrieved.keys()
        assert_tensor_equal(retrieved["input_ids"], expected_input_ids)
        assert_tensor_equal(retrieved["attention_mask"], expected_attention_mask)
        assert_tensor_equal(retrieved["response"], expected_response)

        tq_api.kv_clear(keys=keys, partition_id=partition_id)

    def test_kv_batch_get_by_meta_select_fields_invalid(self, controller, tq_api):
        """Test kv_batch_get_by_meta raises error when select_fields contains invalid field."""
        partition_id = "test_partition"
        keys = ["meta_invalid_0", "meta_invalid_1"]
        fields = TensorDict(
            {
                "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
            },
            batch_size=2,
        )

        meta = tq_api.kv_batch_put(keys=keys, partition_id=partition_id, fields=fields, tags=[{}, {}])

        # Try to retrieve with a field that doesn't exist in meta
        with pytest.raises(ValueError, match=r"select_fields.*not found"):
            tq_api.kv_batch_get_by_meta(meta, select_fields="nonexistent_field")

        # Try to retrieve with mix of valid and invalid fields
        with pytest.raises(ValueError, match=r"select_fields.*not found"):
            tq_api.kv_batch_get_by_meta(meta, select_fields=["input_ids", "invalid_field"])

        tq_api.kv_clear(keys=keys, partition_id=partition_id)

    def test_kv_batch_get_by_meta_from_kv_batch_put(self, controller, tq_api):
        """Test kv_batch_get_by_meta using KVBatchMeta returned from kv_batch_put."""
        partition_id = "test_partition"
        keys = ["meta_batch_0", "meta_batch_1", "meta_batch_2"]
        expected_input_ids = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        expected_attention_mask = torch.ones_like(expected_input_ids)

        fields = TensorDict(
            {
                "input_ids": expected_input_ids,
                "attention_mask": expected_attention_mask,
            },
            batch_size=3,
        )
        tags = [{"idx": i} for i in range(3)]

        # Batch put and get KVBatchMeta
        meta = tq_api.kv_batch_put(keys=keys, partition_id=partition_id, fields=fields, tags=tags)

        # Retrieve using kv_batch_get_by_meta
        retrieved = tq_api.kv_batch_get_by_meta(meta)
        assert_tensor_equal(retrieved["input_ids"], expected_input_ids)
        assert_tensor_equal(retrieved["attention_mask"], expected_attention_mask)

        tq_api.kv_clear(keys=keys, partition_id=partition_id)

    def test_kv_batch_get_by_meta_multiple_puts(self, controller, tq_api):
        """Test kv_batch_get_by_meta with data from multiple sequential puts."""
        partition_id = "test_partition"
        keys = ["meta_multi_0", "meta_multi_1"]

        # First put
        first_data = TensorDict({"input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]])}, batch_size=2)
        tq_api.kv_batch_put(keys=keys, partition_id=partition_id, fields=first_data, tags=[{}, {}])

        # Second put adds more fields
        second_data = TensorDict({"attention_mask": torch.tensor([[1, 1, 1], [1, 1, 1]])}, batch_size=2)
        second_meta = tq_api.kv_batch_put(keys=keys, partition_id=partition_id, fields=second_data, tags=[{}, {}])

        # Use second meta (contains both fields)
        retrieved = tq_api.kv_batch_get_by_meta(second_meta)
        assert "input_ids" in retrieved.keys()
        assert "attention_mask" in retrieved.keys()
        assert_tensor_equal(retrieved["input_ids"], torch.tensor([[1, 2, 3], [4, 5, 6]]))
        assert_tensor_equal(retrieved["attention_mask"], torch.tensor([[1, 1, 1], [1, 1, 1]]))

        tq_api.kv_clear(keys=keys, partition_id=partition_id)


class TestKVListE2E:
    """End-to-end tests for kv_list functionality."""

    def test_kv_list_single_partition(self, controller, tq_api):
        """Test listing all keys and tags in single partition."""
        partition_id = "test_partition"
        keys = ["list_0", "list_1", "list_2"]

        for i, key in enumerate(keys):
            tq_api.kv_put(key=key, partition_id=partition_id, fields={"data": torch.tensor([[i]])}, tag={"id": i})

        # List all keys
        partition_info = tq_api.kv_list(partition_id=partition_id)

        assert len(partition_info.keys()) == 1
        assert "test_partition" in partition_info.keys()
        assert len(partition_info["test_partition"]) == 3
        for key in keys:
            assert key in partition_info["test_partition"]

        # Verify tags match
        for i, (key, tag) in enumerate(partition_info["test_partition"].items()):
            assert tag["id"] == i

        tq_api.kv_clear(keys=keys, partition_id=partition_id)

    def test_kv_list_all_partitions(self, controller, tq_api):
        """Test listing keys and tags in all partitions."""
        partition_id = ["test_partition0", "test_partition1", "test_partition2"]

        keys_partition0 = ["list_0", "list_1", "list_2"]
        keys_partition1 = ["list_0", "list_1", "list_2"]  # deliberately set same keys
        keys_partition2 = ["list_3", "list_4", "list_5", "list_6"]

        fields_partition0 = TensorDict({"data": torch.tensor([[0], [1], [2]])}, batch_size=3)
        fields_partition1 = TensorDict({"data": torch.tensor([[3], [4], [5]])}, batch_size=3)
        fields_partition2 = TensorDict({"data": torch.tensor([[6], [7], [8], [9]])}, batch_size=4)

        tags_partition0 = [{"id": i} for i in range(3)]
        tags_partition1 = [{"id": i + 3} for i in range(3)]
        tags_partition2 = [{"id": i + 6} for i in range(4)]

        # Put to TQ
        tq_api.kv_batch_put(
            keys=keys_partition0, partition_id=partition_id[0], fields=fields_partition0, tags=tags_partition0
        )
        tq_api.kv_batch_put(
            keys=keys_partition1, partition_id=partition_id[1], fields=fields_partition1, tags=tags_partition1
        )
        tq_api.kv_batch_put(
            keys=keys_partition2, partition_id=partition_id[2], fields=fields_partition2, tags=tags_partition2
        )

        # List all keys
        partition_info = tq_api.kv_list()

        # Verify all partitions are exist
        assert len(partition_info.keys()) == 3
        assert "test_partition0" in partition_info.keys()
        assert "test_partition1" in partition_info.keys()
        assert "test_partition2" in partition_info.keys()

        assert len(partition_info["test_partition0"]) == 3
        for key in keys_partition0:
            assert key in partition_info["test_partition0"]

        assert len(partition_info["test_partition1"]) == 3
        for key in keys_partition1:
            assert key in partition_info["test_partition1"]

        assert len(partition_info["test_partition2"]) == 4
        for key in keys_partition2:
            assert key in partition_info["test_partition2"]

        # Verify tags match
        for i, (key, tag) in enumerate(partition_info["test_partition0"].items()):
            assert tag["id"] == i
        for i, (key, tag) in enumerate(partition_info["test_partition1"].items()):
            assert tag["id"] == i + 3
        for i, (key, tag) in enumerate(partition_info["test_partition2"].items()):
            assert tag["id"] == i + 6

        tq_api.kv_clear(keys=keys_partition0, partition_id=partition_id[0])
        tq_api.kv_clear(keys=keys_partition1, partition_id=partition_id[1])
        tq_api.kv_clear(keys=keys_partition2, partition_id=partition_id[2])

    def test_kv_list_empty_partition(self, tq_api):
        """Test listing empty partition."""
        partition_id = "test_partition_empty"

        partition_info = tq_api.kv_list(partition_id=partition_id)

        assert len(partition_info) == 0


class TestKVClearE2E:
    """End-to-end tests for kv_clear functionality."""

    def test_kv_clear_tag_only_keys(self, tq_api):
        partition_id = "test_partition"
        keys = ["prompt_0", "prompt_1"]
        tq_api.kv_batch_put(keys=keys, partition_id=partition_id, tags=[{"status": "finished"}] * 2)
        tq_api.kv_put(key="result", partition_id=partition_id, fields={"score": torch.tensor([1.0])})
        assert tq_api.kv_exists(keys=keys, partition_id=partition_id) == dict.fromkeys(keys, [])

        tq_api.kv_clear(keys=keys, partition_id=partition_id)

        assert tq_api.kv_list(partition_id=partition_id)[partition_id] == {"result": {}}
        result = tq_api.kv_batch_get(keys="result", partition_id=partition_id)
        assert_tensor_equal(result["score"][0], torch.tensor([1.0]))
        tq_api.kv_put(key=keys[0], partition_id=partition_id, fields={"tokens": torch.tensor([2, 3])})
        reused = tq_api.kv_batch_get(keys=keys[0], partition_id=partition_id)
        assert_tensor_equal(reused["tokens"][0], torch.tensor([2, 3]))

    @pytest.mark.parametrize("clear_method", ["keys", "samples", "partition", "unlinked_public"])
    def test_clear_rows_without_common_fields(self, tq_api, backend_name, clear_method):
        partition_id = PUBLIC_PARTITION if clear_method == "unlinked_public" else "test_partition"
        tq_api.kv_put(key="prompt", partition_id=partition_id, tag={"status": "finished"})
        tq_api.kv_put(key="tokens", partition_id=partition_id, fields={"tokens": torch.tensor([2, 3])})
        tq_api.kv_put(key="score", partition_id=partition_id, fields={"score": torch.tensor([1.0])})
        client = tq.get_client()
        assert client.kv_retrieve_meta(["tokens", "score"], partition_id).field_names == []
        stored = [client.kv_retrieve_meta([key], partition_id) for key in ("tokens", "score")]
        assert_tensor_equal(client.get_data(stored[0])["tokens"][0], torch.tensor([2, 3]))
        assert_tensor_equal(client.get_data(stored[1])["score"][0], torch.tensor([1.0]))

        tq_api.kv_put(key="keep", partition_id="other_partition", fields={"score": torch.tensor([2.0])})
        keys = ["prompt", "tokens", "score"]
        if clear_method == "keys":
            tq_api.kv_clear(keys=keys, partition_id=partition_id)
        elif clear_method == "unlinked_public":
            assert tq_api.kv_clear_unlinked_public(stale_keys=keys) == sorted(keys)
        elif clear_method == "samples":
            metadata = client.kv_retrieve_meta(keys, partition_id)
            if tq_api.use_async:
                asyncio.run(client.async_clear_samples(metadata))
            else:
                client.clear_samples(metadata)
        elif tq_api.use_async:
            asyncio.run(client.async_clear_partition(partition_id))
        else:
            client.clear_partition(partition_id)

        assert tq_api.kv_list().get(partition_id, {}) == {}
        kept = tq_api.kv_batch_get(keys="keep", partition_id="other_partition")
        assert_tensor_equal(kept["score"][0], torch.tensor([2.0]))
        # Retained metadata bypasses the controller, so removing a key's metadata
        # cannot hide payloads left behind by a partial clear.
        for metadata in stored:
            assert_payload_removed(client, metadata, backend_name)

    def test_clear_samples_with_partial_fields_across_partitions(self, tq_api, backend_name):
        client = tq.get_client()
        stored = []
        for partition_id, score in [("train", torch.tensor([1])), ("eval", torch.tensor([0.5, 0.7]))]:
            tq_api.kv_put(
                key="sample", partition_id=partition_id, fields={"tokens": torch.tensor([2, 3]), "score": score}
            )
            tq_api.kv_put(key="keep", partition_id=partition_id, fields={"tokens": torch.tensor([4, 5])})
            stored.append(client.kv_retrieve_meta(["sample"], partition_id))

        partial = BatchMeta.concat([metadata.select_fields(["tokens"]) for metadata in stored])
        if tq_api.use_async:
            asyncio.run(client.async_clear_samples(partial))
        else:
            client.clear_samples(partial)

        for metadata in stored:
            partition_id = metadata.partition_ids[0]
            assert tq_api.kv_list(partition_id=partition_id)[partition_id] == {"keep": {}}
            kept = tq_api.kv_batch_get(keys="keep", partition_id=partition_id)
            assert_tensor_equal(kept["tokens"][0], torch.tensor([4, 5]))
            assert_payload_removed(client, metadata, backend_name)

    def test_clear_partition_without_payload(self, tq_api):
        tq_api.kv_put(key="prompt", partition_id="tags", tag={"status": "finished"})
        client = tq.get_client()
        if tq_api.use_async:
            asyncio.run(client.async_clear_partition("tags"))
        else:
            client.clear_partition("tags")
        assert "tags" not in tq_api.kv_list()

    def test_kv_clear_single_key(self, controller, tq_api):
        """Test clearing a single key."""
        partition_id = "test_partition"
        key = "clear_single"
        other_key = "clear_other"

        tq_api.kv_put(key=key, partition_id=partition_id, fields={"data": torch.tensor([[1]])}, tag={"id": "single"})
        tq_api.kv_put(
            key=other_key, partition_id=partition_id, fields={"data": torch.tensor([[2]])}, tag={"id": "other"}
        )

        # Clear single key
        tq_api.kv_clear(keys=key, partition_id=partition_id)

        # Verify via kv_list
        partition_info = tq_api.kv_list(partition_id=partition_id)
        assert key not in partition_info[partition_id]
        assert other_key in partition_info[partition_id]

        # Verify via controller - key should be removed
        partition = get_controller_partition(controller, partition_id)
        assert key not in partition.keys_mapping
        assert other_key in partition.keys_mapping

        tq_api.kv_clear(keys=other_key, partition_id=partition_id)

    def test_kv_clear_multiple_keys(self, controller, tq_api):
        """Test clearing multiple keys."""
        partition_id = "test_partition"
        keys = ["clear_multi_0", "clear_multi_1", "clear_multi_2", "clear_multi_3"]

        for i, key in enumerate(keys):
            tq_api.kv_put(key=key, partition_id=partition_id, fields={"data": torch.tensor([[i]])}, tag=None)

        # Clear first 2 keys
        tq_api.kv_clear(keys=keys[:2], partition_id=partition_id)

        # Verify
        partition_info = tq_api.kv_list(partition_id=partition_id)
        assert len(partition_info[partition_id]) == 2
        assert keys[0] not in partition_info[partition_id]
        assert keys[1] not in partition_info[partition_id]
        assert keys[2] in partition_info[partition_id]
        assert keys[3] in partition_info[partition_id]

        tq_api.kv_clear(keys=keys[2:], partition_id=partition_id)

    def test_kv_clear_does_not_leak_reused_index_across_partitions(self, controller, tq_api):
        """Clearing a key in one partition must not make reused indexes visible there again."""
        field_name = "x"
        p1 = "clear_reuse_partition_1"
        p2 = "clear_reuse_partition_2"

        tq_api.kv_put(key="a", partition_id=p1, fields={field_name: torch.tensor([1])})
        tq_api.kv_clear(keys="a", partition_id=p1)

        tq_api.kv_put(key="b", partition_id=p2, fields={field_name: torch.tensor([2])})

        leaked_meta = tq.get_client().get_meta(
            data_fields=[field_name],
            batch_size=1,
            partition_id=p1,
            mode="fetch",
            task_name="clear_reuse_after_other_partition_put",
        )

        assert leaked_meta.size == 0
        assert leaked_meta.global_indexes == []
        assert not leaked_meta.is_ready

    def test_kv_clear_idempotent(self, controller, tq_api):
        """Test kv_clear is idempotent for non-existent keys and partitions."""
        partition_id = "test_partition"
        keys = ["idempotent_0", "idempotent_1", "idempotent_2", "idempotent_3"]

        # Batch put 4 keys
        fields = TensorDict(
            {"data": torch.tensor([[0], [1], [2], [3]])},
            batch_size=4,
        )
        tq_api.kv_batch_put(keys=keys, partition_id=partition_id, fields=fields, tags=[{}, {}, {}, {}])

        # Clear non-existent keys should not raise and should not affect existing keys
        tq_api.kv_clear(keys=["nonexistent_key_1", "nonexistent_key_2"], partition_id=partition_id)
        partition_info = tq_api.kv_list(partition_id=partition_id)
        assert len(partition_info[partition_id]) == 4
        for key in keys:
            assert key in partition_info[partition_id]

        # Clear mix of existent and non-existent keys should only remove existent ones
        tq_api.kv_clear(keys=[keys[0], "nonexistent_key_3"], partition_id=partition_id)
        partition_info = tq_api.kv_list(partition_id=partition_id)
        assert len(partition_info[partition_id]) == 3
        assert keys[0] not in partition_info[partition_id]
        assert keys[1] in partition_info[partition_id]
        assert keys[2] in partition_info[partition_id]
        assert keys[3] in partition_info[partition_id]

        # Clear already-cleared key should be idempotent
        tq_api.kv_clear(keys=[keys[0], "nonexistent_key_4"], partition_id=partition_id)
        partition_info = tq_api.kv_list(partition_id=partition_id)
        assert len(partition_info[partition_id]) == 3
        assert keys[0] not in partition_info[partition_id]

        # Verify via controller - only keys[0] should be removed from keys_mapping
        partition = get_controller_partition(controller, partition_id)
        assert keys[0] not in partition.keys_mapping
        for key in keys[1:]:
            assert key in partition.keys_mapping

        # Clear non-existent partition should not raise
        tq_api.kv_clear(keys=["any_key"], partition_id="nonexistent_partition")

        # Clean up
        tq_api.kv_clear(keys=keys, partition_id=partition_id)

    def test_kv_clear_fields_keeps_keys_and_other_fields(self, controller, tq_api):
        """Field-level clear removes only the selected fields; the field can be put again."""
        partition_id = "test_partition"
        keys = ["clear_fields_0", "clear_fields_1"]
        tq_api.kv_batch_put(
            keys=keys,
            partition_id=partition_id,
            fields=TensorDict(
                {"pixel_values": torch.ones(2, 4), "input_ids": torch.tensor([[1, 2], [3, 4]])},
                batch_size=2,
            ),
            tags=[{"id": 0}, {"id": 1}],
        )
        tq_api.kv_put(key="clear_fields_other", partition_id=partition_id, fields={"input_ids": torch.tensor([5, 6])})

        tq_api.kv_clear(keys=keys + ["nonexistent_key"], partition_id=partition_id, fields=["pixel_values", "missing"])

        assert tq_api.kv_list(partition_id=partition_id)[partition_id][keys[0]] == {"id": 0}
        data = tq_api.kv_batch_get(keys=keys, partition_id=partition_id)
        assert list(data.keys()) == ["input_ids"]
        assert_tensor_equal(data["input_ids"], torch.tensor([[1, 2], [3, 4]]))
        partition = get_controller_partition(controller, partition_id)
        assert "pixel_values" not in partition.field_metadata

        tq_api.kv_put(key=keys[0], partition_id=partition_id, fields={"pixel_values": torch.zeros(3)})
        restored = tq_api.kv_batch_get(keys=keys[0], partition_id=partition_id, select_fields="pixel_values")
        assert_tensor_equal(restored["pixel_values"][0], torch.zeros(3))


class TestKVE2ECornerCases:
    """End-to-end tests for corner cases."""

    def test_field_expansion_across_samples(self, controller, tq_api):
        """Test that new fields can be added across samples."""
        partition_id = "test_partition"
        keys = ["expand_0", "expand_1"]

        # Put initial fields
        tq_api.kv_put(key=keys[0], partition_id=partition_id, fields={"field_a": torch.tensor([[1]])}, tag=None)

        # Add new field to first key
        tq_api.kv_put(key=keys[0], partition_id=partition_id, fields={"field_b": torch.tensor([[2]])}, tag=None)

        # Add different field to second key
        tq_api.kv_put(
            key=keys[1],
            partition_id=partition_id,
            fields={"field_a": torch.tensor([[3]]), "field_c": torch.tensor([[4]])},
            tag=None,
        )

        # Verify field expansion in controller
        partition = get_controller_partition(controller, partition_id)

        # All fields should be registered, but only samples with the actual fields are labeled as READY_FOR_CONSUME
        assert "field_a" in partition.field_name_mapping
        assert "field_b" in partition.field_name_mapping
        assert "field_c" in partition.field_name_mapping

        # We can only fetch "field_a" because not all requested keys has other fields
        data = tq_api.kv_batch_get(keys=keys, partition_id=partition_id)
        assert "field_a" in data
        assert "field_b" not in data
        assert "field_c" not in data

        tq_api.kv_clear(keys=keys, partition_id=partition_id)


class TestKVUpdateE2E:
    """SimpleStorage merge behavior through sync and async public APIs."""

    def test_batch_update_rejects_duplicate_keys_before_merging(self, controller, tq_api, backend_name):
        if not backend_name.startswith("SimpleStorage"):
            pytest.skip("merge-backed kv_update is implemented only for SimpleStorage")

        partition_id = "test_partition"
        key = "dup_update"
        tq_api.kv_batch_put(keys=[key], partition_id=partition_id, fields=TensorDict({"x": torch.tensor([[1]])}, 1))

        with pytest.raises(ValueError, match=r"keys must be unique, got duplicates: \['dup_update'\]"):
            tq_api.kv_batch_update(
                keys=[key, key],
                partition_id=partition_id,
                fields=TensorDict({"x": torch.tensor([[10], [20]])}, batch_size=2),
                merge_fn=lambda old, new: old + new,
            )

        assert_tensor_equal(tq_api.kv_batch_get(keys=key, partition_id=partition_id)["x"], torch.tensor([[1]]))
        tq_api.kv_clear(keys=key, partition_id=partition_id)

    def test_update_then_clear_field_keeps_partition_field_metadata(self, controller, tq_api, backend_name):
        if not backend_name.startswith("SimpleStorage"):
            pytest.skip("merge-backed kv_update is implemented only for SimpleStorage")

        partition_id = "test_partition"
        keys = ["clear_field_0", "clear_field_1", "clear_field_2"]
        tq_api.kv_batch_put(
            keys=keys,
            partition_id=partition_id,
            fields=TensorDict({"tokens": torch.arange(12).reshape(3, 4)}, batch_size=3),
        )

        def concat(old, new):
            return torch.cat([old, new])

        meta = tq_api.kv_update(
            key=keys[1],
            partition_id=partition_id,
            fields={"tokens": torch.tensor([12, 13])},
            merge_fn=concat,
        )
        assert "tokens" in meta.fields
        tq_api.kv_clear(keys=keys[0], partition_id=partition_id, fields="tokens")

        partition = get_controller_partition(controller, partition_id)
        col = partition.field_name_mapping["tokens"]
        global_idx = partition.keys_mapping[keys[0]]
        assert partition.production_status[global_idx, col] == 0
        assert global_idx not in partition.field_metadata["tokens"].global_indexes
        assert partition.field_metadata["tokens"].is_non_tensor is False
        assert partition.field_metadata["tokens"].dtype == torch.int64

        tq_api.kv_batch_put(
            keys=["nested_0", "nested_1"],
            partition_id=partition_id,
            fields=TensorDict(
                {
                    "tokens": torch.nested.as_nested_tensor(
                        [torch.tensor([20, 21]), torch.tensor([30, 31, 32])],
                        layout=torch.jagged,
                    )
                },
                batch_size=2,
            ),
        )
        partition = get_controller_partition(controller, partition_id)
        assert partition.field_metadata["tokens"].is_nested is True

    def test_batch_update_multiple_fields_across_storage_units(self, controller, tq_api, backend_name):
        if not backend_name.startswith("SimpleStorage"):
            pytest.skip("merge-backed kv_update is implemented only for SimpleStorage")

        partition_id = "test_partition"
        keys = [f"batch_update_{i}" for i in range(8)]
        lengths = [i + 1 for i in range(len(keys))]
        tq_api.kv_batch_put(
            keys=keys,
            partition_id=partition_id,
            fields=TensorDict(
                {
                    "tokens": torch.nested.as_nested_tensor(
                        [torch.arange(length) for length in lengths],
                        layout=torch.jagged,
                    ),
                    "score": torch.arange(8).reshape(8, 1),
                },
                batch_size=8,
            ),
        )
        order = [5, 2, 7, 0, 6, 1, 4, 3]
        tq_api.kv_batch_update(
            keys=[keys[i] for i in order],
            partition_id=partition_id,
            fields=TensorDict(
                {
                    "tokens": torch.arange(100, 108).reshape(8, 1)[order],
                    "score": torch.arange(200, 208).reshape(8, 1)[order],
                },
                batch_size=8,
            ),
            merge_fn=lambda old, new: torch.cat([old, new]),
        )

        retrieved = tq_api.kv_batch_get(keys=keys, partition_id=partition_id)
        for i, length in enumerate(lengths):
            assert_tensor_equal(
                retrieved["tokens"][i],
                torch.cat([torch.arange(length), torch.tensor([100 + i])]),
            )
            assert_tensor_equal(retrieved["score"][i], torch.tensor([i, 200 + i]))

        partition = get_controller_partition(controller, partition_id)
        tokens = partition.field_metadata["tokens"]
        assert tokens.is_nested is True
        for key, length in zip(keys, lengths, strict=True):
            global_idx = partition.keys_mapping[key]
            assert tuple(tokens.per_sample_shapes[global_idx]) == (length + 1,)

        tq_api.kv_clear(keys=keys, partition_id=partition_id, fields=["tokens", "score"])
        partition = get_controller_partition(controller, partition_id)
        assert "tokens" not in partition.field_metadata
        assert "score" not in partition.field_metadata
        assert set(tq_api.kv_list(partition_id=partition_id)[partition_id]) == set(keys)

    def test_metadata_update_repeated_rows_describes_last_written_values(self, backend_name):
        if not backend_name.startswith("SimpleStorage"):
            pytest.skip("merge-backed metadata updates are implemented only for SimpleStorage")

        partition_id = "test_partition"
        tq.kv_batch_put(
            ["a", "b"],
            partition_id,
            TensorDict({"tokens": torch.tensor([[1], [2]]), "score": torch.tensor([[0], [1]])}, batch_size=2),
        )
        client = tq.get_client()
        metadata, plan = client.kv_prepare_update(["b", "a", "b"], partition_id, ["tokens", "score"])
        values = [torch.tensor([20]), torch.tensor([30, 31]), torch.tensor([40, 41, 42])]
        scores = [torch.tensor([20]), torch.tensor([30, 31]), torch.tensor([40, 41])]

        updated = client.update(
            metadata,
            TensorDict(
                {
                    "tokens": torch.nested.as_nested_tensor(values, layout=torch.jagged),
                    "score": torch.nested.as_nested_tensor(scores, layout=torch.jagged),
                },
                batch_size=3,
            ),
            lambda old, new: new,
            plan,
        )

        assert updated.field_schema["tokens"]["per_sample_shapes"] == [(3,), (2,), (3,)]
        assert updated.field_schema["tokens"]["shape"] is None
        assert updated.field_schema["score"] == {
            "dtype": torch.int64,
            "shape": (2,),
            "is_nested": False,
            "is_non_tensor": False,
        }
        retrieved = client.get_data(updated)
        assert_nested_tensor_equal(retrieved["tokens"], [values[2], values[1], values[2]])
        assert_tensor_equal(retrieved["score"], torch.stack([scores[2], scores[1], scores[2]]))

    def test_unfinalized_updates_stay_hidden_until_finalize(self, controller, tq_api, backend_name):
        if not backend_name.startswith("SimpleStorage"):
            pytest.skip("merge-backed kv_update is implemented only for SimpleStorage")

        partition_id = "test_partition"
        key = "streamed"

        def concat(old, new):
            return torch.cat([old, new])

        def tokens_ready():
            partition = get_controller_partition(controller, partition_id)
            row, col = partition.keys_mapping[key], partition.field_name_mapping["tokens"]
            return bool(partition.production_status[row, col])

        tq_api.kv_put(key=key, partition_id=partition_id, fields={"prompt": torch.tensor([7])})
        for chunk in ([1], [2]):
            fields = {"tokens": torch.tensor(chunk)}
            meta = tq_api.kv_update(key=key, partition_id=partition_id, fields=fields, merge_fn=concat, finalize=False)
            assert not tokens_ready()
        assert set(tq_api.kv_batch_get(keys=key, partition_id=partition_id).keys()) == {"prompt"}
        assert "tokens" not in tq_api.kv_batch_get(keys=key, partition_id=partition_id, select_fields="tokens").keys()
        partial = tq_api.kv_batch_get(keys=key, partition_id=partition_id, select_fields=["prompt", "tokens"])
        assert set(partial.keys()) == {"prompt"}
        absent = tq_api.kv_batch_get(keys=key, partition_id=partition_id, select_fields=["prompt", "never_written"])
        assert set(absent.keys()) == {"prompt"}
        assert "tokens" not in tq_api.kv_batch_get_by_meta(meta).keys()
        row = tq_api.kv_describe(keys=key, partition_id=partition_id)[key]
        assert row == {"fields": ["prompt", "tokens"], "unfinalized": ["tokens"], "links": {}}
        assert tq_api.kv_exists(keys=key, partition_id=partition_id) == {key: ["prompt"]}
        with pytest.raises(RuntimeError, match="not found"):
            tq_api.kv_describe(keys=[key, "absent"], partition_id=partition_id)

        tq_api.kv_update(key=key, partition_id=partition_id, fields={"tokens": torch.tensor([3])}, merge_fn=concat)
        assert tokens_ready()
        assert tq_api.kv_describe(keys=key, partition_id=partition_id)[key]["unfinalized"] == []
        assert tq_api.kv_exists(keys=key, partition_id=partition_id) == {key: ["prompt", "tokens"]}
        data = tq_api.kv_batch_get(keys=key, partition_id=partition_id, select_fields="tokens")
        assert_tensor_equal(data["tokens"][0], torch.tensor([1, 2, 3]))
        tq_api.kv_clear(keys=key, partition_id=partition_id)

    def test_creates_missing_key_and_field_and_rejects_incompatible_result(self, tq_api, backend_name):
        if not backend_name.startswith("SimpleStorage"):
            pytest.skip("merge-backed kv_update is implemented only for SimpleStorage")

        def fail(_old, _new):
            raise AssertionError("merge_fn must not run for a missing value")

        meta = tq_api.kv_update(
            key="new_key", partition_id="test_partition", fields={"tokens": torch.tensor([1, 2])}, merge_fn=fail
        )
        assert meta.fields == ["tokens"]
        tq_api.kv_update(
            key="new_key", partition_id="test_partition", fields={"fresh": torch.tensor([9])}, merge_fn=fail
        )
        created = tq_api.kv_batch_get(keys="new_key", partition_id="test_partition")
        assert_tensor_equal(created["tokens"][0], torch.tensor([1, 2]))
        assert_tensor_equal(created["fresh"][0], torch.tensor([9]))

        tq_api.kv_put(key="sample", partition_id="test_partition", fields={"tokens": torch.tensor([1, 2])})
        with pytest.raises(RuntimeError, match="keep dtype"):
            tq_api.kv_update(
                key="sample",
                partition_id="test_partition",
                fields={"tokens": torch.tensor([3])},
                merge_fn=lambda old, new: torch.cat([old, new]).to(torch.float32),
            )
        unchanged = tq_api.kv_batch_get(keys="sample", partition_id="test_partition", select_fields="tokens")
        assert_tensor_equal(unchanged["tokens"][0], torch.tensor([1, 2]))

    def test_new_row_must_match_column_type_held_by_other_keys(self, tq_api, backend_name):
        if not backend_name.startswith("SimpleStorage"):
            pytest.skip("merge-backed kv_update is implemented only for SimpleStorage")

        def fail(_old, _new):
            raise AssertionError("merge_fn must not run for a missing value")

        partition_id = "test_partition"
        # The column is known only through a hidden write on another key.
        tq_api.kv_update(
            key="k1", partition_id=partition_id, fields={"reward": torch.tensor([0.5])}, merge_fn=fail, finalize=False
        )
        with pytest.raises(RuntimeError, match="keep dtype"):
            tq_api.kv_update(key="k2", partition_id=partition_id, fields={"reward": torch.tensor([1])}, merge_fn=fail)

        # Nothing was stored for k2, so a compatible value is still a first write.
        tq_api.kv_update(key="k2", partition_id=partition_id, fields={"reward": torch.tensor([0.25])}, merge_fn=fail)
        data = tq_api.kv_batch_get(keys="k2", partition_id=partition_id, select_fields="reward")
        assert_tensor_equal(data["reward"][0], torch.tensor([0.25]))
        tq_api.kv_clear(keys=["k1", "k2"], partition_id=partition_id)

    def test_storage_values_the_controller_does_not_hold_are_overwritten(self, tq_api, backend_name, monkeypatch):
        if not backend_name.startswith("SimpleStorage"):
            pytest.skip("merge-backed kv_update is implemented only for SimpleStorage")

        from transfer_queue import interface

        def concat(old, new):
            return torch.cat([old, new])

        async def fail_clear(*_args, **_kwargs):
            raise RuntimeError("simulated storage unit timeout")

        async def reject_notify(*_args, **_kwargs):
            return False

        partition_id = "test_partition"
        manager = interface._maybe_create_tq_client().storage_manager
        fields = {"response": torch.tensor([100, 101]), "prompt": torch.tensor([7])}
        tq_api.kv_put(key="k", partition_id=partition_id, fields=fields)
        with monkeypatch.context() as patched:
            patched.setattr(manager, "_clear_single_storage_unit", fail_clear)
            tq_api.kv_clear(keys="k", partition_id=partition_id, fields="response")
        tq_api.kv_update(key="k", partition_id=partition_id, fields={"response": torch.tensor([1])}, merge_fn=concat)
        data = tq_api.kv_batch_get(keys="k", partition_id=partition_id, select_fields="response")
        assert_tensor_equal(data["response"][0], torch.tensor([1]))

        # A first chunk the controller never recorded is rewritten on retry, not merged twice.
        with monkeypatch.context() as patched, pytest.raises(RuntimeError, match="did not accept"):
            patched.setattr(manager, "notify_data_update", reject_notify)
            tq_api.kv_update(key="r", partition_id=partition_id, fields={"tokens": torch.tensor([5])}, merge_fn=concat)
        tq_api.kv_update(key="r", partition_id=partition_id, fields={"tokens": torch.tensor([5])}, merge_fn=concat)
        data = tq_api.kv_batch_get(keys="r", partition_id=partition_id, select_fields="tokens")
        assert_tensor_equal(data["tokens"][0], torch.tensor([5]))
        tq_api.kv_clear(keys=["k", "r"], partition_id=partition_id)

    def test_kv_backend_rejects(self, tq_api, backend_name):
        if backend_name.startswith("SimpleStorage"):
            pytest.skip("rejection is the KV-backend contract")

        tq_api.kv_put(key="k", partition_id="test_partition", fields={"tokens": torch.tensor([1])})
        with pytest.raises(NotImplementedError, match="kv_update is not supported"):
            tq_api.kv_update(
                key="k",
                partition_id="test_partition",
                fields={"tokens": torch.tensor([2])},
                merge_fn=lambda _old, new: new,
            )
        tq_api.kv_clear(keys="k", partition_id="test_partition")


def run_tests():
    """Run all e2e tests manually for debugging."""
    pytest.main([__file__, "-v", "-s"])


if __name__ == "__main__":
    run_tests()
