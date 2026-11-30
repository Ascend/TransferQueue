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

import logging
import os
import time

import pytest

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TQ_INIT_SAMPLE_NUM = int(os.environ.get("TQ_INIT_SAMPLE_NUM", 1))  # Initial number of samples
TQ_INIT_FIELD_NUM = int(os.environ.get("TQ_INIT_FIELD_NUM", 1))


def test_data_partition_status():
    """Test the DataPartitionStatus class functionality."""
    print("Testing DataPartitionStatus...")

    from transfer_queue.controller import DataPartitionStatus

    # Create a partition
    partition = DataPartitionStatus(partition_id="test@partition_1")

    # Test initial state
    assert partition.total_samples_num == 0
    assert partition.allocated_samples_num == TQ_INIT_SAMPLE_NUM
    assert partition.total_fields_num == 0
    assert partition.allocated_fields_num == TQ_INIT_FIELD_NUM
    assert partition.production_status is not None

    print("✓ Initial state correct")

    # Test dynamic expansion through update_production_status
    success = partition.update_production_status(
        global_indices=[0, 1, 2],
        field_names=["input_ids", "attention_mask"],
        field_schema={
            "input_ids": {"dtype": "torch.int32", "shape": (512,), "is_nested": False, "is_non_tensor": False},
            "attention_mask": {"dtype": "torch.bool", "shape": (512,), "is_nested": False, "is_non_tensor": False},
        },
        custom_backend_meta=None,
    )

    assert success
    assert partition.total_samples_num >= 3  # Should expand to accommodate index 2 (likely to TQ_INIT_FIELD_NUM)
    assert partition.total_fields_num == 2  # Two fields registered
    assert partition.production_status is not None
    assert partition.production_status.shape[0] >= 3
    assert partition.production_status.shape[1] >= 2

    print("✓ Dynamic expansion works")

    # Test field metadata retrieval
    assert "input_ids" in partition.field_metadata
    assert partition.field_metadata["input_ids"].dtype == "torch.int32"
    assert "attention_mask" in partition.field_metadata
    assert partition.field_metadata["attention_mask"].shape == (512,)

    print("✓ Field metadata retrieval works")

    # Test consumption status
    global_index, consumption_tensor = partition.get_consumption_status("test_task", mask=False)
    assert consumption_tensor is not None
    assert consumption_tensor.shape[0] == partition.allocated_samples_num

    print("✓ Consumption status creation works")

    # Test marking samples as consumed
    partition.mark_consumed("test_task", [0, 1])
    assert consumption_tensor[0] == 1
    assert consumption_tensor[1] == 1
    assert consumption_tensor[2] == 0  # Not marked

    print("✓ Sample consumption marking works")

    # Test scanning for ready samples (should only return unconsumed samples)
    ready_samples = partition.scan_data_status(field_names=["input_ids", "attention_mask"], task_name="test_task")

    # Should include only sample 2 (0 and 1 are consumed)
    assert len(ready_samples) == 1, f"Expected 1 ready sample, got {len(ready_samples)}: {ready_samples}"
    assert ready_samples == [2], f"Expected [2], got {ready_samples}"

    print("✓ Ready sample scanning works")

    # Test statistics
    stats = partition.get_statistics()
    assert stats["partition_id"] == "test@partition_1"
    assert stats["total_samples_num"] == partition.total_samples_num
    assert stats["total_fields_num"] == 2
    assert "consumption_statistics" in stats

    print("✓ Statistics generation works")

    print("DataPartitionStatus tests passed!\n")


def test_data_partition_status_production_status_is_partition_local():
    """Regression test that partitions do not share production_status tensors."""
    from transfer_queue.controller import DataPartitionStatus

    partition = DataPartitionStatus(partition_id="partition_a")
    other_partition = DataPartitionStatus(partition_id="partition_b")

    assert partition.production_status.data_ptr() != other_partition.production_status.data_ptr()


def test_cleared_partition_does_not_observe_reused_index_from_other_partition():
    """A cleared partition must not become ready when another partition reuses its index."""
    from transfer_queue.controller import DataPartitionStatus

    field_schema = {
        "x": {
            "dtype": "torch.int64",
            "shape": (1,),
            "is_nested": False,
            "is_non_tensor": False,
        }
    }

    partition = DataPartitionStatus(partition_id="partition_a")
    other_partition = DataPartitionStatus(partition_id="partition_b")

    assert partition.update_production_status([0], ["x"], field_schema=field_schema)
    partition.clear_data([0], clear_consumption=True)
    assert partition.scan_data_status(["x"], task_name="consumer_before_reuse") == []

    assert other_partition.update_production_status([0], ["x"], field_schema=field_schema)

    assert partition.scan_data_status(["x"], task_name="consumer_after_reuse") == []


def test_sample_capacity_grows_geometrically(monkeypatch):
    from transfer_queue.controller import DataPartitionStatus

    monkeypatch.setattr(DataPartitionStatus, "TQ_PRE_ALLOC_SAMPLE_NUM", 2)
    partition = DataPartitionStatus(partition_id="growth")
    schema = {"x": {"dtype": "torch.int64", "shape": (1,)}}
    partition.update_production_status([0, 1], ["x"], schema)
    partition.mark_consumed("reader", [1])

    partition.update_production_status([2], ["x"], schema)
    assert partition.allocated_samples_num == 4
    assert partition.scan_data_status(["x"], "reader") == [0, 2]
    assert partition.scan_data_status([], "reader") == [0, 2]

    storage = partition.production_status
    partition.update_production_status([3], ["x"], schema)
    assert partition.production_status is storage
    assert partition.scan_data_status(["x"], "reader") == [0, 2, 3]

    assert partition.update_production_status([4, 1_000], ["x"], schema)
    assert partition.allocated_samples_num == 8
    assert partition.scan_data_status(["x"], "reader") == [0, 2, 3, 4, 1_000]


def test_sparse_rows_reuse_capacity_without_reusing_consumption():
    """Global ordering and per-task consumption survive reserved, cleared and reused local rows."""
    import pickle

    from transfer_queue.controller import DataPartitionStatus

    partition = DataPartitionStatus(partition_id="sparse")
    schema = {"x": {"dtype": "torch.int64", "shape": (1,)}}
    partition.register_pre_allocated_indexes([100_000, 7, 2])
    assert partition.activate_pre_allocated_indexes(2) == [2, 7]
    assert partition.update_production_status([7, 2, 7], ["x"], schema)
    partition.mark_consumed("reader", [2, 7])
    partition.mark_consumed("other", [7])
    assert partition.allocated_samples_num == 3

    partition.clear_data([2, 2])
    assert partition.update_production_status([200_000], ["x"], schema)
    assert partition.allocated_samples_num == 3
    indexes, consumed = partition.get_consumption_status("reader", mask=True)
    assert indexes.tolist() == [7, 100_000, 200_000]
    assert consumed.tolist() == [1, 0, 0]

    partition.clear_data([7], clear_consumption=False)
    assert partition.update_production_status([300_000], ["x"], schema)
    assert partition.allocated_samples_num == 6
    partition = pickle.loads(pickle.dumps(partition))
    assert partition.get_statistics()["consumption_statistics"]["reader"]["consumed_samples"] == 1
    assert partition.scan_data_status(["x"], "reader") == [200_000, 300_000]
    assert partition.activate_pre_allocated_indexes(1) == [100_000]
    assert partition.update_production_status([7, 100_000], ["x"], schema)
    assert partition.scan_data_status(["x"], "other") == [100_000, 200_000, 300_000]
    partition.reset_consumption()
    assert partition.scan_data_status(["x"], "reader") == [7, 100_000, 200_000, 300_000]


@pytest.mark.parametrize("offset", [0, 1_000_000])
def test_contiguous_rows_survive_partial_clear_and_reuse(offset):
    """Clearing part of a contiguous layout preserves surviving rows and resets reused ones."""
    from transfer_queue.controller import DataPartitionStatus

    partition = DataPartitionStatus(partition_id="contiguous")
    schema = {"x": {"dtype": "torch.int64", "shape": (1,)}}
    indexes = list(range(offset, offset + 4))
    assert partition.update_production_status(indexes, ["x"], schema)
    partition.mark_consumed("reader", indexes[:2])

    partition.clear_data(indexes[:1])
    assert partition.update_production_status([offset + 4], ["x"], schema)
    assert partition.allocated_samples_num == 4
    queried, consumed = partition.get_consumption_status("reader", mask=True)
    assert queried.tolist() == list(range(offset + 1, offset + 5))
    assert consumed.tolist() == [1, 0, 0, 0]
    assert partition.scan_data_status(["x"], "reader") == list(range(offset + 2, offset + 5))

    partition.clear_data(sorted(partition.global_indexes))
    assert partition.update_production_status(indexes, ["x"], schema)
    assert partition.allocated_samples_num == 4
    assert partition.scan_data_status(["x"], "reader") == indexes


def test_partition_interface():
    """Test the partition interface design."""
    print("Testing partition interface design...")

    # This test focuses on the interface design without actually creating
    # the Ray actor, which would require more complex setup

    from transfer_queue.controller import TransferQueueController

    # Test that the class can be imported and has expected methods
    assert hasattr(TransferQueueController, "create_partition")
    assert hasattr(TransferQueueController, "get_partition_snapshot")
    assert hasattr(TransferQueueController, "update_production_status")
    assert hasattr(TransferQueueController, "scan_data_status")
    assert hasattr(TransferQueueController, "generate_batch_meta")

    print("✓ Controller has all expected methods")

    # Test method signatures
    import inspect

    # Check create_partition signature (should not require num_samples anymore)
    sig = inspect.signature(TransferQueueController.create_partition)
    params = list(sig.parameters.keys())
    assert "partition_id" in params
    assert "num_samples" not in params  # Should be removed in refactoring

    print("✓ Method signatures are correct")

    print("Partition interface tests passed!\n")


def test_dynamic_expansion_scenarios():
    """Test various dynamic expansion scenarios."""
    print("Testing dynamic expansion scenarios...")

    from transfer_queue.controller import DataPartitionStatus

    partition = DataPartitionStatus(partition_id="expansion_test")

    # Scenario 1: Adding samples with large gaps
    partition.update_production_status(
        global_indices=[0, 5, 10],
        field_names=["field_1"],
        field_schema={
            "field_1": {"dtype": "torch.bool", "shape": (32,)},
        },
        custom_backend_meta=None,
    )
    assert partition.total_samples_num == 3
    assert partition.allocated_samples_num == 3
    print("✓ Large index gaps handled correctly")

    # Scenario 2: Adding many fields dynamically
    for i in range(15):
        partition.update_production_status(
            [0],
            [f"field_{i}"],
            field_schema={f"field_{i}": {"dtype": "torch.bool", "shape": (32,)}},
        )

    assert partition.total_fields_num == 15  # field_1 from Scenario 1 + field_0..field_14 (field_1 overlaps)
    assert partition.allocated_fields_num >= 15

    print("✓ Dynamic field expansion works")

    # Scenario 3: Multiple tasks consuming same partition
    tasks = ["task1", "task2", "task3"]
    for task in tasks:
        partition.get_consumption_status(task, mask=True)
        partition.mark_consumed(task, [0, 5])

    assert len(partition.consumption_status) == 3
    for task in tasks:
        _, consumed = partition.get_consumption_status(task, mask=True)
        assert consumed[:2].tolist() == [1, 1]

    print("✓ Multiple task consumption works")

    print("Dynamic expansion tests passed!\n")


def test_data_partition_status_advanced():
    """Advanced tests for DataPartitionStatus refactoring features."""
    print("Testing advanced DataPartitionStatus features...")

    from transfer_queue.controller import DataPartitionStatus

    # Test 1: Property-based capacity tracking
    partition = DataPartitionStatus(partition_id="advanced_test")

    # Initially empty
    assert partition.total_samples_num == 0
    assert partition.allocated_samples_num == TQ_INIT_SAMPLE_NUM
    assert partition.total_fields_num == 0
    assert partition.allocated_fields_num == TQ_INIT_FIELD_NUM

    # Add data to trigger expansion
    field_schema = {f"dynamic_field_{s}": {"dtype": "torch.bool", "shape": (32,)} for s in ["a", "b", "c"]}
    partition.update_production_status(
        [0, 1, 2, 3, 4],
        ["dynamic_field_a", "dynamic_field_b", "dynamic_field_c"],
        field_schema=field_schema,
    )

    # Properties should reflect current state
    assert partition.total_samples_num >= 5  # At least 5 samples
    assert partition.total_fields_num == 3  # Exactly 3 fields registered
    assert partition.allocated_fields_num >= 3  # At least 3 columns allocated

    print("✓ Property-based capacity tracking works")

    # Test 2: Consumption status with multiple expansions
    task_name = "multi_expansion_task"

    # Initial consumption tracking
    partition.mark_consumed(task_name, [0, 1])
    global_index, initial_consumption = partition.get_consumption_status(task_name)
    assert initial_consumption[0] == 1
    assert initial_consumption[1] == 1

    # Expand samples and verify consumption data preserved
    partition.update_production_status(
        [10, 11, 12],
        ["field_d"],
        field_schema={"field_d": {"dtype": "torch.bool", "shape": (32,)}},
    )
    global_index, expanded_consumption = partition.get_consumption_status(task_name)
    assert expanded_consumption[0] == 1  # Preserved
    assert expanded_consumption[1] == 1  # Preserved
    assert expanded_consumption.shape[0] >= 13  # Expanded to accommodate new samples

    print("✓ Consumption data preserved across expansions")

    # Test 3: Complex field addition scenarios
    # Start with some fields
    partition.update_production_status(
        [0],
        ["initial_field"],
        field_schema={"initial_field": {"dtype": "torch.bool", "shape": (32,)}},
    )

    # Add many fields to trigger column expansion
    new_fields = [f"dynamic_field_{i}" for i in range(20)]
    field_schema = {f"dynamic_field_{i}": {"dtype": "torch.bool", "shape": (32,)} for i in range(20)}
    partition.update_production_status([1], new_fields, field_schema=field_schema)

    # Verify all fields are registered and accessible
    assert "initial_field" in partition.field_name_mapping
    for field in new_fields:
        assert field in partition.field_name_mapping

    expected_fields = 1 + len(new_fields)
    assert partition.total_fields_num >= expected_fields  # Should be at least this many fields
    assert partition.allocated_fields_num >= partition.total_fields_num

    print("✓ Complex field addition scenarios work")

    # Test 4: Statistics and monitoring
    stats = partition.get_statistics()

    required_keys = [
        "partition_id",
        "created_at",
        "total_samples_num",
        "total_fields_num",
        "allocated_samples_num",
        "allocated_fields_num",
        "registered_tasks",
        "produced_samples",
        "production_progress",
        "field_statistics",
        "consumption_statistics",
    ]

    for key in required_keys:
        assert key in stats, f"Missing key in statistics: {key}"

    assert stats["partition_id"] == "advanced_test"
    assert stats["total_fields_num"] > 0
    assert isinstance(stats["field_statistics"], dict)
    assert isinstance(stats["consumption_statistics"], dict)

    print("✓ Statistics generation comprehensive")

    # Test 5: Data clearing functionality
    initial_consumption_sum = sum(t.sum().item() for t in partition.consumption_status.values())

    # Clear only production data
    partition.clear_data(list(range(4)), clear_consumption=False)
    assert partition.production_status[:4, :].sum().item() == 0

    # Consumption data should remain
    remaining_consumption_sum = sum(t.sum().item() for t in partition.consumption_status.values())
    assert remaining_consumption_sum == initial_consumption_sum

    print("✓ Selective data clearing works")

    print("Advanced DataPartitionStatus tests passed!\n")


def test_edge_cases_and_error_handling():
    """Test edge cases and error handling in DataPartitionStatus."""
    print("Testing edge cases and error handling...")

    from transfer_queue.controller import DataPartitionStatus

    # Test 1: Operations on empty partition
    partition = DataPartitionStatus(partition_id="edge_test")

    # Scanning on empty partition should not crash
    ready_samples = partition.scan_data_status(["nonexistent_field"], "task")
    assert ready_samples == []

    print("✓ Empty partition operations handled gracefully")

    # Test 2: Field metadata operations
    # Test metadata retrieval for non-existent fields
    assert "nonexistent_field" not in partition.field_metadata

    print("✓ Metadata retrieval for non-existent data handled correctly")

    # Test 3: Consumption status edge cases
    # Test consumption status creation before production status
    task_name = "early_task"
    _, consumption_tensor = partition.get_consumption_status(task_name)
    assert consumption_tensor is not None
    assert consumption_tensor.shape[0] == partition.allocated_samples_num

    # Test 4: Production status update error conditions
    # Test with empty lists
    success = partition.update_production_status([], [], {}, {})
    assert success  # Should handle empty lists gracefully

    # Test with valid data but ensure no crashes
    field_schema = {"new_field": {"dtype": "torch.int64", "shape": (32,)}}
    success = partition.update_production_status([0], ["new_field"], field_schema=field_schema)
    assert success

    print("✓ Production status update edge cases handled correctly")

    print("Edge cases and error handling tests passed!\n")


def test_performance_characteristics():
    """Test performance characteristics of the refactored implementation."""
    print("Testing performance characteristics...")

    from transfer_queue.controller import DataPartitionStatus

    partition = DataPartitionStatus(partition_id="perf_test")

    # Test 1: Large number of fields (use a smaller number to avoid expansion limits)
    start_time = time.time()
    field_count = 100  # Reduced from 1000 to avoid potential issues
    many_fields = [f"perf_field_{i}" for i in range(field_count)]
    field_schema = {f"perf_field_{i}": {"dtype": "torch.bool", "shape": (32,)} for i in range(field_count)}
    partition.update_production_status([0], many_fields, field_schema)
    field_creation_time = time.time() - start_time

    assert partition.total_fields_num == field_count
    assert field_creation_time < 5.0  # Should complete within 5 seconds
    print(f"✓ Large field creation: {field_creation_time:.3f}s for {field_count} fields")

    # Test 2: Large number of samples
    start_time = time.time()
    many_samples = list(range(5000))
    field_schema = {"test_field": {"dtype": "torch.int64", "shape": (32,)}}
    partition.update_production_status(many_samples, ["test_field"], field_schema=field_schema)
    sample_creation_time = time.time() - start_time

    assert partition.total_samples_num >= 5000
    assert sample_creation_time < 5.0  # Should complete within 5 seconds
    print(f"✓ Large sample creation: {sample_creation_time:.3f}s for 5000 samples")

    # Test 3: Efficient scanning
    # Mark some samples as consumed
    task_name = "perf_task"
    partition.mark_consumed(task_name, many_samples[::2])  # Mark every other sample

    start_time = time.time()
    ready_samples = partition.scan_data_status(["test_field"], task_name)
    scanning_time = time.time() - start_time

    assert len(ready_samples) == 2500  # Half should be unconsumed
    assert scanning_time < 1.0  # Should be very fast
    print(f"✓ Efficient scanning: {scanning_time:.3f}s for 5000 samples")

    # Test 4: Memory usage pattern
    # The implementation should not grow memory excessively
    initial_allocated = partition.allocated_fields_num
    initial_samples = partition.total_samples_num

    # Add more data (should reuse existing space where possible)
    field_schema = {"new_field": {"dtype": "torch.int64", "shape": (32,)}}
    partition.update_production_status([100], ["new_field"], field_schema=field_schema)

    # Memory growth should be reasonable
    final_allocated = partition.allocated_fields_num
    final_samples = partition.total_samples_num

    # Should not double the allocation for small additions
    if final_samples == initial_samples:  # If sample count didn't change
        assert final_allocated < initial_allocated * 2

    print("✓ Memory usage patterns reasonable")

    print("Performance characteristics tests passed!\n")


def test_custom_meta_in_data_partition_status():
    """Simple tests for custom_meta and custom_backend_meta functionality in DataPartitionStatus."""

    print("Testing custom_meta and custom_backend_meta in DataPartitionStatus...")

    from transfer_queue.controller import DataPartitionStatus

    partition = DataPartitionStatus(partition_id="custom_meta_test")

    # First, set up production status
    global_indices = [0, 1, 2]
    field_names = ["input_ids", "attention_mask"]
    field_schema = {
        "input_ids": {"dtype": "torch.int32", "shape": (512,)},
        "attention_mask": {"dtype": "torch.bool", "shape": (512,)},
    }

    # custom_backend_meta goes to field_custom_backend_meta (per-sample per-field metadata)
    custom_backend_meta = {
        0: {"input_ids": {"token_count": 100}},
        1: {"attention_mask": {"mask_ratio": 0.2}},
        2: {"input_ids": {"token_count": 300}},
    }

    success = partition.update_production_status(
        global_indices=global_indices,
        field_names=field_names,
        field_schema=field_schema,
        custom_backend_meta=custom_backend_meta,
    )

    assert success

    # Verify custom_backend_meta stored via get_field_custom_backend_meta
    retrieved_backend = partition.get_field_custom_backend_meta([0, 1, 2], ["input_ids", "attention_mask"])
    assert 0 in retrieved_backend
    assert retrieved_backend[0]["input_ids"]["token_count"] == 100
    assert 1 in retrieved_backend
    assert retrieved_backend[1]["attention_mask"]["mask_ratio"] == 0.2

    # Test set_custom_meta (goes to custom_meta, per-sample metadata)
    partition.set_custom_meta({0: {"sample_score": 0.9}, 1: {"sample_score": 0.8}})
    retrieved_custom = partition.get_custom_meta([0, 1])
    assert 0 in retrieved_custom
    assert retrieved_custom[0]["sample_score"] == 0.9
    assert 1 in retrieved_custom
    assert retrieved_custom[1]["sample_score"] == 0.8

    # Clearing a sample should remove both custom_meta and custom_backend_meta
    partition.clear_data([0], clear_consumption=True)

    # Verify custom_meta is cleared
    result_custom = partition.get_custom_meta([0, 1])
    assert 0 not in result_custom
    assert 1 in result_custom

    # Verify custom_backend_meta is cleared
    result_backend = partition.get_field_custom_backend_meta([0, 1, 2], ["input_ids", "attention_mask"])
    assert 0 not in result_backend
    assert 2 in result_backend  # Sample 2 should still be there

    print("✓ Custom_meta and custom_backend_meta tests passed")


class TestUpdateFieldMetadata:
    """Unit tests for _update_field_metadata with columnar field_schema."""

    def _make_partition(self):
        from transfer_queue.controller import DataPartitionStatus

        return DataPartitionStatus(partition_id="update_meta_test")

    def test_basic_write_and_incremental_add(self):
        partition = self._make_partition()
        partition._update_field_metadata([0, 1], {"f1": {"dtype": "torch.int32", "shape": (16,)}})
        assert partition.field_metadata["f1"].dtype == "torch.int32"
        assert partition.field_metadata["f1"].shape == (16,)

        partition._update_field_metadata([2], {"f2": {"dtype": "torch.float32", "shape": (256,)}})
        assert partition.field_metadata["f2"].dtype == "torch.float32"

    def test_nested_per_sample_shapes(self):
        partition = self._make_partition()
        schema = {
            "f3": {
                "dtype": "torch.float32",
                "shape": None,
                "is_nested": True,
                "per_sample_shapes": {10: (3,), 11: (5,)},
            }
        }
        partition._update_field_metadata([10, 11], schema)
        assert partition.field_metadata["f3"].is_nested is True
        assert partition.field_metadata["f3"].per_sample_shapes == {10: (3,), 11: (5,)}


def test_get_production_status_for_fields():
    """Queries preserve column order and include reserved rows without exposing spare capacity."""
    import torch

    from transfer_queue.controller import DataPartitionStatus

    partition = DataPartitionStatus(partition_id="production_status_test")
    partition.register_pre_allocated_indexes([2, 7, 1000])
    assert partition.update_production_status(
        global_indices=[2, 7],
        field_names=["field_b", "field_a"],
        field_schema={
            "field_b": {"dtype": "torch.bool", "shape": (32,)},
            "field_a": {"dtype": "torch.int64", "shape": (32,)},
        },
    )
    partition.clear_fields([7], ["field_b"])

    indexes = torch.tensor([2, 7, 1000], dtype=torch.long)
    expected = torch.tensor([[1, 1], [0, 1], [0, 0]], dtype=torch.int8)
    fields = ["field_a", "field_b", "field_a"]
    for mask in (False, True):
        global_index, status = partition.get_production_status_for_fields(fields, mask=mask)
        assert torch.equal(global_index, indexes)
        if mask:
            assert torch.equal(status, expected)
        else:
            assert status.shape == (1001, 2)
            assert torch.equal(status[indexes], expected)
            assert status.sum().item() == 3
        status.zero_()
        global_index.zero_()

    assert partition.allocated_samples_num == 3

    global_index, status = partition.get_production_status_for_fields(["field_b"], mask=True)
    assert torch.equal(global_index, indexes)
    assert torch.equal(status, expected[:, :1])


def test_get_consumption_status_parameter():
    """Test get_consumption_status method with mask parameter."""
    print("Testing consumption status mask parameter...")

    import torch

    from transfer_queue.controller import DataPartitionStatus

    partition = DataPartitionStatus(partition_id="consumption_mask_test")
    partition_another = DataPartitionStatus(partition_id="other_partition")

    # Add some data
    partition.update_production_status(
        global_indices=[0, 1, 2, 3, 9],
        field_names=["field_a"],
        field_schema={"field_a": {"dtype": "torch.int64", "shape": (32,)}},
    )

    partition_another.update_production_status(
        global_indices=[5, 6, 7],
        field_names=["field_a"],
        field_schema={"field_a": {"dtype": "torch.int64", "shape": (32,)}},
    )

    # Mark some samples as consumed
    partition.mark_consumed("test_task", [0, 2])

    # Test get_consumption_status WITHOUT mask (mask=False)
    global_index, consumption_status = partition.get_consumption_status("test_task", mask=False)
    assert global_index.shape[0] == partition.total_samples_num
    assert torch.equal(global_index, torch.tensor([0, 1, 2, 3, 9], dtype=torch.long))
    # Without mask, should return all allocated samples
    assert consumption_status.shape[0] == 10
    assert consumption_status[0].item() == 1
    assert consumption_status[1].item() == 0
    assert consumption_status[2].item() == 1
    assert consumption_status[3].item() == 0
    assert consumption_status[4].item() == 0  # empty slot
    assert consumption_status[5].item() == 0  # empty slot
    assert consumption_status[6].item() == 0  # empty slot
    assert consumption_status[7].item() == 0  # empty slot
    assert consumption_status[8].item() == 0  # empty slot
    assert consumption_status[9].item() == 0

    print("✓ get_consumption_status without mask works")

    # Test get_consumption_status WITH mask (mask=True)
    global_index_masked, consumption_status_masked = partition.get_consumption_status("test_task", mask=True)
    # With mask, should return only global_indexes [0, 1, 2, 3, 9]
    assert global_index_masked.shape[0] == partition.total_samples_num
    assert torch.equal(global_index_masked, torch.tensor([0, 1, 2, 3, 9], dtype=torch.long))
    # Masked status shape[0] should correspond to global indexes
    assert consumption_status_masked.shape[0] == partition.total_samples_num
    assert consumption_status_masked[0].item() == 1
    assert consumption_status_masked[1].item() == 0
    assert consumption_status_masked[2].item() == 1
    assert consumption_status_masked[3].item() == 0
    assert consumption_status_masked[4].item() == 0  # no empty slot. this corresponds to global_index=9

    print("✓ get_consumption_status with mask works")

    print("Consumption status mask parameter tests passed!\n")


def test_pre_allocated_indexes_basic():
    """Test basic pre-allocated indexes functionality in DataPartitionStatus."""
    from transfer_queue.controller import DataPartitionStatus

    print("Testing pre-allocated indexes basic functionality...")

    partition = DataPartitionStatus(partition_id="prealloc_test")

    # Initially, pre_allocated_global_indexes should be empty
    assert len(partition.pre_allocated_global_indexes) == 0
    assert partition.total_samples_num == 0

    print("✓ Initial state correct")

    # Register pre-allocated indexes
    pre_allocated = [0, 1, 2, 3, 4]
    partition.register_pre_allocated_indexes(pre_allocated)

    assert partition.pre_allocated_global_indexes == set(pre_allocated)
    # global_indexes should still be empty until retrieved
    assert partition.total_samples_num == 0

    print("✓ Pre-allocated indexes registered")

    # activate pre-allocated indexes
    retrieved = partition.activate_pre_allocated_indexes(3)

    assert len(retrieved) == 3
    assert set(retrieved) == {0, 1, 2}
    assert partition.global_indexes == {0, 1, 2}
    assert partition.pre_allocated_global_indexes == {3, 4}
    assert partition.total_samples_num == 3

    print("✓ Pre-allocated indexes activate & retrieved correctly")

    # Activate remaining indexes
    retrieved = partition.activate_pre_allocated_indexes(5)

    assert len(retrieved) == 2  # Only 2 remaining
    assert set(retrieved) == {3, 4}
    assert partition.global_indexes == {0, 1, 2, 3, 4}
    assert partition.pre_allocated_global_indexes == set()
    assert partition.total_samples_num == 5

    print("✓ All pre-allocated indexes retrieved")

    print("Pre-allocated indexes basic tests passed!\n")


def test_pre_allocated_indexes_consumption_status():
    """Test that pre-allocated indexes are included in consumption status."""
    import torch

    from transfer_queue.controller import DataPartitionStatus

    print("Testing pre-allocated indexes in consumption status...")

    partition = DataPartitionStatus(partition_id="consumption_test")

    # Register pre-allocated indexes
    partition.register_pre_allocated_indexes([0, 1, 2, 3, 4])

    # Get consumption status - should include pre-allocated indexes
    global_index, consumption_status = partition.get_consumption_status("test_task", mask=True)

    # global_index should include all pre-allocated indexes
    assert torch.equal(global_index, torch.tensor([0, 1, 2, 3, 4], dtype=torch.long))
    # All consumption statuses should be 0 (not consumed yet)
    assert torch.all(consumption_status == 0)

    print("✓ Consumption status includes pre-allocated indexes")

    # Mark some samples as consumed
    partition.mark_consumed("test_task", [0, 2, 4])

    # Get consumption status again
    global_index, consumption_status = partition.get_consumption_status("test_task", mask=True)

    assert consumption_status[0].item() == 1  # consumed
    assert consumption_status[1].item() == 0  # not consumed
    assert consumption_status[2].item() == 1  # consumed
    assert consumption_status[3].item() == 0  # not consumed
    assert consumption_status[4].item() == 1  # consumed

    print("✓ Marked consumed works with pre-allocated indexes")

    print("Pre-allocated indexes consumption status tests passed!\n")


def test_pre_allocated_indexes_in_scan_data_status():
    """Test that pre-allocated indexes affect scan_data_status behavior."""
    from transfer_queue.controller import DataPartitionStatus

    print("Testing pre-allocated indexes in scan_data_status...")

    partition = DataPartitionStatus(partition_id="scan_test")

    # Register pre-allocated indexes (5 samples)
    partition.register_pre_allocated_indexes([0, 1, 2, 3, 4])

    # Before any production, scan should return empty (no samples produced yet)
    ready = partition.scan_data_status(field_names=["input_ids"], task_name="test_task")
    assert ready == []

    print("✓ Scan returns empty before production")

    # Now produce some samples (0, 2, 4)
    partition.update_production_status(
        global_indices=[0, 2, 4],
        field_names=["input_ids"],
        field_schema={"input_ids": {"dtype": "torch.int32", "shape": (32,)}},
    )

    # Scan should return produced and unconsumed samples
    ready = partition.scan_data_status(field_names=["input_ids"], task_name="test_task")
    assert set(ready) == {0, 2, 4}

    print("✓ Scan returns produced samples correctly")

    # Mark sample 2 as consumed
    partition.mark_consumed("test_task", [2])

    # Scan should now return only 0 and 4
    ready = partition.scan_data_status(field_names=["input_ids"], task_name="test_task")
    assert set(ready) == {0, 4}

    print("✓ Scan respects consumption status")

    print("Pre-allocated indexes scan_data_status tests passed!\n")


def test_pre_allocated_indexes_mixed_with_dynamic():
    """Test mixing pre-allocated indexes with dynamically allocated ones."""
    from transfer_queue.controller import DataPartitionStatus

    print("Testing mixed pre-allocated and dynamic indexes...")

    partition = DataPartitionStatus(partition_id="mixed_test")

    # Register 3 pre-allocated indexes
    partition.register_pre_allocated_indexes([0, 1, 2])

    # Simulate adding more samples (indexes 5, 6, 7)
    # This would happen when producer calls update_production_status
    partition.update_production_status(
        global_indices=[5, 6, 7],
        field_names=["input_ids"],
        field_schema={"input_ids": {"dtype": "torch.int32", "shape": (32,)}},
    )

    # Now global_indexes should only contain dynamically generated in (5,6,7)
    assert partition.global_indexes == {5, 6, 7}
    assert partition.total_samples_num == 3

    # all pre-allocated
    retrieved = partition.activate_pre_allocated_indexes(3)
    assert set(retrieved) == {0, 1, 2}

    # Now global_indexes should have both pre-allocated (0,1,2) and dynamic (5,6,7)
    assert partition.global_indexes == {0, 1, 2, 5, 6, 7}
    assert partition.total_samples_num == 6

    print("✓ Mixed pre-allocated and dynamic indexes work correctly")

    print("Mixed indexes tests passed!\n")


class TestDataPartitionStatusCustomMeta:
    """Unit tests for DataPartitionStatus custom_meta methods."""

    def test_set_custom_meta_single_partition(self):
        """Test set_custom_meta sets custom metadata for samples in a partition."""
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="train_0")

        # Set custom_meta for specific samples
        custom_meta = {
            0: {"score": 0.9, "label": "positive"},
            1: {"score": 0.8, "label": "negative"},
        }
        partition.set_custom_meta(custom_meta)

        # Verify
        result = partition.get_custom_meta([0, 1, 2])
        assert 0 in result
        assert result[0]["score"] == 0.9
        assert 1 in result
        assert result[1]["label"] == "negative"

    def test_set_custom_meta_updates_existing(self):
        """Test set_custom_meta updates existing custom metadata."""
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="train_0")

        # Initial custom_meta
        partition.set_custom_meta({0: {"score": 0.5}})

        # Update with new values
        partition.set_custom_meta({0: {"score": 0.9, "label": "updated"}})

        result = partition.get_custom_meta([0])
        assert result[0]["score"] == 0.9
        assert result[0]["label"] == "updated"

    def test_get_custom_meta_returns_only_requested(self):
        """Test get_custom_meta only returns metadata for requested indices."""
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="train_0")

        partition.set_custom_meta(
            {
                0: {"data": "sample_0"},
                1: {"data": "sample_1"},
                2: {"data": "sample_2"},
            }
        )

        # Request only specific indices
        result = partition.get_custom_meta([0, 2])

        assert 0 in result
        assert 2 in result
        assert 1 not in result
        assert result[0]["data"] == "sample_0"
        assert result[2]["data"] == "sample_2"

    def test_get_custom_meta_empty_for_missing(self):
        """Test get_custom_meta returns empty dict for indices without metadata."""
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="train_0")

        # Set custom_meta only for sample 0
        partition.set_custom_meta({0: {"score": 0.9}})

        # Request indices that don't have metadata
        result = partition.get_custom_meta([1, 2])

        assert 0 not in result
        assert 1 not in result
        assert 2 not in result

    def test_custom_meta_cleared_with_data(self):
        """Test custom_meta is cleared when clearing sample data."""
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="train_0")

        # Set production status and custom_meta
        partition.update_production_status(
            global_indices=[0, 1],
            field_names=["input_ids"],
            field_schema={"input_ids": {"dtype": "torch.int32", "shape": (512,)}},
        )
        partition.set_custom_meta({0: {"score": 0.9}, 1: {"score": 0.8}})

        # Clear sample 0
        partition.clear_data([0], clear_consumption=True)

        # Verify sample 0 custom_meta is cleared
        result = partition.get_custom_meta([0, 1])
        assert 0 not in result
        assert 1 in result  # Sample 1 should still have custom_meta


class TestDataPartitionStatusKvInterface:
    """Unit tests for DataPartitionStatus KV interface functionality.

    Tests for the keys_mapping and kv_retrieve_meta methods that support
    key-value interface operations within a partition.
    """

    def test_kv_retrieve_meta_with_existing_keys(self):
        """Test kv_retrieve_meta returns correct global_indexes for existing keys."""
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="kv_test_partition")

        # Simulate keys being registered (as would happen during kv_put)
        partition.keys_mapping = {"key_a": 0, "key_b": 1, "key_c": 2}

        # Retrieve keys
        global_indexes = partition.kv_retrieve_indexes(["key_a", "key_b", "key_c"])

        assert global_indexes == [0, 1, 2]

    def test_kv_retrieve_meta_with_nonexistent_keys(self):
        """Test kv_retrieve_meta returns None for keys that don't exist."""
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="kv_test_partition")

        # Simulate some keys being registered
        partition.keys_mapping = {"existing_key": 5}

        # Retrieve mixed existing and non-existing keys
        global_indexes = partition.kv_retrieve_indexes(["existing_key", "nonexistent_key"])

        assert global_indexes == [5, None]

    def test_kv_retrieve_meta_empty_list(self):
        """Test kv_retrieve_meta handles empty key list."""
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="kv_test_partition")

        global_indexes = partition.kv_retrieve_indexes([])

        assert global_indexes == []

    def test_kv_retrieve_meta_partial_match(self):
        """Test kv_retrieve_meta with partial key matches."""
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="kv_test_partition")

        partition.keys_mapping = {"key_1": 10, "key_2": 20, "key_3": 30}

        # Request only some of the keys
        global_indexes = partition.kv_retrieve_indexes(["key_1", "key_3"])

        assert global_indexes == [10, 30]

    def test_kv_retrieve_keys_with_existing_indexes(self):
        """Test kv_retrieve_keys returns correct keys for existing global_indexes."""
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="kv_test_partition")

        # Simulate reverse mapping (key -> global_index)
        partition.keys_mapping = {"key_a": 0, "key_b": 1, "key_c": 2}
        # Build reverse mapping
        partition.revert_keys_mapping = {0: "key_a", 1: "key_b", 2: "key_c"}

        # Retrieve keys using global_indexes
        keys = partition.kv_retrieve_keys([0, 1, 2])

        assert keys == ["key_a", "key_b", "key_c"]

    def test_kv_retrieve_keys_with_nonexistent_indexes(self):
        """Test kv_retrieve_keys returns None for global_indexes that don't exist."""
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="kv_test_partition")

        # Simulate some indexes being registered
        partition.keys_mapping = {"existing_key": 5}
        partition.revert_keys_mapping = {5: "existing_key"}

        # Retrieve mixed existing and non-existing global_indexes
        keys = partition.kv_retrieve_keys([5, 99])

        assert keys == ["existing_key", None]

    def test_kv_retrieve_keys_empty_list(self):
        """Test kv_retrieve_keys handles empty global_index list."""
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="kv_test_partition")

        keys = partition.kv_retrieve_keys([])

        assert keys == []

    def test_kv_retrieve_keys_partial_match(self):
        """Test kv_retrieve_keys with partial global_index matches."""
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="kv_test_partition")

        partition.keys_mapping = {"key_1": 10, "key_2": 20, "key_3": 30}
        partition.revert_keys_mapping = {10: "key_1", 20: "key_2", 30: "key_3"}

        # Request only some of the global_indexes
        keys = partition.kv_retrieve_keys([10, 30])

        assert keys == ["key_1", "key_3"]


class TestFieldMetaIntegration:
    """Unit tests for DataPartitionStatus integration with FieldMeta.

    Tests that _update_field_metadata correctly updates underlying FieldMeta state,
    and clear_data properly handles FieldMeta when partition becomes empty or partially empty.
    """

    def _make_partition(self):
        from transfer_queue.controller import DataPartitionStatus

        return DataPartitionStatus(partition_id="fieldmeta_integration_test")

    def test_update_field_metadata_creates_fieldmeta(self):
        """Test that _update_field_metadata creates FieldMeta for new fields."""
        partition = self._make_partition()

        # Update with some field metadata
        partition._update_field_metadata(
            global_indexes=[0, 1, 2],
            field_schema={
                "input_ids": {"dtype": "torch.int32", "shape": (512,), "is_nested": False, "is_non_tensor": False},
                "attention_mask": {"dtype": "torch.bool", "shape": (512,), "is_nested": False, "is_non_tensor": False},
            },
        )

        # Verify FieldMeta was created for both fields
        assert "input_ids" in partition.field_metadata
        assert "attention_mask" in partition.field_metadata

        # Verify FieldMeta properties
        input_ids_meta = partition.field_metadata["input_ids"]
        assert input_ids_meta.dtype == "torch.int32"
        assert input_ids_meta.shape == (512,)
        assert input_ids_meta.is_nested is False
        assert input_ids_meta.is_non_tensor is False
        assert input_ids_meta.global_indexes == {0, 1, 2}

        attention_mask_meta = partition.field_metadata["attention_mask"]
        assert attention_mask_meta.dtype == "torch.bool"
        assert attention_mask_meta.shape == (512,)

    def test_update_field_metadata_incremental_add(self):
        """Test that _update_field_metadata correctly handles incremental field additions."""
        partition = self._make_partition()

        # First update
        partition._update_field_metadata(
            global_indexes=[0, 1],
            field_schema={"field_a": {"dtype": "torch.int32", "shape": (16,)}},
        )

        field_meta = partition.field_metadata["field_a"]
        assert field_meta.dtype == "torch.int32"
        assert field_meta.shape == (16,)
        assert field_meta.global_indexes == {0, 1}

        # Second update with new indexes
        partition._update_field_metadata(
            global_indexes=[2, 3],
            field_schema={"field_a": {"dtype": "torch.int32", "shape": (16,)}},
        )

        # Verify indexes were added
        assert field_meta.global_indexes == {0, 1, 2, 3}
        assert field_meta.dtype == "torch.int32"
        assert field_meta.shape == (16,)

    def test_update_field_metadata_dtype_conflict_raises(self):
        """Test that _update_field_metadata raises error on dtype conflict."""
        import pytest

        partition = self._make_partition()

        # First update
        partition._update_field_metadata(
            global_indexes=[0],
            field_schema={"field_x": {"dtype": "torch.int32", "shape": (16,)}},
        )

        # Second update with conflicting dtype should raise
        with pytest.raises(ValueError, match="dtype mismatch"):
            partition._update_field_metadata(
                global_indexes=[1],
                field_schema={"field_x": {"dtype": "torch.float64", "shape": (16,)}},
            )

    def test_update_field_metadata_shape_conflict_promotes_nested(self):
        """Test that shape conflict promotes field to nested."""
        partition = self._make_partition()

        # First update with shape (256,)
        partition._update_field_metadata(
            global_indexes=[0],
            field_schema={"field_nested": {"dtype": "torch.float32", "shape": (256,)}},
        )

        # Second update with different shape (128,)
        partition._update_field_metadata(
            global_indexes=[1],
            field_schema={"field_nested": {"dtype": "torch.float32", "shape": (128,)}},
        )

        field_meta = partition.field_metadata["field_nested"]
        # Should now be nested
        assert field_meta.is_nested is True
        assert field_meta.shape is None
        # Both shapes should be tracked
        assert 0 in field_meta.per_sample_shapes
        assert 1 in field_meta.per_sample_shapes
        assert field_meta.per_sample_shapes[0] == (256,)
        assert field_meta.per_sample_shapes[1] == (128,)

    def test_update_field_metadata_with_custom_backend_meta(self):
        """Test that _update_field_metadata correctly stores custom_backend_meta."""
        partition = self._make_partition()

        partition._update_field_metadata(
            global_indexes=[0, 1, 2],
            field_schema={"field_a": {"dtype": "torch.int32"}},
            custom_backend_meta={
                0: {"field_a": {"token_count": 100}},
                1: {"field_a": {"token_count": 200}},
                2: {"field_a": {"token_count": 300}},
            },
        )

        # Verify custom_backend_meta was stored
        assert 0 in partition.field_custom_backend_meta
        assert partition.field_custom_backend_meta[0]["field_a"]["token_count"] == 100
        assert partition.field_custom_backend_meta[1]["field_a"]["token_count"] == 200
        assert partition.field_custom_backend_meta[2]["field_a"]["token_count"] == 300

    def test_update_field_metadata_empty_indexes_is_noop(self):
        """Test that _update_field_metadata with empty indexes does nothing."""
        partition = self._make_partition()

        # Empty update should not raise and should not create any field_metadata
        partition._update_field_metadata(
            global_indexes=[],
            field_schema={},
        )

        assert partition.field_metadata == {}

    def test_clear_data_removes_samples_from_fieldmeta(self):
        """Test that clear_data correctly removes samples from FieldMeta."""
        partition = self._make_partition()

        # Set up some data using update_production_status (which properly initializes global_indexes)
        partition.update_production_status(
            global_indices=[0, 1, 2, 3, 4],
            field_names=["field_a", "field_b"],
            field_schema={
                "field_a": {"dtype": "torch.int32", "shape": (16,)},
                "field_b": {"dtype": "torch.float32", "shape": (32,)},
            },
        )

        # Verify initial state
        assert partition.field_metadata["field_a"].global_indexes == {0, 1, 2, 3, 4}
        assert partition.field_metadata["field_b"].global_indexes == {0, 1, 2, 3, 4}
        assert partition.global_indexes == {0, 1, 2, 3, 4}

        # Clear some samples (0, 2, 4)
        partition.clear_data([0, 2, 4], clear_consumption=False)

        # Verify samples were removed from FieldMeta
        assert partition.field_metadata["field_a"].global_indexes == {1, 3}
        assert partition.field_metadata["field_b"].global_indexes == {1, 3}

    def test_clear_data_all_samples_clears_fieldmeta_when_empty_partition(self):
        """Clearing the last rows removes their metadata while optionally keeping consumption."""
        partition = self._make_partition()

        assert partition.update_production_status(
            global_indices=[0, 1, 2],
            field_names=["field_a", "field_b"],
            field_schema={
                "field_a": {"dtype": "torch.int32", "shape": (16,)},
                "field_b": {
                    "dtype": "torch.float32",
                    "is_nested": True,
                    "per_sample_shapes": {0: (16,), 1: (32,), 2: (64,)},
                },
            },
            custom_backend_meta={0: {"field_a": "a0"}, 2: {"field_b": "b2"}},
        )
        partition.set_custom_meta({0: {"tag": "a"}, 2: {"tag": "c"}})
        partition.keys_mapping = {"a": 0, "b": 1, "c": 2}
        partition.revert_keys_mapping = {0: "a", 1: "b", 2: "c"}
        partition.mark_consumed("reader", [0, 1])

        partition.clear_data([0, 1, 2], clear_consumption=False)

        assert partition.field_metadata == {}
        assert partition.global_indexes == set()
        assert partition.production_status.count_nonzero().item() == 0
        assert partition.consumption_status["reader"][:3].tolist() == [1, 1, 0]
        assert partition.custom_meta == {}
        assert partition.field_custom_backend_meta == {}
        assert partition.keys_mapping == {}
        assert partition.revert_keys_mapping == {}

    def test_clear_data_nested_field_becomes_regular(self):
        """Test that nested FieldMeta becomes regular when remaining samples have same shape."""
        partition = self._make_partition()

        # Create nested field with different shapes using update_production_status
        partition.update_production_status(
            global_indices=[0, 1],
            field_names=["nested_field"],
            field_schema={"nested_field": {"dtype": "torch.float32", "shape": (256,)}},
        )
        partition.update_production_status(
            global_indices=[2],
            field_names=["nested_field"],
            field_schema={"nested_field": {"dtype": "torch.float32", "shape": (128,)}},
        )

        # Verify it's nested
        assert partition.field_metadata["nested_field"].is_nested is True
        assert partition.field_metadata["nested_field"].global_indexes == {0, 1, 2}
        assert partition.field_metadata["nested_field"].per_sample_shapes == {0: (256,), 1: (256,), 2: (128,)}

        # Clear the sample with different shape (index 2)
        partition.clear_data([2], clear_consumption=False)

        # Now only samples 0, 1 remain with same shape (256,)
        # FieldMeta should become non-nested
        field_meta = partition.field_metadata["nested_field"]
        assert field_meta.is_nested is False
        assert field_meta.shape == (256,)
        assert field_meta.global_indexes == {0, 1}
        assert field_meta.per_sample_shapes == {}

    def test_clear_fields_keeps_samples_and_other_columns(self):
        """Clearing one sample's field leaves the field's schema for other samples intact."""
        partition = self._make_partition()
        t4 = {"dtype": "torch.float32", "shape": (4,), "is_nested": False, "is_non_tensor": False}
        partition.update_production_status([0, 1, 2], ["pv", "ids"], {"pv": t4, "ids": t4})
        partition.keys_mapping = {"a": 0, "b": 1, "c": 2}
        partition.custom_meta = {0: {"tag": "a"}}
        partition.field_custom_backend_meta = {0: {"pv": "m0", "ids": "i0"}}
        partition.mark_consumed("task", [0, 1, 2])

        partition.clear_fields([0], ["pv"])

        pv_col = partition.field_name_mapping["pv"]
        ids_col = partition.field_name_mapping["ids"]
        assert partition.production_status[:3, pv_col].tolist() == [0, 1, 1]
        assert partition.production_status[:3, ids_col].tolist() == [1, 1, 1]
        assert partition.field_metadata["pv"].to_batch_schema([1, 2])["shape"] == (4,)
        assert partition.field_metadata["pv"].global_indexes == {1, 2}
        assert partition.field_custom_backend_meta[0] == {"ids": "i0"}
        assert partition.global_indexes == {0, 1, 2}
        assert partition.keys_mapping["a"] == 0
        assert partition.custom_meta[0] == {"tag": "a"}
        assert partition.consumption_status["task"].tolist() == [1, 1, 1]

        nested = {"dtype": "torch.float32", "is_nested": True, "per_sample_shapes": {3: (3,), 4: (7,)}}
        assert partition.update_production_status([3, 4], ["pv"], {"pv": nested})
        assert partition.field_metadata["pv"].per_sample_shapes == {1: (4,), 2: (4,), 3: (3,), 4: (7,)}

    def test_clear_fields_drops_fieldmeta_when_no_sample_holds_it(self):
        from transfer_queue.controller import FieldMeta

        partition = self._make_partition()
        t4 = {"dtype": "torch.float32", "shape": (4,), "is_nested": False, "is_non_tensor": False}
        schema = {
            "pv": t4,
            "ragged": {"dtype": "torch.float32", "is_nested": True, "per_sample_shapes": {0: (3,), 1: (7,)}},
            "text": {"dtype": None, "is_non_tensor": True},
        }
        assert partition.update_production_status([0, 1], list(schema), schema)
        removed_metadata = list(partition.field_metadata.values())

        partition.clear_fields([0, 1], [*schema, "missing"])

        assert partition.field_metadata == {}
        assert partition.global_indexes == {0, 1}
        assert all(meta == FieldMeta() for meta in removed_metadata)

        new_schema = {**t4, "dtype": "torch.int64", "shape": (2,)}
        assert partition.update_production_status([0, 1], ["pv"], {"pv": new_schema})
        assert partition.field_metadata["pv"].to_batch_schema([0, 1]) == new_schema

    def test_unfinalized_write_records_metadata_but_stays_hidden(self):
        partition = self._make_partition()
        t4 = {"dtype": "torch.float32", "shape": (4,), "is_nested": False, "is_non_tensor": False}
        partition.update_production_status([0, 1], ["pv"], {"pv": t4})

        assert partition.update_production_status([1], ["pv"], {"pv": t4}, ready=False)
        assert partition.field_metadata["pv"].global_indexes == {0, 1}
        assert partition.scan_data_status(["pv"], task_name="trainer") == [0]

        partition.update_production_status([1], ["pv"], {"pv": t4})
        assert partition.scan_data_status(["pv"], task_name="trainer") == [0, 1]

    def test_dtype_conflict_leaves_readiness_unchanged(self):
        import pytest

        partition = self._make_partition()
        f32 = {"dtype": "torch.float32", "shape": (4,), "is_nested": False, "is_non_tensor": False}
        i64 = {**f32, "dtype": "torch.int64"}
        partition.update_production_status([0, 1], ["pv"], {"pv": f32})

        with pytest.raises(ValueError, match="dtype mismatch"):
            partition.update_production_status([1], ["pv"], {"pv": i64}, ready=False)
        assert partition.scan_data_status(["pv"], task_name="trainer") == [0, 1]
        assert partition.field_metadata["pv"].dtype == "torch.float32"

    def test_update_production_status_updates_field_metadata(self):
        """Test that update_production_status correctly updates field_metadata via _update_field_metadata."""
        partition = self._make_partition()

        # Use update_production_status (which internally calls _update_field_metadata)
        partition.update_production_status(
            global_indices=[0, 1, 2],
            field_names=["input_ids", "attention_mask"],
            field_schema={
                "input_ids": {"dtype": "torch.int32", "shape": (512,), "is_nested": False, "is_non_tensor": False},
                "attention_mask": {"dtype": "torch.bool", "shape": (512,), "is_nested": False, "is_non_tensor": False},
            },
        )

        # Verify field_metadata was updated
        assert "input_ids" in partition.field_metadata
        assert "attention_mask" in partition.field_metadata
        assert partition.field_metadata["input_ids"].dtype == "torch.int32"
        assert partition.field_metadata["attention_mask"].dtype == "torch.bool"

    def test_fieldmeta_global_indexes_in_sync_with_partition(self):
        """Test that FieldMeta global_indexes stays in sync with partition's global_indexes."""
        partition = self._make_partition()

        # Add data
        partition.update_production_status(
            global_indices=[0, 1, 2, 3, 4],
            field_names=["field_a"],
            field_schema={"field_a": {"dtype": "torch.int32", "shape": (16,)}},
        )

        # Verify sync
        assert partition.global_indexes == {0, 1, 2, 3, 4}
        assert partition.field_metadata["field_a"].global_indexes == {0, 1, 2, 3, 4}

    def test_fieldmeta_to_batch_schema_regular(self):
        """Test that FieldMeta.to_batch_schema works correctly for regular tensors."""
        partition = self._make_partition()

        # Create a regular field
        partition.update_production_status(
            global_indices=[0, 1, 2],
            field_names=["regular_field"],
            field_schema={"regular_field": {"dtype": "torch.float32", "shape": (512,), "is_nested": False}},
        )

        field_meta = partition.field_metadata["regular_field"]
        schema = field_meta.to_batch_schema([0, 1, 2])

        assert schema == {
            "dtype": "torch.float32",
            "shape": (512,),
            "is_nested": False,
            "is_non_tensor": False,
        }
        assert "per_sample_shapes" not in schema

    def test_fieldmeta_to_batch_schema_nested(self):
        """Test that FieldMeta.to_batch_schema works correctly for nested tensors."""
        partition = self._make_partition()

        # Create nested field
        partition.update_production_status(
            global_indices=[0, 1],
            field_names=["nested_field"],
            field_schema={
                "nested_field": {"dtype": "torch.float32", "is_nested": True, "per_sample_shapes": {0: (3,), 1: (5,)}}
            },
        )

        field_meta = partition.field_metadata["nested_field"]
        schema = field_meta.to_batch_schema([0, 1])

        assert schema["is_nested"] is True
        assert schema["per_sample_shapes"] == [(3,), (5,)]

    def test_fieldmeta_to_batch_schema_nested_different_order(self):
        """Test that FieldMeta.to_batch_schema returns shapes in requested order."""
        partition = self._make_partition()

        # Create nested field
        partition.update_production_status(
            global_indices=[0, 1, 2],
            field_names=["nested_field"],
            field_schema={
                "nested_field": {
                    "dtype": "torch.float32",
                    "is_nested": True,
                    "per_sample_shapes": {0: (3,), 1: (5,), 2: (7,)},
                }
            },
        )

        field_meta = partition.field_metadata["nested_field"]
        # Request in different order
        schema = field_meta.to_batch_schema([2, 0, 1])

        assert schema["per_sample_shapes"] == [(7,), (3,), (5,)]

    def test_fieldmeta_to_batch_schema_nested_missing_sample(self):
        """Test that FieldMeta.to_batch_schema returns None for missing samples."""
        partition = self._make_partition()

        # Create nested field with only one sample
        partition.update_production_status(
            global_indices=[0],
            field_names=["nested_field"],
            field_schema={
                "nested_field": {"dtype": "torch.float32", "is_nested": True, "per_sample_shapes": {0: (3,)}}
            },
        )

        field_meta = partition.field_metadata["nested_field"]
        # Request samples where one doesn't exist
        schema = field_meta.to_batch_schema([0, 1])

        assert schema["per_sample_shapes"] == [(3,), None]


def test_index_manager_balances_each_partition_across_storage_units():
    """Alternating one-row allocations put every row of a partition on one unit before."""
    from transfer_queue.controller import PartitionIndexManager

    manager = PartitionIndexManager()
    manager.set_num_storage_units(2)
    for _ in range(4):
        manager.allocate_indexes("__public__", 1)
        manager.allocate_indexes("train", 1)
    for partition_id in ("__public__", "train"):
        assert sorted(idx % 2 for idx in manager.partition_to_indexes[partition_id]) == [0, 0, 1, 1]

    manager.release_indexes("train", [idx for idx in manager.partition_to_indexes["train"] if idx % 2 == 0])
    manager.allocate_indexes("val", 3)
    assert sorted(idx % 2 for idx in manager.partition_to_indexes["val"]) == [0, 0, 1]
    assert manager.unit_loads["train"] == [0, 2]

    reusable = manager.reusable_indexes
    manager.set_num_storage_units(2, reusable)
    assert sorted(manager.reusable_indexes) == sorted(reusable)
    assert manager.unit_loads == {"__public__": [2, 2], "train": [0, 2], "val": [2, 1]}


def test_index_manager_with_one_unit_reuses_fifo():
    from transfer_queue.controller import PartitionIndexManager

    manager = PartitionIndexManager()
    assert manager.allocate_indexes("p", 3) == [0, 1, 2]
    manager.release_indexes("p", [2, 0])
    assert manager.allocate_indexes("q", 3) == [2, 0, 3]


class TestFieldLinks:
    """Rows of a partition linking to a public row through DataPartitionStatus.link_fields."""

    SCHEMA = {"x": {"dtype": "torch.int64", "shape": (3,), "is_nested": False, "is_non_tensor": False}}

    def _public(self):
        """Public row 0 holds ``x``."""
        from transfer_queue.controller import PUBLIC_PARTITION, DataPartitionStatus

        public = DataPartitionStatus(partition_id=PUBLIC_PARTITION)
        assert public.update_production_status([0], ["x"], field_schema=self.SCHEMA)
        return public

    def test_source_index_follows_link_put_and_clear(self):
        from transfer_queue.controller import DataPartitionStatus

        public = self._public()
        partition = DataPartitionStatus(partition_id="train")
        partition.link_fields([1, 2], public, 0, ["x"])
        assert partition.linked_by == {0: {1, 2}}
        assert partition.field_metadata["x"].shape == (3,) and partition.production_status[[1, 2], 0].tolist() == [1, 1]
        assert partition.linked_sources([0], ["x"]) == {0} and partition.linked_sources([0], ["y"]) == set()

        assert partition.update_production_status([1], ["x"], field_schema=self.SCHEMA)
        partition.clear_data([2])

        assert partition.links == {} and partition.linked_by == {}
        assert partition.linked_sources([0]) == set()

    def test_checkpoint_saved_before_links_still_loads(self):
        import pickle

        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="old")
        del partition.links, partition.linked_by
        partition = pickle.loads(pickle.dumps(partition))

        partition.link_fields([1], self._public(), 0, ["x"])
        assert partition.linked_by == {0: {1}}


class TestMetadataInvariants:
    """Regression tests for FieldMeta nested-schema collapse invariants."""

    def test_remove_samples_keeps_nested_when_non_tensor_or_none_shape_remains(self):
        from transfer_queue.controller import DataPartitionStatus

        partition = DataPartitionStatus(partition_id="mixed_nested")
        t4 = {"dtype": "torch.float32", "shape": (4,), "is_nested": False, "is_non_tensor": False}
        t8 = {"dtype": "torch.float32", "shape": (8,), "is_nested": False, "is_non_tensor": False}
        non_tensor = {"dtype": None, "shape": None, "is_nested": False, "is_non_tensor": True}

        assert partition.update_production_status([0], ["col"], {"col": t4})
        assert partition.update_production_status([1], ["col"], {"col": t8})
        assert partition.update_production_status([2], ["col"], {"col": non_tensor})
        assert partition.field_metadata["col"].is_nested is True

        partition.clear_data([1])
        assert partition.field_metadata["col"].is_nested is True
        assert partition.field_metadata["col"].shape is None

        # Also ensure a nested column with None per-sample shape never collapses into regular shape=None.
        none_nested = DataPartitionStatus(partition_id="none_nested")
        assert none_nested.update_production_status(
            [0],
            ["col"],
            {"col": {"dtype": None, "shape": None, "is_nested": True, "per_sample_shapes": {0: None}}},
        )
        none_nested.clear_data([99])
        assert none_nested.field_metadata["col"].is_nested is True
