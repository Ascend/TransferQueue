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
import pickle
from uuid import uuid4

import numpy as np
import pytest
import ray
import torch
from msgspec import msgpack

from transfer_queue.client import AsyncTransferQueueClient
from transfer_queue.controller import TQ_CONTROLLER_ZMQ_MAX_SOCKETS, TransferQueueController
from transfer_queue.metadata import BatchMeta
from transfer_queue.storage.managers.base import StorageManager
from transfer_queue.utils.checkpoint_utils import validate_checkpoint
from transfer_queue.utils.zmq_backend import CONTEXT_SOCKET_LIMIT, zmq
from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType, create_zmq_socket

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@pytest.fixture(scope="function")
def ray_setup():
    if ray.is_initialized():
        ray.shutdown()
    ray.init(
        ignore_reinit_error=True,
        runtime_env={"env_vars": {"RAY_DEBUG": "1", "RAY_DEDUP_LOGS": "0"}},
        log_to_driver=True,
    )
    yield
    if ray.is_initialized():
        ray.shutdown()
        logger.info("Ray has been shut down completely after test")


class TestTransferQueueController:
    def test_controller_with_single_partition(self, ray_setup):
        gbs = 8
        num_n_samples = 4

        tq_controller = TransferQueueController.remote()

        # Test get metadata in insert mode
        partition_id = "train_0"
        data_fields = ["prompt_ids", "attention_mask"]
        metadata = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=gbs * num_n_samples,
                partition_id=partition_id,
                mode="insert",
            )
        )

        assert metadata.global_indexes == list(range(gbs * num_n_samples))
        assert metadata.partition_ids[0] == "train_0"
        # In insert mode, production_status should be all zeros (NOT_PRODUCED)
        assert metadata.production_status is not None and all(metadata.production_status == 0)
        partition_index_range = ray.get(tq_controller.get_partition_index_range.remote(partition_id))
        assert partition_index_range == list(range(gbs * num_n_samples))

        print("✓ Initial get metadata correct")

        # Test update production status
        field_schema = {
            "prompt_ids": {"dtype": "torch.int64", "shape": (32,)},
            "attention_mask": {"dtype": "torch.bool", "shape": (32,)},
        }
        success = ray.get(
            tq_controller.update_production_status.remote(
                partition_id=partition_id,
                global_indexes=metadata.global_indexes,
                field_schema=field_schema,
                custom_backend_meta=None,
            )
        )
        assert success
        partition = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        assert partition.production_status is not None
        assert partition.production_status.size(0) == gbs * num_n_samples

        # Test for get production status
        global_index, production_status = ray.get(
            tq_controller.get_production_status.remote(
                partition_id=partition_id,
                data_fields=data_fields,
            )
        )
        # Verify global_index contains all expected indexes
        assert torch.equal(global_index, torch.tensor(range(gbs * num_n_samples), dtype=torch.long))
        # Verify all samples are produced for all fields (status should be 1)
        expected_production_status = torch.ones(gbs * num_n_samples, len(metadata.field_names), dtype=torch.int8)
        assert torch.equal(production_status, expected_production_status)
        print("✓ Get production status returns correct global_index and production_status")

        # Total fields should match the number of fields we added
        assert partition.total_fields_num == len(data_fields)

        # Allocated fields should be at least the number of actual fields
        assert partition.allocated_fields_num >= partition.total_fields_num

        # Check production status for the fields we added
        assert torch.equal(
            sum(partition.production_status[:, : len(data_fields)]),
            torch.Tensor([gbs * num_n_samples, gbs * num_n_samples]),
        )

        # Any additional allocated fields should be zero (unused)
        if partition.allocated_fields_num > len(data_fields):
            assert torch.equal(
                sum(partition.production_status[:, len(data_fields) :]),
                torch.zeros(1 * (partition.allocated_fields_num - len(data_fields))),
            )

        print(f"✓ Updated production status for partition {partition_id}")

        # Test for get consumption status BEFORE consumption
        global_index, consumption_status = ray.get(
            tq_controller.get_consumption_status.remote(
                partition_id=partition_id,
                task_name="generate_sequences",
            )
        )
        # Verify global_index
        assert torch.equal(global_index, torch.tensor(range(gbs * num_n_samples), dtype=torch.long))
        # Verify all samples are NOT consumed yet (status should be 0)
        expected_consumption_status_before = torch.zeros(gbs * num_n_samples, dtype=torch.int8)
        assert torch.equal(consumption_status, expected_consumption_status_before)
        print("✓ Get consumption status returns correct global_index and status (before consumption)")

        # Test get metadate in fetch mode
        gen_meta = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=["prompt_ids"],
                batch_size=gbs * num_n_samples,
                partition_id=partition_id,
                mode="fetch",
                task_name="generate_sequences",
            )
        )

        assert gen_meta.global_indexes == list(range(gbs * num_n_samples))
        assert gen_meta.partition_ids[0] == "train_0"
        assert gen_meta.field_names == ["prompt_ids"]
        partition = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        assert torch.equal(partition.consumption_status["generate_sequences"], torch.ones(gbs * num_n_samples))
        print("✓ Get metadata in fetch mode correct")

        # Test for get consumption status AFTER consumption
        global_index, consumption_status = ray.get(
            tq_controller.get_consumption_status.remote(
                partition_id=partition_id,
                task_name="generate_sequences",
            )
        )
        # Verify global_index
        assert torch.equal(global_index, torch.tensor(range(gbs * num_n_samples), dtype=torch.long))
        # Verify all samples are consumed (status should be 1)
        expected_consumption_status_after = torch.ones(gbs * num_n_samples, dtype=torch.int8)
        assert torch.equal(consumption_status, expected_consumption_status_after)
        print("✓ Get consumption status returns correct global_index and status (after consumption)")

        # Test get clear meta
        clear_meta = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=gen_meta.field_names,
                partition_id=partition_id,
                mode="force_fetch",
            )
        )
        assert clear_meta.global_indexes == list(range(gbs * num_n_samples))
        # In insert mode with no fields, field_schema should be empty
        assert clear_meta.field_names == gen_meta.field_names
        print("✓ Clear metadata correct")

        # Test clear_partition
        ray.get(tq_controller.clear_partition.remote(partition_id))
        partition = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        partition_index_range = ray.get(tq_controller.get_partition_index_range.remote(partition_id))
        assert partition_index_range == []
        assert partition is None
        print("✓ Clear partition correct")

    def test_controller_reset_consumption(self, ray_setup):
        """Test reset_consumption functionality - allows data to be re-consumed"""
        gbs = 4
        num_n_samples = 2
        partition_id = "test_reset_consumption"

        tq_controller = TransferQueueController.remote()

        # Step 1: Create metadata in insert mode
        data_fields = ["prompt_ids", "attention_mask"]
        metadata = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=gbs * num_n_samples,
                partition_id=partition_id,
                mode="insert",
            )
        )
        assert metadata.global_indexes == list(range(gbs * num_n_samples))

        # Step 2: Update production status
        field_schema = {
            "prompt_ids": {"dtype": "torch.int64", "shape": (32,)},
            "attention_mask": {"dtype": "torch.bool", "shape": (32,)},
        }
        success = ray.get(
            tq_controller.update_production_status.remote(
                partition_id=partition_id,
                global_indexes=metadata.global_indexes,
                field_schema=field_schema,
            )
        )
        assert success

        # Step 3: Verify consumption status BEFORE consumption (should be all zeros)
        global_index, consumption_status = ray.get(
            tq_controller.get_consumption_status.remote(
                partition_id=partition_id,
                task_name="generate_sequences",
            )
        )
        expected_consumption_before = torch.zeros(gbs * num_n_samples, dtype=torch.int8)
        assert torch.equal(consumption_status, expected_consumption_before)
        print("✓ Consumption status before fetch is all zeros")

        # Step 4: Fetch data (mark as consumed)
        gen_meta = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=["prompt_ids"],
                batch_size=gbs * num_n_samples,
                partition_id=partition_id,
                mode="fetch",
                task_name="generate_sequences",
            )
        )
        assert gen_meta.global_indexes == list(range(gbs * num_n_samples))

        # Step 5: Verify consumption status AFTER consumption (should be all ones)
        global_index, consumption_status = ray.get(
            tq_controller.get_consumption_status.remote(
                partition_id=partition_id,
                task_name="generate_sequences",
            )
        )
        expected_consumption_after = torch.ones(gbs * num_n_samples, dtype=torch.int8)
        assert torch.equal(consumption_status, expected_consumption_after)
        print("✓ Consumption status after fetch is all ones")

        # Step 6: Reset consumption for specific task
        ray.get(
            tq_controller.reset_consumption.remote(
                partition_id=partition_id,
                task_name="generate_sequences",
            )
        )

        # Step 7: Verify consumption status is reset (should be all zeros again)
        global_index, consumption_status = ray.get(
            tq_controller.get_consumption_status.remote(
                partition_id=partition_id,
                task_name="generate_sequences",
            )
        )
        expected_consumption_reset = torch.zeros(gbs * num_n_samples, dtype=torch.int8)
        assert torch.equal(consumption_status, expected_consumption_reset)
        print("✓ Consumption status after reset is all zeros")

        # Step 8: Consume again and test reset all tasks
        gen_meta_2 = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=["prompt_ids"],
                batch_size=gbs * num_n_samples,
                partition_id=partition_id,
                mode="fetch",
                task_name="generate_sequences",
            )
        )
        assert gen_meta_2.global_indexes == list(range(gbs * num_n_samples))

        # Also consume with another task
        gen_meta_3 = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=["attention_mask"],
                batch_size=gbs * num_n_samples,
                partition_id=partition_id,
                mode="fetch",
                task_name="another_task",
            )
        )
        assert gen_meta_3.global_indexes == list(range(gbs * num_n_samples))

        # Verify both tasks have consumed
        _, consumption_status_task1 = ray.get(
            tq_controller.get_consumption_status.remote(
                partition_id=partition_id,
                task_name="generate_sequences",
            )
        )
        _, consumption_status_task2 = ray.get(
            tq_controller.get_consumption_status.remote(
                partition_id=partition_id,
                task_name="another_task",
            )
        )
        assert torch.equal(consumption_status_task1, torch.ones(gbs * num_n_samples, dtype=torch.int8))
        assert torch.equal(consumption_status_task2, torch.ones(gbs * num_n_samples, dtype=torch.int8))
        print("✓ Both tasks consumed successfully")

        # Step 9: Reset all tasks (task_name=None)
        ray.get(
            tq_controller.reset_consumption.remote(
                partition_id=partition_id,
                task_name=None,  # Reset all tasks
            )
        )

        # Step 10: Verify all tasks are reset
        _, consumption_status_task1_reset = ray.get(
            tq_controller.get_consumption_status.remote(
                partition_id=partition_id,
                task_name="generate_sequences",
            )
        )
        _, consumption_status_task2_reset = ray.get(
            tq_controller.get_consumption_status.remote(
                partition_id=partition_id,
                task_name="another_task",
            )
        )
        assert torch.equal(consumption_status_task1_reset, torch.zeros(gbs * num_n_samples, dtype=torch.int8))
        assert torch.equal(consumption_status_task2_reset, torch.zeros(gbs * num_n_samples, dtype=torch.int8))
        print("✓ Reset all tasks successful - both tasks have zero consumption status")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))
        print("✓ Reset consumption test completed successfully")

    def test_controller_with_multi_partitions(self, ray_setup):
        gbs_1 = 8
        num_n_samples_1 = 4
        partition_id_1 = "train_0"

        gbs_2 = 16
        num_n_samples_2 = 1
        partition_id_2 = "val_0"

        gbs_3 = 32
        num_n_samples_3 = 2
        partition_id_3 = "train_1"

        tq_controller = TransferQueueController.remote()

        # Test get metadata in insert mode
        data_fields = ["prompt_ids", "attention_mask"]
        metadata = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=gbs_1 * num_n_samples_1,
                partition_id=partition_id_1,
                mode="insert",
            )
        )

        # Test update production status
        field_schema = {
            "prompt_ids": {"dtype": "torch.int64", "shape": (32,)},
            "attention_mask": {"dtype": "torch.bool", "shape": (32,)},
        }
        success = ray.get(
            tq_controller.update_production_status.remote(
                partition_id=partition_id_1,
                global_indexes=metadata.global_indexes,
                field_schema=field_schema,
            )
        )
        assert success

        # Verify get production status returns correct data
        global_index_1, production_status_1 = ray.get(
            tq_controller.get_production_status.remote(
                partition_id=partition_id_1,
                data_fields=data_fields,
            )
        )
        expected_global_index_1 = torch.tensor(range(gbs_1 * num_n_samples_1), dtype=torch.long)
        assert torch.equal(global_index_1, expected_global_index_1)
        expected_production_status_1 = torch.ones(gbs_1 * num_n_samples_1, len(data_fields), dtype=torch.int8)
        assert torch.equal(production_status_1, expected_production_status_1)
        print("✓ Get production status for partition_1 returns correct global_index and status")

        # Test get metadate in fetch mode
        gen_meta = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=["prompt_ids"],
                batch_size=gbs_1 * num_n_samples_1,
                partition_id=partition_id_1,
                mode="fetch",
                task_name="generate_sequences",
            )
        )
        assert gen_meta

        # Verify get consumption status after fetch (samples should be consumed)
        global_index_1_consumed, consumption_status_1 = ray.get(
            tq_controller.get_consumption_status.remote(
                partition_id=partition_id_1,
                task_name="generate_sequences",
            )
        )
        assert torch.equal(global_index_1_consumed, expected_global_index_1)
        expected_consumption_status_1 = torch.ones(gbs_1 * num_n_samples_1, dtype=torch.int8)
        assert torch.equal(consumption_status_1, expected_consumption_status_1)
        print("✓ Get consumption status for partition_1 returns correct global_index and status (after fetch)")

        # Test get clear meta
        clear_meta = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=gen_meta.field_names,
                partition_id=partition_id_1,
                mode="force_fetch",
            )
        )
        assert clear_meta

        # =========================partition 2=============================#
        data_fields = ["prompt_ids", "attention_mask"]
        val_metadata = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=gbs_2 * num_n_samples_2,
                partition_id=partition_id_2,
                mode="insert",
            )
        )

        part1_index_range = gbs_1 * num_n_samples_1
        part2_index_range = gbs_2 * num_n_samples_2
        assert val_metadata.global_indexes == list(range(part1_index_range, part2_index_range + part1_index_range))
        assert val_metadata.partition_ids[0] == "val_0"
        # In insert mode, production_status should be all zeros (NOT_PRODUCED)
        assert val_metadata.production_status is not None and all(val_metadata.production_status == 0)
        partition_index_range = ray.get(tq_controller.get_partition_index_range.remote(partition_id_2))
        assert partition_index_range == list(range(part1_index_range, part2_index_range + part1_index_range))

        # Update production status
        field_schema = {
            "prompt_ids": {"dtype": "torch.int64", "shape": (32,)},
            "attention_mask": {"dtype": "torch.bool", "shape": (32,)},
        }
        success = ray.get(
            tq_controller.update_production_status.remote(
                partition_id=partition_id_2,
                global_indexes=val_metadata.global_indexes,
                field_schema=field_schema,
            )
        )
        assert success

        # Verify get production status for partition_2
        global_index_2, production_status_2 = ray.get(
            tq_controller.get_production_status.remote(
                partition_id=partition_id_2,
                data_fields=data_fields,
            )
        )
        expected_global_index_2 = torch.tensor(
            range(part1_index_range, part2_index_range + part1_index_range), dtype=torch.long
        )
        assert torch.equal(global_index_2, expected_global_index_2)
        expected_production_status_2 = torch.ones(part2_index_range, len(data_fields), dtype=torch.int8)
        assert torch.equal(production_status_2, expected_production_status_2)
        print("✓ Get production status for partition_2 returns correct global_index and status")

        # Verify get consumption status for partition_2 (before consumption - should be all zeros)
        global_index_2_consumed, consumption_status_2 = ray.get(
            tq_controller.get_consumption_status.remote(
                partition_id=partition_id_2,
                task_name="generate_sequences",
            )
        )
        assert torch.equal(global_index_2_consumed, expected_global_index_2)
        expected_consumption_status_2 = torch.zeros(part2_index_range, dtype=torch.int8)
        assert torch.equal(consumption_status_2, expected_consumption_status_2)
        print("✓ Get consumption status for partition_2 returns correct global_index and status (before consumption)")

        # Clear partition 1
        partition_index_range_1 = ray.get(tq_controller.get_partition_index_range.remote(partition_id_1))
        assert partition_index_range_1
        ray.get(tq_controller.clear_partition.remote(partition_id_1))
        partition_1_after_clear = ray.get(tq_controller.get_partition_snapshot.remote(partition_id_1))
        partition_index_range_1_after_clear = ray.get(tq_controller.get_partition_index_range.remote(partition_id_1))

        assert not partition_index_range_1_after_clear
        assert partition_1_after_clear is None
        assert partition_index_range_1_after_clear == []

        partition_2 = ray.get(tq_controller.get_partition_snapshot.remote(partition_id_2))
        partition_index_range_2 = ray.get(tq_controller.get_partition_index_range.remote(partition_id_2))
        assert partition_index_range_2 == [32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]
        assert torch.all(
            partition_2.production_status[list(partition_index_range_2), : len(val_metadata.field_names)] == 1
        )
        print("✓ Only clear partition 1 correct")

        # =========================partition 3=============================#
        metadata_2 = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=gbs_3 * num_n_samples_3,
                partition_id=partition_id_3,
                mode="insert",
            )
        )
        assert metadata_2.global_indexes == list(range(32)) + list(range(48, 80))
        assert metadata_2.partition_ids[0] == "train_1"
        # In insert mode, production_status should be all zeros (NOT_PRODUCED)
        assert metadata_2.production_status is not None and all(metadata_2.production_status == 0)
        partition_index_range = ray.get(tq_controller.get_partition_index_range.remote(partition_id_3))
        assert partition_index_range == list(range(32)) + list(range(48, 80))
        print("✓ Correctly assign partition_3")

    def test_controller_clear_meta(self, ray_setup):
        """Test clear_meta functionality for individual samples"""
        gbs = 4
        num_n_samples = 2
        partition_id = "test_clear_meta"

        tq_controller = TransferQueueController.remote()

        # Create metadata in insert mode
        data_fields = ["prompt_ids", "attention_mask"]
        metadata = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=gbs * num_n_samples,
                partition_id=partition_id,
                mode="insert",
            )
        )

        assert metadata.global_indexes == list(range(gbs * num_n_samples))

        # Update production status
        field_schema = {
            "prompt_ids": {"dtype": "torch.int64", "shape": (32,)},
            "attention_mask": {"dtype": "torch.bool", "shape": (32,)},
        }
        success = ray.get(
            tq_controller.update_production_status.remote(
                partition_id=partition_id,
                global_indexes=metadata.global_indexes,
                field_schema=field_schema,
            )
        )
        assert success

        # Get partition snapshot before clear
        partition_before = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        assert partition_before is not None
        assert len(partition_before.global_indexes) == gbs * num_n_samples
        assert set(partition_before.global_indexes) == set(range(gbs * num_n_samples))

        # Test clear_meta - clear first 4 samples (indexes 0-3)
        global_indexes_to_clear = [0, 1, 2, 3, 6]
        partition_ids_to_clear = [partition_id] * len(global_indexes_to_clear)

        ray.get(
            tq_controller.clear_meta.remote(
                global_indexes=global_indexes_to_clear,
                partition_ids=partition_ids_to_clear,
            )
        )

        # Check that only the cleared samples are affected
        partition_after = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        assert partition_after is not None

        # Verify production status is cleared for the specified indexes
        assert set(partition_after.global_indexes) == set([4, 5, 7])

        print("✓ Clear meta correct")

    def test_controller_mark_clearing(self, ray_setup):
        """Test mark_clearing prevents consumers from reading data pending deletion.

        Simulates the three-step clear protocol introduced in PR #141:
        1. mark_clearing zeroes production_status
        2. storage clear (simulated by marking)
        3. clear_meta releases indexes
        """
        gbs = 4
        num_n_samples = 2
        partition_id = "test_mark_clearing"

        tq_controller = TransferQueueController.remote()

        # Create metadata in insert mode
        data_fields = ["prompt_ids", "attention_mask"]
        metadata = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=gbs * num_n_samples,
                partition_id=partition_id,
                mode="insert",
            )
        )

        assert metadata.global_indexes == list(range(gbs * num_n_samples))

        # Update production status
        field_schema = {
            "prompt_ids": {"dtype": "torch.int64", "shape": (32,)},
            "attention_mask": {"dtype": "torch.bool", "shape": (32,)},
        }
        success = ray.get(
            tq_controller.update_production_status.remote(
                partition_id=partition_id,
                global_indexes=metadata.global_indexes,
                field_schema=field_schema,
            )
        )
        assert success

        # Verify all samples are produced
        partition = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        assert torch.all(partition.production_status[metadata.global_indexes, :] == 1)

        # Mark first 4 samples as pending deletion
        global_indexes_to_mark = [0, 1, 2, 3]
        partition_ids_to_mark = [partition_id] * len(global_indexes_to_mark)

        ray.get(
            tq_controller.mark_clearing.remote(
                global_indexes=global_indexes_to_mark,
                partition_ids=partition_ids_to_mark,
            )
        )

        # Verify marked samples have production_status zeroed
        partition = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        assert torch.all(partition.production_status[[0, 1, 2, 3], :] == 0)
        # Verify unmarked samples still have production_status = 1
        assert torch.all(partition.production_status[[4, 5, 6, 7], :] == 1)

        # Try to fetch data - marked samples should not be returned
        # Only request 4 samples since 4 are marked and unavailable
        fetch_meta = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=4,
                partition_id=partition_id,
                mode="fetch",
                task_name="consumer_task",
            )
        )

        # Only unmarked samples (4, 5, 6, 7) should be returned
        assert set(fetch_meta.global_indexes) == set([4, 5, 6, 7])
        print("✓ mark_clearing prevents stale reads - marked samples not returned in fetch")

        # Complete the clear protocol - clear the marked samples
        ray.get(
            tq_controller.clear_meta.remote(
                global_indexes=global_indexes_to_mark,
                partition_ids=partition_ids_to_mark,
            )
        )

        # Verify only unmarked samples remain
        partition_after_clear = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        assert set(partition_after_clear.global_indexes) == set([4, 5, 6, 7])

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))
        print("✓ mark_clearing three-step clear protocol correct")

    def test_mark_clearing_includes_unfinalized_fields(self, ray_setup):
        controller = TransferQueueController.remote()
        metadata = ray.get(controller.kv_retrieve_meta.remote(["tokens", "tag_only"], "train", create=True))
        index = metadata.global_indexes[0]
        assert ray.get(
            controller.update_production_status.remote(
                partition_id="train",
                global_indexes=[index],
                field_schema={"tokens": {"dtype": "torch.int64", "shape": (2,)}},
                custom_backend_meta={index: {"tokens": "stored_value"}},
                ready=False,
            )
        )
        assert ray.get(controller.kv_retrieve_meta.remote(["tokens", "tag_only"], "train")).field_names == []

        [clearing] = ray.get(controller.mark_clearing.remote(metadata.global_indexes, metadata.partition_ids))

        assert clearing.global_indexes == metadata.global_indexes
        assert clearing.field_names == ["tokens"]
        assert clearing._custom_backend_meta == [{"tokens": "stored_value"}, {}]
        assert not clearing.production_status.any()
        ray.get(controller.clear_meta.remote(clearing.global_indexes, clearing.partition_ids))
        assert ray.get(controller.kv_retrieve_meta.remote(["tokens", "tag_only"], "train")).size == 0

    def test_controller_mark_clearing_idempotent(self, ray_setup):
        """Test mark_clearing is idempotent and handles edge cases gracefully."""
        gbs = 4
        num_n_samples = 2
        partition_id = "test_mark_clearing_idempotent"
        other_partition_id = "test_mark_clearing_idempotent_other"

        tq_controller = TransferQueueController.remote()

        # Create partition with data
        data_fields = ["prompt_ids", "attention_mask"]
        metadata = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=gbs * num_n_samples,
                partition_id=partition_id,
                mode="insert",
            )
        )

        field_schema = {
            "prompt_ids": {"dtype": "torch.int64", "shape": (32,)},
            "attention_mask": {"dtype": "torch.bool", "shape": (32,)},
        }
        ray.get(
            tq_controller.update_production_status.remote(
                partition_id=partition_id,
                global_indexes=metadata.global_indexes,
                field_schema=field_schema,
            )
        )

        # Test 1: Mark clearing on non-existent partition should not crash
        ray.get(
            tq_controller.mark_clearing.remote(
                global_indexes=[0, 1],
                partition_ids=["non_existent_partition", "non_existent_partition"],
            )
        )
        # Should complete without error
        print("✓ mark_clearing handles non-existent partition gracefully")

        # Test 2: Mark clearing with mix of existent and non-existent global_indexes
        ray.get(
            tq_controller.mark_clearing.remote(
                global_indexes=[0, 1, 100, 101],
                partition_ids=[partition_id, partition_id, partition_id, partition_id],
            )
        )
        partition = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        # Only existing indexes 0 and 1 should be marked
        assert torch.all(partition.production_status[[0, 1], :] == 0)
        # Indexes 100, 101 don't exist so no effect; other indexes should still be 1
        assert torch.all(partition.production_status[[2, 3, 4, 5, 6, 7], :] == 1)
        print("✓ mark_clearing handles partial non-existent indexes correctly")

        # Test 3: Idempotency - marking already-marked samples should not cause issues
        ray.get(
            tq_controller.mark_clearing.remote(
                global_indexes=[0, 1],
                partition_ids=[partition_id, partition_id],
            )
        )
        partition = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        assert torch.all(partition.production_status[[0, 1], :] == 0)
        print("✓ mark_clearing is idempotent")

        # Test 4: Multiple partitions
        other_metadata = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=gbs * num_n_samples,
                partition_id=other_partition_id,
                mode="insert",
            )
        )
        ray.get(
            tq_controller.update_production_status.remote(
                partition_id=other_partition_id,
                global_indexes=other_metadata.global_indexes,
                field_schema=field_schema,
            )
        )

        # Mark samples across both partitions
        ray.get(
            tq_controller.mark_clearing.remote(
                global_indexes=[2, other_metadata.global_indexes[0]],
                partition_ids=[partition_id, other_partition_id],
            )
        )

        partition = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        other_partition = ray.get(tq_controller.get_partition_snapshot.remote(other_partition_id))

        assert torch.all(partition.production_status[[2], :] == 0)
        assert torch.all(other_partition.production_status[[other_metadata.global_indexes[0]], :] == 0)
        print("✓ mark_clearing handles multiple partitions correctly")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))
        ray.get(tq_controller.clear_partition.remote(other_partition_id))

    def test_controller_clear_meta_idempotent(self, ray_setup):
        """Test clear_meta is idempotent when clearing non-existent data."""
        gbs = 4
        num_n_samples = 2
        partition_id = "test_clear_meta_idempotent"
        other_partition_id = "test_clear_meta_idempotent_other"

        tq_controller = TransferQueueController.remote()

        # Create two partitions
        data_fields = ["prompt_ids", "attention_mask"]
        metadata = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=gbs * num_n_samples,
                partition_id=partition_id,
                mode="insert",
            )
        )
        other_metadata = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=gbs * num_n_samples,
                partition_id=other_partition_id,
                mode="insert",
            )
        )

        # Update production status for both partitions
        field_schema = {
            "prompt_ids": {"dtype": "torch.int64", "shape": (32,)},
            "attention_mask": {"dtype": "torch.bool", "shape": (32,)},
        }
        ray.get(
            tq_controller.update_production_status.remote(
                partition_id=partition_id,
                global_indexes=metadata.global_indexes,
                field_schema=field_schema,
            )
        )
        ray.get(
            tq_controller.update_production_status.remote(
                partition_id=other_partition_id,
                global_indexes=other_metadata.global_indexes,
                field_schema=field_schema,
            )
        )

        # Clear non-existent partition should not raise
        ray.get(
            tq_controller.clear_meta.remote(
                global_indexes=[0, 1],
                partition_ids=["non_existent_partition", "non_existent_partition"],
            )
        )

        partition_before = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        initial_global_indexes = set(partition_before.global_indexes)

        # Clear mix of existent and non-existent global indexes
        ray.get(
            tq_controller.clear_meta.remote(
                global_indexes=[0, 1, 100, 101],
                partition_ids=[partition_id, partition_id, partition_id, partition_id],
            )
        )
        partition_after = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        # Only existing indexes 0 and 1 should be removed; 100 and 101 are ignored
        assert set(partition_after.global_indexes) == initial_global_indexes - {0, 1}

        # Clearing already-cleared indexes should be idempotent
        ray.get(
            tq_controller.clear_meta.remote(
                global_indexes=[0, 1, 100],
                partition_ids=[partition_id, partition_id, partition_id],
            )
        )
        partition_after = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        assert set(partition_after.global_indexes) == initial_global_indexes - {0, 1}

        # Clearing across multiple partitions where one does not exist should still clear the other
        ray.get(
            tq_controller.clear_meta.remote(
                global_indexes=[2, 0],
                partition_ids=[other_partition_id, "non_existent_partition"],
            )
        )
        other_partition_after = ray.get(tq_controller.get_partition_snapshot.remote(other_partition_id))
        assert 2 not in other_partition_after.global_indexes

        print("✓ Clear meta idempotent correct")

    def test_controller_empty_field_fetch_after_insert(self, ray_setup):
        """Empty-field fetch sees all inserted rows consistently before and after read-only queries."""
        tq_controller = TransferQueueController.remote()
        partition_id = "insert_growth_consistency"
        schema = {"x": {"dtype": "torch.int64", "shape": (1,)}}

        for _ in range(3):
            meta = ray.get(tq_controller.get_metadata.remote(["x"], partition_id, mode="insert", batch_size=1))
            assert ray.get(tq_controller.update_production_status.remote(partition_id, meta.global_indexes, schema))

        consumed = ray.get(
            tq_controller.get_metadata.remote(["x"], partition_id, mode="fetch", task_name="reader", batch_size=3)
        )
        assert consumed.global_indexes == [0, 1, 2]

        inserted = ray.get(tq_controller.get_metadata.remote(["x"], partition_id, mode="insert", batch_size=2))
        assert inserted.global_indexes == [3, 4]

        visible_before = ray.get(tq_controller.scan_data_status.remote(partition_id, [], "reader"))
        assert visible_before == [3, 4]

        # Read-only status queries from another task must not change visibility or hit capacity bounds.
        _, observer_consumption = ray.get(tq_controller.get_consumption_status.remote(partition_id, "observer"))
        assert observer_consumption.tolist() == [0, 0, 0, 0, 0]
        _, prod_status = ray.get(tq_controller.get_production_status.remote(partition_id, ["x"]))
        assert prod_status.flatten().tolist() == [1, 1, 1, 0, 0]

        visible_after = ray.get(tq_controller.scan_data_status.remote(partition_id, [], "reader"))
        assert visible_after == visible_before

        fetched = ray.get(
            tq_controller.get_metadata.remote([], partition_id, mode="fetch", task_name="reader", batch_size=2)
        )
        assert fetched.global_indexes == [3, 4]
        empty = ray.get(
            tq_controller.get_metadata.remote([], partition_id, mode="fetch", task_name="reader", batch_size=1)
        )
        assert empty.global_indexes == []


class TestTransferQueueControllerCustomMeta:
    """Integration tests for TransferQueueController custom_meta and custom_backend_meta methods.

    Note: In this codebase:
    - custom_meta: per-sample metadata (simple key-value pairs per sample)
    - custom_backend_meta: per-sample per-field metadata (stored via update_production_status)
    """

    def test_controller_with_custom_meta(self, ray_setup):
        """Test TransferQueueController with custom_backend_meta and custom_meta functionality"""

        batch_size = 3
        partition_id = "custom_meta_test"

        tq_controller = TransferQueueController.remote()

        # Create metadata in insert mode
        data_fields = ["prompt_ids", "attention_mask"]
        metadata = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=batch_size,
                partition_id=partition_id,
                mode="insert",
            )
        )

        assert metadata.global_indexes == list(range(batch_size))

        # Build custom_backend_meta (per-sample per-field metadata)
        custom_backend_meta = {
            0: {"prompt_ids": {"token_count": 100}, "attention_mask": {"mask_ratio": 0.1}},
            2: {"prompt_ids": {"token_count": 90}, "attention_mask": {"mask_ratio": 0.12}},
        }

        # Update production status with custom_backend_meta
        field_schema = {
            "prompt_ids": {"dtype": "torch.int64", "shape": (32,)},
            "attention_mask": {"dtype": "torch.bool", "shape": (32,)},
        }
        success = ray.get(
            tq_controller.update_production_status.remote(
                partition_id=partition_id,
                global_indexes=metadata.global_indexes,
                field_schema=field_schema,
                custom_backend_meta=custom_backend_meta,
            )
        )
        assert success

        # Get partition snapshot and verify custom_backend_meta is stored
        partition = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        assert partition is not None

        # Verify custom_backend_meta via get_field_custom_backend_meta
        result = partition.get_field_custom_backend_meta(list(range(batch_size)), ["prompt_ids", "attention_mask"])
        assert len(result) == 2
        assert result[0]["prompt_ids"]["token_count"] == 100
        assert result[2]["attention_mask"]["mask_ratio"] == 0.12

        print("✓ Controller set custom_backend_meta via update_production_status correct")

        # Now set custom_meta (per-sample metadata)
        # Format: {partition_id: {global_index: custom_meta_dict}}
        custom_meta = {
            partition_id: {
                0: {"sample_score": 0.9, "quality": "high"},
                1: {"sample_score": 0.8, "quality": "medium"},
                # You can set partial samples with custom_meta.
            }
        }

        # Verify set_custom_meta method exists and can be called
        ray.get(tq_controller.set_custom_meta.remote(partition_custom_meta=custom_meta))

        # Verify via partition snapshot
        partition = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        result = partition.get_custom_meta([0, 1])
        assert 0 in result
        assert result[0]["sample_score"] == 0.9
        assert result[0]["quality"] == "high"
        assert 1 in result
        assert result[1]["sample_score"] == 0.8
        assert 2 not in result

        requested_indexes = [2, 0, 2, 1]
        batch = ray.get(
            tq_controller.generate_batch_meta.remote(
                partition_id, requested_indexes, ["attention_mask"], mode="force_fetch"
            )
        )
        assert batch.global_indexes == requested_indexes
        assert batch.custom_meta == [{}, custom_meta[partition_id][0], {}, custom_meta[partition_id][1]]
        assert batch._custom_backend_meta == [
            {"attention_mask": {"mask_ratio": 0.12}},
            {"attention_mask": {"mask_ratio": 0.1}},
            {"attention_mask": {"mask_ratio": 0.12}},
            {},
        ]

        # Init another partition
        new_partition_id = "custom_meta_test2"
        # Create metadata in insert mode
        data_fields = ["prompt_ids", "attention_mask"]
        new_metadata = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=batch_size,
                partition_id=new_partition_id,
                mode="insert",
            )
        )

        # Update production status
        field_schema = {
            "prompt_ids": {"dtype": "torch.int64", "shape": (32,)},
            "attention_mask": {"dtype": "torch.bool", "shape": (32,)},
        }
        success = ray.get(
            tq_controller.update_production_status.remote(
                partition_id=new_partition_id,
                global_indexes=new_metadata.global_indexes,
                field_schema=field_schema,
                custom_backend_meta=None,
            )
        )
        assert success

        # Provide complicated case: update custom_meta with mixed partitions, and update previous custom_meta
        new_custom_meta = {
            new_partition_id: {
                3: {"sample_score": 1, "quality": "high"},
                4: {"sample_score": 0, "quality": "low"},
            },
            partition_id: {
                2: {"sample_score": 0.7, "quality": "high"},
                0: {"sample_score": 0.001, "quality": "low"},
            },
        }

        # update with new_custom_meta
        ray.get(tq_controller.set_custom_meta.remote(partition_custom_meta=new_custom_meta))

        # Verify via partition snapshot
        partition = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        result = partition.get_custom_meta([0, 1, 2])
        assert 0 in result
        assert result[0]["sample_score"] == 0.001  # updated!
        assert result[0]["quality"] == "low"  # updated!
        assert 1 in result  # unchanged
        assert result[1]["sample_score"] == 0.8  # unchanged
        assert 2 in result  # unchanged
        assert result[2]["sample_score"] == 0.7  # new

        new_partition = ray.get(tq_controller.get_partition_snapshot.remote(new_partition_id))
        result = new_partition.get_custom_meta([3, 4, 5])
        assert 3 in result
        assert result[3]["sample_score"] == 1
        assert result[3]["quality"] == "high"
        assert 4 in result
        assert result[4]["sample_score"] == 0
        assert 5 not in result  # 5 has no custom_meta, it will not return even we retrieve for 5

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))


class TestTransferQueueControllerKvInterface:
    """End-to-end tests for TransferQueueController KV interface functionality.

    Tests for kv_retrieve_meta method that supports key-value interface operations
    across the controller and partition layers.
    """

    def test_controller_kv_retrieve_meta_create_mode(self, ray_setup):
        """Test kv_retrieve_meta with create=True creates new keys in partition."""
        tq_controller = TransferQueueController.remote()
        partition_id = "kv_test_partition"

        # Retrieve keys with create=True - should create partition and keys
        keys = ["key_a", "key_b", "key_c"]
        metadata = ray.get(tq_controller.kv_retrieve_meta.remote(keys=keys, partition_id=partition_id, create=True))

        # Verify partition was created
        partitions = ray.get(tq_controller.list_partitions.remote())
        assert partition_id in partitions

        # Verify metadata contains correct number of global_indexes
        assert len(metadata.global_indexes) == len(keys)

        # Verify partition has keys_mapping
        partition = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        assert "key_a" in partition.keys_mapping
        assert "key_b" in partition.keys_mapping
        assert "key_c" in partition.keys_mapping
        assert metadata.global_indexes[0] == partition.keys_mapping["key_a"]
        assert metadata.global_indexes[1] == partition.keys_mapping["key_b"]
        assert metadata.global_indexes[2] == partition.keys_mapping["key_c"]
        assert partition.revert_keys_mapping[metadata.global_indexes[0]] == "key_a"
        assert partition.revert_keys_mapping[metadata.global_indexes[1]] == "key_b"
        assert partition.revert_keys_mapping[metadata.global_indexes[2]] == "key_c"

        print("✓ kv_retrieve_meta with create=True creates keys correctly")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))

    def test_controller_kv_retrieve_meta_existing_keys(self, ray_setup):
        """Test kv_retrieve_meta retrieves existing keys correctly."""
        tq_controller = TransferQueueController.remote()
        partition_id = "kv_existing_test"

        # First, create some keys
        keys = ["existing_key_1", "existing_key_2"]
        ray.get(tq_controller.kv_retrieve_meta.remote(keys=keys, partition_id=partition_id, create=True))

        # Retrieve the same keys again (should return existing)
        retrieved_metadata = ray.get(
            tq_controller.kv_retrieve_meta.remote(keys=keys, partition_id=partition_id, create=False)
        )

        # Verify the same global_indexes are returned
        assert len(retrieved_metadata.global_indexes) == len(keys)

        print("✓ kv_retrieve_meta retrieves existing keys correctly")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))

    def test_controller_kv_retrieve_meta_partial_keys_without_create(self, ray_setup):
        """Test kv_retrieve_meta filters out non-existent keys without create."""
        tq_controller = TransferQueueController.remote()
        partition_id = "kv_partial_test"

        # Create some keys first
        existing_keys = ["existing_key_1", "existing_key_2", "existing_key_3"]
        ray.get(tq_controller.kv_retrieve_meta.remote(keys=existing_keys, partition_id=partition_id, create=True))

        # Retrieve a mix of existing and non-existing keys
        keys_to_retrieve = ["existing_key_1", "nonexistent_key", "existing_key_3", "another_missing_key"]
        batch_meta = ray.get(
            tq_controller.kv_retrieve_meta.remote(keys=keys_to_retrieve, partition_id=partition_id, create=False)
        )

        # Only existing keys should be returned
        assert batch_meta.size == 2
        partition = ray.get(tq_controller.get_partition_snapshot.remote(partition_id))
        retrieved_keys = {partition.revert_keys_mapping[idx] for idx in batch_meta.global_indexes}
        assert retrieved_keys == {"existing_key_1", "existing_key_3"}

        print("✓ kv_retrieve_meta filters out non-existent keys without create")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))

    def test_controller_kv_retrieve_meta_non_existent_without_create(self, ray_setup):
        """Test kv_retrieve_meta returns empty BatchMeta for non-existent keys without create."""
        tq_controller = TransferQueueController.remote()
        partition_id = "kv_nonexistent_test"

        # Create partition first
        ray.get(tq_controller.kv_retrieve_meta.remote(keys=["initial_key"], partition_id=partition_id, create=True))

        # Try to retrieve non-existent key without create
        batch_meta = ray.get(
            tq_controller.kv_retrieve_meta.remote(keys=["nonexistent_key"], partition_id=partition_id, create=False)
        )
        assert batch_meta.size == 0

        print("✓ kv_retrieve_meta returns an empty BatchMeta for non-existent keys without create")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))

    def test_controller_kv_retrieve_meta_empty_partition_without_create(self, ray_setup):
        """Test kv_retrieve_meta returns empty BatchMeta for non-existent partition without create."""
        tq_controller = TransferQueueController.remote()
        partition_id = "nonexistent_partition"

        batch_meta = ray.get(
            tq_controller.kv_retrieve_meta.remote(keys=["key_1"], partition_id=partition_id, create=False)
        )
        assert batch_meta.size == 0

        print("✓ kv_retrieve_meta returns an empty BatchMeta for non-existent partition_id without create")

    def test_controller_kv_retrieve_meta_with_production_status(self, ray_setup):
        """Test kv_retrieve_meta works with production status update."""
        tq_controller = TransferQueueController.remote()
        partition_id = "kv_production_test"

        # Create keys
        keys = ["sample_1", "sample_2", "sample_3"]
        metadata = ray.get(tq_controller.kv_retrieve_meta.remote(keys=keys, partition_id=partition_id, create=True))
        global_indexes = metadata.global_indexes

        # Update production status
        field_schema = {"data": {"dtype": "torch.float32", "shape": (64,)}}
        success = ray.get(
            tq_controller.update_production_status.remote(
                partition_id=partition_id,
                global_indexes=global_indexes,
                field_schema=field_schema,
            )
        )
        assert success

        # Retrieve keys again (should include production info)
        retrieved_metadata = ray.get(
            tq_controller.kv_retrieve_meta.remote(keys=keys, partition_id=partition_id, create=False)
        )

        # Verify production status is available (columnar API)
        assert len(retrieved_metadata.global_indexes) == len(keys)
        assert "data" in retrieved_metadata.field_schema

        print("✓ kv_retrieve_meta works with production status")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))

    @pytest.mark.asyncio
    async def test_kv_prepare_update_returns_native_schema_and_held_rows(self, ray_setup, monkeypatch):
        """Hidden cells count as held; new keys and fields the partition lacks do not."""
        tq_controller = TransferQueueController.remote()
        partition_id = "kv_prepare_update_test"
        existing = ray.get(
            tq_controller.kv_retrieve_meta.remote(keys=["s0", "s1"], partition_id=partition_id, create=True)
        )
        s0, s1 = existing.global_indexes
        field_name = "__tq_tensordict__"
        response = {field_name: {"dtype": "torch.long", "shape": (2,), "is_nested": False, "is_non_tensor": False}}
        prompt = {"prompt": {"dtype": torch.int64, "shape": (1,), "is_nested": False, "is_non_tensor": False}}
        ray.get(tq_controller.update_production_status.remote(partition_id, [s0], response, ready=False))
        ray.get(tq_controller.update_production_status.remote(partition_id, [s1], prompt))

        info = ray.get(tq_controller.get_zmq_server_info.remote())
        client = AsyncTransferQueueClient("merge-plan-test", info)
        request_controller = client._request_controller

        async def check_wire_plan(*args, **kwargs):
            reply = await request_controller(*args, **kwargs)
            assert reply.body["merge_plan"][field_name]["dtype"] == "int64"
            return reply

        monkeypatch.setattr(client, "_request_controller", check_wire_plan)
        try:
            metadata, merge_plan = await client.async_kv_prepare_update(
                ["s0", "s1", "s2"], partition_id, [field_name, "fresh"]
            )
        finally:
            client.close()

        assert metadata.global_indexes[:2] == [s0, s1]
        assert merge_plan[field_name] == {"dtype": torch.int64, "is_non_tensor": False, "held": [True, False, False]}
        assert merge_plan["fresh"] == {"dtype": None, "is_non_tensor": None, "held": [False, False, False]}

        ray.get(tq_controller.clear_partition.remote(partition_id))

    def test_controller_kv_retrieve_meta_with_custom_meta(self, ray_setup):
        """Test kv_retrieve_meta preserves custom_meta through retrieve."""
        tq_controller = TransferQueueController.remote()
        partition_id = "kv_custom_meta_test"

        # Create keys
        keys = ["key_1", "key_2"]
        metadata = ray.get(tq_controller.kv_retrieve_meta.remote(keys=keys, partition_id=partition_id, create=True))

        # Set custom_meta
        custom_meta = {
            partition_id: {
                metadata.global_indexes[0]: {"score": 0.9, "tag": "A"},
                metadata.global_indexes[1]: {"score": 0.8, "tag": "B"},
            }
        }
        ray.get(tq_controller.set_custom_meta.remote(partition_custom_meta=custom_meta))

        # Retrieve keys and verify custom_meta
        retrieved_metadata = ray.get(
            tq_controller.kv_retrieve_meta.remote(keys=keys, partition_id=partition_id, create=False)
        )

        # Verify custom_meta is preserved
        all_custom_meta = retrieved_metadata.get_all_custom_meta()
        assert len(all_custom_meta) == 2
        assert all_custom_meta[0]["score"] == 0.9
        assert all_custom_meta[1]["tag"] == "B"

        print("✓ kv_retrieve_meta preserves custom_meta")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))

    def test_controller_kv_interface_multiple_partitions(self, ray_setup):
        """Test KV interface works correctly across multiple partitions."""
        tq_controller = TransferQueueController.remote()

        # Create keys in partition 1
        partition_1 = "partition_kv_1"
        keys_1 = ["p1_key_a", "p1_key_b"]
        ray.get(tq_controller.kv_retrieve_meta.remote(keys=keys_1, partition_id=partition_1, create=True))

        # Create keys in partition 2
        partition_2 = "partition_kv_2"
        keys_2 = ["p2_key_x", "p2_key_y", "p2_key_z"]
        ray.get(tq_controller.kv_retrieve_meta.remote(keys=keys_2, partition_id=partition_2, create=True))

        # Verify partitions are isolated
        partition_1_snapshot = ray.get(tq_controller.get_partition_snapshot.remote(partition_1))
        partition_2_snapshot = ray.get(tq_controller.get_partition_snapshot.remote(partition_2))

        assert "p1_key_a" in partition_1_snapshot.keys_mapping
        assert "p1_key_b" in partition_1_snapshot.keys_mapping
        assert "p2_key_x" in partition_2_snapshot.keys_mapping
        assert "p2_key_z" in partition_2_snapshot.keys_mapping

        # Verify cross-partition access is isolated
        assert "p2_key_x" not in partition_1_snapshot.keys_mapping
        assert "p1_key_a" not in partition_2_snapshot.keys_mapping

        print("✓ KV interface maintains partition isolation")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_1))
        ray.get(tq_controller.clear_partition.remote(partition_2))

    def test_controller_kv_retrieve_keys_basic(self, ray_setup):
        """Test kv_retrieve_keys retrieves keys from global_indexes."""
        tq_controller = TransferQueueController.remote()
        partition_id = "partition_retrieve_idx"
        keys = ["test_key_a", "test_key_b", "test_key_c"]

        # First create keys using kv_retrieve_meta
        ray.get(tq_controller.kv_retrieve_meta.remote(keys=keys, partition_id=partition_id, create=True))

        # Now retrieve keys using global_indexes [0, 1, 2]
        retrieved_keys = ray.get(
            tq_controller.kv_retrieve_keys.remote(global_indexes=[0, 1, 2], partition_id=partition_id)
        )

        assert retrieved_keys == ["test_key_a", "test_key_b", "test_key_c"]
        print("✓ kv_retrieve_keys retrieves keys correctly")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))

    def test_controller_kv_retrieve_keys_partial(self, ray_setup):
        """Test kv_retrieve_keys retrieves subset of keys."""
        tq_controller = TransferQueueController.remote()
        partition_id = "partition_retrieve_partial"

        # Create keys using kv_retrieve_meta
        keys = ["key_0", "key_1", "key_2", "key_3", "key_4"]
        ray.get(tq_controller.kv_retrieve_meta.remote(keys=keys, partition_id=partition_id, create=True))

        # Retrieve only first and last keys
        retrieved_keys = ray.get(
            tq_controller.kv_retrieve_keys.remote(global_indexes=[0, 4], partition_id=partition_id)
        )

        assert retrieved_keys == ["key_0", "key_4"]
        print("✓ kv_retrieve_keys retrieves subset correctly")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))

    def test_controller_kv_retrieve_keys_single_int(self, ray_setup):
        """Test kv_retrieve_keys with list containing single element."""
        tq_controller = TransferQueueController.remote()
        partition_id = "partition_single_int"

        # Create key using kv_retrieve_meta
        ray.get(tq_controller.kv_retrieve_meta.remote(keys=["single_key"], partition_id=partition_id, create=True))

        # Retrieve using list with single int
        retrieved_keys = ray.get(tq_controller.kv_retrieve_keys.remote(global_indexes=[0], partition_id=partition_id))

        assert retrieved_keys == ["single_key"]
        print("✓ kv_retrieve_keys works with list containing single element")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))

    def test_controller_kv_retrieve_keys_nonexistent(self, ray_setup):
        """Test kv_retrieve_keys handles non-existent global_indexes."""
        tq_controller = TransferQueueController.remote()
        partition_id = "partition_nonexistent"

        # Create keys using kv_retrieve_meta
        ray.get(tq_controller.kv_retrieve_meta.remote(keys=["existing_key"], partition_id=partition_id, create=True))

        # Try to retrieve non-existent global_index
        result = ray.get(tq_controller.kv_retrieve_keys.remote(global_indexes=[99], partition_id=partition_id))

        # Should return list with None when global_index doesn't exist
        assert result == [None]
        print("✓ kv_retrieve_keys handles non-existent indexes")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_id))

    def test_controller_kv_retrieve_keys_multiple_partitions(self, ray_setup):
        """Test kv_retrieve_keys respects partition isolation."""
        tq_controller = TransferQueueController.remote()
        partition_1 = "partition_idx_1"
        partition_2 = "partition_idx_2"

        # Create keys in both partitions
        # Note: global_index is global across partitions, so p2_key will have global_index=1
        ray.get(tq_controller.kv_retrieve_meta.remote(keys=["p1_key"], partition_id=partition_1, create=True))
        ray.get(tq_controller.kv_retrieve_meta.remote(keys=["p2_key"], partition_id=partition_2, create=True))

        # Retrieve from partition_1 (global_index=0)
        keys_1 = ray.get(tq_controller.kv_retrieve_keys.remote(global_indexes=[0], partition_id=partition_1))

        # Retrieve from partition_2 (global_index=1)
        keys_2 = ray.get(tq_controller.kv_retrieve_keys.remote(global_indexes=[1], partition_id=partition_2))

        assert keys_1 == ["p1_key"]
        assert keys_2 == ["p2_key"]
        print("✓ kv_retrieve_keys maintains partition isolation")

        # Clean up
        ray.get(tq_controller.clear_partition.remote(partition_1))
        ray.get(tq_controller.clear_partition.remote(partition_2))


class TestTransferQueueControllerCheckpoint:
    """Tests for TransferQueueController save/load checkpoint functionality."""

    def test_controller_checkpoint_roundtrip(self, ray_setup, tmp_path):
        gbs = 4
        partition_id = "ckpt_partition"
        ckpt_path = str(tmp_path / "controller.pkl")

        tq_controller = TransferQueueController.remote()

        # Insert some data
        data_fields = ["prompt_ids", "attention_mask"]
        metadata = ray.get(
            tq_controller.get_metadata.remote(
                data_fields=data_fields,
                batch_size=gbs,
                partition_id=partition_id,
                mode="insert",
            )
        )
        field_schema = {
            "prompt_ids": {"dtype": "torch.int64", "shape": (32,)},
            "attention_mask": {
                "dtype": "torch.bool",
                "is_nested": True,
                "per_sample_shapes": dict.fromkeys(metadata.global_indexes, (32,)),
            },
        }
        ray.get(
            tq_controller.update_production_status.remote(
                partition_id=partition_id,
                global_indexes=metadata.global_indexes,
                field_schema=field_schema,
            )
        )

        # Save checkpoint and restore into a fresh controller
        ray.get(tq_controller.save_checkpoint.remote(ckpt_path))
        new_controller = TransferQueueController.remote()
        ray.get(new_controller.load_checkpoint.remote(ckpt_path))

        bad_ckpt_dir = tmp_path / "bad_ckpt_dir"
        bad_ckpt_dir.mkdir()
        bad_ckpt_path = str(bad_ckpt_dir / "controller_state.pkl")
        ray.get(tq_controller.clear_meta.remote([metadata.global_indexes[0]], [partition_id]))
        ray.get(tq_controller.save_checkpoint.remote(bad_ckpt_path))
        assert validate_checkpoint(bad_ckpt_dir) is False
        for bad_meta in ("[]", "{}", '{"storage_saved": "true"}', '{"storage_saved": 1}', "{bad"):
            (bad_ckpt_dir / "metadata.json").write_text(bad_meta)
            assert validate_checkpoint(bad_ckpt_dir) is False
        (bad_ckpt_dir / "metadata.json").write_text('{"storage_saved": true, "user_metadata": {}}')
        assert validate_checkpoint(bad_ckpt_dir) is True
        assert validate_checkpoint(bad_ckpt_dir, "rust") is False

        with open(bad_ckpt_path, "rb") as f:
            state = pickle.load(f)
        gidx = metadata.global_indexes[1]
        for attr, bad_entry in (
            ("custom_meta", {gidx: {"bad": torch.ones(1)}}),
            ("field_custom_backend_meta", {gidx: {"prompt_ids": {"bad": torch.ones(1)}}}),
            ("links", {gidx: {"prompt_ids": np.int64(0)}}),
        ):
            state["partitions"][partition_id].custom_meta = {}
            state["partitions"][partition_id].field_custom_backend_meta = {}
            state["partitions"][partition_id].links = {}
            setattr(state["partitions"][partition_id], attr, bad_entry)
            with open(bad_ckpt_path, "wb") as f:
                pickle.dump(state, f)
            assert validate_checkpoint(bad_ckpt_dir) is False

        state["partitions"][partition_id].links = {}
        fields = state["partitions"][partition_id].field_metadata
        fields["prompt_ids"].dtype = "torch.int64"
        with open(bad_ckpt_path, "wb") as f:
            pickle.dump(state, f)
        assert validate_checkpoint(bad_ckpt_dir) is False
        fields["prompt_ids"].dtype = torch.int64
        fields["prompt_ids"].shape = [32]
        with open(bad_ckpt_path, "wb") as f:
            pickle.dump(state, f)
        assert validate_checkpoint(bad_ckpt_dir) is False
        fields["prompt_ids"].shape = (32,)

        state["sampler"] = "not_a_dict"
        with open(bad_ckpt_path, "wb") as f:
            pickle.dump(state, f)
        assert validate_checkpoint(bad_ckpt_dir) is False

        # Verify partition state was restored
        partition = ray.get(new_controller.get_partition_snapshot.remote(partition_id))
        assert partition is not None
        assert set(partition.global_indexes) == set(metadata.global_indexes)
        assert partition.production_status is not None
        prompt_ids = partition.field_metadata["prompt_ids"]
        attention_mask = partition.field_metadata["attention_mask"]
        assert prompt_ids.dtype is torch.int64
        assert prompt_ids.shape == (32,)
        assert attention_mask.dtype is torch.bool
        assert attention_mask.per_sample_shapes == dict.fromkeys(metadata.global_indexes, (32,))
        assert ray.get(
            new_controller.update_production_status.remote(partition_id, metadata.global_indexes, field_schema)
        )

        index_range = ray.get(new_controller.get_partition_index_range.remote(partition_id))
        assert sorted(index_range) == sorted(metadata.global_indexes)

        print("✓ Controller checkpoint round-trip preserves partition state")

    def test_controller_checkpoint_restores_index_manager(self, ray_setup, tmp_path):
        """Verify that global_index counter is correctly restored after load."""
        ckpt_path = str(tmp_path / "controller.pkl")

        tq_controller = TransferQueueController.remote()

        # Insert into two partitions to advance the index counter
        for pid in ["ckpt_p1", "ckpt_p2"]:
            meta = ray.get(
                tq_controller.get_metadata.remote(
                    data_fields=["f"],
                    batch_size=4,
                    partition_id=pid,
                    mode="insert",
                )
            )
            ray.get(
                tq_controller.update_production_status.remote(
                    partition_id=pid,
                    global_indexes=meta.global_indexes,
                    field_schema={"f": {"dtype": "torch.float32", "shape": (1,)}},
                )
            )

        ray.get(tq_controller.save_checkpoint.remote(ckpt_path))

        new_controller = TransferQueueController.remote()
        ray.get(new_controller.load_checkpoint.remote(ckpt_path))

        # New inserts should continue from where the counter left off (no index collision)
        meta_after = ray.get(
            new_controller.get_metadata.remote(
                data_fields=["f"],
                batch_size=2,
                partition_id="ckpt_p3",
                mode="insert",
            )
        )
        existing_indexes = set(range(8))  # 2 partitions × 4 samples
        assert not set(meta_after.global_indexes) & existing_indexes, "Index collision after checkpoint restore"

        print("✓ Index manager counter correctly restored")

    def test_controller_checkpoint_load_nonexistent_file(self, ray_setup, tmp_path):
        """Loading from a missing file should raise RuntimeError."""
        missing = str(tmp_path / "does_not_exist.pkl")
        tq_controller = TransferQueueController.remote()

        with pytest.raises(ray.exceptions.RayTaskError):
            ray.get(tq_controller.load_checkpoint.remote(missing))

        print("✓ load_checkpoint raises on missing file")


@pytest.mark.skipif(not CONTEXT_SOCKET_LIMIT, reason="OMQ has no per-context socket ceiling")
class TestControllerSocketBudget:
    """The controller's context must hold more sockets than libzmq's default 1023.

    The metrics exporter borrows this context to query storage units, so the budget has to
    cover the fleet rather than just the controller's own two ROUTERs. Past the ceiling a
    socket cannot be opened at all, which would take out the control plane too.
    """

    def test_context_ceiling_is_raised_above_the_libzmq_default(self, ray_setup):
        controller = TransferQueueController.remote()
        try:
            # Read it from inside the actor: the ceiling is only meaningful on the context
            # the controller actually built.
            budget = ray.get(controller.__ray_call__.remote(lambda self: self.zmq_context.get(zmq.MAX_SOCKETS)))
        finally:
            ray.kill(controller)

        assert budget > 1023, "the controller kept libzmq's default socket ceiling"
        assert budget == TQ_CONTROLLER_ZMQ_MAX_SOCKETS


@pytest.mark.asyncio
async def test_tags_and_backend_metadata_round_trip_over_zmq(ray_setup):
    """Round-trip tags and producer metadata through a live Controller."""
    notified_backend_meta = []

    class NotifyOnlyStorageManager(StorageManager):
        async def put_data(self, *args, **kwargs):
            pytest.fail("Unexpected payload write")

        async def get_data(self, *args, **kwargs):
            pytest.fail("Unexpected payload read")

        async def clear_data(self, *args, **kwargs):
            pytest.fail("Unexpected payload deletion")

        async def _notify_and_wait(self, frames):
            (frame,) = frames
            body = msgpack.decode(frame)["body"]
            assert body["field_schema"]["ids"]["dtype"] == "int64"
            assert all(type(index) is int for index in body["global_indexes"])
            assert all(type(index) is int for index in body["field_schema"]["ids"]["per_sample_shapes"])
            assert all(type(index) is int for index in body["custom_backend_meta"])
            notified_backend_meta.append(body["custom_backend_meta"])
            return await super()._notify_and_wait(frames)

    controller = TransferQueueController.remote()
    info = ray.get(controller.get_zmq_server_info.remote())
    client = AsyncTransferQueueClient("wire-test", info)
    producer = NotifyOnlyStorageManager(info, {})
    try:
        partition_id = "native-wire"
        keys = ["left", "right"]
        inserted = await client.async_kv_retrieve_meta(keys, partition_id, create=True)
        left, right = inserted.global_indexes
        tags = [{"score": 3}, {"source": ["rollout", 5, None], "limits": [-(2**63), 2**63 - 1]}]
        numpy_left, numpy_right = np.int64(left), np.int64(right)
        for invalid in (torch.ones(1), np.int64(1), 2**70, range(2), {1, 2}, (1, 2)):
            bad = BatchMeta([numpy_left, numpy_right], [partition_id] * 2, custom_meta=[{"bad": invalid}, {}])
            with pytest.raises(ValueError, match="native MessagePack"):
                await client.async_set_custom_meta(bad)
        with pytest.raises(ValueError, match="native MessagePack"):
            await client.async_set_custom_meta(
                BatchMeta([numpy_left, numpy_right], [partition_id] * 2, custom_meta=[{1: "a"}, {}])
            )
        inserted = BatchMeta([numpy_left, numpy_right], [partition_id] * 2, custom_meta=tags)
        await client.async_set_custom_meta(inserted)

        assert (await client.async_kv_list(partition_id))[partition_id] == dict(zip(keys, tags, strict=True))
        rows = (await client.async_kv_describe(keys, partition_id))["rows"]
        assert [rows[key]["tag"] for key in keys] == tags

        schema = {
            "ids": {
                "dtype": "torch.long",
                "shape": None,
                "is_nested": True,
                "per_sample_shapes": [(2,), (4,)],
            },
        }
        with pytest.raises(ValueError, match=r"per_sample_shapes length \(1\) does not match"):
            await producer.notify_data_update(partition_id, [left, right], {"ids": {"per_sample_shapes": [(2,)]}})
        backend_meta = {left: {"ids": {"n_chunks": 2}}, right: {"ids": "npu_tensor"}}
        assert await producer.notify_data_update(partition_id, [left, right], schema, backend_meta)
        assert notified_backend_meta[-1] == backend_meta
        partition = ray.get(controller.get_partition_snapshot.remote(partition_id))
        assert partition.field_metadata["ids"].per_sample_shapes == {left: (2,), right: (4,)}

        batch = await client.async_get_meta(["ids"], 2, partition_id, task_name="train")
        assert batch.global_indexes == [left, right]
        assert batch.is_ready
        assert batch.get_dtypes("ids") == [torch.int64, torch.int64]
        assert batch.get_shapes("ids") == [(2,), (4,)]
        assert batch.custom_meta == tags
        assert batch._custom_backend_meta == [backend_meta[left], backend_meta[right]]

        inserted.clear_custom_meta()
        await client.async_set_custom_meta(inserted)
        assert await producer.notify_data_update(partition_id, [left, right], schema, {left: {"ids": None}})
        assert notified_backend_meta[-1] == {left: {"ids": None}}

        cleared = await client.async_kv_retrieve_meta(keys, partition_id)
        assert cleared.custom_meta == [{}, {}]
        assert cleared._custom_backend_meta == [{"ids": None}, backend_meta[right]]
    finally:
        producer.close()
        client.close()
        ray.kill(controller)


class TestTransferQueueControllerBadRequests:
    """The request loop must survive requests it cannot decode, does not handle, or fails on.

    Any of these used to propagate out of ``_process_request``, killing
    ``TransferQueueControllerProcessRequestThread``. The controller then stopped answering
    anything at all for the rest of the run, so one malformed message took down the job.
    Every bad request must now get a REQUEST_ERROR reply: requesters block on recv until a
    reply arrives, so silently dropping a request would hang the caller instead.
    """

    RECV_TIMEOUT_MS = 5000

    @staticmethod
    def _connect(ctx, tq_controller):
        info = ray.get(tq_controller.get_zmq_server_info.remote())
        sock = create_zmq_socket(ctx, zmq.DEALER, info.ip, identity=f"probe-{uuid4().hex[:8]}".encode())
        sock.connect(info.to_addr("request_handle_socket"))
        sock.setsockopt(zmq.RCVTIMEO, TestTransferQueueControllerBadRequests.RECV_TIMEOUT_MS)
        sock.setsockopt(zmq.SNDTIMEO, TestTransferQueueControllerBadRequests.RECV_TIMEOUT_MS)
        return sock

    @staticmethod
    def _list_partitions_request():
        return ZMQMessage.create(
            request_type=ZMQRequestType.GET_LIST_PARTITIONS,
            sender_id="probe",
            body={},
        ).serialize()

    @classmethod
    def _assert_still_serving(cls, sock):
        """A well-formed request must still get its own correct reply."""
        sock.send_multipart(cls._list_partitions_request())
        reply = ZMQMessage.deserialize(sock.recv_multipart(copy=False))
        assert reply.request_type == ZMQRequestType.LIST_PARTITIONS_RESPONSE

    def test_controller_survives_undecodable_request(self, ray_setup):
        """An empty leading frame is what a shifted multipart boundary looks like on the wire."""
        tq_controller = TransferQueueController.remote()
        ctx = zmq.Context()
        sock = None
        try:
            sock = self._connect(ctx, tq_controller)
            self._assert_still_serving(sock)

            # Frame 0 must be the msgpack header; prepending an empty frame shifts every
            # boundary by one, which is exactly the corruption seen in production.
            sock.send_multipart([b"", *self._list_partitions_request()])
            reply = ZMQMessage.deserialize(sock.recv_multipart(copy=False))
            assert reply.request_type == ZMQRequestType.REQUEST_ERROR
            assert "undecodable" in reply.body["message"]

            self._assert_still_serving(sock)
            print("✓ controller still serving after an undecodable request")
        finally:
            if sock is not None and not sock.closed:
                sock.close(linger=0)
            ctx.term()

    def test_controller_rejects_unhandled_request_type(self, ray_setup):
        """PUT_DATA is a storage-unit request; the controller has no branch for it.

        Without the guard, the reply carried whatever response the previous loop iteration
        had left in ``response_msg``, so this probe received a stale LIST_PARTITIONS_RESPONSE.
        Now the requester gets a REQUEST_ERROR it can react to instead of a stale reply.
        """
        tq_controller = TransferQueueController.remote()
        ctx = zmq.Context()
        sock = None
        try:
            sock = self._connect(ctx, tq_controller)
            # Leaves a LIST_PARTITIONS_RESPONSE behind as the previous iteration's response.
            self._assert_still_serving(sock)

            sock.send_multipart(
                ZMQMessage.create(
                    request_type=ZMQRequestType.PUT_DATA,
                    sender_id="probe",
                    body={},
                ).serialize()
            )
            reply = ZMQMessage.deserialize(sock.recv_multipart(copy=False))
            assert reply.request_type == ZMQRequestType.REQUEST_ERROR
            assert "no handler" in reply.body["message"]

            self._assert_still_serving(sock)
            print("✓ controller rejected an unhandled request type without replaying a stale response")
        finally:
            if sock is not None and not sock.closed:
                sock.close(linger=0)
            ctx.term()

    def test_controller_replies_error_when_handler_raises(self, ray_setup):
        """A GET_META body missing its keys makes the handler raise KeyError.

        The exception used to kill the request thread, hanging every client. Now the
        requester gets a REQUEST_ERROR and the loop keeps serving subsequent requests.
        """
        tq_controller = TransferQueueController.remote()
        ctx = zmq.Context()
        sock = None
        try:
            sock = self._connect(ctx, tq_controller)

            sock.send_multipart(
                ZMQMessage.create(
                    request_type=ZMQRequestType.GET_META,
                    sender_id="probe",
                    body={},  # no data_fields/batch_size/partition_id -> KeyError in the handler
                ).serialize()
            )
            reply = ZMQMessage.deserialize(sock.recv_multipart(copy=False))
            assert reply.request_type == ZMQRequestType.REQUEST_ERROR
            assert "GET_META failed" in reply.body["message"]

            self._assert_still_serving(sock)
            print("✓ controller replied with an error when the handler raised")
        finally:
            if sock is not None and not sock.closed:
                sock.close(linger=0)
            ctx.term()

    def test_controller_metadata_and_slot_ownership_invariants(self, ray_setup):
        """Verify force_fetch unregistered fields, slot ownership, and duplicate KV keys."""
        from transfer_queue.controller import PUBLIC_PARTITION

        tq_controller = TransferQueueController.remote()

        # 1. force_fetch and link return status 0 when requested fields include an unregistered column,
        #    matching a previously registered-then-cleared column (history independence).
        dst = ray.get(tq_controller.get_metadata.remote(["a", "missing"], "p_force", mode="insert", batch_size=1))
        assert ray.get(
            tq_controller.update_production_status.remote(
                "p_force", dst.global_indexes, {"a": {"dtype": "torch.int64", "shape": (2,)}}
            )
        )
        partial = ray.get(tq_controller.get_metadata.remote(["a", "missing"], "p_force", mode="force_fetch"))
        assert partial.production_status.tolist() == [0]

        pub = ray.get(tq_controller.kv_retrieve_meta.remote(["pub0"], PUBLIC_PARTITION, create=True))
        assert ray.get(
            tq_controller.update_production_status.remote(
                PUBLIC_PARTITION, pub.global_indexes, {"shared": {"dtype": "torch.int64", "shape": (2,)}}
            )
        )
        linked = ray.get(
            tq_controller.link.remote(
                dst.global_indexes, "p_force", pub.global_indexes, ["shared"], ["a", "shared", "missing"]
            )
        )
        assert linked.production_status.tolist() == [0]

        # 2. Clearing a slot rejects stale update_production_status / set_custom_meta so recycled
        #    samples neither alias across partitions nor inherit ghost custom_meta.
        p1 = ray.get(tq_controller.get_metadata.remote(["v"], "p1", mode="insert", batch_size=1))
        recycled_idx = p1.global_indexes[0]
        ray.get(tq_controller.clear_meta.remote([recycled_idx], ["p1"]))
        ray.get(tq_controller.set_custom_meta.remote({"p1": {recycled_idx: {"ghost": True}}}))

        p2 = ray.get(tq_controller.get_metadata.remote(["v"], "p2", mode="insert", batch_size=1))
        assert p2.global_indexes == [recycled_idx]
        assert (
            ray.get(
                tq_controller.update_production_status.remote(
                    "p1", [recycled_idx], {"v": {"dtype": "torch.int64", "shape": (1,)}}
                )
            )
            is False
        )
        assert recycled_idx not in ray.get(tq_controller.get_partition_snapshot.remote("p1")).global_indexes

        ray.get(tq_controller.clear_meta.remote([recycled_idx], ["p2"]))
        reused_p1 = ray.get(tq_controller.get_metadata.remote(["v"], "p1", mode="insert", batch_size=1))
        assert reused_p1.global_indexes == [recycled_idx]
        assert reused_p1.custom_meta == [{}]

        # 3. Duplicate keys in kv_retrieve_meta(create=True) deduplicate; kv_link rejects duplicates.
        dup = ray.get(tq_controller.kv_retrieve_meta.remote(["dup", "dup"], "p_dup", create=True))
        assert dup.global_indexes[0] == dup.global_indexes[1]
        assert len(ray.get(tq_controller.get_partition_index_range.remote("p_dup"))) == 1

        pub_pair = ray.get(tq_controller.kv_retrieve_meta.remote(["pub1", "pub2"], PUBLIC_PARTITION, create=True))
        assert ray.get(
            tq_controller.update_production_status.remote(
                PUBLIC_PARTITION, pub_pair.global_indexes, {"shared": {"dtype": "torch.int64", "shape": (2,)}}
            )
        )
        with pytest.raises(ValueError, match="unique"):
            ray.get(tq_controller.kv_link.remote(["dup", "dup"], "p_dup", ["pub1", "pub2"], ["shared"]))
        assert ray.get(tq_controller.get_partition_snapshot.remote(PUBLIC_PARTITION)).linked_by == {}
        linked_dup = ray.get(
            tq_controller.link.remote(
                [np.int64(dup.global_indexes[0])],
                "p_dup",
                [np.int64(pub_pair.global_indexes[0])],
                ["shared"],
                ["shared"],
            )
        )
        assert type(linked_dup._links[0]["shared"]) is int

        # 4. Pre-allocated (reserved) rows returned by force_fetch accept set_custom_meta and
        #    update_production_status, and once written are promoted out of pre_allocated_global_indexes.
        pre_controller = TransferQueueController.options(
            runtime_env={"env_vars": {"TQ_PRE_ALLOC_SAMPLE_NUM": "3"}}
        ).remote()
        inserted = ray.get(pre_controller.get_metadata.remote(["v"], "p_pre", mode="insert", batch_size=1))
        ff = ray.get(pre_controller.get_metadata.remote(["v"], "p_pre", mode="force_fetch"))
        assert ff.size == 3 and set(inserted.global_indexes).issubset(ff.global_indexes)

        ray.get(pre_controller.set_custom_meta.remote({"p_pre": {idx: {"slot": idx} for idx in ff.global_indexes}}))
        ff_tagged = ray.get(pre_controller.get_metadata.remote(["v"], "p_pre", mode="force_fetch"))
        assert ff_tagged.custom_meta == [{"slot": idx} for idx in ff_tagged.global_indexes]

        assert ray.get(
            pre_controller.update_production_status.remote(
                "p_pre", ff.global_indexes, {"v": {"dtype": "torch.int64", "shape": (1,)}}
            )
        )
        snap = ray.get(pre_controller.get_partition_snapshot.remote("p_pre"))
        assert snap.pre_allocated_global_indexes == set()
        next_insert = ray.get(pre_controller.get_metadata.remote(["v"], "p_pre", mode="insert", batch_size=1))
        assert set(next_insert.global_indexes).isdisjoint(ff.global_indexes)
