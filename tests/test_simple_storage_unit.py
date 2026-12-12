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

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import errno
import pickle
import threading
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import ray
import tensordict
import torch

from transfer_queue.storage.simple_storage import (
    HybridStorageUnitData,
    SimpleStorageUnit,
    SSDFileStore,
    StorageKeyNotFoundError,
    _apply_data_parser,
    _SSDValueRef,
)
from transfer_queue.utils.serial_utils import MsgpackDecoder, MsgpackEncoder
from transfer_queue.utils.zmq_backend import zmq
from transfer_queue.utils.zmq_utils import (
    STORAGE_MANAGER_IDENTITY_PREFIX,
    ZMQMessage,
    ZMQRequestType,
    create_zmq_socket,
)


class MockStorageClient:
    """Mock client for testing storage unit operations."""

    def __init__(self, storage_put_get_address, storage_ip, identity=None):
        self.context = zmq.Context()
        # The storage unit's ROUTER worker drops identities outside STORAGE_CLIENT_IDENTITY_PREFIXES,
        # so mirror the prefix a real storage manager uses instead of letting ZMQ auto-assign one.
        if identity is None:
            identity = f"{STORAGE_MANAGER_IDENTITY_PREFIX}{uuid4().hex[:8]}".encode()
        self.socket = create_zmq_socket(self.context, zmq.DEALER, storage_ip, identity=identity)
        self.socket.setsockopt(zmq.RCVTIMEO, 5000)  # 5 second timeout
        self.socket.connect(storage_put_get_address)

    def send_put(self, client_id, global_indexes, field_data, data_parser=None):
        body = {"global_indexes": global_indexes, "data": field_data}
        if data_parser is not None:
            body["data_parser"] = data_parser
        msg = ZMQMessage.create(
            request_type=ZMQRequestType.PUT_DATA,
            sender_id=f"mock_client_{client_id}",
            body=body,
        )
        self.socket.send_multipart(msg.serialize())
        return ZMQMessage.deserialize(self.socket.recv_multipart(copy=False))

    def send_get(self, client_id, global_indexes, fields, data_parser=None, parser_args=None):
        body = {"global_indexes": global_indexes, "fields": fields}
        if data_parser is not None:
            body.update(data_parser=data_parser, parser_args=parser_args)
        msg = ZMQMessage.create(
            request_type=ZMQRequestType.GET_DATA,
            sender_id=f"mock_client_{client_id}",
            body=body,
        )
        self.socket.send_multipart(msg.serialize())
        return ZMQMessage.deserialize(self.socket.recv_multipart(copy=False))

    def send_clear(self, client_id, global_indexes):
        msg = ZMQMessage.create(
            request_type=ZMQRequestType.CLEAR_DATA,
            sender_id=f"mock_client_{client_id}",
            body={"global_indexes": global_indexes},
        )
        self.socket.send_multipart(msg.serialize())
        return ZMQMessage.deserialize(self.socket.recv_multipart(copy=False))

    def send_save_checkpoint(self, client_id, path):
        msg = ZMQMessage.create(
            request_type=ZMQRequestType.SAVE_STORAGE_CHECKPOINT,
            sender_id=f"mock_client_{client_id}",
            body={"path": path},
        )
        self.socket.send_multipart(msg.serialize())
        return ZMQMessage.deserialize(self.socket.recv_multipart(copy=False))

    def send_load_checkpoint(self, client_id, path):
        msg = ZMQMessage.create(
            request_type=ZMQRequestType.LOAD_STORAGE_CHECKPOINT,
            sender_id=f"mock_client_{client_id}",
            body={"path": path},
        )
        self.socket.send_multipart(msg.serialize())
        return ZMQMessage.deserialize(self.socket.recv_multipart(copy=False))

    def close(self):
        self.socket.close()
        self.context.term()


@pytest.fixture(scope="session")
def ray_setup():
    """Initialize Ray for testing."""
    ray.init(ignore_reinit_error=True)
    yield
    ray.shutdown()


@pytest.fixture
def storage_setup(ray_setup):
    """Set up storage unit for testing."""
    storage_size = 10000
    tensordict.set_list_to_stack(True).set()

    # Start Ray actor for SimpleStorageUnit
    storage_actor = SimpleStorageUnit.options(max_concurrency=50, num_cpus=1).remote(
        config={"total_storage_size": storage_size, "num_data_storage_units": 1}
    )

    # Get ZMQ server info from storage unit
    zmq_info = ray.get(storage_actor.get_zmq_server_info.remote())
    put_get_address = zmq_info.to_addr("put_get_socket")
    time.sleep(1)  # Wait for socket to be ready

    yield storage_actor, put_get_address, zmq_info.ip

    # Cleanup
    ray.kill(storage_actor)


def test_put_get_single_client(storage_setup):
    """Test basic put and get operations with a single client."""
    _, put_get_address, storage_ip = storage_setup

    client = MockStorageClient(put_get_address, storage_ip)

    # PUT data
    global_indexes = [0, 1, 2]
    field_data = {
        "log_probs": [torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0, 5.0, 6.0]), torch.tensor([7.0, 8.0, 9.0])],
        "rewards": [torch.tensor([10.0]), torch.tensor([20.0]), torch.tensor([30.0])],
    }

    response = client.send_put(0, global_indexes, field_data)
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE

    # GET data
    response = client.send_get(0, [0, 1], ["log_probs", "rewards"])
    assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE

    retrieved_data = response.body["data"]
    assert "log_probs" in retrieved_data
    assert "rewards" in retrieved_data
    assert len(retrieved_data["log_probs"]) == 2
    assert len(retrieved_data["rewards"]) == 2

    # Verify data correctness
    torch.testing.assert_close(retrieved_data["log_probs"][0], torch.tensor([1.0, 2.0, 3.0]))
    torch.testing.assert_close(retrieved_data["log_probs"][1], torch.tensor([4.0, 5.0, 6.0]))
    torch.testing.assert_close(retrieved_data["rewards"][0], torch.tensor([10.0]))
    torch.testing.assert_close(retrieved_data["rewards"][1], torch.tensor([20.0]))

    client.close()


def test_put_get_multiple_clients(storage_setup):
    """Test put and get operations with multiple clients."""
    _, put_get_address, storage_ip = storage_setup

    num_clients = 3
    clients = [MockStorageClient(put_get_address, storage_ip) for _ in range(num_clients)]

    # Each client puts unique data using different global_indexes
    for i, client in enumerate(clients):
        global_indexes = [i * 10 + 0, i * 10 + 1, i * 10 + 2]
        field_data = {
            "log_probs": [
                torch.tensor([i, i + 1, i + 2]),
                torch.tensor([i + 3, i + 4, i + 5]),
                torch.tensor([i + 6, i + 7, i + 8]),
            ],
            "rewards": [torch.tensor([i * 10]), torch.tensor([i * 10 + 10]), torch.tensor([i * 10 + 20])],
        }

        response = client.send_put(i, global_indexes, field_data)
        assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE

    # Test overlapping global indexes
    overlapping_client = MockStorageClient(put_get_address, storage_ip)
    overlap_global_indexes = [0]  # Overlaps with first client's index 0
    overlap_field_data = {"log_probs": [torch.tensor([999, 999, 999])], "rewards": [torch.tensor([999])]}
    response = overlapping_client.send_put(99, overlap_global_indexes, overlap_field_data)
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE

    # Each original client gets its own data (except for index 0 which was overwritten)
    for i, client in enumerate(clients):
        response = client.send_get(i, [i * 10 + 0, i * 10 + 1], ["log_probs", "rewards"])
        assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE

        retrieved_data = response.body["data"]
        assert len(retrieved_data["log_probs"]) == 2
        assert len(retrieved_data["rewards"]) == 2

        # For index 0, expect data from overlapping_client; others from original client
        if i == 0:
            # Index 0 was overwritten
            torch.testing.assert_close(retrieved_data["log_probs"][0], torch.tensor([999, 999, 999]))
            torch.testing.assert_close(retrieved_data["rewards"][0], torch.tensor([999]))
            # Index 1 remains original
            torch.testing.assert_close(retrieved_data["log_probs"][1], torch.tensor([3, 4, 5]))
            torch.testing.assert_close(retrieved_data["rewards"][1], torch.tensor([10]))
        else:
            # All data remains original
            torch.testing.assert_close(retrieved_data["log_probs"][0], torch.tensor([i, i + 1, i + 2]))
            torch.testing.assert_close(retrieved_data["log_probs"][1], torch.tensor([i + 3, i + 4, i + 5]))
            torch.testing.assert_close(retrieved_data["rewards"][0], torch.tensor([i * 10]))
            torch.testing.assert_close(retrieved_data["rewards"][1], torch.tensor([i * 10 + 10]))

    # Cleanup
    for client in clients:
        client.close()
    overlapping_client.close()


def test_performance_basic(storage_setup):
    """Basic performance test with larger data volume."""
    _, put_get_address, storage_ip = storage_setup

    client = MockStorageClient(put_get_address, storage_ip)

    # PUT performance test
    put_latencies = []
    num_puts = 10  # Reduced for faster testing
    batch_size = 16  # Reduced for faster testing

    for i in range(num_puts):
        start = time.time()

        # Use batch size and index mapping
        global_indexes = list(range(i * batch_size, (i + 1) * batch_size))

        # Create tensor data
        log_probs_data = []
        rewards_data = []

        for _ in range(batch_size):
            # Smaller tensors for faster testing
            log_probs_tensor = torch.randn(100)
            rewards_tensor = torch.randn(100)
            log_probs_data.append(log_probs_tensor)
            rewards_data.append(rewards_tensor)

        field_data = {"log_probs": log_probs_data, "rewards": rewards_data}

        response = client.send_put(0, global_indexes, field_data)
        latency = time.time() - start
        put_latencies.append(latency)
        assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE

    # GET performance test
    get_latencies = []
    num_gets = 10

    for i in range(num_gets):
        start = time.time()
        # Retrieve batch of data
        global_indexes = list(range(i * batch_size, (i + 1) * batch_size))
        response = client.send_get(0, global_indexes, ["log_probs", "rewards"])
        latency = time.time() - start
        get_latencies.append(latency)
        assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE

    avg_put_latency = sum(put_latencies) / len(put_latencies) * 1000  # ms
    avg_get_latency = sum(get_latencies) / len(get_latencies) * 1000  # ms

    # More lenient performance thresholds for testing environment
    assert avg_put_latency < 1500, f"Avg PUT latency {avg_put_latency}ms exceeds threshold"
    assert avg_get_latency < 1500, f"Avg GET latency {avg_get_latency}ms exceeds threshold"

    client.close()


def test_put_get_nested_tensor(storage_setup):
    """Test put and get operations with nested tensors."""
    _, put_get_address, storage_ip = storage_setup

    client = MockStorageClient(put_get_address, storage_ip)

    # PUT data with nested tensors
    global_indexes = [0, 1, 2]
    field_data = {
        "variable_length_sequences": [
            torch.tensor([-0.5, -1.2, -0.8]),
            torch.tensor([-0.3, -1.5, -2.1, -0.9]),
            torch.tensor([-1.1, -0.7]),
        ],
        "attention_mask": [torch.tensor([1, 1, 1]), torch.tensor([1, 1, 1, 1]), torch.tensor([1, 1])],
    }

    response = client.send_put(0, global_indexes, field_data)
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE

    # GET data
    response = client.send_get(0, [0, 2], ["variable_length_sequences", "attention_mask"])
    assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE

    retrieved_data = response.body["data"]
    assert "variable_length_sequences" in retrieved_data
    assert "attention_mask" in retrieved_data
    assert len(retrieved_data["variable_length_sequences"]) == 2
    assert len(retrieved_data["attention_mask"]) == 2

    # Verify data correctness
    torch.testing.assert_close(retrieved_data["variable_length_sequences"][0], torch.tensor([-0.5, -1.2, -0.8]))
    torch.testing.assert_close(retrieved_data["variable_length_sequences"][1], torch.tensor([-1.1, -0.7]))
    torch.testing.assert_close(retrieved_data["attention_mask"][0], torch.tensor([1, 1, 1]))
    torch.testing.assert_close(retrieved_data["attention_mask"][1], torch.tensor([1, 1]))

    client.close()


def test_put_get_non_tensor_data(storage_setup):
    """Test put and get operations with non-tensor data (strings)."""
    _, put_get_address, storage_ip = storage_setup

    client = MockStorageClient(put_get_address, storage_ip)

    # PUT data with non-tensor data
    global_indexes = [0, 1, 2]
    field_data = {
        "prompt_text": ["Hello world!", "This is a longer sentence for testing", "Test case"],
        "response_text": ["Hi there!", "This is the response to the longer sentence", "Test response"],
    }

    response = client.send_put(0, global_indexes, field_data)
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE

    # GET data
    response = client.send_get(0, [0, 1, 2], ["prompt_text", "response_text"])
    assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE

    retrieved_data = response.body["data"]
    assert "prompt_text" in retrieved_data
    assert "response_text" in retrieved_data

    # Verify data correctness
    assert isinstance(retrieved_data["prompt_text"][0], str)
    assert isinstance(retrieved_data["response_text"][0], str)

    assert retrieved_data["prompt_text"][0] == "Hello world!"
    assert retrieved_data["prompt_text"][1] == "This is a longer sentence for testing"
    assert retrieved_data["prompt_text"][2] == "Test case"
    assert retrieved_data["response_text"][0] == "Hi there!"
    assert retrieved_data["response_text"][1] == "This is the response to the longer sentence"
    assert retrieved_data["response_text"][2] == "Test response"

    client.close()


def test_put_get_single_item(storage_setup):
    """Test put and get operations for a single item."""
    _, put_get_address, storage_ip = storage_setup

    client = MockStorageClient(put_get_address, storage_ip)

    # PUT single item data
    field_data = {
        "prompt_text": ["Hello world!"],
        "attention_mask": [torch.tensor([1, 1, 1])],
    }
    response = client.send_put(0, [0], field_data)
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE

    # GET data
    response = client.send_get(0, [0], ["prompt_text", "attention_mask"])
    assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE

    retrieved_data = response.body["data"]

    assert "prompt_text" in retrieved_data
    assert "attention_mask" in retrieved_data

    assert retrieved_data["prompt_text"][0] == "Hello world!"
    assert len(retrieved_data["attention_mask"]) == 1
    torch.testing.assert_close(retrieved_data["attention_mask"][0], torch.tensor([1, 1, 1]))

    client.close()


def test_clear_data(storage_setup):
    """Test clear operations."""
    _, put_get_address, storage_ip = storage_setup

    client = MockStorageClient(put_get_address, storage_ip)

    # PUT data first
    global_indexes = [0, 1, 2]
    field_data = {
        "log_probs": [torch.tensor([1.0]), torch.tensor([2.0]), torch.tensor([3.0])],
        "rewards": [torch.tensor([10.0]), torch.tensor([20.0]), torch.tensor([30.0])],
    }

    response = client.send_put(0, global_indexes, field_data)
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE

    # Verify data exists
    response = client.send_get(0, [0, 1, 2], ["log_probs"])
    assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE
    assert len(response.body["data"]["log_probs"]) == 3

    # Clear data
    response = client.send_clear(0, [0, 2])  # Clear only indexes 0 and 2
    assert response.request_type == ZMQRequestType.CLEAR_DATA_RESPONSE

    # Verify some data is cleared (but index 1 should still exist)
    response = client.send_get(0, [1], ["log_probs"])
    assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE
    assert len(response.body["data"]["log_probs"]) == 1
    torch.testing.assert_close(response.body["data"]["log_probs"][0], torch.tensor([2.0]))

    client.close()


def test_storage_unit_data_direct():
    """Test StorageUnitData class directly without ZMQ."""
    from transfer_queue.storage import StorageUnitData

    storage_data = StorageUnitData(storage_size=10)

    field_data = {
        "log_probs": [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])],
        "rewards": [torch.tensor([10.0]), torch.tensor([20.0])],
    }
    # global_indexes = global_index values (e.g., 0 and 1)
    storage_data.put_data(field_data, [0, 1])

    result = storage_data.get_data(["log_probs", "rewards"], [0, 1])
    assert "log_probs" in result
    assert "rewards" in result
    assert len(result["log_probs"]) == 2
    assert len(result["rewards"]) == 2

    result_single = storage_data.get_data(["log_probs"], [0])
    torch.testing.assert_close(result_single["log_probs"][0], torch.tensor([1.0, 2.0]))

    # clear: key is removed (not set to None)
    storage_data.clear([0])
    assert 0 not in storage_data.field_data["log_probs"]  # key gone
    assert 1 in storage_data.field_data["log_probs"]  # other key intact

    # field-level clear keeps the sample and its other fields
    storage_data.clear([1], fields=["rewards", "missing"])
    assert 1 not in storage_data.field_data["rewards"]
    assert 1 in storage_data.field_data["log_probs"]
    assert storage_data._active_keys == {1}


def test_storage_unit_data_capacity_uses_active_keys():
    """Capacity check must use _active_keys, not scan field_data."""
    from transfer_queue.storage.simple_storage import StorageUnitData

    storage = StorageUnitData(storage_size=3)

    # Fill to capacity
    storage.put_data({"f": [1, 2, 3]}, global_indexes=[0, 1, 2])
    assert len(storage._active_keys) == 3

    # Exceeding capacity must raise
    with pytest.raises(ValueError, match="Storage capacity exceeded"):
        storage.put_data({"f": [4]}, global_indexes=[3])

    # After clearing one key, adding one more should succeed
    storage.clear(keys=[2])
    assert len(storage._active_keys) == 2
    storage.put_data({"f": [4]}, global_indexes=[3])
    assert storage._active_keys == {0, 1, 3}


def test_hybrid_storage_routes_each_sample_by_payload_size_and_clears(tmp_path):
    """Large samples use SSD while small samples preserve the in-memory contract."""
    storage = HybridStorageUnitData(
        storage_size=10,
        threshold_bytes=64,
        ssd_path=str(tmp_path),
        run_id="test-run",
        unit_id="test-unit",
    )
    large_sparse = torch.sparse_coo_tensor(
        torch.stack((torch.arange(16), torch.arange(16))),
        torch.ones(16),
        size=(16, 16),
    )
    try:
        storage.put_data(
            {
                "mixed": [b"x" * 100, b"y" * 10],
                "small": [1, 2],
                "unsupported": [large_sparse, b"small"],
            },
            [1, 2],
        )

        assert storage.get_data(["mixed", "small"], [1, 2]) == {
            "small": [1, 2],
            "mixed": [b"x" * 100, b"y" * 10],
        }
        assert len(list(tmp_path.rglob("*.bin"))) == 1
        assert storage.ssd_active_values == 1
        assert storage.ssd_active_bytes == 100
        assert storage.ssd_fallback_values_total == 1

        storage.clear([1])
        assert storage.active_key_count == 1
        assert storage.ssd_active_values == 0
        assert storage.ssd_active_bytes == 0
        assert storage.ssd_fallback_values_total == 1
        assert not list(tmp_path.rglob("*.bin"))
        with pytest.raises(StorageKeyNotFoundError):
            storage.get_data(["mixed"], [1])

        storage.clear([2])
        with pytest.raises(StorageKeyNotFoundError):
            storage.get_data(["mixed"], [2])
    finally:
        storage.close()

    assert not (tmp_path / "transfer_queue_ssd_offload" / "test-run").exists()


def test_hybrid_storage_field_clear_unlinks_only_that_field(tmp_path):
    storage = HybridStorageUnitData(
        storage_size=10,
        threshold_bytes=64,
        ssd_path=str(tmp_path),
        run_id="test-run",
        unit_id="test-unit",
    )
    try:
        storage.put_data({"pixel_values": [b"p" * 100], "ids": [b"i" * 100]}, [1])
        assert storage.ssd_active_values == 2

        storage.clear([1], fields=["pixel_values"])

        assert storage.ssd_active_values == 1
        assert storage.ssd_active_bytes == 100
        assert len(list(tmp_path.rglob("*.bin"))) == 1
        assert storage.active_key_count == 1
        assert storage.get_data(["ids"], [1]) == {"ids": [b"i" * 100]}
        with pytest.raises(StorageKeyNotFoundError):
            storage.get_data(["pixel_values"], [1])
    finally:
        storage.close()


def test_hybrid_storage_cleans_completed_ssd_writes_after_batch_failure(tmp_path, monkeypatch):
    """A failed SSD batch removes files written by its successful tasks."""
    storage = HybridStorageUnitData(
        storage_size=10,
        threshold_bytes=64,
        ssd_path=str(tmp_path),
        run_id="test-run",
        unit_id="test-unit",
    )

    write_value_file = storage._ssd_store._write_value_file

    def fail_one_write(encoded_value):
        if encoded_value.payload[0] == ord("y"):
            raise OSError("injected SSD failure")
        return write_value_file(encoded_value)

    monkeypatch.setattr(storage._ssd_store, "_write_value_file", fail_one_write)
    try:
        with pytest.raises(OSError, match="injected SSD failure"):
            storage.put_data(
                {"small": [1, 2], "large": [b"x" * 100, b"y" * 100]},
                [1, 2],
            )

        assert not list(tmp_path.rglob("*.bin"))
    finally:
        storage.close()


def test_failed_ssd_overwrite_preserves_old_value(tmp_path, monkeypatch):
    storage = HybridStorageUnitData(
        storage_size=10,
        threshold_bytes=64,
        ssd_path=str(tmp_path),
        run_id="test-run",
        unit_id="test-unit",
    )
    old_value = b"o" * 100
    try:
        storage.put_data({"value": [old_value]}, [1])
        old_path = next(tmp_path.rglob("*.bin"))

        def fail_write(_fd, _data):
            raise OSError("injected overwrite failure")

        monkeypatch.setattr(storage._ssd_store, "_write_all_bytes", fail_write)
        with pytest.raises(OSError, match="injected overwrite failure"):
            storage.put_data({"value": [b"n" * 100]}, [1])

        assert storage.get_data(["value"], [1])["value"] == [old_value]
        assert storage._ssd_active_values == 1
        assert storage._ssd_active_bytes == len(old_value)
        assert old_path.exists()
        assert list(tmp_path.rglob("*.bin")) == [old_path]
    finally:
        storage.close()


def test_failed_ssd_write_on_second_field_leaves_every_field_unchanged(tmp_path, monkeypatch):
    storage = HybridStorageUnitData(
        storage_size=10,
        threshold_bytes=64,
        ssd_path=str(tmp_path),
        run_id="test-run",
        unit_id="test-unit",
    )
    try:
        storage.put_data({"a": [b"a" * 100], "b": [b"b" * 100]}, [1])
        old_files = set(tmp_path.rglob("*.bin"))

        write_values = storage._ssd_store.write_values
        calls = []

        def fail_second_field(encoded_values):
            calls.append(encoded_values)
            if len(calls) == 2:
                raise OSError(errno.ENOSPC, "No space left on device")
            return write_values(encoded_values)

        monkeypatch.setattr(storage._ssd_store, "write_values", fail_second_field)
        with pytest.raises(OSError, match="No space left"):
            storage.put_data({"a": [b"A" * 100], "b": [b"B" * 100]}, [1])

        assert storage.get_data(["a", "b"], [1]) == {"a": [b"a" * 100], "b": [b"b" * 100]}
        assert set(tmp_path.rglob("*.bin")) == old_files
        assert storage.ssd_active_values == 2
        assert storage.ssd_active_bytes == 200
    finally:
        storage.close()


@pytest.mark.parametrize("threshold_bytes", [0, -1])
def test_hybrid_storage_requires_positive_threshold(tmp_path, threshold_bytes):
    with pytest.raises(ValueError, match="threshold must be greater than zero"):
        HybridStorageUnitData(
            storage_size=10,
            threshold_bytes=threshold_bytes,
            ssd_path=str(tmp_path),
            run_id="test-run",
            unit_id="test-unit",
        )


def test_hybrid_checkpoint_copies_ssd_values_without_materializing(tmp_path, monkeypatch):
    storage = HybridStorageUnitData(
        storage_size=10,
        threshold_bytes=64,
        ssd_path=str(tmp_path / "ssd"),
        run_id="test-run",
        unit_id="test-unit",
    )
    checkpoint_path = tmp_path / "storage_unit.pkl"
    try:
        storage.put_data({"value": [b"small", b"x" * 100]}, [1, 2])

        def fail_materialization(*_args):
            raise AssertionError("checkpoint must not materialize or re-encode SSD values")

        with monkeypatch.context() as patch:
            patch.setattr(storage._ssd_store, "read_values", fail_materialization)
            storage.save_checkpoint(checkpoint_path, "test-unit")

        with open(checkpoint_path, "rb") as f:
            manifest = pickle.load(f)
        assert manifest["field_data"] == {"value": {1: b"small"}}
        checkpoint_ref = manifest["ssd_index"]["value"][2]
        blob_path = Path(f"{checkpoint_path}.blobs") / checkpoint_ref["filename"]
        assert blob_path.read_bytes() == b"x" * 100

        storage.clear([1, 2])
        with monkeypatch.context() as patch:
            patch.setattr(
                HybridStorageUnitData,
                "_sample_from_value",
                staticmethod(fail_materialization),
            )
            storage.load_checkpoint(checkpoint_path)

        assert storage.get_data(["value"], [1, 2]) == {"value": [b"small", b"x" * 100]}
        assert storage._ssd_active_values == 1
        assert storage._ssd_active_bytes == 100
    finally:
        storage.close()


def test_hybrid_checkpoint_load_failure_preserves_existing_state(tmp_path, monkeypatch):
    storage = HybridStorageUnitData(
        storage_size=10,
        threshold_bytes=64,
        ssd_path=str(tmp_path / "target-ssd"),
        run_id="target-run",
        unit_id="target-unit",
    )
    checkpoint_storage = HybridStorageUnitData(
        storage_size=10,
        threshold_bytes=64,
        ssd_path=str(tmp_path / "checkpoint-ssd"),
        run_id="checkpoint-run",
        unit_id="checkpoint-unit",
    )
    checkpoint_path = tmp_path / "storage_unit.pkl"
    try:
        storage.put_data({"value": [b"original" * 16]}, [1])
        original_files = set((tmp_path / "target-ssd").rglob("*.bin"))

        checkpoint_storage.put_data({"value": [b"x" * 100, b"y" * 100]}, [2, 3])
        checkpoint_storage.save_checkpoint(checkpoint_path, "checkpoint-unit")

        import_file = storage._ssd_store.import_file
        import_count = 0

        def fail_on_second_import(source, metadata):
            nonlocal import_count
            import_count += 1
            if import_count == 2:
                raise OSError("injected checkpoint import failure")
            return import_file(source, metadata)

        monkeypatch.setattr(storage._ssd_store, "import_file", fail_on_second_import)

        with pytest.raises(OSError, match="injected checkpoint import failure"):
            storage.load_checkpoint(checkpoint_path)

        assert storage.get_data(["value"], [1]) == {"value": [b"original" * 16]}
        assert storage.active_key_count == 1
        assert set((tmp_path / "target-ssd").rglob("*.bin")) == original_files
    finally:
        storage.close()
        checkpoint_storage.close()


def test_hybrid_storage_loads_legacy_logical_checkpoint(tmp_path):
    storage = HybridStorageUnitData(
        storage_size=1,
        threshold_bytes=64,
        ssd_path=str(tmp_path / "ssd"),
        run_id="test-run",
        unit_id="test-unit",
    )
    checkpoint_path = tmp_path / "legacy.pkl"
    with open(checkpoint_path, "wb") as f:
        pickle.dump(
            {
                "storage_unit_id": "old-unit",
                "storage_unit_size": 10,
                "field_data": {"value": {1: b"x" * 100, 2: b"y" * 100}},
                "active_keys": {1, 2},
            },
            f,
        )

    try:
        storage.load_checkpoint(checkpoint_path)
        assert all(isinstance(value, _SSDValueRef) for value in storage.field_data["value"].values())
        assert storage._ssd_active_values == 2
        assert storage._ssd_active_bytes == 200
        assert storage.get_data(["value"], [1, 2]) == {"value": [b"x" * 100, b"y" * 100]}
    finally:
        storage.close()


def test_hybrid_storage_round_trips_supported_codecs(tmp_path):
    storage = HybridStorageUnitData(
        storage_size=10,
        threshold_bytes=64,
        ssd_path=str(tmp_path),
        run_id="test-run",
        unit_id="test-unit",
    )
    values = torch.arange(64, dtype=torch.float32).view(2, 32)
    variable = [
        torch.arange(20, dtype=torch.float32),
        torch.arange(40, dtype=torch.float32),
    ]
    arrays = np.arange(64, dtype=np.float32).reshape(2, 32)
    structured = np.zeros((2, 8), dtype=[("index", "<i4"), ("score", "<f8")])
    structured["index"] = np.arange(16).reshape(2, 8)
    structured["score"] = np.arange(16, dtype=np.float64).reshape(2, 8) / 2
    objects = [{"payload": "a" * 100}, {"payload": "b" * 100}]
    try:
        fields = {
            "tensor": values,
            "variable": variable,
            "array": arrays,
            "structured": structured,
            "object": objects,
        }
        storage.put_data(fields, [1, 2])
        assert all(
            isinstance(value, _SSDValueRef)
            for stored_values in storage.field_data.values()
            for value in stored_values.values()
        )
        assert {entry.codec for entry in storage.field_data["tensor"].values()} == {"tensor"}
        assert {entry.codec for entry in storage.field_data["array"].values()} == {"numpy"}
        assert {entry.codec for entry in storage.field_data["structured"].values()} == {"numpy"}
        assert {entry.codec for entry in storage.field_data["object"].values()} == {"pickle"}

        result = storage.get_data(list(fields), [1, 2])
        torch.testing.assert_close(result["tensor"][0], values[0])
        torch.testing.assert_close(result["tensor"][1], values[1])
        torch.testing.assert_close(result["variable"][0], variable[0])
        torch.testing.assert_close(result["variable"][1], variable[1])
        np.testing.assert_array_equal(result["array"][0], arrays[0])
        np.testing.assert_array_equal(result["array"][1], arrays[1])
        np.testing.assert_array_equal(result["structured"][0], structured[0])
        np.testing.assert_array_equal(result["structured"][1], structured[1])
        assert result["structured"][0].dtype == structured.dtype
        assert result["object"] == objects
    finally:
        storage.close()


def test_ssd_file_store_creates_missing_parent_directories(tmp_path):
    ssd_path = tmp_path / "missing" / "nested"
    store = SSDFileStore(str(ssd_path), "test-run", "test-unit")
    try:
        assert (ssd_path / "transfer_queue_ssd_offload").is_dir()
    finally:
        store.close()


def test_storage_unit_data_parser(storage_setup):
    """Test data_parser functionality in SimpleStorageUnit.

    Writes two columns:
    - normal_data: regular tensors, should remain unchanged
    - data_to_be_parsed: list of shape descriptors (list of ints)

    data_parser converts shape descriptors into random tensors of those shapes.
    """
    _, put_get_address, storage_ip = storage_setup
    client = MockStorageClient(put_get_address, storage_ip)

    def create_data_by_shape_parser(field_data):
        if "data_to_be_parsed" in field_data:
            shapes = field_data["data_to_be_parsed"]
            field_data["data_to_be_parsed"] = [torch.randn(shape) for shape in shapes]
        return field_data

    # Prepare data: normal_data is a batch tensor, data_to_be_parsed is a list of shape lists
    field_data = {
        "normal_data": torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        "data_to_be_parsed": [[2, 3], [1, 4], [3, 2]],
    }
    global_indexes = [0, 1, 2]

    # Put with data_parser
    response = client.send_put(0, global_indexes, field_data, data_parser=create_data_by_shape_parser)
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE, f"Put failed: {response.body}"

    # Get back
    response = client.send_get(0, global_indexes, ["normal_data", "data_to_be_parsed"])
    assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE

    result = response.body["data"]

    # Verify normal_data is unchanged
    torch.testing.assert_close(result["normal_data"][0], torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(result["normal_data"][1], torch.tensor([3.0, 4.0]))
    torch.testing.assert_close(result["normal_data"][2], torch.tensor([5.0, 6.0]))

    # Verify data_to_be_parsed shapes match the input shape descriptors
    expected_shapes = [(2, 3), (1, 4), (3, 2)]
    for i, expected_shape in enumerate(expected_shapes):
        actual_shape = tuple(result["data_to_be_parsed"][i].shape)
        assert actual_shape == expected_shape, (
            f"Shape mismatch at index {i}: expected {expected_shape}, got {actual_shape}"
        )

    client.close()


def test_storage_unit_data_parser_callable_types(storage_setup):
    """Test that various callable types (partial, callable class) work as data_parser."""
    _, put_get_address, storage_ip = storage_setup
    client = MockStorageClient(put_get_address, storage_ip)

    from functools import partial

    # 1. Test functools.partial
    def _partial_parser(field_data, prefix):
        if "text" in field_data:
            field_data["text"] = [f"{prefix}{t}" for t in field_data["text"]]
        return field_data

    partial_parser = partial(_partial_parser, prefix="parsed_")

    response = client.send_put(
        0,
        [0, 1],
        {"text": ["a", "b"]},
        data_parser=partial_parser,
    )
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE, f"partial parser failed: {response.body}"

    response = client.send_get(0, [0, 1], ["text"])
    assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE
    assert response.body["data"]["text"] == ["parsed_a", "parsed_b"]

    # 2. Test callable class instance
    class CallableParser:
        def __call__(self, field_data):
            if "value" in field_data:
                field_data["value"] = [v * 2 for v in field_data["value"]]
            return field_data

    callable_parser = CallableParser()
    response = client.send_put(
        0,
        [2, 3],
        {"value": [1, 2]},
        data_parser=callable_parser,
    )
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE, f"callable class parser failed: {response.body}"

    response = client.send_get(0, [2, 3], ["value"])
    assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE
    assert response.body["data"]["value"] == [2, 4]

    client.close()


def test_storage_unit_get_data_parser_parses_each_field_without_changing_stored_values(storage_setup):
    _, put_get_address, storage_ip = storage_setup
    client = MockStorageClient(put_get_address, storage_ip)
    tokens = torch.arange(8).reshape(2, 4)
    images = [["i0", "i1", "i2"], ["j0", "j1"]]
    response = client.send_put(0, [0, 1], {"tokens": tokens, "images": images})
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE, response.body

    def pick(data, args):
        data["tokens"] = [value[:n] for value, (n, _) in zip(data["tokens"], args, strict=True)]
        data["images"] = [[value[i] for i in idx] for value, (_, idx) in zip(data["images"], args, strict=True)]
        return data

    response = client.send_get(0, [1, 0], ["tokens", "images"], data_parser=pick, parser_args=[(1, [1]), (3, [2, 0])])
    assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE, response.body
    torch.testing.assert_close(response.body["data"]["tokens"], [tokens[1, :1], tokens[0, :3]])
    assert response.body["data"]["images"] == [["j1"], ["i2", "i0"]]

    response = client.send_get(0, [0, 1], ["tokens", "images"])
    torch.testing.assert_close(response.body["data"]["tokens"], [tokens[0], tokens[1]])
    assert response.body["data"]["images"] == images

    def drop_one(data, _args):
        data["tokens"] = data["tokens"][:-1]
        return data

    response = client.send_get(0, [0, 1], ["tokens"], data_parser=drop_one)
    assert response.request_type == ZMQRequestType.GET_ERROR
    assert "data_parser changed the number of elements" in response.body["message"]

    def unencodable(data, _args):
        data["tokens"] = [(x for x in ()) for _ in data["tokens"]]
        return data

    response = client.send_get(0, [0, 1], ["tokens"], data_parser=unencodable)
    assert response.request_type == ZMQRequestType.GET_ERROR
    assert "failed to serialize response" in response.body["message"]
    response = client.send_get(0, [0], ["tokens"])
    torch.testing.assert_close(response.body["data"]["tokens"], [tokens[0]])

    client.close()


def test_get_data_parser_view_sends_only_the_parsed_bytes():
    value = torch.arange(12, dtype=torch.int64).view(3, 4)
    parsed = _apply_data_parser({"x": [value]}, lambda data, _args: {"x": [v[:2] for v in data["x"]]}, None)

    buffers = MsgpackEncoder().encode(parsed)
    assert parsed["x"][0].data_ptr() == value.data_ptr()
    assert buffers[1].nbytes == value[:2].nbytes < value.nbytes
    assert torch.equal(MsgpackDecoder().decode(buffers)["x"][0], value[:2])


def test_storage_unit_data_parser_validation(storage_setup):
    """Test that invalid data_parser inputs produce clear error messages."""
    _, put_get_address, storage_ip = storage_setup
    client = MockStorageClient(put_get_address, storage_ip)

    # 1. Non-callable data_parser should return a clear TypeError
    response = client.send_put(
        0,
        [0],
        {"data": [1]},
        data_parser="not_callable",
    )
    assert response.request_type == ZMQRequestType.PUT_ERROR
    assert "data_parser must be callable" in response.body["message"]

    # 2. data_parser returning non-dict should return a clear TypeError
    def bad_parser(field_data):
        return "not_a_dict"

    response = client.send_put(
        0,
        [1],
        {"data": [1]},
        data_parser=bad_parser,
    )
    assert response.request_type == ZMQRequestType.PUT_ERROR
    assert "data_parser must return a dict" in response.body["message"]

    # 3. data_parser deleting a key should return a clear ValueError
    def delete_key_parser(field_data):
        del field_data["data"]
        return field_data

    response = client.send_put(
        0,
        [2],
        {"data": [1], "extra": [2]},
        data_parser=delete_key_parser,
    )
    assert response.request_type == ZMQRequestType.PUT_ERROR
    assert "data_parser must not change dict keys" in response.body["message"]

    # 4. data_parser adding a key should return a clear ValueError
    def add_key_parser(field_data):
        field_data["new_key"] = [999]
        return field_data

    response = client.send_put(
        0,
        [3],
        {"data": [1]},
        data_parser=add_key_parser,
    )
    assert response.request_type == ZMQRequestType.PUT_ERROR
    assert "data_parser must not change dict keys" in response.body["message"]

    # 5. data_parser changing element count should return a clear ValueError
    def wrong_len_parser(field_data):
        field_data["data"] = field_data["data"][:-1]
        return field_data

    response = client.send_put(
        0,
        [4, 5],
        {"data": [1, 2]},
        data_parser=wrong_len_parser,
    )
    assert response.request_type == ZMQRequestType.PUT_ERROR
    assert "data_parser changed the number of elements" in response.body["message"]

    client.close()


def test_storage_unit_checkpoint_round_trip(storage_setup, tmp_path):
    """Save storage state to a file, load it into a fresh unit, verify data."""
    _, put_get_address, storage_ip = storage_setup
    ckpt_path = str(tmp_path / "storage_unit.pkl")
    client = MockStorageClient(put_get_address, storage_ip)

    # 1. Put some data
    global_indexes = [10, 11, 12]
    field_data = {
        "log_probs": [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]), torch.tensor([5.0, 6.0])],
        "rewards": [torch.tensor([0.1]), torch.tensor([0.2]), torch.tensor([0.3])],
    }
    response = client.send_put(0, global_indexes, field_data)
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE

    # 2. Save checkpoint
    response = client.send_save_checkpoint(0, ckpt_path)
    assert response.request_type == ZMQRequestType.SAVE_STORAGE_CHECKPOINT_RESPONSE
    assert response.body["success"] is True
    assert (tmp_path / "storage_unit.pkl").exists()

    # 3. Create a fresh storage unit and load the checkpoint into it
    fresh_actor = SimpleStorageUnit.options(max_concurrency=50, num_cpus=1).remote(
        config={"total_storage_size": 10000, "num_data_storage_units": 1}
    )
    fresh_zmq_info = ray.get(fresh_actor.get_zmq_server_info.remote())
    import time as _time

    _time.sleep(1)
    fresh_address = fresh_zmq_info.to_addr("put_get_socket")
    fresh_client = MockStorageClient(fresh_address, fresh_zmq_info.ip)

    response = fresh_client.send_load_checkpoint(0, ckpt_path)
    assert response.request_type == ZMQRequestType.LOAD_STORAGE_CHECKPOINT_RESPONSE
    assert response.body["success"] is True

    # 4. Verify data is accessible in the fresh unit
    response = fresh_client.send_get(0, global_indexes, ["log_probs", "rewards"])
    assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE
    retrieved = response.body["data"]
    torch.testing.assert_close(retrieved["log_probs"][0], torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(retrieved["log_probs"][2], torch.tensor([5.0, 6.0]))
    torch.testing.assert_close(retrieved["rewards"][1], torch.tensor([0.2]))

    fresh_client.close()
    client.close()
    ray.kill(fresh_actor)


def test_storage_unit_checkpoint_overwrites_existing_data(storage_setup, tmp_path):
    """Loading a checkpoint into a unit that already has data replaces it entirely."""
    _, put_get_address, storage_ip = storage_setup
    ckpt_path = str(tmp_path / "storage_unit_overwrite.pkl")
    client = MockStorageClient(put_get_address, storage_ip)

    # 1. Put original data and save checkpoint
    response = client.send_put(0, [20, 21], {"val": [torch.tensor([1.0]), torch.tensor([2.0])]})
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE
    response = client.send_save_checkpoint(0, ckpt_path)
    assert response.body["success"] is True

    # 2. Create a second unit, pre-populate it with different data, then load the checkpoint
    second_actor = SimpleStorageUnit.options(max_concurrency=50, num_cpus=1).remote(
        config={"total_storage_size": 10000, "num_data_storage_units": 1}
    )
    second_zmq_info = ray.get(second_actor.get_zmq_server_info.remote())
    import time as _time

    _time.sleep(1)
    second_address = second_zmq_info.to_addr("put_get_socket")
    second_client = MockStorageClient(second_address, second_zmq_info.ip)

    # 3. Write different data into the second unit before loading
    response = second_client.send_put(0, [99], {"val": [torch.tensor([999.0])]})
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE

    # 4. Load checkpoint — should overwrite
    response = second_client.send_load_checkpoint(0, ckpt_path)
    assert response.body["success"] is True

    # 5. Old data (index 99) should be gone; checkpoint data (indexes 20, 21) should be present
    response = second_client.send_get(0, [20, 21], ["val"])
    assert response.request_type == ZMQRequestType.GET_DATA_RESPONSE
    retrieved = response.body["data"]
    torch.testing.assert_close(retrieved["val"][0], torch.tensor([1.0]))
    torch.testing.assert_close(retrieved["val"][1], torch.tensor([2.0]))

    second_client.close()
    client.close()
    ray.kill(second_actor)


def test_storage_unit_checkpoint_load_missing_file(storage_setup, tmp_path):
    """Loading from a non-existent file returns success=False."""
    _, put_get_address, storage_ip = storage_setup
    client = MockStorageClient(put_get_address, storage_ip)
    missing_path = str(tmp_path / "does_not_exist.pkl")

    response = client.send_load_checkpoint(0, missing_path)
    assert response.request_type == ZMQRequestType.LOAD_STORAGE_CHECKPOINT_RESPONSE
    assert response.body["success"] is False
    assert "message" in response.body

    client.close()


@pytest.mark.parametrize("operation", ["save_checkpoint", "load_checkpoint", "dump_rows", "load_rows"])
def test_failed_storage_operation_preserves_reply_and_existing_data(storage_setup, tmp_path, operation):
    _, address, ip = storage_setup
    client = MockStorageClient(address, ip)
    try:
        value = torch.tensor([4, 5, 6])
        assert client.send_put(0, [0], {"tokens": [value]}).request_type == ZMQRequestType.PUT_DATA_RESPONSE
        path = str(tmp_path / "missing" / "data.pkl")
        requests = {
            "save_checkpoint": (
                ZMQRequestType.SAVE_STORAGE_CHECKPOINT,
                {"path": path},
                ZMQRequestType.SAVE_STORAGE_CHECKPOINT_RESPONSE,
            ),
            "load_checkpoint": (
                ZMQRequestType.LOAD_STORAGE_CHECKPOINT,
                {"path": path},
                ZMQRequestType.LOAD_STORAGE_CHECKPOINT_RESPONSE,
            ),
            "dump_rows": (
                ZMQRequestType.DUMP_ROWS,
                {"path": path, "fields_by_index": {0: ["tokens"]}},
                ZMQRequestType.DUMP_ROWS_RESPONSE,
            ),
            "load_rows": (
                ZMQRequestType.LOAD_ROWS,
                {"shards": [{"path": path, "records": []}]},
                ZMQRequestType.LOAD_ROWS_RESPONSE,
            ),
        }
        request_type, body, expected_type = requests[operation]
        request = ZMQMessage.create(request_type=request_type, sender_id="manager", body=body)
        client.socket.send_multipart(request.serialize())
        reply = ZMQMessage.deserialize(client.socket.recv_multipart(copy=False))
        assert reply.request_type == expected_type
        assert reply.body["success"] is False
        assert path in reply.body["message"]
        restored = client.send_get(0, [0], ["tokens"])
        assert restored.request_type == ZMQRequestType.GET_DATA_RESPONSE
        torch.testing.assert_close(restored.body["data"]["tokens"][0], value)
    finally:
        client.close()


def test_foreign_payload_dropped_and_unit_stays_usable(storage_setup):
    """A non-TransferQueue peer (e.g. a TLS probe) must not stop the unit worker."""
    _, put_get_address, storage_ip = storage_setup

    foreign = MockStorageClient(put_get_address, storage_ip, identity=b"foreign_probe")
    foreign.socket.setsockopt(zmq.RCVTIMEO, 1000)
    # A TLS ClientHello record header: what a port scanner sends to an unknown TCP port.
    foreign.socket.send(b"\x16\x03\x01\x02\x00")
    # Dropped at the identity filter before decoding, so it draws no reply at all.
    with pytest.raises(zmq.Again):
        foreign.socket.recv_multipart()
    foreign.close()

    client = MockStorageClient(put_get_address, storage_ip)
    response = client.send_put(0, [0], {"val": [torch.tensor([1.0])]})
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE
    client.close()


def test_undecodable_request_answered_and_worker_survives(storage_setup):
    """An allowed identity passes the identity filter, so the worker itself must survive bad frames."""
    _, put_get_address, storage_ip = storage_setup

    client = MockStorageClient(put_get_address, storage_ip)
    client.socket.send_multipart([b"\x16\x03\x01\x02\x00"])
    response = ZMQMessage.deserialize(client.socket.recv_multipart(copy=False))
    assert response.request_type == ZMQRequestType.PUT_GET_ERROR

    response = client.send_put(0, [0], {"val": [torch.tensor([1.0])]})
    assert response.request_type == ZMQRequestType.PUT_DATA_RESPONSE
    client.close()


@pytest.mark.parametrize("failure_mode", ["before_send", "bad_frame_buffer", "mid_recv_multipart"])
def test_pre_send_worker_error_preserves_already_queued_concurrent_requests(failure_mode):
    """A request failing before any SNDMORE frame enters ROUTER keeps queued sibling requests intact."""
    unit = SimpleStorageUnit.__ray_metadata__.modified_class({})
    process_request = unit._process_one_worker_request
    initial_router = unit.put_get_socket
    first_failed = False
    first_arrived = threading.Event()
    second_sent = threading.Event()

    def fail_first_before_sndmore(router_socket, monitor):
        nonlocal first_failed
        if not first_failed:
            first_failed = True
            first_arrived.set()
            assert second_sent.wait(timeout=2.0), "client_b did not send in time"
            if failure_mode == "mid_recv_multipart":
                # Pop identity + header so remaining payload frames stay queued with RCVMORE=1.
                router_socket.recv(copy=False)
                router_socket.recv(copy=False)
                assert router_socket.getsockopt(zmq.RCVMORE)
                raise MemoryError("simulated mid-recv_multipart OOM")
            frames = router_socket.recv_multipart(copy=False)
            assert router_socket.poll(2000, zmq.POLLIN), "second request did not queue on ROUTER in time"
            if failure_mode == "bad_frame_buffer":
                # Non-buffer object fails inside _send_multipart_reply's pre-send preparation.
                return unit._send_multipart_reply(router_socket, frames[0], [object()])
            raise RuntimeError("boom before reply send")
        return process_request(router_socket, monitor)

    unit._process_one_worker_request = fail_first_before_sndmore
    address, ip = unit.zmq_server_info.to_addr("put_get_socket"), unit.zmq_server_info.ip
    client_a, client_b = MockStorageClient(address, ip), MockStorageClient(address, ip)
    client_a.socket.setsockopt(zmq.RCVTIMEO, 500)
    client_b.socket.setsockopt(zmq.RCVTIMEO, 2000)
    try:
        # Prefix tensor bytes with an allowed identity prefix so un-drained RCVMORE frames would pass
        # the identity filter and misparse if _worker_loop failed to drain them on error recovery.
        spoof_like_tensor = torch.frombuffer(bytearray(b"TQ_STORAGE_spoof"), dtype=torch.uint8)
        msg_a = ZMQMessage.create(
            request_type=ZMQRequestType.PUT_DATA,
            sender_id="mock_client_a",
            body={"global_indexes": [0, 2], "data": {"val": [spoof_like_tensor, torch.tensor([1.0])]}},
        )
        msg_b = ZMQMessage.create(
            request_type=ZMQRequestType.PUT_DATA,
            sender_id="mock_client_b",
            body={"global_indexes": [1], "data": {"val": [torch.tensor([2.0])]}},
        )
        client_a.socket.send_multipart(msg_a.serialize())
        assert first_arrived.wait(timeout=2.0), "client_a request did not reach ROUTER in time"
        client_b.socket.send_multipart(msg_b.serialize())
        second_sent.set()

        reply_b = ZMQMessage.deserialize(client_b.socket.recv_multipart(copy=False))
        assert reply_b.request_type == ZMQRequestType.PUT_DATA_RESPONSE
        torch.testing.assert_close(unit.storage_data.get_data(["val"], [1])["val"][0], torch.tensor([2.0]))
        assert unit.put_get_socket is initial_router
        with pytest.raises(zmq.Again):
            client_a.socket.recv_multipart(copy=False)
    finally:
        client_a.close()
        client_b.close()
        unit.shutdown()
