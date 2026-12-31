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
import time
import weakref
from threading import Thread
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
import torch
import zmq
from tensordict import NonTensorStack, TensorDict

from transfer_queue import TransferQueueClient, interface
from transfer_queue.client import AsyncTransferQueueClient
from transfer_queue.controller import TransferQueueController
from transfer_queue.metadata import BatchMeta, extract_field_schema
from transfer_queue.utils.enum_utils import Role
from transfer_queue.utils.zmq_utils import (
    ZMQMessage,
    ZMQRequestType,
    ZMQServerInfo,
)

TEST_DATA = TensorDict(
    {
        "log_probs": [torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0, 5.0, 6.0]), torch.tensor([7.0, 8.0, 9.0])],
        "variable_length_sequences": torch.nested.as_nested_tensor(
            [
                torch.tensor([-0.5, -1.2, -0.8]),
                torch.tensor([-0.3, -1.5, -2.1, -0.9]),
                torch.tensor([-1.1, -0.7]),
            ],
            layout=torch.jagged,
        ),
        "prompt_text": ["Hello world!", "This is a longer sentence for testing", "Test case"],
    },
    batch_size=[3],
)


# Mock Controller for Client Unit Testing
class MockController:
    def __init__(self, controller_id="controller_0"):
        self.controller_id = controller_id
        self.context = zmq.Context()

        # Socket for data requests
        self.request_socket = self.context.socket(zmq.ROUTER)
        self.request_port = self._bind_to_random_port(self.request_socket)

        self.zmq_server_info = ZMQServerInfo(
            role=Role.CONTROLLER,
            id=controller_id,
            ip="127.0.0.1",
            ports={
                "request_handle_socket": self.request_port,
            },
        )

        self.running = True
        self.caller_identities: set[bytes] = set()
        self.request_thread = Thread(target=self._handle_requests, daemon=True)
        self.request_thread.start()

    def _bind_to_random_port(self, socket):
        port = socket.bind_to_random_port("tcp://127.0.0.1")
        return port

    def _handle_requests(self):
        poller = zmq.Poller()
        poller.register(self.request_socket, zmq.POLLIN)

        while self.running:
            try:
                socks = dict(poller.poll(100))  # 100ms timeout
                if self.request_socket in socks:
                    messages = self.request_socket.recv_multipart(copy=False)
                    identity = messages.pop(0)
                    # Each pooled socket dials with its own identity, so this records how
                    # many distinct connections the client opened.
                    self.caller_identities.add(bytes(identity))
                    serialized_msg = messages
                    request_msg = ZMQMessage.deserialize(serialized_msg)

                    # Determine response based on request type
                    if request_msg.request_type == ZMQRequestType.GET_META:
                        response_body = self._mock_batch_meta(request_msg.body)
                        response_type = ZMQRequestType.GET_META_RESPONSE
                    elif request_msg.request_type == ZMQRequestType.MARK_CLEARING:
                        response_body = {
                            "metadata": [self._mock_batch_meta(request_msg.body)["metadata"]],
                            "clear_id": 1,
                        }
                        response_type = ZMQRequestType.MARK_CLEARING_RESPONSE
                    elif request_msg.request_type == ZMQRequestType.FINISH_CLEAR:
                        response_body = {"cleared_samples": 1}
                        response_type = ZMQRequestType.FINISH_CLEAR_RESPONSE
                    elif request_msg.request_type == ZMQRequestType.GET_PARTITION_META:
                        # Mock partition metadata response
                        response_body = self._mock_batch_meta(request_msg.body)
                        response_type = ZMQRequestType.GET_PARTITION_META_RESPONSE
                    elif request_msg.request_type == ZMQRequestType.GET_CONSUMPTION:
                        # Mock consumption status check - all consumed
                        response_body = {
                            "partition_id": request_msg.body.get("partition_id"),
                            "global_index": [0, 1, 2],
                            "consumption_status": bytes([1, 1, 1]),
                        }
                        response_type = ZMQRequestType.CONSUMPTION_RESPONSE
                    elif request_msg.request_type == ZMQRequestType.GET_PRODUCTION:
                        # Mock production status check - all produced
                        num_fields = len(set(request_msg.body.get("data_fields", [])))
                        response_body = {
                            "partition_id": request_msg.body.get("partition_id"),
                            "global_index": [0, 1, 2],
                            "production_status": bytes([1] * (3 * num_fields)),
                        }
                        response_type = ZMQRequestType.PRODUCTION_RESPONSE
                    elif request_msg.request_type == ZMQRequestType.GET_LIST_PARTITIONS:
                        # Mock partition list
                        response_body = {
                            "partition_ids": ["partition_0", "partition_1", "test_partition"],
                        }
                        response_type = ZMQRequestType.LIST_PARTITIONS_RESPONSE
                    elif request_msg.request_type == ZMQRequestType.SET_CUSTOM_META:
                        response_body = {"message": "success"}
                        response_type = ZMQRequestType.SET_CUSTOM_META_RESPONSE
                    elif request_msg.request_type == ZMQRequestType.RESET_CONSUMPTION:
                        # Mock reset consumption - always succeed
                        response_body = {
                            "success": True,
                            "message": "Consumption reset successfully",
                        }
                        response_type = ZMQRequestType.RESET_CONSUMPTION_RESPONSE
                    elif request_msg.request_type == ZMQRequestType.KV_RETRIEVE_META:
                        response_body = self._mock_kv_retrieve_meta(request_msg.body)
                        response_type = ZMQRequestType.KV_RETRIEVE_META_RESPONSE
                    elif request_msg.request_type == ZMQRequestType.KV_RETRIEVE_KEYS:
                        response_body = self._mock_kv_retrieve_keys(request_msg.body)
                        response_type = ZMQRequestType.KV_RETRIEVE_KEYS_RESPONSE
                    elif request_msg.request_type == ZMQRequestType.KV_LIST:
                        response_body = self._mock_kv_list(request_msg.body)
                        response_type = ZMQRequestType.KV_LIST_RESPONSE
                    else:
                        response_body = {"error": f"Unknown request type: {request_msg.request_type}"}
                        response_type = ZMQRequestType.REQUEST_ERROR

                    # Send response
                    response_msg = ZMQMessage.create(
                        request_type=response_type,
                        sender_id=self.controller_id,
                        receiver_id=request_msg.sender_id,
                        body=response_body,
                    )
                    self.request_socket.send_multipart([identity, *response_msg.serialize()])
            except zmq.Again:
                continue
            except Exception as e:
                print(f"MockController ERROR: {e}")
                raise

    def _mock_batch_meta(self, request_body):
        batch_size = request_body.get("batch_size", 1)
        data_fields = request_body.get("data_fields", [])

        # Build columnar field_schema
        field_schema = {
            field_name: {"dtype": None, "shape": None, "is_nested": False, "is_non_tensor": False}
            for field_name in data_fields
        }

        metadata = BatchMeta(
            global_indexes=list(range(batch_size)),
            partition_ids=["0"] * batch_size,
            field_schema=field_schema,
        )

        return {"metadata": metadata}

    def _mock_kv_retrieve_meta(self, request_body):
        """Mock KV retrieve keys response."""
        keys = request_body.get("keys", [])
        create = request_body.get("create", False)
        partition_id = request_body.get("partition_id", "")

        if not hasattr(self, "_kv_partition_keys"):
            self._kv_partition_keys = {}

        start_index = self._get_next_kv_index(partition_id)
        global_indexes = list(range(start_index, start_index + len(keys)))

        # Build columnar BatchMeta for KV interface
        field_schema = {
            "data": {"dtype": "torch.float32", "shape": [1, 10], "is_nested": False, "is_non_tensor": False}
        }
        import numpy as np

        production_status = np.ones(len(global_indexes), dtype=np.int8)
        metadata = BatchMeta(
            global_indexes=global_indexes,
            partition_ids=[partition_id] * len(global_indexes),
            field_schema=field_schema,
            production_status=production_status,
        )

        if create:
            if partition_id not in self._kv_partition_keys:
                self._kv_partition_keys[partition_id] = []
            self._kv_partition_keys[partition_id].extend(keys)

        if global_indexes:
            self._update_kv_index(partition_id, global_indexes[-1] + 1)

        return {"metadata": metadata}

    def _mock_kv_list(self, request_body):
        """Mock KV list response."""
        partition_id = request_body.get("partition_id", None)

        # Initialize key tracking if not exists
        if not hasattr(self, "_kv_partition_keys"):
            self._kv_partition_keys = {}

        # Return cached keys for this partition
        keys = self._kv_partition_keys.get(partition_id, [])

        return {"partition_info": {partition_id: {k: {} for k in keys}}, "message": "success"}

    def _mock_kv_retrieve_keys(self, request_body):
        """Mock KV retrieve indexes response."""
        global_indexes = request_body.get("global_indexes", [])
        partition_id = request_body.get("partition_id", "")

        # Initialize key tracking if not exists
        if not hasattr(self, "_kv_partition_keys"):
            self._kv_partition_keys = {}

        # Initialize index to key mapping if not exists
        if not hasattr(self, "_kv_index_to_key"):
            self._kv_index_to_key = {}

        # Get keys for this partition
        partition_keys = self._kv_partition_keys.get(partition_id, [])

        # Build reverse mapping from index to key if needed
        if not hasattr(self, "_kv_partition_index_map"):
            self._kv_partition_index_map = {}

        if partition_id not in self._kv_partition_index_map:
            # Build the mapping from stored keys
            start_idx = self._get_next_kv_index(partition_id) - len(partition_keys)
            self._kv_partition_index_map[partition_id] = {}
            for i, key in enumerate(partition_keys):
                self._kv_partition_index_map[partition_id][start_idx + i] = key

        index_map = self._kv_partition_index_map.get(partition_id, {})

        # Retrieve keys for the given global_indexes
        keys = []
        for idx in global_indexes:
            keys.append(index_map.get(idx, None))

        return {"keys": keys}

    def _get_next_kv_index(self, partition_id):
        """Get next available index for KV keys in partition."""
        if not hasattr(self, "_kv_index_map"):
            self._kv_index_map = {}
        if partition_id not in self._kv_index_map:
            self._kv_index_map[partition_id] = 0
            # Also initialize key tracking
            if not hasattr(self, "_kv_partition_keys"):
                self._kv_partition_keys = {}
            self._kv_partition_keys[partition_id] = []
        return self._kv_index_map[partition_id]

    def _update_kv_index(self, partition_id, next_index):
        """Update next available index for KV keys."""
        if not hasattr(self, "_kv_index_map"):
            self._kv_index_map = {}
        self._kv_index_map[partition_id] = next_index

    def stop(self):
        self.running = False
        time.sleep(0.2)  # Give thread time to stop
        self.request_socket.close()
        self.context.term()


# Mock Storage for Client Unit Testing
class MockStorage:
    def __init__(self, storage_id="storage_0"):
        self.storage_id = storage_id
        self.context = zmq.Context()

        # Socket for data operations
        self.data_socket = self.context.socket(zmq.ROUTER)
        self.data_port = self._bind_to_random_port(self.data_socket)

        self.zmq_server_info = ZMQServerInfo(
            role=Role.STORAGE,
            id=storage_id,
            ip="127.0.0.1",
            ports={
                "put_get_socket": self.data_port,
            },
        )

        self.running = True
        self.data_thread = Thread(target=self._handle_data_requests, daemon=True)
        self.data_thread.start()

    def _bind_to_random_port(self, socket):
        port = socket.bind_to_random_port("tcp://127.0.0.1")
        return port

    def _handle_data_requests(self):
        poller = zmq.Poller()
        poller.register(self.data_socket, zmq.POLLIN)

        while self.running:
            try:
                socks = dict(poller.poll(100))  # 100ms timeout
                if self.data_socket in socks:
                    messages = self.data_socket.recv_multipart(copy=False)
                    identity = messages.pop(0)
                    serialized_msg = messages
                    msg = ZMQMessage.deserialize(serialized_msg)

                    # Handle different request types
                    if msg.request_type == ZMQRequestType.PUT_DATA:
                        response_body = {"message": "Data stored successfully"}
                        response_type = ZMQRequestType.PUT_DATA_RESPONSE
                    elif msg.request_type == ZMQRequestType.GET_DATA:
                        response_body = self._handle_get_data(msg.body)
                        response_type = ZMQRequestType.GET_DATA_RESPONSE
                    elif msg.request_type == ZMQRequestType.CLEAR_DATA:
                        response_body = {"message": "Data cleared successfully"}
                        response_type = ZMQRequestType.CLEAR_DATA_RESPONSE

                    # Send response
                    response_msg = ZMQMessage.create(
                        request_type=response_type,
                        sender_id=self.storage_id,
                        receiver_id=msg.sender_id,
                        body=response_body,
                    )
                    self.data_socket.send_multipart([identity, *response_msg.serialize()])
            except zmq.Again:
                continue
            except Exception as e:
                if self.running:
                    print(f"MockStorage running exception: {e}")
                else:
                    print(f"MockStorage ERROR: {e}")
                    raise

    def _handle_get_data(self, request_body):
        """Handle GET_DATA request by retrieving stored data"""
        global_indexes = request_body.get("global_indexes", [])
        fields = request_body.get("fields", [])

        result: dict[str, list] = {}
        for field in fields:
            gathered_items = [TEST_DATA[field][i] for i in global_indexes]

            if gathered_items:
                all_tensors = all(isinstance(x, torch.Tensor) for x in gathered_items)
                if all_tensors:
                    result[field] = torch.nested.as_nested_tensor(gathered_items, layout=torch.jagged)
                else:
                    result[field] = NonTensorStack(*gathered_items)

        return {"data": TensorDict(result)}

    def stop(self):
        self.running = False
        time.sleep(0.2)  # Give thread time to stop
        self.data_socket.close()
        self.context.term()


# Test Fixtures
@pytest.fixture
def mock_controller():
    controller = MockController()
    yield controller
    controller.stop()


@pytest.fixture
def mock_storage():
    storage = MockStorage()
    yield storage
    storage.stop()


@pytest.fixture
def client_setup(mock_controller, mock_storage):
    # Create client with mock controller and storage
    client_id = "client_0"

    client = TransferQueueClient(
        client_id=client_id,
        controller_info=mock_controller.zmq_server_info,
    )

    # Mock the storage manager to avoid handshake issues but mock all data operations
    with patch(
        "transfer_queue.storage.managers.simple_storage_manager.AsyncSimpleStorageManager._connect_to_controller"
    ):
        config = {
            "controller_info": mock_controller.zmq_server_info,
            "zmq_info": {mock_storage.storage_id: mock_storage.zmq_server_info},
        }
        client.initialize_storage_manager(manager_type="SimpleStorage", config=config)

        # Mock all storage manager methods to avoid real ZMQ operations
        async def mock_put_data(data, metadata, data_parser=None):
            return extract_field_schema(data)

        async def mock_get_data(metadata):
            # Return the test data when requested
            return TEST_DATA

        async def mock_clear_data(metadata):
            pass  # Just pretend to clear the data

        client.storage_manager.put_data = mock_put_data
        client.storage_manager.get_data = mock_get_data
        client.storage_manager.clear_data = mock_clear_data

    try:
        yield client, mock_controller, mock_storage
    finally:
        client.close()


# Test basic functionality
def test_client_initialization(client_setup):
    """Test client initialization and connection setup"""
    client, mock_controller, mock_storage = client_setup

    assert client.client_id is not None
    assert client._controller is not None
    assert client._controller.id == mock_controller.controller_id


def test_put_and_get_data(client_setup):
    """Test basic put and get operations"""
    client, _, _ = client_setup

    seq = TEST_DATA["variable_length_sequences"]
    with patch.object(seq, "unbind", wraps=seq.unbind) as unbind:
        written = client.put(data=TEST_DATA, partition_id="0")
        unbind.assert_called_once()
    assert written.field_schema["variable_length_sequences"]["per_sample_shapes"] == [(3,), (4,), (2,)]

    # Get metadata for retrieving data
    metadata = client.get_meta(
        data_fields=["log_probs", "variable_length_sequences", "prompt_text"], batch_size=2, partition_id="0"
    )

    # Test get operation
    result = client.get_data(metadata)

    # Verify result structure
    assert "log_probs" in result
    assert "variable_length_sequences" in result
    assert "prompt_text" in result

    torch.testing.assert_close(result["log_probs"][0], torch.tensor([1.0, 2.0, 3.0]))
    torch.testing.assert_close(result["log_probs"][1], torch.tensor([4.0, 5.0, 6.0]))
    torch.testing.assert_close(result["variable_length_sequences"][0], torch.tensor([-0.5, -1.2, -0.8]))
    torch.testing.assert_close(result["variable_length_sequences"][1], torch.tensor([-0.3, -1.5, -2.1, -0.9]))
    assert result["prompt_text"][0] == "Hello world!"
    assert result["prompt_text"][1] == "This is a longer sentence for testing"


def test_get_meta(client_setup):
    """Test metadata retrieval"""
    client, _, _ = client_setup

    # Test get_meta operation
    metadata = client.get_meta(data_fields=["tokens", "labels"], batch_size=10, partition_id="0")

    # Verify metadata structure
    assert hasattr(metadata, "global_indexes")
    assert hasattr(metadata, "field_names")
    assert hasattr(metadata, "size")
    assert len(metadata.global_indexes) == 10


# Test error handling
def test_put_without_required_params(client_setup):
    """Test put operation without required parameters"""
    client, _, _ = client_setup

    # Create test data
    test_data = TensorDict({"tokens": torch.randint(0, 100, (5, 128))}, batch_size=5)

    # Test put without partition id (should fail)
    with pytest.raises(ValueError):
        client.put(data=test_data)


# Test new status checking methods
def test_check_consumption_status(client_setup):
    """Test consumption status checking"""
    client, _, _ = client_setup

    # Test synchronous check_consumption_status
    is_consumed = client.check_consumption_status(task_name="generate_sequences", partition_id="train_0")
    assert is_consumed is True


def test_check_production_status(client_setup):
    """Test production status checking"""
    client, _, _ = client_setup

    # Test synchronous check_production_status
    is_produced = client.check_production_status(data_fields=["prompt_ids", "attention_mask"], partition_id="train_0")
    assert is_produced is True


def test_get_consumption_status(client_setup):
    """Test get_consumption_status - returns global_index and consumption_status tensors"""
    client, _, _ = client_setup

    # Test synchronous get_consumption_status
    global_index, consumption_status = client.get_consumption_status(
        task_name="generate_sequences", partition_id="train_0"
    )

    # Verify return types
    assert global_index is not None
    assert consumption_status is not None

    # Verify global_index contains expected values
    assert torch.equal(global_index, torch.tensor([0, 1, 2], dtype=torch.long))

    # Verify consumption_status (mock returns all consumed)
    expected_status = torch.tensor([1, 1, 1], dtype=torch.int8)
    assert torch.equal(consumption_status, expected_status)

    print("✓ get_consumption_status returns correct global_index and consumption_status")


def test_get_production_status(client_setup):
    """Test get_production_status - returns global_index and production_status tensors"""
    client, _, _ = client_setup

    # Test synchronous get_production_status
    global_index, production_status = client.get_production_status(
        data_fields=["prompt_ids", "attention_mask"], partition_id="train_0"
    )

    # Verify return types
    assert global_index is not None
    assert production_status is not None

    # Verify global_index contains expected values
    assert torch.equal(global_index, torch.tensor([0, 1, 2], dtype=torch.long))

    # Verify production_status shape (3 samples x 2 fields)
    expected_status = torch.ones((3, 2), dtype=torch.int8)
    assert torch.equal(production_status, expected_status)

    print("✓ get_production_status returns correct global_index and production_status")


def test_get_partition_list(client_setup):
    """Test partition list retrieval"""
    client, _, _ = client_setup

    # Test synchronous get_partition_list
    partition_list = client.get_partition_list()
    assert isinstance(partition_list, list)
    assert len(partition_list) > 0
    assert "partition_0" in partition_list
    assert "partition_1" in partition_list
    assert "test_partition" in partition_list


def test_reset_consumption(client_setup):
    """Test synchronous reset_consumption - resets consumption status for a partition"""
    client, _, _ = client_setup

    # Test synchronous reset_consumption with task_name
    success = client.reset_consumption(partition_id="train_0", task_name="generate_sequences")
    assert success is True

    print("✓ reset_consumption with task_name returns True")


def test_reset_consumption_all_tasks(client_setup):
    """Test synchronous reset_consumption without task_name (resets all tasks)"""
    client, _, _ = client_setup

    # Test synchronous reset_consumption without task_name (reset all tasks)
    success = client.reset_consumption(partition_id="train_0")
    assert success is True

    print("✓ reset_consumption without task_name (all tasks) returns True")


@pytest.mark.asyncio
async def test_async_reset_consumption(client_setup):
    """Test async reset_consumption - resets consumption status for a partition"""
    client, _, _ = client_setup

    # Test async_reset_consumption with task_name
    success = await client.async_reset_consumption(partition_id="train_0", task_name="generate_sequences")
    assert success is True

    print("✓ async_reset_consumption with task_name returns True")


@pytest.mark.asyncio
async def test_async_reset_consumption_all_tasks(client_setup):
    """Test async reset_consumption without task_name (resets all tasks)"""
    client, _, _ = client_setup

    # Test async_reset_consumption without task_name (reset all tasks)
    success = await client.async_reset_consumption(partition_id="train_0")
    assert success is True

    print("✓ async_reset_consumption without task_name (all tasks) returns True")


@pytest.mark.asyncio
async def test_async_check_consumption_status(client_setup):
    """Test async consumption status checking"""
    client, _, _ = client_setup

    # Test async_check_consumption_status
    is_consumed = await client.async_check_consumption_status(task_name="generate_sequences", partition_id="train_0")
    assert is_consumed is True


@pytest.mark.asyncio
async def test_async_check_production_status(client_setup):
    """Test async production status checking"""
    client, _, _ = client_setup

    # Test async_check_production_status
    is_produced = await client.async_check_production_status(
        data_fields=["prompt_ids", "attention_mask"], partition_id="train_0"
    )
    assert is_produced is True


@pytest.mark.asyncio
async def test_async_get_consumption_status(client_setup):
    """Test async get_consumption_status - returns global_index and consumption_status tensors"""
    client, _, _ = client_setup

    # Test async_get_consumption_status
    global_index, consumption_status = await client.async_get_consumption_status(
        task_name="generate_sequences", partition_id="train_0"
    )

    # Verify return types
    assert global_index is not None
    assert consumption_status is not None

    # Verify global_index contains expected values
    assert torch.equal(global_index, torch.tensor([0, 1, 2], dtype=torch.long))

    # Verify consumption_status (mock returns all consumed)
    expected_status = torch.tensor([1, 1, 1], dtype=torch.int8)
    assert torch.equal(consumption_status, expected_status)

    print("✓ async_get_consumption_status returns correct global_index and consumption_status")


@pytest.mark.asyncio
async def test_async_get_production_status(client_setup):
    """Test async get_production_status - returns global_index and production_status tensors"""
    client, _, _ = client_setup

    # Test async_get_production_status
    global_index, production_status = await client.async_get_production_status(
        data_fields=["prompt_ids", "attention_mask"], partition_id="train_0"
    )

    # Verify return types
    assert global_index is not None
    assert production_status is not None

    # Verify global_index contains expected values
    assert torch.equal(global_index, torch.tensor([0, 1, 2], dtype=torch.long))

    # Verify production_status shape (3 samples x 2 fields)
    expected_status = torch.ones((3, 2), dtype=torch.int8)
    assert torch.equal(production_status, expected_status)

    print("✓ async_get_production_status returns correct global_index and production_status")


@pytest.mark.asyncio
async def test_async_get_partition_list(client_setup):
    """Test async partition list retrieval"""
    client, _, _ = client_setup

    # Test async_get_partition_list
    partition_list = await client.async_get_partition_list()
    assert isinstance(partition_list, list)
    assert len(partition_list) > 0
    assert "partition_0" in partition_list
    assert "partition_1" in partition_list
    assert "test_partition" in partition_list


# Test clear methods
@pytest.mark.asyncio
async def test_async_clear_samples_with_empty_metadata(client_setup):
    """Test async_clear_samples with empty BatchMeta"""
    client, _, _ = client_setup

    # Create empty BatchMeta
    metadata = BatchMeta(global_indexes=[], partition_ids=[], field_schema={})

    # The clear operation should complete without raising an exception
    # because the mock storage manager is configured to handle this
    await client.async_clear_samples(metadata=metadata)

    # If no exception is raised, the test passes
    assert True


@pytest.mark.asyncio
async def test_sync_methods_work_in_async_event_loop(client_setup):
    """Test all synchronous methods can be called from within an asyncio event loop.

    This test verifies that the sync methods can be called directly from an async
    function without causing "asyncio.run() cannot be called from a running loop" errors.
    """
    client, _, _ = client_setup

    test_data = TensorDict({"tokens": torch.randint(0, 100, (3, 64))}, batch_size=3)

    # Test sync put
    metadata = client.put(data=test_data, partition_id="0")
    assert metadata is not None

    # Test sync get_meta - use fields that mock returns
    metadata = client.get_meta(
        data_fields=["log_probs", "variable_length_sequences", "prompt_text"], batch_size=2, partition_id="0"
    )
    assert metadata is not None
    assert len(metadata.global_indexes) == 2

    # Test sync get_data - verify we get the expected fields from mock
    result = client.get_data(metadata)
    assert result is not None
    assert "log_probs" in result
    assert "prompt_text" in result

    # Test sync check_consumption_status
    is_consumed = client.check_consumption_status(task_name="generate_sequences", partition_id="train_0")
    assert isinstance(is_consumed, bool)

    # Test sync get_consumption_status
    global_index, consumption_status = client.get_consumption_status(
        task_name="generate_sequences", partition_id="train_0"
    )
    assert global_index is not None
    assert consumption_status is not None

    # Test sync check_production_status
    is_produced = client.check_production_status(data_fields=["log_probs", "prompt_text"], partition_id="train_0")
    assert isinstance(is_produced, bool)

    # Test sync get_production_status
    global_index, production_status = client.get_production_status(
        data_fields=["log_probs", "prompt_text"], partition_id="train_0"
    )
    assert global_index is not None
    assert production_status is not None

    # Test sync get_partition_list
    partition_list = client.get_partition_list()
    assert isinstance(partition_list, list)
    assert len(partition_list) > 0

    # Test sync clear_partition
    client.clear_partition(partition_id="test_partition")

    # Test sync clear_samples
    metadata = client.get_meta(data_fields=["log_probs", "prompt_text"], batch_size=2, partition_id="0")
    client.clear_samples(metadata=metadata)

    print("✓ All sync methods work correctly when called from within asyncio event loop")


@pytest.mark.asyncio
async def test_sync_and_async_methods_mixed_usage(client_setup):
    """Test mixing sync and async method calls within the same async context.

    This test verifies that async methods and sync methods can be used interchangeably
    without conflicts when called from an async function.
    """
    client, _, _ = client_setup

    test_data = TensorDict({"tokens": torch.randint(0, 100, (2, 32))}, batch_size=2)

    # Call sync method first
    sync_put_result = client.put(data=test_data, partition_id="0")
    assert sync_put_result is not None

    # Call async method
    async_metadata = await client.async_get_meta(data_fields=["tokens"], batch_size=2, partition_id="0")
    assert async_metadata is not None

    # Call sync method again
    sync_get_meta_result = client.get_meta(data_fields=["tokens"], batch_size=2, partition_id="0")
    assert sync_get_meta_result is not None

    # Call async method
    async_data = await client.async_get_data(sync_get_meta_result)
    assert async_data is not None

    print("✓ Mixed async and sync method calls work correctly")


# =====================================================
# KV Interface Tests
# =====================================================


@pytest.fixture(params=["python", "rust"])
def clear_client(request, monkeypatch):
    """Run the real control and storage RPCs in process with one reusable index pool."""
    from transfer_queue import controller, rust_controller
    from transfer_queue.storage import simple_storage

    actor = controller.TransferQueueController
    if request.param == "rust":
        pytest.importorskip("transfer_queue._controller_engine")
        actor = rust_controller.RustControllerActor
    monkeypatch.setenv("TQ_PRE_ALLOC_SAMPLE_NUM", "1")
    for module in (controller, rust_controller, simple_storage):
        monkeypatch.setattr(module, "get_node_ip_address", lambda: "127.0.0.1")

    ctrl = actor.__ray_metadata__.modified_class()
    unit = simple_storage.SimpleStorageUnit.__ray_metadata__.modified_class(
        {"affinity": {"enabled": False}, "num_data_storage_units": 1}
    )
    client = AsyncTransferQueueClient("TQ_CLIENT_clear", ctrl.get_zmq_server_info(), zmq_io_threads=1)
    try:
        client.initialize_storage_manager(
            "SimpleStorage",
            {"zmq_info": {unit.storage_unit_id: unit.get_zmq_server_info()}, "num_data_storage_units": 1},
        )
        yield client
    finally:
        client.close()
        unit.shutdown()
        ctrl.shutdown()


@pytest.mark.asyncio
async def test_clear_unlinked_public_releases_batch_before_return(clear_client, monkeypatch):
    """The shielded task should return only keys, without holding the batch for another loop turn."""
    client = clear_client
    await client.async_kv_retrieve_meta("old", interface.PUBLIC_PARTITION, create=True)
    clear_data = client.storage_manager.clear_data
    status_ref = None

    async def observe(metadata):
        nonlocal status_ref
        status_ref = weakref.ref(metadata.production_status)
        await clear_data(metadata)

    monkeypatch.setattr(client.storage_manager, "clear_data", observe)
    assert await client.async_clear_unlinked_public(["old"]) == ["old"]
    assert status_ref is not None and status_ref() is None
    assert await client.async_clear_unlinked_public(["old"]) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("slow", ["keys", "fields", "samples", "partition", "unlinked_public"])
async def test_clear_holds_indexes_until_all_storage_calls_finish(clear_client, slow):
    """A delayed delete in one partition must never erase a different partition's new payload."""
    client = clear_client
    part = interface.PUBLIC_PARTITION if slow == "unlinked_public" else "train"

    async def put(key, partition, value):
        meta = await client.async_kv_retrieve_meta(key, partition, create=True)
        return await client.async_put(TensorDict({"x": torch.tensor([[value]])}, batch_size=1), metadata=meta)

    old = await put("old", part, 11)
    entered, resume = asyncio.Event(), asyncio.Event()
    clear_data = client.storage_manager.clear_data

    async def delay_first(metadata, fields=None):
        if not entered.is_set():
            entered.set()
            await resume.wait()
        await clear_data(metadata, fields=fields)

    client.storage_manager.clear_data = delay_first
    if slow == "fields":
        operation = client.async_kv_clear_fields(["old", "old"], part, ["x"])
    elif slow == "samples":
        operation = client.async_clear_samples(old)
    elif slow == "partition":
        operation = client.async_clear_partition(part)
    elif slow == "unlinked_public":
        operation = client.async_clear_unlinked_public(["old"])
    else:
        operation = client.async_kv_clear_keys("old", part)
    task = asyncio.create_task(operation)
    try:
        await asyncio.wait_for(entered.wait(), 5)
        if slow in ("fields", "samples"):
            await client.async_clear_partition(part)
        else:
            await client.async_kv_clear_keys("old", part)
        new = await put("new", "other", 22)
        assert new.global_indexes != old.global_indexes
    finally:
        resume.set()
        await task

    assert (await client.async_get_data(new))["x"].unbind()[0].item() == 22
    reused = await put("reused", "other", 33)
    assert reused.global_indexes == old.global_indexes


@pytest.mark.asyncio
@pytest.mark.parametrize("first_to_finish", [0, 1])
async def test_late_clear_preserves_recreated_partition(clear_client, first_to_finish):
    """After recreation, the late ID can be less than or equal to the last issued ID."""
    client = clear_client
    old = await client.async_kv_retrieve_meta("old", "train", create=True)
    pending = []
    for _ in range(2):
        marked = await client._request_controller(
            ZMQRequestType.MARK_CLEARING, ZMQRequestType.MARK_CLEARING_RESPONSE, {"partition_id": "train"}
        )
        await client.storage_manager.clear_data(marked.body["metadata"][0])
        pending.append(marked.body["clear_id"])

    async def finish(clear_id):
        reply = await client._request_controller(
            ZMQRequestType.FINISH_CLEAR, ZMQRequestType.FINISH_CLEAR_RESPONSE, {"clear_id": clear_id}
        )
        return reply.body["cleared_samples"]

    assert await finish(pending.pop(first_to_finish)) == 1
    assert await client.async_get_partition_list() == []
    new = await client.async_kv_retrieve_meta("new", "train", create=True)
    new = await client.async_put(TensorDict({"x": torch.tensor([[22]])}, batch_size=1), metadata=new)
    assert new.global_indexes != old.global_indexes

    assert await finish(pending.pop()) == 0
    assert await client.async_kv_exists(["new"], "train") == {"new": ["x"]}
    assert (await client.async_get_data(new))["x"].unbind()[0].item() == 22
    reused = await client.async_kv_retrieve_meta("reused", "other", create=True)
    assert reused.global_indexes == old.global_indexes

    await client.async_clear_partition("train")
    assert await client.async_get_partition_list() == ["other"]


@pytest.mark.asyncio
async def test_clear_completion_is_consumed_once_after_restore(clear_client, tmp_path):
    """A repeated completion must not touch a row that reused the old index."""
    client = clear_client
    await client.async_kv_retrieve_meta("warmup", "warmup", create=True)
    await client.async_clear_partition("warmup")
    old = await client.async_kv_retrieve_meta("old", "train", create=True)
    checkpoint = str(tmp_path / "controller")
    await client.async_save_controller_checkpoint(checkpoint)
    await client.async_load_controller_checkpoint(checkpoint)
    marked = await client._request_controller(
        ZMQRequestType.KV_MARK_CLEARING,
        ZMQRequestType.KV_MARK_CLEARING_RESPONSE,
        {"keys": ["old"], "partition_id": "train"},
    )
    finish = (ZMQRequestType.FINISH_CLEAR, ZMQRequestType.FINISH_CLEAR_RESPONSE, {"clear_id": marked.body["clear_id"]})
    assert (await client._request_controller(*finish)).body["cleared_samples"] == 1
    new = await client.async_kv_retrieve_meta("new", "train", create=True)
    assert new.global_indexes == old.global_indexes
    assert (await client._request_controller(*finish)).body["cleared_samples"] == 0
    assert await client.async_kv_exists(["new"], "train") == {"new": []}
    other = await client.async_kv_retrieve_meta("other", "train", create=True)
    assert other.global_indexes != new.global_indexes
    await client.async_clear_partition("train")
    assert await client.async_get_partition_list() == []


class TestClientKVInterface:
    """Tests for client KV interface methods."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fields", [b"", b"score", [123], ["score", 123]])
    async def test_kv_get_rejects_invalid_field_names_before_rpc(self, fields):
        client = AsyncTransferQueueClient.__new__(AsyncTransferQueueClient)
        client._request_controller = AsyncMock()
        with pytest.raises(TypeError, match="select_fields"):
            await client.async_kv_retrieve_meta("a", "train", select_fields=fields)
        client._request_controller.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("keys, error", [([], ValueError), (["a", 1], TypeError), (42, TypeError)])
    async def test_async_kv_clear_validates_keys_before_marking(self, monkeypatch, keys, error):
        client = AsyncTransferQueueClient.__new__(AsyncTransferQueueClient)
        monkeypatch.setattr(interface, "_maybe_create_tq_client", lambda: client)
        with pytest.raises(error):
            await interface.async_kv_clear(keys, "train")

    @pytest.mark.asyncio
    async def test_async_kv_clear_marks_existing_keys_in_one_request(self, monkeypatch):
        controller_cls = TransferQueueController.__ray_metadata__.modified_class
        for method in ("_init_zmq_socket", "_start_process_handshake", "_start_process_request"):
            monkeypatch.setattr(controller_cls, method, lambda self: None)
        controller = controller_cls()
        controller._metrics = MagicMock()
        keys = ["a", "b", "keep"]
        a, b, keep = controller.kv_retrieve_meta(keys, "train", create=True).global_indexes
        schema = {"dtype": "torch.int64", "shape": (1,)}
        controller.update_production_status("train", [a, keep], {"tokens": schema})
        controller.update_production_status("train", [b], {"score": schema}, {b: {"score": "location"}}, ready=False)

        async def request_controller(request_type, response_type, body):
            request = ZMQMessage.create(request_type, "client", body)
            reply = controller._handle_request(request, controller._metrics)
            assert reply.request_type == response_type
            return reply

        client = AsyncTransferQueueClient.__new__(AsyncTransferQueueClient)
        client._request_controller = request_controller
        client._controller = MagicMock()
        client.storage_manager = AsyncMock()
        monkeypatch.setattr(interface, "_maybe_create_tq_client", lambda: client)
        entered, release = asyncio.Event(), asyncio.Event()

        async def clear_data(metadata):
            entered.set()
            await release.wait()

        client.storage_manager.clear_data.side_effect = clear_data
        task = asyncio.create_task(interface.async_kv_clear(["b", "missing", "a", "b"], "train"))
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert controller.kv_exists(keys, "train") == {"a": [], "b": [], "keep": ["tokens"]}
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert controller._metrics.measure.call_args_list == [
            call(op_type="KV_MARK_CLEARING"),
            call(op_type="FINISH_CLEAR"),
        ]
        controller._metrics.record_samples.assert_called_once_with("FINISH_CLEAR", 2)
        [metadata] = client.storage_manager.clear_data.await_args.args
        assert metadata.global_indexes == [a, b]
        assert set(metadata.field_names) == {"tokens", "score"}
        assert metadata._custom_backend_meta == [{}, {"score": "location"}]
        assert controller.kv_exists(keys, "train") == {"keep": ["tokens"]}

        await interface.async_kv_clear("a", "train")
        await interface.async_kv_clear("a", "missing")
        client.storage_manager.clear_data.assert_awaited_once()
        controller._metrics.record_samples.assert_called_once()
        assert controller.list_partitions() == ["train"]

    @pytest.mark.asyncio
    async def test_async_kv_retrieve_meta_single(self, client_setup):
        """Test async_kv_retrieve_meta with single key."""
        client, _, _ = client_setup

        # Test async_kv_retrieve_meta with single key
        metadata = await client.async_kv_retrieve_meta(
            keys="test_key_1",
            partition_id="test_partition",
            create=True,
        )

        # Verify metadata structure
        assert metadata is not None
        assert hasattr(metadata, "global_indexes")
        assert hasattr(metadata, "size")
        assert metadata.size == 1

    @pytest.mark.asyncio
    async def test_async_kv_retrieve_meta_multiple(self, client_setup):
        """Test async_kv_retrieve_meta with multiple keys."""
        client, _, _ = client_setup

        # Test async_kv_retrieve_meta with multiple keys
        keys = ["key_a", "key_b", "key_c"]
        metadata = await client.async_kv_retrieve_meta(
            keys=keys,
            partition_id="test_partition",
            create=True,
        )

        # Verify metadata structure
        assert metadata is not None
        assert hasattr(metadata, "global_indexes")
        assert hasattr(metadata, "size")
        assert metadata.size == 3

    @pytest.mark.asyncio
    async def test_async_kv_retrieve_meta_create_false(self, client_setup):
        """Test async_kv_retrieve_meta with create=False (retrieve existing keys)."""
        client, _, _ = client_setup

        # create some keys
        await client.async_kv_retrieve_meta(
            keys="existing_key",
            partition_id="existing_partition",
            create=True,
        )

        # Then retrieve them with create=False
        metadata = await client.async_kv_retrieve_meta(
            keys="existing_key",
            partition_id="existing_partition",
            create=False,
        )

        # Verify metadata structure
        assert metadata is not None
        assert metadata.size == 1

    @pytest.mark.asyncio
    async def test_async_kv_retrieve_meta_invalid_keys_type(self, client_setup):
        """Test async_kv_retrieve_meta raises error with invalid keys type."""
        client, _, _ = client_setup

        # Test with invalid keys type (not string or list)
        with pytest.raises(TypeError):
            await client.async_kv_retrieve_meta(
                keys=123,  # Invalid type
                partition_id="test_partition",
                create=True,
            )

    @pytest.mark.asyncio
    async def test_async_kv_list_with_keys(self, client_setup):
        """Test async_kv_list returns keys after they are registered."""
        client, mock_controller, _ = client_setup

        # First register some keys
        await client.async_kv_retrieve_meta(
            keys=["key_1", "key_2"],
            partition_id="kv_partition",
            create=True,
        )

        # Then list them
        partition_info = await client.async_kv_list(partition_id="kv_partition")

        # Verify keys are returned
        assert len(partition_info["kv_partition"]) >= 2
        assert "key_1" in partition_info["kv_partition"]
        assert "key_2" in partition_info["kv_partition"]
        assert list(partition_info["kv_partition"].values()) == [{}, {}]

    @pytest.mark.asyncio
    async def test_async_kv_list_multiple_partitions(self, client_setup):
        """Test async_kv_list with multiple partitions."""
        client, _, _ = client_setup

        # Create keys in different partitions
        await client.async_kv_retrieve_meta(
            keys="partition_a_key",
            partition_id="partition_a",
            create=True,
        )
        await client.async_kv_retrieve_meta(
            keys="partition_b_key",
            partition_id="partition_b",
            create=True,
        )

        # List keys for each partition
        partition_a = await client.async_kv_list(partition_id="partition_a")
        partition_b = await client.async_kv_list(partition_id="partition_b")

        # Verify keys are isolated per partition
        assert "partition_a" in partition_a
        assert "partition_b" in partition_b
        assert "partition_a" not in partition_b
        assert "partition_b" not in partition_a
        assert "partition_a_key" in partition_a["partition_a"]
        assert "partition_b_key" not in partition_a["partition_a"]
        assert "partition_b_key" in partition_b["partition_b"]
        assert "partition_a_key" not in partition_b["partition_b"]
        assert list(partition_a["partition_a"].values()) == [{}]
        assert list(partition_b["partition_b"].values()) == [{}]

    def test_kv_retrieve_meta_type_validation(self, client_setup):
        """Test synchronous kv_retrieve_meta type validation."""
        import asyncio

        client, _, _ = client_setup

        # Test with non-string element in list
        async def test_invalid_list():
            with pytest.raises(TypeError):
                await client.async_kv_retrieve_meta(
                    keys=["valid_key", 123],  # Invalid: 123 is not a string
                    partition_id="test_partition",
                    create=True,
                )

        asyncio.run(test_invalid_list())

    @pytest.mark.asyncio
    async def test_async_kv_retrieve_keys_single(self, client_setup):
        """Test async_kv_retrieve_keys with single global_index."""
        client, _, _ = client_setup
        partition_id = "test_partition_idx"

        # First create a key using kv_retrieve_meta
        await client.async_kv_retrieve_meta(
            keys=["test_key"],
            partition_id=partition_id,
            create=True,
        )

        # Now retrieve the key using global_index 0
        keys = await client.async_kv_retrieve_keys(
            global_indexes=[0],
            partition_id=partition_id,
        )

        assert keys == ["test_key"]

    @pytest.mark.asyncio
    async def test_async_kv_retrieve_keys_multiple(self, client_setup):
        """Test async_kv_retrieve_keys with multiple global_indexes."""
        client, _, _ = client_setup
        partition_id = "test_partition_idx"

        # First create keys using kv_retrieve_meta
        keys_to_create = ["key_a", "key_b", "key_c"]
        await client.async_kv_retrieve_meta(
            keys=keys_to_create,
            partition_id=partition_id,
            create=True,
        )

        # Retrieve keys using global_indexes [0, 1, 2]
        keys = await client.async_kv_retrieve_keys(
            global_indexes=[0, 1, 2],
            partition_id=partition_id,
        )

        assert keys == ["key_a", "key_b", "key_c"]

    @pytest.mark.asyncio
    async def test_async_kv_retrieve_keys_partial(self, client_setup):
        """Test async_kv_retrieve_keys with subset of global_indexes."""
        client, _, _ = client_setup
        partition_id = "test_partition_idx"

        # First create keys using kv_retrieve_meta
        await client.async_kv_retrieve_meta(
            keys=["first_key", "second_key", "third_key"],
            partition_id=partition_id,
            create=True,
        )

        # Retrieve only first and third keys
        keys = await client.async_kv_retrieve_keys(
            global_indexes=[0, 2],
            partition_id=partition_id,
        )

        assert keys == ["first_key", "third_key"]

    @pytest.mark.asyncio
    async def test_async_kv_retrieve_keys_single_int(self, client_setup):
        """Test async_kv_retrieve_keys accepts a single int."""
        client, _, _ = client_setup
        partition_id = "test_partition_idx"

        # First create a key using kv_retrieve_meta
        await client.async_kv_retrieve_meta(
            keys=["single_key"],
            partition_id=partition_id,
            create=True,
        )

        # Now retrieve the key using a single int (not a list)
        keys = await client.async_kv_retrieve_keys(
            global_indexes=0,
            partition_id=partition_id,
        )

        assert keys == ["single_key"]

    @pytest.mark.asyncio
    async def test_async_kv_retrieve_keys_invalid_type(self, client_setup):
        """Test async_kv_retrieve_keys raises error with invalid global_indexes type."""
        client, _, _ = client_setup

        # Test with invalid type (string instead of int)
        with pytest.raises(TypeError):
            await client.async_kv_retrieve_keys(
                global_indexes=["not_an_int"],
                partition_id="test_partition",
            )

    @pytest.mark.asyncio
    async def test_async_kv_retrieve_keys_empty_list(self, client_setup):
        """Test async_kv_retrieve_keys raises error with empty list."""
        client, _, _ = client_setup

        with pytest.raises(ValueError):
            await client.async_kv_retrieve_keys(
                global_indexes=[],
                partition_id="test_partition",
            )

    @pytest.mark.asyncio
    async def test_async_kv_retrieve_keys_non_existent(self, client_setup):
        """Test async_kv_retrieve_keys returns None for non-existent global_indexes."""
        client, _, _ = client_setup
        partition_id = "test_partition_idx"

        # First create a key using kv_retrieve_meta
        await client.async_kv_retrieve_meta(
            keys=["existing_key"],
            partition_id=partition_id,
            create=True,
        )

        # Try to retrieve a non-existent global_index
        keys = await client.async_kv_retrieve_keys(
            global_indexes=[99],
            partition_id=partition_id,
        )
        assert keys == [None]

    @pytest.mark.asyncio
    async def test_async_kv_retrieve_keys_multiple_partitions(self, client_setup):
        """Test async_kv_retrieve_keys returns keys from the correct partition."""
        client, _, _ = client_setup
        partition_1 = "partition_1"
        partition_2 = "partition_2"

        # Create keys in both partitions
        await client.async_kv_retrieve_meta(
            keys=["key_1"],
            partition_id=partition_1,
            create=True,
        )
        await client.async_kv_retrieve_meta(
            keys=["key_2"],
            partition_id=partition_2,
            create=True,
        )

        # Retrieve key from partition_1 (global_index 0)
        keys_1 = await client.async_kv_retrieve_keys(
            global_indexes=[0],
            partition_id=partition_1,
        )

        # Retrieve key from partition_2 (global_index 0)
        keys_2 = await client.async_kv_retrieve_keys(
            global_indexes=[0],
            partition_id=partition_2,
        )

        assert keys_1 == ["key_1"]
        assert keys_2 == ["key_2"]

    def test_kv_retrieve_keys_sync(self, client_setup):
        """Test synchronous kv_retrieve_keys."""
        client, _, _ = client_setup
        partition_id = "test_partition_sync"

        # First create a key using kv_retrieve_meta
        client.kv_retrieve_meta(
            keys=["sync_key"],
            partition_id=partition_id,
            create=True,
        )

        # Now retrieve the key using global_index
        keys = client.kv_retrieve_keys(
            global_indexes=[0],
            partition_id=partition_id,
        )

        assert keys == ["sync_key"]

    def test_kv_retrieve_keys_type_validation(self, client_setup):
        """Test synchronous kv_retrieve_keys type validation."""
        client, _, _ = client_setup

        # Test with non-int element in list
        with pytest.raises(TypeError):
            client.kv_retrieve_keys(
                global_indexes=[0, "invalid"],
                partition_id="test_partition",
            )


# =====================================================
# Controller RPC Socket Pool Tests
# =====================================================


def test_controller_rpc_reuses_one_socket(client_setup):
    """Repeated calls must share a single connection to the controller.

    This is the client-side payoff of the socket pool: TransferQueueClient runs every call
    on the one event loop it builds in __init__, so all of them land in the same pool
    bucket. Counted from the controller, which sees one ZMQ identity per socket dialled.
    """
    client, mock_controller, _ = client_setup

    for _ in range(5):
        assert client.get_partition_list() == ["partition_0", "partition_1", "test_partition"]

    assert len(mock_controller.caller_identities) == 1, "each request opened its own socket"


def test_controller_rpc_raises_when_controller_never_replies():
    """A lost controller reply must surface as an error, not block the caller forever."""
    context = zmq.Context()
    silent_controller = context.socket(zmq.ROUTER)
    port = silent_controller.bind_to_random_port("tcp://127.0.0.1")
    controller_info = ZMQServerInfo(
        role=Role.CONTROLLER, id="silent_controller", ip="127.0.0.1", ports={"request_handle_socket": port}
    )
    with patch("transfer_queue.client.TQ_CONTROLLER_SEND_RECV_TIMEOUT", 1):
        client = TransferQueueClient(client_id="client_timeout", controller_info=controller_info)
    try:
        start = time.monotonic()
        with pytest.raises(RuntimeError, match="Resource temporarily unavailable"):
            client.get_partition_list()
        assert time.monotonic() - start < 10
    finally:
        client.close()
        silent_controller.close(linger=0)
        context.term()


# =====================================================
# Checkpoint Interface Tests
# =====================================================


class TestClientCheckpointInterface:
    """Tests for client save/load checkpoint interface methods."""

    def test_save_storage_checkpoint_sync(self, client_setup, tmp_path):
        """Synchronous save_storage_checkpoint delegates to storage manager."""
        client, _, _ = client_setup
        ckpt_dir = str(tmp_path / "storage_ckpt")

        called_with = []

        async def mock_save_checkpoint(directory):
            called_with.append(directory)

        client.storage_manager.save_checkpoint = mock_save_checkpoint
        client.save_storage_checkpoint(ckpt_dir)
        assert called_with == [ckpt_dir]

    def test_load_storage_checkpoint_sync(self, client_setup, tmp_path):
        """Synchronous load_storage_checkpoint delegates to storage manager."""
        client, _, _ = client_setup
        ckpt_dir = str(tmp_path / "storage_ckpt")

        called_with = []

        async def mock_load_checkpoint(directory):
            called_with.append(directory)

        client.storage_manager.load_checkpoint = mock_load_checkpoint
        client.load_storage_checkpoint(ckpt_dir)
        assert called_with == [ckpt_dir]

    @pytest.mark.asyncio
    async def test_async_save_storage_checkpoint(self, client_setup, tmp_path):
        """Async save_storage_checkpoint delegates to storage manager."""
        client, _, _ = client_setup
        ckpt_dir = str(tmp_path / "storage_ckpt_async")

        called_with = []

        async def mock_save_checkpoint(directory):
            called_with.append(directory)

        client.storage_manager.save_checkpoint = mock_save_checkpoint
        await client.async_save_storage_checkpoint(ckpt_dir)
        assert called_with == [ckpt_dir]

    @pytest.mark.asyncio
    async def test_async_load_storage_checkpoint(self, client_setup, tmp_path):
        """Async load_storage_checkpoint delegates to storage manager."""
        client, _, _ = client_setup
        ckpt_dir = str(tmp_path / "storage_ckpt_async")

        called_with = []

        async def mock_load_checkpoint(directory):
            called_with.append(directory)

        client.storage_manager.load_checkpoint = mock_load_checkpoint
        await client.async_load_storage_checkpoint(ckpt_dir)
        assert called_with == [ckpt_dir]

    def test_save_storage_checkpoint_without_manager(self, mock_controller, tmp_path):
        """save_storage_checkpoint raises RuntimeError if storage manager not initialized."""
        client = TransferQueueClient(
            client_id="no_storage_client",
            controller_info=mock_controller.zmq_server_info,
        )
        ckpt_dir = str(tmp_path / "should_fail")

        with pytest.raises(RuntimeError, match="Storage manager not initialized"):
            client.save_storage_checkpoint(ckpt_dir)

    def test_load_storage_checkpoint_without_manager(self, mock_controller, tmp_path):
        """load_storage_checkpoint raises RuntimeError if storage manager not initialized."""
        client = TransferQueueClient(
            client_id="no_storage_client2",
            controller_info=mock_controller.zmq_server_info,
        )
        ckpt_dir = str(tmp_path / "should_fail")

        with pytest.raises(RuntimeError, match="Storage manager not initialized"):
            client.load_storage_checkpoint(ckpt_dir)


@pytest.mark.asyncio
async def test_async_get_data_passes_data_parser_only_when_set():
    """Custom managers written as get_data(self, metadata) keep serving plain gets."""

    class OldStyleManager:
        async def get_data(self, metadata):
            return TensorDict({"x": torch.zeros(metadata.size)}, batch_size=[metadata.size])

    client = AsyncTransferQueueClient.__new__(AsyncTransferQueueClient)
    client.client_id = "old_manager_client"
    client.storage_manager = OldStyleManager()
    metadata = BatchMeta(
        global_indexes=[0],
        partition_ids=["0"],
        field_schema={"x": {"dtype": torch.float32, "shape": (1,), "is_nested": False, "is_non_tensor": False}},
    )

    assert "x" in await client.async_get_data(metadata)
    with pytest.raises(TypeError):
        await client.async_get_data(metadata, data_parser=lambda data, args: data)
    with pytest.raises(ValueError, match="parser_args requires data_parser"):
        await client.async_get_data(metadata, parser_args=[1])
