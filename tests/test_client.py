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

import time
from threading import Thread
from unittest.mock import patch

import pytest
import torch
import zmq
from tensordict import NonTensorStack, TensorDict

from transfer_queue import TransferQueueClient
from transfer_queue.client import AsyncTransferQueueClient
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
                        response_body = {"metadata": [self._mock_batch_meta(request_msg.body)["metadata"]]}
                        response_type = ZMQRequestType.MARK_CLEARING_RESPONSE
                    elif request_msg.request_type == ZMQRequestType.CLEAR_META:
                        response_body = {"message": "clear meta ok"}
                        response_type = ZMQRequestType.CLEAR_META_RESPONSE
                    elif request_msg.request_type == ZMQRequestType.CLEAR_PARTITION:
                        response_body = {"message": "clear partition ok"}
                        response_type = ZMQRequestType.CLEAR_PARTITION_RESPONSE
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
                        response_type = ZMQRequestType.CLEAR_META_RESPONSE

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


class TestClientKVInterface:
    """Tests for client KV interface methods."""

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


def test_aux_output_kv_put_get_and_clear(monkeypatch, tmp_path):
    import json
    from collections import Counter

    import ray

    import transfer_queue as tq
    from transfer_queue import AuxRef
    from transfer_queue.aux_output import AUX_SLOT, AUX_TEACHER_SLOT, AuxClientState, client_ops
    from transfer_queue.aux_output.adapter import VllmAuxStoreAdapter
    from transfer_queue.utils import serial_utils

    d1, d2, dt = "verl-ns1/ns1%3A1/", "verl-ns1/ns1%3A2/", "verl-opd-default-ns1/ns1%3A1/"
    h0, h1, ht = "11" * 32, "22" * 32, "33" * 32
    for spans, seq_len in (
        ([(d1 + h0, 0, 4), (d1 + "tail-a", 4, 6), (d2 + h1, 6, 9)], 10),
        ([(dt + ht, 99, 128), (dt + "tail-t1", 128, 149)], 150),
    ):
        ref = AuxRef.from_spans(spans, seq_len=seq_len)
        assert AuxRef.from_meta(serial_utils.decode(serial_utils.encode(ref.to_meta()))).to_spans() == spans
    with pytest.raises(ValueError):
        AuxRef.from_spans([(d1 + h0, 0, 4), (d1 + h1, 5, 8)], seq_len=9)

    r3_h0 = torch.arange(24, dtype=torch.uint8).reshape(4, 2, 3).to(torch.uint16)
    r3_tail = (torch.arange(12, dtype=torch.uint8) + 50).reshape(2, 2, 3).to(torch.uint16)
    t_ht_ids = torch.arange(10, 18, dtype=torch.int32).reshape(4, 2)
    t_tail_ids = torch.arange(50, 54, dtype=torch.int32).reshape(2, 2)
    payloads = {
        d1 + h0: (0, {"routed_experts": r3_h0}),
        d1 + "tail-a": (4, {"routed_experts": r3_tail}),
        dt + ht: (0, {"topk_token_ids": t_ht_ids, "topk_logprobs": -t_ht_ids.float() * 0.1}),
        dt + "tail-t": (4, {"topk_token_ids": t_tail_ids, "topk_logprobs": -t_tail_ids.float() * 0.1}),
    }
    stores, read_calls = [], []
    active_initial = {k: k.encode() for k in payloads}

    class FakeAuxStore:
        def __init__(self, initial):
            self.closed, self.objects = False, dict(initial)

        def get(self, key):
            return self.objects.get(key)

        def put_batch(self, keys, values):
            self.objects.update(zip(keys, map(bytes, values), strict=True))

        def remove_prefix(self, prefix):
            for key in [key for key in self.objects if key.startswith(prefix)]:
                del self.objects[key]

        def close(self):
            self.closed = True

    def fake_read_batch(store, spans_list, fields, *, out=None):
        field_tuple = tuple(fields)
        read_calls.append((field_tuple, out is not None, len(spans_list)))
        results = []
        for idx, seq_spans in enumerate(spans_list):
            row_fields = {}
            for fname in field_tuple:
                chunks = []
                for k, lo, hi in seq_spans:
                    start, blk = payloads[store.objects[k].decode()]
                    chunks.append(blk[fname][lo - start : hi - start])
                combined = torch.cat(chunks)
                if out is not None and out[idx] is not None and fname in out[idx]:
                    out[idx][fname].copy_(combined)
                    combined = out[idx][fname]
                row_fields[fname] = combined
            results.append((row_fields, None, None))
        return results

    def create_test_adapter(object_store, extra_config):
        store = FakeAuxStore(active_initial)
        stores.append(store)
        return VllmAuxStoreAdapter(store, fake_read_batch)

    monkeypatch.setattr(client_ops, "create_aux_store_adapter", create_test_adapter)

    started_ray = not ray.is_initialized()
    if started_ray:
        ray.init(num_cpus=2, ignore_reinit_error=True, include_dashboard=False)
    try:
        tq.init(
            {
                "backend": {"storage_backend": "SimpleStorage", "SimpleStorage": {"num_data_storage_units": 1}},
                "aux_object_store": {"object_store": "fake.Store", "restore_key_prefix": "verl-ns1/ns1%3Ackpt%3A"},
            }
        )
        try:
            ref_a = AuxRef.from_spans([(d1 + h0, 0, 4), (d1 + "tail-a", 4, 6)], seq_len=7)
            ref_b = AuxRef.from_spans([(d1 + h0, 0, 4)], seq_len=4)  # shares full block h0 with ref_a
            tref_a = AuxRef.from_spans([(dt + ht, 2, 4), (dt + "tail-t", 4, 6)], seq_len=7)
            tref_b = AuxRef.from_spans([(dt + ht, 1, 3)], seq_len=4)
            ids = torch.nested.as_nested_tensor(
                [torch.arange(7, dtype=torch.int64), torch.arange(4, dtype=torch.int64)], layout=torch.jagged
            )
            put_meta = tq.kv_batch_put(
                keys=["a", "b"],
                partition_id="train",
                fields=TensorDict(
                    {
                        "input_ids": ids,
                        AUX_SLOT: NonTensorStack(ref_a, ref_b),
                        AUX_TEACHER_SLOT: NonTensorStack(tref_a, tref_b),
                    },
                    batch_size=[2],
                ),
            )
            assert sorted(put_meta.fields) == ["input_ids", "routed_experts", "teacher_ids", "teacher_logprobs"]
            assert list(tq.kv_batch_get(keys=["a", "b"], partition_id="train", select_fields=["input_ids"]).keys()) == [
                "input_ids"
            ]
            assert tq.kv_exists(["a"], "train", resolve_aux=False) == {"a": [AUX_SLOT, AUX_TEACHER_SLOT, "input_ids"]}
            raw_a = tq.kv_batch_get(keys=["a"], partition_id="train", resolve_aux=False)
            assert raw_a[AUX_SLOT][0] == ref_a and raw_a[AUX_TEACHER_SLOT][0] == tref_a
            assert not stores  # lazy: PUT, non-aux GET, and resolve_aux=False GET never open external store

            # Zero-span padding row: cold-cache all-padding GET probes 1 row and returns zeros.
            tq.kv_put(
                key="pad",
                partition_id="train",
                fields={
                    "input_ids": torch.zeros(5, dtype=torch.int64),
                    AUX_SLOT: ref_a.zero_like(5),
                    AUX_TEACHER_SLOT: tref_a.zero_like(5),
                },
            )
            pad_only = tq.kv_batch_get(keys=["pad"], partition_id="train")
            assert pad_only["routed_experts"].unbind()[0].shape == (5, 2, 3)
            assert not pad_only["routed_experts"].values().any() and not pad_only["teacher_ids"].values().any()
            assert Counter(read_calls) == {
                (("routed_experts",), False, 1): 1,
                (("topk_token_ids", "topk_logprobs"), False, 1): 1,
            }

            read_calls.clear()
            got = tq.kv_batch_get(keys=["a", "b", "pad"], partition_id="train")
            assert Counter(read_calls) == {
                (("routed_experts",), True, 2): 1,
                (("topk_token_ids", "topk_logprobs"), True, 2): 1,
            }
            expected_a = torch.cat([r3_h0, r3_tail]).to(torch.int16)
            expected_t_a = torch.cat([t_ht_ids[2:4], t_tail_ids])
            row_a, row_b, row_pad = got["routed_experts"].unbind()
            t_ids_a, t_ids_b, t_ids_pad = got["teacher_ids"].unbind()
            assert got["routed_experts"].dtype == torch.int16 and got["routed_experts"].offsets().tolist() == [
                0,
                7,
                11,
                16,
            ]
            assert (
                torch.equal(row_a[:6], expected_a)
                and not row_a[6].any()
                and torch.equal(row_b, r3_h0.to(torch.int16))
                and not row_pad.any()
            )
            assert not t_ids_a[:2].any() and not t_ids_a[6:].any() and torch.equal(t_ids_a[2:6], expected_t_a)
            assert (
                not t_ids_b[:1].any()
                and not t_ids_b[3:].any()
                and torch.equal(t_ids_b[1:3], t_ht_ids[1:3])
                and not t_ids_pad.any()
            )
            torch.testing.assert_close(got["teacher_logprobs"].values(), -got["teacher_ids"].values().float() * 0.1)

            # With inline teacher tensors on "b", only routing requires an external read.
            # A mixed batch omits teacher fields. Explicit selection by batch metadata raises.
            tq.kv_clear(keys=["b"], partition_id="train", fields=["teacher_ids", "teacher_logprobs"])
            inline_t_b = torch.full((4, 2), 9, dtype=torch.int32)
            tq.kv_put(
                key="b",
                partition_id="train",
                fields={"teacher_ids": inline_t_b, "teacher_logprobs": torch.zeros((4, 2), dtype=torch.float32)},
            )
            read_calls.clear()
            assert torch.equal(tq.kv_batch_get(keys=["b"], partition_id="train")["teacher_ids"].unbind()[0], inline_t_b)
            assert read_calls == [(("routed_experts",), True, 1)]
            wb_meta = tq.kv_batch_put(
                keys=["a", "b"], partition_id="train", fields=TensorDict({"score": torch.ones(2)}, batch_size=[2])
            )
            assert "teacher_ids" not in wb_meta.fields
            assert "teacher_ids" not in tq.kv_batch_get(keys=["a", "b"], partition_id="train")
            with pytest.raises(ValueError):
                tq.kv_batch_get_by_meta(wb_meta, select_fields=["teacher_ids"])
            client = tq.get_client()
            # A batch mixing AuxRef and inline teacher rows fails before reaching storage,
            # as does requesting a raw aux slot when no row carries an AuxRef.
            mixed_meta = BatchMeta.concat(
                [client.kv_retrieve_meta(["a"], "train"), client.kv_retrieve_meta(["b"], "train")],
                validate=False,
            )
            with pytest.raises(ValueError, match="cannot mix AuxRef and inline rows"):
                client.get_data(mixed_meta)
            raw_missing_meta = client.kv_retrieve_meta(["b"], "train", resolve_aux=False)
            raw_missing_meta.apply_field_schema({AUX_TEACHER_SLOT: dict(raw_missing_meta.field_schema[AUX_SLOT])})
            with pytest.raises(ValueError, match=f"no {AUX_TEACHER_SLOT!r} AuxRef"):
                client.get_data(raw_missing_meta)

            no_storage_ckpt = tmp_path / "no_storage"
            with patch.object(client, "save_storage_checkpoint", side_effect=NotImplementedError):
                tq.save_checkpoint(no_storage_ckpt)
            meta = json.loads((no_storage_ckpt / "metadata.json").read_text())
            assert meta["storage_saved"] is False and meta["aux_saved"] is True

            # Save checkpoint (deduplicates shared h0 across "a", "b", and zero_like "pad"),
            # then restore into a fresh empty store under a new restore_key_prefix.
            ckpt_dir = tmp_path / "tq_ckpt"
            tq.save_checkpoint(ckpt_dir)
            assert len(json.loads((ckpt_dir / "aux_manifest.json").read_text())["objects"]) == 4

            tq.kv_clear(keys=["a", "b", "pad"], partition_id="train")
            client._aux.close()
            active_initial = {}
            client._aux = AuxClientState.from_config(
                {"object_store": "fake.Store", "restore_key_prefix": "verl-ns2/ns2%3Ackpt%3A"}, client.client_id
            )
            tq.load_checkpoint(ckpt_dir)
            assert len(stores[-1].objects) == 4 and all(
                k.startswith("verl-ns2/ns2%3Ackpt%3A") for k in stores[-1].objects
            )
            restored = tq.kv_batch_get(
                keys=["a", "pad"], partition_id="train", select_fields=["routed_experts", "teacher_ids"]
            )
            assert torch.equal(restored["routed_experts"].unbind()[0][:6], expected_a)
            assert not restored["routed_experts"].unbind()[1].any()
            assert torch.equal(restored["teacher_ids"].unbind()[0][2:6], expected_t_a)
            assert not restored["teacher_ids"].unbind()[1].any()
            restored_b = tq.kv_batch_get(keys=["b"], partition_id="train", select_fields=["teacher_ids"])
            assert torch.equal(restored_b["teacher_ids"].unbind()[0], inline_t_b)

            tq.kv_clear(keys=["a"], partition_id="train", fields=["routed_experts", "teacher_ids", "teacher_logprobs"])
            assert tq.kv_exists(["a"], "train") == {"a": ["input_ids", "score"]}
            adapter = client.get_aux_store()
            stores[-1].objects["verl-ns2/dropped.dropped"] = b"queue full"
            with pytest.raises(RuntimeError, match="dropped"):
                adapter.get_batch_bytes(["verl-ns2/dropped"], timeout_s=0.1)
            adapter.remove_prefix("verl-ns2/ns2%3Ackpt%3A")
            assert list(stores[-1].objects) == ["verl-ns2/dropped.dropped"]
        finally:
            tq.close()
        assert len(stores) == 2 and all(s.closed for s in stores)
    finally:
        if started_ray:
            ray.shutdown()
