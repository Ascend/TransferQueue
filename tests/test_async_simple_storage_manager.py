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
import logging
from collections import defaultdict
from contextlib import ExitStack, closing, contextmanager
from threading import Lock
from unittest.mock import AsyncMock, Mock, patch

import cloudpickle
import numpy as np
import pytest
import pytest_asyncio
import torch
import zmq
from omegaconf import OmegaConf
from tensordict import NonTensorStack, TensorDict

from transfer_queue import interface
from transfer_queue.client import AsyncTransferQueueClient
from transfer_queue.controller import PUBLIC_PARTITION, TransferQueueController
from transfer_queue.metadata import BatchMeta
from transfer_queue.rust_controller import RustControllerActor
from transfer_queue.storage import AsyncSimpleStorageManager
from transfer_queue.storage.managers.base import prepare_write_fields
from transfer_queue.storage.managers.simple_storage_manager import _parser_arg_identity
from transfer_queue.storage.payload_transfer import Operation, PayloadReply, WriteBatch, ZmqPayloadTransfer
from transfer_queue.storage.payload_transfer.codec import PayloadAssembler, prepare_payload_plan
from transfer_queue.storage.payload_transfer.rdma import RdmaPayloadTransfer
from transfer_queue.storage.simple_storage import SimpleStorageUnit, StorageUnitData, _encode_stored_shapes
from transfer_queue.utils.enum_utils import Role
from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType, ZMQServerInfo


@contextmanager
def local_storage_manager(monkeypatch, num_units, controller_cls=TransferQueueController):
    """Run the real manager and its ZMQ peers on loopback."""
    monkeypatch.setattr("transfer_queue.controller.get_node_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr("transfer_queue.rust_controller.get_node_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr("transfer_queue.storage.simple_storage.get_node_ip_address", lambda: "127.0.0.1")
    with ExitStack() as cleanup:
        controller = controller_cls.__ray_metadata__.modified_class()
        cleanup.callback(controller.shutdown)
        units = []
        for _ in range(num_units):
            unit = SimpleStorageUnit.__ray_metadata__.modified_class({})
            cleanup.callback(unit.shutdown)
            units.append(unit)
        infos = {unit.storage_unit_id: unit.get_zmq_server_info() for unit in units}
        manager = AsyncSimpleStorageManager(controller.get_zmq_server_info(), {"zmq_info": infos})
        cleanup.callback(manager.close)
        yield controller, manager, units


@pytest.mark.asyncio
@pytest.mark.parametrize("controller_cls", [TransferQueueController, RustControllerActor], ids=["python", "rust"])
async def test_kv_projection_matches_select_fields_on_the_wire(monkeypatch, controller_cls):
    """Check the controller reply itself, before the public GET can filter anything."""
    if controller_cls is RustControllerActor:
        pytest.importorskip("transfer_queue._controller_engine")
    with (
        local_storage_manager(monkeypatch, 1, controller_cls) as (controller, manager, _),
        closing(AsyncTransferQueueClient("TQ_CLIENT_projection", controller.get_zmq_server_info())) as client,
    ):
        meta = await client.async_kv_retrieve_meta(["a", "b", "c"], "train", create=True)
        a, b, c = meta.global_indexes
        meta.update_custom_meta([{"key": k} for k in ("a", "b", "c")])
        await client.async_set_custom_meta(meta)
        scalar = {"dtype": torch.int64, "shape": (), "is_nested": False, "is_non_tensor": False}
        tokens = dict(scalar, shape=None, is_nested=True, per_sample_shapes=[(2,), (3,)])
        await manager.notify_data_update(
            "train",
            [a, b],
            {"tokens": tokens, "score": scalar, "_info": scalar},
            custom_backend_meta={a: {"tokens": 1, "score": 2, "_info": 3}},
        )
        await manager.notify_data_update("train", [a, b, c], {"pending": scalar}, ready=False)
        public = await client.async_kv_retrieve_meta("shared", PUBLIC_PARTITION, create=True)
        await manager.notify_data_update(PUBLIC_PARTITION, public.global_indexes, {"prompt": scalar})
        with patch.object(client, "storage_manager", manager, create=True):
            await client.async_kv_link(["a", "b"], "train", ["shared", "shared"], ["prompt"])

        keys = ["b", "a", "b"]
        full = await client.async_kv_retrieve_meta(keys, "train")
        assert set(full.field_names) == {"score", "tokens", "_info", "prompt"}
        assert all("prompt" in row for row in full._links)
        for fields in (["score"], ["tokens", "score", "tokens"], ["prompt", "unknown"], ["pending"], []):
            expected = full.select_fields(fields)
            with patch.object(BatchMeta, "select_fields", side_effect=AssertionError("client-side projection")):
                actual = await client.async_kv_retrieve_meta(keys, "train", select_fields=fields)
            assert actual.global_indexes == [b, a, b]
            assert actual.is_ready
            assert actual.field_schema == expected.field_schema
            assert actual.custom_meta == expected.custom_meta
            assert actual._custom_backend_meta == expected._custom_backend_meta
            assert actual._links == expected._links
        # No common ready field before selection is distinct from selecting no matching fields.
        unready = await client.async_kv_retrieve_meta(["a", "c"], "train", select_fields=["score"])
        assert not unready.is_ready
        assert not unready.field_names


@pytest.mark.asyncio
@pytest.mark.parametrize("controller_cls", [TransferQueueController, RustControllerActor], ids=["python", "rust"])
async def test_kv_get_accepts_iterable_field_names(monkeypatch, controller_cls):
    if controller_cls is RustControllerActor:
        pytest.importorskip("transfer_queue._controller_engine")
    with (
        local_storage_manager(monkeypatch, 1, controller_cls) as (controller, manager, _),
        closing(AsyncTransferQueueClient("TQ_CLIENT_fields", controller.get_zmq_server_info())) as client,
        patch.object(client, "storage_manager", manager, create=True),
    ):
        monkeypatch.setattr(interface, "_maybe_create_tq_client", lambda: client)
        data = TensorDict({"score": torch.tensor([1, 2]), "other": torch.tensor([3, 4])}, batch_size=[2])
        meta = await interface.async_kv_batch_put(["a", "b"], "train", fields=data)
        for fields in (OmegaConf.create(["score"]), {"score": 1}.keys(), data.select("score").keys()):
            result = await interface.async_kv_batch_get(meta.keys, "train", select_fields=fields)
            assert set(result.keys()) == {"score"}
            assert torch.equal(result["score"], data["score"])

        # Checking membership in meta.fields must not exhaust a single-pass iterator.
        result = await interface.async_kv_batch_get_by_meta(meta, select_fields=iter(["score"]))
        assert set(result.keys()) == {"score"}
        assert torch.equal(result["score"], data["score"])


@pytest_asyncio.fixture
async def live_storage_manager(monkeypatch):
    """Record connection identities for the single-unit RPC tests."""
    with local_storage_manager(monkeypatch, 1) as (controller, manager, units):
        (unit,) = units
        replies = defaultdict(list)
        send_reply = unit._send_multipart_reply

        def record_reply(socket, identity, frames):
            replies[ZMQMessage.deserialize(frames).request_type].append(bytes(identity))
            send_reply(socket, identity, frames)

        monkeypatch.setattr(unit, "_send_multipart_reply", record_reply)
        yield controller, manager, unit, replies


@pytest.mark.asyncio
async def test_get_reassembles_mixed_fields_and_independent_repeated_rows_across_units(monkeypatch):
    dense = torch.arange(21).view(7, 3)
    ragged = [torch.arange(i + 1) for i in range(7)]
    tags = [f"row-{i}" for i in range(7)]
    data = TensorDict(
        {
            "dense": dense,
            "seq": torch.nested.as_nested_tensor(ragged, layout=torch.jagged),
            "tag": NonTensorStack(*tags),
        },
        batch_size=7,
    )
    # One unit can pack four rows while the other sends three individual rows.
    order = [6, 1, 4, 3, 4, 5, 0]
    with local_storage_manager(monkeypatch, 2) as (controller, manager, _):
        meta = controller.get_metadata(list(data.keys()), "train", mode="insert", batch_size=7)
        await manager.put_data(data, meta)
        selection = meta.select_samples(order)
        first = await manager.get_data(selection)
        for name in ("dense", "seq"):
            rows = first[name].unbind()
            original = rows[4].clone()
            rows[2].fill_(-1)
            torch.testing.assert_close(rows[4], original)

        second = await manager.get_data(selection)
        torch.testing.assert_close(list(second["dense"].unbind()), [dense[i] for i in order])
        torch.testing.assert_close(list(second["seq"].unbind()), [ragged[i] for i in order])
        assert list(second["tag"]) == [tags[i] for i in order]


@pytest.mark.asyncio
@pytest.mark.parametrize("layout, unbinds", [(torch.jagged, 0), (torch.strided, 1)])
async def test_nested_writes_prepare_each_column_once_across_units(monkeypatch, layout, unbinds):
    rows = [torch.arange(3), torch.arange(1), torch.arange(2)]
    seq = torch.nested.as_nested_tensor(rows, layout=layout)
    data = TensorDict({"seq": seq}, batch_size=3)
    with local_storage_manager(monkeypatch, 2) as (controller, manager, _):
        meta = controller.get_metadata(["seq"], "train", mode="insert", batch_size=3).select_samples([2, 0, 1])
        with patch.object(seq, "unbind", wraps=seq.unbind) as unbind:
            schema = await manager.put_data(data, meta)
            assert unbind.call_count == unbinds
        assert schema["seq"]["per_sample_shapes"] == [(3,), (1,), (2,)]

        # One unit has two rows with different merge decisions, the other just one.
        plan = {"seq": {"dtype": seq.dtype, "is_non_tensor": False, "held": [True, False, True]}}
        with patch.object(seq, "unbind", wraps=seq.unbind) as unbind:
            merged = await manager.update_data(meta, data, lambda old, new: torch.cat([old, new]), plan)
            assert unbind.call_count == unbinds
        assert merged["seq"]["per_sample_shapes"] == [(6,), (1,), (4,)]
        result = await manager.get_data(meta.apply_field_schema(merged))
        torch.testing.assert_close(list(result["seq"].unbind()), [rows[0].repeat(2), rows[1], rows[2].repeat(2)])


@pytest.mark.asyncio
@pytest.mark.parametrize("num_units", [1, 2])
async def test_callbacks_are_serialized_once_per_request(monkeypatch, num_units):
    """Each shard uses the same callback snapshot, refreshed on the next request."""
    data = TensorDict({"x": torch.tensor([[1], [2]])}, batch_size=2)
    plan = {"x": {"dtype": torch.int64, "is_non_tensor": False, "held": [True, True]}}

    def parse_put(fields):
        return {"x": fields["x"] + 1}

    def merge(old, new):
        return old + scale * new

    def parse_get(fields, args):
        return {"x": [row + arg for row, arg in zip(fields["x"], args, strict=True)]}

    with local_storage_manager(monkeypatch, num_units) as (controller, manager, _):
        meta = controller.get_metadata(["x"], "train", mode="insert", batch_size=2)
        with patch.object(cloudpickle, "dumps", wraps=cloudpickle.dumps) as dumps:
            await manager.put_data(data, meta, data_parser=parse_put)
            dumps.assert_called_once_with(parse_put)
        for scale in (2, 3):
            with patch.object(cloudpickle, "dumps", wraps=cloudpickle.dumps) as dumps:
                await manager.update_data(meta, data, merge, plan)
                dumps.assert_called_once_with(merge)
        with patch.object(cloudpickle, "dumps", wraps=cloudpickle.dumps) as dumps:
            result = await manager.get_data(meta, data_parser=parse_get, parser_args=[10, 20])
            dumps.assert_called_once_with(parse_get)
        torch.testing.assert_close(result["x"].unbind(), torch.tensor([[17], [33]]).unbind())


@pytest.mark.asyncio
async def test_get_serializes_parser_once_for_linked_requests_on_one_unit(monkeypatch):
    """The local field and the link require two requests even with a single unit."""

    def parser(data, args):
        assert args == [2**70]
        return {field: [row + 1 for row in rows] for field, rows in data.items()}

    with local_storage_manager(monkeypatch, 1) as (controller, manager, _):
        meta = controller.get_metadata(["x", "y"], "train", mode="insert", batch_size=2)
        data = TensorDict({"x": torch.tensor([[1], [2]]), "y": torch.tensor([[3], [4]])}, batch_size=2)
        await manager.put_data(data, meta)
        src, dst = meta.global_indexes
        linked = BatchMeta([dst], ["train"], field_schema={"x": {}, "y": {}}, _links=[{"y": src}])
        with patch.object(cloudpickle, "dumps", wraps=cloudpickle.dumps) as dumps:
            # The oversized integer forces whole-message pickle. Only the SU decodes the local function.
            result = await manager.get_data(linked, data_parser=parser, parser_args=[2**70])
            dumps.assert_called_once_with(parser)
        assert result["x"][0].item() == 3
        assert result["y"][0].item() == 4


@pytest.mark.asyncio
async def test_storage_probe_reuses_connection_separately_from_rpc(live_storage_manager):
    controller, manager, unit, replies = live_storage_manager
    data = TensorDict({"tokens": torch.tensor([[1, 2], [3, 4]])}, batch_size=2)
    metadata = controller.get_metadata(["tokens"], "train", mode="insert", batch_size=2)
    await manager.put_data(data, metadata)
    assert (await manager._probe_storage_unit(target_storage_unit=unit.storage_unit_id))["active_keys"] == 2
    await manager.clear_data(metadata)
    assert (await manager._probe_storage_unit(target_storage_unit=unit.storage_unit_id))["active_keys"] == 0

    (written,) = replies[ZMQRequestType.PUT_DATA_RESPONSE]
    (cleared,) = replies[ZMQRequestType.CLEAR_DATA_RESPONSE]
    first_probe, second_probe = replies[ZMQRequestType.METRICS_RESPONSE]
    assert written == cleared
    assert first_probe == second_probe
    assert first_probe != cleared


@pytest.mark.asyncio
async def test_failed_storage_restore_discards_connection(live_storage_manager, tmp_path):
    _, manager, unit, replies = live_storage_manager
    checkpoint = str(tmp_path / "checkpoint")
    await manager.save_checkpoint(checkpoint)
    with pytest.raises(RuntimeError, match="Error restoring for storage unit"):
        await manager._load_single_storage_unit(str(tmp_path / "missing.pkl"), target_storage_unit=unit.storage_unit_id)
    await manager.load_checkpoint(checkpoint)
    await manager.load_checkpoint(checkpoint)

    failed, restored, reused = replies[ZMQRequestType.LOAD_STORAGE_CHECKPOINT_RESPONSE]
    assert failed == replies[ZMQRequestType.SAVE_STORAGE_CHECKPOINT_RESPONSE][0]
    assert failed != restored
    assert restored == reused


@pytest_asyncio.fixture
async def mock_async_storage_manager():
    """Create a mock AsyncSimpleStorageManager for testing."""

    # Mock storage unit infos
    storage_unit_infos = {
        "storage_0": ZMQServerInfo(
            role=Role.STORAGE,
            id="storage_0",
            ip="127.0.0.1",
            ports={"put_get_socket": 12345},
        ),
        "storage_1": ZMQServerInfo(
            role=Role.STORAGE,
            id="storage_1",
            ip="127.0.0.1",
            ports={"put_get_socket": 12346},
        ),
    }

    # Mock controller info
    controller_info = ZMQServerInfo(
        role=Role.CONTROLLER,
        id="controller_0",
        ip="127.0.0.1",
        ports={"handshake_socket": 12347},
    )

    config = {
        "zmq_info": storage_unit_infos,
    }

    # Mock the handshake process entirely to avoid ZMQ complexity
    with patch("transfer_queue.storage.managers.base.StorageManager._connect_to_controller") as mock_connect:
        # Mock the manager without actually connecting
        manager = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
        manager.storage_manager_id = "test_storage_manager"
        manager.payload_transfer = Mock(supports_direct_get=False, prepare_shard=ZmqPayloadTransfer.prepare_shard)
        manager.config = config
        manager.controller_info = controller_info
        manager.storage_unit_infos = storage_unit_infos
        manager.controller_handshake_socket = None
        manager.zmq_context = None

        # Mock essential methods
        manager._connect_to_controller = mock_connect

        yield manager


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        PayloadReply(payload={}),
        PayloadReply(payload={"x": [torch.zeros(2)]}, direct_fields=frozenset({"x"})),
        PayloadReply(payload={}, direct_fields=frozenset({"x", "other"})),
    ],
    ids=["missing", "duplicate", "unexpected"],
)
async def test_get_rejects_inconsistent_direct_completion(mock_async_storage_manager, reply):
    """A successful request must account for each field exactly once."""
    manager = mock_async_storage_manager
    manager.payload_transfer = Mock(supports_direct_get=True)
    manager._request_payload = AsyncMock(return_value=reply)
    meta = BatchMeta(
        global_indexes=[0], partition_ids=["p"], field_schema={"x": {"dtype": torch.float32, "shape": (2,)}}
    )
    with pytest.raises(ValueError, match="Inconsistent direct GET reply"):
        await manager.get_data(meta)


@pytest.mark.asyncio
async def test_no_callback_or_empty_batch_skips_serialization(mock_async_storage_manager):
    manager = mock_async_storage_manager
    manager._request_payload = AsyncMock()
    manager.notify_data_update = AsyncMock()
    data = TensorDict({"x": torch.ones(2, 1)}, batch_size=2)
    with patch.object(cloudpickle, "dumps") as dumps:
        await manager.put_data(data, BatchMeta([0, 1], ["p", "p"]))
        await manager.put_data(data[:0], BatchMeta([], []), data_parser=dict)
        dumps.assert_not_called()
    assert manager._request_payload.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("indexes", [[0, 2], [0, 1]])
@pytest.mark.parametrize("op", ["PUT", "GET", "UPDATE"])
async def test_callback_serialization_error_precedes_dispatch(mock_async_storage_manager, indexes, op):
    manager = mock_async_storage_manager
    manager._request_payload = AsyncMock()
    manager.notify_data_update = AsyncMock()
    meta = BatchMeta(global_indexes=indexes, partition_ids=["p", "p"], field_schema={"x": {}})
    data = TensorDict({"x": torch.ones(2, 1)}, batch_size=2)
    lock = Lock()

    def callback(value, *args):
        with lock:
            return value

    with pytest.raises(RuntimeError, match="Failed to serialize storage callback: TypeError"):
        if op == "PUT":
            await manager.put_data(data, meta, data_parser=callback)
        elif op == "GET":
            await manager.get_data(meta, data_parser=callback)
        else:
            await manager.update_data(meta, data, callback, {"x": {"held": [True, True]}})
    manager._request_payload.assert_not_called()
    manager.notify_data_update.assert_not_called()


def test_irregular_shards_share_byte_views_only_within_a_write():
    """One index per shard, one borrowed byte view per field, and no cross-request cache."""
    for start in (0, 100):
        source = torch.arange(start, start + 6)
        fields = {"x": source, "y": source.float()}
        batch = WriteBatch(fields)
        a = RdmaPayloadTransfer.prepare_shard(batch, [0, 1, 3])
        b = RdmaPayloadTransfer.prepare_shard(batch, [2, 4, 5])
        for name, tensor in fields.items():
            assert a[name].matrix is b[name].matrix
            assert a[name].matrix.data_ptr() == tensor.data_ptr()
        assert a["x"].indices is a["y"].indices
        assert b["x"].indices is b["y"].indices
        assert a["x"].indices.tolist() == [0, 1, 3]
        assert b["x"].indices.tolist() == [2, 4, 5]


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["PUT", "UPDATE"])
@pytest.mark.parametrize("copied", [0, 10], ids=["queued", "between-windows"])
async def test_failed_write_waits_for_borrowed_rows(mock_async_storage_manager, op, copied):
    """A caller may reuse the input immediately after a failed write, even if a row spans windows."""
    manager = mock_async_storage_manager
    manager.notify_data_update = AsyncMock()
    meta = BatchMeta([0, 2, 1, 4, 3, 5], ["train"] * 6)
    manager.payload_transfer.prepare_shard = RdmaPayloadTransfer.prepare_shard
    source = torch.arange(24, dtype=torch.uint8).view(6, 4)
    data = TensorDict({"x": source}, batch_size=6)
    expected = source[[2, 4, 5]].numpy().tobytes()
    received = bytearray(len(expected))
    paused, resume = asyncio.Event(), asyncio.Event()
    reader = None

    async def exchange(target, operation, params, *, data, **kwargs):
        nonlocal reader
        if target == "storage_0":
            await paused.wait()
            # Release the other shard only after this request has failed.
            asyncio.current_task().add_done_callback(lambda _: resume.set())
            raise RuntimeError("shard rejected")

        reader = asyncio.current_task()
        with closing(prepare_payload_plan(data)) as plan, memoryview(received) as dst:
            if copied:
                plan.write_slice(dst, 0, copied)
            paused.set()
            await resume.wait()
            plan.write_slice(dst[copied:], copied, len(dst) - copied)
        return PayloadReply(meta={"stored_shapes": _encode_stored_shapes({})})

    manager._request_payload = exchange
    with pytest.raises(RuntimeError, match="shard rejected"):
        if op == "PUT":
            await manager.put_data(data, meta)
        else:
            await manager.update_data(meta, data, torch.add, {"x": {"held": [True] * 6}})

    source.fill_(255)
    await reader
    assert received == expected
    manager.notify_data_update.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["rdma", "zmq"])
async def test_jagged_and_dense_writes_stream_only_selected_rows(mock_async_storage_manager, backend):
    """One shard has an empty sequence. The other selects batch positions 0, 1 and 3."""
    manager = mock_async_storage_manager
    manager.notify_data_update = AsyncMock(return_value=True)
    if backend == "rdma":
        manager.payload_transfer.prepare_shard = RdmaPayloadTransfer.prepare_shard
    values = torch.arange(42).reshape(14, 3)[2:]
    seq = torch.nested.nested_tensor_from_jagged(
        values, offsets=torch.tensor([1, 3, 8, 9, 12]), lengths=torch.tensor([2, 3, 0, 2])
    )
    columns = {
        "scalar": torch.arange(4),
        "dense": torch.arange(30, dtype=torch.bfloat16).reshape(5, 2, 3)[1:],
        "sliced": torch.arange(24).reshape(4, 6)[:, ::2],
    }
    data = TensorDict({"seq": seq, **columns}, batch_size=4)
    meta = BatchMeta([2, 0, 1, 4], ["train"] * 4)
    store = StorageUnitData()

    async def exchange(target, operation, params, *, data, **kwargs):
        positions = [0, 1, 3] if target == "storage_0" else [2]
        if backend == "zmq":
            request_type = ZMQRequestType.PUT_DATA if operation == Operation.PUT else ZMQRequestType.UPDATE_DATA
            message = ZMQMessage.create(request_type=request_type, sender_id="writer", body={"data": data})
            received = ZMQMessage.deserialize(message.serialize()).body["data"]
        else:
            with closing(prepare_payload_plan(data)) as plan:
                assembler = PayloadAssembler(plan.layout, expected_total_bytes=plan.total_bytes)
                scratch = memoryview(bytearray(29))
                for offset in range(0, plan.total_bytes, len(scratch)):
                    size = min(len(scratch), plan.total_bytes - offset)
                    plan.write_slice(scratch, offset, size)
                    assembler.consume_slice(scratch, offset, size)
                received = assembler.finish()
        for name, source in columns.items():
            torch.testing.assert_close(received[name], source[positions])
        indexes = params["global_indexes"]
        if operation == Operation.PUT:
            store.put_data(received, indexes)
            return PayloadReply()
        shapes = store.apply_update(indexes, received, cloudpickle.loads(params["merge_fn"]), params["merge_plan"])
        return PayloadReply(meta={"stored_shapes": _encode_stored_shapes(shapes)})

    manager._request_payload = exchange
    merge = {name: {"dtype": field.dtype, "is_non_tensor": False, "held": [False] * 4} for name, field in data.items()}
    merge["seq"]["held"] = [True, False, True, True]
    with patch.object(seq, "unbind", side_effect=AssertionError("unexpected row materialization")):
        schema = await manager.put_data(data, meta)
        updated = await manager.update_data(meta, data, lambda old, new: torch.cat([old, new]), merge)
    assert schema["seq"]["per_sample_shapes"] == [(2, 3), (3, 3), (0, 3), (2, 3)]
    assert updated["seq"]["per_sample_shapes"] == [(4, 3), (3, 3), (0, 3), (4, 3)]
    actual = store.get_data(["seq"], meta.global_indexes)["seq"]
    torch.testing.assert_close(actual, [values[1:3].repeat(2, 1), values[3:6], values[8:8], values[9:11].repeat(2, 1)])


@pytest.mark.asyncio
async def test_update_schema_preserves_mixed_fields_and_last_repeated_row(monkeypatch):
    """The last value of a repeated index determines every occurrence's shape."""
    rows = [torch.ones(n, 2, dtype=torch.bfloat16) for n in (1, 3, 4, 0)]
    data = TensorDict(
        {
            "seq": torch.nested.as_nested_tensor(rows, layout=torch.jagged),
            "scalar": torch.arange(4),
            "tag": NonTensorStack("a", "b", "c", "d"),
        },
        batch_size=4,
    )
    plan = {name: {"dtype": None, "is_non_tensor": None, "held": [False] * 4} for name in data.keys()}
    with local_storage_manager(monkeypatch, 2) as (controller, manager, _):
        meta = controller.get_metadata(list(data.keys()), "train", mode="insert", batch_size=3)
        schema = await manager.update_data(meta.select_samples([2, 1, 2, 0]), data, lambda old, new: new, plan)

    assert schema["seq"]["dtype"] == torch.bfloat16
    assert schema["seq"]["per_sample_shapes"] == [(4, 2), (3, 2), (4, 2), (0, 2)]
    assert schema["scalar"]["shape"] == ()
    assert schema["tag"]["is_non_tensor"]


def test_jagged_write_falls_back_for_unsupported_layouts():
    """A non-contiguous buffer or variable trailing dimension needs per-row views."""
    values = torch.arange(24).reshape(6, 4)
    offsets = torch.tensor([0, 2, 6])
    seq = torch.nested.nested_tensor_from_jagged(values, offsets)
    data = TensorDict(
        {
            "noncontiguous": torch.nested.nested_tensor_from_jagged(values[:, ::2], offsets),
            "transposed": seq.transpose(1, 2),
        },
        batch_size=2,
    )
    fields = prepare_write_fields(data, 2, use_jagged=True)
    for name, column in data.items():
        torch.testing.assert_close(fields[name], list(column.unbind()))


def test_empty_write_validates_size_before_skipping_fields():
    data = TensorDict({"x": torch.empty(0, 1)}, batch_size=0)
    assert prepare_write_fields(data, 0) == {}
    with pytest.raises(ValueError, match="metadata size"):
        prepare_write_fields(TensorDict({"x": torch.ones(1, 1)}, batch_size=1), 0)


@pytest.mark.asyncio
async def test_put_rejects_batch_size_mismatch_before_writing(mock_async_storage_manager):
    manager = mock_async_storage_manager
    data = TensorDict({"x": torch.ones(2, 1)}, batch_size=2)
    with patch.object(manager, "_put_to_single_storage_unit") as send:
        with pytest.raises(ValueError, match="metadata size"):
            await manager.put_data(data, BatchMeta([0], ["train"]))
        send.assert_not_called()


@pytest.mark.asyncio
async def test_async_storage_manager_mock_operations(mock_async_storage_manager):
    """Test AsyncSimpleStorageManager operations with mocked ZMQ."""
    manager = mock_async_storage_manager

    # Create test metadata using columnar API
    batch_meta = BatchMeta(
        global_indexes=[0, 1],
        partition_ids=["0", "0"],
        field_schema={
            "test_field": {
                "dtype": torch.float32,
                "shape": (2,),
                "is_nested": False,
                "is_non_tensor": False,
            }
        },
        production_status=np.ones(2, dtype=np.int8),
    )

    # Create test data
    test_data = TensorDict(
        {
            "test_field": torch.stack([torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]),
        },
        batch_size=2,
    )

    manager._put_to_single_storage_unit = AsyncMock()
    manager._get_from_single_storage_unit = AsyncMock(
        side_effect=lambda indexes, fields, **_: PayloadReply(
            payload={field: test_data[field][indexes] for field in fields}
        )
    )
    manager._clear_single_storage_unit = AsyncMock()
    manager.notify_data_update = AsyncMock()

    # Test put_data (should not raise exceptions)
    await manager.put_data(test_data, batch_meta)
    manager.notify_data_update.assert_awaited_once()

    # Test get_data
    retrieved_data = await manager.get_data(batch_meta)
    torch.testing.assert_close(torch.stack(retrieved_data["test_field"].unbind()), test_data["test_field"])

    # Test clear_data
    await manager.clear_data(batch_meta)


@pytest.mark.asyncio
async def test_async_storage_manager_error_handling():
    """Test AsyncSimpleStorageManager error handling."""

    # Mock storage unit infos
    storage_unit_infos = {
        "storage_0": ZMQServerInfo(
            role=Role.STORAGE,
            id="storage_0",
            ip="127.0.0.1",
            ports={"put_get_socket": 12345},
        ),
    }

    # Mock controller info
    controller_info = ZMQServerInfo(
        role=Role.CONTROLLER,
        id="controller_0",
        ip="127.0.0.1",
        ports={"handshake_socket": 12346},
    )

    config = {
        "zmq_info": storage_unit_infos,
    }

    # Mock ZMQ operations
    with (
        patch("transfer_queue.storage.managers.base.create_zmq_socket") as mock_create_socket,
        patch("zmq.Poller") as mock_poller,
    ):
        # Create mock socket with proper sync methods
        mock_socket = Mock()
        mock_socket.connect = Mock()  # sync method
        mock_socket.send = Mock()  # sync method
        mock_create_socket.return_value = mock_socket

        # Mock poller with sync methods
        mock_poller_instance = Mock()
        mock_poller_instance.register = Mock()  # sync method
        # Return mock socket in poll to simulate handshake response
        mock_poller_instance.poll = Mock(return_value=[(mock_socket, zmq.POLLIN)])  # sync method
        mock_poller.return_value = mock_poller_instance

        # Mock handshake response
        handshake_response = ZMQMessage.create(
            request_type=ZMQRequestType.HANDSHAKE_ACK,  # type: ignore[arg-type]
            sender_id="controller_0",
            body={"message": "Handshake successful"},
        )
        mock_socket.recv_multipart = Mock(return_value=handshake_response.serialize())

        # Create manager
        manager = AsyncSimpleStorageManager(controller_info, config)

        # Mock operations that raise exceptions
        manager._put_to_single_storage_unit = AsyncMock(side_effect=RuntimeError("Mock PUT error"))
        manager._get_from_single_storage_unit = AsyncMock(side_effect=RuntimeError("Mock GET error"))
        manager._clear_single_storage_unit = AsyncMock(side_effect=RuntimeError("Mock CLEAR error"))
        manager.notify_data_update = AsyncMock()

        # Create test metadata using columnar API
        batch_meta = BatchMeta(
            global_indexes=[0],
            partition_ids=["0"],
            field_schema={
                "test_field": {
                    "dtype": torch.float32,
                    "shape": (2,),
                    "is_nested": False,
                    "is_non_tensor": False,
                }
            },
            production_status=np.ones(1, dtype=np.int8),
        )

        # Create test data
        test_data = TensorDict(
            {
                "test_field": torch.tensor([[1.0, 2.0]]),
            },
            batch_size=1,
        )

        # Test that exceptions are properly raised
        with pytest.raises(RuntimeError, match="Mock PUT error"):
            await manager.put_data(test_data, batch_meta)

        with pytest.raises(RuntimeError, match="Mock GET error"):
            await manager.get_data(batch_meta)

        # Note: clear_data uses return_exceptions=True, so it doesn't raise exceptions directly
        # Instead, we can verify that the clear operation was attempted
        await manager.clear_data(batch_meta)  # Should not raise due to return_exceptions=True


@pytest.mark.asyncio
async def test_get_data_routes_from_hash():
    """get_data should route using global_idx % num_su (hash routing)."""
    storage_unit_infos = {
        "storage_0": ZMQServerInfo(
            role=Role.STORAGE,
            id="storage_0",
            ip="127.0.0.1",
            ports={"put_get_socket": 19010},
        ),
        "storage_1": ZMQServerInfo(
            role=Role.STORAGE,
            id="storage_1",
            ip="127.0.0.1",
            ports={"put_get_socket": 19011},
        ),
    }
    with patch("transfer_queue.storage.managers.base.StorageManager._connect_to_controller"):
        manager = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
        manager.storage_manager_id = "test_get"
        manager.storage_unit_infos = storage_unit_infos
        manager.controller_info = None
        manager.controller_handshake_socket = None
        manager.zmq_context = None

    # global_index 0,2 → storage_0 (even % 2 = 0); 1,3 → storage_1 (odd % 2 = 1)
    batch_meta = BatchMeta(
        global_indexes=[0, 1, 2, 3],
        partition_ids=["p0"] * 4,
        field_schema={"f": {"dtype": torch.float32, "shape": (2,), "is_nested": False, "is_non_tensor": False}},
        production_status=np.ones(4, dtype=np.int8),
    )

    # Mock _get_from_single_storage_unit to record which su_id and global_index were requested
    called_with: dict[str, list] = {}

    async def fake_get(global_indexes, fields, target_storage_unit=None, **kwargs):
        su = target_storage_unit
        called_with[su] = list(global_indexes)
        tensors = [torch.zeros(2) for _ in global_indexes]
        return PayloadReply(payload={"f": tensors})

    manager._get_from_single_storage_unit = fake_get

    await manager.get_data(batch_meta)

    assert "storage_0" in called_with, "storage_0 was not called by get"
    assert "storage_1" in called_with, "storage_1 was not called by get"
    assert set(called_with["storage_0"]) == {0, 2}
    assert set(called_with["storage_1"]) == {1, 3}


@pytest.mark.asyncio
async def test_get_data_sends_each_unit_the_parser_args_of_its_samples():
    manager = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
    manager.storage_manager_id = "test_get_parser"
    manager.storage_unit_infos = {
        su: ZMQServerInfo(role=Role.STORAGE, id=su, ip="127.0.0.1", ports={"put_get_socket": port})
        for su, port in (("storage_0", 19012), ("storage_1", 19013))
    }
    batch_meta = BatchMeta(
        global_indexes=[3, 0, 1, 2],
        partition_ids=["p0"] * 4,
        field_schema={"f": {"dtype": torch.float32, "shape": (2,), "is_nested": False, "is_non_tensor": False}},
        production_status=np.ones(4, dtype=np.int8),
    )
    called_with: dict[str, tuple] = {}

    async def fake_get(global_indexes, fields, target_storage_unit=None, data_parser=None, parser_args=None, **_):
        called_with[target_storage_unit] = cloudpickle.loads(data_parser)(list(global_indexes), parser_args)
        return PayloadReply(payload={"f": [torch.zeros(2) for _ in global_indexes]})

    manager._get_from_single_storage_unit = fake_get

    def parser(data, args):
        return data, args

    await manager.get_data(batch_meta, data_parser=parser, parser_args=["a", "b", "c", "d"])

    assert called_with == {"storage_0": ([0, 2], ["b", "d"]), "storage_1": ([3, 1], ["a", "c"])}


@pytest.mark.asyncio
async def test_get_data_reads_linked_field_once_from_source():
    """Rows 0 and 1 link ``prompt`` to row 2: it is read once from row 2, never from 0 or 1."""
    storage_unit_infos = {
        f"storage_{i}": ZMQServerInfo(
            role=Role.STORAGE, id=f"storage_{i}", ip="127.0.0.1", ports={"put_get_socket": 19012 + i}
        )
        for i in range(2)
    }
    with patch("transfer_queue.storage.managers.base.StorageManager._connect_to_controller"):
        manager = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
        manager.storage_manager_id = "test_get_links"
        manager.storage_unit_infos = storage_unit_infos
        manager.controller_info = None
        manager.controller_handshake_socket = None
        manager.zmq_context = None

    schema = {"dtype": torch.float32, "shape": (1,), "is_nested": False, "is_non_tensor": False}
    batch_meta = BatchMeta(
        global_indexes=[0, 1],
        partition_ids=["p0"] * 2,
        field_schema={"prompt": schema, "response": schema},
        production_status=np.ones(2, dtype=np.int8),
        _links=[{"prompt": 2}, {"prompt": 2}],
    )
    calls = []

    async def fake_get(global_indexes, fields, target_storage_unit=None, **kwargs):
        calls.append((list(global_indexes), list(fields)))
        return PayloadReply(
            payload={f: [torch.tensor([gi * 10.0 + (f == "response")]) for gi in global_indexes] for f in fields}
        )

    manager._get_from_single_storage_unit = fake_get

    result = await manager.get_data(batch_meta)

    assert sorted(calls) == [([0], ["response"]), ([1], ["response"]), ([2], ["prompt"])]
    assert [row.tolist() for row in result["prompt"].unbind()] == [[20.0], [20.0]]
    assert [row.tolist() for row in result["response"].unbind()] == [[1.0], [11.0]]


@pytest.mark.asyncio
async def test_clear_data_routes_from_hash(caplog):
    """clear_data should route using global_idx % num_su (hash routing)."""
    storage_unit_infos = {
        "storage_0": ZMQServerInfo(
            role=Role.STORAGE,
            id="storage_0",
            ip="127.0.0.1",
            ports={"put_get_socket": 19020},
        ),
        "storage_1": ZMQServerInfo(
            role=Role.STORAGE,
            id="storage_1",
            ip="127.0.0.1",
            ports={"put_get_socket": 19021},
        ),
    }
    with patch("transfer_queue.storage.managers.base.StorageManager._connect_to_controller"):
        manager = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
        manager.storage_manager_id = "test_clear"
        manager.storage_unit_infos = storage_unit_infos
        manager.controller_info = None
        manager.controller_handshake_socket = None
        manager.zmq_context = None

    # global_index 0,2 → storage_0 (even); 1,3 → storage_1 (odd)
    batch_meta = BatchMeta(
        global_indexes=[0, 1, 2, 3],
        partition_ids=["p0"] * 4,
        field_schema={"f": {"dtype": torch.float32, "shape": (2,), "is_nested": False, "is_non_tensor": False}},
        production_status=np.ones(4, dtype=np.int8),
    )

    called_with: dict[str, list] = {}

    async def fake_clear(global_indexes, target_storage_unit=None, **kwargs):
        called_with[target_storage_unit] = list(global_indexes)

    manager._clear_single_storage_unit = fake_clear

    await manager.clear_data(batch_meta)

    assert set(called_with.get("storage_0", [])) == {0, 2}
    assert set(called_with.get("storage_1", [])) == {1, 3}

    # A failed unit is logged, not raised, and the other units are still cleared.
    called_with.clear()

    async def fail_on_storage_1(global_indexes, target_storage_unit=None, **kwargs):
        called_with[target_storage_unit] = list(global_indexes)
        if target_storage_unit == "storage_1":
            raise RuntimeError("unit timeout")

    manager._clear_single_storage_unit = fail_on_storage_1
    with caplog.at_level(logging.ERROR):
        await manager.clear_data(batch_meta)

    assert set(called_with) == {"storage_0", "storage_1"}
    failures = [record.message for record in caplog.records if "Failed to clear" in record.message]
    assert len(failures) == 1
    assert "2 samples" in failures[0] and "storage_1" in failures[0] and "unit timeout" in failures[0]


@pytest.mark.asyncio
async def test_hash_routing_stable_across_batch_sizes():
    """Hash routing must produce the same SU assignment regardless of batch size.

    Put 10 samples in one batch vs two batches of 5 — each global_idx must route
    to the same SU in both cases.
    """
    storage_unit_infos = {
        "storage_0": ZMQServerInfo(
            role=Role.STORAGE,
            id="storage_0",
            ip="127.0.0.1",
            ports={"put_get_socket": 19030},
        ),
        "storage_1": ZMQServerInfo(
            role=Role.STORAGE,
            id="storage_1",
            ip="127.0.0.1",
            ports={"put_get_socket": 19031},
        ),
    }
    with patch("transfer_queue.storage.managers.base.StorageManager._connect_to_controller"):
        manager = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
        manager.storage_manager_id = "test_hash_batch"
        manager.storage_unit_infos = storage_unit_infos
        manager.controller_info = None
        manager.controller_handshake_socket = None
        manager.zmq_context = None

    all_indexes = list(range(10))
    full_routing = manager._group_by_hash(all_indexes)

    # Build per-index mapping from the full-batch result
    idx_to_su_full: dict[int, str] = {}
    for su_id, group in full_routing.items():
        for gi in group.global_indexes:
            idx_to_su_full[gi] = su_id

    # Route as two batches of 5
    batch_a_routing = manager._group_by_hash(all_indexes[:5])
    batch_b_routing = manager._group_by_hash(all_indexes[5:])

    idx_to_su_split: dict[int, str] = {}
    for su_id, group in batch_a_routing.items():
        for gi in group.global_indexes:
            idx_to_su_split[gi] = su_id
    for su_id, group in batch_b_routing.items():
        for gi in group.global_indexes:
            idx_to_su_split[gi] = su_id

    assert idx_to_su_full == idx_to_su_split, (
        f"Routing differs between full batch and split batches:\n  full:  {idx_to_su_full}\n  split: {idx_to_su_split}"
    )

    # Verify RoutingGroup carries correct batch_positions alongside global_indexes
    for su_id, group in full_routing.items():
        assert len(group.global_indexes) == len(group.batch_positions)
        for gi, pos in zip(group.global_indexes, group.batch_positions, strict=False):
            assert all_indexes[pos] == gi


@pytest.mark.asyncio
async def test_hash_routing_stable_reversed_order():
    """Hash routing must produce the same SU assignment regardless of key order.

    Forward order [0..9] and reversed order [9..0] must yield identical routing.
    """
    storage_unit_infos = {
        "storage_0": ZMQServerInfo(
            role=Role.STORAGE,
            id="storage_0",
            ip="127.0.0.1",
            ports={"put_get_socket": 19040},
        ),
        "storage_1": ZMQServerInfo(
            role=Role.STORAGE,
            id="storage_1",
            ip="127.0.0.1",
            ports={"put_get_socket": 19041},
        ),
    }
    with patch("transfer_queue.storage.managers.base.StorageManager._connect_to_controller"):
        manager = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
        manager.storage_manager_id = "test_hash_order"
        manager.storage_unit_infos = storage_unit_infos
        manager.controller_info = None
        manager.controller_handshake_socket = None
        manager.zmq_context = None

    forward = list(range(10))
    reversed_indexes = list(reversed(forward))

    routing_fwd = manager._group_by_hash(forward)
    routing_rev = manager._group_by_hash(reversed_indexes)

    # Build per-index mapping
    def _to_idx_map(routing):
        m = {}
        for su_id, group in routing.items():
            for gi in group.global_indexes:
                m[gi] = su_id
        return m

    assert _to_idx_map(routing_fwd) == _to_idx_map(routing_rev), "Hash routing should be order-independent"


class TestWriteBatch:
    """Select rows from the supported write field types."""

    @pytest.mark.parametrize("positions", [[1], [0, 2], [0, 2, 4]])
    def test_regular_tensor_slice(self, positions):
        """Positive strides use a view even when the transport can gather indexed rows."""
        source = torch.arange(10).view(5, 2)
        result = RdmaPayloadTransfer.prepare_shard(WriteBatch({"x": source}), positions)["x"]
        torch.testing.assert_close(result, source[positions])
        assert result.data_ptr() == source[positions[0]].data_ptr()

    @pytest.mark.parametrize("positions", [[0, 2, 3], [3, 1, 0], [2, 1, 0]])
    def test_irregular_tensor_fallback(self, positions):
        """Without indexed writes, irregular or reversed positions produce a dense shard."""
        source = torch.arange(8).view(4, 2)
        result = ZmqPayloadTransfer.prepare_shard(WriteBatch({"x": source}), positions)["x"]
        torch.testing.assert_close(result, source[positions])
        assert result.is_contiguous()

    def test_non_tensor_stack(self):
        nts = NonTensorStack("a", "b", "c")
        result = ZmqPayloadTransfer.prepare_shard(WriteBatch({"x": nts}), [1, 2])["x"]
        assert isinstance(result, NonTensorStack)
        assert result.tolist() == ["b", "c"]

    def test_list(self):
        data = [{"x": 1}, {"x": 2}, {"x": 3}]
        result = ZmqPayloadTransfer.prepare_shard(WriteBatch({"x": data}), [0, 2])["x"]
        assert result == [{"x": 1}, {"x": 3}]

    def test_numpy_array(self):
        arr = np.array([10, 20, 30])
        result = ZmqPayloadTransfer.prepare_shard(WriteBatch({"x": arr}), [0, 2])["x"]
        np.testing.assert_array_equal(result, np.array([10, 30]))

    def test_empty_positions_raises_error(self):
        with pytest.raises(ValueError, match="No positions specified"):
            ZmqPayloadTransfer.prepare_shard(WriteBatch({"x": torch.arange(3)}), [])


class TestPackFieldValues:
    """Test _pack_field_values static method packing logic."""

    def test_uniform_tensors_to_nested(self):
        """Same-shape tensors → nested tensor (default)."""
        values = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
        result = AsyncSimpleStorageManager._pack_field_values(values)  # type: ignore[attr-defined]
        assert isinstance(result, torch.Tensor)
        assert result.is_nested

    def test_variable_length_tensors_to_nested(self):
        """Different-shape tensors → nested tensor."""
        values = [torch.tensor([1.0]), torch.tensor([2.0, 3.0])]
        result = AsyncSimpleStorageManager._pack_field_values(values)  # type: ignore[attr-defined]
        assert isinstance(result, torch.Tensor)
        assert result.is_nested

    def test_non_tensors_to_nontensorstack(self):
        """Non-tensor values → NonTensorStack."""
        values = ["hello", "world"]
        result = AsyncSimpleStorageManager._pack_field_values(values)  # type: ignore[attr-defined]
        assert isinstance(result, NonTensorStack)
        assert result.tolist() == ["hello", "world"]

    def test_mixed_tensors_and_none_to_nontensorstack(self):
        """Mixed tensor + None values should stay as NonTensorStack (no nested tensor)."""
        t0 = torch.tensor([1.0, 2.0])
        t2 = torch.tensor([3.0, 4.0])
        values = [t0, None, t2]

        result = AsyncSimpleStorageManager._pack_field_values(values)  # type: ignore[attr-defined]

        assert isinstance(result, NonTensorStack)
        unpacked = result.tolist()
        assert len(unpacked) == 3
        assert torch.equal(unpacked[0], t0)
        assert unpacked[1] is None
        assert torch.equal(unpacked[2], t2)

    def test_all_none_to_nontensorstack(self):
        """All-None values should be preserved in NonTensorStack."""
        values = [None, None]

        result = AsyncSimpleStorageManager._pack_field_values(values)  # type: ignore[attr-defined]

        assert isinstance(result, NonTensorStack)
        assert result.tolist() == [None, None]


@pytest.mark.asyncio
async def test_get_data_parses_a_linked_field_on_its_source_unit_once_per_distinct_arg():
    manager = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
    manager.storage_manager_id = "test_parser_links"
    manager.storage_unit_infos = {
        su: ZMQServerInfo(role=Role.STORAGE, id=su, ip="127.0.0.1", ports={"put_get_socket": port})
        for su, port in (("storage_0", 19014), ("storage_1", 19015))
    }
    non_tensor = {"dtype": None, "shape": None, "is_nested": False, "is_non_tensor": True}
    # The linking rows are odd, so on storage_1; their public source 4 is on storage_0.
    batch_meta = BatchMeta(
        global_indexes=[1, 3, 5, 7],
        partition_ids=["p0"] * 4,
        field_schema={"images": non_tensor, "response": non_tensor},
        production_status=np.ones(4, dtype=np.int8),
        _links=[{"images": 4}] * 4,
    )
    tensor_arg = torch.tensor([1])
    parser_args = [[0], [1], [0], tensor_arg]
    requests = []

    async def fake_get(global_indexes, fields, target_storage_unit=None, data_parser=None, parser_args=None, **_):
        requests.append((target_storage_unit, list(global_indexes), list(fields), parser_args))
        rows = list(zip(global_indexes, parser_args, strict=True))
        return PayloadReply(payload={f: [f"{f}_{gi}_{arg}" for gi, arg in rows] for f in fields})

    manager._get_from_single_storage_unit = fake_get

    def parser(data, args):
        return data

    data = await manager.get_data(batch_meta, data_parser=parser, parser_args=parser_args)

    assert sorted(requests, key=lambda r: r[0]) == [
        ("storage_0", [4, 4, 4], ["images"], [[0], [1], tensor_arg]),
        ("storage_1", [1, 3, 5, 7], ["response"], parser_args),
    ]
    assert list(data["images"]) == ["images_4_[0]", "images_4_[1]", "images_4_[0]", f"images_4_{tensor_arg}"]
    assert list(data["response"]) == [f"response_{gi}_{arg}" for gi, arg in zip([1, 3, 5, 7], parser_args, strict=True)]


def test_parser_arg_identity_shares_only_equal_plain_args():
    assert _parser_arg_identity([0, 2], 0) == _parser_arg_identity([0, 2], 1)
    assert _parser_arg_identity(None, 0) == _parser_arg_identity(None, 1)
    assert _parser_arg_identity([0, 2], 0) != _parser_arg_identity((0, 2), 1)
    assert _parser_arg_identity(1, 0) != _parser_arg_identity(True, 1)
    assert _parser_arg_identity(1, 0) != _parser_arg_identity(1.0, 1)
    assert _parser_arg_identity(torch.tensor([0]), 0) != _parser_arg_identity(torch.tensor([0]), 1)
    assert _parser_arg_identity([torch.tensor([0])], 0) != _parser_arg_identity([torch.tensor([0])], 1)


@pytest.mark.asyncio
async def test_get_data_reads_the_fields_a_row_links_to_one_source_together():
    manager = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
    manager.storage_manager_id = "test_links_by_source"
    manager.storage_unit_infos = {
        su: ZMQServerInfo(role=Role.STORAGE, id=su, ip="127.0.0.1", ports={"put_get_socket": port})
        for su, port in (("storage_0", 19016), ("storage_1", 19017))
    }
    non_tensor = {"dtype": None, "shape": None, "is_nested": False, "is_non_tensor": True}
    # Rows 1 and 3 link prompt and length to source 4; row 5 links them to sources 4 and 6.
    batch_meta = BatchMeta(
        global_indexes=[1, 3, 5],
        partition_ids=["p0"] * 3,
        field_schema={"prompt": non_tensor, "length": non_tensor},
        production_status=np.ones(3, dtype=np.int8),
        _links=[{"prompt": 4, "length": 4}, {"prompt": 4, "length": 4}, {"prompt": 4, "length": 6}],
    )
    requests = []

    async def fake_get(global_indexes, fields, target_storage_unit=None, data_parser=None, parser_args=None, **_):
        requests.append((list(global_indexes), sorted(fields)))
        return PayloadReply(payload={f: [f"{f}_{gi}" for gi in global_indexes] for f in fields})

    manager._get_from_single_storage_unit = fake_get

    def parser(data, args):
        return data

    data = await manager.get_data(batch_meta, data_parser=parser)

    assert sorted(requests) == [([4], ["length", "prompt"]), ([4], ["prompt"]), ([6], ["length"])]
    assert list(data["prompt"]) == ["prompt_4"] * 3
    assert list(data["length"]) == ["length_4", "length_4", "length_6"]
