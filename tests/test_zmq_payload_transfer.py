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

"""End-to-end contract, concurrency, fault-isolation, and write-safety tests for ZmqPayloadTransfer."""

import asyncio
import errno
import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import Event, Lock
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest
import torch
import zmq.asyncio
from omegaconf import OmegaConf
from tensordict import TensorDict

from transfer_queue.metadata import BatchMeta
from transfer_queue.storage.exceptions import StorageKeyNotFoundError
from transfer_queue.storage.managers import simple_storage_manager as ssm
from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager, StorageUnitTimeout
from transfer_queue.storage.payload_transfer import (
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    RequestHeader,
    StorageRejected,
    TransferError,
    WriteShard,
    ZmqPayloadTransfer,
)
from transfer_queue.storage.payload_transfer import zmq as zmq_transfer
from transfer_queue.storage.payload_transfer.zmq import KEY_NOT_FOUND_MARKER
from transfer_queue.storage.simple_storage import (
    SimpleStorageUnit,
    StorageUnitData,
)
from transfer_queue.utils.enum_utils import Role
from transfer_queue.utils.perf_utils import IntervalPerfMonitor
from transfer_queue.utils.serial_utils import PackedTensorList
from transfer_queue.utils.tensor_utils import JaggedColumn
from transfer_queue.utils.zmq_utils import (
    STORAGE_MANAGER_IDENTITY_PREFIX,
    ZMQMessage,
    ZMQRequestType,
    ZMQServerInfo,
    ZMQSocketPool,
    create_zmq_socket,
    format_zmq_address,
    get_free_port,
)


@asynccontextmanager
async def _running_zmq_transfer(monkeypatch):
    """Start one local SimpleStorageUnit and a ZmqPayloadTransfer client sharing a ZMQSocketPool."""
    monkeypatch.setattr("transfer_queue.storage.simple_storage.get_node_ip_address", lambda: "127.0.0.1")
    unit = SimpleStorageUnit.__ray_metadata__.modified_class({})
    context = zmq.asyncio.Context()
    pool = ZMQSocketPool(context, f"{STORAGE_MANAGER_IDENTITY_PREFIX}{uuid4().hex[:8]}", "put_get_socket", timeout=3)
    client = ZmqPayloadTransfer(owner_id="test-manager", pool=pool)
    try:
        yield client, unit.get_payload_peer_info(), unit
    finally:
        client.shutdown()
        pool.close()
        context.term()
        unit.shutdown()


def test_payload_peer_info_is_opaque_in_omegaconf_and_compact_in_logs():
    """PayloadPeerInfo avoids OmegaConf ${...} interpolation and summarizes binary descriptors."""
    conf = OmegaConf.create({}, flags={"allow_objects": True})
    raw_descriptor = b"\x02\x00\x1f\xa4" * 1024
    peers = {
        "su_str": PayloadPeerInfo("custom", "endpoint-${unclosed"),
        "su_bin": PayloadPeerInfo("nixl", raw_descriptor),
    }
    conf.payload_peers = peers

    assert conf.payload_peers["su_str"] == PayloadPeerInfo("custom", "endpoint-${unclosed")
    assert conf.payload_peers["su_bin"].address == raw_descriptor
    rendered = f"TransferQueue config: {conf}"
    assert "<4096 bytes>" in rendered
    assert len(rendered) < 256


def _get_response(payload):
    server = ZmqPayloadTransfer(owner_id="unit")
    server.listen(handle=lambda header, data: PayloadReply(payload=payload))
    request = ZMQMessage.create(request_type=ZMQRequestType.GET_DATA, sender_id="reader", body={})
    return server.handle_request(request)


def test_get_sends_only_the_adjacent_slice_without_a_copy():
    width = 128 * 1024 // 4
    batch = torch.arange(8 * width, dtype=torch.float32).view(8, width)
    rows = list(batch[2:6].unbind())
    frames = _get_response({"x": rows, "text": ["a", "b", "c", "d"]}).serialize()
    assert len(frames) == 2
    assert frames[1].nbytes == 4 * batch[0].nbytes
    data = ZMQMessage.deserialize(frames).body["data"]
    assert data["x"][0].data_ptr() == batch[2].data_ptr()
    assert data["text"] == ["a", "b", "c", "d"]
    torch.testing.assert_close(data["x"], rows)


def test_get_does_not_merge_distinct_storages_sharing_base_pointer():
    """Rows from separate from_numpy storages at the same base pointer must not trigger out-of-bounds as_strided."""
    width = 32 * 1024  # 128 KiB per row (> 64 KiB mean cat limit)
    arr = np.arange(4 * width, dtype=np.float32)
    rows = [
        torch.from_numpy(arr[:width]),
        torch.from_numpy(arr)[width : 2 * width],
        torch.from_numpy(arr)[2 * width : 3 * width],
        torch.from_numpy(arr)[3 * width : 4 * width],
    ]
    assert rows[0].untyped_storage().data_ptr() == rows[1].untyped_storage().data_ptr()
    assert rows[0].untyped_storage() is not rows[1].untyped_storage()
    frames = _get_response({"x": rows}).serialize()
    assert len(frames) == 1 + len(rows)
    data = ZMQMessage.deserialize(frames).body["data"]
    torch.testing.assert_close(data["x"], rows)


@pytest.mark.parametrize(
    "rows",
    [
        [torch.tensor(i) for i in range(4)],
        [torch.empty(0, i) for i in range(4)],
        [torch.ones(2, 3).t(), torch.empty(0), torch.arange(6.0)[::2], torch.tensor(1.0)],
        [torch.full((i,), i, dtype=torch.bfloat16) for i in range(4)],
        [torch.tensor([True, False]) for _ in range(4)],
    ],
)
def test_get_packs_tensor_columns_without_changing_the_payload(rows):
    payload = {"x": rows}
    frames = _get_response(payload).serialize()
    assert payload["x"] is rows
    assert len(frames) == 2
    data = ZMQMessage.deserialize(frames).body["data"]
    assert isinstance(data["x"], list)
    torch.testing.assert_close(data["x"], rows)


def test_get_packs_each_field_independently_and_respects_copy_limits(monkeypatch):
    limit = 12 * 1024
    batch = torch.zeros((6, limit), dtype=torch.uint8)
    batch[:, 0] = torch.arange(6)
    selected = [batch[i] for i in (4, 1, 1, 3)]
    too_large = [batch[0, :1]] * 3 + [torch.zeros(96 * 1024 + 1, dtype=batch.dtype)]
    payload = {"large": too_large, "fits": selected, "over_budget": selected, "adjacent": list(batch[:4])}
    monkeypatch.setattr(zmq_transfer, "_MAX_CAT_REPLY_BYTES", 4 * limit)
    frames = _get_response(payload).serialize()
    assert len(frames) == 1 + 4 + 1 + 4 + 1
    data = ZMQMessage.deserialize(frames).body["data"]
    torch.testing.assert_close(data, payload)
    data["fits"][1][0] = 99
    assert data["fits"][2][0].item() == 1


@pytest.mark.parametrize("sizes,packed", [([64] * 4, True), ([128, 32, 32, 32], True), ([96, 33] * 2, False)])
def test_scattered_get_limits_mean_bytes_per_row(sizes, packed):
    rows = [torch.full((size * 1024,), i, dtype=torch.uint8) for i, size in enumerate(sizes)]
    frames = _get_response({"x": rows}).serialize()
    assert len(frames) == 1 + (1 if packed else len(rows))
    torch.testing.assert_close(ZMQMessage.deserialize(frames).body["data"]["x"], rows)


@pytest.mark.parametrize("rows", [1, 2, 3])
def test_small_get_keeps_per_row_frames(rows):
    batch = torch.arange(rows * 4).view(rows, 4)
    payload = {"adjacent": list(batch), "reverse": list(reversed(batch.unbind()))}
    frames = _get_response(payload).serialize()
    assert len(frames) == 1 + 2 * rows
    torch.testing.assert_close(ZMQMessage.deserialize(frames).body["data"], payload)


def test_get_skips_packing_when_no_consecutive_rows_fit_one_frame(monkeypatch):
    monkeypatch.setattr(PackedTensorList, "FRAME_BYTES", 8)
    no_savings = list(torch.arange(12, dtype=torch.int16).view(4, 3).unbind())
    no_savings_reply = _get_response({"x": no_savings})
    assert no_savings_reply.body["data"]["x"] is no_savings
    no_savings_frames = no_savings_reply.serialize()
    assert len(no_savings_frames) == 1 + len(no_savings)
    torch.testing.assert_close(ZMQMessage.deserialize(no_savings_frames).body["data"]["x"], no_savings)

    flat = torch.arange(10, dtype=torch.int16)
    merges_first_pair = list(flat.split([3, 1, 3, 3]))
    merged_frames = _get_response({"x": merges_first_pair}).serialize()
    assert len(merged_frames) == 1 + 3
    torch.testing.assert_close(ZMQMessage.deserialize(merged_frames).body["data"]["x"], merges_first_pair)


def test_get_skips_unsupported_fields_and_writes_keep_the_per_row_codec():
    t = torch.ones(2)
    payload = {
        "empty": [],
        "single": [t],
        "batch": t,
        "missing": [t, t, None, t],
        "mixed": [t, t, t, t.long()],
        "numpy": [t.numpy()] * 4,
        "sparse": [t.to_sparse()] * 4,
    }
    data = _get_response(payload).body["data"]
    torch.testing.assert_close(data, payload)
    for operation in (ZMQRequestType.PUT_DATA, ZMQRequestType.UPDATE_DATA):
        request = ZMQMessage.create(request_type=operation, sender_id="writer", body={"data": {"x": [t] * 4}})
        assert len(request.serialize()) == 5


@pytest.mark.asyncio
async def test_payload_roundtrip_dense_nested_and_object_fields(monkeypatch):
    async with _running_zmq_transfer(monkeypatch) as (client, peer_info, unit):
        assert unit.get_bootstrap_info() == (unit.get_zmq_server_info(), peer_info)
        put = RequestHeader(Operation.PUT, {"global_indexes": [10, 2]})
        payload = {
            "dense": torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32),
            "ragged": [torch.tensor([10, 20]), torch.tensor([30, 40, 50])],
            "text": ["first", "second"],
        }
        put_reply = await client.request(peer_info, put, send=WriteShard.full(payload))
        assert put_reply.payload is None
        assert put_reply.wire_bytes > 0

        update = RequestHeader(
            Operation.UPDATE,
            {
                "global_indexes": [2],
                "merge_fn": lambda old, new: torch.cat([old, new]),
                "merge_plan": {"ragged": {"held": [True], "dtype": torch.int64, "is_non_tensor": False}},
            },
        )
        update_reply = await client.request(peer_info, update, send=WriteShard.full({"ragged": [torch.tensor([60])]}))
        assert update_reply.payload is None
        assert ssm._STORED_SHAPES_DECODER.decode(update_reply.meta["stored_shapes"]) == {"ragged": ("int64", [(4,)])}

        # Read in reversed sample order and verify earlier tensor views survive later writes.
        get = RequestHeader(Operation.GET, {"global_indexes": [2, 10], "fields": ["dense", "ragged", "text"]})
        get_reply = await client.request(peer_info, get)
        assert get_reply.wire_bytes > 0
        data = get_reply.payload
        assert data is not None
        held_view = data["ragged"][0][1:3]
        torch.testing.assert_close(
            data["dense"],
            [torch.tensor([4, 5, 6], dtype=torch.int32), torch.tensor([1, 2, 3], dtype=torch.int32)],
        )
        torch.testing.assert_close(data["ragged"][0], torch.tensor([30, 40, 50, 60]))
        torch.testing.assert_close(data["ragged"][1], torch.tensor([10, 20]))
        assert data["text"] == ["second", "first"]

        await client.request(
            peer_info,
            RequestHeader(Operation.PUT, {"global_indexes": [2]}),
            send=WriteShard.full({"ragged": [torch.tensor([99])]}),
        )
        torch.testing.assert_close(held_view, torch.tensor([40, 50]))
        assert unit._arrivals_by_op["GET_DATA"] == 1


@pytest.mark.asyncio
async def test_payload_parsers_and_missing_key_preserve_connection_health(monkeypatch):
    async with _running_zmq_transfer(monkeypatch) as (client, peer_info, unit):

        def scale_put(fields):
            fields["tokens"] = [t * 2 for t in fields["tokens"]]
            return fields

        await client.request(
            peer_info,
            RequestHeader(Operation.PUT, {"global_indexes": [0, 1], "data_parser": scale_put}),
            send=WriteShard.full({"tokens": [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])]}),
        )

        def slice_get(fields, limits):
            fields["tokens"] = [t[:n] for t, n in zip(fields["tokens"], limits, strict=True)]
            return fields

        parsed = (
            await client.request(
                peer_info,
                RequestHeader(
                    Operation.GET,
                    {"global_indexes": [1, 0], "fields": ["tokens"], "data_parser": slice_get, "parser_args": [2, 1]},
                ),
            )
        ).payload
        assert parsed is not None
        torch.testing.assert_close(parsed["tokens"][0], torch.tensor([8, 10]))
        torch.testing.assert_close(parsed["tokens"][1], torch.tensor([2]))

        def broken_parser(_fields):
            raise AssertionError()

        with pytest.raises(StorageRejected, match="AssertionError"):
            await client.request(
                peer_info,
                RequestHeader(Operation.PUT, {"global_indexes": [3], "data_parser": broken_parser}),
                send=WriteShard.full({"tokens": [torch.tensor([1])]}),
            )

        unit.storage_data.clear([1])
        with pytest.raises(StorageRejected) as missing:
            await client.request(peer_info, RequestHeader(Operation.GET, {"global_indexes": [1], "fields": ["tokens"]}))
        assert missing.value.missing_key is True

        surviving = (
            await client.request(peer_info, RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["tokens"]}))
        ).payload
        assert surviving is not None
        torch.testing.assert_close(surviving["tokens"][0], torch.tensor([2, 4, 6]))


@pytest.mark.asyncio
async def test_cancelled_request_isolates_late_reply_from_next_request():
    """Cancelling an in-flight ZMQ request discards its socket so its late reply never reaches the next caller."""
    context = zmq.asyncio.Context()
    ip = "127.0.0.1"
    port = get_free_port(ip=ip)
    router = create_zmq_socket(context, zmq.ROUTER, ip)
    router.bind(format_zmq_address(ip, port))
    info = ZMQServerInfo(role=Role.STORAGE, id="unit", ip=ip, ports={"put_get_socket": port})
    peer_info = PayloadPeerInfo("zmq", info)
    pool = ZMQSocketPool(context, f"{STORAGE_MANAGER_IDENTITY_PREFIX}cancel", "put_get_socket", timeout=3, maxsize=1)
    client = ZmqPayloadTransfer(owner_id="manager", pool=pool)

    first_arrived = asyncio.Event()
    allow_late_reply = asyncio.Event()

    async def serve_two():
        frames = await router.recv_multipart(copy=False)
        first_identity = frames[0]
        first_arrived.set()
        await allow_late_reply.wait()
        stale = ZMQMessage.create(
            request_type=ZMQRequestType.GET_DATA_RESPONSE,
            sender_id="unit",
            body={"data": {"text": ["stale-late-reply"]}},
        ).serialize()
        await router.send_multipart([first_identity, *stale], copy=False)

        second_frames = await router.recv_multipart(copy=False)
        second_identity = second_frames[0]
        fresh = ZMQMessage.create(
            request_type=ZMQRequestType.GET_DATA_RESPONSE,
            sender_id="unit",
            body={"data": {"text": ["fresh-reply"]}},
        ).serialize()
        await router.send_multipart([second_identity, *fresh], copy=False)

    server = asyncio.create_task(serve_two())
    try:
        first_task = asyncio.create_task(
            client.request(peer_info, RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["text"]}))
        )
        await asyncio.wait_for(first_arrived.wait(), timeout=2)
        first_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_task

        allow_late_reply.set()
        reply = await asyncio.wait_for(
            client.request(peer_info, RequestHeader(Operation.GET, {"global_indexes": [1], "fields": ["text"]})),
            timeout=2,
        )
        assert reply.payload == {"text": ["fresh-reply"]}
        await asyncio.wait_for(server, timeout=2)
    finally:
        server.cancel()
        client.shutdown()
        pool.close()
        router.close(linger=0)
        context.term()


@pytest.mark.asyncio
async def test_queued_puts_do_not_serialize_before_socket_lease(monkeypatch):
    """Queued writers wait on the pool semaphore before materializing contiguous copies."""
    info = ZMQServerInfo(role=Role.STORAGE, id="unit", ip="127.0.0.1", ports={"put_get_socket": 5555})
    peer_info = PayloadPeerInfo("zmq", info)
    send_entered, release_send = asyncio.Event(), asyncio.Event()
    serialized_count = 0
    original_serialize = ZMQMessage.serialize

    def counting_serialize(msg):
        nonlocal serialized_count
        serialized_count += 1
        return original_serialize(msg)

    async def blocked_send(_frames, **_kwargs):
        send_entered.set()
        await release_send.wait()

    socket = MagicMock(closed=False)
    socket.send_multipart = AsyncMock(side_effect=blocked_send)
    socket.recv_multipart = AsyncMock(
        return_value=ZMQMessage.create(
            request_type=ZMQRequestType.PUT_DATA_RESPONSE, sender_id="unit", body={}
        ).serialize()
    )
    pool = ZMQSocketPool(MagicMock(), "manager", "put_get_socket", maxsize=1)
    monkeypatch.setattr(pool, "_connect", MagicMock(return_value=socket))
    client = ZmqPayloadTransfer(owner_id="manager", pool=pool)

    batch_tensor = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    strided_view = batch_tensor[::2]
    assert not strided_view.is_contiguous()

    try:
        with patch.object(ZMQMessage, "serialize", counting_serialize):
            tasks = [
                asyncio.create_task(
                    client.request(
                        peer_info,
                        RequestHeader(Operation.PUT, {"global_indexes": [i]}),
                        send=WriteShard.full({"x": strided_view}),
                    )
                )
                for i in range(4)
            ]
            await asyncio.wait_for(send_entered.wait(), timeout=2)
            await asyncio.sleep(0.01)
            assert serialized_count == 1
            release_send.set()
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=2)
            assert serialized_count == 4
    finally:
        client.shutdown()
        pool.close()


def _in_memory_unit() -> SimpleStorageUnit:
    """Construct a socket-free SimpleStorageUnit for direct _handle_payload testing."""
    unit_cls = SimpleStorageUnit.__ray_metadata__.modified_class
    unit = unit_cls.__new__(unit_cls)
    unit.storage_unit_id = "unit"
    unit.storage_data = StorageUnitData()
    unit._storage_lock = Lock()
    unit._requests_arrived = 0
    unit._arrivals_by_op = {}
    unit._metrics = None
    unit._perf_monitor = IntervalPerfMonitor("unit")
    return unit


@pytest.mark.asyncio
async def test_missing_key_wire_compatibility_both_directions(monkeypatch):
    """Preserve [TQKeyNotFound] wire compatibility between old and new clients/storage units."""
    info = ZMQServerInfo(role=Role.STORAGE, id="unit", ip="127.0.0.1", ports={"put_get_socket": 5555})
    peer_info = PayloadPeerInfo("zmq", info)

    unregistered = ZmqPayloadTransfer(owner_id="unit")
    unregistered_reply = unregistered.handle_request(
        ZMQMessage.create(
            request_type=ZMQRequestType.GET_DATA,
            sender_id="client",
            body={"fields": ["x"], "global_indexes": [0]},
        )
    )
    assert unregistered_reply.request_type == ZMQRequestType.GET_ERROR
    assert "not registered" in unregistered_reply.body["message"]

    unit = _in_memory_unit()
    unit.storage_data.put_data({"x": [torch.tensor([1])]}, [99])
    server_transfer = ZmqPayloadTransfer(owner_id="unit")
    server_transfer.listen(handle=unit._handle_payload)
    raw_reply = server_transfer.handle_request(
        ZMQMessage.create(
            request_type=ZMQRequestType.GET_DATA,
            sender_id="old-client",
            body={"fields": ["x"], "global_indexes": [0]},
        )
    )
    assert raw_reply.request_type == ZMQRequestType.GET_ERROR
    assert raw_reply.body["message"].startswith(f"[{KEY_NOT_FOUND_MARKER}] ")

    legacy_reply = ZMQMessage.create(
        request_type=ZMQRequestType.GET_ERROR,
        sender_id="unit",
        body={"message": f"[{KEY_NOT_FOUND_MARKER}] Failed to get data from storage unit id #unit, detail: key 0"},
    ).serialize()
    socket = MagicMock(closed=False)
    socket.send_multipart = AsyncMock()
    socket.recv_multipart = AsyncMock(return_value=legacy_reply)
    pool = ZMQSocketPool(MagicMock(), "manager", "put_get_socket", maxsize=1)
    monkeypatch.setattr(pool, "_connect", MagicMock(return_value=socket))
    client = ZmqPayloadTransfer(owner_id="manager", pool=pool)
    try:
        with pytest.raises(StorageRejected) as caught:
            await client.request(peer_info, RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["x"]}))
        assert caught.value.missing_key is True
        assert KEY_NOT_FOUND_MARKER not in str(caught.value)
    finally:
        client.shutdown()
        pool.close()


@pytest.mark.parametrize("error", [AssertionError(), KeyError("k")])
def test_parser_rejection_preserves_exception_type(error):
    unit = _in_memory_unit()
    parser = MagicMock(side_effect=error)
    header = RequestHeader(Operation.PUT, {"global_indexes": [0], "data_parser": parser})
    with pytest.raises(StorageRejected, match=type(error).__name__):
        unit._handle_payload(header, {"text": ["value"]})


@pytest.mark.parametrize("metrics_enabled", [False, True])
def test_storage_observability_without_zmq_dispatch(monkeypatch, metrics_enabled):
    from transfer_queue.metrics import TQMetricsExporter

    monkeypatch.setattr("transfer_queue.storage.simple_storage.get_node_ip_address", lambda: "127.0.0.1")
    unit = SimpleStorageUnit.__ray_metadata__.modified_class({})
    if metrics_enabled:
        unit._metrics = TQMetricsExporter(role="storage")
    try:
        handle = unit.payload_transfer._handle
        handle(RequestHeader(Operation.PUT, {"global_indexes": [0]}), {"value": [torch.tensor([1])]})
        reply = handle(RequestHeader(Operation.GET, {"global_indexes": [0], "fields": ["value"]}), None)
        assert reply.payload is not None
        torch.testing.assert_close(reply.payload["value"][0], torch.tensor([1]))
        with pytest.raises(StorageRejected) as missing:
            handle(RequestHeader(Operation.GET, {"global_indexes": [99], "fields": ["value"]}), None)
        assert missing.value.missing_key is True
        with pytest.raises(StorageRejected) as real_error:
            handle(
                RequestHeader(Operation.PUT, {"global_indexes": [1], "data_parser": MagicMock(side_effect=ValueError)}),
                {"value": [torch.tensor([2])]},
            )
        assert real_error.value.missing_key is False
        assert unit._requests_arrived == 4
        assert unit._arrivals_by_op == {"PUT_DATA": 2, "GET_DATA": 2}
        if metrics_enabled:
            assert unit._metrics.request_total.labels(op_type="GET_DATA")._value.get() == 2
            assert unit._metrics.request_errors_total.labels(op_type="GET_DATA")._value.get() == 0
            assert unit._metrics.request_errors_total.labels(op_type="PUT_DATA")._value.get() == 1
            hist = unit._metrics.request_duration.labels(op_type="GET_DATA")
            assert sum(bucket.get() for bucket in hist._buckets) == 2
        else:
            assert unit._perf_monitor.success_counts["GET_DATA"] == 2
            assert unit._perf_monitor.success_counts["PUT_DATA"] == 2
    finally:
        unit.shutdown()


def test_storage_handler_allows_concurrent_admin_while_parser_runs(monkeypatch):
    monkeypatch.setattr("transfer_queue.storage.simple_storage.get_node_ip_address", lambda: "127.0.0.1")
    unit = SimpleStorageUnit.__ray_metadata__.modified_class({})
    try:
        handle = unit.payload_transfer._handle
        handle(
            RequestHeader(Operation.PUT, {"global_indexes": [0, 1]}),
            {"value": [torch.tensor([1]), torch.tensor([2])]},
        )

        parser_entered, release_parser = Event(), Event()

        def slow_get_parser(data, _args):
            parser_entered.set()
            assert release_parser.wait(5)
            return {"value": [v + 10 for v in data["value"]]}

        with ThreadPoolExecutor(max_workers=4) as executor:
            slow_get = executor.submit(
                handle,
                RequestHeader(
                    Operation.GET, {"global_indexes": [0], "fields": ["value"], "data_parser": slow_get_parser}
                ),
                None,
            )
            assert parser_entered.wait(5)

            concurrent_put = executor.submit(
                handle,
                RequestHeader(Operation.PUT, {"global_indexes": [2]}),
                {"value": [torch.tensor([3])]},
            )
            concurrent_clear = executor.submit(
                unit._handle_storage_request,
                ZMQMessage.create(
                    request_type=ZMQRequestType.CLEAR_DATA, sender_id="manager", body={"global_indexes": [1]}
                ),
            )
            concurrent_put.result(timeout=2)
            assert concurrent_clear.result(timeout=2).request_type == ZMQRequestType.CLEAR_DATA_RESPONSE
            metrics_reply = executor.submit(unit._handle_get_metrics).result(timeout=2)
            assert metrics_reply.body["active_keys"] == 2

            release_parser.set()
            parsed = slow_get.result(timeout=2).payload
            assert parsed is not None
            torch.testing.assert_close(parsed["value"][0], torch.tensor([11]))
    finally:
        unit.shutdown()


def test_unit_drains_dispatched_work_before_stopping_worker():
    transfer = ZmqPayloadTransfer(owner_id="unit")
    entered, release, stop_worker = Event(), Event(), Event()
    storage = MagicMock()

    def handle(header, data):
        entered.set()
        assert release.wait(5)
        return PayloadReply(payload={"text": ["done"]})

    transfer.listen(handle=handle)
    request = ZMQMessage.create(request_type=ZMQRequestType.GET_DATA, sender_id="manager", body={})
    unit_class = SimpleStorageUnit.__ray_metadata__.modified_class
    with ThreadPoolExecutor(max_workers=3) as threads:
        first = threads.submit(transfer.handle_request, request)
        assert entered.wait(5)
        shutdown = threads.submit(
            unit_class._shutdown_resources,
            stop_worker,
            None,
            None,
            None,
            payload_transfer=transfer,
            storage_data=storage,
        )
        try:
            assert transfer._closed.wait(5)
            assert not stop_worker.is_set()
            storage.close.assert_not_called()
            late = threads.submit(transfer.handle_request, request)
        finally:
            release.set()
        assert first.result(timeout=5).body["data"] == {"text": ["done"]}
        assert late.result(timeout=5).request_type == ZMQRequestType.GET_ERROR
        shutdown.result(timeout=5)

    assert stop_worker.is_set()
    storage.close.assert_called_once_with()
    assert transfer.handle_request(request).request_type == ZMQRequestType.GET_ERROR


def test_storage_listen_callback_does_not_retain_owner(monkeypatch):
    monkeypatch.setattr("transfer_queue.storage.simple_storage.get_node_ip_address", lambda: "127.0.0.1")
    unit = SimpleStorageUnit.__ray_metadata__.modified_class({})
    transfer = unit.payload_transfer
    handle = transfer._handle
    unit.shutdown()
    ref = weakref.ref(unit)
    del unit
    gc.collect()
    assert ref() is None
    assert handle is not None


@pytest.mark.asyncio
async def test_put_with_corrupt_ack_does_not_overwrite_subsequent_write(monkeypatch):
    """A committed PUT whose ACK fails to decode must not replay over a newer write."""
    monkeypatch.setattr("transfer_queue.storage.simple_storage.get_node_ip_address", lambda: "127.0.0.1")
    unit = SimpleStorageUnit.__ray_metadata__.modified_class({})
    peer = unit.get_zmq_server_info()
    socket = MagicMock(closed=False)
    send_calls = 0

    async def send_and_interleave_newer_write(frames, **_kwargs):
        nonlocal send_calls
        send_calls += 1
        applied = unit.payload_transfer.handle_request(ZMQMessage.deserialize(frames))
        assert applied.request_type == ZMQRequestType.PUT_DATA_RESPONSE
        unit.storage_data.put_data({"text": ["B"]}, [0])

    socket.send_multipart = AsyncMock(side_effect=send_and_interleave_newer_write)
    socket.recv_multipart = AsyncMock(return_value=[b""])

    pool = ZMQSocketPool(MagicMock(), "manager", "put_get_socket", maxsize=1)
    monkeypatch.setattr(pool, "_connect", MagicMock(return_value=socket))
    manager = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
    manager.storage_manager_id = "manager"
    manager.storage_unit_infos = {peer.id: peer}
    manager._payload_peers = {peer.id: unit.get_payload_peer_info()}
    manager.payload_transfer = ZmqPayloadTransfer(owner_id="manager", pool=pool)
    manager.notify_data_update = AsyncMock()
    manager._diagnose_storage_unit = AsyncMock(return_value="diagnosis")

    metadata = BatchMeta(
        global_indexes=[0],
        partition_ids=["0"],
        field_schema={"text": {"dtype": None, "shape": None, "is_nested": False, "is_non_tensor": True}},
        production_status=np.ones(1, dtype=np.int8),
    )
    data = TensorDict({"text": np.array(["A"], dtype=object)}, batch_size=1)
    try:
        with patch.object(ssm, "TQ_SIMPLE_STORAGE_MAX_ATTEMPTS", 3), pytest.raises(RuntimeError):
            await manager.put_data(data, metadata)

        assert send_calls == 1
        assert unit.storage_data.get_data(["text"], [0])["text"] == ["B"]
        manager.notify_data_update.assert_not_awaited()
        manager._diagnose_storage_unit.assert_not_awaited()
        socket.close.assert_called_once_with(linger=0)
    finally:
        manager.payload_transfer.shutdown()
        pool.close()
        unit.shutdown()


@pytest.mark.asyncio
async def test_zmq_fault_classification_distinguishes_transient_and_deterministic_errors(monkeypatch):
    info = ZMQServerInfo(role=Role.STORAGE, id="unit", ip="127.0.0.1", ports={"put_get_socket": 5555})
    peer_info = PayloadPeerInfo("zmq", info)

    reusable_then_corrupt = MagicMock(closed=False)
    reusable_then_corrupt.send_multipart = AsyncMock()
    reusable_then_corrupt.recv_multipart = AsyncMock(
        side_effect=[
            ZMQMessage.create(
                request_type=ZMQRequestType.PUT_GET_ERROR,
                sender_id="unit",
                body={"message": "undecodable request: AttributeError: custom class"},
            ).serialize(),
            [b""],
        ]
    )
    healthy = MagicMock(closed=False)
    healthy.send_multipart = AsyncMock()
    healthy.recv_multipart = AsyncMock(
        return_value=ZMQMessage.create(
            request_type=ZMQRequestType.PUT_DATA_RESPONSE,
            sender_id="unit",
            body={},
        ).serialize()
    )

    pool = ZMQSocketPool(MagicMock(), "manager", "put_get_socket", maxsize=1)
    monkeypatch.setattr(
        pool,
        "_connect",
        MagicMock(
            side_effect=[
                zmq.ZMQError(errno.EMFILE),
                zmq.ZMQError(errno.EINVAL),
                zmq.ZMQError(zmq.ETERM),
                reusable_then_corrupt,
                healthy,
            ]
        ),
    )
    client = ZmqPayloadTransfer(owner_id="manager", pool=pool)
    header = RequestHeader(Operation.PUT, {"global_indexes": [0]})
    try:
        with pytest.raises(TransferError) as emfile_err:
            await client.request(peer_info, header, send=WriteShard.full({"text": ["input"]}))
        assert emfile_err.value.transient is True

        for _ in range(4):
            with pytest.raises(TransferError) as det_err:
                await client.request(peer_info, header, send=WriteShard.full({"text": ["input"]}))
            assert det_err.value.transient is False

        reply = await asyncio.wait_for(
            client.request(peer_info, header, send=WriteShard.full({"text": ["input"]})), timeout=2
        )
        assert reply.payload is None
    finally:
        client.shutdown()
        pool.close()


@pytest.mark.asyncio
async def test_update_lost_reply_is_not_replayed_through_payload_adapter(monkeypatch):
    monkeypatch.setattr("transfer_queue.storage.simple_storage.get_node_ip_address", lambda: "127.0.0.1")
    unit = SimpleStorageUnit.__ray_metadata__.modified_class({})
    unit.storage_data.put_data({"value": [torch.tensor([1])]}, [0])
    peer = unit.get_zmq_server_info()
    socket = MagicMock(closed=False)
    applied = []

    async def send(frames, **kwargs):
        applied.append(unit.payload_transfer.handle_request(ZMQMessage.deserialize(frames)))

    socket.send_multipart = AsyncMock(side_effect=send)
    socket.recv_multipart = AsyncMock(side_effect=zmq.Again())
    pool = ZMQSocketPool(MagicMock(), "manager", "put_get_socket", maxsize=1)
    monkeypatch.setattr(pool, "_connect", MagicMock(return_value=socket))
    manager = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
    manager.storage_manager_id = "manager"
    manager.storage_unit_infos = {peer.id: peer}
    manager._payload_peers = {peer.id: unit.get_payload_peer_info()}
    manager.payload_transfer = ZmqPayloadTransfer(owner_id="manager", pool=pool)
    manager._diagnose_storage_unit = AsyncMock(return_value="diagnosis")
    merge = MagicMock(side_effect=lambda old, new: torch.cat([old, new]))
    try:
        with pytest.raises(StorageUnitTimeout):
            await manager._update_to_single_storage_unit(
                [0],
                WriteShard.full({"value": [torch.tensor([2])]}),
                ssm._encode_callback(merge),
                {"value": {"held": [True], "dtype": torch.int64, "is_non_tensor": False}},
                peer.id,
            )
        assert len(applied) == 1
        assert applied[0].request_type == ZMQRequestType.UPDATE_DATA_RESPONSE
        torch.testing.assert_close(unit.storage_data.get_data(["value"], [0])["value"][0], torch.tensor([1, 2]))
        socket.send_multipart.assert_awaited_once()
        manager._diagnose_storage_unit.assert_awaited_once()
        socket.close.assert_called_once_with(linger=0)
    finally:
        manager.payload_transfer.shutdown()
        pool.close()
        unit.shutdown()


@pytest.mark.asyncio
async def test_shutdown_aborts_queued_puts_without_churning_healthy_socket(monkeypatch):
    """Queued PUTs rejected after shutdown() must not send data or destroy/recreate healthy pooled sockets."""
    monkeypatch.setattr("transfer_queue.storage.simple_storage.get_node_ip_address", lambda: "127.0.0.1")
    unit = SimpleStorageUnit.__ray_metadata__.modified_class({})
    peer_info = unit.get_payload_peer_info()
    first_sending, release_first = asyncio.Event(), asyncio.Event()
    sent_frames = 0

    async def gated_send(frames, **_kwargs):
        nonlocal sent_frames
        sent_frames += 1
        first_sending.set()
        await release_first.wait()
        reply = unit.payload_transfer.handle_request(ZMQMessage.deserialize(frames))
        assert reply.request_type == ZMQRequestType.PUT_DATA_RESPONSE

    socket = MagicMock(closed=False)
    socket.send_multipart = AsyncMock(side_effect=gated_send)
    socket.recv_multipart = AsyncMock(
        return_value=ZMQMessage.create(
            request_type=ZMQRequestType.PUT_DATA_RESPONSE, sender_id=unit.storage_unit_id, body={}
        ).serialize()
    )
    pool = ZMQSocketPool(MagicMock(), "manager", "put_get_socket", maxsize=1)
    connect_mock = MagicMock(return_value=socket)
    monkeypatch.setattr(pool, "_connect", connect_mock)
    client = ZmqPayloadTransfer(owner_id="manager", pool=pool)
    try:
        first_put = asyncio.create_task(
            client.request(
                peer_info,
                RequestHeader(Operation.PUT, {"global_indexes": [0]}),
                send=WriteShard.full({"text": ["first"]}),
            )
        )
        await asyncio.wait_for(first_sending.wait(), timeout=2)

        queued_puts = [
            asyncio.create_task(
                client.request(
                    peer_info,
                    RequestHeader(Operation.PUT, {"global_indexes": [idx]}),
                    send=WriteShard.full({"text": ["queued"]}),
                )
            )
            for idx in range(1, 33)
        ]
        await asyncio.sleep(0.01)
        assert sent_frames == 1

        client.shutdown()
        release_first.set()
        await asyncio.wait_for(first_put, timeout=2)

        for task in queued_puts:
            with pytest.raises(TransferError) as caught:
                await asyncio.wait_for(task, timeout=2)
            assert caught.value.transient is False

        assert sent_frames == 1
        assert connect_mock.call_count == 1
        socket.close.assert_not_called()
        assert unit.storage_data.get_data(["text"], [0])["text"] == ["first"]
        with pytest.raises(StorageKeyNotFoundError):
            unit.storage_data.get_data(["text"], [1])
    finally:
        client.shutdown()
        pool.close()
        unit.shutdown()


@pytest.mark.asyncio
async def test_invalid_zmq_endpoint_port_fails_once_without_retry_or_diagnosis():
    """libzmq EINVAL on a malformed endpoint (e.g. port -1) fails immediately without retries or probing."""
    context = zmq.asyncio.Context()
    bad_info = ZMQServerInfo(role=Role.STORAGE, id="bad_unit", ip="127.0.0.1", ports={"put_get_socket": -1})
    pool = ZMQSocketPool(context, f"{STORAGE_MANAGER_IDENTITY_PREFIX}einval", "put_get_socket", timeout=1, maxsize=1)
    connect_spy = MagicMock(wraps=pool._connect)
    pool._connect = connect_spy  # type: ignore[method-assign]

    manager = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
    manager.storage_manager_id = "manager"
    manager.storage_unit_infos = {"bad_unit": bad_info}
    manager._payload_peers = {"bad_unit": PayloadPeerInfo("zmq", bad_info)}
    manager.payload_transfer = ZmqPayloadTransfer(owner_id="manager", pool=pool)
    manager.notify_data_update = AsyncMock()
    manager._diagnose_storage_unit = AsyncMock(return_value="diagnosis")

    metadata = BatchMeta(
        global_indexes=[0],
        partition_ids=["0"],
        field_schema={"text": {"dtype": None, "shape": None, "is_nested": False, "is_non_tensor": True}},
        production_status=np.ones(1, dtype=np.int8),
    )
    data = TensorDict({"text": np.array(["A"], dtype=object)}, batch_size=1)
    try:
        with patch.object(ssm, "TQ_SIMPLE_STORAGE_MAX_ATTEMPTS", 3), pytest.raises(RuntimeError) as caught:
            await manager.put_data(data, metadata)

        assert isinstance(caught.value.__cause__, TransferError)
        assert caught.value.__cause__.transient is False
        assert connect_spy.call_count == 1
        manager._diagnose_storage_unit.assert_not_awaited()
    finally:
        manager.payload_transfer.shutdown()
        pool.close()
        context.term()


@pytest.mark.asyncio
async def test_request_validates_send_arguments_locally():
    info = ZMQServerInfo(role=Role.STORAGE, id="unit", ip="127.0.0.1", ports={"put_get_socket": 5555})
    peer_info = PayloadPeerInfo("zmq", info)
    pool = MagicMock()
    client = ZmqPayloadTransfer(owner_id="manager", pool=pool)
    with pytest.raises(ValueError, match="does not accept send"):
        await client.request(
            peer_info, RequestHeader(Operation.GET, {"fields": ["x"]}), send=WriteShard.full({"x": [1]})
        )
    for write_op in (Operation.PUT, Operation.UPDATE):
        with pytest.raises(ValueError, match="requires send"):
            await client.request(peer_info, RequestHeader(write_op, {"global_indexes": [0]}))
    pool.alease.assert_not_called()


@pytest.mark.asyncio
async def test_large_multiframe_get_exceeding_1024_frames_round_trips(monkeypatch):
    """NumPy rows retain one frame each even when tensor columns can be packed."""
    num_samples = 512
    indexes = list(range(num_samples))
    payload = {
        "input_ids": list(np.arange(num_samples * 4, dtype=np.int64).reshape(num_samples, 4)),
        "weights": list(np.linspace(0.0, 1.0, num_samples * 4, dtype=np.float32).reshape(num_samples, 4)),
    }

    async with _running_zmq_transfer(monkeypatch) as (client, peer_info, unit):
        await client.request(
            peer_info, RequestHeader(Operation.PUT, {"global_indexes": indexes}), send=WriteShard.full(payload)
        )
        get = RequestHeader(Operation.GET, {"global_indexes": indexes, "fields": list(payload)})
        with patch.object(unit, "_send_multipart_reply", wraps=unit._send_multipart_reply) as send:
            reply = await client.request(peer_info, get)
        assert len(send.call_args.args[-1]) == 1025

    assert reply.payload is not None
    for field, values in payload.items():
        np.testing.assert_array_equal(reply.payload[field], values)


@pytest.mark.asyncio
async def test_packed_get_returns_writable_rows_independent_of_storage(monkeypatch):
    payload = {"dense": torch.arange(18).view(6, 3), "ragged": [torch.arange(i + 1) for i in range(6)]}
    put = RequestHeader(Operation.PUT, {"global_indexes": list(range(6))})
    get = RequestHeader(Operation.GET, {"global_indexes": [1, 2, 3, 4], "fields": list(payload)})
    async with _running_zmq_transfer(monkeypatch) as (client, peer_info, unit):
        await client.request(peer_info, put, send=WriteShard.full(payload))
        with patch.object(unit, "_send_multipart_reply", wraps=unit._send_multipart_reply) as send:
            first = await client.request(peer_info, get)
        assert len(send.call_args.args[-1]) == 3
        assert first.payload is not None
        for rows in first.payload.values():
            rows[0].fill_(-1)
        second = await client.request(peer_info, get)

    assert second.payload is not None
    for name, values in payload.items():
        torch.testing.assert_close(second.payload[name], list(values[1:5]))
        assert first.payload[name][0][0].item() == -1


@pytest.mark.asyncio
async def test_get_returns_caller_owned_writable_numpy_arrays(monkeypatch):
    """GET replies return caller-owned, writable NumPy arrays that survive packing into NonTensorStack."""
    items = [np.arange(3, dtype=np.int64), np.arange(4, dtype=np.int64)]

    async with _running_zmq_transfer(monkeypatch) as (client, peer_info, _unit):
        await client.request(
            peer_info,
            RequestHeader(Operation.PUT, {"global_indexes": [0, 1]}),
            send=WriteShard.full({"arr": items}),
        )
        first = await client.request(
            peer_info,
            RequestHeader(Operation.GET, {"global_indexes": [0, 1], "fields": ["arr"]}),
        )
        assert first.payload is not None
        packed = TensorDict(
            {"arr": AsyncSimpleStorageManager._pack_field_values(first.payload["arr"])},
            batch_size=2,
        )
        assert packed["arr"][0].flags.writeable
        packed["arr"][0][0] = 99

        # Mutating the client's returned array must not affect what the storage unit holds.
        second = await client.request(
            peer_info,
            RequestHeader(Operation.GET, {"global_indexes": [0, 1], "fields": ["arr"]}),
        )

    assert second.payload is not None
    assert second.payload["arr"][0][0] == 0
    assert packed["arr"][0][0] == 99


@pytest.mark.asyncio
@pytest.mark.parametrize("jagged", [False, True])
async def test_zmq_put_preserves_independent_row_storages_for_checkpoint_and_clear(monkeypatch, tmp_path, jagged):
    """ZMQ PUT keeps per-row storages independent so pickle checkpoints do not bloat and clear frees memory."""
    num_rows = 64
    row_elems = 4096  # 16 KiB per row (float32), 1 MiB total
    rows = [torch.full((row_elems - (i % 4),), float(i), dtype=torch.float32) for i in range(num_rows)]
    total_raw_bytes = sum(r.nbytes for r in rows)
    column = JaggedColumn.from_nested(torch.nested.as_nested_tensor(rows, layout=torch.jagged)) if jagged else rows
    assert column is not None
    ckpt_path = tmp_path / "unit.ckpt"

    async with _running_zmq_transfer(monkeypatch) as (client, peer_info, unit):
        await client.request(
            peer_info,
            RequestHeader(Operation.PUT, {"global_indexes": list(range(num_rows))}),
            send=WriteShard.full({"ragged": column}),
        )
        unit.storage_data.save_checkpoint(ckpt_path, unit.storage_unit_id)
        # If rows shared one packed storage, plain pickle would duplicate the 1 MiB buffer 64x (~64 MiB).
        assert ckpt_path.stat().st_size < 2 * total_raw_bytes

        restored = StorageUnitData()
        restored.load_checkpoint(ckpt_path)
        restored_rows = restored.get_data(["ragged"], list(range(num_rows)))["ragged"]
        torch.testing.assert_close(restored_rows, rows)
        restored_storage_bytes = sum(r.untyped_storage().nbytes() for r in restored_rows)
        assert restored_storage_bytes < 2 * total_raw_bytes

        # Clearing 63 of 64 rows must leave only the surviving row's storage (~16 KiB, not 1 MiB).
        unit.storage_data.clear(list(range(1, num_rows)))
        survivor = unit.storage_data.get_data(["ragged"], [0])["ragged"][0]
        assert survivor.untyped_storage().nbytes() == rows[0].nbytes
