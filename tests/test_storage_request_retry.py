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

"""Storage-unit fault classification, retry, and timeout-diagnosis tests."""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import torch
import zmq
from tensordict import TensorDict

from transfer_queue.metadata import BatchMeta
from transfer_queue.storage.exceptions import StorageKeyNotFoundError
from transfer_queue.storage.managers import simple_storage_manager as ssm
from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager, StorageUnitTimeout
from transfer_queue.storage.payload_transfer import (
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    StorageRejected,
    TransferError,
    TransferTimeout,
    WriteShard,
    ZmqPayloadTransfer,
)
from transfer_queue.utils import common
from transfer_queue.utils.enum_utils import Role
from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType, ZMQServerInfo


def _manager(with_unit: bool = True, transfer: MagicMock | None = None) -> AsyncSimpleStorageManager:
    manager = AsyncSimpleStorageManager.__new__(AsyncSimpleStorageManager)
    manager.storage_manager_id = "TQ_STORAGE_test"
    manager.storage_unit_infos = {}
    manager._payload_peers = {}
    manager.config = {}
    if with_unit:
        info = ZMQServerInfo(
            role=Role.STORAGE,
            id="unit_a",
            ip="10.0.0.7",
            ports={"put_get_socket": 5555},
        )
        manager.storage_unit_infos["unit_a"] = info
        manager._payload_peers["unit_a"] = PayloadPeerInfo("test", "endpoint")
    if transfer is not None:
        transfer.prepare_shard = ZmqPayloadTransfer.prepare_shard
        manager.payload_transfer = transfer
    manager.close = lambda: None
    return manager


def _single_sample_batch() -> tuple[TensorDict, BatchMeta]:
    metadata = BatchMeta(
        global_indexes=[0],
        partition_ids=["0"],
        field_schema={"input_ids": {"dtype": torch.int64, "shape": (2,), "is_nested": False, "is_non_tensor": False}},
        production_status=np.ones(1, dtype=np.int8),
    )
    return TensorDict({"input_ids": torch.zeros(1, 2, dtype=torch.int64)}, batch_size=1), metadata


class _SocketLease:
    def __init__(self, socket):
        self.socket = socket

    async def __aenter__(self):
        return self.socket

    async def __aexit__(self, *_args):
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation, error, expected",
    [
        (Operation.GET, TransferTimeout("timed out", wire_bytes=1024), StorageUnitTimeout),
        (Operation.PUT, TransferError("backend failed", transient=False), RuntimeError),
        (Operation.GET, StorageRejected("key missing", missing_key=True), StorageKeyNotFoundError),
        (Operation.PUT, StorageRejected("write rejected"), RuntimeError),
        (Operation.GET, asyncio.CancelledError(), asyncio.CancelledError),
    ],
)
async def test_payload_failure_maps_to_public_exception_types(operation, error, expected):
    transfer = MagicMock(request=AsyncMock(side_effect=error))
    manager = _manager(transfer=transfer)
    with (
        patch.object(manager, "_diagnose_storage_unit", AsyncMock(return_value="diagnosis")),
        pytest.raises(expected) as caught,
    ):
        await manager._request_payload(
            "unit_a",
            operation,
            {"global_indexes": [0]},
            data=None if operation == Operation.GET else WriteShard.full({"value": [1]}),
            max_attempts=1,
        )
    assert type(caught.value) is expected
    if expected is not asyncio.CancelledError:
        assert "unit_a" in str(caught.value)
        assert caught.value.__cause__ is error


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted", [False, True])
async def test_controller_notification_returns_ack_status(accepted):
    manager = _manager()
    manager.controller_info = MagicMock(id="controller")
    socket = MagicMock()
    socket.send_multipart = AsyncMock()
    socket.recv_multipart = AsyncMock(
        return_value=ZMQMessage.create(
            request_type=ZMQRequestType.NOTIFY_DATA_UPDATE_ACK,
            sender_id="controller",
            body={"success": accepted},
        ).serialize()
    )
    manager.notify_pool = MagicMock()
    manager.notify_pool.alease.return_value = _SocketLease(socket)

    assert await manager._notify_and_wait([b"request"]) is accepted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ack, published, warns",
    [
        (True, True, False),
        (None, False, False),  # no ACK in time: the outcome is unknown, so the put is not failed
        (False, False, True),
    ],
)
async def test_notify_publishes_or_tolerates_ack(ack, published, warns, caplog):
    manager = _manager()
    manager.controller_info = MagicMock(id="controller")
    manager._notify_loop = asyncio.get_running_loop()
    manager._notify_and_wait = AsyncMock(return_value=ack)

    with caplog.at_level(logging.WARNING):
        assert await manager.notify_data_update("p", [0, 1], {}) is published
    assert ("no longer exists" in caplog.text) is warns


@pytest.mark.asyncio
async def test_notify_raises_on_request_error_without_waiting_for_timeout():
    manager = _manager()
    manager.controller_info = MagicMock(id="controller")
    manager._notify_loop = asyncio.get_running_loop()
    socket = MagicMock()
    socket.send_multipart = AsyncMock()
    error = ZMQMessage.create(
        request_type=ZMQRequestType.REQUEST_ERROR,
        sender_id="controller",
        body={"success": False, "message": "Field 'x' dtype mismatch"},
    )
    socket.recv_multipart = AsyncMock(side_effect=[error.serialize(), TimeoutError("no further reply")])
    manager.notify_pool = MagicMock()
    manager.notify_pool.alease.return_value = _SocketLease(socket)

    with pytest.raises(RuntimeError, match="Field 'x' dtype mismatch"):
        await manager.notify_data_update("p", [0], {})
    socket.recv_multipart.assert_awaited_once()
    socket.close.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, data_parser, expected_attempts, expect_diagnose",
    [
        (TransferTimeout("no answer"), None, 3, True),
        (TransferTimeout("no answer"), lambda data: data, 1, True),
        (TransferError("socket open failed", transient=True), None, 3, False),
        (TransferError("socket open failed", transient=True), lambda data: data, 1, False),
        (TransferError("corrupt ack", transient=False), None, 1, False),
        (TransferError("undecodable request", transient=False), None, 1, False),
        (StorageRejected("capacity exceeded"), None, 1, False),
    ],
)
async def test_put_retries_transient_failures_without_a_parser_and_diagnoses_only_timeouts(
    error, data_parser, expected_attempts, expect_diagnose
):
    transfer = MagicMock(request=AsyncMock(side_effect=error))
    manager = _manager(transfer=transfer)
    manager.notify_data_update = AsyncMock()
    diagnose = AsyncMock(return_value="diagnosis")
    data, metadata = _single_sample_batch()
    expected_exc = StorageUnitTimeout if isinstance(error, TransferTimeout) else RuntimeError

    with (
        patch.object(ssm, "TQ_SIMPLE_STORAGE_MAX_ATTEMPTS", 3),
        patch.object(manager, "_diagnose_storage_unit", diagnose),
        pytest.raises(expected_exc),
    ):
        await manager.put_data(data, metadata, data_parser=data_parser)

    assert transfer.request.await_count == expected_attempts
    assert diagnose.await_count == (1 if expect_diagnose else 0)
    manager.notify_data_update.assert_not_awaited()


_HELD_INPUT_IDS = {"input_ids": {"dtype": torch.int64, "is_non_tensor": False, "held": [True]}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, data_parser, expected_attempts, expect_diagnose",
    [
        (TransferTimeout("no answer"), None, 3, True),
        (TransferTimeout("no answer"), lambda data, args: data, 1, True),
        (TransferError("ZMQMessageDecodeError: corrupt payload", transient=False), None, 1, False),
    ],
)
async def test_get_retries_only_transient_failures_without_a_parser(
    error, data_parser, expected_attempts, expect_diagnose
):
    transfer = MagicMock(request=AsyncMock(side_effect=error))
    manager = _manager(transfer=transfer)
    diagnose = AsyncMock(return_value="diagnosis")
    _, metadata = _single_sample_batch()
    expected_exc = StorageUnitTimeout if isinstance(error, TransferTimeout) else RuntimeError

    with (
        patch.object(ssm, "TQ_SIMPLE_STORAGE_MAX_ATTEMPTS", 3),
        patch.object(manager, "_diagnose_storage_unit", diagnose),
        pytest.raises(expected_exc),
    ):
        await manager.get_data(metadata, data_parser=data_parser)

    assert transfer.request.await_count == expected_attempts
    assert diagnose.await_count == (1 if expect_diagnose else 0)


@pytest.mark.asyncio
async def test_transient_put_and_get_failures_recover_without_diagnosis():
    transfer = MagicMock(
        request=AsyncMock(
            side_effect=[
                TransferTimeout("dropped SYN during put"),
                PayloadReply(),
                TransferError("socket open failed", transient=True),
                PayloadReply(payload={"input_ids": [torch.tensor([7, 8])]}),
            ]
        )
    )
    manager = _manager(transfer=transfer)
    manager.notify_data_update = AsyncMock(return_value=True)
    diagnose = AsyncMock(return_value="diagnosis")
    data, metadata = _single_sample_batch()

    with (
        patch.object(ssm, "TQ_SIMPLE_STORAGE_MAX_ATTEMPTS", 3),
        patch.object(manager, "_diagnose_storage_unit", diagnose),
    ):
        await manager.put_data(data, metadata)
        result = await manager.get_data(metadata)

    assert transfer.request.await_count == 4
    first, retry = transfer.request.await_args_list[:2]
    assert first.kwargs["send"] is retry.kwargs["send"]
    torch.testing.assert_close(first.kwargs["send"].fields["input_ids"], data["input_ids"])
    diagnose.assert_not_awaited()
    torch.testing.assert_close(result["input_ids"].unbind()[0], torch.tensor([7, 8]))


@pytest.mark.asyncio
async def test_update_reports_controller_rejection_after_storage_commit():
    manager = _manager(transfer=MagicMock())
    manager._update_to_single_storage_unit = AsyncMock(return_value={"input_ids": ("int64", [(3,)])})
    manager.notify_data_update = AsyncMock(return_value=False)
    values, metadata = _single_sample_batch()

    with pytest.raises(RuntimeError, match="Storage update committed.*do not retry"):
        await manager.update_data(metadata, values, lambda old, new: torch.cat([old, new]), _HELD_INPUT_IDS)

    manager._update_to_single_storage_unit.assert_awaited_once()
    manager.notify_data_update.assert_awaited_once()

    manager.notify_data_update = AsyncMock(side_effect=RuntimeError("Controller failed to record written data: dtype"))
    with pytest.raises(RuntimeError, match="Storage update committed.*notification failed.*dtype.*do not retry"):
        await manager.update_data(metadata, values, lambda old, new: torch.cat([old, new]), _HELD_INPUT_IDS)


@pytest.mark.asyncio
async def test_update_timeout_is_not_retried_or_published_but_is_diagnosed():
    transfer = MagicMock(request=AsyncMock(side_effect=TransferTimeout("outcome unknown")))
    manager = _manager(transfer=transfer)
    manager.notify_data_update = AsyncMock()
    diagnose = AsyncMock(return_value="diagnosis")
    values, metadata = _single_sample_batch()

    with (
        patch.object(ssm, "TQ_SIMPLE_STORAGE_MAX_ATTEMPTS", 3),
        patch.object(manager, "_diagnose_storage_unit", diagnose),
        pytest.raises(StorageUnitTimeout),
    ):
        await manager.update_data(metadata, values, lambda old, new: torch.cat([old, new]), _HELD_INPUT_IDS)

    transfer.request.assert_awaited_once()
    diagnose.assert_awaited_once()
    manager.notify_data_update.assert_not_awaited()


@pytest.mark.asyncio
async def test_nonpositive_max_attempts_still_executes_once_and_logs_context_once(caplog):
    transfer = MagicMock(request=AsyncMock(side_effect=TransferTimeout("timed out")))
    manager = _manager(transfer=transfer)

    with (
        patch.object(manager, "_diagnose_storage_unit", AsyncMock(return_value="diagnosis")),
        caplog.at_level(logging.ERROR),
        pytest.raises(StorageUnitTimeout),
    ):
        await manager._request_payload(
            "unit_a",
            Operation.GET,
            {"global_indexes": [0, 1, 2, 3], "fields": ["input_ids"]},
            max_attempts=0,
        )

    transfer.request.assert_awaited_once()
    message = next(record.message for record in caplog.records if "failed after" in record.message)
    assert "samples=4 fields=['input_ids']" in message
    assert message.count("unit_a") == message.count("10.0.0.7:5555") == 1


@pytest.mark.parametrize(
    "elapsed, payload_bytes, should_log",
    [(0.01, 2**20, False), (0.01, 512 * 2**20, True), (6.0, 2**20, True)],
)
def test_log_heavy_operation_thresholds(caplog, elapsed, payload_bytes, should_log):
    with caplog.at_level(logging.WARNING):
        common.log_heavy_operation("TQ_STORAGE_test", "put", elapsed, payload_bytes, "samples=4")

    assert bool(caplog.records) is should_log
    if should_log:
        assert "serialized_mb=" in caplog.records[0].message


@pytest.mark.asyncio
@pytest.mark.parametrize("wire_bytes, level", [(64, logging.WARNING), (512 * 2**20, logging.ERROR)])
async def test_successful_requests_skip_diagnostics_when_not_logged(caplog, wire_bytes, level):
    transfer = MagicMock(request=AsyncMock(return_value=PayloadReply(wire_bytes=wire_bytes)))
    manager = _manager(transfer=transfer)
    with caplog.at_level(level, logger=common.logger.name), patch.object(manager, "_describe_storage_unit") as describe:
        await manager._request_payload(
            "unit_a", Operation.PUT, {"global_indexes": [0]}, data=WriteShard.full({"value": [1]})
        )
        await manager._request_payload("unit_a", Operation.GET, {"global_indexes": [0], "fields": ["value"]})

    describe.assert_not_called()


@pytest.mark.asyncio
async def test_request_payload_logs_heavy_put_and_get_on_client(caplog):
    large_bytes = 512 * 2**20
    transfer = MagicMock(
        request=AsyncMock(
            side_effect=[
                PayloadReply(wire_bytes=large_bytes),
                PayloadReply(payload={"input_ids": [torch.tensor([1, 2])]}, wire_bytes=large_bytes),
            ]
        )
    )
    manager = _manager(transfer=transfer)
    manager.notify_data_update = AsyncMock(return_value=True)
    data, metadata = _single_sample_batch()

    with caplog.at_level(logging.WARNING):
        await manager.put_data(data, metadata)
        await manager.get_data(metadata)

    messages = [r.message for r in caplog.records if "samples=1 fields=['input_ids']" in r.message]
    assert any("heavy put to unit_a at 10.0.0.7:5555" in m and "serialized_mb=512.0" in m for m in messages)
    assert any("heavy get from unit_a at 10.0.0.7:5555" in m and "serialized_mb=512.0" in m for m in messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tcp_result, probe_result, expected",
    [
        ((None, None), {"active_keys": 4, "arrivals_by_op": {"GET_DATA": 0}}, "unit_serving_again"),
        ((None, None), {"active_keys": 4, "arrivals_by_op": {"GET_DATA": 9}}, "unit_serving_again"),
        ((None, None), {"active_keys": 4}, "unit_serving_again"),
        ((None, None), zmq.error.Again(), "unit_not_serving"),
        (ConnectionRefusedError(), zmq.error.Again(), "tcp=down(ConnectionRefusedError)"),
    ],
)
async def test_diagnosis_classifies_the_failure(tcp_result, probe_result, expected):
    manager = _manager()
    writer = MagicMock()
    tcp = AsyncMock(
        side_effect=tcp_result if isinstance(tcp_result, Exception) else None,
        return_value=(None, writer),
    )
    probe = AsyncMock(
        side_effect=probe_result if isinstance(probe_result, Exception) else None,
        return_value=probe_result,
    )

    with patch.object(ssm.asyncio, "open_connection", tcp), patch.object(manager, "_probe_storage_unit", probe):
        diagnosis = await manager._diagnose_storage_unit("unit_a")

    assert expected in diagnosis


def test_diagnosis_does_not_report_empty_op_stats_as_zero_traffic():
    """op_stats is Prometheus-gated, so an empty dict must not read as 'served nothing'."""
    described = ssm._describe_unit_state({"requests_arrived": 7, "active_keys": 1})

    assert "completed=unavailable(prometheus_disabled)" in described
    assert "completed={}" not in described


@pytest.mark.parametrize(
    "arrivals",
    [
        {"GET_DATA": 9},
        {"GET_DATA": 0},
        {"GET_DATA": 10},
    ],
)
def test_cumulative_counters_never_become_a_claim_about_this_request(arrivals):
    described = ssm._describe_unit_state({"requests_arrived": sum(arrivals.values()), "arrivals_by_op": arrivals})

    assert "verdict=unit_serving_again" in described
    assert "arrived_but_unfinished" not in described
    assert "request_lost_in_flight" not in described
    assert "arrivals_by_op=" in described


@pytest.mark.asyncio
async def test_diagnosis_handles_an_unknown_unit():
    assert "unit_not_registered" in await _manager(with_unit=False)._diagnose_storage_unit("missing")
