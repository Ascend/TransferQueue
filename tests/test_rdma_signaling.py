# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The TransferQueue Team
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

"""Wire compatibility for the signaling protocol shared by MooncakeTE and NIXL."""

import msgspec
import pytest
import torch

from transfer_queue.storage.payload_transfer import WriteBatch
from transfer_queue.storage.payload_transfer.codec import StreamMeta, prepare_payload_plan
from transfer_queue.storage.payload_transfer.rdma import RdmaPayloadTransfer
from transfer_queue.storage.payload_transfer.rdma.signaling import (
    ErrorResp,
    FinalResp,
    GetReq,
    PutReq,
    SignalingMessage,
    WindowAck,
    WindowReady,
    _decode_message,
    _encode_message,
)
from transfer_queue.utils.tensor_utils import JaggedColumn

_LAYOUT = StreamMeta(
    frames=[4],
    strided=[("x", "float32", (2, 3), 24)],
    tensor_lists=[("tokens", "int32", [(2, 8), (0, 8), (3, 8)], 160), ("reward", "float32", [(), ()], 8)],
)


@pytest.mark.parametrize(
    ("msg", "wire"),
    [
        (PutReq("PUT", b"p", _LAYOUT, 196), [1, "PUT", b"p", _LAYOUT, 196, None, 0.0, 0.0]),
        (GetReq(b"p", 2.0, 0.5), [2, b"p", 2.0, 0.5]),
        (WindowReady(1, "s", 4096, 64), [3, 1, "s", 4096, 64, 0, True, None, None]),
        (
            WindowReady(2, "s", 4096, 64, 196, False, _LAYOUT, b"m", b"agent"),
            [3, 2, "s", 4096, 64, 196, False, _LAYOUT, b"m", b"agent"],
        ),
        (WindowAck(2, 64, False), [4, 2, 64, False]),
        (FinalResp(b"m", b"data", _LAYOUT), [5, b"m", b"data", _LAYOUT]),
        (ErrorResp("busy", True, False, True), [6, "busy", True, False, True]),
    ],
)
def test_signaling_wire_format(msg: SignalingMessage, wire: list) -> None:
    """Pin both directions to the original arrays, including tuple shapes and the short WindowReady."""
    payload = msgspec.msgpack.encode(wire)
    assert _encode_message(msg) == payload
    assert _decode_message(payload) == msg


def test_jagged_write_preserves_tensor_list_wire_format_on_retry():
    """A retry keeps the original row order even if the caller reuses the positions list."""
    values = torch.arange(18, dtype=torch.bfloat16).reshape(9, 2)
    seq = torch.nested.nested_tensor_from_jagged(values, torch.tensor([0, 3, 3, 5, 9]))
    column = JaggedColumn.from_nested(seq)
    assert column is not None
    positions = [3, 0, 1, 2, 0]
    ids = torch.arange(4).view(4, 1)
    shard = RdmaPayloadTransfer.prepare_shard(WriteBatch({"ids": ids, "tokens": column}), positions)

    def encode(data, window):
        plan = prepare_payload_plan(data)
        try:
            payload = bytearray(plan.total_bytes)
            # Windows can start inside a nonzero source range or cross a field boundary.
            for offset in range(0, plan.total_bytes, window):
                dst = memoryview(payload)[offset : offset + window]
                plan.write_slice(dst, offset, len(dst))
            return _encode_message(PutReq("PUT", b"", plan.layout, plan.total_bytes)), payload
        finally:
            plan.close()

    rows = seq.unbind()
    # Match the old strided + tensor-list encoding, including repeated rows and an empty one.
    expected_ids = ids[positions].repeat_interleave(2, dim=0)[::2]
    expected = encode({"ids": expected_ids, "tokens": [rows[i] for i in positions]}, 1024)
    assert encode(shard, 7) == expected
    positions.reverse()
    assert encode(shard, 13) == expected


def test_write_slice_across_strided_and_disjoint_jagged_rows():
    """Every window must contain only the selected bytes, even across source gaps and empty rows."""
    ids = torch.arange(8, dtype=torch.uint8).reshape(4, 2)[::2]
    seq = torch.nested.nested_tensor_from_jagged(
        torch.arange(23, dtype=torch.uint8),
        offsets=torch.tensor([0, 6, 11, 19, 23]),
        lengths=torch.tensor([4, 0, 6, 4]),
    )
    column = JaggedColumn.from_nested(seq)
    assert column is not None
    plan = prepare_payload_plan({"ids": ids, "tokens": column.select([3, 0, 1, 2])})
    expected = bytes([0, 1, 4, 5, 19, 20, 21, 22, 0, 1, 2, 3, 11, 12, 13, 14, 15, 16])
    try:
        assert plan.total_bytes == len(expected)
        for start in range(len(expected) + 1):
            for end in range(start, len(expected) + 1):
                dst = bytearray([255] * (end - start + 1))
                plan.write_slice(memoryview(dst), start, end - start)
                assert dst == expected[start:end] + b"\xff"
    finally:
        plan.close()
