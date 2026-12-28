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

from transfer_queue.storage.payload_transfer.codec import StreamMeta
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
