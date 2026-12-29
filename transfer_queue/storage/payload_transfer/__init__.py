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

"""SimpleStorage payload transport contracts and backend implementations."""

from .base import (
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    PayloadTransfer,
    PayloadTransferFactory,
    RequestHeader,
    StorageHandler,
)
from .buffer_pool import (
    BufferLease,
    BufferPoolClosedError,
    BufferPoolIsolatedError,
    RegisteredBufferPool,
)
from .direct_get import DirectTensorDestination, OutputColumn
from .errors import (
    StorageRejected,
    TransferError,
    TransferTimeout,
)
from .mooncake_te import MooncakeTEPayloadTransfer
from .nixl import NixlPayloadTransfer
from .write_batch import WriteBatch, WriteShard, regular_rows
from .zmq import ZmqPayloadTransfer

__all__ = [
    "BufferLease",
    "BufferPoolClosedError",
    "BufferPoolIsolatedError",
    "DirectTensorDestination",
    "MooncakeTEPayloadTransfer",
    "NixlPayloadTransfer",
    "Operation",
    "OutputColumn",
    "PayloadPeerInfo",
    "PayloadReply",
    "PayloadTransfer",
    "PayloadTransferFactory",
    "RegisteredBufferPool",
    "RequestHeader",
    "StorageHandler",
    "StorageRejected",
    "TransferError",
    "TransferTimeout",
    "WriteBatch",
    "WriteShard",
    "ZmqPayloadTransfer",
    "regular_rows",
]
