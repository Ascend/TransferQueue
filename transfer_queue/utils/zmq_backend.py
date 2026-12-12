# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""The ZeroMQ binding behind every TransferQueue socket.

pyomq (Python 3.12+) is a pyzmq-compatible binding over OMQ, a pure-Rust ZMTP 3.x engine; it is
used when installed, otherwise pyzmq. ``TQ_ZMQ_BACKEND=pyomq`` or ``pyzmq`` forces one. Both
speak ZMTP 3.x, so processes using different bindings interoperate.
"""

import asyncio
import importlib.util
import os
from typing import Any

TQ_ZMQ_BACKEND = os.environ.get("TQ_ZMQ_BACKEND") or ("pyomq" if importlib.util.find_spec("pyomq") else "pyzmq")

if TQ_ZMQ_BACKEND == "pyomq":
    import pyomq as zmq
    import pyomq.asyncio  # noqa: F401  (binds zmq.asyncio)
elif TQ_ZMQ_BACKEND == "pyzmq":
    import zmq  # type: ignore[no-redef]
    import zmq.asyncio
else:
    raise ValueError(f"TQ_ZMQ_BACKEND must be 'pyomq' or 'pyzmq', got {TQ_ZMQ_BACKEND!r}")

# Where the bindings differ:
# - libzmq caps the sockets per context (ZMQ_SOCKET_LIMIT, ZMQ_MAX_SOCKETS); OMQ has no such cap.
CONTEXT_SOCKET_LIMIT = TQ_ZMQ_BACKEND == "pyzmq"
# - OMQ has no ZMQ_BACKLOG option; its TCP listeners use a fixed accept backlog of 1024.
LISTEN_BACKLOG_OPTION = TQ_ZMQ_BACKEND == "pyzmq"
# - pyomq's send_multipart converts every frame, then queues the message whole or not at all.
#   pyzmq sends frame by frame, so a failure can leave a half-open SNDMORE envelope (#230).
ATOMIC_SEND_MULTIPART = TQ_ZMQ_BACKEND == "pyomq"

AsyncSocket: Any = zmq.asyncio.Socket

if TQ_ZMQ_BACKEND == "pyomq":

    class _DeadlineSocket(zmq.asyncio.Socket):
        """Raise ``zmq.Again`` once RCVTIMEO/SNDTIMEO expire, as pyzmq's asyncio sockets do.

        pyomq 0.30 applies these timeouts to blocking sockets only, and TransferQueue relies on them
        to turn a lost reply into ``TransferTimeout``. Covers the calls TransferQueue makes.
        """

        def send_multipart(self, *args, **kwargs):
            return _expire(super().send_multipart(*args, **kwargs), self.sndtimeo)

        def recv_multipart(self, *args, **kwargs):
            return _expire(super().recv_multipart(*args, **kwargs), self.rcvtimeo)

    def _expire(future: Any, timeout_ms: int) -> Any:
        if timeout_ms < 0 or future.done():
            return future
        return _await_or_again(future, timeout_ms / 1000)

    async def _await_or_again(future: Any, timeout: float) -> Any:
        try:
            # pyomq receive futures are cancel-safe: an expired receive consumes nothing.
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            raise zmq.Again("Resource temporarily unavailable") from None

    AsyncSocket = _DeadlineSocket
