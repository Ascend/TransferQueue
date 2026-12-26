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

"""Lightweight 1-in-1-out TCP signaling protocol shared by one-sided RDMA payload transfers.

Wire frame format: 4-byte magic (``b"TQRD"``) + 4-byte unsigned big-endian payload length +
MessagePack-encoded tagged array ``[tag, field_0, ...]``. Each client-to-SU TCP connection carries
at most one active request at a time (serialized by a per-loop ``asyncio.Lock``), so no connection-level
multiplexing, background reader task, or orphan-reply routing table is needed.
"""

from __future__ import annotations

import asyncio
import socket
import struct
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import msgspec

from transfer_queue.storage.payload_transfer.errors import TransferError

FRAME_MAGIC = b"TQRD"
_FRAME_HEADER = struct.Struct("!4sI")
DEFAULT_MAX_FRAME_BYTES = 128 * 1024 * 1024  # 128 MiB cap on a single control/inline frame
DEFAULT_STREAM_READER_LIMIT = 4 * 1024 * 1024  # 4 MiB asyncio StreamReader buffer


@dataclass(slots=True)
class PutReq:
    """Client -> Server PUT / UPDATE request (inline bytes for small payloads, else RDMA WRITE)."""

    operation: str
    params: bytes
    stream_meta: dict[str, Any]
    total_bytes: int
    inline: bytes | None = None
    deadline_s: float = 0.0
    confirm_grace_s: float = 0.0


@dataclass(slots=True)
class GetReq:
    """Client -> Server GET request."""

    params: bytes
    deadline_s: float = 0.0
    confirm_grace_s: float = 0.0


@dataclass(slots=True)
class WindowReady:
    """Server -> Client authorization exposing the SU fixed RDMA window for one PUT/GET chunk.

    ``remote_meta`` carries optional transport-specific remote memory/connection metadata
    (for example NIXL agent/registration metadata sent once per connection or window replacement).
    """

    lease_id: int
    segment: str
    addr: int
    window_len: int
    total_bytes: int = 0
    is_last: bool = True
    stream_meta: dict[str, Any] | None = None
    meta: bytes | None = None
    remote_meta: bytes | None = None


@dataclass(slots=True)
class WindowAck:
    """Client -> Server settlement for one exposed chunk (PUT commit, GET next/done, or clean abort)."""

    lease_id: int
    written_len: int = 0
    is_last: bool = True


@dataclass(slots=True)
class FinalResp:
    """Server -> Client terminal reply (PUT metadata reply or inline GET payload)."""

    meta: bytes
    inline: bytes | None = None
    stream_meta: dict[str, Any] | None = None


@dataclass(slots=True)
class ErrorResp:
    """Server -> Client application or transport error."""

    message: str
    rejected: bool = False
    missing_key: bool = False
    transient: bool = False


SignalingMessage = PutReq | GetReq | WindowReady | WindowAck | FinalResp | ErrorResp

_ENCODER = msgspec.msgpack.Encoder()
_DECODER = msgspec.msgpack.Decoder()

_TAG_TO_CLS: dict[int, type[Any]] = {
    1: PutReq,
    2: GetReq,
    3: WindowReady,
    4: WindowAck,
    5: FinalResp,
    6: ErrorResp,
}


def _encode_message(msg: SignalingMessage) -> bytes:
    if isinstance(msg, PutReq):
        wire: tuple[Any, ...] = (
            1,
            msg.operation,
            msg.params,
            msg.stream_meta,
            msg.total_bytes,
            msg.inline,
            msg.deadline_s,
            msg.confirm_grace_s,
        )
    elif isinstance(msg, GetReq):
        wire = (2, msg.params, msg.deadline_s, msg.confirm_grace_s)
    elif isinstance(msg, WindowReady):
        if msg.remote_meta is None:
            wire = (
                3,
                msg.lease_id,
                msg.segment,
                msg.addr,
                msg.window_len,
                msg.total_bytes,
                msg.is_last,
                msg.stream_meta,
                msg.meta,
            )
        else:
            wire = (
                3,
                msg.lease_id,
                msg.segment,
                msg.addr,
                msg.window_len,
                msg.total_bytes,
                msg.is_last,
                msg.stream_meta,
                msg.meta,
                msg.remote_meta,
            )
    elif isinstance(msg, WindowAck):
        wire = (4, msg.lease_id, msg.written_len, msg.is_last)
    elif isinstance(msg, FinalResp):
        wire = (5, msg.meta, msg.inline, msg.stream_meta)
    elif isinstance(msg, ErrorResp):
        wire = (6, msg.message, msg.rejected, msg.missing_key, msg.transient)
    else:
        raise TypeError(f"Unsupported signaling message type: {type(msg)!r}")
    return _ENCODER.encode(wire)


def _decode_message(payload: bytes) -> SignalingMessage:
    raw = _DECODER.decode(payload)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Malformed signaling frame payload: {type(raw).__name__}")
    tag = raw[0]
    msg_cls = _TAG_TO_CLS.get(tag) if isinstance(tag, int) else None
    if msg_cls is None:
        raise ValueError(f"Unknown signaling message tag: {tag!r}")
    return msg_cls(*raw[1:])


def configure_tcp_socket(writer: asyncio.StreamWriter) -> None:
    """Enable ``TCP_NODELAY`` and ``SO_KEEPALIVE`` on a signaling socket (best-effort)."""
    sock = writer.get_extra_info("socket")
    if sock is None:
        return
    for opt in (
        (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
        (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
    ):
        try:
            sock.setsockopt(*opt)
        except OSError:
            pass


async def write_signaling_frame(
    writer: asyncio.StreamWriter,
    msg: SignalingMessage,
    *,
    check_before_wire: Callable[[], None] | None = None,
    on_wire: Callable[[], None] | None = None,
) -> None:
    """Encode and write one signaling frame onto ``writer``."""
    body = _encode_message(msg)
    header = _FRAME_HEADER.pack(FRAME_MAGIC, len(body))
    if check_before_wire is not None:
        check_before_wire()
    if on_wire is not None:
        on_wire()
    writer.writelines((header, body))
    await writer.drain()


async def read_signaling_frame(
    reader: asyncio.StreamReader,
    *,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
) -> SignalingMessage:
    """Read and decode one framed signaling message from ``reader``."""
    hdr = await reader.readexactly(_FRAME_HEADER.size)
    magic, length = _FRAME_HEADER.unpack(hdr)
    if magic != FRAME_MAGIC:
        raise ValueError(f"Invalid signaling frame magic: {magic!r}")
    if length > max_frame_bytes:
        raise ValueError(f"Signaling frame size {length} exceeds max_frame_bytes={max_frame_bytes}")
    payload = await reader.readexactly(length)
    return _decode_message(payload)


class ClientSignalingConnection:
    """Persistent 1-in-1-out asyncio TCP connection to one StorageUnit."""

    __slots__ = ("peer_key", "reader", "writer", "_on_closed", "_max_frame_bytes", "_closed")

    def __init__(
        self,
        peer_key: tuple[str, int],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        on_closed: Callable[[tuple[str, int], ClientSignalingConnection], None],
        *,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    ) -> None:
        self.peer_key = peer_key
        self.reader = reader
        self.writer = writer
        self._on_closed = on_closed
        self._max_frame_bytes = max_frame_bytes
        self._closed = False

    @property
    def closed(self) -> bool:
        """Whether this TCP connection has been closed."""
        return self._closed

    @property
    def is_usable(self) -> bool:
        """Whether this connection is open and has not seen peer EOF or transport errors."""
        return (
            not self._closed
            and not self.writer.is_closing()
            and not self.reader.at_eof()
            and self.reader.exception() is None
        )

    async def send(
        self,
        msg: SignalingMessage,
        *,
        on_wire: Callable[[], None] | None = None,
    ) -> None:
        """Write and flush one signaling frame, closing the connection on transport error or cancellation."""
        if self._closed:
            raise TransferError("Signaling connection is closed", transient=True)
        wrote = False

        def mark() -> None:
            nonlocal wrote
            wrote = True
            if on_wire is not None:
                on_wire()

        try:
            await write_signaling_frame(self.writer, msg, on_wire=mark)
        except (OSError, ConnectionError, RuntimeError) as exc:
            self.close()
            raise TransferError(f"Signaling send failed: {exc}", transient=True) from exc
        except BaseException:
            if wrote:
                self.close()
            raise

    async def recv(self) -> SignalingMessage:
        """Read the next signaling frame, closing the connection on EOF, decode error, or cancellation."""
        if self._closed:
            raise TransferError("Signaling connection is closed", transient=True)
        try:
            return await read_signaling_frame(self.reader, max_frame_bytes=self._max_frame_bytes)
        except (asyncio.IncompleteReadError, ConnectionError, OSError) as exc:
            self.close()
            raise TransferError(f"Signaling connection dropped: {type(exc).__name__}: {exc}", transient=True) from exc
        except Exception as exc:
            self.close()
            raise TransferError(
                f"Signaling protocol decode failed: {type(exc).__name__}: {exc}", transient=False
            ) from exc
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Close the TCP transport immediately and evict it from the loop cache."""
        if self._closed:
            return
        self._closed = True
        try:
            self.writer.close()
        except Exception:
            # If the owning event loop is already closed, close the underlying OS socket
            # directly so the peer observes TCP EOF immediately instead of waiting for GC.
            raw_sock = getattr(self.writer.transport, "_sock", None)
            if raw_sock is not None:
                try:
                    raw_sock.close()
                except Exception:
                    pass
        self._on_closed(self.peer_key, self)
