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

"""Server-side passive NIXL endpoint for one SimpleStorageUnit.

- Pre-registers one fixed staging buffer (``server_buffer_bytes``) via ``RegisteredBufferPool`` and
  serves PUT/UPDATE/GET requests serially over that window.
- Only clients initiate one-sided NIXL WRITE (PUT/UPDATE) and READ (GET); the StorageUnit never
  loads client remote metadata, so crashing or respawning clients leak zero per-peer state on the SU.
- The server's NIXL agent metadata (UCX endpoint + active window rkey) travels lazily inside
  ``WindowReady.remote_meta`` once per TCP connection and whenever a replacement window is allocated.
- If confirmation is lost after exposing the window (client disconnect or grace timeout), the server
  permanently isolates that window until process exit and allocates a fresh replacement window
  (up to ``SERVER_MAX_ISOLATED_BUFFERS``), refreshing ``WindowReady.remote_meta`` for subsequent requests.
"""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import enum
import functools
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from transfer_queue.storage.payload_transfer.base import (
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    RequestHeader,
    StorageHandler,
)
from transfer_queue.storage.payload_transfer.buffer_pool import BufferLease, RegisteredBufferPool
from transfer_queue.storage.payload_transfer.codec import (
    PayloadAssembler,
    PayloadPlan,
    prepare_payload_plan,
)
from transfer_queue.storage.payload_transfer.errors import StorageRejected, TransferError
from transfer_queue.storage.payload_transfer.nixl.utils import (
    DEFAULT_NIXL_MAX_PENDING_REQUESTS,
    NixlAgentProtocol,
    NixlSettings,
    apply_explicit_device_ports,
    create_nixl_registered_pool,
    init_agent_and_pool,
)
from transfer_queue.storage.payload_transfer.signaling import (
    DEFAULT_STREAM_READER_LIMIT,
    ErrorResp,
    FinalResp,
    GetReq,
    PutReq,
    SignalingMessage,
    WindowAck,
    WindowReady,
    configure_tcp_socket,
    read_signaling_frame,
    write_signaling_frame,
)
from transfer_queue.utils.common import CPU_COUNT, TQ_NUM_THREADS, set_pytorch_auto_parallel_threads
from transfer_queue.utils.logging_utils import get_logger
from transfer_queue.utils.serial_utils import decode_bytes, encode_bytes
from transfer_queue.utils.zmq_utils import get_node_ip_address

logger = get_logger(__name__)

# Maximum isolated replacement staging buffers per StorageUnit on unconfirmed client failures.
SERVER_MAX_ISOLATED_BUFFERS = 8


class _ExposeStatus(enum.Enum):
    NOT_EXPOSED = "not_exposed"
    CONFIRMED = "confirmed"
    LOST_PROOF = "lost_proof"


@dataclass
class _ServerConn:
    conn_id: int
    writer: asyncio.StreamWriter
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    closed: bool = False
    sent_meta_version: int = 0


@dataclass
class _QueuedReq:
    conn: _ServerConn
    msg: PutReq | GetReq
    deadline: float


@dataclass
class _ActiveLease:
    conn: _ServerConn
    lease_id: int
    wait_fut: asyncio.Future[WindowAck | None] | None = None


class NixlServer:
    """Single-lane passive NIXL server backed by one fixed pre-registered staging window."""

    def __init__(self, cfg: NixlSettings, *, handle: StorageHandler, address: Any = None) -> None:
        self._cfg = cfg
        self._handle = handle
        self._shutdown_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._closed = False
        self._fatal_reason: str | None = None

        explicit_devices = cfg.devices or os.environ.get("TQ_RDMA_DEVICES")
        device_hint: tuple[str, ...] | str | None = (
            apply_explicit_device_ports(cfg.affinity_plan.nic_devices, explicit_devices)
            if cfg.affinity_plan is not None and cfg.affinity_plan.nic_devices
            else cfg.devices
        )
        numa_node = cfg.affinity_plan.numa_node if cfg.affinity_plan is not None else None
        bind_host = self._resolve_bind_host(address)

        self._window_bytes = cfg.server_buffer_bytes
        self._numa_node = numa_node
        self._agent: NixlAgentProtocol | None = None
        self._pool: RegisteredBufferPool | None = None
        self._window_lease: BufferLease | None = None
        self._isolated_buffer_count = 0

        self._agent, self._agent_name, self._pool = init_agent_and_pool(
            cfg,
            role="server",
            device_hint=device_hint,
            numa_node=numa_node,
            pool_capacity_bytes=self._window_bytes,
            slot_bytes=self._window_bytes,
        )
        try:
            self._window_lease = self._pool.acquire(timeout=0.0)
            self._window_metadata: bytes = self._agent.get_agent_metadata()
            self._window_meta_version: int = 1
        except BaseException:
            if self._window_lease is not None:
                self._window_lease.release()
                self._window_lease = None
            self._pool.close()
            self._pool = None
            raise

        worker_threads = min(TQ_NUM_THREADS, CPU_COUNT)
        if cfg.affinity_plan is not None and cfg.affinity_plan.cpu_set:
            worker_threads = min(worker_threads, len(cfg.affinity_plan.cpu_set))
        self._worker_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"tq-nixl-srv-work-{cfg.owner_id}",
            initializer=functools.partial(
                set_pytorch_auto_parallel_threads,
                target_num_threads=max(1, worker_threads),
                info=f"[{cfg.owner_id}] nixl_srv_worker",
            ),
        )
        self._bind_host = bind_host
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event: asyncio.Event | None = None
        self._queue_event: asyncio.Event | None = None
        self._queue: collections.deque[_QueuedReq] = collections.deque()
        self._active: _ActiveLease | None = None
        self._conn_tasks: set[asyncio.Task[None]] = set()
        self._next_conn_id = 1
        self._next_lease_id = 1
        self._thread: threading.Thread | None = None

        try:
            self._port = self._start_signaling_thread()
        except BaseException:
            self.shutdown()
            raise

        self.peer_info = PayloadPeerInfo(
            backend="nixl",
            address={
                "host": bind_host,
                "port": self._port,
                "agent": self._agent_name,
                "backends": list(cfg.backends),
            },
        )

    @property
    def agent(self) -> NixlAgentProtocol | None:
        """Return the underlying NIXL agent, if active."""
        return self._agent

    @property
    def agent_name(self) -> str:
        """Return this server's NIXL agent name."""
        return self._agent_name

    @property
    def buffer_pool(self) -> RegisteredBufferPool | None:
        """Return the server staging buffer pool, if active."""
        return self._pool

    @property
    def fatal_error(self) -> TransferError | None:
        """Return a fresh sticky fatal error if this server failed permanently."""
        return TransferError(self._fatal_reason, transient=False) if self._fatal_reason is not None else None

    @property
    def window_address(self) -> int:
        """Return the active fixed registered NIXL base address for this StorageUnit."""
        lease = self._window_lease
        if lease is None:
            raise TransferError("NIXL server staging window is not available", transient=False)
        return lease.ptr

    @property
    def isolated_buffer_count(self) -> int:
        """Return the count of permanently isolated staging buffers after unconfirmed client failures."""
        with self._state_lock:
            return self._isolated_buffer_count

    def _resolve_bind_host(self, address: Any) -> str:
        host: str | None = None
        if self._cfg.local_hostname and self._cfg.local_hostname.strip():
            host = self._cfg.local_hostname.strip()
        elif isinstance(address, str) and address.strip():
            host = address.strip()
        else:
            addr_ip = getattr(address, "ip", None)
            if isinstance(addr_ip, str) and addr_ip.strip():
                host = addr_ip.strip()
        if host is None:
            host = get_node_ip_address()
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
        return host

    def _signal_loop_stop(self) -> None:
        loop, stop_event = self._loop, self._stop_event
        if loop is not None and stop_event is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(stop_event.set)
            except RuntimeError:
                pass

    def _wake_queue(self) -> None:
        loop, queue_event = self._loop, self._queue_event
        if loop is not None and queue_event is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(queue_event.set)
            except RuntimeError:
                pass

    def _trigger_fatal(self, reason: str) -> TransferError:
        with self._state_lock:
            if self._fatal_reason is not None:
                return TransferError(self._fatal_reason, transient=False)
            self._fatal_reason = f"[{self._cfg.owner_id}]: NIXL server fatal: {reason}"
            msg = self._fatal_reason
        logger.error("[%s]: NIXL server entering FATAL state: %s", self._cfg.owner_id, reason)
        self._wake_queue()
        return TransferError(msg, transient=False)

    def _fail_window_unconfirmed(self, conn: _ServerConn, reason: str) -> None:
        """Close ``conn``, isolate the unconfirmed window, and allocate a fresh window if under cap."""
        self._force_close_conn(conn)
        with self._state_lock:
            should_fatal_quiet = self._closed and self._fatal_reason is None
            already_stopping = self._closed or self._fatal_reason is not None
            old_pool, old_lease = self._pool, self._window_lease
            self._pool = None
            self._window_lease = None
            if not already_stopping and old_lease is not None:
                self._isolated_buffer_count += 1
            isolated_count = self._isolated_buffer_count

        if old_lease is not None:
            old_lease.isolate()
        if old_pool is not None:
            old_pool.close()

        if should_fatal_quiet:
            self._trigger_fatal(reason)
            return
        if self._closed or self._fatal_reason is not None:
            return
        if isolated_count > SERVER_MAX_ISOLATED_BUFFERS:
            self._trigger_fatal(
                f"{reason}; isolated buffer cap exceeded ({isolated_count} > {SERVER_MAX_ISOLATED_BUFFERS})"
            )
            return

        agent = self._agent
        if agent is None:
            self._trigger_fatal(f"{reason}; NIXL agent unavailable for replacement")
            return
        try:
            new_pool = create_nixl_registered_pool(
                agent,
                backends=self._cfg.backends,
                capacity_bytes=self._window_bytes,
                slot_bytes=self._window_bytes,
                numa_node=self._numa_node,
            )
            new_lease: BufferLease | None = None
            try:
                new_lease = new_pool.acquire(timeout=0.0)
                new_metadata = agent.get_agent_metadata()
            except BaseException:
                if new_lease is not None:
                    new_lease.release()
                new_pool.close()
                raise
        except BaseException as exc:
            self._trigger_fatal(f"{reason}; failed to allocate replacement window: {type(exc).__name__}: {exc}")
            return

        with self._state_lock:
            if self._closed or self._fatal_reason is not None:
                new_lease.release()
                new_pool.close()
                return
            self._pool = new_pool
            self._window_lease = new_lease
            self._window_metadata = new_metadata
            self._window_meta_version += 1

        logger.error(
            "[%s]: isolated unconfirmed NIXL SU buffer #%d/%d (old_addr=%s); allocated replacement (new_addr=%s): %s",
            self._cfg.owner_id,
            isolated_count,
            SERVER_MAX_ISOLATED_BUFFERS,
            hex(old_lease.ptr) if old_lease is not None else "none",
            hex(new_lease.ptr),
            reason,
        )

    @staticmethod
    def _force_close_conn(conn: _ServerConn) -> None:
        conn.closed = True
        try:
            conn.writer.transport.abort()
        except Exception:
            pass

    def _start_signaling_thread(self) -> int:
        ready = threading.Event()
        startup_err: list[BaseException] = []
        bound_port: list[int] = []

        def thread_main() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self._stop_event = asyncio.Event()
            self._queue_event = asyncio.Event()

            async def serve() -> None:
                server = await asyncio.start_server(
                    self._handle_connection,
                    host=self._bind_host,
                    port=0,
                    limit=DEFAULT_STREAM_READER_LIMIT,
                )
                bound_port.append(int(server.sockets[0].getsockname()[1]))
                processor = asyncio.create_task(self._processor_loop())
                ready.set()
                try:
                    await self._stop_event.wait()  # type: ignore[union-attr]
                finally:
                    server.close()
                    msg = self._fatal_reason if self._fatal_reason is not None else "NIXL server shutting down"
                    await self._drain_queue_with_error(msg)
                    if (
                        self._active is not None
                        and self._active.wait_fut is not None
                        and not self._active.wait_fut.done()
                    ):
                        self._active.wait_fut.set_result(None)
                    if self._queue_event is not None:
                        self._queue_event.set()
                    for task in list(self._conn_tasks):
                        task.cancel()
                    if self._conn_tasks:
                        await asyncio.gather(*list(self._conn_tasks), return_exceptions=True)
                    await asyncio.gather(processor, return_exceptions=True)
                    await server.wait_closed()

            try:
                loop.run_until_complete(serve())
            except BaseException as exc:
                if not ready.is_set():
                    startup_err.append(exc)
                    ready.set()
                else:
                    self._trigger_fatal(f"signaling loop crashed: {type(exc).__name__}: {exc}")
            finally:
                loop.close()

        self._thread = threading.Thread(target=thread_main, name=f"tq-nixl-srv-sig-{self._cfg.owner_id}", daemon=True)
        self._thread.start()
        ready.wait()
        if startup_err:
            raise startup_err[0]
        return bound_port[0]

    async def _try_send(
        self,
        conn: _ServerConn,
        msg: SignalingMessage,
        *,
        deadline: float | None = None,
    ) -> bool:
        if conn.closed:
            return False
        cap_s = min(self._cfg.request_timeout_s, 5.0)
        timeout_s = cap_s if deadline is None else min(max(deadline - time.monotonic(), 0.05), cap_s)

        async def locked_write() -> None:
            async with conn.write_lock:
                await write_signaling_frame(conn.writer, msg)

        try:
            await asyncio.wait_for(locked_write(), timeout=timeout_s)
            return True
        except Exception:
            self._force_close_conn(conn)
            return False

    async def _send_error(
        self,
        conn: _ServerConn,
        message: str,
        *,
        rejected: bool = False,
        missing_key: bool = False,
        transient: bool = False,
    ) -> None:
        await self._try_send(
            conn,
            ErrorResp(message=message, rejected=rejected, missing_key=missing_key, transient=transient),
        )

    async def _send_exc_error(self, conn: _ServerConn, exc: Exception) -> None:
        if isinstance(exc, StorageRejected):
            await self._send_error(conn, str(exc), rejected=True, missing_key=exc.missing_key)
        else:
            transient = exc.transient if isinstance(exc, TransferError) else False
            await self._send_error(conn, str(exc), transient=transient)

    async def _handle_connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        configure_tcp_socket(writer)
        conn_id = self._next_conn_id
        self._next_conn_id += 1
        conn = _ServerConn(conn_id=conn_id, writer=writer)

        current_task = asyncio.current_task()
        if current_task is not None:
            self._conn_tasks.add(current_task)
        try:
            while not self._closed and not conn.closed:
                msg = await read_signaling_frame(reader, max_frame_bytes=self._cfg.max_frame_bytes)
                await self._on_message(conn, msg)
        except (asyncio.IncompleteReadError, ConnectionError, OSError, asyncio.CancelledError):
            pass
        except Exception as exc:
            logger.warning("[%s]: NIXL server conn %d closed on protocol error: %s", self._cfg.owner_id, conn_id, exc)
        finally:
            conn.closed = True
            self._queue = collections.deque(item for item in self._queue if item.conn.conn_id != conn.conn_id)
            active = self._active
            if active is not None and active.conn.conn_id == conn.conn_id:
                if active.wait_fut is not None and not active.wait_fut.done():
                    active.wait_fut.set_result(None)
            try:
                if self._closed:
                    self._force_close_conn(conn)
                else:
                    writer.close()
                await writer.wait_closed()
            except Exception:
                pass
            if current_task is not None:
                self._conn_tasks.discard(current_task)

    async def _on_message(self, conn: _ServerConn, msg: SignalingMessage) -> None:
        if self._fatal_reason is not None:
            await self._send_error(conn, self._fatal_reason)
            return

        if isinstance(msg, PutReq | GetReq):
            if len(self._queue) >= DEFAULT_NIXL_MAX_PENDING_REQUESTS:
                await self._send_error(
                    conn, f"Server pending queue full ({DEFAULT_NIXL_MAX_PENDING_REQUESTS})", transient=True
                )
                return
            timeout_s = (
                min(self._cfg.request_timeout_s, msg.deadline_s) if msg.deadline_s > 0 else self._cfg.request_timeout_s
            )
            self._queue.append(_QueuedReq(conn=conn, msg=msg, deadline=time.monotonic() + timeout_s))
            if self._queue_event is not None:
                self._queue_event.set()
            return

        if isinstance(msg, WindowAck):
            active = self._active
            if (
                active is not None
                and active.conn.conn_id == conn.conn_id
                and active.lease_id == msg.lease_id
                and active.wait_fut is not None
                and not active.wait_fut.done()
            ):
                active.wait_fut.set_result(msg)
                return
            await self._send_error(conn, f"Unknown or foreign lease_id={msg.lease_id}")
            return

        await self._send_error(conn, f"Unsupported signaling message: {type(msg).__name__}")

    async def _drain_queue_with_error(self, message: str) -> None:
        while self._queue:
            item = self._queue.popleft()
            if not item.conn.closed:
                await self._send_error(item.conn, message)

    async def _processor_loop(self) -> None:
        assert self._queue_event is not None
        while not self._closed and self._fatal_reason is None:
            if not self._queue:
                self._queue_event.clear()
                if not self._queue and not self._closed and self._fatal_reason is None:
                    await self._queue_event.wait()
                continue

            item = self._queue.popleft()
            if item.conn.closed:
                continue
            if self._closed or self._fatal_reason is not None:
                self._queue.appendleft(item)
                break
            if time.monotonic() >= item.deadline:
                await self._send_error(item.conn, "Request expired while queued on server")
                continue

            try:
                if isinstance(item.msg, PutReq):
                    await self._run_put(item)
                else:
                    await self._run_get(item)
            except Exception as exc:
                logger.exception("[%s]: unexpected NIXL server error", self._cfg.owner_id)
                await self._send_error(item.conn, f"Server processor failed: {type(exc).__name__}: {exc}")
            finally:
                self._active = None

        if self._fatal_reason is not None:
            await self._drain_queue_with_error(self._fatal_reason)

    def _next_lease(self) -> int:
        lid = self._next_lease_id
        self._next_lease_id += 1
        return lid

    def _snapshot_window(self) -> tuple[BufferLease | None, bytes, int]:
        with self._state_lock:
            return self._window_lease, self._window_metadata, self._window_meta_version

    async def _expose_and_wait_ack(
        self,
        conn: _ServerConn,
        lease_id: int,
        ready_msg: WindowReady,
        meta_version: int,
        deadline: float,
        confirm_grace_s: float,
    ) -> tuple[_ExposeStatus, WindowAck | None]:
        """Expose the fixed window via ``ready_msg`` and wait for an unambiguous ``WindowAck``."""
        assert self._loop is not None
        ctx = f"WindowReady(conn={conn.conn_id}, lease={lease_id})"

        def unavailable(*, check_deadline: bool = False) -> bool:
            return (
                conn.closed
                or self._closed
                or self._fatal_reason is not None
                or (check_deadline and time.monotonic() >= deadline)
            )

        if unavailable(check_deadline=True):
            return _ExposeStatus.NOT_EXPOSED, None

        wait_fut: asyncio.Future[WindowAck | None] = self._loop.create_future()
        active = _ActiveLease(conn=conn, lease_id=lease_id, wait_fut=wait_fut)
        self._active = active
        exposed = False
        fail_reason = f"Client disconnected or server stopped while {ctx} was exposed"

        def check_before_wire() -> None:
            if unavailable(check_deadline=True):
                raise asyncio.TimeoutError

        def mark_exposed() -> None:
            nonlocal exposed
            exposed = True
            if ready_msg.remote_meta is not None:
                conn.sent_meta_version = meta_version

        try:
            write_failed = False
            try:
                send_rem = deadline - time.monotonic()
                if send_rem <= 0:
                    return _ExposeStatus.NOT_EXPOSED, None

                async def locked_write() -> None:
                    async with conn.write_lock:
                        await write_signaling_frame(
                            conn.writer,
                            ready_msg,
                            check_before_wire=check_before_wire,
                            on_wire=mark_exposed,
                        )

                await asyncio.wait_for(locked_write(), timeout=send_rem)
            except BaseException as exc:
                if not exposed:
                    return _ExposeStatus.NOT_EXPOSED, None
                if not isinstance(exc, asyncio.TimeoutError):
                    write_failed = True
                    fail_reason = f"{ctx} send failed after exposing address: {exc}"

            if not write_failed and not wait_fut.done() and not unavailable():
                grace_deadline = deadline + max(self._cfg.confirm_grace_timeout_s, confirm_grace_s)
                wait_rem = grace_deadline - time.monotonic()
                try:
                    if wait_rem <= 0:
                        raise asyncio.TimeoutError
                    await asyncio.wait_for(wait_fut, timeout=wait_rem)
                except asyncio.TimeoutError:
                    fail_reason = f"Timed out past confirmation grace window for {ctx}"

            if wait_fut.done() and not wait_fut.cancelled():
                ack = wait_fut.result()
                if ack is not None:
                    return _ExposeStatus.CONFIRMED, ack
            self._fail_window_unconfirmed(conn, fail_reason)
            return _ExposeStatus.LOST_PROOF, None
        finally:
            active.wait_fut = None
            self._active = None

    def _invoke_handler(self, header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
        if self._fatal_reason is not None:
            raise TransferError(self._fatal_reason, transient=False)
        if self._closed:
            raise TransferError("NIXL server is shut down", transient=False)
        return self._handle(header, data)

    def _exec_inline_put(self, msg: PutReq) -> FinalResp:
        assert msg.inline is not None
        if len(msg.inline) != msg.total_bytes:
            raise TransferError(f"Inline PUT length mismatch: {len(msg.inline)} != {msg.total_bytes}", transient=False)
        assembler = PayloadAssembler(msg.stream_meta, expected_total_bytes=msg.total_bytes)
        if msg.total_bytes > 0:
            with memoryview(msg.inline) as mv:
                assembler.consume_slice(mv, 0, msg.total_bytes)
        reply = self._invoke_handler(
            RequestHeader(Operation(msg.operation), decode_bytes(msg.params)), assembler.finish()
        )
        return FinalResp(meta=encode_bytes(reply.meta))

    @staticmethod
    def _consume_put_window(assembler: PayloadAssembler, lease: BufferLease, offset: int, length: int) -> None:
        with lease.view() as mv:
            assembler.consume_slice(mv, offset, length)

    async def _run_put(self, item: _QueuedReq) -> None:
        assert self._loop is not None
        conn, msg, deadline = item.conn, item.msg, item.deadline
        assert isinstance(msg, PutReq)
        if msg.total_bytes < 0:
            await self._send_error(conn, f"Invalid negative PUT total_bytes={msg.total_bytes}")
            return

        if msg.inline is not None:
            try:
                resp = await self._loop.run_in_executor(self._worker_executor, self._exec_inline_put, msg)
            except Exception as exc:
                await self._send_exc_error(conn, exc)
                return
            await self._try_send(conn, resp, deadline=deadline)
            return

        if self._fatal_reason is not None:
            await self._send_error(conn, self._fatal_reason)
            return
        window_lease, win_meta, win_ver = self._snapshot_window()
        if window_lease is None or window_lease.isolated:
            await self._send_error(conn, "NIXL server fixed window is unavailable")
            return

        try:
            op = Operation(msg.operation)
            params, assembler = await self._loop.run_in_executor(
                self._worker_executor,
                lambda: (
                    decode_bytes(msg.params),
                    PayloadAssembler(msg.stream_meta, expected_total_bytes=msg.total_bytes),
                ),
            )
        except Exception as exc:
            await self._send_exc_error(conn, exc)
            return

        received = 0
        while True:
            remaining = msg.total_bytes - received
            win_len = min(self._window_bytes, remaining) if remaining > 0 else 0
            lease_id = self._next_lease()
            ready_msg = WindowReady(
                lease_id=lease_id,
                segment=self._agent_name,
                addr=window_lease.ptr,
                window_len=win_len,
                total_bytes=msg.total_bytes,
                is_last=(remaining <= win_len),
                remote_meta=win_meta if conn.sent_meta_version != win_ver else None,
            )
            status, ack = await self._expose_and_wait_ack(
                conn, lease_id, ready_msg, win_ver, deadline, msg.confirm_grace_s
            )
            if status == _ExposeStatus.LOST_PROOF:
                return
            if status == _ExposeStatus.NOT_EXPOSED:
                if not conn.closed:
                    await self._send_error(conn, "PUT expired before exposing write window")
                return
            assert ack is not None

            if ack.is_last and ack.written_len == 0 and received < msg.total_bytes:
                conn.sent_meta_version = 0
                return

            if ack.written_len < 0 or ack.written_len > win_len or received + ack.written_len > msg.total_bytes:
                await self._send_error(
                    conn,
                    f"Invalid WindowAck bounds: written={ack.written_len}, win={win_len}, "
                    f"received={received}, total={msg.total_bytes}",
                )
                return
            if not ack.is_last and time.monotonic() >= deadline:
                await self._send_error(conn, "PUT timed out before next chunk")
                return

            if ack.written_len > 0:
                try:
                    await self._loop.run_in_executor(
                        self._worker_executor,
                        self._consume_put_window,
                        assembler,
                        window_lease,
                        received,
                        ack.written_len,
                    )
                except Exception as exc:
                    await self._send_exc_error(conn, exc)
                    return
                received += ack.written_len

            if ack.is_last:
                if received != msg.total_bytes:
                    await self._send_error(conn, f"PUT total mismatch: received={received}, expected={msg.total_bytes}")
                    return
                try:
                    header = RequestHeader(op, params)

                    def commit(hdr: RequestHeader = header, asm: PayloadAssembler = assembler) -> PayloadReply:
                        return self._invoke_handler(hdr, asm.finish())

                    storage_reply = await self._loop.run_in_executor(self._worker_executor, commit)
                    resp_meta = encode_bytes(storage_reply.meta)
                except Exception as exc:
                    await self._send_exc_error(conn, exc)
                    return
                await self._try_send(conn, FinalResp(meta=resp_meta), deadline=deadline)
                return

            if received >= msg.total_bytes:
                await self._send_error(conn, "PUT reached total_bytes without is_last=True")
                return

    def _exec_get_prepare(self, msg: GetReq) -> tuple[PayloadPlan | None, dict[str, Any], bytes, bytes | None]:
        reply = self._invoke_handler(RequestHeader(Operation("GET"), decode_bytes(msg.params)), None)
        plan = prepare_payload_plan(reply.payload or {})
        try:
            meta_bytes = encode_bytes(reply.meta)
            layout = plan.layout
            if plan.total_bytes <= self._cfg.inline_threshold_bytes:
                inline = bytearray(plan.total_bytes)
                if plan.total_bytes > 0:
                    with memoryview(inline) as mv:
                        plan.write_slice(mv, 0, plan.total_bytes)
                plan.close()
                return None, layout, meta_bytes, bytes(inline)
            return plan, layout, meta_bytes, None
        except BaseException:
            plan.close()
            raise

    @staticmethod
    def _stage_get_chunk(plan: PayloadPlan, lease: BufferLease, offset: int, length: int) -> None:
        with lease.view() as mv:
            plan.write_slice(mv, offset, length)

    async def _run_get(self, item: _QueuedReq) -> None:
        assert self._loop is not None
        conn, msg, deadline = item.conn, item.msg, item.deadline
        assert isinstance(msg, GetReq)
        try:
            plan, layout, meta_bytes, inline_bytes = await self._loop.run_in_executor(
                self._worker_executor, self._exec_get_prepare, msg
            )
        except Exception as exc:
            await self._send_exc_error(conn, exc)
            return

        try:
            if inline_bytes is not None:
                await self._try_send(
                    conn,
                    FinalResp(meta=meta_bytes, inline=inline_bytes, stream_meta=layout),
                    deadline=deadline,
                )
                return

            assert plan is not None
            if self._fatal_reason is not None:
                await self._send_error(conn, self._fatal_reason)
                return
            window_lease, win_meta, win_ver = self._snapshot_window()
            if window_lease is None or window_lease.isolated:
                await self._send_error(conn, "NIXL server fixed window is unavailable")
                return

            offset = 0
            first = True
            while True:
                if time.monotonic() >= deadline:
                    await self._send_error(conn, "GET timed out before staging chunk")
                    return
                chunk_len = min(self._window_bytes, plan.total_bytes - offset)
                is_last = (offset + chunk_len) >= plan.total_bytes
                if chunk_len > 0:
                    try:
                        await self._loop.run_in_executor(
                            self._worker_executor, self._stage_get_chunk, plan, window_lease, offset, chunk_len
                        )
                    except Exception as exc:
                        await self._send_exc_error(conn, exc)
                        return

                lease_id = self._next_lease()
                ready_msg = WindowReady(
                    lease_id=lease_id,
                    segment=self._agent_name,
                    addr=window_lease.ptr,
                    window_len=chunk_len,
                    total_bytes=plan.total_bytes,
                    is_last=is_last,
                    stream_meta=layout if first else None,
                    meta=meta_bytes if first else None,
                    remote_meta=win_meta if conn.sent_meta_version != win_ver else None,
                )
                status, ack = await self._expose_and_wait_ack(
                    conn, lease_id, ready_msg, win_ver, deadline, msg.confirm_grace_s
                )
                if status == _ExposeStatus.LOST_PROOF:
                    return
                if status == _ExposeStatus.NOT_EXPOSED:
                    if not conn.closed:
                        await self._send_error(conn, "GET expired before exposing read window")
                    return
                assert ack is not None
                if ack.is_last:
                    if not is_last:
                        conn.sent_meta_version = 0
                    return
                if is_last:
                    await self._send_error(conn, "Received non-final WindowAck after final GET chunk")
                    return
                offset += chunk_len
                first = False
        finally:
            if plan is not None:
                plan.close()

    def shutdown(self) -> None:
        """Stop admitting requests, drain handler work, and release or isolate the staging window."""
        with self._shutdown_lock:
            if self._closed:
                return
            self._closed = True

        self._signal_loop_stop()
        thread_exited = True
        if self._thread is not None and self._thread.is_alive():
            if threading.current_thread() is not self._thread:
                self._thread.join(timeout=10.0)
            thread_exited = not self._thread.is_alive()
        self._thread = None

        self._worker_executor.shutdown(wait=True, cancel_futures=True)

        with self._state_lock:
            can_release = thread_exited and self._fatal_reason is None and self._active is None
            lease = self._window_lease
            pool = self._pool
            self._window_lease = None
            self._pool = None

        if lease is not None:
            if can_release:
                lease.release()
            else:
                lease.isolate()
        if pool is not None:
            pool.close()
        self._agent = None
