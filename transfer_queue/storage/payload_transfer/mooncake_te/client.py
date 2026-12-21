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

"""Client-side active RDMA endpoint for ``MooncakeTEPayloadTransfer``.

- Client initiates all RDMA operations (``transfer_sync_write`` for PUT/UPDATE,
  ``transfer_sync_read`` for GET) and never exposes local memory addresses to StorageUnits.
- Per-SU requests serialize across event loops via ``_AsyncPeerSlot`` over simple 1-in-1-out
  persistent TCP connections (no connection multiplexing or background reader tasks).
- Each per-SU request uses a straightforward single-slot loop over the fixed-slot pre-registered
  buffer pool; ``AsyncSimpleStorageManager`` naturally overlaps CPU staging and RDMA across
  concurrent StorageUnits, and GET sends ``WindowAck`` right after RDMA READ so the StorageUnit
  stages the next chunk while the client unpacks locally.
- Two-layer timeout: ``request_timeout_s`` bounds queuing, signaling, and pre-TE waits via
  ``Future.cancel()``; already-started native TE calls run natively without outer ``wait_for``.
"""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import functools
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from transfer_queue.storage.payload_transfer.base import Operation, PayloadReply, RequestHeader
from transfer_queue.storage.payload_transfer.buffer_pool import (
    BufferLease,
    BufferPoolClosedError,
    BufferPoolIsolatedError,
    RegisteredBufferPool,
)
from transfer_queue.storage.payload_transfer.codec import (
    PayloadAssembler,
    PayloadPlan,
    decode_control_object,
    encode_control_object,
    prepare_payload_plan,
)
from transfer_queue.storage.payload_transfer.errors import StorageRejected, TransferError, TransferTimeout
from transfer_queue.storage.payload_transfer.mooncake_te.signaling import (
    DEFAULT_STREAM_READER_LIMIT,
    ClientSignalingConnection,
    ErrorResp,
    FinalResp,
    GetReq,
    PutReq,
    SignalingMessage,
    WindowAck,
    WindowReady,
    configure_tcp_socket,
)
from transfer_queue.storage.payload_transfer.mooncake_te.utils import (
    TransferEngineProtocol,
    _init_engine_and_pool,
    _MooncakeTESettings,
    _parse_bind_host_and_engine_host,
    _resolve_endpoint_host,
    resolve_effective_protocol,
)
from transfer_queue.utils.common import CPU_COUNT, TQ_NUM_THREADS, set_pytorch_auto_parallel_threads
from transfer_queue.utils.logging_utils import get_logger
from transfer_queue.utils.rdma_utils import discover_rdma_devices
from transfer_queue.utils.zmq_utils import get_node_ip_address

logger = get_logger(__name__)

_RDMA_EXECUTOR_WORKERS = 32
_COPY_EXECUTOR_WORKERS = 8


def _resolve_fut_noop(fut: asyncio.Future[None]) -> None:
    if not fut.done():
        fut.set_result(None)


def _resolve_bool_fut(fut: asyncio.Future[bool], result: bool | None, exc: BaseException | None) -> None:
    if fut.done():
        return
    if exc is not None:
        fut.set_exception(exc)
    else:
        assert result is not None
        fut.set_result(result)


class _SlotWaiter:
    __slots__ = ("loop", "future", "granted")

    def __init__(self, loop: asyncio.AbstractEventLoop, future: asyncio.Future[None]) -> None:
        self.loop = loop
        self.future = future
        self.granted = False


class _AsyncPeerSlot:
    """Cross-loop FIFO gate serializing requests from this client to one StorageUnit."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._busy = False
        self._closed = False
        self._waiters: collections.deque[_SlotWaiter] = collections.deque()

    def _handoff_locked(self) -> _SlotWaiter | None:
        while self._waiters:
            nxt = self._waiters.popleft()
            if nxt.loop.is_closed():
                continue
            nxt.granted = True
            return nxt
        self._busy = False
        return None

    def _dispatch_grant(self, waiter: _SlotWaiter | None) -> None:
        while waiter is not None:
            try:
                waiter.loop.call_soon_threadsafe(_resolve_fut_noop, waiter.future)
                return
            except RuntimeError:
                with self._lock:
                    if not waiter.granted:
                        return
                    waiter.granted = False
                    waiter = self._handoff_locked()

    async def acquire(self, deadline: float) -> None:
        """Acquire this SU slot asynchronously within ``deadline``."""
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._closed:
                raise TransferError("MooncakeTE client is shut down", transient=False)
            if not self._busy:
                self._busy = True
                return
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TransferTimeout("Timed out waiting for per-SU request slot", transient=True)
            waiter = _SlotWaiter(loop, loop.create_future())
            self._waiters.append(waiter)

        try:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise asyncio.TimeoutError
            await asyncio.wait_for(waiter.future, timeout=rem)
        except BaseException as exc:
            handoff: _SlotWaiter | None = None
            with self._lock:
                if waiter.granted:
                    waiter.granted = False
                    if isinstance(exc, asyncio.TimeoutError) and not self._closed:
                        return
                    handoff = self._handoff_locked()
                else:
                    try:
                        self._waiters.remove(waiter)
                    except ValueError:
                        pass
            if handoff is not None:
                self._dispatch_grant(handoff)
            if isinstance(exc, asyncio.TimeoutError):
                raise TransferTimeout("Timed out waiting for per-SU request slot", transient=True) from exc
            raise

        handoff = None
        with self._lock:
            was_granted = waiter.granted
            waiter.granted = False
            closed_now = self._closed
            if closed_now and was_granted:
                handoff = self._handoff_locked()
        if handoff is not None:
            self._dispatch_grant(handoff)
        if closed_now:
            raise TransferError("MooncakeTE client is shut down", transient=False)

    def release(self) -> None:
        """Release the slot and hand ownership directly to the next queued coroutine."""
        with self._lock:
            nxt = self._handoff_locked()
        if nxt is not None:
            self._dispatch_grant(nxt)

    def close(self) -> None:
        """Close the slot and wake all queued waiters immediately."""
        with self._lock:
            self._closed = True
            waiters = list(self._waiters)
            self._waiters.clear()
        for w in waiters:
            try:
                w.loop.call_soon_threadsafe(_resolve_fut_noop, w.future)
            except RuntimeError:
                pass


async def _run_copy_on_lease(
    loop: asyncio.AbstractEventLoop,
    executor: concurrent.futures.ThreadPoolExecutor,
    lease: BufferLease,
    work_fn: Callable[[memoryview], None],
    *,
    on_cancel_finish: Callable[[], None] | None = None,
) -> None:
    """Run ``work_fn(mv)`` on ``lease.view()`` inside ``executor``.

    On ``asyncio.CancelledError``, ownership of releasing ``lease`` (and invoking
    ``on_cancel_finish``) transfers to the worker thread so neither ``lease`` nor an
    associated ``PayloadPlan`` is torn down while ``work_fn`` is still executing.
    """
    lock = threading.Lock()
    finished = False
    abandoned = False

    def _run() -> None:
        nonlocal finished
        try:
            with lock:
                skip = abandoned
            if not skip:
                with lease.view() as mv:
                    work_fn(mv)
        finally:
            with lock:
                finished = True
                release_here = abandoned
            if release_here:
                lease.release()
                if on_cancel_finish is not None:
                    on_cancel_finish()

    fut = loop.run_in_executor(executor, _run)
    try:
        await asyncio.shield(fut)
    except asyncio.CancelledError:
        fut.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
        with lock:
            already_done = finished
            if not already_done:
                abandoned = True
        if already_done:
            lease.release()
            if on_cancel_finish is not None:
                on_cancel_finish()
        raise


@dataclass
class _LoopClientState:
    loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop]
    conns: dict[tuple[str, int], ClientSignalingConnection] = field(default_factory=dict)


class _MooncakeTEClient:
    """Dedicated client-side Mooncake TE + 1-in-1-out TCP signaling endpoint."""

    def __init__(self, cfg: _MooncakeTESettings) -> None:
        self._cfg = cfg
        self._shutdown_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._closed = False
        self._fatal_error: TransferError | None = None

        device_hint = cfg.devices or ""
        probed_protocol = resolve_effective_protocol(cfg.protocol, device_hint)
        if probed_protocol == "rdma":
            if cfg.affinity_plan is not None and cfg.affinity_plan.nic_devices:
                device_str = ",".join(cfg.affinity_plan.nic_devices)
                numa_node = cfg.affinity_plan.numa_node
            else:
                # Pass all active high-speed HCAs to Mooncake TE so its native topology matrix
                # handles NVIDIA GPU, K8s GPU UUID, Ascend NPU, and CPU-only hosts uniformly.
                discovered = discover_rdma_devices(allowed_devices=cfg.devices)
                device_str = ",".join(d.name for d in discovered) if discovered else device_hint
                numa_node = cfg.affinity_plan.numa_node if cfg.affinity_plan is not None else None
        else:
            device_str = ""
            numa_node = cfg.affinity_plan.numa_node if cfg.affinity_plan is not None else None

        has_explicit_host = bool(cfg.local_hostname and cfg.local_hostname.strip())
        raw_host = _resolve_endpoint_host(
            explicit_host=cfg.local_hostname,
            default_host="" if has_explicit_host else get_node_ip_address(),
            protocol=probed_protocol,
            device_name=device_str,
        )
        bind_host, engine_host, has_explicit_port = _parse_bind_host_and_engine_host(raw_host)

        self._engine: TransferEngineProtocol | None = None
        self._pool: RegisteredBufferPool | None = None
        self._engine, self._segment_name, self._actual_protocol, self._pool = _init_engine_and_pool(
            cfg,
            role="client",
            bind_host=bind_host,
            engine_host=engine_host,
            has_explicit_port=has_explicit_port,
            requested_protocol=cfg.protocol,
            probed_protocol=probed_protocol,
            device_name=device_str,
            numa_node=numa_node,
            pool_capacity_bytes=cfg.client_buffer_pool_bytes,
            slot_bytes=cfg.client_slot_bytes,
            max_isolated_slots=0,
        )

        self._rdma_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=_RDMA_EXECUTOR_WORKERS,
            thread_name_prefix=f"tq-te-cli-rdma-{cfg.owner_id}",
        )
        copy_threads = min(TQ_NUM_THREADS, CPU_COUNT)
        if cfg.affinity_plan is not None and cfg.affinity_plan.cpu_set:
            copy_threads = min(copy_threads, len(cfg.affinity_plan.cpu_set))
        self._copy_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=_COPY_EXECUTOR_WORKERS,
            thread_name_prefix=f"tq-te-cli-copy-{cfg.owner_id}",
            initializer=functools.partial(
                set_pytorch_auto_parallel_threads,
                target_num_threads=max(1, copy_threads),
                info=f"[{cfg.owner_id}] te_cli_copy",
            ),
        )
        self._peer_lock = threading.Lock()
        self._peer_slots: dict[tuple[str, int], _AsyncPeerSlot] = {}
        self._loop_lock = threading.Lock()
        self._loop_states: dict[int, _LoopClientState] = {}

    @property
    def engine(self) -> TransferEngineProtocol | None:
        """Return the underlying TransferEngine instance, if active."""
        return self._engine

    @property
    def buffer_pool(self) -> RegisteredBufferPool | None:
        """Return the client's fixed-slot staging buffer pool, if active."""
        return self._pool

    @property
    def segment_name(self) -> str:
        """Return the client's Mooncake segment name."""
        return self._segment_name

    @property
    def fatal_error(self) -> TransferError | None:
        """Return the terminal error if this client entered fatal state."""
        return self._fatal_error

    def _check_usable(self) -> None:
        if self._fatal_error is not None:
            raise self._fatal_error
        if self._closed:
            raise TransferError("MooncakeTE client is shut down", transient=False)

    def _require_pool(self) -> RegisteredBufferPool:
        self._check_usable()
        if self._pool is None:
            raise TransferError("MooncakeTE client is shut down", transient=False)
        return self._pool

    def _require_engine(self) -> TransferEngineProtocol:
        self._check_usable()
        if self._engine is None:
            raise TransferError("MooncakeTE client is shut down", transient=False)
        return self._engine

    def _trigger_fatal(self, reason: str, *, isolate_lease: BufferLease | None = None) -> TransferError:
        if isolate_lease is not None:
            isolate_lease.isolate()
        first = False
        with self._state_lock:
            if self._fatal_error is None:
                self._fatal_error = TransferError(
                    f"[{self._cfg.owner_id}] MooncakeTE client fatal: {reason}", transient=False
                )
                self._closed = True
                first = True
            err = self._fatal_error
        if first:
            logger.critical("[%s]: MooncakeTE client entering fatal state: %s", self._cfg.owner_id, reason)
            if self._pool is not None:
                self._pool.close()
            with self._peer_lock:
                for slot in self._peer_slots.values():
                    slot.close()
            self._close_all_connections()
        return err

    def _close_all_connections(self) -> None:
        with self._loop_lock:
            states = list(self._loop_states.values())
            self._loop_states.clear()
        for st in states:
            loop = st.loop_ref()
            conns = list(st.conns.values())
            st.conns.clear()
            for conn in conns:
                if loop is not None and not loop.is_closed() and loop.is_running():
                    try:
                        loop.call_soon_threadsafe(conn.close)
                        continue
                    except RuntimeError:
                        pass
                conn.close()

    def _get_peer_slot(self, peer_key: tuple[str, int]) -> _AsyncPeerSlot:
        with self._peer_lock:
            slot = self._peer_slots.get(peer_key)
            if slot is None:
                slot = _AsyncPeerSlot()
                if self._closed or self._fatal_error is not None:
                    slot.close()
                self._peer_slots[peer_key] = slot
            return slot

    def _get_loop_state(self) -> _LoopClientState:
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        stale: list[_LoopClientState] = []
        with self._loop_lock:
            for lid, st in list(self._loop_states.items()):
                ref = st.loop_ref()
                if ref is None or ref.is_closed():
                    stale.append(self._loop_states.pop(lid))
            state = self._loop_states.get(loop_id)
            if state is None:
                state = _LoopClientState(loop_ref=weakref.ref(loop))
                self._loop_states[loop_id] = state
        for st in stale:
            for conn in list(st.conns.values()):
                conn.close()
            st.conns.clear()
        return state

    @staticmethod
    def _on_conn_closed(
        state: _LoopClientState, peer_key: tuple[str, int], closed_conn: ClientSignalingConnection
    ) -> None:
        if state.conns.get(peer_key) is closed_conn:
            state.conns.pop(peer_key, None)

    async def _get_connection(
        self, state: _LoopClientState, peer_key: tuple[str, int], deadline: float
    ) -> ClientSignalingConnection:
        self._check_usable()
        existing = state.conns.get(peer_key)
        if existing is not None:
            if existing.is_usable:
                return existing
            existing.close()
        rem = deadline - time.monotonic()
        host, port = peer_key
        if rem <= 0:
            raise TransferTimeout(f"Timed out connecting to MooncakeTE peer {host}:{port}", transient=True)
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port, limit=DEFAULT_STREAM_READER_LIMIT), timeout=rem
            )
        except asyncio.TimeoutError as exc:
            raise TransferTimeout(f"Timed out connecting to MooncakeTE peer {host}:{port}", transient=True) from exc
        except OSError as exc:
            raise TransferError(f"Failed connecting to MooncakeTE peer {host}:{port}: {exc}", transient=True) from exc
        configure_tcp_socket(writer)
        conn = ClientSignalingConnection(
            peer_key,
            reader,
            writer,
            on_closed=lambda pk, c: self._on_conn_closed(state, pk, c),
            max_frame_bytes=self._cfg.max_frame_bytes,
        )
        state.conns[peer_key] = conn
        return conn

    async def _acquire_slot(self, deadline: float) -> BufferLease:
        pool = self._require_pool()
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TransferTimeout("Timed out acquiring client staging slot", transient=True)
        try:
            return await pool.acquire_async(timeout=rem)
        except TimeoutError as exc:
            raise TransferTimeout("Timed out acquiring client staging slot", transient=True) from exc
        except (BufferPoolClosedError, BufferPoolIsolatedError) as exc:
            self._check_usable()
            raise TransferError(f"MooncakeTE client buffer pool unavailable: {exc}", transient=False) from exc

    async def _send_msg(
        self,
        conn: ClientSignalingConnection,
        msg: SignalingMessage,
        deadline: float,
        *,
        wire_bytes: int = 0,
        label: str = "MooncakeTE send timed out",
        transient_after_wire: bool = True,
        on_wire: Callable[[], None] | None = None,
    ) -> None:
        wrote = False

        def _mark() -> None:
            nonlocal wrote
            wrote = True
            if on_wire is not None:
                on_wire()

        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TransferTimeout(label, wire_bytes=wire_bytes, transient=(self._fatal_error is None))
        try:
            await asyncio.wait_for(conn.send(msg, on_wire=_mark), timeout=rem)
        except asyncio.TimeoutError as exc:
            if wrote:
                conn.close()
            raise TransferTimeout(
                label,
                wire_bytes=wire_bytes,
                transient=(self._fatal_error is None) and ((not wrote) or transient_after_wire),
            ) from exc
        except TransferError as exc:
            if wrote:
                conn.close()
            if ((wrote and not transient_after_wire) or self._fatal_error is not None) and exc.transient:
                raise TransferError(str(exc), transient=False) from exc
            raise

    async def _recv_msg(
        self,
        conn: ClientSignalingConnection,
        deadline: float,
        *,
        wire_bytes: int = 0,
        label: str = "MooncakeTE reply timed out",
        transient: bool = True,
        close_on_pre_timeout: bool = True,
    ) -> SignalingMessage:
        rem = deadline - time.monotonic()
        if rem <= 0:
            if close_on_pre_timeout:
                conn.close()
            raise TransferTimeout(label, wire_bytes=wire_bytes, transient=transient)
        try:
            msg = await asyncio.wait_for(conn.recv(), timeout=rem)
        except asyncio.TimeoutError as exc:
            conn.close()
            raise TransferTimeout(label, wire_bytes=wire_bytes, transient=transient) from exc
        except TransferError as exc:
            if not transient and exc.transient:
                raise TransferError(str(exc), transient=False) from exc
            raise
        if isinstance(msg, ErrorResp):
            if msg.rejected:
                raise StorageRejected(msg.message, missing_key=msg.missing_key)
            raise TransferError(msg.message, transient=msg.transient)
        return msg

    async def _settle_on_error(
        self,
        conn: ClientSignalingConnection | None,
        lease_id: int | None,
        exc: BaseException,
        *,
        awaiting_next_ready: bool = False,
    ) -> None:
        if conn is None or conn.closed:
            return
        if isinstance(exc, asyncio.CancelledError):
            conn.close()
            return
        if lease_id is None and awaiting_next_ready:
            # Non-final WindowAck already hit the wire; SU may have exposed the next WindowReady while
            # local unpack was finishing. Briefly catch and settle it so SU avoids isolating its window.
            try:
                in_flight = await asyncio.wait_for(conn.recv(), timeout=0.5)
            except Exception:
                conn.close()
                return
            if isinstance(in_flight, WindowReady):
                lease_id = in_flight.lease_id
            else:
                if not isinstance(in_flight, ErrorResp):
                    conn.close()
                return
        if lease_id is None:
            conn.close()
            return
        abort_flag = self._fatal_error is not None
        try:
            await asyncio.wait_for(
                conn.send(WindowAck(lease_id=lease_id, written_len=0, is_last=True, abort=abort_flag)),
                timeout=2.0,
            )
            if abort_flag:
                conn.close()
        except Exception:
            conn.close()

    async def _rdma_transfer(
        self,
        *,
        kind: str,
        server_seg: str,
        local_lease: BufferLease,
        local_ptr: int,
        remote_addr: int,
        length: int,
        deadline: float,
        wire_bytes: int = 0,
    ) -> None:
        """Execute one native ``transfer_sync_write`` / ``transfer_sync_read`` with two-layer timeout."""
        self._check_usable()
        if time.monotonic() >= deadline:
            raise TransferTimeout(
                f"MooncakeTE RDMA {kind.upper()} timed out before submission (seg={server_seg})",
                wire_bytes=wire_bytes,
                transient=(self._fatal_error is None),
            )
        engine = self._require_engine()
        loop = asyncio.get_running_loop()
        fn = engine.transfer_sync_write if kind == "write" else engine.transfer_sync_read

        def _do_native() -> bool:
            if self._closed or self._fatal_error is not None or time.monotonic() >= deadline:
                return False
            try:
                rc = fn(server_seg, local_ptr, remote_addr, length)
            except BaseException as exc:
                raise self._trigger_fatal(
                    f"Client transfer_sync_{kind} raised (seg={server_seg}, len={length}): {exc}",
                    isolate_lease=local_lease,
                ) from exc
            if rc != 0:
                raise self._trigger_fatal(
                    f"Client RDMA {kind.upper()} returned code {rc} (seg={server_seg}, len={length})",
                    isolate_lease=local_lease,
                )
            return True

        try:
            raw_fut = self._rdma_executor.submit(_do_native)
        except RuntimeError as exc:
            self._check_usable()
            raise TransferError("MooncakeTE client is shut down", transient=False) from exc

        done_fut: asyncio.Future[bool] = loop.create_future()

        def _bridge(f: concurrent.futures.Future[bool]) -> None:
            if f.cancelled() or loop.is_closed():
                return
            exc = f.exception()
            loop.call_soon_threadsafe(_resolve_bool_fut, done_fut, None if exc is not None else f.result(), exc)

        raw_fut.add_done_callback(_bridge)

        try:
            try:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise asyncio.TimeoutError
                executed = await asyncio.wait_for(asyncio.shield(done_fut), timeout=rem)
            except asyncio.TimeoutError:
                if raw_fut.cancel():
                    raise TransferTimeout(
                        f"MooncakeTE RDMA {kind.upper()} timed out in queue before TE (seg={server_seg})",
                        wire_bytes=wire_bytes,
                        transient=(self._fatal_error is None),
                    ) from None
                # Already entered native TE: await native completion without outer Python wait_for.
                executed = await asyncio.shield(done_fut)
        except asyncio.CancelledError:
            done_fut.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
            if not raw_fut.cancel() and not (raw_fut.done() and raw_fut.exception() is None):
                self._trigger_fatal(
                    f"Client RDMA {kind.upper()} cancelled with native op in flight (seg={server_seg})",
                    isolate_lease=local_lease,
                )
            raise

        if not executed:
            self._check_usable()
            raise TransferTimeout(
                f"MooncakeTE RDMA {kind.upper()} expired before entering TE (seg={server_seg})",
                wire_bytes=wire_bytes,
                transient=(self._fatal_error is None),
            )

    async def request(
        self, peer_key: tuple[str, int], header: RequestHeader, *, send: dict[str, Any] | None = None
    ) -> PayloadReply:
        """Execute one ``PUT``, ``UPDATE``, or ``GET`` against ``peer_key``."""
        self._check_usable()
        deadline = time.monotonic() + self._cfg.request_timeout_s
        slot = self._get_peer_slot(peer_key)
        await slot.acquire(deadline)
        try:
            self._check_usable()
            state = self._get_loop_state()
            if header.operation == Operation.GET:
                return await self._do_get(state, peer_key, header, deadline)
            assert send is not None
            return await self._do_put(state, peer_key, header, send, deadline)
        finally:
            slot.release()

    async def _do_inline_put(
        self,
        state: _LoopClientState,
        peer_key: tuple[str, int],
        op_name: str,
        params_bytes: bytes,
        plan: PayloadPlan,
        wire_bytes: int,
        deadline: float,
    ) -> PayloadReply:
        """Send a small PUT/UPDATE inline in 1 RTT without acquiring a staging slot."""
        inline = _pack_inline_sync(plan)
        conn = await self._get_connection(state, peer_key, deadline)
        sent = False

        def _mark_sent() -> None:
            nonlocal sent
            sent = True

        try:
            await self._send_msg(
                conn,
                PutReq(
                    operation=op_name,
                    params=params_bytes,
                    stream_meta=plan.layout,
                    total_bytes=plan.total_bytes,
                    inline=inline,
                    deadline_s=max(deadline - time.monotonic(), 0.001),
                    confirm_grace_s=self._cfg.confirm_grace_timeout_s,
                ),
                deadline,
                wire_bytes=wire_bytes,
                label=f"MooncakeTE {op_name} timed out (inline)",
                transient_after_wire=False,
                on_wire=_mark_sent,
            )
            reply = await self._recv_msg(
                conn,
                deadline,
                wire_bytes=wire_bytes,
                label=f"MooncakeTE {op_name} timed out awaiting reply (inline)",
                transient=False,
            )
        except BaseException as exc:
            if sent and not isinstance(exc, StorageRejected):
                conn.close()
            raise
        if not isinstance(reply, FinalResp):
            conn.close()
            raise TransferError(f"Unexpected inline PUT reply: {type(reply).__name__}", transient=False)
        return PayloadReply(meta=decode_control_object(reply.meta), payload=None, wire_bytes=wire_bytes)

    async def _do_put(
        self,
        state: _LoopClientState,
        peer_key: tuple[str, int],
        header: RequestHeader,
        send: dict[str, Any],
        deadline: float,
    ) -> PayloadReply:
        self._require_pool()
        loop = asyncio.get_running_loop()
        op_name = header.operation.value
        params_bytes, built_plan = await loop.run_in_executor(
            self._copy_executor,
            lambda: (encode_control_object(header.params), prepare_payload_plan(send)),
        )
        plan: PayloadPlan | None = built_plan
        wire_bytes = built_plan.total_bytes + len(params_bytes)

        try:
            if built_plan.total_bytes <= self._cfg.inline_threshold_bytes:
                return await self._do_inline_put(
                    state, peer_key, op_name, params_bytes, built_plan, wire_bytes, deadline
                )

            lease: BufferLease | None = await self._acquire_slot(deadline)
            put_conn: ClientSignalingConnection | None = None
            active_lease_id: int | None = None

            def _clear_lease() -> None:
                nonlocal active_lease_id
                active_lease_id = None

            try:
                put_conn = await self._get_connection(state, peer_key, deadline)
                await self._send_msg(
                    put_conn,
                    PutReq(
                        operation=op_name,
                        params=params_bytes,
                        stream_meta=built_plan.layout,
                        total_bytes=built_plan.total_bytes,
                        deadline_s=max(deadline - time.monotonic(), 0.001),
                        confirm_grace_s=self._cfg.confirm_grace_timeout_s,
                    ),
                    deadline,
                    wire_bytes=wire_bytes,
                    label=f"MooncakeTE {op_name} timed out sending PutReq",
                    transient_after_wire=True,
                )
                ready = await self._recv_msg(
                    put_conn,
                    deadline,
                    wire_bytes=wire_bytes,
                    label=f"MooncakeTE {op_name} timed out waiting for WindowReady",
                    transient=True,
                )
                if not isinstance(ready, WindowReady):
                    put_conn.close()
                    raise TransferError(f"Unexpected PUT start reply: {type(ready).__name__}", transient=False)

                active_lease_id = ready.lease_id
                stream_offset = 0

                while stream_offset < built_plan.total_bytes:
                    su_seg, su_addr, su_win = ready.segment, ready.addr, ready.window_len
                    if su_win <= 0:
                        raise TransferError(f"Invalid PUT window_len={su_win}", transient=False)
                    su_written = 0

                    while su_written < su_win and stream_offset < built_plan.total_bytes:
                        if time.monotonic() >= deadline:
                            raise TransferTimeout(
                                f"MooncakeTE {op_name} timed out before chunk write",
                                wire_bytes=wire_bytes,
                                transient=(self._fatal_error is None),
                            )
                        assert lease is not None
                        take = min(lease.size, su_win - su_written, built_plan.total_bytes - stream_offset)
                        try:
                            await _run_copy_on_lease(
                                loop,
                                self._copy_executor,
                                lease,
                                functools.partial(built_plan.write_slice, stream_offset=stream_offset, length=take),
                                on_cancel_finish=built_plan.close,
                            )
                        except asyncio.CancelledError:
                            lease = None
                            plan = None
                            raise
                        if time.monotonic() >= deadline:
                            raise TransferTimeout(
                                f"MooncakeTE {op_name} timed out after local staging",
                                wire_bytes=wire_bytes,
                                transient=(self._fatal_error is None),
                            )

                        await self._rdma_transfer(
                            kind="write",
                            server_seg=su_seg,
                            local_lease=lease,
                            local_ptr=lease.ptr,
                            remote_addr=su_addr + su_written,
                            length=take,
                            deadline=deadline,
                            wire_bytes=wire_bytes,
                        )
                        su_written += take
                        stream_offset += take

                        if time.monotonic() >= deadline:
                            raise TransferTimeout(
                                f"MooncakeTE {op_name} timed out after chunk write settled",
                                wire_bytes=wire_bytes,
                                transient=(self._fatal_error is None),
                            )

                    is_last = stream_offset >= built_plan.total_bytes
                    if is_last and lease is not None:
                        lease.release()
                        lease = None

                    assert active_lease_id is not None
                    commit_id = active_lease_id
                    await self._send_msg(
                        put_conn,
                        WindowAck(lease_id=commit_id, written_len=su_written, is_last=is_last, abort=False),
                        deadline,
                        wire_bytes=wire_bytes,
                        label=f"MooncakeTE {op_name} timed out sending WindowAck",
                        transient_after_wire=(not is_last),
                        on_wire=_clear_lease,
                    )
                    reply = await self._recv_msg(
                        put_conn,
                        deadline,
                        wire_bytes=wire_bytes,
                        label=f"MooncakeTE {op_name} timed out awaiting commit reply",
                        transient=(not is_last),
                    )
                    if is_last:
                        if not isinstance(reply, FinalResp):
                            put_conn.close()
                            raise TransferError(f"Unexpected final PUT reply: {type(reply).__name__}", transient=False)
                        return PayloadReply(meta=decode_control_object(reply.meta), payload=None, wire_bytes=wire_bytes)
                    if not isinstance(reply, WindowReady) or reply.lease_id <= commit_id:
                        put_conn.close()
                        raise TransferError(f"Unexpected PUT continuation reply: {reply!r}", transient=False)
                    ready = reply
                    active_lease_id = ready.lease_id

                raise TransferError("PUT loop ended without FinalResp", transient=False)
            except BaseException as exc:
                await self._settle_on_error(put_conn, active_lease_id, exc)
                raise
            finally:
                if lease is not None:
                    lease.release()
        finally:
            if plan is not None:
                plan.close()

    @staticmethod
    def _decode_inline_get(resp: FinalResp) -> tuple[dict[str, Any], dict[str, Any]]:
        if resp.stream_meta is None or resp.inline is None:
            raise TransferError("Malformed inline GET FinalResp: missing stream_meta or inline bytes", transient=False)
        asm = PayloadAssembler(resp.stream_meta, expected_total_bytes=len(resp.inline))
        if len(resp.inline) > 0:
            with memoryview(resp.inline) as mv:
                asm.consume_slice(mv, 0, len(resp.inline))
        return decode_control_object(resp.meta), asm.finish()

    async def _do_get(
        self,
        state: _LoopClientState,
        peer_key: tuple[str, int],
        header: RequestHeader,
        deadline: float,
    ) -> PayloadReply:
        self._require_pool()
        loop = asyncio.get_running_loop()
        if header.params.get("data_parser") is not None or header.params.get("parser_args") is not None:
            params_bytes = await loop.run_in_executor(self._copy_executor, encode_control_object, header.params)
        else:
            params_bytes = encode_control_object(header.params)

        # Acquire a local staging slot before sending GetReq so a saturated client pool never stalls
        # an SU after it has exposed its single fixed window (preventing cross-SU deadlock).
        recv_lease: BufferLease | None = await self._acquire_slot(deadline)
        conn: ClientSignalingConnection | None = None
        active_lease_id: int | None = None
        awaiting_next_ready = False

        def _mark_ack_sent(*, expect_next: bool) -> None:
            nonlocal active_lease_id, awaiting_next_ready
            active_lease_id = None
            awaiting_next_ready = expect_next

        try:
            conn = await self._get_connection(state, peer_key, deadline)
            await self._send_msg(
                conn,
                GetReq(
                    params=params_bytes,
                    deadline_s=max(deadline - time.monotonic(), 0.001),
                    confirm_grace_s=self._cfg.confirm_grace_timeout_s,
                ),
                deadline,
                label="MooncakeTE GET timed out sending GetReq",
                transient_after_wire=True,
            )
            msg = await self._recv_msg(
                conn, deadline, label="MooncakeTE GET timed out waiting for WindowReady", transient=True
            )

            if isinstance(msg, FinalResp):
                assert recv_lease is not None
                recv_lease.release()
                recv_lease = None
                meta, payload = await loop.run_in_executor(self._copy_executor, self._decode_inline_get, msg)
                inline_len = len(msg.inline) if msg.inline is not None else 0
                return PayloadReply(meta=meta, payload=payload, wire_bytes=inline_len + len(msg.meta))

            if not isinstance(msg, WindowReady) or msg.stream_meta is None or msg.meta is None or msg.total_bytes < 0:
                conn.close()
                raise TransferError(f"Invalid initial GET WindowReady: {msg!r}", transient=False)

            active_lease_id = msg.lease_id
            server_seg, total_bytes, meta_bytes, stream_meta = msg.segment, msg.total_bytes, msg.meta, msg.stream_meta
            meta, assembler = await loop.run_in_executor(
                self._copy_executor,
                lambda: (
                    decode_control_object(meta_bytes),
                    PayloadAssembler(stream_meta, expected_total_bytes=total_bytes),
                ),
            )
            stream_offset = 0

            while True:
                chunk_len = msg.window_len
                if chunk_len < 0 or stream_offset + chunk_len > total_bytes:
                    raise TransferError(
                        f"Invalid GET chunk bounds: off={stream_offset}, len={chunk_len}, total={total_bytes}",
                        transient=False,
                    )
                assert active_lease_id is not None
                cur_id = active_lease_id

                if chunk_len == 0:
                    if msg.is_last and stream_offset != total_bytes:
                        raise TransferError(f"GET length mismatch: {stream_offset} != {total_bytes}", transient=False)
                    await self._send_msg(
                        conn,
                        WindowAck(lease_id=cur_id, written_len=0, is_last=msg.is_last, abort=False),
                        deadline,
                        label="MooncakeTE GET timed out sending WindowAck",
                        transient_after_wire=False,
                        on_wire=functools.partial(_mark_ack_sent, expect_next=not msg.is_last),
                    )
                else:
                    pulled = 0
                    while pulled < chunk_len:
                        assert recv_lease is not None
                        take = min(chunk_len - pulled, recv_lease.size)
                        await self._rdma_transfer(
                            kind="read",
                            server_seg=server_seg,
                            local_lease=recv_lease,
                            local_ptr=recv_lease.ptr,
                            remote_addr=msg.addr + pulled,
                            length=take,
                            deadline=deadline,
                        )
                        if time.monotonic() >= deadline:
                            raise TransferTimeout(
                                "MooncakeTE GET timed out after chunk read settled",
                                transient=(self._fatal_error is None),
                            )

                        is_last_slice_of_chunk = (pulled + take) >= chunk_len
                        if is_last_slice_of_chunk:
                            if msg.is_last and stream_offset + chunk_len != total_bytes:
                                raise TransferError(
                                    f"GET length mismatch: {stream_offset + chunk_len} != {total_bytes}",
                                    transient=False,
                                )
                            # Send WindowAck immediately so SU stages the next chunk (or serves the next
                            # client) in parallel with our local unpack of this final slice.
                            await self._send_msg(
                                conn,
                                WindowAck(lease_id=cur_id, written_len=0, is_last=msg.is_last, abort=False),
                                deadline,
                                label="MooncakeTE GET timed out sending WindowAck",
                                transient_after_wire=False,
                                on_wire=functools.partial(_mark_ack_sent, expect_next=not msg.is_last),
                            )

                        try:
                            await _run_copy_on_lease(
                                loop,
                                self._copy_executor,
                                recv_lease,
                                functools.partial(
                                    assembler.consume_slice, stream_offset=stream_offset + pulled, length=take
                                ),
                            )
                        except asyncio.CancelledError:
                            recv_lease = None
                            raise
                        pulled += take

                stream_offset += chunk_len
                if msg.is_last:
                    if recv_lease is not None:
                        recv_lease.release()
                        recv_lease = None
                    payload = await loop.run_in_executor(self._copy_executor, assembler.finish)
                    return PayloadReply(meta=meta, payload=payload, wire_bytes=total_bytes + len(meta_bytes))

                next_msg = await self._recv_msg(
                    conn,
                    deadline,
                    label="MooncakeTE GET timed out waiting for next chunk",
                    transient=False,
                    close_on_pre_timeout=False,
                )
                awaiting_next_ready = False
                if not isinstance(next_msg, WindowReady) or next_msg.lease_id <= cur_id:
                    conn.close()
                    raise TransferError(f"Unexpected GET continuation reply: {next_msg!r}", transient=False)
                msg = next_msg
                active_lease_id = msg.lease_id
        except BaseException as exc:
            await self._settle_on_error(conn, active_lease_id, exc, awaiting_next_ready=awaiting_next_ready)
            raise
        finally:
            if recv_lease is not None:
                recv_lease.release()

    def shutdown(self) -> None:
        """Close signaling connections, drain executors, and release or pin staging memory."""
        with self._shutdown_lock:
            if self._closed and self._pool is None:
                return
            self._closed = True
            pool = self._pool
            with self._peer_lock:
                for slot in self._peer_slots.values():
                    slot.close()
            self._close_all_connections()

            self._copy_executor.shutdown(wait=True, cancel_futures=False)
            self._rdma_executor.shutdown(wait=True, cancel_futures=True)

            self._pool = None
            self._engine = None
            if pool is not None:
                pool.close()


def _pack_inline_sync(plan: PayloadPlan) -> bytes:
    buf = bytearray(plan.total_bytes)
    if plan.total_bytes > 0:
        with memoryview(buf) as mv:
            plan.write_slice(mv, 0, plan.total_bytes)
    return bytes(buf)
