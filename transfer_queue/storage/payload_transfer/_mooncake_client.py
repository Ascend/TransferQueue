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
- Fixed-slot pre-registered buffer pool supports PUT Window A + opportunistic Window B
  double-buffering and GET chunk streaming with SU-staging / client-unpack overlap.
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

from transfer_queue.storage.payload_transfer._mooncake_common import (
    MooncakeTEConfig,
    TransferEngineProtocol,
    _init_engine_and_pool,
    _init_worker_pytorch_threads,
    _parse_bind_host_and_engine_host,
    _resolve_endpoint_host,
    resolve_effective_protocol,
)
from transfer_queue.storage.payload_transfer.base import Operation, PayloadReply, RequestHeader
from transfer_queue.storage.payload_transfer.buffer_pool import (
    BufferLease,
    BufferPoolClosedError,
    BufferPoolPoisonedError,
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
from transfer_queue.storage.payload_transfer.signaling import (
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
from transfer_queue.utils.affinity_utils import discover_rdma_devices
from transfer_queue.utils.logging_utils import get_logger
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


class _CancelSafeCopy:
    """In-flight worker copy over ``lease.view()`` that defers lease release until the worker exits."""

    __slots__ = ("_lease", "_release_on_failure", "_lock", "_finished", "_abandoned", "_fut", "deferred_release")

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        executor: concurrent.futures.ThreadPoolExecutor,
        lease: BufferLease,
        work_fn: Callable[[memoryview], None],
        *,
        release_on_failure: bool,
        on_finish: Callable[[], None] | None = None,
    ) -> None:
        self._lease = lease
        self._release_on_failure = release_on_failure
        self._lock = threading.Lock()
        self._finished = False
        self._abandoned = False
        self.deferred_release = False

        def _run() -> None:
            try:
                with self._lock:
                    skip = self._abandoned
                if not skip:
                    with lease.view() as mv:
                        work_fn(mv)
            finally:
                with self._lock:
                    self._finished = True
                    release_here = self._abandoned
                if release_here:
                    lease.release()
                if on_finish is not None:
                    on_finish()

        try:
            self._fut = loop.run_in_executor(executor, _run)
        except BaseException:
            if release_on_failure:
                lease.release()
            if on_finish is not None:
                on_finish()
            raise

    async def wait(self) -> None:
        """Await copy completion; on cancellation/failure defer lease release until worker exits."""
        try:
            await asyncio.shield(self._fut)
        except BaseException:
            self.abandon()
            raise

    def abandon(self) -> None:
        """Detach an unawaited copy so ``lease`` is released cleanly once the worker exits."""
        self._fut.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
        with self._lock:
            finished = self._finished
            if not finished:
                self._abandoned = True
                self.deferred_release = True
        if finished and self._release_on_failure:
            self._lease.release()


class _PlanRefGuard:
    """Keeps ``PayloadPlan`` open until all worker-thread copies referencing it have exited."""

    __slots__ = ("plan", "_lock", "_active", "_closed")

    def __init__(self, plan: PayloadPlan) -> None:
        self.plan = plan
        self._lock = threading.Lock()
        self._active = 0
        self._closed = False

    def _on_done(self) -> None:
        close_now = False
        with self._lock:
            self._active -= 1
            if self._closed and self._active == 0:
                close_now = True
        if close_now:
            self.plan.close()

    def start_copy(
        self,
        loop: asyncio.AbstractEventLoop,
        executor: concurrent.futures.ThreadPoolExecutor,
        lease: BufferLease,
        offset: int,
        length: int,
        *,
        release_on_failure: bool = True,
    ) -> _CancelSafeCopy:
        """Submit ``plan.write_slice`` into ``lease`` while pinning ``plan`` until worker exit."""
        with self._lock:
            if self._closed:
                if release_on_failure:
                    lease.release()
                raise TransferError("PayloadPlan already closed", transient=False)
            self._active += 1
        return _CancelSafeCopy(
            loop,
            executor,
            lease,
            lambda mv: self.plan.write_slice(mv, offset, length),
            release_on_failure=release_on_failure,
            on_finish=self._on_done,
        )

    def close(self) -> None:
        """Close ``plan`` immediately if idle, or defer until the last worker exits."""
        close_now = False
        with self._lock:
            if self._closed:
                return
            self._closed = True
            close_now = self._active == 0
        if close_now:
            self.plan.close()


class _PutStager:
    """Window A + opportunistic Window B local double-buffering helper for RDMA PUT."""

    __slots__ = (
        "_loop",
        "_executor",
        "_pool",
        "_guard",
        "_total_bytes",
        "_cur_lease",
        "cur_off",
        "cur_staged",
        "_next_stage_off",
        "_prefetched",
        "_prefetch_op",
        "_prefetch_meta",
    )

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        executor: concurrent.futures.ThreadPoolExecutor,
        pool: RegisteredBufferPool,
        guard: _PlanRefGuard,
        initial_lease: BufferLease,
    ) -> None:
        self._loop = loop
        self._executor = executor
        self._pool = pool
        self._guard = guard
        self._total_bytes = guard.plan.total_bytes
        self._cur_lease: BufferLease | None = initial_lease
        self.cur_off = 0
        self.cur_staged = 0
        self._next_stage_off = 0
        self._prefetched: tuple[BufferLease, int] | None = None
        self._prefetch_op: _CancelSafeCopy | None = None
        self._prefetch_meta: tuple[BufferLease, int] | None = None

    async def ensure_staged(self) -> tuple[BufferLease, int, int]:
        """Ensure the current Window A buffer holds staged bytes; return ``(lease, offset, staged_len)``."""
        if self.cur_off == self.cur_staged:
            if self._prefetched is not None:
                if self._cur_lease is not None:
                    self._cur_lease.release()
                self._cur_lease, self.cur_staged = self._prefetched
                self._prefetched = None
                self.cur_off = 0
            else:
                assert self._cur_lease is not None
                stage_len = min(self._cur_lease.size, self._total_bytes - self._next_stage_off)
                copy_op = self._guard.start_copy(
                    self._loop, self._executor, self._cur_lease, self._next_stage_off, stage_len
                )
                try:
                    await copy_op.wait()
                except BaseException:
                    self._cur_lease = None
                    raise
                self.cur_off = 0
                self.cur_staged = stage_len
                self._next_stage_off += stage_len
        assert self._cur_lease is not None
        return self._cur_lease, self.cur_off, self.cur_staged

    def maybe_start_prefetch(self, will_finish_cur: bool) -> None:
        """Start an opportunistic Window B copy overlapped with the current RDMA WRITE."""
        if (
            not will_finish_cur
            or self._next_stage_off >= self._total_bytes
            or self._prefetch_op is not None
            or self._prefetched is not None
        ):
            return
        try:
            b_lease = self._pool.try_acquire()
        except (BufferPoolClosedError, BufferPoolPoisonedError):
            return
        if b_lease is None:
            return
        b_len = min(b_lease.size, self._total_bytes - self._next_stage_off)
        try:
            self._prefetch_op = self._guard.start_copy(self._loop, self._executor, b_lease, self._next_stage_off, b_len)
            self._prefetch_meta = (b_lease, b_len)
        except Exception:
            self._prefetch_op = None
            self._prefetch_meta = None

    async def finish_prefetch(self, will_finish_cur: bool) -> None:
        """Await any overlapped Window B copy started for the finished Window A slice."""
        if not will_finish_cur or self._prefetch_op is None or self._prefetch_meta is None:
            return
        op_ref, meta_ref = self._prefetch_op, self._prefetch_meta
        self._prefetch_op = None
        self._prefetch_meta = None
        try:
            await op_ref.wait()
            self._prefetched = meta_ref
            self._next_stage_off += meta_ref[1]
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    def abandon_prefetch(self) -> None:
        """Detach any in-flight Window B prefetch so its lease is released once the worker exits."""
        if self._prefetch_op is not None:
            self._prefetch_op.abandon()
            self._prefetch_op = None
            self._prefetch_meta = None

    def release_all(self) -> None:
        """Release all local staging leases owned by this PUT (poisoned leases are safe no-ops)."""
        self.abandon_prefetch()
        if self._prefetched is not None:
            self._prefetched[0].release()
            self._prefetched = None
        if self._cur_lease is not None:
            self._cur_lease.release()
            self._cur_lease = None


class _GetUnpacker:
    """Window A + opportunistic Window B local double-buffering helper for RDMA GET."""

    __slots__ = (
        "_loop",
        "_executor",
        "_pool",
        "_assembler",
        "cur_lease",
        "_pending_op",
        "_pending_lease",
    )

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        executor: concurrent.futures.ThreadPoolExecutor,
        pool: RegisteredBufferPool,
        assembler: PayloadAssembler,
        initial_lease: BufferLease,
    ) -> None:
        self._loop = loop
        self._executor = executor
        self._pool = pool
        self._assembler = assembler
        self.cur_lease: BufferLease | None = initial_lease
        self._pending_op: _CancelSafeCopy | None = None
        self._pending_lease: BufferLease | None = None

    async def drain_pending(self) -> None:
        """Await any in-flight background unpack and release its staging lease."""
        if self._pending_op is None:
            return
        op, lease = self._pending_op, self._pending_lease
        self._pending_op = None
        self._pending_lease = None
        await op.wait()
        if lease is not None:
            lease.release()

    async def unpack_slice(self, stream_offset: int, length: int, *, overlap_next: bool) -> None:
        """Unpack ``cur_lease[:length]``; overlap with the next RDMA READ when a spare slot is free."""
        # Wait for the prior slice's background unpack so at most one worker mutates PayloadAssembler at a time.
        await self.drain_pending()
        assert self.cur_lease is not None
        lease = self.cur_lease

        if overlap_next:
            try:
                next_lease = self._pool.try_acquire()
            except (BufferPoolClosedError, BufferPoolPoisonedError):
                next_lease = None
            if next_lease is not None:
                try:
                    op = _CancelSafeCopy(
                        self._loop,
                        self._executor,
                        lease,
                        functools.partial(self._assembler.consume_slice, stream_offset=stream_offset, length=length),
                        release_on_failure=True,
                    )
                except BaseException:
                    self.cur_lease = next_lease
                    raise
                self._pending_op = op
                self._pending_lease = lease
                self.cur_lease = next_lease
                return

        op = _CancelSafeCopy(
            self._loop,
            self._executor,
            lease,
            functools.partial(self._assembler.consume_slice, stream_offset=stream_offset, length=length),
            release_on_failure=False,
        )
        try:
            await op.wait()
        except BaseException:
            if op.deferred_release:
                # Worker thread owns releasing this lease once lease.view() exits.
                self.cur_lease = None
            raise

    def abandon_pending(self) -> None:
        """Detach any in-flight background unpack so its lease is released once the worker exits."""
        if self._pending_op is not None:
            self._pending_op.abandon()
            self._pending_op = None
            self._pending_lease = None

    def release_all(self) -> None:
        """Release all local staging leases owned by this GET (poisoned leases are safe no-ops)."""
        self.abandon_pending()
        if self.cur_lease is not None:
            self.cur_lease.release()
            self.cur_lease = None


@dataclass
class _LoopClientState:
    loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop]
    conns: dict[tuple[str, int], ClientSignalingConnection] = field(default_factory=dict)


class _MooncakeTEClient:
    """Dedicated client-side Mooncake TE + 1-in-1-out TCP signaling endpoint."""

    def __init__(self, cfg: MooncakeTEConfig) -> None:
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
            pool_capacity_bytes=cfg.buffer_pool_bytes,
            slot_bytes=cfg.client_slot_bytes,
            max_poisoned_slots=0,
        )

        self._rdma_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=_RDMA_EXECUTOR_WORKERS,
            thread_name_prefix=f"tq-te-cli-rdma-{cfg.owner_id}",
        )
        self._copy_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=_COPY_EXECUTOR_WORKERS,
            thread_name_prefix=f"tq-te-cli-copy-{cfg.owner_id}",
            initializer=functools.partial(
                _init_worker_pytorch_threads, cfg.affinity_plan, f"[{cfg.owner_id}] te_cli_copy"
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

    def _trigger_fatal(self, reason: str, *, poison_lease: BufferLease | None = None) -> TransferError:
        if poison_lease is not None:
            poison_lease.poison()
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
            if self._cfg.on_fatal is not None:
                try:
                    self._cfg.on_fatal(reason)
                except Exception:
                    logger.exception("[%s]: client on_fatal callback raised", self._cfg.owner_id)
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
        except (BufferPoolClosedError, BufferPoolPoisonedError) as exc:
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
                    poison_lease=local_lease,
                ) from exc
            if rc != 0:
                raise self._trigger_fatal(
                    f"Client RDMA {kind.upper()} returned code {rc} (seg={server_seg}, len={length})",
                    poison_lease=local_lease,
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
                    poison_lease=local_lease,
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
        deadline = time.monotonic() + self._cfg.effective_timeout_s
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
        await self._send_msg(
            conn,
            PutReq(
                operation=op_name,
                params=params_bytes,
                stream_meta=plan.layout,
                total_bytes=plan.total_bytes,
                inline=inline,
                deadline_s=max(deadline - time.monotonic(), 0.001),
                confirm_grace_s=self._cfg.effective_confirm_grace_timeout_s,
            ),
            deadline,
            wire_bytes=wire_bytes,
            label=f"MooncakeTE {op_name} timed out (inline)",
            transient_after_wire=False,
        )
        reply = await self._recv_msg(
            conn,
            deadline,
            wire_bytes=wire_bytes,
            label=f"MooncakeTE {op_name} timed out awaiting reply (inline)",
            transient=False,
        )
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
        pool = self._require_pool()
        loop = asyncio.get_running_loop()
        op_name = header.operation.value
        params_bytes, plan = await loop.run_in_executor(
            self._copy_executor,
            lambda: (encode_control_object(header.params), prepare_payload_plan(send)),
        )
        guard = _PlanRefGuard(plan)
        wire_bytes = plan.total_bytes + len(params_bytes)

        try:
            if plan.total_bytes <= self._cfg.inline_threshold_bytes:
                return await self._do_inline_put(state, peer_key, op_name, params_bytes, plan, wire_bytes, deadline)

            stager = _PutStager(loop, self._copy_executor, pool, guard, await self._acquire_slot(deadline))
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
                        stream_meta=plan.layout,
                        total_bytes=plan.total_bytes,
                        deadline_s=max(deadline - time.monotonic(), 0.001),
                        confirm_grace_s=self._cfg.effective_confirm_grace_timeout_s,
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

                while stream_offset < plan.total_bytes:
                    su_seg, su_addr, su_win = ready.segment, ready.addr, ready.window_len
                    if su_win <= 0:
                        raise TransferError(f"Invalid PUT window_len={su_win}", transient=False)
                    su_written = 0

                    while su_written < su_win and stream_offset < plan.total_bytes:
                        if time.monotonic() >= deadline:
                            raise TransferTimeout(
                                f"MooncakeTE {op_name} timed out before chunk write",
                                wire_bytes=wire_bytes,
                                transient=(self._fatal_error is None),
                            )
                        cur_lease, cur_off, cur_staged = await stager.ensure_staged()
                        if time.monotonic() >= deadline:
                            raise TransferTimeout(
                                f"MooncakeTE {op_name} timed out after local staging",
                                wire_bytes=wire_bytes,
                                transient=(self._fatal_error is None),
                            )

                        take = min(cur_staged - cur_off, su_win - su_written, plan.total_bytes - stream_offset)
                        will_finish_cur = (cur_off + take) == cur_staged
                        stager.maybe_start_prefetch(will_finish_cur)

                        await self._rdma_transfer(
                            kind="write",
                            server_seg=su_seg,
                            local_lease=cur_lease,
                            local_ptr=cur_lease.ptr + cur_off,
                            remote_addr=su_addr + su_written,
                            length=take,
                            deadline=deadline,
                            wire_bytes=wire_bytes,
                        )

                        stager.cur_off += take
                        su_written += take
                        stream_offset += take
                        await stager.finish_prefetch(will_finish_cur)

                        if time.monotonic() >= deadline:
                            raise TransferTimeout(
                                f"MooncakeTE {op_name} timed out after chunk write settled",
                                wire_bytes=wire_bytes,
                                transient=(self._fatal_error is None),
                            )

                    is_last = stream_offset >= plan.total_bytes
                    if is_last:
                        stager.release_all()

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
                stager.abandon_prefetch()
                await self._settle_on_error(put_conn, active_lease_id, exc)
                raise
            finally:
                stager.release_all()
        finally:
            guard.close()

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
        pool = self._require_pool()
        loop = asyncio.get_running_loop()
        if header.params.get("data_parser") is not None or header.params.get("parser_args") is not None:
            params_bytes = await loop.run_in_executor(self._copy_executor, encode_control_object, header.params)
        else:
            params_bytes = encode_control_object(header.params)

        # Acquire a local staging slot before sending GetReq so a saturated client pool never stalls
        # an SU after it has exposed its single fixed window (preventing cross-SU deadlock).
        recv_lease: BufferLease | None = await self._acquire_slot(deadline)
        unpacker: _GetUnpacker | None = None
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
                    confirm_grace_s=self._cfg.effective_confirm_grace_timeout_s,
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

            assert recv_lease is not None
            active_lease_id = msg.lease_id
            server_seg, total_bytes, meta_bytes, stream_meta = msg.segment, msg.total_bytes, msg.meta, msg.stream_meta
            meta, assembler = await loop.run_in_executor(
                self._copy_executor,
                lambda: (
                    decode_control_object(meta_bytes),
                    PayloadAssembler(stream_meta, expected_total_bytes=total_bytes),
                ),
            )
            unpacker = _GetUnpacker(loop, self._copy_executor, pool, assembler, recv_lease)
            recv_lease = None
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
                    await unpacker.drain_pending()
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
                        cur_lease = unpacker.cur_lease
                        assert cur_lease is not None
                        take = min(chunk_len - pulled, cur_lease.size)
                        await self._rdma_transfer(
                            kind="read",
                            server_seg=server_seg,
                            local_lease=cur_lease,
                            local_ptr=cur_lease.ptr,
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
                            # Drain any prior intra-chunk background unpack before sending WindowAck so any
                            # unpack error settles while ``active_lease_id`` is still live.
                            await unpacker.drain_pending()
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

                        await unpacker.unpack_slice(
                            stream_offset + pulled,
                            take,
                            overlap_next=not is_last_slice_of_chunk,
                        )
                        pulled += take

                stream_offset += chunk_len
                if msg.is_last:
                    await unpacker.drain_pending()
                    unpacker.release_all()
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
            if unpacker is not None:
                unpacker.abandon_pending()
            await self._settle_on_error(conn, active_lease_id, exc, awaiting_next_ready=awaiting_next_ready)
            raise
        finally:
            if unpacker is not None:
                unpacker.release_all()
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
