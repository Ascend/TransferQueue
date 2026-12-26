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

"""Client-side active one-sided NIXL endpoint for ``NixlPayloadTransfer``.

- Client initiates all one-sided NIXL transfers (``WRITE`` for PUT/UPDATE, ``READ`` for GET)
  over a fixed-slot pre-registered ``RegisteredBufferPool`` and never exposes local memory to SUs.
- Per-SU requests serialize per event loop over 1-in-1-out persistent TCP signaling connections
  from ``transfer_queue.storage.payload_transfer.signaling``.
- Server NIXL metadata (``WindowReady.remote_meta``) is imported lazily once per SU and refreshed
  automatically if an SU replaces an isolated staging window.
- Supports 1-RTT TCP inline transfers for payloads <= ``inline_threshold_bytes`` and Direct-GET
  unpacking directly into caller-preallocated output columns via ``PayloadAssembler``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import threading
import time
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from transfer_queue.storage.payload_transfer.base import DirectTensorDestination, Operation, PayloadReply, RequestHeader
from transfer_queue.storage.payload_transfer.buffer_pool import (
    BufferLease,
    BufferPoolClosedError,
    BufferPoolIsolatedError,
    RegisteredBufferPool,
)
from transfer_queue.storage.payload_transfer.codec import (
    PayloadAssembler,
    PayloadPlan,
    prepare_payload_plan,
)
from transfer_queue.storage.payload_transfer.errors import StorageRejected, TransferError, TransferTimeout
from transfer_queue.storage.payload_transfer.nixl.utils import (
    NixlAgentProtocol,
    NixlSettings,
    init_agent_and_pool,
    normalize_agent_name,
)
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
from transfer_queue.utils.common import CPU_COUNT, TQ_NUM_THREADS, set_pytorch_auto_parallel_threads
from transfer_queue.utils.logging_utils import get_logger
from transfer_queue.utils.serial_utils import decode_bytes, encode_bytes

logger = get_logger(__name__)

_COPY_EXECUTOR_WORKERS = 8
_CLIENT_COPY_TORCH_THREADS = 2

# Retains unreleased in-flight NIXL xfer handles after fatal isolation so nixl_xfer_handle.__del__
# does not invoke releaseXferReq() while DMA may still be active.
_RETAINED_XFER_HANDLES_LOCK = threading.Lock()
_RETAINED_XFER_HANDLES: list[Any] = []


async def _run_copy_on_lease(
    loop: asyncio.AbstractEventLoop,
    executor: concurrent.futures.ThreadPoolExecutor,
    lease: BufferLease,
    work_fn: Callable[[memoryview], None],
    *,
    on_cancel_finish: Callable[[], None] | None = None,
) -> None:
    """Run ``work_fn(mv)`` on ``lease.view()`` inside ``executor``, handing off release on cancel."""
    lock = threading.Lock()
    finished = False
    abandoned = False

    def run() -> None:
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

    fut = loop.run_in_executor(executor, run)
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
    locks: dict[tuple[str, int], asyncio.Lock] = field(default_factory=dict)


class NixlClient:
    """Dedicated client-side NIXL agent + 1-in-1-out TCP signaling endpoint."""

    def __init__(self, cfg: NixlSettings) -> None:
        self._cfg = cfg
        self._shutdown_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._closed = False
        self._fatal_reason: str | None = None

        device_hint: tuple[str, ...] | str | None = (
            cfg.affinity_plan.nic_devices
            if cfg.affinity_plan is not None and cfg.affinity_plan.nic_devices
            else cfg.devices
        )
        numa_node = cfg.affinity_plan.numa_node if cfg.affinity_plan is not None else None

        self._agent: NixlAgentProtocol | None = None
        self._pool: RegisteredBufferPool | None = None
        self._agent, self._agent_name, self._pool = init_agent_and_pool(
            cfg,
            role="client",
            device_hint=device_hint,
            numa_node=numa_node,
            pool_capacity_bytes=cfg.client_buffer_pool_bytes,
            slot_bytes=cfg.effective_client_buffer_bytes,
            max_isolated_slots=0,
        )

        self._meta_lock = threading.Lock()
        self._meta_cond = threading.Condition(self._meta_lock)
        self._loaded_peers: dict[str, bytes] = {}
        self._loaded_peer_lease_id: dict[str, int] = {}
        self._active_xfers: dict[str, int] = {}

        self._rdma_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(4, self._pool.num_slots),
            thread_name_prefix=f"tq-nixl-cli-rdma-{cfg.owner_id}",
        )
        copy_threads = min(_CLIENT_COPY_TORCH_THREADS, TQ_NUM_THREADS, CPU_COUNT)
        if cfg.affinity_plan is not None and cfg.affinity_plan.cpu_set:
            copy_threads = min(copy_threads, len(cfg.affinity_plan.cpu_set))
        self._copy_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=_COPY_EXECUTOR_WORKERS,
            thread_name_prefix=f"tq-nixl-cli-copy-{cfg.owner_id}",
            initializer=functools.partial(
                set_pytorch_auto_parallel_threads,
                target_num_threads=max(1, copy_threads),
                info=f"[{cfg.owner_id}] nixl_cli_copy",
            ),
        )
        self._loop_lock = threading.Lock()
        self._loop_states: dict[int, _LoopClientState] = {}

    @property
    def agent(self) -> NixlAgentProtocol | None:
        """Return the underlying NIXL agent, if active."""
        return self._agent

    @property
    def agent_name(self) -> str:
        """Return this client's NIXL agent name."""
        return self._agent_name

    @property
    def buffer_pool(self) -> RegisteredBufferPool | None:
        """Return the client's fixed-slot staging buffer pool, if active."""
        return self._pool

    @property
    def fatal_error(self) -> TransferError | None:
        """Return a fresh terminal error if this client entered fatal state."""
        return TransferError(self._fatal_reason, transient=False) if self._fatal_reason is not None else None

    def _check_usable(self) -> None:
        if self._fatal_reason is not None:
            raise TransferError(self._fatal_reason, transient=False)
        if self._closed:
            raise TransferError("NIXL client is shut down", transient=False)

    def _require_pool(self) -> RegisteredBufferPool:
        self._check_usable()
        if self._pool is None:
            raise TransferError("NIXL client is shut down", transient=False)
        return self._pool

    def _require_agent(self) -> NixlAgentProtocol:
        self._check_usable()
        if self._agent is None:
            raise TransferError("NIXL client is shut down", transient=False)
        return self._agent

    def _check_deadline(self, deadline: float, label: str, *, wire_bytes: int = 0) -> None:
        if time.monotonic() >= deadline:
            raise TransferTimeout(label, wire_bytes=wire_bytes, transient=(self._fatal_reason is None))

    def _trigger_fatal(self, reason: str, *, isolate_lease: BufferLease | None = None) -> TransferError:
        if isolate_lease is not None:
            isolate_lease.isolate()
        first = False
        with self._state_lock:
            if self._fatal_reason is None:
                self._fatal_reason = f"[{self._cfg.owner_id}] NIXL client fatal: {reason}"
                self._closed = True
                first = True
            msg = self._fatal_reason
        if first:
            logger.critical("[%s]: NIXL client entering fatal state: %s", self._cfg.owner_id, reason)
            if self._pool is not None:
                self._pool.close()
            self._close_all_connections()
            with self._meta_cond:
                self._meta_cond.notify_all()
        return TransferError(msg, transient=False)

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
            raise TransferTimeout(f"Timed out connecting to NIXL peer {host}:{port}", transient=True)
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port, limit=DEFAULT_STREAM_READER_LIMIT), timeout=rem
            )
        except asyncio.TimeoutError as exc:
            raise TransferTimeout(f"Timed out connecting to NIXL peer {host}:{port}", transient=True) from exc
        except OSError as exc:
            raise TransferError(f"Failed connecting to NIXL peer {host}:{port}: {exc}", transient=True) from exc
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
            raise TransferError(f"NIXL client buffer pool unavailable: {exc}", transient=False) from exc

    async def _send_msg(
        self,
        conn: ClientSignalingConnection,
        msg: SignalingMessage,
        deadline: float,
        *,
        wire_bytes: int = 0,
        label: str = "NIXL send timed out",
        transient_after_wire: bool = True,
        retry_disconnect_after_wire: bool | None = None,
        on_wire: Callable[[], None] | None = None,
    ) -> None:
        wrote = False

        def mark() -> None:
            nonlocal wrote
            wrote = True
            if on_wire is not None:
                on_wire()

        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TransferTimeout(label, wire_bytes=wire_bytes, transient=(self._fatal_reason is None))
        try:
            await asyncio.wait_for(conn.send(msg, on_wire=mark), timeout=rem)
        except asyncio.TimeoutError as exc:
            if wrote:
                conn.close()
            raise TransferTimeout(
                label,
                wire_bytes=wire_bytes,
                transient=(self._fatal_reason is None) and ((not wrote) or transient_after_wire),
            ) from exc
        except TransferError as exc:
            if wrote:
                conn.close()
            allow_disconnect = (
                transient_after_wire if retry_disconnect_after_wire is None else retry_disconnect_after_wire
            )
            if ((wrote and not allow_disconnect) or self._fatal_reason is not None) and exc.transient:
                raise TransferError(str(exc), transient=False) from exc
            raise

    async def _recv_msg(
        self,
        conn: ClientSignalingConnection,
        deadline: float,
        *,
        wire_bytes: int = 0,
        label: str = "NIXL reply timed out",
        transient: bool = True,
        retry_disconnect: bool | None = None,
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
            allow_disconnect = transient if retry_disconnect is None else retry_disconnect
            if (not allow_disconnect or self._fatal_reason is not None) and exc.transient:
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
        close_after_settle: bool = False,
    ) -> None:
        if conn is None or conn.closed:
            return
        if isinstance(exc, asyncio.CancelledError) or self._fatal_reason is not None:
            conn.close()
            return
        if lease_id is None and awaiting_next_ready:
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
        try:
            await asyncio.wait_for(conn.send(WindowAck(lease_id=lease_id, written_len=0, is_last=True)), timeout=2.0)
        except Exception:
            conn.close()
            return
        if close_after_settle:
            conn.close()

    def _begin_peer_xfer(
        self,
        agent: NixlAgentProtocol,
        server_agent: str,
        lease_id: int,
        remote_meta: bytes | None,
        deadline: float,
    ) -> None:
        """Ensure ``server_agent`` metadata is loaded monotonically and refcount active transfers."""
        with self._meta_cond:
            loaded_lease_id = self._loaded_peer_lease_id.get(server_agent, 0)
            if lease_id < loaded_lease_id:
                raise TransferError(
                    f"Stale NIXL lease_id={lease_id} < loaded {loaded_lease_id} for peer {server_agent!r}",
                    transient=True,
                )
            if remote_meta is not None and self._loaded_peers.get(server_agent) != remote_meta:
                if server_agent in self._loaded_peers:
                    while self._active_xfers.get(server_agent, 0) > 0:
                        self._check_usable()
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise TransferTimeout(
                                f"Timed out waiting for in-flight NIXL transfers before reloading peer {server_agent}",
                                transient=True,
                            )
                        self._meta_cond.wait(timeout=min(rem, 0.05))
                    self._check_usable()
                    # Re-check monotonic lease_id after waking up so a stale thread never overwrites a newer window.
                    loaded_lease_id = self._loaded_peer_lease_id.get(server_agent, 0)
                    if lease_id < loaded_lease_id:
                        raise TransferError(
                            f"Stale NIXL lease_id={lease_id} < loaded {loaded_lease_id} for peer {server_agent!r}",
                            transient=True,
                        )
                    if self._loaded_peers.get(server_agent) != remote_meta:
                        try:
                            agent.remove_remote_agent(server_agent)
                        except Exception:
                            logger.warning("Failed to unload stale NIXL remote agent %s before reload", server_agent)
                        self._loaded_peers.pop(server_agent, None)
                        self._loaded_peer_lease_id.pop(server_agent, None)
                if self._loaded_peers.get(server_agent) != remote_meta:
                    loaded_name = normalize_agent_name(agent.add_remote_agent(remote_meta))
                    if loaded_name != server_agent:
                        raise TransferError(
                            f"NIXL remote agent metadata mismatch: expected {server_agent!r}, got {loaded_name!r}",
                            transient=False,
                        )
                    self._loaded_peers[server_agent] = remote_meta
            if server_agent not in self._loaded_peers:
                raise TransferError(
                    f"Missing NIXL remote metadata for peer {server_agent!r}",
                    transient=False,
                )
            if lease_id > self._loaded_peer_lease_id.get(server_agent, 0):
                self._loaded_peer_lease_id[server_agent] = lease_id
            self._active_xfers[server_agent] = self._active_xfers.get(server_agent, 0) + 1

    def _end_peer_xfer(self, server_agent: str) -> None:
        with self._meta_cond:
            rem = self._active_xfers.get(server_agent, 0) - 1
            if rem <= 0:
                self._active_xfers.pop(server_agent, None)
                self._meta_cond.notify_all()
            else:
                self._active_xfers[server_agent] = rem

    async def _nixl_transfer(
        self,
        *,
        kind: str,
        server_agent: str,
        lease_id: int,
        remote_meta: bytes | None,
        local_lease: BufferLease,
        local_ptr: int,
        remote_addr: int,
        length: int,
        deadline: float,
        wire_bytes: int = 0,
    ) -> None:
        """Execute one native NIXL ``WRITE`` / ``READ`` with two-layer timeout and DMA isolation."""
        self._check_usable()
        self._check_deadline(
            deadline,
            f"NIXL {kind.upper()} timed out before submission (peer={server_agent})",
            wire_bytes=wire_bytes,
        )
        agent = self._require_agent()
        loop = asyncio.get_running_loop()
        op = "WRITE" if kind == "write" else "READ"
        backends_list = list(self._cfg.backends)

        def do_native() -> bool:
            if self._closed or self._fatal_reason is not None or time.monotonic() >= deadline:
                return False
            began_peer_xfer = False
            dma_posted = False
            handle = None
            state = "INIT"
            settled = False
            try:
                self._begin_peer_xfer(agent, server_agent, lease_id, remote_meta, deadline)
                began_peer_xfer = True
                local_descs = agent.get_xfer_descs([(local_ptr, length, 0)], "DRAM")
                remote_descs = agent.get_xfer_descs([(remote_addr, length, 0)], "DRAM")
                handle = agent.initialize_xfer(op, local_descs, remote_descs, server_agent, backends=backends_list)
                if self._closed or self._fatal_reason is not None or time.monotonic() >= deadline:
                    agent.release_xfer_handle(handle)
                    handle = None
                    settled = True
                    return False
                dma_posted = True
                state = agent.transfer(handle)
                polls = 0
                while state == "PROC":
                    if self._closed or self._fatal_reason is not None:
                        raise self._trigger_fatal(
                            f"NIXL {op} interrupted while in flight (peer={server_agent}, len={length})",
                            isolate_lease=local_lease,
                        )
                    if time.monotonic() >= deadline:
                        raise self._trigger_fatal(
                            f"NIXL {op} timed out in flight (peer={server_agent}, len={length})",
                            isolate_lease=local_lease,
                        )
                    if polls < 4:
                        time.sleep(0)
                    elif polls < 20:
                        time.sleep(0.00005)
                    else:
                        time.sleep(0.0002)
                    polls += 1
                    state = agent.check_xfer_state(handle)
                if state != "DONE":
                    settled = True
                    try:
                        agent.release_xfer_handle(handle)
                    except Exception:
                        pass
                    raise self._trigger_fatal(
                        f"NIXL {op} entered state {state!r} (peer={server_agent}, len={length})",
                        isolate_lease=local_lease,
                    )
                settled = True
                agent.release_xfer_handle(handle)
                return True
            except TransferError:
                if not dma_posted:
                    if handle is not None:
                        try:
                            agent.release_xfer_handle(handle)
                        except Exception:
                            pass
                        handle = None
                    settled = True
                raise
            except BaseException as exc:
                if not dma_posted:
                    if handle is not None:
                        try:
                            agent.release_xfer_handle(handle)
                        except Exception:
                            pass
                        handle = None
                    settled = True
                    raise TransferError(
                        f"NIXL {op} setup failed (peer={server_agent}, len={length}): {exc}",
                        transient=False,
                    ) from exc
                raise self._trigger_fatal(
                    f"NIXL {op} raised (peer={server_agent}, len={length}): {exc}",
                    isolate_lease=local_lease,
                ) from exc
            finally:
                if began_peer_xfer and settled:
                    self._end_peer_xfer(server_agent)
                elif handle is not None and not settled:
                    with _RETAINED_XFER_HANDLES_LOCK:
                        _RETAINED_XFER_HANDLES.append(handle)

        try:
            raw_fut = self._rdma_executor.submit(do_native)
        except RuntimeError as exc:
            self._check_usable()
            raise TransferError("NIXL client is shut down", transient=False) from exc

        done_fut = asyncio.wrap_future(raw_fut, loop=loop)

        try:
            try:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise asyncio.TimeoutError
                executed = await asyncio.wait_for(asyncio.shield(done_fut), timeout=rem)
            except asyncio.TimeoutError:
                if raw_fut.cancel():
                    raise TransferTimeout(
                        f"NIXL {op} timed out in queue before native submission (peer={server_agent})",
                        wire_bytes=wire_bytes,
                        transient=(self._fatal_reason is None),
                    ) from None
                # Already entered native NIXL: let the worker thread enforce deadline and isolate safely.
                executed = await asyncio.shield(done_fut)
        except asyncio.CancelledError:
            done_fut.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
            if not raw_fut.cancel() and not (raw_fut.done() and raw_fut.exception() is None):
                self._trigger_fatal(
                    f"NIXL {op} cancelled with native op in flight (peer={server_agent})",
                    isolate_lease=local_lease,
                )
            raise

        if not executed:
            self._check_usable()
            raise TransferTimeout(
                f"NIXL {op} expired before entering native transfer (peer={server_agent})",
                wire_bytes=wire_bytes,
                transient=(self._fatal_reason is None),
            )

    async def request(
        self,
        peer_key: tuple[str, int],
        header: RequestHeader,
        *,
        send: dict[str, Any] | None = None,
        destinations: Mapping[str, DirectTensorDestination] | None = None,
    ) -> PayloadReply:
        """Execute one ``PUT``, ``UPDATE``, or ``GET`` against ``peer_key``."""
        self._check_usable()
        deadline = time.monotonic() + self._cfg.request_timeout_s
        state = self._get_loop_state()
        lock = state.locks.setdefault(peer_key, asyncio.Lock())
        acquired = False

        async def acquire_lock() -> None:
            nonlocal acquired
            await lock.acquire()
            acquired = True

        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TransferTimeout("Timed out waiting for per-SU request lock", transient=True)
        try:
            await asyncio.wait_for(acquire_lock(), timeout=rem)
        except BaseException as exc:
            if acquired:
                lock.release()
            if isinstance(exc, asyncio.TimeoutError):
                raise TransferTimeout("Timed out waiting for per-SU request lock", transient=True) from exc
            raise

        try:
            self._check_usable()
            if header.operation == Operation.GET:
                return await self._do_get(state, peer_key, header, deadline, destinations=destinations)
            assert send is not None
            return await self._do_put(state, peer_key, header, send, deadline)
        finally:
            lock.release()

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

        def mark_sent() -> None:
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
                label=f"NIXL {op_name} timed out (inline)",
                transient_after_wire=False,
                on_wire=mark_sent,
            )
            reply = await self._recv_msg(
                conn,
                deadline,
                wire_bytes=wire_bytes,
                label=f"NIXL {op_name} timed out awaiting reply (inline)",
                transient=False,
            )
        except BaseException as exc:
            if sent and not isinstance(exc, StorageRejected):
                conn.close()
            raise
        if not isinstance(reply, FinalResp):
            conn.close()
            raise TransferError(f"Unexpected inline PUT reply: {type(reply).__name__}", transient=False)
        return PayloadReply(meta=decode_bytes(reply.meta), payload=None, wire_bytes=wire_bytes)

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
            lambda: (encode_bytes(header.params), prepare_payload_plan(send)),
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
            pending_remote_meta = False

            def clear_lease() -> None:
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
                    label=f"NIXL {op_name} timed out sending PutReq",
                    transient_after_wire=True,
                )
                ready = await self._recv_msg(
                    put_conn,
                    deadline,
                    wire_bytes=wire_bytes,
                    label=f"NIXL {op_name} timed out waiting for WindowReady",
                    transient=True,
                )
                if not isinstance(ready, WindowReady):
                    put_conn.close()
                    raise TransferError(f"Unexpected PUT start reply: {type(ready).__name__}", transient=False)

                active_lease_id = ready.lease_id
                pending_remote_meta = ready.remote_meta is not None
                stream_offset = 0

                while stream_offset < built_plan.total_bytes:
                    su_agent, su_addr, su_win = ready.segment, ready.addr, ready.window_len
                    remote_meta = ready.remote_meta
                    pending_remote_meta = remote_meta is not None
                    if su_win <= 0:
                        raise TransferError(f"Invalid PUT window_len={su_win}", transient=False)
                    su_written = 0

                    while su_written < su_win and stream_offset < built_plan.total_bytes:
                        self._check_deadline(
                            deadline, f"NIXL {op_name} timed out before chunk write", wire_bytes=wire_bytes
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

                        await self._nixl_transfer(
                            kind="write",
                            server_agent=su_agent,
                            lease_id=ready.lease_id,
                            remote_meta=remote_meta,
                            local_lease=lease,
                            local_ptr=lease.ptr,
                            remote_addr=su_addr + su_written,
                            length=take,
                            deadline=deadline,
                            wire_bytes=wire_bytes,
                        )
                        remote_meta = None
                        pending_remote_meta = False
                        su_written += take
                        stream_offset += take

                    is_last = stream_offset >= built_plan.total_bytes
                    if is_last and lease is not None:
                        lease.release()
                        lease = None

                    assert active_lease_id is not None
                    commit_id = active_lease_id
                    await self._send_msg(
                        put_conn,
                        WindowAck(lease_id=commit_id, written_len=su_written, is_last=is_last),
                        deadline,
                        wire_bytes=wire_bytes,
                        label=f"NIXL {op_name} timed out sending WindowAck",
                        transient_after_wire=(not is_last),
                        on_wire=clear_lease,
                    )
                    reply = await self._recv_msg(
                        put_conn,
                        deadline,
                        wire_bytes=wire_bytes,
                        label=f"NIXL {op_name} timed out awaiting commit reply",
                        transient=(not is_last),
                    )
                    if is_last:
                        if not isinstance(reply, FinalResp):
                            put_conn.close()
                            raise TransferError(f"Unexpected final PUT reply: {type(reply).__name__}", transient=False)
                        if pending_remote_meta:
                            put_conn.close()
                        return PayloadReply(meta=decode_bytes(reply.meta), payload=None, wire_bytes=wire_bytes)
                    if not isinstance(reply, WindowReady) or reply.lease_id <= commit_id:
                        put_conn.close()
                        raise TransferError(f"Unexpected PUT continuation reply: {reply!r}", transient=False)
                    ready = reply
                    active_lease_id = ready.lease_id
                    pending_remote_meta = ready.remote_meta is not None

                raise TransferError("PUT loop ended without FinalResp", transient=False)
            except BaseException as exc:
                await self._settle_on_error(put_conn, active_lease_id, exc, close_after_settle=pending_remote_meta)
                raise
            finally:
                if lease is not None:
                    lease.release()
        finally:
            if plan is not None:
                plan.close()

    @staticmethod
    def _decode_inline_get(
        resp: FinalResp,
        destinations: Mapping[str, DirectTensorDestination] | None = None,
    ) -> PayloadReply:
        if resp.stream_meta is None or resp.inline is None:
            raise TransferError("Malformed inline GET FinalResp: missing stream_meta or inline bytes", transient=False)
        asm = PayloadAssembler(
            resp.stream_meta,
            expected_total_bytes=len(resp.inline),
            destinations=destinations,
        )
        if len(resp.inline) > 0:
            with memoryview(resp.inline) as mv:
                asm.consume_slice(mv, 0, len(resp.inline))
        return asm.finish_get(decode_bytes(resp.meta), len(resp.inline) + len(resp.meta))

    async def _do_get(
        self,
        state: _LoopClientState,
        peer_key: tuple[str, int],
        header: RequestHeader,
        deadline: float,
        *,
        destinations: Mapping[str, DirectTensorDestination] | None = None,
    ) -> PayloadReply:
        self._require_pool()
        loop = asyncio.get_running_loop()
        if header.params.get("data_parser") is not None or header.params.get("parser_args") is not None:
            params_bytes = await loop.run_in_executor(self._copy_executor, encode_bytes, header.params)
        else:
            params_bytes = encode_bytes(header.params)

        recv_lease: BufferLease | None = await self._acquire_slot(deadline)
        conn: ClientSignalingConnection | None = None
        active_lease_id: int | None = None
        awaiting_next_ready = False
        pending_remote_meta = False

        def mark_ack_sent(*, expect_next: bool) -> None:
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
                label="NIXL GET timed out sending GetReq",
                transient_after_wire=True,
            )
            msg = await self._recv_msg(
                conn, deadline, label="NIXL GET timed out waiting for WindowReady", transient=True
            )

            if isinstance(msg, FinalResp):
                assert recv_lease is not None
                recv_lease.release()
                recv_lease = None
                return await loop.run_in_executor(self._copy_executor, self._decode_inline_get, msg, destinations)

            if not isinstance(msg, WindowReady) or msg.stream_meta is None or msg.meta is None or msg.total_bytes < 0:
                conn.close()
                raise TransferError(f"Invalid initial GET WindowReady: {msg!r}", transient=False)

            active_lease_id = msg.lease_id
            pending_remote_meta = msg.remote_meta is not None
            server_agent, total_bytes, meta_bytes, stream_meta = msg.segment, msg.total_bytes, msg.meta, msg.stream_meta
            meta, assembler = await loop.run_in_executor(
                self._copy_executor,
                lambda: (
                    decode_bytes(meta_bytes),
                    PayloadAssembler(stream_meta, expected_total_bytes=total_bytes, destinations=destinations),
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
                remote_meta = msg.remote_meta
                pending_remote_meta = pending_remote_meta or (remote_meta is not None)

                if chunk_len == 0:
                    if msg.is_last and stream_offset != total_bytes:
                        raise TransferError(f"GET length mismatch: {stream_offset} != {total_bytes}", transient=False)
                    await self._send_msg(
                        conn,
                        WindowAck(lease_id=cur_id, written_len=0, is_last=msg.is_last),
                        deadline,
                        label="NIXL GET timed out sending WindowAck",
                        transient_after_wire=False,
                        retry_disconnect_after_wire=True,
                        on_wire=functools.partial(mark_ack_sent, expect_next=not msg.is_last),
                    )
                else:
                    pulled = 0
                    while pulled < chunk_len:
                        assert recv_lease is not None
                        take = min(chunk_len - pulled, recv_lease.size)
                        await self._nixl_transfer(
                            kind="read",
                            server_agent=server_agent,
                            lease_id=cur_id,
                            remote_meta=remote_meta,
                            local_lease=recv_lease,
                            local_ptr=recv_lease.ptr,
                            remote_addr=msg.addr + pulled,
                            length=take,
                            deadline=deadline,
                        )
                        remote_meta = None
                        pending_remote_meta = False
                        self._check_deadline(deadline, "NIXL GET timed out after chunk read settled")

                        is_last_slice_of_chunk = (pulled + take) >= chunk_len
                        if is_last_slice_of_chunk:
                            if msg.is_last and stream_offset + chunk_len != total_bytes:
                                raise TransferError(
                                    f"GET length mismatch: {stream_offset + chunk_len} != {total_bytes}",
                                    transient=False,
                                )
                            await self._send_msg(
                                conn,
                                WindowAck(lease_id=cur_id, written_len=0, is_last=msg.is_last),
                                deadline,
                                label="NIXL GET timed out sending WindowAck",
                                transient_after_wire=False,
                                retry_disconnect_after_wire=True,
                                on_wire=functools.partial(mark_ack_sent, expect_next=not msg.is_last),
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
                    if pending_remote_meta:
                        conn.close()
                    if recv_lease is not None:
                        recv_lease.release()
                        recv_lease = None
                    return await loop.run_in_executor(
                        self._copy_executor, assembler.finish_get, meta, total_bytes + len(meta_bytes)
                    )

                next_msg = await self._recv_msg(
                    conn,
                    deadline,
                    label="NIXL GET timed out waiting for next chunk",
                    transient=False,
                    retry_disconnect=True,
                    close_on_pre_timeout=False,
                )
                awaiting_next_ready = False
                if not isinstance(next_msg, WindowReady) or next_msg.lease_id <= cur_id:
                    conn.close()
                    raise TransferError(f"Unexpected GET continuation reply: {next_msg!r}", transient=False)
                msg = next_msg
                active_lease_id = msg.lease_id
                pending_remote_meta = pending_remote_meta or (msg.remote_meta is not None)
        except BaseException as exc:
            await self._settle_on_error(
                conn,
                active_lease_id,
                exc,
                awaiting_next_ready=awaiting_next_ready,
                close_after_settle=pending_remote_meta,
            )
            raise
        finally:
            if recv_lease is not None:
                recv_lease.release()

    def shutdown(self) -> None:
        """Close signaling connections, drain executors, unload idle peers, and close or pin staging memory."""
        with self._shutdown_lock:
            if self._closed and self._pool is None:
                return
            self._closed = True
            pool = self._pool
            agent = self._agent
            self._close_all_connections()
            with self._meta_cond:
                self._meta_cond.notify_all()

            self._copy_executor.shutdown(wait=True, cancel_futures=False)
            self._rdma_executor.shutdown(wait=True, cancel_futures=True)

            if agent is not None:
                with self._meta_cond:
                    for peer_name in list(self._loaded_peers):
                        if self._active_xfers.get(peer_name, 0) == 0:
                            try:
                                agent.remove_remote_agent(peer_name)
                            except Exception:
                                logger.debug("Failed to remove NIXL remote agent %s on shutdown", peer_name)
                            self._loaded_peers.pop(peer_name, None)
                            self._loaded_peer_lease_id.pop(peer_name, None)

            self._pool = None
            self._agent = None
            if pool is not None:
                pool.close()


def _pack_inline_sync(plan: PayloadPlan) -> bytes:
    buf = bytearray(plan.total_bytes)
    if plan.total_bytes > 0:
        with memoryview(buf) as mv:
            plan.write_slice(mv, 0, plan.total_bytes)
    return bytes(buf)
