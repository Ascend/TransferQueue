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

"""Fixed-slot pre-registered staging buffer pool for RDMA PayloadTransfer backends.

Allocates one anonymous ``mmap`` arena upfront, applies stdlib ``madvise`` hints
(``MADV_HUGEPAGE`` / ``MADV_DONTFORK``) and optional Linux NUMA ``mbind(MPOL_PREFERRED)``,
registers the arena once with the transport engine, and hands out equal-sized aligned slots via
an O(1) free queue (sync ``acquire`` and async ``acquire_async`` with direct FIFO handoff).

Safety invariant:
- Unreturned leases are never reallocated on a timer. If ``close(retain_owner=engine)`` runs
  while any lease is still active (or if ``unregister_fn`` fails), the pool skips ``munmap`` and
  pins both the arena and ``retain_owner`` in process memory until exit so in-flight RDMA DMA
  cannot fault or corrupt reused memory.
"""

from __future__ import annotations

import asyncio
import collections
import ctypes
import errno
import mmap
import os
import platform
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from transfer_queue.utils.logging_utils import get_logger

logger = get_logger(__name__)

DEFAULT_POOL_ALIGN = 4096

# Linux-only mbind(MPOL_PREFERRED) syscall numbers (strictly guarded by sys.platform == "linux").
_MPOL_PREFERRED = 1
_MBIND_SYSCALLS: dict[str, int] = {
    "x86_64": 237,
    "amd64": 237,
    "aarch64": 235,
}
_MBIND_LOCK = threading.Lock()
_MBIND_INITIALIZED = False
_MBIND_SYSCALL_FN: Any = None
_MBIND_EPERM_WARNED = False

# Arenas with unreturned leases or failed deregistration are pinned here until process exit.
_RETAINED_ARENAS_LOCK = threading.Lock()
_RETAINED_ARENAS: list[tuple[mmap.mmap, memoryview, Any]] = []


def _get_linux_mbind_fn() -> Any:
    """Resolve a typed ``syscall`` wrapper for Linux ``mbind`` once."""
    global _MBIND_INITIALIZED, _MBIND_SYSCALL_FN
    if _MBIND_INITIALIZED:
        return _MBIND_SYSCALL_FN
    with _MBIND_LOCK:
        if _MBIND_INITIALIZED:
            return _MBIND_SYSCALL_FN
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            _MBIND_SYSCALL_FN = ctypes.CFUNCTYPE(
                ctypes.c_long,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_ulong,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_ulong,
                ctypes.c_uint,
                use_errno=True,
            )(("syscall", libc))
        except (OSError, AttributeError):
            _MBIND_SYSCALL_FN = None
        _MBIND_INITIALIZED = True
    return _MBIND_SYSCALL_FN


def _mbind_preferred(addr: int, size: int, numa_node: int | None) -> None:
    """Apply best-effort Linux ``mbind(MPOL_PREFERRED)`` to ``[addr, addr + size)``."""
    global _MBIND_EPERM_WARNED
    if sys.platform != "linux" or numa_node is None or numa_node < 0 or size <= 0 or addr <= 0:
        return

    nr_mbind = _MBIND_SYSCALLS.get(platform.machine().lower())
    mbind_fn = _get_linux_mbind_fn() if nr_mbind is not None else None
    if nr_mbind is None or mbind_fn is None:
        return

    ulong_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    n_words = (numa_node // ulong_bits) + 1
    nodemask = (ctypes.c_ulong * n_words)()
    nodemask[numa_node // ulong_bits] = 1 << (numa_node % ulong_bits)
    maxnode = n_words * ulong_bits + 1

    ctypes.set_errno(0)
    if mbind_fn(nr_mbind, addr, size, _MPOL_PREFERRED, ctypes.addressof(nodemask), maxnode, 0) != 0:
        err = ctypes.get_errno()
        if err in (errno.EPERM, errno.ENOSYS):
            if not _MBIND_EPERM_WARNED:
                _MBIND_EPERM_WARNED = True
                logger.warning(
                    "mbind(MPOL_PREFERRED, node=%d) unavailable (%s); falling back to default page placement.",
                    numa_node,
                    os.strerror(err),
                )
        else:
            logger.debug("mbind(MPOL_PREFERRED, node=%d) failed: %s", numa_node, os.strerror(err))


def _advise_rdma_arena(mm: mmap.mmap) -> None:
    """Apply best-effort stdlib ``madvise`` hints (THP and fork protection) to an arena."""
    if not hasattr(mm, "madvise"):
        return
    for flag_name in ("MADV_HUGEPAGE", "MADV_DONTFORK"):
        advice = getattr(mmap, flag_name, None)
        if advice is None:
            continue
        try:
            mm.madvise(advice)
        except OSError as exc:
            logger.debug("madvise(%s) skipped: %s", flag_name, exc)


class BufferPoolClosedError(RuntimeError):
    """Operation attempted against a closed or aborted buffer pool."""


class _AsyncSlotWaiter:
    """One coroutine waiting for a fixed slot via direct handoff from ``release()``."""

    __slots__ = ("loop", "future", "slot_offset")

    def __init__(self, loop: asyncio.AbstractEventLoop, future: asyncio.Future[int | None]) -> None:
        self.loop = loop
        self.future = future
        self.slot_offset: int | None = None


def _resolve_waiter_future(fut: asyncio.Future[int | None], value: int | None) -> None:
    if not fut.done():
        fut.set_result(value)


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


class BufferLease:
    """Exclusive lease over one fixed-size registered staging slot."""

    __slots__ = ("_pool", "_offset", "_size", "_capacity", "_ptr", "_lock", "_released", "_active_views")

    def __init__(
        self,
        pool: RegisteredBufferPool,
        offset: int,
        size: int,
        capacity: int,
        ptr: int,
    ) -> None:
        self._pool = pool
        self._offset = offset
        self._size = size
        self._capacity = capacity
        self._ptr = ptr
        self._lock = threading.Lock()
        self._released = False
        self._active_views = 0

    @property
    def ptr(self) -> int:
        """Return the raw registered virtual address for RDMA operations."""
        return self._ptr

    @property
    def size(self) -> int:
        """Return the logical usable byte size of this slot."""
        return self._size

    @property
    def capacity(self) -> int:
        """Return the aligned byte stride reserved in the arena for this slot."""
        return self._capacity

    @property
    def released(self) -> bool:
        """Whether this lease has already been returned to the pool."""
        return self._released

    @contextmanager
    def view(self) -> Iterator[memoryview]:
        """Yield a writable ``memoryview`` of length ``self.size`` over this slot."""
        with self._lock:
            if self._released:
                raise RuntimeError("Cannot access view() of a released BufferLease")
            mv = self._pool._slice_view(self._offset, self._size)
            self._active_views += 1
        try:
            yield mv
        finally:
            mv.release()
            release_now = False
            with self._lock:
                self._active_views -= 1
                if self._released and self._active_views == 0:
                    release_now = True
            if release_now:
                self._pool._release_offset(self._offset)

    def release(self) -> None:
        """Return this slot to the pool once any active ``view()`` exits (idempotent)."""
        with self._lock:
            if self._released:
                return
            self._released = True
            release_now = self._active_views == 0
        if release_now:
            self._pool._release_offset(self._offset)


class RegisteredBufferPool:
    """Engine-agnostic fixed-slot pre-registered staging buffer pool."""

    def __init__(
        self,
        capacity_bytes: int,
        *,
        slot_bytes: int | None = None,
        align: int = DEFAULT_POOL_ALIGN,
        register_fn: Callable[[int, int], None] | None = None,
        unregister_fn: Callable[[int], None] | None = None,
        numa_node: int | None = None,
    ) -> None:
        if capacity_bytes <= 0:
            raise ValueError(f"capacity_bytes must be > 0, got {capacity_bytes}")
        if align <= 0 or (align & (align - 1)) != 0:
            raise ValueError(f"align must be a positive power of two, got {align}")

        eff_slot = capacity_bytes if slot_bytes is None else slot_bytes
        if eff_slot <= 0 or eff_slot > capacity_bytes:
            raise ValueError(f"slot_bytes must be in (0, {capacity_bytes}], got {eff_slot}")

        slot_stride = _align_up(eff_slot, align)
        num_slots = max(1, capacity_bytes // slot_stride)
        arena_bytes = num_slots * slot_stride

        self._slot_bytes = eff_slot
        self._slot_stride = slot_stride
        self._num_slots = num_slots
        self._capacity = arena_bytes
        self._unregister_fn = unregister_fn

        self._mm: mmap.mmap | None = mmap.mmap(-1, arena_bytes)
        self._base_view: memoryview | None = None
        try:
            probe = (ctypes.c_char * 1).from_buffer(self._mm)
            self._base_ptr = ctypes.addressof(probe)
            del probe
            _advise_rdma_arena(self._mm)
            _mbind_preferred(self._base_ptr, arena_bytes, numa_node)
            self._base_view = memoryview(self._mm)
            if register_fn is not None:
                register_fn(self._base_ptr, arena_bytes)
        except BaseException:
            if self._base_view is not None:
                self._base_view.release()
                self._base_view = None
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            raise

        self._cond = threading.Condition(threading.Lock())
        self._close_lock = threading.Lock()
        self._free_slots: collections.deque[int] = collections.deque(i * slot_stride for i in range(num_slots))
        self._async_waiters: collections.deque[_AsyncSlotWaiter] = collections.deque()
        self._active_leases = 0
        self._aborted = False
        self._closed = False
        self._unregistered = False

    @property
    def base_ptr(self) -> int:
        """Return the base virtual address of the registered arena."""
        return self._base_ptr

    @property
    def capacity_bytes(self) -> int:
        """Return the total registered arena size in bytes."""
        return self._capacity

    @property
    def slot_bytes(self) -> int:
        """Return the logical usable byte size of each fixed slot."""
        return self._slot_bytes

    @property
    def num_slots(self) -> int:
        """Return the total number of fixed slots in this pool."""
        return self._num_slots

    @property
    def active_leases(self) -> int:
        """Return the number of currently checked-out leases."""
        with self._cond:
            return self._active_leases

    @property
    def closed(self) -> bool:
        """Whether ``close()`` has been invoked on this pool."""
        return self._closed

    def _slice_view(self, offset: int, size: int) -> memoryview:
        base_view = self._base_view
        if base_view is None:
            raise BufferPoolClosedError("RegisteredBufferPool memory has been unmapped")
        return base_view[offset : offset + size]

    def _make_lease(self, offset: int) -> BufferLease:
        return BufferLease(self, offset, self._slot_bytes, self._slot_stride, self._base_ptr + offset)

    def acquire(self, timeout: float | None = None) -> BufferLease:
        """Acquire one fixed slot synchronously, raising ``TimeoutError`` on exhaustion."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while True:
                if self._closed or self._aborted:
                    raise BufferPoolClosedError("RegisteredBufferPool is closed")
                if self._free_slots:
                    offset = self._free_slots.popleft()
                    self._active_leases += 1
                    return self._make_lease(offset)
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError(
                            f"Timed out waiting for a {self._slot_bytes} B staging slot "
                            f"({self._active_leases}/{self._num_slots} active)"
                        )
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()

    async def acquire_async(self, timeout: float | None = None) -> BufferLease:
        """Acquire one fixed slot asynchronously via direct FIFO handoff without occupying a thread."""
        loop = asyncio.get_running_loop()
        with self._cond:
            if self._closed or self._aborted:
                raise BufferPoolClosedError("RegisteredBufferPool is closed")
            if self._free_slots:
                offset = self._free_slots.popleft()
                self._active_leases += 1
                return self._make_lease(offset)
            if timeout is not None and timeout <= 0:
                raise TimeoutError(
                    f"No free {self._slot_bytes} B staging slot ({self._active_leases}/{self._num_slots} active)"
                )
            fut: asyncio.Future[int | None] = loop.create_future()
            waiter = _AsyncSlotWaiter(loop, fut)
            self._async_waiters.append(waiter)

        try:
            granted = await fut if timeout is None else await asyncio.wait_for(fut, timeout=timeout)
        except BaseException as exc:
            returned: int | None = None
            with self._cond:
                if waiter.slot_offset is not None:
                    claimed = waiter.slot_offset
                    waiter.slot_offset = None
                    if isinstance(exc, asyncio.TimeoutError) and not self._closed and not self._aborted:
                        return self._make_lease(claimed)
                    returned = claimed
                else:
                    try:
                        self._async_waiters.remove(waiter)
                    except ValueError:
                        pass
            if returned is not None:
                self._release_offset(returned)
            if isinstance(exc, asyncio.TimeoutError):
                raise TimeoutError(
                    f"Timed out waiting for a {self._slot_bytes} B staging slot "
                    f"({self._active_leases}/{self._num_slots} active)"
                ) from exc
            raise

        with self._cond:
            claimed_offset = waiter.slot_offset
            waiter.slot_offset = None
            closed_now = self._closed or self._aborted
        if granted is None or closed_now:
            if claimed_offset is not None:
                self._release_offset(claimed_offset)
            raise BufferPoolClosedError("RegisteredBufferPool is closed")
        return self._make_lease(granted)

    def _handoff_or_free_locked(self, offset: int) -> _AsyncSlotWaiter | None:
        if not self._closed and not self._aborted:
            while self._async_waiters:
                nxt = self._async_waiters.popleft()
                if nxt.loop.is_closed():
                    continue
                nxt.slot_offset = offset
                return nxt
        self._active_leases -= 1
        self._free_slots.append(offset)
        self._cond.notify()
        return None

    def _release_offset(self, offset: int) -> None:
        with self._cond:
            waiter = self._handoff_or_free_locked(offset)
        while waiter is not None:
            try:
                waiter.loop.call_soon_threadsafe(_resolve_waiter_future, waiter.future, offset)
                return
            except RuntimeError:
                with self._cond:
                    if waiter.slot_offset is None:
                        return
                    waiter.slot_offset = None
                    waiter = self._handoff_or_free_locked(offset)

    def abort_waiters(self) -> None:
        """Reject all waiting and future acquires immediately without unmapping active leases."""
        with self._cond:
            self._aborted = True
            waiters = list(self._async_waiters)
            self._async_waiters.clear()
            self._cond.notify_all()
        for w in waiters:
            try:
                w.loop.call_soon_threadsafe(_resolve_waiter_future, w.future, None)
            except RuntimeError:
                pass

    def close(self, *, retain_owner: Any = None) -> bool:
        """Close the pool, unregistering and unmapping only when zero leases remain active."""
        with self._cond:
            self._closed = True
            self._aborted = True
            waiters = list(self._async_waiters)
            self._async_waiters.clear()
            self._cond.notify_all()

        for w in waiters:
            try:
                w.loop.call_soon_threadsafe(_resolve_waiter_future, w.future, None)
            except RuntimeError:
                pass

        with self._close_lock:
            with self._cond:
                if self._mm is None:
                    return self._unregistered
                should_unreg = self._active_leases == 0 and not self._unregistered
                if should_unreg:
                    self._unregistered = True

            unreg_failed = False
            if should_unreg and self._unregister_fn is not None:
                try:
                    self._unregister_fn(self._base_ptr)
                except Exception as exc:
                    unreg_failed = True
                    with self._cond:
                        self._unregistered = False
                    logger.warning(
                        "RegisteredBufferPool unregister_fn failed (%s); pinning arena in process memory until exit.",
                        exc,
                    )

            with self._cond:
                if self._mm is None:
                    return self._unregistered
                can_unmap = self._active_leases == 0 and not unreg_failed and self._unregistered
                mm = self._mm
                view = self._base_view
                self._mm = None
                if can_unmap:
                    self._base_view = None
                    if view is not None:
                        view.release()
                    mm.close()
                    return True

                if self._active_leases > 0:
                    logger.warning(
                        "Closing RegisteredBufferPool with %d unreturned lease(s) (%d B); "
                        "pinning registered arena in process memory until exit to protect in-flight DMA.",
                        self._active_leases,
                        self._active_leases * self._slot_stride,
                    )
                assert view is not None
                with _RETAINED_ARENAS_LOCK:
                    _RETAINED_ARENAS.append((mm, view, retain_owner))
                return False
