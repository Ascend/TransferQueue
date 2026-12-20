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

"""Pre-registered fixed-slot staging buffer pool for RDMA PayloadTransfer backends.

Registering memory with an RDMA NIC on every transfer is expensive, so ``RegisteredBufferPool``
allocates and registers one ``mmap`` arena upfront and leases equal-sized slots per transfer.

Because timed-out or cancelled RDMA operations may still access memory in hardware:
- Use ``with lease:`` so pre-DMA failures return the slot to the pool.
- Wrap the RDMA transfer itself in ``with lease.dma_guard() as guard:`` so any unhandled timeout
  or cancellation permanently isolates (``retire()``s) the slot instead of reusing it; once
  retired slots exceed ``max_retired_slots``, the pool fails fast with ``BufferPoolExhaustedError``.
- ``close()`` unregisters and unmaps the arena only when all slots are idle and none were retired,
  keeping it mapped until process exit otherwise so in-flight DMA cannot fault.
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

_SLOT_ALIGN = 4096
_THP_ALIGN = 2 * 1024 * 1024
_WAIT_EXHAUSTED = -1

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

# Arenas with active/retired leases, failed deregistration, or escaped views stay pinned until
# process exit so dirty shutdown never crashes with C++ RDMA teardown or munmap faults.
_RETAINED_ARENAS_LOCK = threading.Lock()
_RETAINED_ARENAS: list[tuple[mmap.mmap, memoryview | None, Any]] = []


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
            # Use full machine-word types for all 7 variadic syscall(long nr, ...) arguments so
            # register/stack slots (especially arg 7 on x86_64) never leave dirty upper bits.
            _MBIND_SYSCALL_FN = ctypes.CFUNCTYPE(
                ctypes.c_long,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_ulong,
                ctypes.c_ulong,
                ctypes.c_void_p,
                ctypes.c_ulong,
                ctypes.c_ulong,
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


def _advise_rdma_arena(mm: mmap.mmap, start: int, length: int) -> None:
    """Apply best-effort stdlib ``madvise`` hints (THP on effective range, fork protection)."""
    if not hasattr(mm, "madvise"):
        return
    for flag_name, use_range in (("MADV_HUGEPAGE", True), ("MADV_DONTFORK", False)):
        advice = getattr(mmap, flag_name, None)
        if advice is None:
            continue
        try:
            if use_range:
                mm.madvise(advice, start, length)
            else:
                mm.madvise(advice)
        except OSError as exc:
            logger.debug("madvise(%s) skipped: %s", flag_name, exc)


class BufferPoolClosedError(RuntimeError):
    """Operation attempted against a closed buffer pool."""


class BufferPoolExhaustedError(RuntimeError):
    """Buffer pool tripped its retired-slot circuit breaker."""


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


class _DmaGuard:
    """Handle yielded by ``BufferLease.dma_guard()`` allowing explicit disarm on safe errors."""

    __slots__ = ("_disarmed",)

    def __init__(self) -> None:
        self._disarmed = False

    def disarm(self) -> None:
        """Confirm DMA never started or has safely stopped so an exception may release the slot."""
        self._disarmed = True


class BufferLease:
    """Exclusive lease over one fixed-size registered staging slot.

    Supports ``with lease:`` so normal/pre-DMA exceptions deterministically return the slot,
    and fail-closed ``with lease.dma_guard() as guard:`` so any exception during DMA retires
    (isolates) the slot unless ``guard.disarm()`` was explicitly called.
    """

    __slots__ = (
        "_pool",
        "_offset",
        "_size",
        "_ptr",
        "_lock",
        "_released",
        "_retired",
        "_active_views",
        "_dma_armed",
    )

    def __init__(
        self,
        pool: RegisteredBufferPool,
        offset: int,
        size: int,
        ptr: int,
    ) -> None:
        self._pool = pool
        self._offset = offset
        self._size = size
        self._ptr = ptr
        self._lock = threading.Lock()
        self._released = False
        self._retired = False
        self._active_views = 0
        self._dma_armed = 0

    @property
    def ptr(self) -> int:
        """Return the raw 4 KiB-aligned registered virtual address for RDMA operations."""
        return self._ptr

    @property
    def size(self) -> int:
        """Return the usable byte size of this slot."""
        return self._size

    @property
    def released(self) -> bool:
        """Whether this lease has already been returned to the pool."""
        return self._released

    @property
    def retired(self) -> bool:
        """Whether this lease was permanently retired (isolated from reuse)."""
        return self._retired

    def __enter__(self) -> BufferLease:
        """Return this lease for use in a ``with`` block."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Release the lease on block exit unless it was already released or retired."""
        self.release()

    @contextmanager
    def dma_guard(self) -> Iterator[_DmaGuard]:
        """Fail-closed guard for an active RDMA DMA operation.

        Normal block exit treats DMA as finished so the outer ``with lease:`` may release the
        slot. Any exception (including ``TimeoutError`` or ``asyncio.CancelledError``)
        automatically calls ``retire()`` unless ``guard.disarm()`` was explicitly called.
        """
        with self._lock:
            if self._released or self._retired:
                raise RuntimeError("Cannot enter dma_guard() on a released or retired BufferLease")
            self._dma_armed += 1
        guard = _DmaGuard()
        try:
            yield guard
        except BaseException:
            if not guard._disarmed:
                self.retire()
            raise
        finally:
            with self._lock:
                self._dma_armed -= 1

    @contextmanager
    def view(self) -> Iterator[memoryview]:
        """Yield a writable ``memoryview`` of length ``self.size`` over this slot."""
        with self._lock:
            if self._released or self._retired:
                raise RuntimeError("Cannot access view() of a released or retired BufferLease")
            mv = self._pool._slice_view(self._offset, self._size)
            self._active_views += 1
        try:
            yield mv
        finally:
            mv.release()
            with self._lock:
                self._active_views -= 1

    def release(self) -> None:
        """Return this slot to the pool (no-op if already released or retired)."""
        with self._lock:
            if self._released or self._retired:
                return
            if self._dma_armed > 0:
                raise RuntimeError("Cannot release BufferLease while dma_guard() is active")
            if self._active_views > 0:
                raise RuntimeError("Cannot release BufferLease while view() is active")
            self._released = True
        self._pool._release_offset(self._offset)

    def retire(self) -> None:
        """Permanently isolate this slot without returning it to the free queue (idempotent).

        Use when an RDMA operation timed out or was cancelled and hardware DMA may still access
        the buffer. Keeps the pool's arena pinned until process exit.
        """
        with self._lock:
            if self._released:
                raise RuntimeError("Cannot retire a BufferLease that has already been released")
            if self._retired:
                return
            self._retired = True
        self._pool._retire_offset(self._offset)


class RegisteredBufferPool:
    """Engine-agnostic fixed-slot pre-registered staging buffer pool."""

    def __init__(
        self,
        capacity_bytes: int,
        *,
        slot_bytes: int | None = None,
        register_fn: Callable[[int, int], None] | None = None,
        unregister_fn: Callable[[int], None] | None = None,
        numa_node: int | None = None,
        max_retired_slots: int | None = None,
    ) -> None:
        if capacity_bytes <= 0:
            raise ValueError(f"capacity_bytes must be > 0, got {capacity_bytes}")

        eff_slot = capacity_bytes if slot_bytes is None else slot_bytes
        if eff_slot <= 0 or eff_slot > capacity_bytes:
            raise ValueError(f"slot_bytes must be in (0, {capacity_bytes}], got {eff_slot}")

        slot_stride = _align_up(eff_slot, _SLOT_ALIGN)
        num_slots = max(1, capacity_bytes // slot_stride)
        arena_bytes = num_slots * slot_stride

        if max_retired_slots is not None and (max_retired_slots < 0 or max_retired_slots > num_slots):
            raise ValueError(f"max_retired_slots must be in [0, {num_slots}], got {max_retired_slots}")

        # Align arenas >= 2 MiB to a 2 MiB THP boundary; untouched virtual slack pages use no RAM.
        map_align = _THP_ALIGN if arena_bytes >= _THP_ALIGN else _SLOT_ALIGN
        extra_align = max(0, map_align - mmap.PAGESIZE)
        mmap_bytes = arena_bytes + extra_align

        self._slot_bytes = eff_slot
        self._slot_stride = slot_stride
        self._num_slots = num_slots
        self._capacity = arena_bytes
        self._unregister_fn = unregister_fn
        self._max_retired_slots = max_retired_slots

        self._mm: mmap.mmap | None = mmap.mmap(-1, mmap_bytes)
        self._base_view: memoryview | None = None
        try:
            probe = (ctypes.c_char * 1).from_buffer(self._mm)
            raw_ptr = ctypes.addressof(probe)
            del probe
            aligned_ptr = _align_up(raw_ptr, map_align)
            self._base_offset = aligned_ptr - raw_ptr
            self._base_ptr = aligned_ptr
            _advise_rdma_arena(self._mm, self._base_offset, arena_bytes)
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
        self._in_transit_waiters: set[_AsyncSlotWaiter] = set()
        self._active_leases = 0
        self._retired_leases = 0
        self._exhausted = False
        self._closed = False
        self._unmapped = False
        self._pinned_until_exit = False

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
        """Return the usable byte size of each fixed slot."""
        return self._slot_bytes

    @property
    def num_slots(self) -> int:
        """Return the total number of fixed slots in this pool."""
        return self._num_slots

    @property
    def active_leases(self) -> int:
        """Return the number of currently checked-out active leases (excluding retired slots)."""
        with self._cond:
            return self._active_leases

    @property
    def retired_leases(self) -> int:
        """Return the number of slots permanently retired via ``BufferLease.retire()``."""
        with self._cond:
            return self._retired_leases

    @property
    def exhausted(self) -> bool:
        """Whether the retired-slot circuit breaker has tripped on this pool."""
        return self._exhausted

    @property
    def closed(self) -> bool:
        """Whether ``close()`` has been invoked on this pool."""
        return self._closed

    def _exhausted_error_locked(self) -> BufferPoolExhaustedError:
        return BufferPoolExhaustedError(
            f"RegisteredBufferPool exhausted: {self._retired_leases}/{self._num_slots} slot(s) retired "
            f"(max_retired_slots={self._max_retired_slots})"
        )

    def _check_open_locked(self) -> None:
        if self._closed:
            raise BufferPoolClosedError("RegisteredBufferPool is closed")
        if self._exhausted:
            raise self._exhausted_error_locked()

    def _slice_view(self, offset: int, size: int) -> memoryview:
        base_view = self._base_view
        if base_view is None:
            raise BufferPoolClosedError("RegisteredBufferPool memory has been unmapped")
        start = self._base_offset + offset
        return base_view[start : start + size]

    def _make_lease(self, offset: int) -> BufferLease:
        return BufferLease(self, offset, self._slot_bytes, self._base_ptr + offset)

    def try_acquire(self) -> BufferLease | None:
        """Acquire one free slot without blocking, returning ``None`` if healthy but full.

        Raises ``BufferPoolClosedError`` when closed or ``BufferPoolExhaustedError``
        when the retired-slot circuit breaker has tripped.
        """
        with self._cond:
            self._check_open_locked()
            if not self._free_slots:
                return None
            offset = self._free_slots.popleft()
            self._active_leases += 1
            return self._make_lease(offset)

    def acquire(self, timeout: float | None = None) -> BufferLease:
        """Acquire one fixed slot synchronously, raising ``TimeoutError`` on transient timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while True:
                self._check_open_locked()
                if self._free_slots:
                    offset = self._free_slots.popleft()
                    self._active_leases += 1
                    return self._make_lease(offset)
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError(
                            f"Timed out waiting for a {self._slot_bytes} B staging slot "
                            f"({self._active_leases}/{self._num_slots} active, {self._retired_leases} retired)"
                        )
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()

    async def acquire_async(self, timeout: float | None = None) -> BufferLease:
        """Acquire one fixed slot asynchronously, raising ``TimeoutError`` on transient timeout."""
        loop = asyncio.get_running_loop()
        with self._cond:
            self._check_open_locked()
            if self._free_slots:
                offset = self._free_slots.popleft()
                self._active_leases += 1
                return self._make_lease(offset)
            if timeout is not None and timeout <= 0:
                raise TimeoutError(
                    f"No free {self._slot_bytes} B staging slot "
                    f"({self._active_leases}/{self._num_slots} active, {self._retired_leases} retired)"
                )
            fut: asyncio.Future[int | None] = loop.create_future()
            waiter = _AsyncSlotWaiter(loop, fut)
            self._async_waiters.append(waiter)

        try:
            granted = await fut if timeout is None else await asyncio.wait_for(fut, timeout=timeout)
        except BaseException as exc:
            returned: int | None = None
            with self._cond:
                self._in_transit_waiters.discard(waiter)
                if waiter.slot_offset is not None:
                    claimed = waiter.slot_offset
                    waiter.slot_offset = None
                    if isinstance(exc, asyncio.TimeoutError) and not self._closed and not self._exhausted:
                        return self._make_lease(claimed)
                    returned = claimed
                else:
                    try:
                        self._async_waiters.remove(waiter)
                    except ValueError:
                        pass
                active_now = self._active_leases
                retired_now = self._retired_leases
            if returned is not None:
                self._release_offset(returned)
            if isinstance(exc, asyncio.TimeoutError):
                raise TimeoutError(
                    f"Timed out waiting for a {self._slot_bytes} B staging slot "
                    f"({active_now}/{self._num_slots} active, {retired_now} retired)"
                ) from exc
            raise

        with self._cond:
            self._in_transit_waiters.discard(waiter)
            claimed_offset = waiter.slot_offset
            waiter.slot_offset = None
            closed_now = self._closed
            exhausted_err = self._exhausted_error_locked() if self._exhausted else None

        if (
            closed_now
            or exhausted_err is not None
            or granted is None
            or granted == _WAIT_EXHAUSTED
            or claimed_offset is None
        ):
            if claimed_offset is not None:
                self._release_offset(claimed_offset)
            if exhausted_err is not None and not closed_now:
                raise exhausted_err
            if granted == _WAIT_EXHAUSTED and not closed_now:
                raise BufferPoolExhaustedError("RegisteredBufferPool exhausted")
            raise BufferPoolClosedError("RegisteredBufferPool is closed")
        return self._make_lease(claimed_offset)

    def _handoff_or_free_locked(self, offset: int) -> _AsyncSlotWaiter | None:
        if not self._closed and not self._exhausted:
            while self._async_waiters:
                nxt = self._async_waiters.popleft()
                if nxt.loop.is_closed():
                    continue
                nxt.slot_offset = offset
                self._in_transit_waiters.add(nxt)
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
                    self._in_transit_waiters.discard(waiter)
                    if waiter.slot_offset is None:
                        return
                    waiter.slot_offset = None
                    waiter = self._handoff_or_free_locked(offset)

    def _pin_arena_until_exit(self, mm: mmap.mmap | None, view: memoryview | None) -> None:
        if mm is None:
            return
        with _RETAINED_ARENAS_LOCK:
            if not self._pinned_until_exit:
                self._pinned_until_exit = True
                _RETAINED_ARENAS.append((mm, view, self._unregister_fn))

    def _retire_offset(self, _offset: int) -> None:
        tripped = False
        waiters: list[_AsyncSlotWaiter] = []
        retired_now = 0
        pin_mm: mmap.mmap | None = None
        pin_view: memoryview | None = None
        with self._cond:
            self._active_leases -= 1
            self._retired_leases += 1
            retired_now = self._retired_leases
            if retired_now == 1:
                pin_mm, pin_view = self._mm, self._base_view
            exceeded = self._retired_leases >= self._num_slots or (
                self._max_retired_slots is not None and self._retired_leases > self._max_retired_slots
            )
            if exceeded and not self._exhausted:
                self._exhausted = True
                tripped = True
                waiters = self._reclaim_waiters_locked()
                self._cond.notify_all()
        if pin_mm is not None:
            self._pin_arena_until_exit(pin_mm, pin_view)
        if tripped:
            logger.error(
                "RegisteredBufferPool circuit breaker tripped: %d/%d slot(s) retired "
                "(max_retired_slots=%s); rejecting further acquires.",
                retired_now,
                self._num_slots,
                self._max_retired_slots,
            )
            self._wake_waiters(waiters, _WAIT_EXHAUSTED)

    def _reclaim_waiters_locked(self) -> list[_AsyncSlotWaiter]:
        """Drain queued and in-transit async waiters under ``self._cond``, reclaiming unclaimed slots."""
        waiters = list(self._async_waiters)
        self._async_waiters.clear()
        for w in list(self._in_transit_waiters):
            if w.slot_offset is not None:
                self._free_slots.append(w.slot_offset)
                self._active_leases -= 1
                w.slot_offset = None
            waiters.append(w)
        self._in_transit_waiters.clear()
        return waiters

    @staticmethod
    def _wake_waiters(waiters: list[_AsyncSlotWaiter], value: int | None) -> None:
        for w in waiters:
            try:
                w.loop.call_soon_threadsafe(_resolve_waiter_future, w.future, value)
            except RuntimeError:
                pass

    def close(self) -> bool:
        """Close the pool, unregistering and unmapping only when zero active or retired leases remain."""
        with self._cond:
            self._closed = True
            waiters = self._reclaim_waiters_locked()
            self._cond.notify_all()
        self._wake_waiters(waiters, None)

        with self._close_lock:
            with self._cond:
                if self._mm is None:
                    return self._unmapped
                remaining_active = self._active_leases
                remaining_retired = self._retired_leases
                if remaining_active > 0 or remaining_retired > 0:
                    mm, view = self._mm, self._base_view
                    self._mm = None
                    self._unmapped = False
                else:
                    mm = None
                    view = None

            if remaining_active > 0 or remaining_retired > 0:
                logger.warning(
                    "Closing RegisteredBufferPool with %d active and %d retired lease(s) (%d B); "
                    "pinning registered arena in process memory until exit to protect in-flight DMA.",
                    remaining_active,
                    remaining_retired,
                    (remaining_active + remaining_retired) * self._slot_stride,
                )
                self._pin_arena_until_exit(mm, view)
                return False

            # _closed is True and both active and retired counts are 0, so no leases can exist anymore.
            if self._unregister_fn is not None:
                try:
                    self._unregister_fn(self._base_ptr)
                except BaseException as exc:
                    with self._cond:
                        mm, view = self._mm, self._base_view
                        self._mm = None
                        self._unmapped = False
                    self._pin_arena_until_exit(mm, view)
                    if not isinstance(exc, Exception):
                        raise
                    logger.warning(
                        "RegisteredBufferPool unregister_fn failed (%s); pinning arena in process memory until exit.",
                        exc,
                    )
                    return False

            with self._cond:
                mm, view = self._mm, self._base_view
                self._mm = None
                self._base_view = None

            assert mm is not None
            try:
                if view is not None:
                    view.release()
                mm.close()
            except BufferError as exc:
                logger.warning(
                    "RegisteredBufferPool mmap still has exported buffer views (%s); "
                    "pinning arena in process memory until exit.",
                    exc,
                )
                self._pin_arena_until_exit(mm, None)
                with self._cond:
                    self._unmapped = False
                return False

            with self._cond:
                self._unmapped = True
            return True
