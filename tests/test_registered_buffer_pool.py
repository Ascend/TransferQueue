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

"""Unit tests for RegisteredBufferPool."""

from __future__ import annotations

import asyncio
import ctypes
import gc
import mmap
import sys
import threading
import time
import weakref
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from transfer_queue.storage.payload_transfer import buffer_pool as bp
from transfer_queue.storage.payload_transfer.buffer_pool import (
    BufferPoolClosedError,
    BufferPoolIsolatedError,
    RegisteredBufferPool,
)


@pytest.fixture(autouse=True)
def _cleanup_retained_arenas() -> Iterator[None]:
    """Release any arenas intentionally pinned into ``_RETAINED_ARENAS`` during a test."""
    with bp._RETAINED_ARENAS_LOCK:
        before = len(bp._RETAINED_ARENAS)
    yield
    with bp._RETAINED_ARENAS_LOCK:
        retained = bp._RETAINED_ARENAS[before:]
        del bp._RETAINED_ARENAS[before:]
    for mm, view, _ref in retained:
        if view is not None:
            view.release()
        mm.close()


def _capture_exc(fn: Any, out: list[Exception]) -> None:
    try:
        fn()
    except Exception as exc:
        out.append(exc)


def test_pool_registers_once_serves_fixed_slots_and_rolls_back_on_init_error():
    with pytest.raises(RuntimeError, match="register failed"):
        RegisteredBufferPool(8192, register_fn=lambda _p, _s: (_ for _ in ()).throw(RuntimeError("register failed")))

    registered: list[tuple[int, int]] = []
    unregistered: list[int] = []
    pool = RegisteredBufferPool(
        64 * 1024,
        slot_bytes=16 * 1024,
        register_fn=lambda ptr, sz: registered.append((ptr, sz)),
        unregister_fn=unregistered.append,
    )
    try:
        assert registered == [(pool.base_ptr, 64 * 1024)]
        assert pool.num_slots == 4 and pool.free_slots == 4 and pool.slot_bytes == 16 * 1024

        leases = [pool.acquire(timeout=0.0) for _ in range(4)]
        assert [ls.ptr - pool.base_ptr for ls in leases] == [0, 16 * 1024, 32 * 1024, 48 * 1024]
        assert all(ls.size == 16 * 1024 and ls.ptr % 4096 == 0 for ls in leases)
        assert pool.free_slots == 0 and pool.active_slots == 4

        with pytest.raises(TimeoutError):
            pool.acquire(timeout=0.0)

        with leases[0].view() as mv:
            mv[:4] = b"TQRD"
            with pytest.raises(RuntimeError, match="view"):
                leases[0].release()
        with leases[0].view() as mv:
            assert bytes(mv[:4]) == b"TQRD"

        for ls in leases:
            ls.release()
        leases[0].release()  # idempotent

        with pytest.raises(RuntimeError, match="released"):
            with leases[0].view():
                pass
        assert pool.active_slots == 0 and pool.free_slots == 4
    finally:
        assert pool.close() is True

    assert unregistered == [pool.base_ptr]


def test_pool_slot_stride_and_thp_alignment():
    # 1. Non-aligned slot_bytes pads internal stride to 4 KiB while exposing exact logical size.
    pool = RegisteredBufferPool(64 * 1024, slot_bytes=5000)
    try:
        assert pool.num_slots == 8 and pool.slot_bytes == 5000
        l1, l2 = pool.acquire(timeout=0.0), pool.acquire(timeout=0.0)
        assert l1.size == 5000 and l2.ptr - l1.ptr == 8192
        with l1.view() as mv:
            assert len(mv) == 5000
        l1.release()
        l2.release()
    finally:
        assert pool.close() is True

    # 2. Small non-page-aligned capacity still allocates 1 4 KiB-aligned slot.
    small = RegisteredBufferPool(6000, slot_bytes=5000)
    try:
        assert small.num_slots == 1 and small.capacity_bytes == 8192
    finally:
        assert small.close() is True

    # 3. Arenas >= 2 MiB auto-align base_ptr to a 2 MiB THP boundary.
    thp = 2 * 1024 * 1024
    registered: list[tuple[int, int]] = []
    pool_thp = RegisteredBufferPool(thp, slot_bytes=thp, register_fn=lambda p, s: registered.append((p, s)))
    try:
        assert pool_thp.base_ptr % thp == 0
        assert registered == [(pool_thp.base_ptr, thp)]
        with pool_thp.acquire(timeout=0.0) as slot, slot.view() as mv:
            mv[0], mv[-1] = 0x77, 0x88
            assert mv[0] == 0x77 and mv[-1] == 0x88
    finally:
        assert pool_thp.close() is True


@pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(mmap, "MADV_DONTFORK") or not Path("/proc/self/smaps").exists(),
    reason="requires Linux smaps and MADV_DONTFORK",
)
def test_isolated_window_retains_private_dontfork_mapping():
    """An unconfirmed DMA window must stay mapped in the parent only, even after close()."""
    unregistered: list[int] = []
    pool = RegisteredBufferPool(2 * 1024 * 1024, unregister_fn=unregistered.append)
    with pool.acquire() as lease:
        address, size = lease.ptr, lease.size
        lease.isolate()
    assert not pool.close()
    del lease, pool
    gc.collect()
    assert not unregistered

    # Inspect the kernel's mapping flags without forking a multithreaded pytest process.
    with open("/proc/self/smaps") as smaps:
        for line in smaps:
            token = line.split(maxsplit=1)[0]
            if token.endswith(":"):
                continue
            start, sep, end = token.partition("-")
            if sep and int(start, 16) <= address < int(end, 16):
                assert address + size <= int(end, 16)
                assert line.split()[1] == "rw-p"
                flags = next(row for row in smaps if row.startswith("VmFlags:"))
                assert "dc" in flags.split()  # VM_DONTCOPY
                return
    pytest.fail("isolated window was unmapped")


def test_pool_close_pins_arena_and_bound_engine_on_active_lease_or_unregister_error(caplog):
    """close() skips munmap and retains the bound engine via unregister_fn when unsafe to unmap."""

    class _DummyEngine:
        def __init__(self, fail: bool = False) -> None:
            self.fail = fail
            self.unregistered: list[int] = []

        def unregister(self, ptr: int) -> None:
            self.unregistered.append(ptr)
            if self.fail:
                raise RuntimeError("ibv_dereg_mr EBUSY")

    # 1. Active unreturned lease prevents unregister & munmap, wakes waiters, and pins engine + mmap.
    engine1 = _DummyEngine()
    engine1_ref = weakref.ref(engine1)
    pool1 = RegisteredBufferPool(
        8192, slot_bytes=8192, register_fn=lambda _p, _s: None, unregister_fn=engine1.unregister
    )
    mm1_ref = weakref.ref(pool1._mm)
    lease = pool1.acquire(timeout=0.0)

    waiter_errors: list[Exception] = []
    t = threading.Thread(target=lambda p=pool1: _capture_exc(lambda: p.acquire(timeout=5.0), waiter_errors))
    t.start()
    time.sleep(0.03)

    assert pool1.close() is False
    t.join(timeout=2.0)
    assert pool1.closed and engine1.unregistered == []
    assert len(waiter_errors) == 1 and isinstance(waiter_errors[0], BufferPoolClosedError)
    with lease.view() as mv:
        mv[0] = 0x5A
        assert mv[0] == 0x5A

    del lease, pool1, engine1
    gc.collect()
    assert engine1_ref() is not None and mm1_ref() is not None

    # 2. Failed unregister_fn also pins engine + mmap instead of unmapping under a live MR.
    caplog.clear()
    engine2 = _DummyEngine(fail=True)
    engine2_ref = weakref.ref(engine2)
    pool2 = RegisteredBufferPool(8192, register_fn=lambda _p, _s: None, unregister_fn=engine2.unregister)
    mm2_ref = weakref.ref(pool2._mm)
    expected_ptr = pool2.base_ptr

    assert pool2.close() is False
    assert engine2.unregistered == [expected_ptr]
    assert "0 active and 0 isolated" not in caplog.text

    del pool2, engine2
    gc.collect()
    assert engine2_ref() is not None and mm2_ref() is not None

    # 3. BaseException (e.g. KeyboardInterrupt) during unregister_fn propagates while pinning mmap on re-close.
    interrupted_calls: list[int] = []

    def interrupted_unregister(ptr: int) -> None:
        interrupted_calls.append(ptr)
        raise KeyboardInterrupt()

    pool3 = RegisteredBufferPool(8192, register_fn=lambda _p, _s: None, unregister_fn=interrupted_unregister)
    mm3_ref = weakref.ref(pool3._mm)
    with pytest.raises(KeyboardInterrupt):
        pool3.close()
    assert pool3.close() is False
    assert len(interrupted_calls) == 1 and mm3_ref() is not None


def test_close_retains_arena_instead_of_raising_buffer_error_on_escaped_view(caplog):
    """Escaped child memoryview must degrade to retaining the arena rather than crashing close()."""
    pool = RegisteredBufferPool(4096, slot_bytes=4096)
    escaped_view: memoryview | None = None
    try:
        with pool.acquire(timeout=0.0) as lease:
            with lease.view() as mv:
                mv[:4] = b"TEST"
                escaped_view = mv[:4]
        assert pool.close() is False
        assert pool.close() is False
        assert "exported buffer views" in caplog.text
        assert bytes(escaped_view) == b"TEST"
    finally:
        if escaped_view is not None:
            escaped_view.release()


def test_blocking_acquire_wakes_on_release_and_close():
    pool = RegisteredBufferPool(8192, slot_bytes=8192)
    held = pool.acquire(timeout=0.0)
    with pytest.raises(TimeoutError):
        pool.acquire(timeout=0.01)

    acquired: list[int] = []

    def waiter() -> None:
        with pool.acquire(timeout=2.0) as ls:
            acquired.append(ls.ptr)

    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.03)
    held.release()
    t.join(timeout=2.0)
    assert acquired == [pool.base_ptr]

    held2 = pool.acquire(timeout=0.0)
    close_errors: list[Exception] = []
    tc = threading.Thread(target=lambda: _capture_exc(lambda: pool.acquire(timeout=5.0), close_errors))
    tc.start()
    time.sleep(0.03)
    assert pool.close() is False
    tc.join(timeout=2.0)
    assert len(close_errors) == 1 and isinstance(close_errors[0], BufferPoolClosedError)
    held2.release()


@pytest.mark.asyncio
async def test_async_direct_handoff_fifo_and_cancel_forwarding():
    """Direct slot handoff wakes strictly one FIFO waiter per release and preserves cancelled slots."""
    pool = RegisteredBufferPool(8192, slot_bytes=4096)
    try:
        a, b = pool.acquire(timeout=0.0), pool.acquire(timeout=0.0)
        t1 = asyncio.create_task(pool.acquire_async(timeout=2.0))
        t2 = asyncio.create_task(pool.acquire_async(timeout=2.0))
        await asyncio.sleep(0.02)

        a.release()
        l1 = await asyncio.wait_for(t1, timeout=1.0)
        assert not t2.done()

        t2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t2
        t3 = asyncio.create_task(pool.acquire_async(timeout=2.0))
        await asyncio.sleep(0.02)
        l1.release()
        l3 = await asyncio.wait_for(t3, timeout=1.0)
        l3.release()
        b.release()
        assert pool.active_slots == 0 and pool.free_slots == 2
    finally:
        assert pool.close() is True


def test_async_cross_loop_and_concurrent_close_serialization():
    """acquire_async works across distinct event loops; concurrent close() serializes unregister before munmap."""
    pool = RegisteredBufferPool(8192, slot_bytes=4096)
    try:
        a, b = pool.acquire(timeout=0.0), pool.acquire(timeout=0.0)
        results: list[int] = []

        def loop_worker(idx: int) -> None:
            async def _run() -> None:
                with await pool.acquire_async(timeout=3.0):
                    results.append(idx)
                    await asyncio.sleep(0.01)

            asyncio.run(_run())

        threads = [threading.Thread(target=loop_worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        time.sleep(0.05)
        a.release()
        b.release()
        for t in threads:
            t.join(timeout=5.0)
        assert sorted(results) == list(range(6)) and pool.active_slots == 0
    finally:
        assert pool.close() is True

    unregister_calls: list[int] = []
    entered = threading.Event()
    proceed = threading.Event()

    def slow_unregister(ptr: int) -> None:
        unregister_calls.append(ptr)
        entered.set()
        proceed.wait(timeout=2.0)
        assert pool2._mm is not None

    pool2 = RegisteredBufferPool(8192, register_fn=lambda _p, _s: None, unregister_fn=slow_unregister)
    outcomes: list[bool] = []
    close_threads = [threading.Thread(target=lambda: outcomes.append(pool2.close())) for _ in range(4)]
    for t in close_threads:
        t.start()
    assert entered.wait(timeout=2.0)
    assert pool2._mm is not None
    proceed.set()
    for t in close_threads:
        t.join(timeout=3.0)
    assert len(unregister_calls) == 1 and outcomes == [True, True, True, True] and pool2._mm is None


def test_in_transit_async_handoff_reclaimed_on_close_and_loop_shutdown():
    """In-transit direct handoffs neither leak on close() nor double-free when the waiter loop closes."""
    # 1. Closing while a direct handoff is in transit reclaims the slot and unregisters cleanly.
    unregistered: list[int] = []
    pool1 = RegisteredBufferPool(
        4096, slot_bytes=4096, register_fn=lambda _p, _s: None, unregister_fn=unregistered.append
    )
    lease1 = pool1.acquire(timeout=0.0)

    loop1 = asyncio.new_event_loop()
    started1, posted1, resume1 = threading.Event(), threading.Event(), threading.Event()
    outcome1: list[BaseException] = []
    orig_call_soon1 = loop1.call_soon_threadsafe

    def paused_call_soon1(*args: Any, **kwargs: Any) -> Any:
        posted1.set()
        assert resume1.wait(timeout=3.0)
        return orig_call_soon1(*args, **kwargs)

    loop1.call_soon_threadsafe = paused_call_soon1  # type: ignore[method-assign]

    def run_waiter1() -> None:
        asyncio.set_event_loop(loop1)

        async def _wait() -> None:
            task = asyncio.create_task(pool1.acquire_async(timeout=5.0))
            await asyncio.sleep(0.02)
            started1.set()
            try:
                await task
            except BaseException as exc:
                outcome1.append(exc)

        loop1.run_until_complete(_wait())
        loop1.close()

    wt1 = threading.Thread(target=run_waiter1)
    wt1.start()
    assert started1.wait(timeout=3.0)

    rt1 = threading.Thread(target=lease1.release)
    rt1.start()
    assert posted1.wait(timeout=3.0)

    loop1.call_soon_threadsafe = orig_call_soon1  # type: ignore[method-assign]
    assert pool1.close() is True
    assert unregistered == [pool1.base_ptr] and pool1.active_slots == 0
    resume1.set()
    rt1.join(timeout=3.0)
    wt1.join(timeout=3.0)
    assert len(outcome1) == 1 and isinstance(outcome1[0], BufferPoolClosedError)

    # 2. Cancelling the waiter and closing its loop before call_soon_threadsafe runs must not double-free.
    pool2 = RegisteredBufferPool(8192, slot_bytes=4096)
    try:
        s1, s2 = pool2.acquire(timeout=0.0), pool2.acquire(timeout=0.0)
        loop2 = asyncio.new_event_loop()
        started2, posted2, closed2 = threading.Event(), threading.Event(), threading.Event()
        task_box: list[asyncio.Task[Any]] = []
        orig_call_soon2 = loop2.call_soon_threadsafe

        def paused_call_soon2(*args: Any, **kwargs: Any) -> Any:
            posted2.set()
            assert closed2.wait(timeout=3.0)
            return orig_call_soon2(*args, **kwargs)

        loop2.call_soon_threadsafe = paused_call_soon2  # type: ignore[method-assign]

        def run_waiter2() -> None:
            asyncio.set_event_loop(loop2)

            async def _wait() -> None:
                task = asyncio.create_task(pool2.acquire_async(timeout=5.0))
                task_box.append(task)
                await asyncio.sleep(0.02)
                started2.set()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            loop2.run_until_complete(_wait())
            loop2.close()
            closed2.set()

        wt2 = threading.Thread(target=run_waiter2)
        wt2.start()
        assert started2.wait(timeout=3.0)

        rt2 = threading.Thread(target=s1.release)
        rt2.start()
        assert posted2.wait(timeout=3.0)

        orig_call_soon2(task_box[0].cancel)
        wt2.join(timeout=3.0)
        rt2.join(timeout=3.0)
        s2.release()
        assert pool2.active_slots == 0 and pool2.free_slots == pool2.num_slots
        assert len(set(pool2._free_slots)) == pool2.num_slots
    finally:
        assert pool2.close() is True


def test_close_vs_last_lease_release_race(caplog):
    """Concurrent close() + last release must either unregister cleanly or log & retain."""
    for _ in range(15):
        caplog.clear()
        unregistered: list[int] = []
        pool = RegisteredBufferPool(
            4096, slot_bytes=4096, register_fn=lambda _p, _s: None, unregister_fn=unregistered.append
        )
        lease = pool.acquire(timeout=0.0)
        barrier = threading.Barrier(2)
        results: list[bool] = []

        def do_release(b: threading.Barrier = barrier, ls: Any = lease) -> None:
            b.wait()
            ls.release()

        def do_close(b: threading.Barrier = barrier, p: RegisteredBufferPool = pool, out: list[bool] = results) -> None:
            b.wait()
            out.append(p.close())

        t1, t2 = threading.Thread(target=do_release), threading.Thread(target=do_close)
        t1.start()
        t2.start()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)

        if results[0]:
            assert unregistered == [pool.base_ptr]
        else:
            assert unregistered == [] and "Closing RegisteredBufferPool with 1 active" in caplog.text


@pytest.mark.asyncio
async def test_lease_context_isolate_and_try_acquire():
    """with lease auto-releases unless isolated; isolate() removes the slot and pins arena even without close()."""
    pool = RegisteredBufferPool(12 * 1024, slot_bytes=4096)

    # 1. Pre-DMA exception inside `with lease:` releases the slot back to the pool.
    with pytest.raises(ValueError, match="pre-dma"):
        with pool.acquire(timeout=0.0) as ls_pre:
            raise ValueError("pre-dma")
    assert ls_pre.released and not ls_pre.isolated and pool.active_slots == 0
    with pytest.raises(RuntimeError, match="already been released"):
        ls_pre.isolate()

    # 2. Unconfirmed DMA failure calling lease.isolate() in except isolates the slot; outer `with` is a no-op.
    with pytest.raises(asyncio.CancelledError):
        with await pool.acquire_async(timeout=1.0) as ls_cancel:
            try:
                raise asyncio.CancelledError()
            except BaseException:
                ls_cancel.isolate()
                raise
    assert ls_cancel.isolated and not ls_cancel.released
    assert pool.num_slots == 3 and pool.free_slots == 2 and pool.active_slots == 0 and pool.isolated_slots == 1
    ls_cancel.isolate()  # idempotent
    with pytest.raises(RuntimeError, match="isolated"):
        with ls_cancel.view():
            pass

    # 3. Healthy pool with all remaining free slots checked out -> try_acquire returns None; closed -> raises.
    ls1, ls2 = pool.try_acquire(), pool.try_acquire()
    assert ls1 is not None and ls2 is not None and pool.try_acquire() is None
    assert pool.num_slots == pool.free_slots + pool.active_slots + pool.isolated_slots
    ls1.release()
    ls2.release()

    assert pool.close() is False
    with pytest.raises(BufferPoolClosedError):
        pool.try_acquire()

    # 4. isolate() pins arena + bound engine immediately even if close() is never called.
    class _Engine:
        def unregister(self, _ptr: int) -> None:
            pass

    eng = _Engine()
    eng_ref = weakref.ref(eng)
    unclosed_pool = RegisteredBufferPool(4096, slot_bytes=4096, unregister_fn=eng.unregister)
    mm_ref = weakref.ref(unclosed_pool._mm)
    ls_unclosed = unclosed_pool.acquire(timeout=0.0)
    ls_unclosed.isolate()
    del ls_unclosed, unclosed_pool, eng
    gc.collect()
    assert eng_ref() is not None and mm_ref() is not None


@pytest.mark.asyncio
async def test_max_isolated_slots_isolates_pool_and_wakes_waiters(caplog):
    """Exceeding max_isolated_slots isolates the pool and wakes blocked sync/async waiters immediately."""
    with pytest.raises(ValueError, match="max_isolated_slots"):
        RegisteredBufferPool(8192, slot_bytes=4096, max_isolated_slots=-1)
    with pytest.raises(ValueError, match="max_isolated_slots"):
        RegisteredBufferPool(8192, slot_bytes=4096, max_isolated_slots=3)

    # 1. Default max_isolated_slots=None trips when the last live slot is isolated and wakes blocked waiters.
    pool = RegisteredBufferPool(4096, slot_bytes=4096)
    held = pool.acquire(timeout=0.0)
    sync_errors: list[Exception] = []
    wt = threading.Thread(target=lambda: _capture_exc(lambda: pool.acquire(timeout=None), sync_errors))
    wt.start()
    async_waiter = asyncio.create_task(pool.acquire_async(timeout=30.0))
    await asyncio.sleep(0.03)

    held.isolate()
    with pytest.raises(BufferPoolIsolatedError):
        await asyncio.wait_for(async_waiter, timeout=2.0)
    wt.join(timeout=2.0)
    assert not wt.is_alive()
    assert len(sync_errors) == 1 and isinstance(sync_errors[0], BufferPoolIsolatedError)
    assert pool.isolated is True and "isolated" in caplog.text

    with pytest.raises(BufferPoolIsolatedError):
        pool.acquire(timeout=None)
    with pytest.raises(BufferPoolIsolatedError):
        await pool.acquire_async(timeout=30.0)
    with pytest.raises(BufferPoolIsolatedError):
        pool.try_acquire()
    assert pool.close() is False

    # 2. Explicit max_isolated_slots=1 on a 4-slot pool: 1st isolate logs warning & degrades, 2nd isolate trips pool.
    caplog.clear()
    pool_n = RegisteredBufferPool(16 * 1024, slot_bytes=4096, max_isolated_slots=1)
    l1, l2 = pool_n.acquire(timeout=0.0), pool_n.acquire(timeout=0.0)
    l1.isolate()
    assert not pool_n.isolated and pool_n.isolated_slots == 1
    assert "isolated slot" in caplog.text
    l3 = pool_n.try_acquire()
    assert l3 is not None
    l3.release()
    l2.isolate()
    assert pool_n.isolated and pool_n.isolated_slots == 2
    with pytest.raises(BufferPoolIsolatedError):
        pool_n.try_acquire()
    assert pool_n.close() is False

    # 3. Zero tolerance max_isolated_slots=0 trips on the very first isolate().
    pool_zero = RegisteredBufferPool(8192, slot_bytes=4096, max_isolated_slots=0)
    pool_zero.acquire(timeout=0.0).isolate()
    assert pool_zero.isolated
    assert pool_zero.close() is False


def test_numa_node_option_skips_libc_off_linux_and_works_best_effort(monkeypatch):
    """numa_node binding never loads libc off Linux and degrades safely on any platform."""
    cdll_calls: list[Any] = []
    monkeypatch.setattr(bp.sys, "platform", "darwin")
    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **k: cdll_calls.append(a) or None)
    pool_darwin = RegisteredBufferPool(8192, slot_bytes=4096, numa_node=0)
    assert cdll_calls == []
    assert pool_darwin.close() is True

    monkeypatch.undo()
    pool = RegisteredBufferPool(64 * 1024, slot_bytes=32 * 1024, numa_node=0)
    try:
        with pool.acquire(timeout=0.0) as slot, slot.view() as mv:
            mv[:4] = b"NUMA"
            assert bytes(mv[:4]) == b"NUMA"
    finally:
        assert pool.close() is True
