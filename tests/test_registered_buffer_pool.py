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

"""Unit tests for the fixed-slot RegisteredBufferPool component."""

from __future__ import annotations

import asyncio
import gc
import threading
import time
import weakref
from typing import Any

import pytest
import torch

from transfer_queue.storage.payload_transfer import buffer_pool as bp
from transfer_queue.storage.payload_transfer.buffer_pool import (
    BufferPoolClosedError,
    RegisteredBufferPool,
)


def test_pool_registers_once_serves_fixed_slots_and_reuses():
    registered: list[tuple[int, int]] = []
    unregistered: list[int] = []

    pool = RegisteredBufferPool(
        64 * 1024,
        slot_bytes=16 * 1024,
        align=4096,
        register_fn=lambda ptr, sz: registered.append((ptr, sz)),
        unregister_fn=unregistered.append,
    )
    try:
        assert registered == [(pool.base_ptr, 64 * 1024)]
        assert pool.num_slots == 4
        assert pool.slot_bytes == 16 * 1024

        leases = [pool.acquire(timeout=0.0) for _ in range(4)]
        assert [ls.ptr - pool.base_ptr for ls in leases] == [0, 16 * 1024, 32 * 1024, 48 * 1024]
        assert all(ls.size == 16 * 1024 and ls.capacity == 16 * 1024 for ls in leases)

        with pytest.raises(TimeoutError):
            pool.acquire(timeout=0.0)

        with leases[0].view() as mv:
            mv[:4] = b"TQRD"
        with leases[0].view() as mv:
            t = torch.frombuffer(mv, dtype=torch.uint8, count=4)
            assert bytes(t.tolist()) == b"TQRD"
            del t

        for ls in leases:
            ls.release()
        # Duplicate release is idempotent and must not corrupt the free queue.
        leases[0].release()

        with pytest.raises(RuntimeError, match="released"):
            with leases[0].view():
                pass

        assert pool.active_leases == 0
    finally:
        assert pool.close() is True

    assert unregistered == [pool.base_ptr]


def test_pool_non_aligned_slot_size_and_small_capacity():
    pool = RegisteredBufferPool(64 * 1024, slot_bytes=5000, align=4096)
    try:
        assert pool.num_slots == 8
        assert pool.slot_bytes == 5000
        l1 = pool.acquire(timeout=0.0)
        l2 = pool.acquire(timeout=0.0)
        assert l1.size == 5000 and l1.capacity == 8192
        assert l2.ptr - l1.ptr == 8192
        with l1.view() as mv:
            assert len(mv) == 5000
        l1.release()
        l2.release()
    finally:
        assert pool.close() is True

    # Non-page-aligned capacity >= slot_bytes allocates 1 aligned slot.
    small = RegisteredBufferPool(6000, slot_bytes=5000, align=4096)
    try:
        assert small.num_slots == 1
        assert small.slot_bytes == 5000
        assert small.capacity_bytes == 8192
        lease = small.acquire(timeout=0.0)
        assert lease.size == 5000
        lease.release()
    finally:
        assert small.close() is True


def test_pool_unreturned_lease_is_never_reallocated_over_time(monkeypatch):
    """Unreturned slots stay permanently reserved (no timer-based reclaim)."""
    fake_now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: fake_now[0])

    pool = RegisteredBufferPool(16 * 1024, slot_bytes=8192, align=4096)
    held = pool.acquire(timeout=0.0)
    try:
        with held.view() as mv:
            mv[:4] = b"\x2c\x2c\x2c\x2c"

        fake_now[0] += 86400.0
        other = pool.acquire(timeout=0.0)
        assert other.ptr != held.ptr
        with pytest.raises(TimeoutError):
            pool.acquire(timeout=0.0)

        with held.view() as mv:
            assert bytes(mv[:4]) == b"\x2c\x2c\x2c\x2c"

        other.release()
        assert pool.active_leases == 1
    finally:
        held.release()
        assert pool.close() is True


def test_pool_close_pins_active_lease_and_owner_against_cyclic_gc():
    """close() with an unreturned active lease pins mmap + owner without unmapping or unregistering."""

    class _DummyEngine:
        pass

    unregistered: list[int] = []
    initial_retained = len(bp._RETAINED_ARENAS)
    owner = _DummyEngine()
    owner_ref = weakref.ref(owner)

    pool = RegisteredBufferPool(
        8192,
        slot_bytes=8192,
        align=4096,
        register_fn=lambda _p, _s: None,
        unregister_fn=unregistered.append,
    )
    mm_ref = weakref.ref(pool._mm)
    lease = pool.acquire(timeout=0.0)

    waiter_errors: list[Exception] = []

    def waiter(target_pool: RegisteredBufferPool = pool) -> None:
        try:
            target_pool.acquire(timeout=5.0)
        except Exception as exc:
            waiter_errors.append(exc)

    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.03)

    unmapped = pool.close(retain_owner=owner)
    t.join(timeout=2.0)

    assert unmapped is False
    assert pool.closed
    assert unregistered == []
    assert len(waiter_errors) == 1 and isinstance(waiter_errors[0], BufferPoolClosedError)
    with pytest.raises(BufferPoolClosedError):
        pool.acquire(timeout=0.0)

    with lease.view() as mv:
        mv[0] = 0x5A
        assert mv[0] == 0x5A

    del lease, pool, owner
    gc.collect()
    assert owner_ref() is not None
    assert mm_ref() is not None
    assert len(bp._RETAINED_ARENAS) == initial_retained + 1

    with bp._RETAINED_ARENAS_LOCK:
        mm, view, _eng = bp._RETAINED_ARENAS.pop()
    view.release()
    mm.close()


def test_pool_close_pins_arena_when_unregister_fails(caplog):
    """If unregister_fn fails on close(), the pool pins mmap + owner instead of unmapping under live MR."""

    class _DummyEngine:
        pass

    initial_retained = len(bp._RETAINED_ARENAS)
    owner = _DummyEngine()
    owner_ref = weakref.ref(owner)
    unregister_attempts: list[int] = []

    def failing_unregister(ptr: int) -> None:
        unregister_attempts.append(ptr)
        raise RuntimeError("ibv_dereg_mr EBUSY")

    pool = RegisteredBufferPool(
        8192,
        align=4096,
        register_fn=lambda _p, _s: None,
        unregister_fn=failing_unregister,
    )
    mm_ref = weakref.ref(pool._mm)

    unmapped = pool.close(retain_owner=owner)
    assert unmapped is False
    assert pool.closed
    assert unregister_attempts == [pool.base_ptr]
    assert "0 unreturned lease" not in caplog.text

    del pool, owner
    gc.collect()
    assert owner_ref() is not None
    assert mm_ref() is not None
    assert len(bp._RETAINED_ARENAS) == initial_retained + 1

    with bp._RETAINED_ARENAS_LOCK:
        mm, view, _eng = bp._RETAINED_ARENAS.pop()
    view.release()
    mm.close()


def test_pool_blocking_acquire_wakes_on_release_and_abort():
    pool = RegisteredBufferPool(8192, slot_bytes=8192, align=4096)
    try:
        held = pool.acquire(timeout=0.0)
        with pytest.raises(TimeoutError):
            pool.acquire(timeout=0.02)

        acquired: list[int] = []

        def waiter() -> None:
            ls = pool.acquire(timeout=2.0)
            acquired.append(ls.ptr)
            ls.release()

        t = threading.Thread(target=waiter)
        t.start()
        time.sleep(0.03)
        assert acquired == []
        held.release()
        t.join(timeout=2.0)
        assert acquired == [pool.base_ptr]

        held2 = pool.acquire(timeout=0.0)
        abort_errors: list[Exception] = []

        def aborted_waiter() -> None:
            try:
                pool.acquire(timeout=5.0)
            except Exception as exc:
                abort_errors.append(exc)

        ta = threading.Thread(target=aborted_waiter)
        ta.start()
        time.sleep(0.03)
        pool.abort_waiters()
        ta.join(timeout=2.0)
        assert len(abort_errors) == 1 and isinstance(abort_errors[0], BufferPoolClosedError)
        held2.release()
    finally:
        assert pool.close() is True


def test_pool_multithreaded_stress_and_register_failure():
    initial_retained = len(bp._RETAINED_ARENAS)
    with pytest.raises(RuntimeError, match="boom"):
        RegisteredBufferPool(8192, register_fn=lambda _p, _s: (_ for _ in ()).throw(RuntimeError("boom")))
    assert len(bp._RETAINED_ARENAS) == initial_retained

    pool = RegisteredBufferPool(64 * 1024, slot_bytes=4096, align=4096)
    errors: list[Exception] = []

    def worker(worker_id: int) -> None:
        try:
            for _ in range(50):
                ls = pool.acquire(timeout=2.0)
                with ls.view() as mv:
                    mv[0] = worker_id & 0xFF
                ls.release()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(wid,)) for wid in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert errors == []
    assert pool.active_leases == 0
    assert pool.close() is True


@pytest.mark.asyncio
async def test_pool_async_direct_handoff_fifo_and_cancel_forwarding():
    """Direct slot handoff wakes strictly one FIFO waiter per release and forwards cancelled slots."""
    pool = RegisteredBufferPool(8192, slot_bytes=4096, align=4096)
    try:
        a = pool.acquire(timeout=0.0)
        b = pool.acquire(timeout=0.0)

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
        assert pool.active_leases == 0
    finally:
        assert pool.close() is True


def test_pool_async_cross_loop_and_concurrent_close():
    """acquire_async works across distinct event loops; concurrent close unregisters once."""
    pool = RegisteredBufferPool(8192, slot_bytes=4096, align=4096)
    try:
        a = pool.acquire(timeout=0.0)
        b = pool.acquire(timeout=0.0)
        results: list[int] = []

        def loop_worker(idx: int) -> None:
            async def _run() -> None:
                ls = await pool.acquire_async(timeout=3.0)
                results.append(idx)
                await asyncio.sleep(0.01)
                ls.release()

            asyncio.run(_run())

        threads = [threading.Thread(target=loop_worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        time.sleep(0.05)
        a.release()
        b.release()
        for t in threads:
            t.join(timeout=5.0)
        assert sorted(results) == list(range(6))
        assert pool.active_leases == 0
    finally:
        assert pool.close() is True

    unregister_calls: list[int] = []
    entered = threading.Event()
    release = threading.Event()

    def slow_unregister(ptr: int) -> None:
        unregister_calls.append(ptr)
        entered.set()
        release.wait(timeout=2.0)
        assert pool2._mm is not None

    pool2 = RegisteredBufferPool(8192, align=4096, register_fn=lambda _p, _s: None, unregister_fn=slow_unregister)
    outcomes: list[bool] = []
    threads2 = [threading.Thread(target=lambda: outcomes.append(pool2.close())) for _ in range(4)]
    for t in threads2:
        t.start()
    assert entered.wait(timeout=2.0)
    time.sleep(0.05)
    assert pool2._mm is not None
    release.set()
    for t in threads2:
        t.join(timeout=3.0)
    assert len(unregister_calls) == 1
    assert outcomes == [True, True, True, True]
    assert pool2._mm is None


def test_lease_release_during_active_view_defers_slot_return_and_protects_close():
    """Calling lease.release() while a view() is active defers slot return until the view exits."""
    pool = RegisteredBufferPool(4096, slot_bytes=4096, align=4096)
    try:
        lease = pool.acquire(timeout=0.0)
        with lease.view() as mv:
            mv[0] = 0x5A
            lease.release()
            assert lease.released is True
            assert pool.active_leases == 1
            with pytest.raises(TimeoutError):
                pool.acquire(timeout=0.0)
            with pytest.raises(RuntimeError):
                with lease.view():
                    pass
        assert pool.active_leases == 0
        reacquired = pool.acquire(timeout=0.0)
        reacquired.release()
    finally:
        assert pool.close() is True

    with bp._RETAINED_ARENAS_LOCK:
        before = len(bp._RETAINED_ARENAS)
    pool2 = RegisteredBufferPool(4096, slot_bytes=4096, align=4096)
    lease2 = pool2.acquire(timeout=0.0)
    try:
        with lease2.view() as mv2:
            mv2[0] = 0xA5
            lease2.release()
            assert pool2.close() is False
    finally:
        with bp._RETAINED_ARENAS_LOCK:
            retained = bp._RETAINED_ARENAS[before:]
            del bp._RETAINED_ARENAS[before:]
        for mm, view, _owner in retained:
            view.release()
            mm.close()


def test_cross_thread_cancel_and_loop_close_does_not_double_release_slot():
    """Cancelling acquire_async + closing its loop before call_soon_threadsafe must not double-free."""
    pool = RegisteredBufferPool(8192, slot_bytes=4096, align=4096)
    try:
        s1 = pool.acquire(timeout=0.0)
        s2 = pool.acquire(timeout=0.0)

        waiter_loop = asyncio.new_event_loop()
        loop_ready = threading.Event()
        waiter_task_box: list[asyncio.Task[Any]] = []
        handoff_entered = threading.Event()
        cancel_done = threading.Event()

        orig_call_soon = waiter_loop.call_soon_threadsafe

        def delayed_call_soon(*args: Any, **kwargs: Any) -> Any:
            handoff_entered.set()
            assert cancel_done.wait(timeout=3.0)
            return orig_call_soon(*args, **kwargs)

        waiter_loop.call_soon_threadsafe = delayed_call_soon  # type: ignore[method-assign]

        def run_waiter() -> None:
            asyncio.set_event_loop(waiter_loop)

            async def _wait() -> None:
                task = asyncio.create_task(pool.acquire_async(timeout=5.0))
                waiter_task_box.append(task)
                await asyncio.sleep(0.02)
                loop_ready.set()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            waiter_loop.run_until_complete(_wait())
            waiter_loop.close()
            cancel_done.set()

        wt = threading.Thread(target=run_waiter)
        wt.start()
        assert loop_ready.wait(timeout=3.0)

        rel_thread = threading.Thread(target=s1.release)
        rel_thread.start()
        assert handoff_entered.wait(timeout=3.0)

        orig_call_soon(waiter_task_box[0].cancel)
        wt.join(timeout=3.0)
        rel_thread.join(timeout=3.0)

        s2.release()
        assert pool.active_leases == 0
        assert len(pool._free_slots) == pool.num_slots
        assert len(set(pool._free_slots)) == pool.num_slots
    finally:
        assert pool.close() is True


def test_mbind_preferred_linux_guard_and_best_effort(monkeypatch):
    """_mbind_preferred is a strict no-op off Linux and best-effort with typed ctypes on Linux."""
    called: list[str] = []
    monkeypatch.setattr(bp, "_get_linux_mbind_fn", lambda: called.append("init") or None)
    monkeypatch.setattr(bp.sys, "platform", "darwin")
    bp._mbind_preferred(0x1000, 4096, numa_node=0)
    assert called == []

    monkeypatch.undo()
    pool = RegisteredBufferPool(64 * 1024, slot_bytes=32 * 1024, align=4096, numa_node=0)
    try:
        slot = pool.acquire(timeout=0.0)
        try:
            with slot.view() as mv:
                mv[:4] = b"NUMA"
                assert bytes(mv[:4]) == b"NUMA"
        finally:
            slot.release()
    finally:
        assert pool.close() is True


def test_close_reclaims_in_transit_async_handoff_without_leaking():
    """Closing while an async direct handoff is still in transit must reclaim the slot and unmap cleanly."""
    unregistered: list[int] = []
    pool = RegisteredBufferPool(
        4096,
        slot_bytes=4096,
        align=4096,
        register_fn=lambda _p, _s: None,
        unregister_fn=unregistered.append,
    )
    lease = pool.acquire(timeout=0.0)

    loop = asyncio.new_event_loop()
    waiter_started = threading.Event()
    handoff_posted = threading.Event()
    close_done = threading.Event()
    waiter_outcome: list[object] = []

    orig_call_soon = loop.call_soon_threadsafe

    def paused_call_soon(*args: Any, **kwargs: Any) -> Any:
        handoff_posted.set()
        assert close_done.wait(timeout=3.0)
        return orig_call_soon(*args, **kwargs)

    loop.call_soon_threadsafe = paused_call_soon  # type: ignore[method-assign]

    def run_waiter() -> None:
        asyncio.set_event_loop(loop)

        async def _run() -> None:
            task = asyncio.create_task(pool.acquire_async(timeout=5.0))
            await asyncio.sleep(0.02)
            waiter_started.set()
            try:
                await task
            except BaseException as exc:
                waiter_outcome.append(exc)

        loop.run_until_complete(_run())
        loop.close()

    wt = threading.Thread(target=run_waiter)
    wt.start()
    assert waiter_started.wait(timeout=3.0)

    # Release starts direct handoff; pause before event loop wakes waiter.
    rel_thread = threading.Thread(target=lease.release)
    rel_thread.start()
    assert handoff_posted.wait(timeout=3.0)

    # Restore call_soon_threadsafe so close() can wake the waiter cleanly.
    loop.call_soon_threadsafe = orig_call_soon  # type: ignore[method-assign]
    assert pool.close() is True
    assert unregistered == [pool.base_ptr]
    assert pool.active_leases == 0
    close_done.set()

    rel_thread.join(timeout=3.0)
    wt.join(timeout=3.0)
    assert len(waiter_outcome) == 1 and isinstance(waiter_outcome[0], BufferPoolClosedError)


def test_close_retains_arena_instead_of_raising_buffer_error_on_escaped_view(caplog):
    """Escaped child memoryview must not crash close() with BufferError."""
    with bp._RETAINED_ARENAS_LOCK:
        before = len(bp._RETAINED_ARENAS)

    pool = RegisteredBufferPool(4096, slot_bytes=4096, align=4096)
    escaped_view: memoryview | None = None
    try:
        with pool.acquire(timeout=0.0) as lease:
            with lease.view() as mv:
                mv[:4] = b"TEST"
                escaped_view = mv[:4]
        assert pool.active_leases == 0
        assert pool.close() is False
        assert pool.close() is False
        assert "exported buffer views" in caplog.text
        assert bytes(escaped_view) == b"TEST"
    finally:
        if escaped_view is not None:
            escaped_view.release()
        with bp._RETAINED_ARENAS_LOCK:
            retained = bp._RETAINED_ARENAS[before:]
            del bp._RETAINED_ARENAS[before:]
        for mm, view, _owner in retained:
            if view is not None:
                view.release()
            mm.close()


def test_pool_align_greater_than_page_size_aligns_base_and_slot_ptrs():
    """align > OS page size must strictly align base_ptr and every lease.ptr to align."""
    for align in (64 * 1024, 2 * 1024 * 1024):
        registered: list[tuple[int, int]] = []
        pool = RegisteredBufferPool(
            2 * align,
            slot_bytes=align,
            align=align,
            register_fn=lambda ptr, sz, r=registered: r.append((ptr, sz)),
        )
        try:
            assert pool.base_ptr % align == 0
            assert registered == [(pool.base_ptr, 2 * align)]
            l1 = pool.acquire(timeout=0.0)
            l2 = pool.acquire(timeout=0.0)
            assert l1.ptr % align == 0
            assert l2.ptr % align == 0
            assert l2.ptr - l1.ptr == align
            with l2.view() as mv:
                mv[0] = 0x77
                mv[-1] = 0x88
                assert mv[0] == 0x77 and mv[-1] == 0x88
            l1.release()
            l2.release()
        finally:
            assert pool.close() is True


def test_lease_context_manager_and_retire_semantics():
    """with lease: auto-releases on normal/error exit; retire() permanently isolates the slot."""
    unregistered: list[int] = []
    with bp._RETAINED_ARENAS_LOCK:
        before = len(bp._RETAINED_ARENAS)

    pool = RegisteredBufferPool(
        8192,
        slot_bytes=4096,
        align=4096,
        register_fn=lambda _p, _s: None,
        unregister_fn=unregistered.append,
    )
    try:
        with pool.acquire(timeout=0.0) as ls_ok:
            assert pool.active_leases == 1
            assert not ls_ok.released and not ls_ok.retired
        assert ls_ok.released and pool.active_leases == 0

        with pytest.raises(ValueError, match="pre-dma"):
            with pool.acquire(timeout=0.0) as ls_err:
                raise ValueError("pre-dma")
        assert ls_err.released and pool.active_leases == 0

        with pytest.raises(RuntimeError, match="already been released"):
            ls_err.retire()

        with pool.acquire(timeout=0.0) as ls_ret:
            ls_ret.retire()
            ls_ret.retire()
        assert ls_ret.retired and not ls_ret.released
        assert pool.active_leases == 0
        assert pool.retired_leases == 1

        with pytest.raises(RuntimeError, match="retired"):
            with ls_ret.view():
                pass

        other = pool.acquire(timeout=0.0)
        assert other.ptr != ls_ret.ptr
        with pytest.raises(TimeoutError):
            pool.acquire(timeout=0.0)
        other.release()

        assert pool.close() is False
        assert unregistered == []
    finally:
        with bp._RETAINED_ARENAS_LOCK:
            retained = bp._RETAINED_ARENAS[before:]
            del bp._RETAINED_ARENAS[before:]
        for mm, view, _owner in retained:
            if view is not None:
                view.release()
            mm.close()


def test_close_vs_last_lease_release_always_unregisters_or_warns(caplog):
    """Concurrent close() + last release must never silently leak without unregistering or warning."""
    for _ in range(30):
        caplog.clear()
        unregistered: list[int] = []
        with bp._RETAINED_ARENAS_LOCK:
            before = len(bp._RETAINED_ARENAS)
        pool = RegisteredBufferPool(
            4096,
            slot_bytes=4096,
            align=4096,
            register_fn=lambda _p, _s: None,
            unregister_fn=unregistered.append,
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

        t1 = threading.Thread(target=do_release)
        t2 = threading.Thread(target=do_close)
        t1.start()
        t2.start()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)

        if results[0]:
            assert unregistered == [pool.base_ptr]
            with bp._RETAINED_ARENAS_LOCK:
                assert len(bp._RETAINED_ARENAS) == before
        else:
            assert unregistered == []
            assert "Closing RegisteredBufferPool with 1 active" in caplog.text
            with bp._RETAINED_ARENAS_LOCK:
                retained = bp._RETAINED_ARENAS[before:]
                del bp._RETAINED_ARENAS[before:]
            assert len(retained) == 1
            for mm, view, _owner in retained:
                if view is not None:
                    view.release()
                mm.close()


@pytest.mark.asyncio
async def test_all_slots_retired_fails_fast_and_wakes_blocked_waiters():
    """Retiring the last slot wakes blocked sync/async waiters and fails future acquires immediately."""
    with bp._RETAINED_ARENAS_LOCK:
        before = len(bp._RETAINED_ARENAS)

    pool = RegisteredBufferPool(4096, slot_bytes=4096, align=4096)
    try:
        held = pool.acquire(timeout=0.0)
        sync_errors: list[BaseException] = []

        def sync_waiter() -> None:
            try:
                pool.acquire(timeout=None)
            except BaseException as exc:
                sync_errors.append(exc)

        wt = threading.Thread(target=sync_waiter)
        wt.start()
        async_waiter = asyncio.create_task(pool.acquire_async(timeout=30.0))
        await asyncio.sleep(0.03)

        # Retiring the only slot must wake both waiters immediately without blocking.
        t0 = time.monotonic()
        held.retire()
        with pytest.raises(TimeoutError, match="retired"):
            await asyncio.wait_for(async_waiter, timeout=2.0)
        wt.join(timeout=2.0)
        assert not wt.is_alive()
        assert len(sync_errors) == 1 and isinstance(sync_errors[0], TimeoutError)
        assert time.monotonic() - t0 < 2.0

        # Future acquires fail fast even with long/infinite timeout; try_acquire returns None.
        t1 = time.monotonic()
        with pytest.raises(TimeoutError, match="retired"):
            pool.acquire(timeout=None)
        with pytest.raises(TimeoutError, match="retired"):
            await pool.acquire_async(timeout=30.0)
        assert time.monotonic() - t1 < 0.5
        assert pool.try_acquire() is None
        assert pool.close() is False
    finally:
        with bp._RETAINED_ARENAS_LOCK:
            retained = bp._RETAINED_ARENAS[before:]
            del bp._RETAINED_ARENAS[before:]
        for mm, view, _owner in retained:
            if view is not None:
                view.release()
            mm.close()


@pytest.mark.asyncio
async def test_dma_guard_fail_closed_and_try_acquire():
    """dma_guard() retires on any exit without complete(); try_acquire() never blocks or raises."""
    with bp._RETAINED_ARENAS_LOCK:
        before = len(bp._RETAINED_ARENAS)

    pool = RegisteredBufferPool(8192, slot_bytes=4096, align=4096)
    try:
        # Normal completion inside dma_guard releases cleanly via outer with-block.
        lease = pool.try_acquire()
        assert lease is not None
        with lease:
            with lease.dma_guard() as dma:
                with pytest.raises(RuntimeError, match="dma_guard"):
                    lease.release()
                dma.complete()
        assert lease.released and not lease.retired
        assert pool.active_leases == 0 and pool.retired_leases == 0

        # Abnormal exit (CancelledError) inside dma_guard auto-retires the slot (fail-closed).
        with pytest.raises(asyncio.CancelledError):
            with await pool.acquire_async(timeout=1.0) as ls_cancel:
                with ls_cancel.dma_guard():
                    raise asyncio.CancelledError()
        assert ls_cancel.retired and not ls_cancel.released
        assert pool.active_leases == 0 and pool.retired_leases == 1

        # Missing dma.complete() even on normal exit also auto-retires (fail-closed).
        ls_forgot = pool.try_acquire()
        assert ls_forgot is not None
        assert pool.try_acquire() is None  # 1 retired + 1 active = exhausted
        with ls_forgot:
            with ls_forgot.dma_guard():
                pass
        assert ls_forgot.retired and not ls_forgot.released
        assert pool.retired_leases == 2
        assert pool.try_acquire() is None

        assert pool.close() is False
        assert pool.try_acquire() is None
    finally:
        with bp._RETAINED_ARENAS_LOCK:
            retained = bp._RETAINED_ARENAS[before:]
            del bp._RETAINED_ARENAS[before:]
        for mm, view, _owner in retained:
            if view is not None:
                view.release()
            mm.close()


def test_lease_tensor_copy_helpers_unaligned_strided_empty_and_no_view_leak():
    """copy_from_tensors / copy_to_tensors handle unaligned offsets, coalescing, strided, empty, and errors."""
    pool = RegisteredBufferPool(4096, slot_bytes=4096, align=4096)
    try:
        prefix = torch.tensor([1, 2, 3], dtype=torch.uint8)
        base_fp32 = torch.arange(6, dtype=torch.float32)
        row_a, row_b = base_fp32[:3], base_fp32[3:]  # adjacent slices in same storage -> coalesced
        bf16_t = torch.tensor([1.5, -2.25], dtype=torch.bfloat16)
        empty_t = torch.empty((0, 4), dtype=torch.float32)
        strided_src = torch.arange(12, dtype=torch.int32).reshape(3, 4)[:, ::2]  # non-contiguous

        src_tensors = [prefix, row_a, row_b, empty_t, bf16_t, strided_src]
        # Intentionally unaligned offsets: 0, 3, 15, 27, 27, 31.
        offsets: list[int] = []
        off = 0
        for t in src_tensors:
            offsets.append(off)
            off += t.nbytes
        assert offsets[:4] == [0, 3, 15, 27]

        dst_prefix = torch.empty_like(prefix)
        dst_base = torch.empty_like(base_fp32)
        dst_a, dst_b = dst_base[:3], dst_base[3:]
        dst_empty = torch.empty_like(empty_t)
        dst_bf16 = torch.empty_like(bf16_t)
        dst_strided_backing = torch.zeros((3, 4), dtype=torch.int32)
        dst_strided = dst_strided_backing[:, ::2]
        dst_tensors = [dst_prefix, dst_a, dst_b, dst_empty, dst_bf16, dst_strided]

        with pool.acquire(timeout=0.0) as lease:
            lease.copy_from_tensors(src_tensors, offsets)
            lease.copy_to_tensors(dst_tensors, offsets)

            # Out-of-bounds offset raises ValueError and must not leak buffer views in the exception traceback.
            saved_exc: BaseException | None = None
            try:
                lease.copy_from_tensors([base_fp32], [4090])
            except ValueError as exc:
                saved_exc = exc
            assert saved_exc is not None

        for src, dst in zip(src_tensors, dst_tensors, strict=True):
            assert torch.equal(src, dst)
        # Untouched columns of dst_strided_backing must remain zero.
        assert torch.equal(dst_strided_backing[:, 1::2], torch.zeros((3, 2), dtype=torch.int32))
        assert pool.close() is True
        del saved_exc
    finally:
        pool.close()


def test_arena_at_least_2mib_auto_aligns_to_thp_boundary():
    """Default align=4096 with arena_bytes >= 2 MiB auto-aligns base_ptr to 2 MiB for THP."""
    thp = 2 * 1024 * 1024
    registered: list[tuple[int, int]] = []
    pool = RegisteredBufferPool(
        thp,
        slot_bytes=thp,
        align=4096,
        register_fn=lambda ptr, sz: registered.append((ptr, sz)),
    )
    try:
        assert pool.base_ptr % thp == 0
        assert registered == [(pool.base_ptr, thp)]
    finally:
        assert pool.close() is True
