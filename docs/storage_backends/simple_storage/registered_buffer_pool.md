# RegisteredBufferPool Usage Guide

`RegisteredBufferPool` (`transfer_queue.storage.payload_transfer.RegisteredBufferPool`) manages pre-registered host staging memory for RDMA `PayloadTransfer` backends in SimpleStorage. It is an internal transport component for backend implementers; application callers continue to use `transfer_queue` / `TransferQueueClient` APIs directly.

Registering and deregistering host memory (`ibv_reg_mr` / `ibv_dereg_mr`) on every RPC dominates small- and medium-batch RDMA latency. `RegisteredBufferPool` allocates one anonymous `mmap` arena upfront, registers it once with the transport engine, and hands out equal-sized 4 KiB-aligned slots across concurrent transfers. When a transfer times out or is cancelled while hardware DMA may still touch the slot, the caller isolates (`lease.isolate()`) that slot so subsequent transfers never reuse its address and shutdown never unmaps live DMA memory.

## Quick Start

Create one pool per transport endpoint or client lifetime, lease one slot per transfer chunk with `with`, and close the pool during `PayloadTransfer.shutdown()`:

```python
from transfer_queue.storage.payload_transfer import (
    BufferPoolClosedError,
    BufferPoolIsolatedError,
    RegisteredBufferPool,
)

# 1. Initialize once at adapter startup.
pool = RegisteredBufferPool(
    capacity_bytes=256 * 1024 * 1024,          # 256 MiB total registered arena
    slot_bytes=16 * 1024 * 1024,               # 16 slots of 16 MiB each
    register_fn=engine.register_local_memory,  # Called once with (base_ptr, arena_bytes)
    unregister_fn=engine.unregister_memory,    # Called on clean close with (base_ptr,)
    numa_node=0,                               # Optional: prefer NUMA node 0 on Linux
    max_isolated_slots=4,                      # Optional: disable pool after >4 isolated slots
)

# 2. Lease one slot per transfer chunk.
async def send_chunk(payload: bytes) -> None:
    nbytes = len(payload)
    with await pool.acquire_async(timeout=5.0) as lease:
        # CPU staging before RDMA starts: any error here exits `with` and returns the slot.
        with lease.view() as mv:
            mv[:nbytes] = payload

        # Submit RDMA and wait for completion.
        try:
            await te_submit_and_wait(ptr=lease.ptr, length=nbytes)
        except BaseException:
            if not te_confirmed_stopped():
                # Hardware DMA may still read `lease.ptr`; isolate this slot permanently.
                lease.isolate()
            raise

# 3. Tear down once during PayloadTransfer.shutdown().
pool.close()
```

## Initializing and Sizing a Pool

Keep a single `RegisteredBufferPool` alive for the lifetime of the transport adapter rather than creating and closing pools per request or reconnection.

```python
RegisteredBufferPool(
    capacity_bytes: int,
    *,
    slot_bytes: int | None = None,
    register_fn: Callable[[int, int], None] | None = None,
    unregister_fn: Callable[[int], None] | None = None,
    numa_node: int | None = None,
    max_isolated_slots: int | None = None,
)
```

| Parameter | Default | Behavior |
|-----------|---------|----------|
| `capacity_bytes` | *(required)* | Target arena budget in bytes (`> 0`). |
| `slot_bytes` | `capacity_bytes` | Usable byte size of each slot (`0 < slot_bytes <= capacity_bytes`). Internal slot stride is rounded up to 4 KiB (`num_slots = max(1, capacity_bytes // stride)`). |
| `register_fn` | `None` | Callback `register_fn(base_ptr, arena_bytes)` invoked once during `__init__`. If it raises, the `mmap` arena is closed before the error propagates. |
| `unregister_fn` | `None` | Callback `unregister_fn(base_ptr)` invoked at most once in `close()` when all slots are idle and none were isolated. |
| `numa_node` | `None` | Best-effort `mbind(MPOL_PREFERRED)` target NUMA node on Linux (`x86_64` / `aarch64`), scoped strictly to the arena without altering caller thread CPU affinity. |
| `max_isolated_slots` | `None` | Maximum permanently isolated slots tolerated (`0 <= max_isolated_slots <= num_slots`). `None` tolerates isolation until all `num_slots` are isolated; `0` disables the pool on the very first isolated slot. |

On Linux the pool uses a private anonymous mapping (`MAP_PRIVATE | MAP_ANONYMOUS`). Arenas of at least 2 MiB align `base_ptr` to a 2 MiB boundary. The pool requests `MADV_HUGEPAGE` on the registered range so it can use transparent huge pages under the host's anonymous memory policy, even when huge pages for shared memory are disabled.

The pool also requests `MADV_DONTFORK` for the entire mapping before registration. Both hints are best effort. After `fork()`, create a new pool in the child. Never use a parent pool or its leases in the child.

## Acquiring Slots

Choose the acquisition method that matches the calling thread model and fallback strategy:

- **`await pool.acquire_async(timeout=...) -> BufferLease`**: Use on `asyncio` event loops (such as `AsyncSimpleStorageManager`). Waiting coroutines receive released slots in strict FIFO order without occupying worker threads, even when callers span multiple event loops.
- **`pool.acquire(timeout=...) -> BufferLease`**: Use on synchronous transport worker threads (such as server-side `SimpleStorageUnit` handlers) that have no running event loop.
- **`pool.try_acquire() -> BufferLease | None`**: Use for non-blocking fast paths. Returns `None` immediately without raising `TimeoutError` when all healthy slots are busy, allowing the caller to fall back to one-off buffer registration. Terminal states (`closed` or `isolated`) still raise immediately.

Stream payloads larger than `pool.slot_bytes` one slot at a time (or as independent single-slot chunk tasks) rather than acquiring multiple slots in a loop within one coroutine. Holding one slot while waiting for a second slot can deadlock concurrent large requests when total demand exceeds `num_slots`, and hoarding multiple slots stalls smaller concurrent transfers across multi-NIC links.

## Reading, Writing, and Isolating a `BufferLease`

### Scoped CPU Access (`lease.view()`)

`with lease.view() as mv:` yields a writable `memoryview` of length `lease.size` over the slot:

- **Do not let derived views escape the `with` block.** Any sub-slice (`mv[:n]`) or zero-copy tensor/array (`torch.frombuffer(mv, ...)`, `np.frombuffer(mv, ...)`) must be deleted before exiting `with lease.view()`, including on exception paths (`try ... finally: del tensor_view`), so Python exception tracebacks do not pin exported pointers into the `mmap` arena.
- **Copy out on `GET` before releasing the lease.** SimpleStorage callers retain returned tensors and NumPy arrays after `PayloadTransfer.request()` returns. Always copy received bytes into caller-owned memory before exiting `with lease:`, never returning views backed by the pooled slot.
- **Exit `lease.view()` before releasing.** Calling `lease.release()` while `lease.view()` is still active raises `RuntimeError`.

### Choosing Between `release()` and `isolate()`

Wrap every acquired lease in `with lease:`. Exiting the `with` block calls `lease.release()` automatically unless `lease.isolate()` was already called.

Decide between normal release and permanent isolation based on whether the RDMA hardware is guaranteed to have stopped accessing `lease.ptr`:

1. **Before RDMA submission, or after confirmed terminal completion (`release()`)**: If serialization fails before posting to the transport engine, if submission fails synchronously before queueing work, or if the engine confirms all slices have reached a terminal state and freed the batch handle, let `with lease:` call `release()` so the slot returns to the free queue.
2. **Unconfirmed timeout or cancellation during RDMA (`isolate()`)**: If `asyncio.wait_for` times out, the caller task receives `asyncio.CancelledError`, or batch cleanup reports `BatchBusy` while slices may still be queued or retried on the NIC, call `lease.isolate()` before re-raising. `isolate()` permanently removes that slot from rotation so late RDMA reads or writes cannot corrupt future transfers.

## Error Handling and Slot Accounting

Distinguish transient contention from terminal pool states when handling acquisition errors:

| Outcome | Meaning | Recommended Caller Action |
|---------|---------|---------------------------|
| `try_acquire() -> None` or `TimeoutError` | Pool is healthy, but all non-isolated slots are currently checked out. | Retry with backoff or fall back to temporary per-call buffer registration. |
| `BufferPoolIsolatedError` | `isolated_slots` exceeded `max_isolated_slots` (or reached `num_slots`). | Fail fast and surface the transport failure; do not retry against this pool. |
| `BufferPoolClosedError` | `pool.close()` has been called. | Abort the request as part of shutdown. |

Slot counts on `RegisteredBufferPool` satisfy a fixed conservation invariant at all times:

```text
pool.num_slots == pool.free_slots + pool.active_slots + pool.isolated_slots
```

- `pool.num_slots`: Total slots carved at initialization (constant; includes isolated slots).
- `pool.free_slots`: Idle slots ready to acquire right now.
- `pool.active_slots`: Slots currently checked out by in-flight leases.
- `pool.isolated_slots`: Slots permanently isolated by `lease.isolate()` (bounded by `pool.num_slots`).

## Shutdown Semantics (`close()`)

Call `pool.close() -> bool` once during adapter teardown after stopping or cancelling in-flight requests:

- **Clean shutdown (`returns True`)**: All `acquire` / `acquire_async` waiters are woken with `BufferPoolClosedError`. When `active_slots == 0` and `isolated_slots == 0`, `close()` invokes `unregister_fn(pool.base_ptr)` once under an internal serialization lock and closes (`munmap`s) the `mmap` arena.
- **Protected retention (`returns False`)**: If any slot is still active or was isolated, if `unregister_fn` raises an error (or is interrupted by `BaseException`), or if an escaped buffer view raises `BufferError` on `munmap`, `close()` skips unmapping and keeps both the `mmap` arena and `unregister_fn` (preserving any bound C++ transport engine reference) alive until process exit. This prevents late RDMA completions or background transport threads from triggering `SIGSEGV` / C++ teardown aborts that would obscure the original failure traceback.
