# Streaming Payload Codec Design

`transfer_queue.storage.payload_transfer.codec` provides the backend-agnostic streaming serializer and assembler used by RDMA `PayloadTransfer` backends (starting with `MooncakeTEPayloadTransfer`) to transfer `dict[str, Any]` payloads through fixed-size registered staging windows such as `RegisteredBufferPool`.

It builds directly on `transfer_queue.utils.serial_utils` so SimpleStorage keeps one canonical serialization format while avoiding unnecessary full-payload copies on hot CPU tensor paths.

## End-to-End Data Flow

```mermaid
flowchart LR
    subgraph Send["Sender: prepare_payload_plan(data) -> PayloadPlan"]
        D["dict[str, Any]"] --> S1["1. General fields & objects<br/>serial_utils.encode() frames"]
        D --> S2["2. Row-contiguous strided CPU Tensor<br/>2-D (rows, row_bytes) uint8 view"]
        D --> S3["3. Homogeneous CPU list[Tensor]<br/>coalesced adjacent-storage views"]
        S1 --> VS["Virtual flat byte stream [0, total_bytes)<br/>bisect index _seg_ends"]
        S2 --> VS
        S3 --> VS
    end

    VS -->|"write_slice(slot_mv, off, len)<br/>chunked into staging window"| RDMA["Pre-registered RDMA slot<br/>(32 MiB per client slot and SU window by default)"]

    RDMA -->|"consume_slice(slot_mv, off, len)<br/>copied directly into target spans"| Spans

    subgraph Recv["Receiver: PayloadAssembler(stream_meta)"]
        Spans["Pre-allocated target Tensor spans (_spans)<br/>frames -> uint8 Tensor<br/>strided -> dense torch.empty(shape)<br/>tensor_lists -> 16 MiB bounded slabs"] --> Fin["finish()<br/>frames -> serial_utils.decode()<br/>strided -> dense Tensor<br/>tensor_lists -> _split_tensor_list()"]
    end
```

## Backend Contract

Any RDMA `PayloadTransfer` backend with bounded staging buffers integrates with the codec through two core entry points (with control-plane metadata such as `RequestHeader.params`, `PayloadReply.meta`, and `data_parser` / `merge_fn` callables encoded via `serial_utils.encode_bytes()` / `serial_utils.decode_bytes()`):

- **`prepare_payload_plan(data: dict[str, Any]) -> PayloadPlan`** (sender): Classifies fields, produces a small control-plane `plan.layout` dict and `plan.total_bytes`, and indexes zero-copy source segments. Call `plan.write_slice(dst_mv, offset, length)` per chunk into staging slots, and always call `plan.close()` in `finally` to release held source `memoryview`s.
- **`PayloadAssembler(stream_meta, expected_total_bytes=...)`** (receiver): Validates `stream_meta` and pre-allocates final receive buffers upfront. Call `assembler.consume_slice(src_mv, offset, length)` as chunks arrive, then `assembler.finish()` to obtain a caller-owned `dict[str, Any]`. Returned objects never alias pooled RDMA staging memory.

```python
# Sender side (chunked through a fixed-size RegisteredBufferPool slot)
plan = prepare_payload_plan(payload)
try:
    send_header(stream_meta=plan.layout, total_bytes=plan.total_bytes)
    offset = 0
    while offset < plan.total_bytes:
        chunk_len = min(slot.size, plan.total_bytes - offset)
        with slot.view() as mv:
            plan.write_slice(mv, offset, chunk_len)
        rdma_transfer(slot.ptr, chunk_len)
        offset += chunk_len
finally:
    plan.close()

# Receiver side
assembler = PayloadAssembler(stream_meta, expected_total_bytes=total_bytes)
offset = 0
while offset < total_bytes:
    chunk_len = wait_next_chunk()
    with slot.view() as mv:
        assembler.consume_slice(mv, offset, chunk_len)
    offset += chunk_len
payload = assembler.finish()
```

## Stream Layout (`stream_meta`)

A payload is represented as a single flat logical byte stream `[0, total_bytes)` partitioned into three contiguous sections described by `stream_meta`:

```python
{
    "frames": [frame0_bytes, frame1_bytes, ...],                        # serial_utils frames
    "strided": [[name, dtype, shape, nbytes], ...],                     # row-contiguous strided CPU tensors
    "tensor_lists": [[name, dtype, [row_shape, ...], nbytes], ...],     # homogeneous CPU list[Tensor]
}
```

Both `PayloadPlan.write_slice()` and `PayloadAssembler.consume_slice()` locate overlapping segments/spans via `bisect.bisect_right`, so arbitrary chunk sizes and unaligned window boundaries work transparently without coupling field boundaries to RDMA window sizes.

### 1. General Path (`frames`)

Contiguous tensors, scalars, NumPy arrays, strings, nested containers, and arbitrary Python objects go through `serial_utils.encode(serial_dict)`. Each encoded frame becomes one zero-copy `memoryview` segment in the byte stream. On the receiver, each non-empty frame is pre-allocated as a `uint8` tensor and passed to `serial_utils.decode()` once all chunks arrive.

### 2. Row-Contiguous Strided Tensor Fast Path (`strided`)

`AsyncSimpleStorageManager.put_data()` shards batched tensors across `N` StorageUnits via strided slices (`field[su::N]`), which are non-contiguous along dim 0 (`stride(0) > row_elems`) while each row (`tensor[0]`) remains contiguous.

- **Sender**: `_try_row_contiguous_2d_u8()` reinterprets the slice as a zero-copy 2-D `(rows, row_bytes)` strided `uint8` NumPy view without allocating a full `.contiguous()` copy. `_copy_strided_into()` streams arbitrary `[seg_off, seg_off + length)` byte ranges directly into the staging window.
- **Receiver**: Pre-allocates the final dense `torch.empty(shape, dtype=dtype)` and receives incoming bytes straight into its underlying `uint8` view.

### 3. Homogeneous CPU Tensor List Fast Path (`tensor_lists`)

Variable-length `NestedTensor` fields on `PUT` and per-row tensor columns returned by `StorageUnitData` on `GET` arrive as `list[torch.Tensor]` of uniform `dtype`. Sending hundreds of small tensors through generic per-item encoding incurs per-row headers and fragmented copies.

- **Sender (`_append_coalesced_tensor_segments`)**: Walks rows in order, ensures contiguity per row only when needed, and coalesces adjacent rows backed by the same `UntypedStorage` into a single `memoryview` segment. This avoids `torch.cat` allocations while preserving contiguous runs produced by prior slab allocations.
- **Receiver (`_build_tensor_list_slabs`)**: Packs consecutive rows into bounded contiguous `torch.empty` slabs capped at `_TENSOR_LIST_SLAB_BYTES` (16 MiB); an oversized single row keeps its own slab without splitting. `finish()` slices each slab back into zero-copy row views via `serial_utils._split_tensor_list()`.
  - **Why bounded 16 MiB slabs?** Per-row `torch.empty` incurs heavy Python/allocator overhead and forces small single-threaded copies. Conversely, packing an entire 200 MiB column into one PyTorch `UntypedStorage` means retaining even 1 un-cleared row in `StorageUnitData` pins the entire 200 MiB until that row is cleared. Capping slabs at 16 MiB achieves near-single-allocation copy throughput while bounding worst-case retained memory per surviving row view.

## Copy Strategy and Constants

| Constant | Value | Rationale |
|----------|-------|-----------|
| `_TORCH_COPY_MIN_BYTES` | `2 MiB` | Below 2 MiB, GIL-releasing single-thread `np.copyto` avoids OpenMP barrier contention across concurrent client copy workers (default 8 workers × 2 OpenMP threads on client; 1 worker × 8 `TQ_NUM_THREADS` on SU). At `>= 2 MiB`, `torch.copy_` uses intra-op OpenMP threads and is ~1.7x–6x faster in host-memory copy profiles. |
| `_TENSOR_LIST_SLAB_BYTES` | `16 MiB` | Upper bound per contiguous receive slab for `list[Tensor]` fields, balancing copy/allocation batching against memory pinned by partial-row retention. |

## Layering: `serial_utils` vs `ZmqPayloadTransfer` vs RDMA `codec.py`

To avoid duplicating serialization logic across transports while keeping each transport aligned with its underlying I/O model, responsibilities divide across three layers:

```mermaid
flowchart TB
    SU["transfer_queue.utils.serial_utils<br/>Canonical msgpack + zero-copy buffer codec<br/>Shared by ZMQ, RDMA PayloadTransfer, and KV clients"]
    ZMQ["ZmqPayloadTransfer (multipart frames)<br/>send_multipart / recv_multipart(copy=False)<br/>Scatter-gather handled by libzmq"]
    CODEC["payload_transfer/codec.py (bounded-window streaming)<br/>PayloadPlan + PayloadAssembler<br/>Shared by MooncakeTE and future RDMA backends"]

    SU --> ZMQ
    SU --> CODEC
```

| Capability | Should live in `serial_utils`? | Fits `ZmqPayloadTransfer`? | Fits RDMA `codec.py`? |
|---|---|---|---|
| General `dict` / object / `BatchMeta` / `Tensor` msgpack framing & single-buffer `encode_bytes`/`decode_bytes` | **Yes (current owner)** | Yes (`ZMQMessage.serialize/deserialize`) | Yes (`frames` + control-plane metadata) |
| Homogeneous `list[Tensor]` multi-run coalescing & `split_tensor_list` | **Yes (promote here)**: unify `PackedTensorList` + multi-run zero-copy coalescing and make `split_tensor_list` public | **Yes**: reduces multipart frame count for both `GET` columns and `PUT` `NestedTensor` lists without unnecessary `torch.cat` when rows live in multiple slabs | **Yes**: reuses coalesced segments on send and bounded slabs on receive |
| Adaptive host copy (`np.copyto` < 2 MiB / `torch.copy_` >= 2 MiB) | **Yes (promote here)**: accelerates `pack_into` / `batch_encode_into` for KV backends too | **No**: `libzmq` copies directly from `copy=False` frames in C++ | **Yes**: hot path in `write_slice` / `consume_slice` |
| Row-contiguous strided 2-D view (`field[su::N]`) | **No**: `pack_into()` is only used for small control objects and MooncakeStore Non-Tensor paths (not large strided tensors) | **No**: `zmq.Frame` requires contiguous buffers per frame, and emitting 1 ZMQ frame per row regresses frame overhead | **Yes**: fuses `.contiguous()` with the unavoidable staging-window copy |
| Flat virtual byte stream (`PayloadPlan.write_slice` / `PayloadAssembler.consume_slice`) | **No** (staging-window mechanic) | **No**: ZMQ already performs scatter-gather over multipart frames; flattening into a byte stream adds an extra copy | **Yes (core abstraction)**: required whenever RDMA streams through fixed-size `RegisteredBufferPool` windows |

## Known Limitations and Future Work (TODO)

1. **Eliminate the second full copy on multi-SU `GET` (top priority — direct-into-final-field assembly)**
   - *Current state*: Each per-SU `PayloadAssembler` allocates its own receive tensors/slabs, and `AsyncSimpleStorageManager.get_data()` then allocates the final `TensorDict` and copies all per-SU outputs a second time (dominating large-batch `GET` latency).
   - *Next step*: Share a `BatchMeta`-driven pre-allocation helper (cf. PR #277) so `PayloadAssembler(destinations=...)` receives each StorageUnit's non-contiguous list of row views `[k, k+N, ...]` directly as `_spans` targets, eliminating the second full copy without changing `consume_slice()`. Keep fallback paths for `data_parser` (dynamic schema changes) and `BatchMeta._links` fan-out, avoid forcing ZMQ's zero-copy `recv_multipart(copy=False)` path through `PayloadAssembler`, and never apply `MADV_DONTFORK` to user-returned `TensorDict` buffers.

2. **Promote proven reusable primitives into `transfer_queue.utils.serial_utils`**
   - Upgrade `serial_utils.PackedTensorList` to support multi-run adjacent-storage coalescing and expose `split_tensor_list()` publicly so `ZmqPayloadTransfer` (both `PUT` variable-length lists and `GET` columns) and RDMA `codec.py` share one zero-copy implementation and drop `zmq.py`'s `torch.cat` budget logic.
   - Move GIL-releasing / parallel copy (`_copy_bytes_into`) into `serial_utils` so `pack_into()` and `batch_encode_into()` avoid holding the GIL on single-threaded `memoryview` assignment.

3. **Zero-staging direct RDMA only for lifecycle-controlled registered pools (e.g. GDR)**
   - *Safety boundary*: Never dynamically register arbitrary user CPU `Tensor.data_ptr()` buffers per RPC — on timeout or cancellation, the caller could mutate or free the tensor while hardware DMA is still in flight, breaking the `RegisteredBufferPool.isolate()` memory-safety invariant.
   - *Next step*: Restrict future zero-staging RDMA extents (`(data_ptr, nbytes)`) strictly to lifecycle-controlled pre-registered pools (such as persistent GPUDirect RDMA device buffers).

4. **Strided multi-threaded staging (low priority, on-demand)**
   - *Current state*: `_copy_strided_into()` uses single-threaded `np.copyto`. With 1 SU, slices are contiguous (non-strided); with `>= 8` SUs, 8 concurrent client copy workers already saturate host memory bandwidth in parallel.
   - *Next step*: Only if profiling shows `2–4` SU multi-GB strided `PUT` is CPU-bound, dispatch large strided slices to ATen's built-in row-parallel `torch.Tensor.copy_()` on the 2-D `as_strided` view rather than hand-writing a custom thread partitioner.
