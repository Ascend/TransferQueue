# Streaming Payload Codec Design

`transfer_queue.storage.payload_transfer.codec` provides the backend-agnostic streaming serializer and assembler used by RDMA `PayloadTransfer` backends (starting with `MooncakeTEPayloadTransfer`) to transfer `dict[str, Any]` payloads through fixed-size registered staging windows such as `RegisteredBufferPool`.

It builds directly on `transfer_queue.utils.serial_utils` so SimpleStorage keeps one canonical serialization format while avoiding unnecessary full-payload copies on hot CPU tensor paths.

## End-to-End Data Flow

```mermaid
flowchart LR
    subgraph Send["Sender: prepare_payload_plan(data) -> PayloadPlan"]
        D["dict[str, Any]"] --> S1["1. General fields & objects<br/>serial_utils.encode() frames"]
        D --> S2["2. Dense CPU rows<br/>stride or row indices"]
        D --> S3["3. JaggedColumn or CPU list[Tensor]<br/>coalesced adjacent ranges"]
        S1 --> VS["PayloadPlan<br/>sources, source offsets and byte ends"]
        S2 --> VS
        S3 --> VS
    end

    VS -->|"write_slice(slot_mv, off, len)<br/>chunked into staging window"| RDMA["Pre-registered RDMA slot<br/>(32 MiB per client slot and SU window by default)"]

    RDMA -->|"consume_slice(slot_mv, off, len)<br/>copied directly into target spans"| Spans

    subgraph Recv["Receiver: PayloadAssembler(stream_meta, destinations=...)"]
        Spans["Preallocated receive spans<br/>frames → uint8 tensor<br/>strided → dense tensor<br/>tensor_lists → output column or bounded slabs"] --> Fin["finish() → ordinary payload<br/>finish_get() → ordinary payload + direct_fields"]
    end
```

## Backend Contract

The SimpleStorage manager serializes each `data_parser` or `merge_fn` once per request with `cloudpickle`. Every shard carries the same bytes in `RequestHeader.params`. Each storage unit decodes the callback before use. Both ZMQ and RDMA treat those bytes as ordinary metadata.

RDMA backends encode `RequestHeader.params` and `PayloadReply.meta` with `serial_utils.encode_bytes()` and decode them with `serial_utils.decode_bytes()`. They use two codec entry points for payloads in bounded staging buffers.

- **`prepare_payload_plan(data: dict[str, Any]) -> PayloadPlan`** (sender): Classifies fields, produces a small control-plane `plan.layout` dict and `plan.total_bytes`, and indexes zero-copy source segments. Call `plan.write_slice(dst_mv, offset, length)` per chunk into staging slots, and always call `plan.close()` in `finally` to release held source `memoryview`s.
- **`PayloadAssembler(stream_meta, expected_total_bytes=..., destinations=...)`** (receiver) validates the stream metadata and binds receive spans. For GET, each optional `DirectTensorDestination` identifies an output column and the rows this request may write. The receiver uses ordinary buffers for fields without a matching destination. Pass each chunk to `consume_slice()`. After all local copies complete, call `finish_get(meta, wire_bytes)` for a GET reply or `finish()` for a PUT or UPDATE payload. Neither result aliases the staging pool.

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

# GET receiver
assembler = PayloadAssembler(stream_meta, expected_total_bytes=total_bytes, destinations=destinations)
offset = 0
while offset < total_bytes:
    chunk_len = wait_next_chunk()
    with slot.view() as mv:
        assembler.consume_slice(mv, offset, chunk_len)
    offset += chunk_len
reply = assembler.finish_get(meta, wire_bytes)
```

SimpleStorage encodes the post-merge `stored_shapes` of an UPDATE as one MessagePack byte string in `PayloadReply.meta`. Each field holds a dtype name and a list of row shapes, or `None` for a non-tensor column. Both RDMA and ZMQ forward those bytes unchanged. The manager decodes shapes directly into tuples for schema assembly, avoiding a temporary Python list for every row.

## Stream Layout (`stream_meta`)

`StreamMeta` describes three contiguous sections of the payload byte stream `[0, total_bytes)`.
The receiver assembles fields by section, so a PUT `data_parser` should look up fields by name.
An UPDATE `merge_fn` should not depend on the order in which different fields are merged.

```python
{
    "frames": [frame0_bytes, frame1_bytes, ...],                        # serial_utils frames
    "strided": [(name, dtype, shape, nbytes), ...],                     # selected rows of dense CPU tensors
    "tensor_lists": [(name, dtype, [row_shape, ...], nbytes), ...],     # jagged or homogeneous tensor rows
}
```

MessagePack encodes both lists and tuples as arrays. In Python, `StreamMeta` uses tuples for `shape` and `row_shape`. When calling `PayloadAssembler` directly, pass row shapes as a list of tuples, such as `[(2, 3), (4, 3)]`. Inner lists fail the Direct-GET shape comparison and the field falls back to receive slabs.

`PayloadPlan.write_slice()` gathers bytes from source buffers into the staging window. `PayloadAssembler.consume_slice()` scatters those bytes into receive buffers. The sender and receiver can split the same byte stream at different boundaries. Each indexes its own parts by exclusive byte ends. Both use `_window_bounds` to find overlapping parts and `_row_bounds` to separate complete matrix rows from partial rows at either edge.

### 1. General Path (`frames`)

Contiguous tensors, scalars, NumPy arrays, strings, nested containers, and arbitrary Python objects go through `serial_utils.encode(serial_dict)`. Each encoded frame becomes one zero-copy `memoryview` segment in the byte stream. On the receiver, each non-empty frame is pre-allocated as a `uint8` tensor and passed to `serial_utils.decode()` once all chunks arrive.

### 2. Dense row selection (`strided`)

For PUT and UPDATE, the manager shares one `WriteBatch` across storage units. It passes each unit's batch positions to `prepare_shard` and reuses the resulting `WriteShard` on retries. Direct transport callers with preselected fields use `WriteShard.full(fields)`. The shard and its row indices stay on the sender.

- Equally spaced positions use a slice such as `field[su::N]`. The codec streams row-contiguous slices as 2-D byte views.
- Irregular positions such as `[0, 1, 3]` use indexed gathers for nonempty, contiguous CPU tensors on MooncakeTE and NIXL. `WriteBatch` shares a byte view of each column across shards and one index tensor across fields in each shard. A single copy worker builds the plan and packs any inline payload before the signaling loop sends it. For each staging window, `torch.index_select(..., out=...)` gathers complete rows directly into the window. Unsupported layouts are selected before dispatch.
- ZMQ selects the rows before dispatch and reuses them for retries. The multipart encoder and its pickle fallback receive only this shard's data.

Both directions use the same row boundaries. The codec copies up to two partial rows as byte slices and handles the complete rows in one operation. Only the selected shape and bytes go over the wire. The storage unit reconstructs a dense tensor in request order, so callbacks see the same rows as before.

### 3. Homogeneous CPU Tensor List Fast Path (`tensor_lists`)

`PUT` and `UPDATE` share the same row selection and encoding. Both sender representations below produce the same `tensor_lists` layout. The receiver gets the selected rows in request order, including empty rows.

- **Jagged CPU tensors.** For a `torch.jagged` column with contiguous `values` and a variable first dimension per row, the manager prepares one `JaggedColumn` before routing. The RDMA codec reads shapes and byte ranges directly from the original column at the shard's positions. It merges adjacent byte ranges and skips gaps using explicit `lengths` when present. Each range holds a reference to the shared values buffer, a stream end and a byte offset. Closing a plan drops its references without affecting other storage units or retries. Only the selected bytes enter the staging pool.
- **Tensor lists.** Other nested layouts are unbound once per column. For these rows and the CPU tensor lists returned by `GET`, `serial_utils.merge_adjacent_cpu_tensors()` merges adjacent rows sharing the same storage. KV writes keep using ordinary row views.
- **Receiver (`_bind_destination_rows` / `_build_tensor_list_slabs`)**:
  - **Direct-into-final-field fast path (`destinations` provided, e.g. multi-SU `GET`)**:
    - *Output layout* — The manager allocates one CPU byte buffer per eligible column using `BatchMeta.field_schema`. A scalar or uniform column has a fixed row size. A ragged column also stores leading-dimension offsets. All fields in a routed request share the same output positions. The manager represents equally spaced positions as a `range`.
    - *Unpack* — The codec checks dtype, shapes and byte count before binding the destination. Consecutive rows map to one slice. Uniform rows at a fixed stride map to a slice of a 2-D byte matrix. For other layouts the first copy worker splits the column into row views once. A per-column lock protects this setup only. Workers then copy to disjoint rows with the existing scatter helper, including slices that start or end inside a row.
    - *Ownership* — Workers create temporary views over the NumPy allocation. After the copies finish, the caller wraps the same bytes with `torch.from_numpy` in its own PyTorch context. The result keeps the buffer alive independently of the staging pool. The underlying storage cannot grow in place. A caller that needs to grow it can clone the tensor first.
    - *Completion* — A local `PayloadReply` reports completed fields in `direct_fields` and returns ordinary values in `payload`. Each requested field must appear exactly once. For aligned, fixed-size `kv_link` groups, the manager broadcasts each representative row into its own group once all contributing requests succeed. The copies are independently writable.
    - *Fallback* — If a request cannot bind a field, only that field is repacked. The manager reads the completed rows from the column and uses ordinary values from the remaining replies. Irregular or variable-length `kv_link` groups, ambiguous uniform `(1,)` schemas and variable trailing dimensions use the original merge path. Non-tensors keep their usual decoder. Requests with a `data_parser` bypass pre-allocation.
  - **Default bounded-slab path (no matching `destinations`, e.g. server `PUT`)**: Packs consecutive rows into bounded contiguous `torch.empty` slabs capped at `_TENSOR_LIST_SLAB_BYTES` (16 MiB); an oversized single row keeps its own slab without splitting. `finish()` slices each slab back into zero-copy row views via `serial_utils.split_tensor_list()`.
    - **Why bounded 16 MiB slabs?** Per-row `torch.empty` incurs heavy Python/allocator overhead and forces small single-threaded copies. Conversely, packing an entire 200 MiB column into one PyTorch `UntypedStorage` means retaining even 1 un-cleared row in `StorageUnitData` pins the entire 200 MiB until that row is cleared. Capping slabs at 16 MiB achieves near-single-allocation copy throughput while bounding worst-case retained memory per surviving row view.

## Copy Strategy and Constants

| Constant | Value | Rationale |
|----------|-------|-----------|
| `serial_utils.TORCH_COPY_MIN_BYTES` | `2 MiB` | For contiguous copies (`serial_utils.copy_bytes_into`) and whole rows in a strided receive span, writable buffers use `torch.copy_` at or above this threshold when `allow_torch=True`. Below `64 KiB`, `copy_bytes_into` uses direct `memoryview` slice copy; between `64 KiB` and `2 MiB`, for read-only sources, or inside uncapped Python thread pools (`allow_torch=False`, as in `pack_into()` and `batch_encode_into()`), copies use GIL-releasing `np.copyto`. Multi-view scatter always uses `torch.split_with_sizes_copy`, copying only the current slice into a temporary `bytearray` if the source is read-only. |
| `_TENSOR_LIST_SLAB_BYTES` | `16 MiB` | Upper bound per contiguous receive slab for `list[Tensor]` fields, balancing copy/allocation batching against memory pinned by partial-row retention. |

## ZMQ jagged writes

For PUT and UPDATE, ZMQ uses the same `JaggedColumn` selection as RDMA. The sender slices the selected bytes directly from `values` and emits the existing tensor metadata and one frame per row, including empty rows. This avoids constructing a CPU tensor for every row on the sender. The receiver still sees a list of independent tensors, so clearing one row can release its storage and checkpointing a row saves only that row. The frame count and GET path stay unchanged.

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
| Homogeneous `list[Tensor]` merging & `split_tensor_list` | **Yes (current owner)**: `is_plain_cpu_tensor`, `merge_adjacent_cpu_tensors`, `PackedTensorList`, and public `split_tensor_list` | **Partial**: `GET` uses single-run zero-copy or bounded `torch.cat` via `PackedTensorList`; multi-span `GET` and `PUT`/`UPDATE` packing are intentionally omitted due to ZMQ page-fault / per-run overhead and `StorageUnitData` pickle checkpoint bloat | **Yes**: reuses merged views on send and bounded slabs + `split_tensor_list` on receive |
| Adaptive host copy (`copy_bytes_into`, `TORCH_COPY_MIN_BYTES`) | **Yes (current owner)**: accelerates `pack_into` / `batch_encode_into` for KV backends too | **No**: `libzmq` copies directly from `copy=False` frames in C++ | **Yes**: hot path in `write_slice` / `consume_slice` |
| Row-contiguous strided 2-D view (`field[su::N]`) | **No**: `pack_into()` is only used for small control objects and MooncakeStore Non-Tensor paths (not large strided tensors) | **No**: `zmq.Frame` requires contiguous buffers per frame, and emitting 1 ZMQ frame per row regresses frame overhead | **Yes**: fuses `.contiguous()` with the unavoidable staging-window copy |
| Flat virtual byte stream (`PayloadPlan.write_slice` / `PayloadAssembler.consume_slice`) | **No** (staging-window mechanic) | **No**: ZMQ already performs scatter-gather over multipart frames; flattening into a byte stream adds an extra copy | **Yes (core abstraction)**: required whenever RDMA streams through fixed-size `RegisteredBufferPool` windows |

## Known Limitations and Future Work (TODO)

1. **Zero-staging direct RDMA only for lifecycle-controlled registered pools (e.g. GDR)**
   - *Safety boundary*: Never dynamically register arbitrary user CPU `Tensor.data_ptr()` buffers per RPC — on timeout or cancellation, the caller could mutate or free the tensor while hardware DMA is still in flight, breaking the `RegisteredBufferPool.isolate()` memory-safety invariant.
   - *Next step*: Restrict future zero-staging RDMA extents (`(data_ptr, nbytes)`) strictly to lifecycle-controlled pre-registered pools (such as persistent GPUDirect RDMA device buffers).

2. **Strided multi-threaded staging (low priority, on-demand)**
   - *Current state*: The strided send path uses single-threaded `np.copyto`. With 1 SU, slices are contiguous (non-strided); with `>= 8` SUs, 8 concurrent client copy workers already saturate host memory bandwidth in parallel.
   - *Next step*: Only if profiling shows `2–4` SU multi-GB strided `PUT` is CPU-bound, dispatch large strided slices to ATen's built-in row-parallel `torch.Tensor.copy_()` on the 2-D `as_strided` view rather than hand-writing a custom thread partitioner.
