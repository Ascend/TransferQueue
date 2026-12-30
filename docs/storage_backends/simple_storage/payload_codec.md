# Streaming Payload Codec Design

`transfer_queue.storage.payload_transfer.codec` provides the backend-agnostic streaming serializer and assembler shared by RDMA `PayloadTransfer` backends (`MooncakeTEPayloadTransfer` and `NixlPayloadTransfer`) to move `dict[str, Any]` payloads through fixed-size registered staging windows (`RegisteredBufferPool`).

It builds directly on `transfer_queue.utils.serial_utils` so SimpleStorage keeps one canonical serialization format while avoiding intermediate full-payload copies on hot CPU tensor paths.

## End-to-End Data Flow

Each transfer pairs a `PayloadPlan` on the sender with a `PayloadAssembler` on the receiver, with roles reversed between writes (`Client → SU`) and reads (`SU → Client`):

```mermaid
flowchart TB
    subgraph PUT["PUT / UPDATE (Client sends → StorageUnit receives)"]
        direction LR
        C_Plan["Client · PayloadPlan<br/>frames / strided / _IndexedRows / JaggedColumn"]
        C_Slot1["Client RDMA Slot<br/>(32 MiB default)"]
        SU_Win1["SU Staging Window<br/>(32 MiB default)"]
        SU_Asm["SU · PayloadAssembler<br/>frames / dense tensor / 16 MiB slabs → finish()"]

        C_Plan -->|"write_slice()"| C_Slot1 ==>|"RDMA WRITE"| SU_Win1 -->|"consume_slice()"| SU_Asm
    end

    subgraph GET["GET (StorageUnit sends → Client receives)"]
        direction LR
        SU_Plan["SU · PayloadPlan<br/>frames / merged list[Tensor] runs"]
        SU_Win2["SU Staging Window<br/>(32 MiB default)"]
        C_Slot2["Client RDMA Slot<br/>(32 MiB default)"]
        C_Asm["Client · PayloadAssembler(destinations=...)<br/>OutputColumn (Direct-GET) or slabs → finish_get()"]

        SU_Plan -->|"write_slice()"| SU_Win2 ==>|"RDMA READ (client-initiated)"| C_Slot2 -->|"consume_slice()"| C_Asm
    end
```

Payloads up to `inline_threshold` (`64 KiB` by default) ride inside the TCP signaling message and skip the RDMA slot/window while using the same `PayloadPlan` and `PayloadAssembler` endpoints.

### End-to-End Host Copy Count

Because RDMA operates on pre-registered staging pools (`RegisteredBufferPool`) rather than registering user tensors per RPC, **2 host copies (`source → sender slot` and `receiver slot → destination`) + 1 RDMA DMA** is the minimum for any windowed transfer. All hot tensor paths hit this 2-copy floor; only fallback layouts add a 3rd host copy:

| Operation & Path | Sender Host Copies | Network | Receiver Host Copies | Total Host Copies |
|---|---:|---|---:|---:|
| **`PUT` / `UPDATE` fast paths** (contiguous `frames`, `strided` slice, `_IndexedRows`, `JaggedColumn`) | **1** (`TensorDict` → Client Slot) | 1 RDMA `WRITE` | **1** (SU Window → SU dense tensor or `16 MiB` slab; `StorageUnitData` stores zero-copy row views) | **2** |
| **`PUT` / `UPDATE` fallback layouts** (irregular non-contiguous CPU views e.g. `x[:, ::2]`, non-jagged `NestedTensor`, GPU tensors) | **2** (eager `index_select` / `.contiguous()` / `.cpu()`, then → Client Slot) | 1 RDMA `WRITE` | **1** (SU Window → SU tensor or `16 MiB` slab) | **3** |
| **`GET` Direct-GET fast path** (scalars, uniform dense, or leading-dim ragged bound to `OutputColumn`) | **1** (`StorageUnitData` rows → SU Window) | 1 RDMA `READ` | **1** (Client Slot → preallocated `OutputColumn.buffer`, wrapped zero-copy by `finish()`) | **2** |
| **`GET` slab fallback** (`data_parser`, multi-dim ragged `(C, H_i, W_i)`, irregular/ragged `kv_link`, `(1,)` schema ambiguity, or SU schema drift) | **1** (`StorageUnitData` rows → SU Window) | 1 RDMA `READ` | **2** (Client Slot → `16 MiB` slabs, then `torch.stack` / `as_nested_tensor` repack into final `TensorDict` column) | **3** |

### Upstream Inputs to `codec.py`

`codec.py` sits underneath `payload_transfer/rdma/` (`RdmaClient` and `RdmaServer`) and does not route StorageUnits (SUs). Before calling the codec, `AsyncSimpleStorageManager` (`storage/managers/simple_storage_manager.py`) prepares three cross-module descriptors:

| Descriptor | Module | Built by | Role in `codec.py` |
|---|---|---|---|
| `JaggedColumn` | `utils/tensor_utils.py` | `managers/base.py:prepare_write_fields()` (sliced per SU via `.select()`) | **Client `PUT` / `UPDATE` sender**: zero-`unbind` view over a contiguous CPU `torch.jagged` column's `values`, `offsets`, and `shapes`. |
| `WriteBatch` → `_IndexedRows` | `payload_transfer/write_batch.py` | `AsyncSimpleStorageManager` via `RdmaPayloadTransfer.prepare_shard()` | **Client `PUT` / `UPDATE` sender**: defers gathering irregular dense CPU rows (`[0, 1, 3]`), sharing one `(batch_rows, row_bytes)` `uint8` view per column across SUs and one `int64` index tensor across fields per SU. |
| `OutputColumn` + `DirectTensorDestination` | `payload_transfer/direct_get.py` | `AsyncSimpleStorageManager.get_data()` (`_preallocate_get_fields()`) | **Client `GET` receiver**: preallocates one CPU output buffer (`OutputColumn`) per eligible field and binds each SU request's target row positions (`DirectTensorDestination`). |

## Backend Contract

RDMA backends stream field payloads through bounded staging buffers via two entry points:

- **`prepare_payload_plan(data: dict[str, Any]) -> PayloadPlan`** (sender): Classifies fields, produces a small `plan.layout` (`StreamMeta`) dict and `plan.total_bytes`, and indexes source segments. Call `plan.write_slice(dst_mv, offset, length)` per window into staging slots, and always call `plan.close()` in `finally` to drop references to source buffers.
- **`PayloadAssembler(stream_meta, expected_total_bytes=..., destinations=...)`** (receiver): Validates `stream_meta` and binds preallocated receive spans. For `GET`, each optional `DirectTensorDestination` binds an `OutputColumn` and the row positions this request writes; fields without a matching destination fall back to ordinary receive buffers. Pass each received window to `consume_slice()`, then call `finish_get(meta, wire_bytes)` for a `GET` reply or `finish()` for a `PUT` / `UPDATE` payload. Neither result aliases the staging pool.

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

### Control-Plane Metadata (`RequestHeader.params` and `PayloadReply.meta`)

RDMA backends encode `RequestHeader.params` and `PayloadReply.meta` with `serial_utils.encode_bytes()` and decode them with `serial_utils.decode_bytes()`. SimpleStorage prepares two request/reply metadata payloads as opaque `bytes` once at the storage boundary so ZMQ and RDMA both forward them unchanged:

- **Callbacks (`data_parser` and `merge_fn`)**: `AsyncSimpleStorageManager` serializes each callback once per request with `cloudpickle` before routing, sharing the same bytes across all shards in `RequestHeader.params`. Each storage unit restores the callable before invoking it.
- **Post-merge shapes (`stored_shapes`)**: On `UPDATE`, each storage unit encodes its post-merge `(dtype_name, row_shapes)` map (or `None` for non-tensor fields) as one MessagePack byte string in `PayloadReply.meta["stored_shapes"]`. The manager decodes row shapes directly into tuples via a typed `msgspec` decoder, avoiding temporary per-row lists.

## Stream Layout (`stream_meta`)

`StreamMeta` describes three contiguous sections of the payload byte stream `[0, total_bytes)`:

```python
{
    "frames": [frame0_bytes, frame1_bytes, ...],                        # serial_utils frames
    "strided": [(name, dtype, shape, nbytes), ...],                     # selected rows of dense CPU tensors
    "tensor_lists": [(name, dtype, [row_shape, ...], nbytes), ...],     # jagged or homogeneous tensor rows
}
```

The receiver reconstructs fields section by section, so a `PUT` `data_parser` should look up fields by name, and an `UPDATE` `merge_fn` should not depend on cross-field invocation order. In Python, `StreamMeta` stores `shape` and `row_shape` as tuples; when calling `PayloadAssembler` directly, pass `row_shape` items as tuples (e.g. `[(2, 3), (4, 3)]`), because inner lists fail Direct-GET shape checks and fall back to receive slabs.

`PayloadPlan.write_slice()` gathers bytes from source buffers into the staging window, while `PayloadAssembler.consume_slice()` scatters bytes from the window into receive targets. Sender and receiver may split the same stream at different window sizes. Each indexes its own segments by exclusive byte ends and shares pure arithmetic helpers `_window_bounds` (segment lookup and edge clipping) and `_row_bounds` (partial head, whole rows, and partial tail).

### 1. General Frames (`frames`)

- **Sender (`codec.prepare_payload_plan`)**: Contiguous dense tensors (not wrapped in `_IndexedRows`), scalars, NumPy arrays, strings, `NonTensorStack`, and arbitrary Python objects are grouped into `serial_dict` and encoded via `serial_utils.encode(serial_dict)`. Each encoded buffer becomes a 1-D `memoryview` segment in `PayloadPlan._sources`.
- **Receiver (`codec.PayloadAssembler`)**: Preallocates each non-empty frame as a 1-D `uint8` tensor, copies incoming windows via `serial_utils.copy_bytes_into()`, and restores all objects in `finish()` via `serial_utils.decode()`.

### 2. Selected Dense Rows (`strided`)

Streams selected rows of a dense CPU column on `PUT` / `UPDATE` without allocating an intermediate shard tensor:

- **Sender (`codec.prepare_payload_plan` → `codec._gather_rows`)**: Accepts two per-SU representations produced by `WriteBatch.select()` (`payload_transfer/write_batch.py`):
  - **Evenly spaced slice (`field[su::N]`)**: `codec._try_row_contiguous_2d_u8()` views the strided tensor zero-copy as a 2-D `(rows, row_bytes)` `uint8` matrix; `codec._gather_rows()` copies complete rows into the window with `np.copyto`.
  - **Irregular positions (`write_batch._IndexedRows`)**: `codec._gather_rows()` gathers complete rows from the shared full-batch byte matrix directly into the window via `torch.index_select(matrix, 0, selected, out=...)` (for small inline writes, `rdma/client.py:_prepare_put()` executes `write_slice()` on a copy worker off the signaling loop).
  Up to two boundary-straddling partial rows at window edges are copied as byte slices. Only the selected `(count, *tail_shape)` metadata and bytes cross the wire.
- **Receiver (`codec.PayloadAssembler`)**: Allocates a contiguous `torch.empty(shape, dtype=dtype)` and copies incoming bytes directly into its flat `uint8` view, giving the SU a dense tensor in request order.

### 3. Jagged Columns and Tensor Lists (`tensor_lists`)

Streams variable-length or per-row CPU tensor columns without `torch.cat` or per-row pickle headers:

- **Sender (`codec.prepare_payload_plan`)**: Accepts two inputs and produces the same `tensor_lists` wire layout (including empty rows, in request order):
  - **`tensor_utils.JaggedColumn` (client `PUT` / `UPDATE`)**: Calls `JaggedColumn.byte_ranges()` to merge adjacent selected rows into `(byte_offset, byte_length)` segments over the shared `values` buffer, skipping unused holes via explicit `lengths`. `PayloadPlan.close()` drops its references without affecting sibling SU shards or retries.
  - **`list[torch.Tensor]` (unbound fallback nested layouts, or SU `GET` replies from `simple_storage.StorageUnitData`)**: Checked by `codec._try_homogeneous_cpu_tensor_list()`, then coalesced across adjacent shared-storage runs via `serial_utils.merge_adjacent_cpu_tensors()`.
- **Receiver (`codec.PayloadAssembler`)**: Selects per field between Direct-GET unpacking and bounded slabs:
  - **Direct-GET fast path (`destinations` has a matching `direct_get.DirectTensorDestination` on client `GET`)**:
    `codec._bind_destination_rows()` validates `dtype`, per-row `shapes`, and total byte count against the preallocated `direct_get.OutputColumn`:
    - *Contiguous row range* → binds a 1-D byte slice of `OutputColumn.buffer`.
    - *Fixed positive stride on uniform rows* → binds a 2-D strided byte matrix unpacked by `codec._scatter_rows()`.
    - *Shuffled positions or multi-SU ragged rows* → builds a `codec._ScatterSpan` over `OutputColumn.byte_rows()` (split once under a per-column lock) and scatters each window lock-free via `torch.split_with_sizes_copy`.
    Completed field names are reported in `PayloadReply.direct_fields`, and `AsyncSimpleStorageManager.get_data()` calls `OutputColumn.finish()` on the caller thread to wrap `OutputColumn.buffer` as a `Tensor` / `NestedTensor` (and broadcast aligned `kv_link` groups). If any SU cannot bind a field, only that field falls back to slabs and is repacked with already written `OutputColumn` rows.
  - **Bounded-slab path (`codec._build_tensor_list_slabs`, used when no `DirectTensorDestination` binds)**:
    Allocates contiguous `torch.empty` buffers capped at `_TENSOR_LIST_SLAB_BYTES` (`16 MiB`; an oversized single row gets its own slab), then `finish()` slices each slab into zero-copy row views via `serial_utils.split_tensor_list()`. Copy impact depends on who the receiver is:
    - *SU receiving `PUT` / `UPDATE` (normal path, 0 extra copies)*: `StorageUnitData` stores a `dict[global_index, Tensor]` of per-row tensors rather than a batched `TensorDict`, so the zero-copy views over `16 MiB` slabs are stored directly as the final SU state (capping slabs at `16 MiB` amortizes allocation/copy overhead while preventing one surviving row from pinning a multi-hundred-MB column).
    - *Client receiving `GET` (fallback path, +1 extra copy)*: Entered when Direct-GET preallocation is skipped (`data_parser` present, multi-dim ragged shapes such as `(C, H_i, W_i)`, irregular or ragged `kv_link` groups, or ambiguous `(1,)` scalar schemas) or when `_bind_destination_rows()` rejects a reply due to SU schema drift. Here `16 MiB` slabs are temporary: `AsyncSimpleStorageManager.get_data()` subsequently runs `torch.stack` / `as_nested_tensor` to copy the row views into a single batched `TensorDict` column.

## Copy Strategy and Constants

| Constant | Value | Rationale |
|----------|-------|-----------|
| `serial_utils.TORCH_COPY_MIN_BYTES` | `2 MiB` | For contiguous copies (`serial_utils.copy_bytes_into`) and whole rows in a strided receive span, writable buffers use multi-threaded `torch.copy_` at or above `2 MiB` when `allow_torch=True`. Below `64 KiB`, `copy_bytes_into` uses direct `memoryview` slice assignment; between `64 KiB` and `2 MiB`, on read-only sources, or inside uncapped Python thread pools (`allow_torch=False`), copies use GIL-releasing `np.copyto`. Multi-row `_ScatterSpan` always uses `torch.split_with_sizes_copy` (staging read-only inline slices into a temporary `bytearray`). |
| `_TENSOR_LIST_SLAB_BYTES` | `16 MiB` | Upper bound per contiguous receive slab for `tensor_lists`, balancing allocation/copy batching against memory pinned by partial-row retention. |

## Layering: `serial_utils` vs `ZmqPayloadTransfer` vs RDMA `codec.py`

Responsibilities divide across three layers so each transport matches its underlying I/O model without duplicating serialization logic:

```mermaid
flowchart TB
    SU["transfer_queue.utils.serial_utils<br/>Canonical msgpack + zero-copy buffer codec<br/>Shared by ZMQ, RDMA PayloadTransfer, and KV clients"]
    ZMQ["ZmqPayloadTransfer (multipart frames)<br/>send_multipart / recv_multipart(copy=False)<br/>Scatter-gather handled by libzmq"]
    CODEC["payload_transfer/codec.py (bounded-window streaming)<br/>PayloadPlan + PayloadAssembler<br/>Shared by MooncakeTE and NixlPayloadTransfer"]

    SU --> ZMQ
    SU --> CODEC
```

| Capability | Lives in `serial_utils`? | `ZmqPayloadTransfer` | RDMA `codec.py` |
|---|---|---|---|
| General `dict` / object / `BatchMeta` / `Tensor` msgpack framing & `encode_bytes`/`decode_bytes` | **Yes** | `ZMQMessage.serialize/deserialize` | `frames` section + control-plane `params` / `meta` |
| `JaggedColumn` & `list[Tensor]` handling (`merge_adjacent_cpu_tensors`, `PackedTensorList`, `split_tensor_list`) | **Yes** | **Write**: slices per-row `memoryview` frames directly from `JaggedColumn.values` so SU rows keep independent storages for partial `clear` and pickle checkpoints. **Read**: packs single-run or `<= 8 MiB` runs via `PackedTensorList` | **Write**: merges adjacent `JaggedColumn` byte ranges and `list[Tensor]` runs. **Read**: unpacks directly into `OutputColumn` or `16 MiB` bounded slabs |
| Adaptive host copy (`copy_bytes_into`, `TORCH_COPY_MIN_BYTES`) | **Yes** (shared with `pack_into` / `batch_encode_into`) | **No**: `libzmq` reads `copy=False` frames in C++ | **Yes**: hot path in `write_slice` / `consume_slice` |
| Strided (`field[su::N]`) & deferred indexed (`_IndexedRows`) dense row streaming | **No** (`WriteBatch` / `codec.py`) | **No**: `zmq.Frame` requires contiguous buffers; irregular shards run eager `index_select` to avoid thousands of per-row frames | **Yes**: fuses strided copies and `index_select(..., out=window)` directly into staging windows |
| Flat virtual byte stream (`PayloadPlan` / `PayloadAssembler`) | **No** | **No**: ZMQ performs multipart scatter-gather natively | **Yes**: streams arbitrary payloads across fixed-size `RegisteredBufferPool` windows |

## Known Limitations and Future Work

1. **Zero-staging direct RDMA only for lifecycle-controlled registered pools (e.g. GDR)**
   - *Safety boundary*: Never dynamically register arbitrary user CPU `Tensor.data_ptr()` buffers per RPC — on timeout or cancellation, the caller could mutate or free the tensor while hardware DMA is still in flight, breaking the `RegisteredBufferPool.isolate()` memory-safety invariant.
   - *Next step*: Restrict future zero-staging RDMA extents (`(data_ptr, nbytes)`) strictly to lifecycle-controlled pre-registered pools (such as persistent GPUDirect RDMA device buffers).

2. **Strided multi-threaded staging (low priority, on-demand)**
   - *Current state*: The strided send path uses single-threaded `np.copyto`. With 1 SU, slices are contiguous (non-strided); with `>= 8` SUs, 8 concurrent client copy workers already saturate host memory bandwidth in parallel.
   - *Next step*: Only if profiling shows `2–4` SU multi-GB strided `PUT` is CPU-bound, dispatch large strided slices to ATen's built-in row-parallel `torch.Tensor.copy_()` on the 2-D `as_strided` view rather than hand-writing a custom thread partitioner.
