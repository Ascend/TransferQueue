# Mooncake TransferEngine PayloadTransfer Guide

`MooncakeTEPayloadTransfer` (`transfer_queue.storage.payload_transfer.MooncakeTEPayloadTransfer`) is an optional one-sided RDMA/TCP data-plane backend for `SimpleStorage`, built directly on `mooncake.engine.TransferEngine` in `P2PHANDSHAKE` mode (no `mooncake_master` or `etcd` required).

Control operations (`CLEAR_DATA`, `DUMP_ROWS`, `LOAD_ROWS`, checkpoints, metrics) remain on SimpleStorage's existing ZMQ channel, and `StorageUnitData` / `HybridStorageUnitData` / SSD offload / `data_parser` / `merge_fn` work without changes.

## Prerequisites

Install Mooncake TransferEngine on storage and client nodes:

```bash
pip install mooncake-transfer-engine
```

For RDMA deployments, make sure:
- RDMA devices are mounted (`/dev/infiniband`, `/sys/class/infiniband`) and RoCE/IB ports are `ACTIVE` / `LINKUP`.
- `RLIMIT_MEMLOCK` allows registering the staging arenas (`ulimit -l unlimited` or container `IPC_LOCK` capability).

## Quick Start

Enable `mooncake_te` under `backend.SimpleStorage.payload_transfer`:

```yaml
backend:
  storage_backend: SimpleStorage
  SimpleStorage:
    num_data_storage_units: 8
    payload_transfer:
      backend: mooncake_te
      mooncake_te:
        protocol: auto   # "auto" | "rdma" | "tcp"
```

Or via `OmegaConf` in Python:

```python
import transfer_queue as tq
from omegaconf import OmegaConf

config = OmegaConf.create({
    "backend": {
        "storage_backend": "SimpleStorage",
        "SimpleStorage": {
            "num_data_storage_units": 8,
            "payload_transfer": {
                "backend": "mooncake_te",
                "mooncake_te": {
                    "protocol": "rdma",          # fail fast if no active HCA is found
                    "devices": "mlx5_0,mlx5_1",  # optional; strips :port suffixes like mlx5_0:1
                },
            },
        },
    }
})
tq.init(config)
```

Clients discover the backend automatically from `SimpleStorage.payload_peers` (or validate that an explicitly configured backend matches the StorageUnits).

## Configuration Reference

All options live under `backend.SimpleStorage.payload_transfer.mooncake_te`:

| Key | Default | Description |
|-----|---------|-------------|
| `protocol` | `"auto"` | `"auto"` selects RDMA when active HCAs exist and falls back to Mooncake TCP with a warning; `"rdma"` fails fast on startup if no matching active HCA is discovered or Mooncake topology reports 0 HCAs; `"tcp"` forces Mooncake TCP. |
| `local_hostname` | `null` | Optional local bind/segment host override. When unset on IPv6-only management hosts with RDMA, automatically resolves the RoCE netdev's IPv4 address for Mooncake P2P compatibility. |
| `devices` | `null` | Optional comma-separated RDMA HCA whitelist (also honors `TQ_RDMA_DEVICES`). Optional `:port` suffixes (e.g. `mlx5_0:1`) are stripped automatically. When unset, active high-speed HCAs are auto-discovered and slow management NICs (< 50% of >= 100 Gb/s fabric speed) are excluded. |
| `client_buffer_pool_bytes` | `536870912` (512 MiB) | Total pre-registered client staging pool size per client. |
| `client_buffer_slot_bytes` | `null` | By default each slot matches `server_buffer_bytes`, capped by `client_buffer_pool_bytes`. The default pool holds 16 × 32 MiB. An explicit slot size must be positive and fit both the pool and the window. |
| `server_buffer_bytes` | `33554432` (32 MiB) | Size of the registered staging window per StorageUnit. A smaller client slot splits each window into multiple transfers. |
| `inline_threshold_bytes` | `163840` (160 KiB) | Each StorageUnit payload whose encoded size is at or below this limit travels inline over the TCP signaling channel. |
| `max_isolated_windows` | `8` | Maximum replacement staging windows a StorageUnit may allocate after unconfirmed client disconnects before failing visibly. |

StorageUnit NUMA and RDMA NIC affinity (`backend.SimpleStorage.affinity.enabled`) defaults to `"auto"`: it stays disabled for ZMQ and automatically enables NUMA CPU + RDMA NIC affinity for RDMA backends.

## Architecture Overview

- **Client-driven one-sided RDMA**: Only the StorageUnit exposes a single fixed pre-registered staging window (`server_buffer_bytes`). Clients initiate all `transfer_sync_write` (`PUT`/`UPDATE`) and `transfer_sync_read` (`GET`) calls and never expose local memory addresses to peers.
- **1-in-1-out TCP signaling**: Each client serializes requests per StorageUnit over a persistent TCP connection (`PutReq` / `GetReq` -> `WindowReady` -> RDMA -> `WindowAck` -> `FinalResp`), eliminating connection multiplexing and orphan-reply routing.
- **Single-slot streaming**: Payloads larger than `inline_threshold_bytes` stream via `serial_utils` with general zero-copy streaming for row-contiguous strided CPU tensors (`field[su::N]`) and coalesced zero-copy slabs for homogeneous CPU tensor lists. Each per-SU request uses a straightforward single-slot loop while `AsyncSimpleStorageManager` overlaps CPU staging and RDMA naturally across concurrent StorageUnits; on GET, the client still sends `WindowAck` immediately after RDMA READ so the StorageUnit stages the next chunk while the client unpacks the current slice.
- **DMA memory safety**: Both client and server back their staging memory with `RegisteredBufferPool`.
  - On the **StorageUnit**, every exposed chunk carries a fresh monotonic `lease_id` bound to the active TCP connection. If a client disconnects or times out past the confirmation grace window while the window is exposed, the StorageUnit permanently isolates (`lease.isolate()`) that window (keeping it mapped and registered until exit) and allocates a fresh replacement window up to `max_isolated_windows`, so one crashing client never brings down the StorageUnit.
  - On the **Client**, pre-TE timeouts cancel queued futures cleanly without tainting the endpoint; an in-flight native TE error or cancellation isolates the active slot and enters a sticky fatal state so corrupted or live-DMA buffers are never reused.

## Multi-NIC and Accelerator Affinity

- **StorageUnits**: On Linux with `affinity.enabled: auto` (or `true`), RDMA NIC assignment scales with the number of units on each host (`local_world_size`) within the container's `cpuset`: a single unit per host gets all eligible high-speed NICs without locking to one NUMA socket; fewer units than NICs bind to one NUMA node and split that node's local NICs disjointly; once units reach or exceed the NIC count, units interleave across active `(numa_node, rdma_nic)` pairs and apply `sched_setaffinity` + `mbind(MPOL_PREFERRED)` to keep host DRAM, worker threads, staging window, and RDMA NIC on the same socket.
- **Clients**: Clients pass all matching active high-speed RDMA HCAs directly to Mooncake TransferEngine so Mooncake's native topology matrix handles NVIDIA GPUs (including Kubernetes `GPU-<uuid>`), Ascend NPUs (`hns_*`), and CPU-only hosts uniformly without mutating application CPU affinity.

## Environment Variables

- `TQ_RDMA_DEVICES`: Comma-separated fallback RDMA device whitelist when `payload_transfer.mooncake_te.devices` is unset.
- `TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT`: Default per-attempt timeout in seconds (default `200`).
- `MC_TRANSFER_TIMEOUT`: Mooncake TransferEngine native timeout in seconds (used to size the server confirmation grace window).
- `MC_FORCE_TCP` / `MC_FORCE_HCA`: Standard Mooncake transport overrides respected during protocol probing.

## Related Docs

- [SimpleStorage RDMA Hyperparameter & Tuning Guide](rdma_tuning_guide.md)
- [Streaming Payload Codec Design](payload_codec.md)
- [RegisteredBufferPool Usage Guide](registered_buffer_pool.md)
