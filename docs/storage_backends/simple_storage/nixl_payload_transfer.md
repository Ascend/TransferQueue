# NIXL / UCX PayloadTransfer Guide

`NixlPayloadTransfer` (`transfer_queue.storage.payload_transfer.NixlPayloadTransfer`) is an optional one-sided RDMA/UCX data-plane backend for `SimpleStorage`, built directly on NIXL (`nixl._api.nixl_agent`) with the UCX plugin by default.

Control operations (`CLEAR_DATA`, `DUMP_ROWS`, `LOAD_ROWS`, checkpoints, metrics) remain on SimpleStorage's existing ZMQ channel, and `StorageUnitData` / `HybridStorageUnitData` / SSD offload / `data_parser` / `merge_fn` / `kv_link` work without changes.

## Prerequisites

Install TransferQueue with the optional `nixl` extra (or install `nixl` directly, verified with `nixl >= 1.5.0`) on storage and client nodes:

```bash
pip install "TransferQueue[nixl]"
# or: pip install nixl
```

For RDMA deployments, make sure:
- RDMA devices are mounted (`/dev/infiniband`, `/sys/class/infiniband`) and RoCE/IB ports are `ACTIVE` / `LINKUP`.
- `RLIMIT_MEMLOCK` allows registering the staging arenas (`ulimit -l unlimited` or container `IPC_LOCK` capability).

## Quick Start

Enable `nixl` under `backend.SimpleStorage.payload_transfer`:

```yaml
backend:
  storage_backend: SimpleStorage
  SimpleStorage:
    num_data_storage_units: 8
    payload_transfer:
      backend: nixl
      nixl:
        backends:
          - UCX
        devices: null # optional HCA whitelist, e.g. "mlx5_0,mlx5_1"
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
                "backend": "nixl",
                "nixl": {
                    "backends": ["UCX"],
                    "devices": "mlx5_0,mlx5_1",  # optional; auto-appends active IB port for UCX_NET_DEVICES
                },
            },
        },
    }
})
tq.init(config)
```

Clients discover the backend automatically from `SimpleStorage.payload_peers` and validate that their configured NIXL plugin list overlaps with each StorageUnit.

## Configuration Reference

All options live under `backend.SimpleStorage.payload_transfer.nixl`:

| Key | Default | Description |
|-----|---------|-------------|
| `backends` | `["UCX"]` | NIXL backend plugin names passed to `nixl_agent_config(backends=...)` and memory/transfer calls. |
| `local_hostname` | `null` | Optional local TCP signaling bind host override (`null` uses the StorageUnit's ZMQ host or `get_node_ip_address()`). |
| `devices` | `null` | Optional comma-separated RDMA HCA whitelist (also honors `TQ_RDMA_DEVICES`). Formatted as `<dev>:<active_port>` and scoped into `UCX_NET_DEVICES` during `nixl_agent` construction when `UCX` is enabled. |
| `client_buffer_pool_bytes` | `536870912` (512 MiB) | Total pre-registered staging buffer pool size per client. |
| `client_buffer_bytes` | `null` | Per-request transfer buffer size carved from the client pool. When `null`, matches `server_buffer_bytes` capped by `client_buffer_pool_bytes` (default: `16 × 32 MiB`). An explicit value must be positive and fit within both `client_buffer_pool_bytes` and `server_buffer_bytes`. |
| `server_buffer_bytes` | `33554432` (32 MiB) | Size of the single pre-registered staging buffer per StorageUnit. A smaller `client_buffer_bytes` splits each server staging buffer into multiple transfers. |
| `inline_threshold_bytes` | `163840` (160 KiB) | Each StorageUnit payload whose encoded size is at or below this limit travels inline over the TCP signaling channel in 1 RTT. |

StorageUnit NUMA and RDMA NIC affinity (`backend.SimpleStorage.affinity.enabled`) defaults to `"auto"`: when active RDMA HCAs are discovered, StorageUnits automatically bind to NUMA CPUs and disjoint RDMA NICs mapped to `UCX_NET_DEVICES`.

## Architecture Overview

- **Client-driven one-sided NIXL transfers**: Only each StorageUnit exposes a single fixed pre-registered staging buffer (`server_buffer_bytes`). Clients initiate all one-sided `WRITE` (`PUT`/`UPDATE`) and `READ` (`GET`) transfers and never expose local memory addresses or register remote clients on the StorageUnit, so crashing or respawning clients leak zero per-peer state on StorageUnits.
- **Shared 1-in-1-out TCP signaling + lazy metadata exchange**: Reuses SimpleStorage's shared `signaling` channel (`PutReq` / `GetReq` -> `WindowReady` -> NIXL `WRITE`/`READ` -> `WindowAck` -> `FinalResp`). Each StorageUnit attaches `agent.get_agent_metadata()` to `WindowReady.remote_meta` once per TCP connection and automatically refreshes it whenever an isolated staging window is replaced—requiring no extra ZMQ bootstrap RPC or NIXL `notif` framing.
- **Streaming & Direct-GET without intermediate receive slabs**: Payloads larger than `inline_threshold_bytes` stream via `codec` (`PayloadPlan` / `PayloadAssembler`) and `NixlPayloadTransfer` sets `supports_direct_get = True`, unpacking eligible `GET` tensors directly from the registered staging buffer into caller-preallocated `TensorDict` columns without intermediate receive slabs or a second repack copy.
- **DMA memory safety**: Both client and server back their staging memory with `RegisteredBufferPool`.
  - On the **StorageUnit**, if confirmation is lost after exposing the staging window (client disconnect or grace timeout), the StorageUnit permanently isolates (`lease.isolate()`) that buffer and allocates a fresh replacement window up to the internal cap (`SERVER_MAX_ISOLATED_BUFFERS = 8`), refreshing `WindowReady.remote_meta` so existing and new clients reload cleanly via `remove_remote_agent` + `add_remote_agent`.
  - On the **Client**, pre-transfer timeouts cancel queued futures cleanly without tainting the endpoint; an in-flight `"PROC"` timeout, `"ERR"` state, or cancellation isolates the active buffer (leaving live handles unreleased) and enters a sticky fatal state so live-DMA memory is never reused.

## Environment Variables

- `TQ_RDMA_DEVICES`: Comma-separated fallback RDMA device whitelist when `payload_transfer.nixl.devices` is unset.
- `TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT`: Default per-attempt timeout in seconds (default `200`).
- `UCX_TLS` / `UCX_NET_DEVICES` / `UCX_IB_GID_INDEX` / `UCX_IB_ROCE_REACHABILITY_MODE`: Standard UCX transport settings honored by the NIXL UCX backend. When `devices` or StorageUnit NUMA affinity selects IB/RoCE HCAs, `UCX_NET_DEVICES` is temporarily scoped around `nixl_agent()` creation and restored afterward; if `UCX_IB_ROCE_REACHABILITY_MODE` is unset on RDMA hosts, it is similarly scoped to `all` so multi-rail RoCE fabrics with per-NIC policy routing tables work out of the box (explicit user values such as `route` or `local_subnet` are always preserved).

## Related Docs

- [Mooncake TransferEngine PayloadTransfer Guide](mooncake_te_payload_transfer.md)
- [SimpleStorage RDMA Hyperparameter & Tuning Guide](rdma_tuning_guide.md)
- [Streaming Payload Codec Design](payload_codec.md)
- [RegisteredBufferPool Usage Guide](registered_buffer_pool.md)
