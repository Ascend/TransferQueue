# SimpleStorage RDMA Hyperparameter & Tuning Guide

This guide documents all tuning parameters for SimpleStorage RDMA `PayloadTransfer` deployments—covering **backend-agnostic RDMA/SimpleStorage parameters**, **Mooncake TransferEngine (`mooncake_te`)**, and **NIXL/UCX (`nixl`)**—along with empirical tuning conclusions from a 2-node 8×400G RoCE cluster.

---

## 1. Parameter Reference

### 1.1 Generic SimpleStorage & RDMA Parameters

These parameters apply across SimpleStorage RDMA `PayloadTransfer` backends (`mooncake_te` and `nixl`).

| Parameter / Constant | Location | Default | Purpose & Impact |
|---|---|---|---|
| `num_data_storage_units` | `backend.SimpleStorage` | `2` | Total StorageUnits across the cluster (typically start with `2–4` per node to cover NUMA sockets and aggregate cluster bandwidth). Too few under-utilizes multi-node/NUMA bandwidth; too many (e.g. 8/node on 64 nodes = 512 SUs) over-shards batches into tiny per-SU payloads and increases RPC/QP fan-out and pinned window memory. |
| `affinity.enabled` | `backend.SimpleStorage` | `auto` | Linux StorageUnit NUMA CPU & RDMA NIC affinity. `auto` enables affinity for RDMA backends only (disabled for ZMQ); `true` forces affinity; `false` disables it. Multi-NIC scaling adapts to SUs per host: 1 SU/host uses all active high-speed NICs; `2–4` SUs/host split each NUMA socket's local NICs disjointly. |
| `TQ_RDMA_DEVICES` | Environment | *(unset)* | Infrastructure-level fallback RDMA HCA whitelist (like `NCCL_IB_HCA`, strips `:port` suffixes such as `mlx5_0:1`), used only when backend YAML `devices` is `null`. Useful for K8s/Ray/Slurm job specs to restrict HCAs per cluster without editing experiment YAMLs. When both are unset, active high-speed HCAs are auto-discovered (`>= 100 Gb/s` fabric filters out `< 50%` slow management NICs). |
| `TQ_NUM_THREADS` | Environment | `4` on StorageUnits, `8` on clients | PyTorch intra-op thread limit. Each StorageUnit worker also respects its CPU affinity. RDMA client copy workers use at most two threads each. |
| `TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT` | Environment | `200` (s) | Default per-attempt payload RPC timeout. |
| `TQ_SIMPLE_STORAGE_MAX_ATTEMPTS` | Environment | `3` | Maximum retry attempts on transient transport errors in `AsyncSimpleStorageManager`. |
| `_TORCH_COPY_MIN_BYTES` | `payload_transfer/codec.py` | `2 MiB` | Threshold for switching from `np.copyto` to `torch.copy_` on writable contiguous and strided copies. Multi-view scatter uses a separate [copy strategy](payload_codec.md#copy-strategy-and-constants). |
| `_TENSOR_LIST_SLAB_BYTES` | `payload_transfer/codec.py` | `16 MiB` | Slab size for homogeneous CPU tensor lists. On PUT, the cap limits how much memory a surviving row can retain after a partial clear. On GET, fields written directly to the output bypass these slabs. A single oversized row gets its own allocation. |
| `_SLOT_ALIGN` / `_THP_ALIGN` | `payload_transfer/buffer_pool.py` | `4 KiB` / `2 MiB` | Slots align to 4 KiB and arenas of at least 2 MiB align to 2 MiB. On Linux the [private arena](registered_buffer_pool.md) requests `MADV_HUGEPAGE` and `MADV_DONTFORK`. |

### 1.2 Mooncake TransferEngine (`mooncake_te`) Specific Parameters

#### User-Facing YAML Options (`backend.SimpleStorage.payload_transfer.mooncake_te.*`)

| Key | Default | Purpose & Impact |
|---|---|---|
| `protocol` | `auto` | `auto` selects RDMA when active HCAs exist and warns + falls back to Mooncake TCP; `rdma` fails fast if no matching active HCA exists or `MC_FORCE_TCP` is set; `tcp` forces Mooncake TCP (via temporary `MC_FORCE_TCP=1`). Client and StorageUnits validate protocol consistency at initialization. |
| `local_hostname` | `null` | Optional local bind/segment host override. When unset on IPv6-only management hosts with RDMA, auto-resolves an active RoCE netdev IPv4 address for `P2PHANDSHAKE` compatibility. |
| `devices` | `null` | Comma-separated RDMA HCA whitelist (**takes priority over `TQ_RDMA_DEVICES`**). Strips `:port` suffixes and filters out `DOWN` ports consistently on both client and server. |
| `client_buffer_pool_bytes` | `536870912` (512 MiB) | Total pre-registered staging buffer pool **per client** (multiplies by co-located ranks per node). **High impact on large-batch throughput and concurrency.** |
| `client_buffer_bytes` | `null` | Optional per-request buffer size carved from the client pool (`0 < client_buffer_bytes <= min(client_buffer_pool_bytes, server_buffer_bytes)`). When `null`, matches `server_buffer_bytes` capped by `client_buffer_pool_bytes` (default: `16 × 32 MiB`). |
| `server_buffer_bytes` | `33554432` (32 MiB) | Size of the single pre-registered staging buffer per StorageUnit (also sets the max bytes exposed per RDMA round). A smaller `client_buffer_bytes` splits each server buffer into multiple transfers. |
| `inline_threshold_bytes` | `163840` (160 KiB) | Encoded per-SU payloads `<=` this limit travel inline over persistent TCP signaling in 1 RTT without RDMA staging. **High impact on small-payload latency.** |

#### Mooncake Environment Variables & Internal Constants

| Parameter / Constant | Location | Default | Purpose & Notes |
|---|---|---|---|
| `MC_TRANSFER_TIMEOUT` | Environment | `30` (s, Mooncake C++) | Native Mooncake TE timeout. Server automatically sets `confirm_grace_timeout_s = MC_TRANSFER_TIMEOUT + 5s`. |
| `MC_RDMA_NOTIFY_ENABLED` | Environment | `0` *(set by TQ)* | Disables Mooncake's unused RDMA notification channel (otherwise enabled by default in Mooncake 0.3.14+, pinning `32 MiB` per `RdmaEndPoint` and running a background polling thread). Set `MC_RDMA_NOTIFY_ENABLED=1` explicitly before init if another component in the same process uses Mooncake RDMA notifications. |
| `MC_FORCE_TCP` / `MC_FORCE_HCA` | Environment | *(unset)* | Standard Mooncake transport overrides (`MC_FORCE_TCP` unconditionally takes precedence over `MC_FORCE_HCA` and HCA discovery). |
| `SERVER_MAX_ISOLATED_BUFFERS` | `rdma/server.py` | `8` | Safety cap on replacement staging buffers a StorageUnit may allocate after unconfirmed client disconnects/timeouts before entering sticky fatal state. |
| `_COPY_EXECUTOR_WORKERS` | `rdma/client.py` | `8` | Client thread pool size for host staging copies. |
| `_CLIENT_COPY_TORCH_THREADS` | `rdma/client.py` | `2` | Per-worker PyTorch OpenMP thread cap on client `_copy_executor` (`min(2, TQ_NUM_THREADS, CPU_COUNT)`). Prevents `8 × 8 = 64` OpenMP thread oversubscription per client while preserving multi-MB `torch.copy_` throughput on GET. |
| `_rdma_executor` workers | `rdma/client.py` | `max(4, pool.num_slots)` | Thread pool for blocking native RDMA calls; automatically sized to active buffer concurrency. |

### 1.3 NIXL / UCX (`nixl`) Specific Options

Install the optional extra (`nixl >= 1.5.0`) on storage and client nodes:

```bash
pip install "TransferQueue[nixl]"
```

Enable under `backend.SimpleStorage.payload_transfer`:

```yaml
backend:
  storage_backend: SimpleStorage
  SimpleStorage:
    payload_transfer:
      backend: nixl
      nixl:
        backends: [UCX]
        devices: null # optional HCA whitelist, e.g. "mlx5_0,mlx5_1"
```

`nixl` shares the same staging/inline options (`local_hostname`, `client_buffer_pool_bytes`, `client_buffer_bytes`, `server_buffer_bytes`, `inline_threshold_bytes`) and NUMA/NIC `affinity` rules as `mooncake_te`, with two UCX-specific behaviors:

- **`devices` -> `UCX_NET_DEVICES`**: Configured or affinity-selected IB/RoCE HCAs automatically resolve their first `ACTIVE` + `LINKUP` port (`<hca>:<port>`) while preserving non-IB netdevs (`lo`, `eth0`, `all`) and explicit `:port` overrides; the env var is scoped around `nixl_agent()` creation and restored afterward.
- **Multi-rail RoCE (`UCX_IB_ROCE_REACHABILITY_MODE`)**: When IB/RoCE HCAs are active and `UCX_IB_ROCE_REACHABILITY_MODE` is unset, TQ temporarily scopes it to `all` during `nixl_agent()` creation so multi-NIC policy-routed RoCE fabrics work out of the box (explicit user overrides such as `route` or `local_subnet` are always preserved).

### 1.4 Host OS Prerequisites

- **Locked memory limit (`RLIMIT_MEMLOCK`)**: Configure `ulimit -l unlimited` (or grant container `IPC_LOCK`) so RDMA memory registration succeeds for client (`512 MiB`/client) and StorageUnit (`32 MiB`/SU) staging pools.
- **Transparent Huge Pages (`/sys/kernel/mm/transparent_hugepage/enabled = madvise`, avoid `never`)**: Both `RegisteredBufferPool` (`>= 2 MiB` arenas, reducing NIC MTT entries) and Direct-GET's large CPU tensor allocations issue explicit `MADV_HUGEPAGE` hints. Leaving the kernel on `never` silently ignores these hints—single-GET data-ready latency is only modestly affected (~5%), but freeing multi-tens-of-GiB CPU batches falls back to millions of 4 KiB page teardowns, adding seconds of kernel CPU time and NUMA fragmentation jitter. Prefer `madvise` over `always` so huge pages apply only to buffers that opt in.

---

## 2. Empirical Tuning Conclusions (2-Node 8×400G RoCE)

All measurements below used two dual-socket L20 nodes connected via 8×400G RoCE. All 16 SUs were pinned to local NUMA nodes and NICs on node A, with clients on node B. The comparisons ran back-to-back in the same cluster or alternated within one client process to limit variation from client CPU and NIC placement.

### 2.1 Staging Pool & Client/Server Buffer Size (`client_buffer_pool_bytes`, `client_buffer_bytes`, `server_buffer_bytes`)

**Takeaways**:
- **Default `32 MiB` SU buffer + `512 MiB` client pool (`16 × 32 MiB`)** aligns client buffers 1:1 with SU buffers, halves SU pinned memory (`512 MiB` vs `1 GiB` across 16 SUs), and matches `64 MiB` server buffers in steady-state throughput.
- **Avoid starving single-client concurrency (`num_buffers < active SUs`)**: Each active per-SU RDMA request borrows one client buffer for its duration. If you raise `server_buffer_bytes` to `64 MiB` on a 16-SU cluster, either raise `client_buffer_pool_bytes` to `1 GiB` (`16 × 64 MiB`) or set `client_buffer_bytes: 33554432` (`16 × 32 MiB`)—unless many co-located clients already saturate all SUs together.

#### How `client_buffer_bytes` Resolves

With `client_buffer_bytes: null`, effective client buffer size is `min(server_buffer_bytes, client_buffer_pool_bytes)`:

| `client_buffer_pool_bytes` | `server_buffer_bytes` | `client_buffer_bytes` | Effective Client Buffers |
|---:|---:|---:|---:|
| `512 MiB` *(default)* | `32 MiB` *(default)* | `null` | `16 × 32 MiB` |
| `128 MiB` | `32 MiB` | `null` | `4 × 32 MiB` |
| `512 MiB` | `64 MiB` | `null` | `8 × 64 MiB` |
| `512 MiB` | `64 MiB` | `32 MiB` | `16 × 32 MiB` |
| `8 MiB` | `32 MiB` | `null` | `1 × 8 MiB` |

#### SU Buffer Size (`64 MiB` vs `32 MiB`, Fixed `16 × 32 MiB` Client Pool)

Measured by alternating `64 MiB` and `32 MiB` SU staging buffers inside the same client process (ABBA/BAAB, 8 steady-state rounds per setting, 16 SUs):

| Workload | Buffer Confirmations / SU (`64 → 32 MiB`) | TE Calls / SU | PUT Median (`64 → 32 MiB`) | GET Median (`64 → 32 MiB`) |
|---|---:|---:|---:|---:|
| **Simple Medium** (7.50 GB) | `8 → 15` | `15` (unchanged) | `320.9 → 322.5 ms` (+0.5%) | `4,314 → 4,322 ms` (+0.2%) |
| **Simple Large** (54.93 GB) | `55 → 110` | `110` (unchanged) | `2,328 → 2,412 ms`\* (+3.6%) | `14,263 → 14,173 ms` (-0.6%) |

*\*During alternating PUT/GET, the 16-way RDMA request phase itself was slightly faster at `32 MiB` (`1,914 → 1,878 ms`, -1.9%), with the extra variance occurring before the first request was dispatched; consecutive PUT verification without interleaved GET cleanup measured `290.6 → 283.9 ms` (-2.3%) on Medium and `1,851 → 1,845 ms` (-0.4%) on Large.*

#### Client Buffer Concurrency vs Buffer Size (`server_buffer_bytes = 64 MiB`, 16 SUs, Iters 2–5 Median)

| Client Pool (`Count × Buffer Size`) | 1-Client Medium PUT / GET | 1-Client Large PUT / GET | 4-Client Large PUT / GET (agg) |
|---|---:|---:|---:|
| **`512 MiB = 16 × 32 MiB`** (`client_buffer_bytes=32 MiB`) | **270.5 ms (27.72 GB/s)** / 4,497 ms | 2,101 ms (26.15 GB/s)\* / **13,832 ms (3.98 GB/s)** | 7,105 ms (30.93 GB/s) / 20,006 ms (10.98 GB/s) |
| `512 MiB = 8 × 64 MiB` (`client_buffer_bytes=64 MiB`) | 358.2 ms (**20.94 GB/s, -24.5%**) / **4,019 ms** | 2,604 ms (**21.09 GB/s, -19.3%**) / 15,035 ms (GET transport +30%) | 6,990 ms (31.47 GB/s) / **18,905 ms (11.62 GB/s, +5.8%)** |
| **`1 GiB = 16 × 64 MiB`** | 282.5 ms (26.55 GB/s) / 4,706 ms | **1,784 ms (30.80 GB/s, +17.8%)** / 14,695 ms | **6,945 ms (31.64 GB/s)** / 21,109 ms (10.41 GB/s) |

*\*In a separate back-to-back run on the same cluster, `16 × 32 MiB` reached `1,510 ms (36.39 GB/s)` on Large PUT due to cross-process NIC/NUMA placement differences. Within the same run, halving concurrent buffers from 16 to 8 (`8 × 64 MiB`) forces a single client into two sequential waves across 16 SUs, whereas 4 clients (`4 × 8 = 32 >= 16` buffers) keep all 16 SUs busy.*

### 2.2 Client Copy Threads (`_CLIENT_COPY_TORCH_THREADS`) & Copy Threshold (`_TORCH_COPY_MIN_BYTES`)

**Takeaways**:
- **Keep `_CLIENT_COPY_TORCH_THREADS = 2` on the client.** The sweep below used `TQ_NUM_THREADS=8` on the SUs. Capping each of the 8 client copy workers to `2` PyTorch OpenMP threads cuts per-host OpenMP threads **4×** (`512 → 128` across 8 ranks) while matching or beating `8 × 8` on end-to-end GET. Dropping to `1` thread starves client GET transport (`+38%–43%` slower GET transport).
- **Start with four PyTorch threads per SU worker.** Smaller thread teams reduce synchronization overhead during repeated per-row merges. For large contiguous copies on dedicated cores, compare with `TQ_NUM_THREADS=8` on the SUs.
- **Keep shared `_TORCH_COPY_MIN_BYTES = 2 MiB`**: Both SU PUT unpacking and Client GET unpacking rely on multi-threaded `torch.copy_` for multi-MB chunks.

Copy-path instrumentation on regular-tensor `Simple` workloads explains why Client and SU behave asymmetrically:
- **Client PUT**: `100%` of copies take `_copy_strided_into` (`np.copyto` on `field[su::16]`), running **0 `torch.copy_` calls** on the client.
- **SU PUT & Client GET**: `100%` of multi-MB unpack copies execute **`torch.copy_`** (`_copy_into_tensor_u8`).

#### Same-Cluster Back-to-Back Sweep (`512 MiB = 16 × 32 MiB`, SU = 8 Threads, Iters 2–5 Median)

| Client Copy Config (`workers × torch_threads`) | 1-Client Medium GET (E2E / GET transport) | 1-Client Large GET (E2E / GET transport) | 4-Client Large GET (E2E / GET transport iters 3–5) | OpenMP Threads / 8 Ranks |
|---|---:|---:|---:|---:|
| `8 × 8` (oversubscribed) | 4,595 ms / 430–570 ms | 16,473 ms / **1.84–2.10 s** | 20,619 ms / **6.67–7.03 s** | `512` |
| **`8 × 2` *(default)*** | **4,218–4,497 ms** / 410–450 ms | **13,832–14,404 ms** / 1.77–2.41 s | **20,006–21,559 ms** / 7.74–8.24 s | **`128` (4× lower)** |
| `8 × 1` | 4,633 ms / 490–570 ms | 16,825 ms / **2.68–2.92 s (+42%)** | 22,289 ms / **9.42–10.16 s (+40%)** | `64` |

*(4-Client Large PUT stayed tight at `30.55–33.11 GB/s` across all three settings.)*

#### `_TORCH_COPY_MIN_BYTES` Ablations

- **Disabling `torch.copy_` globally** (pure `np.copyto` on both SU and Client) collapses PUT by **-37% to -42%** across every workload because each SU has only 1 serial worker and relies on multi-threaded `torch.copy_` to unpack multi-MB chunks.
- **Disabling `torch.copy_` on Client only** (keeping SU at `2 MiB`) degrades client GET transport by **+46% to +60%**.
- **Lowering SU `_TORCH_COPY_MIN_BYTES` to `256 KiB` or `512 KiB`** regresses GET by **+7% to +24%** on `512 KiB–1.5 MiB` chunks due to OpenMP dispatch overhead.

### 2.3 Small-Payload Inline Threshold (`inline_threshold_bytes`)

**Takeaways**:
- **Default `160 KiB` (`163,840 B` per encoded SU payload)** keeps exact `128 KiB` raw PUT tensors (which add ~41 B of codec framing, reaching `131,113 B`) and `<= 160 KiB` GET responses on the 1-RTT TCP inline path, cutting P95 latency by **24%–61%**.
- Measure both directions on your target deployment before raising the threshold further: GET crosses over sooner than PUT (`~192–256 KiB` depending on concurrency and placement).

#### Forced Inline vs Forced RDMA Path Isolation (1 Client, 16 SUs, 50 Steady-State Iters)

| Raw Bytes / SU | Encoded Wire (PUT / GET) | Forced Inline p50 (PUT / GET) | Forced RDMA p50 (PUT / GET) | Δ Inline vs RDMA (PUT / GET) |
|---:|---:|---:|---:|---:|
| **64 KiB** | `65,577 B` / `65,536 B` | **4.19 ms** / **4.66 ms** | 6.44 ms / 6.67 ms | **-34.9% / -30.2%** (Inline wins) |
| **128 KiB** | `131,113 B` / `131,072 B` | **4.57 ms** / **5.29 ms** | 6.48 ms / 6.71 ms | **-29.5% / -21.2%** (Inline wins) |
| **256 KiB** | `262,187 B` / `262,144 B` | **5.38 ms** / 7.62 ms | 6.53 ms / **6.91 ms** | -17.6% / **+10.3%** (RDMA wins GET) |
| **512 KiB** | `524,331 B` / `524,288 B` | 7.17 ms / 11.05 ms | **6.55 ms** / **6.94 ms** | **+9.6% / +59.2%** (RDMA wins both) |

#### Actual Threshold Switch: `128 KiB → 160 KiB` (100 Measured Rounds, Slowest Client per Sync Round)

Cases that switched from RDMA to Inline under the actual threshold change (4 independent blocks, all 4/4 blocks consistent):

| Clients | Raw Payload / SU | P50 (`128 → 160 KiB`) | P95 (`128 → 160 KiB`) | P95 Improvement |
|---:|---|---:|---:|---:|
| `1` | `128 KiB` PUT (`131,113 B` wire) | `6.86 → 4.27 ms` | `7.33 → 4.49 ms` | **-38.7%** |
| `1` | `160 KiB` GET (`163,840 B` wire) | `7.92 → 6.10 ms` | `8.66 → 6.55 ms` | **-24.4%** |
| `4` | `128 KiB` PUT (`131,113 B` wire) | `11.47 → 4.54 ms` | `13.38 → 5.23 ms` | **-60.9%** |
| `4` | `160 KiB` GET (`163,840 B` wire) | `13.38 → 6.51 ms` | `16.90 → 8.46 ms` | **-49.9%** |

*(In this second testbed run, forced inline remained faster through `224 KiB` for both 1 and 4 clients; `160 KiB` is chosen as a conservative default well below the GET crossover observed at `256 KiB`.)*

### 2.4 Receive Slab Cap (`_TENSOR_LIST_SLAB_BYTES`) & Direct-Into-Final-Field GET Assembly

- **`_TENSOR_LIST_SLAB_BYTES` (`16 MiB`)**: Comparing `8 MiB` vs `16 MiB` showed identical throughput (`Complex Medium`: `12.64 vs 12.65 Gb/s`; `Complex Large`: `18.92 vs 18.56 Gb/s`). Keeping `16 MiB` bounds memory retained in `StorageUnitData` on `PUT` under partial row eviction without hurting throughput.

MooncakeTE and NIXL automatically write eligible GET fields into their final CPU storage when the request has no `data_parser`. The client uses contiguous or strided copies where possible and scatters shuffled or variable-length rows into preallocated views. See [the codec guide](payload_codec.md) for eligibility and fallback rules.

---

## 3. Scaling Considerations (2-Node Testbed vs Large Clusters)

The share of each batch handled by one SU changes with cluster size and routing. Recheck these settings as you scale to more nodes or change the number of SUs per node.

- **SUs per node (`num_data_storage_units`)**: Start around `2–4` SUs per node so both NUMA sockets and all nodes contribute aggregate bandwidth. Scaling to 8 SUs/node on 64 nodes (512 SUs) shrinks each per-SU slice 32× vs 16 SUs—turning medium batches into small fragments and multiplying RPC/QP fan-out.
- **Per-client pool & buffer granularity (`client_buffer_pool_bytes`, `client_buffer_bytes`, `server_buffer_bytes`)**:
  - `client_buffer_pool_bytes` is a **per-client** budget (`8 GPU ranks/node × 512 MiB = 4 GiB` pinned RAM per node). Do not naively scale it as `N_su × server_buffer_bytes` when `N_su` grows to hundreds.
  - On large clusters (`128–256` SUs) with smaller per-SU slices and higher SU fan-out, explicitly setting smaller `client_buffer_bytes` (e.g. `8–16 MiB`) and smaller `server_buffer_bytes` (e.g. `16–32 MiB`) increases concurrent client buffers without inflating host pinned RAM.
- **Per-rank CPU contention**: With `_CLIENT_COPY_TORCH_THREADS = 2`, 8 co-located training/rollout ranks spawn at most `128` client OpenMP threads instead of `512`, leaving CPU headroom for trainers and inference engines.

## 4. Constants Intentionally Kept Fixed (Do Not Tune)

These hardware alignment and safety bounds should remain internal constants rather than user-facing tuning knobs:

- **Memory/hardware alignment**: `_SLOT_ALIGN = 4 KiB` (OS page), `_THP_ALIGN = 2 MiB` (Linux transparent huge page), `>= 100 Gb/s` + `50%` high-speed HCA filter threshold.
- **DMA safety bounds**: `SERVER_MAX_ISOLATED_BUFFERS = 8`, `confirm_grace_timeout_s = MC_TRANSFER_TIMEOUT + 5s`, and internal settle/shutdown timeouts (`0.5s / 2s / 5s / 10s`).

## Related Docs

- [Mooncake TransferEngine PayloadTransfer Guide](mooncake_te_payload_transfer.md)
- [Streaming Payload Codec Design](payload_codec.md)
- [RegisteredBufferPool Usage Guide](registered_buffer_pool.md)
