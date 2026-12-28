# TransferQueue Throughput Test

This script runs throughput tests for TransferQueue with different backends.

## Prerequisites

1. Start Ray cluster with node resources:
   ```bash
   # On head node
   ray start --head --resources='{"node:192.168.0.1":1}'
   # On worker node
   ray start --address=192.168.0.1:6379 --resources='{"node:192.168.0.2":1}'
   ```

2. Start the backend service (Yuanrong, MooncakeStore, etc.) if testing non-SimpleStorage backends.

## Usage

```bash
python perftest.py \
  --backend_config=perftest_config.yaml \
  --backend=SimpleStorage \
  --device=cpu \
  --global_batch_size=1024 \
  --field_num=9 \
  --seq_len=8192 \
  --head_node_ip=192.168.0.1 \
  --worker_node_ip=192.168.0.2
```

## Arguments

| Argument | Description | Default | Required |
|----------|-------------|---------|----------|
| `--backend_config` | Path to backend config YAML file | - | Yes |
| `--backend` | Override `storage_backend` in config (`SimpleStorage`, `Yuanrong`, `MooncakeStore`) | None | No |
| `--controller_backend` | Override `controller.backend` in config (`python` or `rust`) | None | No |
| `--device` | Device: `cpu`, `npu`, `gpu` | `cpu` | No |
| `--global_batch_size` | Global batch size | 301 for Verification, 1024 for Simple and Complex | No |
| `--field_num` | Number of fields for Simple and Complex | 10 | No |
| `--seq_len` | Sequence length for Simple and Complex | 8192 | No |
| `--num_test_iterations` | Measured iterations after one warm-up | 5 | No |
| `--head_node_ip` | Head node IP address | - | Yes |
| `--worker_node_ip` | Worker node IP address (required for Yuanrong; enables inter-node mode for MooncakeStore) | None | No |
| `--output_csv` | Path to output CSV file | None | No |
| `--override` | Repeatable validated OmegaConf dotlist config override (e.g. `backend.SimpleStorage.payload_transfer.backend=mooncake_te` or `backend.MooncakeStore.protocol=tcp`) | None | No |
| `--label` | Display label recorded in CSV for plotting (auto-derived from config and verified runtime transport if omitted) | Auto | No |
| `--size_label` | Workload size label recorded in CSV for plotting (auto-maps standard `Small`/`Medium`/`Large` triplets if omitted) | Auto | No |
| `--group` | Optional group label recorded in CSV for multi-section plots | `""` | No |
| `--use_complex_case` / `--no-use_complex_case` | Explicitly select Complex or Simple | Simple for throughput, Verification with `--verify` | No |
| `--verify` | Verify every row in one untimed CPU round trip | False | No |

## Backend Configuration

The script reads the backend configuration directly from the provided `--backend_config` YAML file. The backend type is determined by `backend.storage_backend` in the config file. When `--backend` is specified, it overrides the value in the config.

### SimpleStorage Configuration

```yaml
backend:
  storage_backend: SimpleStorage
  SimpleStorage:
    total_storage_size: 100000
    num_data_storage_units: 16
```

### Yuanrong Configuration

```yaml
backend:
  storage_backend: Yuanrong
  Yuanrong:
    auto_init: True
    worker_port: 31501
    metastore_port: 2379
    enable_yr_npu_transport: true
    worker_args: "--shared_memory_size_mb 65536 --remote_h2d_device_ids 0 --enable_huge_tlb true"
```

For Yuanrong backend, writer runs on the head node and reader runs on the worker node. `--worker_node_ip` is required.

### MooncakeStore Configuration

```yaml
backend:
  storage_backend: MooncakeStore
  MooncakeStore:
    auto_init: true
    metadata_server: P2PHANDSHAKE
    master_server_address: localhost:50051
    local_hostname: ""
    protocol: rdma
    global_segment_size: 86294967296
    local_buffer_size: 86294967296
    use_put_buffer_pool: true
    device_name: ""
```

When `--worker_node_ip` is provided for MooncakeStore, writer runs on the head node and reader runs on the worker node. Loopback hosts (`localhost`, `127.0.0.1`, `::1`) in `master_server_address` and `metadata_server` are automatically rewritten to `--head_node_ip` for cross-node runs.

## Test Scenarios

### Simple Test Case (Throughput Default)

The simple case creates a `TensorDict` with only regular tensors:

- **Regular tensors**: Shape `(batch_size, seq_length)`, float32.

Each regular tensor field size = `batch_size × seq_length × 4` bytes.

### Complex Test Case

The complex case creates a `TensorDict` with three types of fields to simulate real training batches:

1. **Regular tensors**: Shape `(batch_size, seq_length)`, float32.
2. **Nested tensors** (non-NPU devices): Variable-length ragged sequences with lengths forming an arithmetic progression from 1 to `seq_length`. Average length ≈ `seq_length / 2`, so each nested field is roughly half the size of a regular field.
3. **NonTensorStack strings**: Each string is `seq_length × 4` bytes, matching the memory footprint of one tensor element.

The CLI default of 10 fields gives 4 regular tensors, 4 nested tensors and 2 string fields. The Small case in `run_perf_test.sh` uses 9 fields, 3 of each type. For NPU devices, nested tensors fall back to regular tensors of shape `(batch_size, seq_length // 2)`.

### Verification Test Case

`--verify` defaults to 301 rows with five fields. Each row contains 33 dense FP32 values, three variable-length tensors (FP32, uint8 and BF16), and a variable-length string. Tensor lengths cycle from 1 to 65,537 elements, including odd lengths and values around common packing boundaries. The default row count lets Mooncake's 400-key tensor batches span fields of different dtypes.

## Test Flow

Each iteration performs a PUT → LIST → GET → DELETE cycle via TransferQueue's KV API:

1. **PUT** (`kv_batch_put`): Writer sends the TensorDict to storage.
2. **LIST** (`kv_list`): Reader queries available keys in the partition.
3. **GET** (`kv_batch_get`): Reader fetches data for those keys.
4. **DELETE** (`kv_clear`): Writer removes the written data.

Throughput mode runs one warm-up followed by five measured iterations by default. Both TQ and the Ray baseline reuse the same dataset. The warm-up appears in the log and is excluded from the CSV and summary. Each operation waits for the preceding call to finish. Before GET, the reader checks that LIST returned the requested batch size.

With `--verify`, `perftest.py` runs one untimed CPU round trip. Add `--use_complex_case` or `--no-use_complex_case` to verify the Complex or Simple workload with custom `--field_num` and `--seq_len`. Verification ignores `--num_test_iterations` and `--output_csv`.

The writer computes a SHA-256 digest per row before PUT. The reader hashes the GET result in key order, and the driver checks keys, fields and per-row digests. A mismatch raises an error reporting the missing/extra keys or fields, or the first mismatched row keys per field. After a successful PUT, the writer attempts to delete its keys even if LIST, GET or verification fails. Both modes use the `train_0` partition.

## Running Full Test Suite

The `run_perf_test.sh` script automates the full test suite across all backends and data sizes, then generates a comparison chart:

```bash
cd scripts/performance_test
./run_perf_test.sh
```

### Configuration

Configure via environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `HEAD_NODE_IP` | Head node IP address | `127.0.0.1` |
| `WORKER_NODE_IP` | Worker node IP address | `127.0.0.1` |
| `CONTROLLER_BACKEND` | Controller backend (`python` or `rust`) | `rust` |
| `DEVICE` | Device type (`cpu`, `npu`, `gpu`) | `cpu` |
| `NUM_TEST_ITERATIONS` | Measured iterations per test, after one warm-up | `5` |
| `USE_COMPLEX_CASE` | Use the complex case for throughput | `false` |
| `VERIFY` | Run the mixed-dtype verification case once per backend on CPU (ignores `DEVICE` and `USE_COMPLEX_CASE`) and skip the Ray baseline and charts | `false` |
| `DROP_WORST` | Number of lowest `total_gbit_per_sec` iterations excluded per config group when plotting | `0` |
| `BACKENDS` | Space-separated storage backends to benchmark | `SimpleStorage Yuanrong MooncakeStore` |
| `OVERRIDES` | Space-separated `--override` dotlist entries (e.g. `backend.SimpleStorage.payload_transfer.backend=mooncake_te`; for values containing spaces, invoke `perftest.py --override ...` directly) | `""` |
| `LABEL` | Optional `--label` recorded in CSV (requires a single entry in `BACKENDS`) | `""` |
| `GROUP` | Optional `--group` section label recorded in CSV (also tagged into backend and Ray baseline CSV filenames) | `""` |
| `RUN_TAG` | Optional CSV filename suffix (falls back to slugified `LABEL` or `OVERRIDES` to prevent overwriting) | `""` |
| `RUN_RAY_BASELINE` | Whether to run `ray_perftest_baseline.py` (`true` / `false`) | `true` |

Example:
```bash
# Simple case (default, regular tensors only)
./run_perf_test.sh

# Complex case (nested tensors + nontensor strings)
USE_COMPLEX_CASE=true ./run_perf_test.sh

# Compare an extra transport variant without overwriting previous CSVs or re-running Ray baseline
BACKENDS="SimpleStorage" OVERRIDES="backend.SimpleStorage.payload_transfer.backend=mooncake_te" \
  RUN_RAY_BASELINE=false ./run_perf_test.sh

# With specific node IPs & use NPU
HEAD_NODE_IP=192.168.0.1 WORKER_NODE_IP=192.168.0.2 DEVICE=npu ./run_perf_test.sh
```

### Test Matrix

- **Backends**: SimpleStorage, Yuanrong, MooncakeStore, Ray (baseline)
- **Data sizes**: Small (batch=1024, fields=9, seq=8192), Medium (batch=4096, fields=15, seq=32768), Large (batch=8192, fields=18, seq=100000)

### Output

- CSV results: `results/{backend}_{workload}_{size}.csv` (e.g., `results/simplestorage_simple_small.csv`, `results/ray_baseline_simple_medium.csv`)
- Performance charts: `results/performance_comparison.png` and `results/performance_comparison.pdf`

### Ray Baseline

`ray_perftest_baseline.py` measures raw Ray inter-node transfer throughput without TransferQueue, serving as a baseline. It passes a TensorDict directly to a remote Ray actor (via `ray.get`), using the same test data format. Its timings include the Ray RPC. The shell script runs it by default.

### draw_figure.py

The plotter reads the per-iteration CSV files in `--results_dir`. It saves a PNG and PDF with PUT, GET and round-trip throughput for each workload. Bars and comparison badges use medians. Whiskers show the observed minimum and maximum. The Markdown table reports the sample count and `median [min, max]` for each metric.

Ray is the standalone baseline. The legend and summary identify TransferQueue configurations with `TQ`. ZMQ, MooncakeTE and NIXL are transports for TQ SimpleStorage. MooncakeStore is a separate TQ storage backend. Use the original CSV labels for `--compare`.

With five runs the median is the middle observation. The range shows how far a slow or fast run fell from that value. It does not estimate tail percentiles. All runs count by default.

| Argument | Description | Default |
|----------|-------------|---------|
| `--results_dir` | Directory containing perftest CSV files | `./results` |
| `--drop_worst` | Exclude the `N` iterations with lowest `total_gbit_per_sec` per `(workload, group, size_label, label)` group when rows `> N` | `0` |
| `--output_name` | Output filename stem without extension (`.png` + `.pdf`) | `performance_comparison` |
| `--title` | Main figure title | `TransferQueue Storage Throughput Comparison` |
| `--subtitle` | Optional hardware and topology details | Empty |
| `--palette` | Palette name: `npg` (Nature scientific palette) or any matplotlib/seaborn palette | `npg` |
| `--compare BASELINE TARGET` | Annotate `TARGET` bars with speedup badges vs `BASELINE` (quote labels containing spaces) | None |
| `--group_order G1 G2 ...` | Explicit left-to-right order for multi-group section headers | Encounter order |
| `--show` | Display the plot interactively after saving | False |

Example:
```bash
python draw_figure.py \
  --results_dir=results \
  --compare "SimpleStorage (ZMQ)" "MooncakeStore (RDMA)" \
  --title "TransferQueue Storage Throughput (2-Node RoCE)" \
  --subtitle "CPU tensors · 5 measured iterations"
```

If explicitly set, `--drop_worst` excludes entire rows by round-trip throughput before computing the three summaries. The raw CSV stays intact.

## Examples

### SimpleStorage backend (simple case)
```bash
python perftest.py --backend_config=perftest_config.yaml --backend=SimpleStorage \
  --head_node_ip=192.168.0.1
```

### SimpleStorage backend (complex case)
```bash
python perftest.py --backend_config=perftest_config.yaml --backend=SimpleStorage \
  --head_node_ip=192.168.0.1 --use_complex_case
```

### Yuanrong backend (inter-node)
```bash
python perftest.py --backend_config=perftest_config.yaml --backend=Yuanrong \
  --head_node_ip=192.168.0.1 --worker_node_ip=192.168.0.2
```

### MooncakeStore backend (inter-node)
```bash
python perftest.py --backend_config=perftest_config.yaml --backend=MooncakeStore \
  --head_node_ip=192.168.0.1 --worker_node_ip=192.168.0.2
```

### NPU device test (Yuanrong)
```bash
python perftest.py --backend_config=perftest_config.yaml --backend=Yuanrong --device=npu \
  --head_node_ip=192.168.0.1 --worker_node_ip=192.168.0.2
```

### Output to CSV
```bash
python perftest.py --backend_config=perftest_config.yaml --backend=SimpleStorage \
  --head_node_ip=192.168.0.1 --size_label=Small --output_csv=results/simplestorage_simple_small.csv
```

## Output Format

`perftest.py` measures PUT in the writer and GET in the reader. GET ends when the batch is ready, before it is released. On GPUs without GDR, GET includes the copy to the GPU and CUDA synchronization.

For each iteration, round-trip throughput is twice the payload size divided by `put_time + get_time`. The plotter takes the median of these per-iteration rates. Sizes use GiB (2³⁰ bytes). Throughput uses Gibit/s (8 × GiB/s). The CSV keeps its original column names so older results can be plotted together.

### CSV Columns

| Column | Description |
|--------|-------------|
| `label` | Display label used in legends and tables (e.g., `SimpleStorage (ZMQ)`, `MooncakeStore (RDMA)`) |
| `workload` | Workload type (`Simple` or `Complex`) |
| `size_label` | Workload size label (e.g., `Small`, `Medium`, `Large`) |
| `group` | Optional section label for multi-section plots |
| `backend` | Storage backend name |
| `device` | Device type |
| `use_gdr` | Whether GPUDirect RDMA is enabled (`perftest.py` only) |
| `total_data_size_gb` | Payload size in GiB |
| `put_time` | Writer PUT duration in seconds |
| `get_time` | Reader time until the batch is ready, in seconds |
| `put_gbit_per_sec` | PUT throughput in Gibit/s |
| `get_gbit_per_sec` | GET throughput in Gibit/s |
| `total_gbit_per_sec` | Round-trip throughput in Gibit/s |
