# SimpleStorage benchmark

Run from a checkout with the TransferQueue Python dependencies installed.

```bash
python -m scripts.storage_benchmark
```

Read **Client p50** for the median time a caller waits for a GET. **Worker p50** covers work
inside storage through queuing the reply. The two times overlap.

| Default comparison | Held fixed | What changes |
| --- | --- | --- |
| How much does a bigger response cost? | 16 rows, 2 fields | Total data grows from 64 KiB to 16 MiB. |
| How much does splitting the same data into more rows cost? | 4 MiB, 2 fields | A GET returns 16, 64 or 256 rows. |

Both tables use one client and regular float32 tensors. They share one 16-row, 4 MiB measurement
per round. That GET has 32 tensors of 128 KiB each. With a header and one frame per tensor it
takes 33 frames. With one data frame per field it takes 3.

## Choose what to hold fixed

Use the same command for a single case or a matrix. Each workload option accepts a list except
`--dtype`. Supplying any workload option selects a custom run. Specifying only measurement
options (`--warmup`, `--iterations`, `--rounds`, `--output`) keeps the two default tables.

```bash
# Hold the whole response at 4 MiB. More rows mean smaller tensors.
python -m scripts.storage_benchmark --rows 16 64 256 --fields 2 --total-kib 4096

# Hold one row in one field at 8 KiB. More rows mean a bigger response.
python -m scripts.storage_benchmark --rows 16 64 256 --fields 2 --cell-kib 8
```

A **cell** is one row in one field. For example, 16 rows × 2 fields × 8 KiB gives 256 KiB per
client per batch. The two size options are mutually exclusive. All sizes count logical data,
excluding headers, metadata and framing. One KiB is 1024 bytes.

| Workload option | Custom default | Meaning |
| --- | --- | --- |
| `--rows`, `--fields` | 16, 2 | Samples per batch and columns per sample. |
| `--total-kib` | 4096 | Target for all rows and fields together. Equal cells round down to whole elements, or pairs of elements for ragged. Check `payload_bytes` for the actual total. |
| `--cell-kib` | unset | Exact mean cell size. Fractions such as `0.0625` (64 bytes) work. Tensor cells must fit whole elements, with an even count for ragged. |
| `--dtype` | `float32` | One tensor element type per run. Also accepts `bfloat16` and `int64`. |
| `--layout` | `regular` | How data is written and read. See the layout table below. |
| `--block-rows` | 1 | Maximum rows in each PUT for `blocks`. Only that layout varies with this option. |
| `--op` | `get` | One iteration reads the batch (`get`), writes it (`put`), or writes then reads it (`cycle`). Writes reuse each client's keys. |
| `--clients` | 1 | Concurrent client processes sharing one storage unit. Each uses disjoint keys and waits for a reply before sending its next request. |

| Layout | Data and access order |
| --- | --- |
| `regular` | One regular tensor per field, written in one PUT and read in order. |
| `reverse` | Same writes as regular, read in reverse order. |
| `nested` | Equal-length rows from a jagged NestedTensor, unbound into a list before PUT. |
| `ragged` | A jagged NestedTensor with alternating half-width and 1.5× width rows. An odd final row has the mean width. Requires at least two rows. |
| `blocks` | Successive PUTs of regular tensors, then a single GET for the batch when reading. |
| `text`, `mixed` | ASCII strings in every field or only the first. `mixed` requires at least two fields and uses regular tensors for the rest. |

## Run and verify a matrix

```bash
python -m scripts.storage_benchmark \
    --rows 4 64 --fields 2 --cell-kib 1 64 --layout regular nested \
    --clients 1 4 --warmup 5 --iterations 100 --rounds 3 --output grid.jsonl
wc -l grid.jsonl
```

Expect **48 records** from 2 row counts × 2 cell sizes × 2 layouts × 2 client counts × 3 rounds.
`--clients 1 4` runs the one-client and four-client cases separately. Each record combines samples
from all clients in that round. In the four-client case, `get.count` should be 400.

1. Before **each round**, each client writes its batch and verifies one GET against the input,
   including row order, shapes, dtypes and values.
2. `--warmup 5` runs five untimed iterations per client. Set it to zero to skip warmup.
3. All clients wait for setup to finish. `--iterations 100` then times 100 iterations per client.
4. `--rounds 3` repeats this sequence three times. The default is one round. Processes are reused
   across rounds and stored rows are cleared between measurements.

For a block writer, `--op cycle --layout blocks --rows 16 --block-rows 4` performs four
acknowledged PUTs followed by one GET per iteration. There is no simulated compute delay.
With four clients and 100 iterations this gives 1600 PUTs and 400 GETs per round.

## Interpret a record

`--output` accepts a fresh `.jsonl` path (one line flushed per measurement) or a fresh `.json`
path (a `results` array written at the end). Without it the command only prints results.
The same measurement code drives both default tables and custom runs.

- `get.rpc` and `put.rpc` measure the client request through decoding. `get.worker` and
  `put.worker` measure service from socket readiness through reply enqueue. Queueing before
  service, delivery and client decoding can increase RPC latency. `cycle` times an entire
  iteration. All report `p50_ms`, `p95_ms` and `p99_ms`. Compare the same percentile across
  repeated rounds. Use more iterations for tails, since 100 observations leave about one in the top 1 percent.
- `response_frames` includes the reply header and excludes the ROUTER identity. `cell_bytes` is
  the mean, `max_cell_bytes` is the largest cell and `payload_bytes` is the logical batch size.
- `seconds` spans the earliest client start to the last finish. `ops_per_s` counts individual
  RPCs across all clients. `mib_per_s` counts logical data in both directions for a cycle.
- `rss_start_mib` includes stored data and warmup. `rss_peak_mib` samples the storage process
  roughly every 5 ms and can miss short spikes. Linux `process_peak_mib` is the lifetime high-water
  mark, including setup. RSS includes the benchmark's sampling buffers and results collected in the
  storage process. Each worker duration takes eight bytes. Client processes have separate memory.
  Run one condition per fresh invocation to compare peaks, since allocators can reuse memory across conditions.

The benchmark uses one in-memory SimpleStorage unit over TCP loopback without starting a Ray cluster.
Controller calls, input preparation, manager-side TensorDict reassembly and training compute are
outside the timed requests.

Each client uses one PyTorch CPU thread. The storage worker uses the normal `TQ_NUM_THREADS`
setting (default 8, capped by available cores). This controls parallelism within CPU operations.
One worker still handles requests sequentially. The console and `worker_torch_threads` report
the value read in that worker. To compare revisions with one compute thread, run
`export TQ_NUM_THREADS=1` before starting both commands.

## Compare revisions with the same benchmark

Run from the candidate checkout after fetching the desired baseline. This example uses
`upstream/main`. It loads each package from a separate directory while keeping the benchmark fixed.

```bash
repo=$(git rev-parse --show-toplevel)
run=$(mktemp -d)
mkdir "$run/base"
git archive upstream/main transfer_queue | tar -x -C "$run/base"
(
    test -f "$run/base/transfer_queue/__init__.py" || exit 1
    cd "$run" || exit 1
    for version in base candidate
    do
        package="$repo"
        if [ "$version" = base ]; then package="$run/base"; fi
        PYTHONPATH="$package:$repo" python -m scripts.storage_benchmark \
            --rows 16 64 256 --fields 2 --total-kib 4096 --layout regular nested \
            --rounds 3 --warmup 5 --iterations 50 --output "$version.jsonl" || exit 1
        wc -l "$version.jsonl"
    done
    echo "Results in $run"
)
```

Check the two `source` paths, match `worker_torch_threads` and expect 18 records per file. Record
both commit IDs, the command and the Python, PyTorch and pyzmq versions. Match records by workload
and client count. Compare the median of the three per-round client p50 values for each case
alongside worker p50 and frames.
Keep host load comparable and reverse run order on a repeat to check for drift.
