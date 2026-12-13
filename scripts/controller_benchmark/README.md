# Controller benchmark

Measure metadata throughput and client latency with a local Ray Controller and real TCP ZMQ connections.
Mock clients use TransferQueue's message codec. The benchmark starts no storage workers and transfers no sample tensors.

## Daily regression check

Use a Linux checkout with the project installed in editable mode. Run from the repository root.
For Rust, rebuild the native extension after changing revisions.

```bash
# Quick smoke check on one dense case
python -m scripts.controller_benchmark --clients 8 --drivers 2 --index-span 4096 --warmup 1 --duration 3

# On the reference revision
python -m scripts.controller_benchmark --output /tmp/base.json

# On the candidate revision, on the same machine
python -m scripts.controller_benchmark --baseline /tmp/base.json --output /tmp/current.json
```

Without flags, the benchmark prints results and runs **closed-loop only**. Each of 32 connections
sends the next request after receiving its reply. The default Python Controller runs two cases with
4,096 live samples and index spans of 4,096 and 262,144. Each window has 3 seconds of warmup and
10 seconds of measurement. Use `--controller rust` or `--controller both` to change backends.

`--baseline` reuses the saved workload, case order, driver count and capacity grid. The only option
you can add is `--output`. Choose a new file for each run. The comparison rejects incompatible workload
versions, incomplete runs, unsustained loads and changes in CPU model, architecture or core placement.
It prints changes as percentages of the reference. Positive throughput and negative latency changes
indicate improvement. Use repeated measurements to estimate noise before interpreting a small change.
CI runs the short closed-loop check for both backends without a performance threshold.

## Detailed measurements

```bash
# Six cases with the same active sample count
python -m scripts.controller_benchmark --clients 32 128 --index-span 4096 65536 262144

# Add a fixed offered load to compare tail latency at the same rate
python -m scripts.controller_benchmark --controller both --index-span 4096 --rate 1000 --output fixed.json

# Search for capacity on one case. This can take several minutes.
python -m scripts.controller_benchmark --controller rust --clients 128 --index-span 262144 \
  --capacity --p99-budget 25 50 --output capacity.json
```

Both options add measurements after closed-loop and can be combined. `--rate` counts business
requests per second across all connections. Fixed-rate windows schedule arrivals independently of
replies. Each driver queues pending requests up to the largest of 32, its connection count and
roughly a quarter second of arrivals. Excess arrivals, and queued requests still unstarted more
than 5 seconds past the window end, are counted as unsent. If all requests for an operation
go unsent, the window is unsustainable. Its missing latency percentiles appear as `N/A` in
the console and `null` in JSON. Capacity search can still check lower rates.

`--capacity` searches a grid in steps of approximately 1% of closed-loop throughput.
Short probes locate a candidate boundary. For each budget (default 25 and 50 ms), the reported rate
must pass three full windows and the next grid point must fail at least once. Windows are shared
across budgets. Search assumes higher offered loads are harder to sustain. Results are estimates
on this grid. The reported p99 for each operation is the worst of its three confirmation windows.

A sustainable window must have no unsent requests. The completion check skips the first second
of windows lasting at least three seconds to allow the pipeline to fill. Across the remaining
seconds, at most 1% of scheduled requests may finish late, rounded down to a whole request.
Small windows always allow one late reply. For example, 102 scheduled arrivals require 101 completions.
For windows of at least three seconds, the median backlog in the last third may exceed the first
third by at most `max(2, ceil(rate * 0.005))` requests. Capacity additionally requires
the scheduled p99 of **each** operation to fit the budget. An unsustained fixed rate or no confirmed
capacity returns a nonzero exit status. RPC errors, timeouts and incorrect or empty batches abort the run.

## Workload and interpretation

| Operation | Traffic share | Request |
| --- | ---: | --- |
| Fetch | 50% | `GET_META` with sequential sampling for a private task |
| KV | 25% | `KV_RETRIEVE_META` for existing keys, returning all fields |
| Notify | 25% | `NOTIFY_DATA_UPDATE` marking existing fields ready |

- `--samples`, `--fields`, `--request-fields` and `--batch-size` default to 4096, 16, 6 and 32.
  For smaller fixtures the default request width and batch size shrink to fit.
  Fetch and Notify use the first six fields by default. KV and Notify select contiguous batches
  from a seeded random offset. Fetch tasks rotate and reset before exhausting ready samples.
  Reset traffic occupies connections and Controller time but is excluded from business metrics.
- `--index-span` is one past the largest global index. Lower indexes are reserved in another partition.
  Python may allocate more rows when growing its state tensors. JSON records that count separately
  in `allocated_rows`. Rust leaves it null.
- `--drivers` sets the number of load generator processes (up to eight by default). Each case uses
  a fresh Controller. On hosts with enough physical cores on one NUMA node, four cores are assigned
  to the Controller and one to each driver. Smaller hosts share CPUs. Check driver CPU utilization
  before attributing a throughput limit to the Controller.
- Throughput counts successful replies inside the timed window. Latency includes replies that drain
  afterwards. RPC latency starts before serialization and ends after decoding. Scheduled latency
  starts at the planned arrival and includes client queueing. Closed-loop prints RPC p99.
  Fixed rate and capacity print scheduled p99. Percentiles pool individual requests across drivers.
- The JSON includes the revision, runtime versions, CPU placement, Rust binary digest when applicable,
  per-operation counts and p50/p95/p99, per-second completions, process CPU usage, Controller RSS,
  and all optional capacity trials. Use `--help` for the full CLI.
