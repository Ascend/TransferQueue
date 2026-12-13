# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The TransferQueue Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression checks for workload selection, rate accounting and baseline comparisons."""

import asyncio
import json
from collections import Counter
from dataclasses import asdict
from itertools import cycle, islice
from time import perf_counter
from types import SimpleNamespace

import pytest

from scripts.controller_benchmark import MIX, OPERATIONS, WORKLOAD_VERSION, Config
from scripts.controller_benchmark.__main__ import (
    cpu_model,
    format_revision,
    parse_args,
    report,
    validate_baseline,
)
from scripts.controller_benchmark.results import Metrics, benchmark, p99s, summarize
from scripts.controller_benchmark.runner import placement
from scripts.controller_benchmark.workload import Driver


def window(rate, seconds, *, scout=False):
    # KV is the slowest operation. Short probes overestimate sustainable capacity.
    latency = (rate or 100) / (3 if scout else 2)
    return {
        "target_rps": rate,
        "rps": rate or 200,
        "sustained": True,
        "driver_cpu_pct": [75],
        "operations": {
            name: {"rpc_ms": {"p99": 1}, "scheduled_ms": {"p99": latency if name == "kv" else 1}} for name in OPERATIONS
        },
    }


def test_default_runs_only_closed_loop_for_dense_and_sparse_indexes():
    config, baseline, output = parse_args([])
    assert baseline is output is None
    assert list(config.cases()) == [("python", 32, 4096), ("python", 32, 262144)]
    assert benchmark(window, config) == {"closed": window(None, 10)}
    small, _, _ = parse_args(["--samples", "16", "--fields", "2"])
    assert (small.batch_size, small.request_fields, small.index_span) == (16, 2, [16, 1024])


def test_capacity_confirms_bounds_despite_optimistic_short_probes():
    config = Config(rate=30, capacity=True)
    results = benchmark(window, config)
    assert results["fixed"]["target_rps"] == 30
    capacity = results["capacity"]
    assert capacity["step"] == 2
    for budget, rate in [(25, 50), (50, 100)]:
        bound = capacity["bounds"][str(budget)]
        assert bound["max_rps"] == rate
        assert bound["next_rps"] == rate + 2
        assert bound["p99_ms"]["kv"] == budget
        assert len(capacity["confirmations"][rate]) == 3
        assert max(p99s(capacity["confirmations"][rate + 2][0]).values()) > budget


def test_capacity_rejects_one_failed_confirmation_and_checks_the_lowest_rate():
    attempts = Counter()

    def measure(rate, seconds, *, scout=False):
        trial = window(rate, seconds, scout=scout)
        if rate and not scout:
            attempts[rate] += 1
            trial["sustained"] = attempts[rate] != 2
        return trial

    results = benchmark(measure, Config(capacity=True, p99_budget=[25]))
    bound = results["capacity"]["bounds"]["25"]
    assert bound == {"max_rps": 0, "next_rps": 2, "p99_ms": None}
    assert attempts[2] == 2


def test_baseline_reuses_cases_and_rate_grid_and_rejects_overrides(tmp_path, capsys):
    config, _, _ = parse_args(["--clients", "8", "32", "--index-span", "4096", "--capacity", "--rate", "20"])
    results = [
        {"controller": backend, "clients": clients, "index_span": span, **benchmark(window, config)}
        for backend, clients, span in config.cases()
    ]
    data = {
        "workload_version": WORKLOAD_VERSION,
        "environment": {"cpu": "test", "arch": "test", "placement": [0], "pinned": False, "revision": "base"},
        "config": asdict(config),
        "results": results,
    }
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(data))
    replay, baseline, _ = parse_args(["--baseline", str(path)])
    assert replay == config
    previous = baseline["results"][0]
    previous["capacity"]["step"] = 5
    row = benchmark(window, replay, previous)
    assert row["capacity"]["step"] == 5
    row["closed"]["rps"] *= 0.9
    report(row, previous)
    assert "180.00 (-10.0%)" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        parse_args(["--baseline", str(path), "--clients", "128"])
    with pytest.raises(SystemExit):
        parse_args(["--baseline", str(path), "--output", str(path)])
    results.pop()
    with pytest.raises(ValueError):
        validate_baseline(data)


@pytest.mark.parametrize(
    "args",
    [
        ["--clients", "0"],
        ["--samples", "10", "--batch-size", "11"],
        ["--index-span", "1024"],
        ["--fields", "4", "--request-fields", "5"],
        ["--drivers", "4", "--clients", "2"],
        ["--p99-budget", "10"],
        ["--rate", "1", "--duration", "1"],
    ],
)
def test_invalid_load_is_rejected_before_starting_ray(args):
    with pytest.raises(SystemExit):
        parse_args(args)


def test_rate_accounting_includes_queue_delay_and_excludes_drain_from_throughput():
    def samples(count, latency):
        ops = {op: Metrics() for op in OPERATIONS}
        for metric in ops.values():
            metric.completed = Counter({0: count})
            metric.rpc_ms.extend([1] * count)
            metric.scheduled_ms.extend([latency] * count)
        return ops, 1, 70

    fast = samples(99, 2)
    slow = samples(1, 20)
    slow[0]["kv"].completed.clear()
    result = summarize([fast, slow], 1, 300)
    assert result["sustained"]
    assert result["rps"] == 299
    assert result["backlog_by_second"] == [1]
    assert result["resets"] == 2
    assert p99s(result)["kv"] == pytest.approx(2.18)
    slow[0]["notify"].unsent = 1
    assert not summarize([fast, slow], 1, 301)["sustained"]


def test_growing_backlog_fails_even_at_99_percent_throughput():
    ops = {op: Metrics() for op in OPERATIONS}
    for metric in ops.values():
        metric.rpc_ms.extend([1] * 300)
        metric.scheduled_ms.extend([2] * 300)
        metric.completed = Counter({0: 100, 1: 99, 2: 98})
    result = summarize([(ops, 0, 70)], 3, 300)
    assert result["rps"] == 297
    assert not result["sustained"]


def test_steady_pipeline_fill_and_small_rate_rounding_pass_sustained():
    def build(per_second, total):
        ops = {op: Metrics() for op in OPERATIONS}
        for name in islice(cycle(MIX), total):
            ops[name].rpc_ms.append(35.0)
            ops[name].scheduled_ms.append(35.0)
        replies = cycle(MIX)
        for sec, count in enumerate(per_second):
            for name in islice(replies, count):
                ops[name].completed[sec] += 1
        return [(ops, 0, 50.0)]

    # 3s probe at 1000 req/s with steady 35ms latency loses 35 completions only in cold second 0.
    steady_probe = summarize(build([965, 1000, 1000], 3000), 3, 1000)
    assert steady_probe["sustained"]
    assert steady_probe["backlog_by_second"] == [35, 35, 35]

    # Small rate (30 req/s, 3s) with a single request draining after stop stays sustained.
    small_rate = summarize(build([30, 30, 29], 90), 3, 30)
    assert small_rate["sustained"]

    # Of 102 steady arrivals, one late reply meets 99% and two fall below it.
    assert summarize(build([51, 51, 50], 153), 3, 51)["sustained"]
    assert not summarize(build([51, 51, 49], 153), 3, 51)["sustained"]

    # Genuine shortfall in steady seconds still fails.
    shortfall = summarize(build([965, 980, 980], 3000), 3, 1000)
    assert not shortfall["sustained"]


def test_unsustained_closed_loop_skips_capacity_search(capsys):
    calls = []

    def measure(rate, seconds, *, scout=False):
        calls.append((rate, seconds, scout))
        row = window(rate, seconds, scout=scout)
        row["rps"] = 0.0
        row["sustained"] = False
        return row

    config = Config(capacity=True, p99_budget=[25, 50])
    result = benchmark(measure, config)
    assert len(calls) == 1
    assert result["capacity"]["bounds"] == {
        "25": {"max_rps": 0, "next_rps": 1, "p99_ms": None},
        "50": {"max_rps": 0, "next_rps": 1, "p99_ms": None},
    }
    report(result, None)
    assert "no confirmed rate" in capsys.readouterr().out


@pytest.mark.parametrize("drivers", [2, 6, 8])
def test_schedule_balances_operations_across_drivers(drivers):
    config = Config(clients=[drivers], drivers=drivers, samples=64, batch_size=8, index_span=[64])
    total = 400
    per_driver = []
    seen_times = []

    async def collect():
        start = perf_counter() - 10.0
        for rank in range(drivers):
            driver = Driver(config, rank, list(range(64)), [object()])
            driver.metrics = {op: Metrics() for op in OPERATIONS}
            driver.start = start
            queue = asyncio.Queue(total + 2)
            await driver.schedule(queue, rate=1000, total=total)
            counts = Counter()
            while (item := queue.get_nowait()) is not None:
                op, planned = item
                counts[op] += 1
                seen_times.append(round((planned - start) * 1000))
            per_driver.append(counts)

    asyncio.run(collect())
    assert sorted(seen_times) == list(range(total))
    for counts in per_driver:
        for op, share in [("fetch", 0.5), ("kv", 0.25), ("notify", 0.25)]:
            expected = total * share / drivers
            assert abs(counts[op] - expected) <= 2


def test_fixed_rate_drain_grace_bounds_overload_and_conserves_arrivals():
    class SlowConnection:
        async def call(self, operation, body):
            if operation in ("fetch", "kv", "notify"):
                await asyncio.sleep(0.03)
            if operation == "fetch":
                return {"metadata": SimpleNamespace(size=body["batch_size"])}
            if operation == "kv":
                return {"metadata": SimpleNamespace(global_indexes=[int(k.split("-")[1]) for k in body["keys"]])}
            return {"success": True}

    config = Config(clients=[2], drivers=1, samples=32, batch_size=4, index_span=[32], duration=1, rate=100)
    driver = Driver(config, 0, list(range(32)), [SlowConnection(), SlowConnection()])

    async def run_overloaded():
        await driver.reset(initialize=False)
        t0 = perf_counter()
        sample = await driver.run(t0, seconds=1, rate=100, drain_grace=0.05)
        return sample, perf_counter() - t0

    sample, elapsed = asyncio.run(run_overloaded())
    assert elapsed < 1.5
    result = summarize([sample], 1, 100)
    assert not result["sustained"]
    assert sum(op["unsent"] for op in result["operations"].values()) > 0


def test_unsent_operations_report_missing_latency_and_capacity_search_continues(capsys):
    # One slow Fetch ties up the only connection until the other three arrivals expire.
    ops = {name: Metrics(unsent=1) for name in OPERATIONS}
    ops["fetch"].rpc_ms.append(6100)
    ops["fetch"].scheduled_ms.append(6100)
    overload = summarize([(ops, 0, 50)], 1, 4)
    assert not overload["sustained"]
    assert p99s(overload) == {"fetch": 6100, "kv": None, "notify": None}
    saved = json.loads(json.dumps(overload, allow_nan=False))
    assert saved["operations"]["kv"]["rpc_ms"] == {"p50": None, "p95": None, "p99": None}

    def measure(rate, seconds, *, scout=False):
        if rate is None:
            return {**window(None, seconds), "rps": 4}
        return overload if rate == 4 else window(rate, seconds, scout=scout)

    result = benchmark(measure, Config(duration=1, rate=4, capacity=True, p99_budget=[25]))
    assert result["capacity"]["bounds"]["25"]["max_rps"] == 3
    report(result, None)
    assert "kv N/A  notify N/A UNSUSTAINED" in capsys.readouterr().out


def test_missing_replies_require_accounted_unsent_arrivals():
    ops = {name: Metrics() for name in OPERATIONS}
    with pytest.raises(RuntimeError, match="No replies"):
        summarize([(ops, 0, 50)], 1, None)
    for metric in ops.values():
        metric.unsent = 1
    with pytest.raises(RuntimeError, match="Expected 4 arrivals, got 3"):
        summarize([(ops, 0, 50)], 1, 4)


def test_small_fixture_sizes_enough_fetch_tasks_for_concurrency():
    config = Config(samples=64, batch_size=32, clients=[128], drivers=8, index_span=[64])
    all_tasks = set()
    for rank in range(8):
        driver = Driver(config, rank, list(range(64)), [object()] * 16)
        assert driver.budget == 1
        assert len(driver.tasks) >= 17
        assert all_tasks.isdisjoint(driver.tasks)
        all_tasks.update(driver.tasks)


def test_placement_handles_siblings_and_repeated_core_ids(tmp_path):
    # Layout 1: SMT pairs with no NUMA node symlinks and thread_siblings_list.
    smt = tmp_path / "smt"
    for cpu, sibling in [(0, "0,6"), (1, "1,7"), (2, "2,8"), (3, "3,9"), (4, "4,10"), (5, "5,11"), (6, "0,6")]:
        topo = smt / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True)
        (topo / "thread_siblings_list").write_text(f"{sibling}\n")
    assert placement(2, sys_cpu=smt, cpus=[0, 1, 2, 3, 4, 5, 6]) == [0, 1, 2, 3, 4, 5]

    # Layout 2: No thread_siblings_list or NUMA nodes, core_id repeats across physical packages.
    pkgs = tmp_path / "pkgs"
    for cpu in range(6):
        topo = pkgs / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True)
        (topo / "core_id").write_text("0\n")
        (topo / "physical_package_id").write_text(f"{cpu}\n")
    assert placement(2, sys_cpu=pkgs, cpus=list(range(6))) == [0, 1, 2, 3, 4, 5]


def test_cpu_model_and_revision_formatting(tmp_path):
    x86 = tmp_path / "x86"
    x86.write_text("processor\t: 0\nmodel name\t: Intel Xeon Test\n\nprocessor\t: 1\nmodel name\t: Other\n")
    assert cpu_model(x86) == "Intel Xeon Test"

    arm = tmp_path / "arm"
    arm.write_text("processor\t: 0\nCPU implementer\t: 0x48\nCPU architecture: 8\nCPU part\t: 0xd01\n")
    assert cpu_model(arm) == "0x48 8 0xd01"

    assert format_revision({"revision": "abcdef123456", "dirty": True}) == "abcdef12-dirty"
    assert format_revision({"revision": "abcdef123456", "dirty": False}) == "abcdef12"
    assert format_revision({"revision": "abcdef123456"}) == "abcdef12"
