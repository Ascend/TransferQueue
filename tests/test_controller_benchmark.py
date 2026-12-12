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

import json
from collections import Counter
from dataclasses import asdict

import pytest

from scripts.controller_benchmark import OPERATIONS, WORKLOAD_VERSION, Config
from scripts.controller_benchmark.__main__ import parse_args, report, validate_baseline
from scripts.controller_benchmark.results import Metrics, benchmark, p99s, summarize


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
