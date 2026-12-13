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

"""Aggregate raw timings across processes and search a shared rate grid."""

import math
from array import array
from collections import Counter
from dataclasses import dataclass, field
from statistics import median

from . import MIX, OPERATIONS


@dataclass
class Metrics:
    rpc_ms: array = field(default_factory=lambda: array("d"))
    scheduled_ms: array = field(default_factory=lambda: array("d"))
    completed: Counter = field(default_factory=Counter)
    unsent: int = 0


def summarize(samples, seconds, rate):
    import numpy as np

    def percentiles(arrays, unsent):
        values = np.concatenate(arrays)
        labels = ("p50", "p95", "p99")
        if not values.size:
            if rate is not None and unsent:
                return dict.fromkeys(labels)
            raise RuntimeError("No replies for one of the operations. Increase the duration or reduce the load.")
        return dict(zip(labels, np.percentile(values, [50, 95, 99]).tolist(), strict=True))

    completed = [0] * seconds
    operations = {}
    for name in OPERATIONS:
        metrics = [worker[name] for worker, _, _ in samples]
        counts = [sum(m.completed[i] for m in metrics) for i in range(seconds)]
        completed = [a + b for a, b in zip(completed, counts, strict=True)]
        unsent = sum(m.unsent for m in metrics)
        ops = operations[name] = {
            "rps": sum(counts) / seconds,
            "replies": sum(len(m.rpc_ms) for m in metrics),
            "unsent": unsent,
            "rpc_ms": percentiles([m.rpc_ms for m in metrics], unsent),
        }
        if rate is not None:
            ops["scheduled_ms"] = percentiles([m.scheduled_ms for m in metrics], unsent)

    result = {
        "target_rps": rate,
        "rps": sum(completed) / seconds,
        "completed_by_second": completed,
        "resets": sum(resets for _, resets, _ in samples),
        "driver_cpu_pct": [cpu for _, _, cpu in samples],
        "operations": operations,
        "sustained": sum(completed) > 0,
    }
    if rate is not None:
        # Account for every scheduled arrival, including those still waiting in a driver.
        total = sum(op["replies"] + op["unsent"] for op in operations.values())
        if total != rate * seconds:
            raise RuntimeError(f"Expected {rate * seconds} arrivals, got {total}")
        backlog = np.cumsum([rate - n for n in completed]).tolist()
        result["backlog_by_second"] = backlog
        third = seconds // 3
        growth = median(backlog[-third:]) - median(backlog[:third]) if third else 0
        # Skip the cold first second on multi-second windows so steady-state pipeline fill
        # (`rate * mean_latency`) does not falsely fail short probes or higher latency budgets.
        steady = completed[1:] if seconds >= 3 else completed
        expected = rate * len(steady)
        result["sustained"] = (
            not any(op["unsent"] for op in operations.values())
            and expected - sum(steady) <= max(1, expected // 100)
            and growth <= max(2, math.ceil(rate * 0.005))
        )
    return result


def p99s(window):
    key = "scheduled_ms" if window["target_rps"] is not None else "rpc_ms"
    return {name: window["operations"][name][key]["p99"] for name in OPERATIONS}


def search_capacity(measure, config, closed_rps, step):
    """Bracket each boundary, then verify both sides using full windows shared across budgets."""
    probes, confirmations, bounds = {}, {}, {}

    def passes(window, budget):
        return window["sustained"] and max(p99s(window).values()) <= budget

    def probe(rate, budget):
        if rate not in probes:
            seconds = max(math.ceil(len(MIX) / rate), min(3, config.duration))
            probes[rate] = measure(rate, seconds, scout=True)
        return passes(probes[rate], budget)

    def confirm(rate, budget):
        trials = confirmations.setdefault(rate, [])
        for i in range(3):
            if i == len(trials):
                trials.append(measure(rate, max(config.duration, math.ceil(len(MIX) / rate))))
            if not passes(trials[i], budget):
                return False
        return True

    def narrow(low, high, budget, check):
        while high - low > step:
            mid = low + ((high - low) // (2 * step)) * step
            if check(mid, budget):
                low = mid
            else:
                high = mid
        return low, high

    verified = 0
    for budget in sorted(config.p99_budget):
        low = verified
        high = max(low + step, math.ceil(closed_rps / step) * step)
        while probe(high, budget):
            low, high = high, high * 2
        low, high = narrow(low, high, budget, probe)

        # A noisy short probe may place the boundary on either side of the real one.
        # Restore the confirmation bracket so `low` has 3 passes (or 0) and `high` has >= 1 failure.
        if low > verified and not confirm(low, budget):
            high, low = low, verified
        else:
            while confirm(high, budget):
                low, high = high, high + max(step, high - low) * 2
        low, high = narrow(low, high, budget, confirm)
        verified = low
        bounds[str(budget)] = {
            "max_rps": low,
            "next_rps": high,
            "p99_ms": {op: max(p99s(t)[op] for t in confirmations[low]) for op in OPERATIONS} if low else None,
        }
    return {"step": step, "bounds": bounds, "probes": probes, "confirmations": confirmations}


def benchmark(measure, config, previous=None):
    closed = measure(None, config.duration)
    result = {"closed": closed}
    if config.rate is not None:
        result["fixed"] = measure(config.rate, config.duration)
    if config.capacity:
        if closed["sustained"]:
            step = previous["capacity"]["step"] if previous else max(1, round(closed["rps"] / 100))
            result["capacity"] = search_capacity(measure, config, closed["rps"], step)
        else:
            step = previous["capacity"]["step"] if previous else 1
            bounds = {str(b): {"max_rps": 0, "next_rps": step, "p99_ms": None} for b in sorted(config.p99_budget)}
            result["capacity"] = {"step": step, "bounds": bounds, "probes": {}, "confirmations": {}}
    return result
