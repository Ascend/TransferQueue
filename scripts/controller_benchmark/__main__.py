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

"""Run Controller regression benchmarks from a TransferQueue checkout."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from . import OPERATIONS, WORKLOAD_VERSION, Config, available_cpus
from .results import benchmark, p99s


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="python -m scripts.controller_benchmark", description=__doc__, argument_default=argparse.SUPPRESS
    )
    parser.add_argument("--output", type=Path, default=None, help="save the configuration and measurements as JSON")
    parser.add_argument("--baseline", type=Path, default=None, help="rerun a saved configuration and print changes")
    parser.add_argument("--controller", choices=["python", "rust", "both"], help="default: python")
    parser.add_argument("--clients", type=int, nargs="+", help="connections per case (default: 32)")
    parser.add_argument("--duration", type=int, help="seconds per measurement (default: 10)")
    parser.add_argument("--warmup", type=int, help="warmup seconds per measurement (default: 3)")
    parser.add_argument("--drivers", type=int, help="load generator processes (default: auto, up to 8)")
    data = parser.add_argument_group("metadata")
    data.add_argument("--samples", type=int, help="active samples (default: 4096)")
    data.add_argument(
        "--index-span", type=int, nargs="+", help="exclusive upper bounds (default: samples and 64x samples)"
    )
    data.add_argument("--fields", type=int, help="fields per sample (default: 16)")
    data.add_argument("--request-fields", type=int, help="fields per Fetch and Notify (default: up to 6)")
    data.add_argument("--batch-size", type=int, help="samples per request (default: up to 32)")
    modes = parser.add_argument_group("additional measurements after closed-loop")
    modes.add_argument("--rate", type=int, help="fixed total requests per second")
    modes.add_argument("--capacity", action="store_true", help="search for sustainable rates")
    modes.add_argument("--p99-budget", nargs="+", type=int, help="capacity budgets in ms (default: 25 50)")
    args = vars(parser.parse_args(argv))
    output = args.pop("output")
    path = args.pop("baseline")
    if path and args:
        parser.error("--baseline reuses all workload options. Only --output may be added.")
    if output and output.exists():
        parser.error(f"{output} already exists. Choose another --output to preserve previous runs.")
    try:
        if path:
            baseline = json.loads(path.read_text())
            config = validate_baseline(baseline)
        else:
            config = Config(**args)
            baseline = None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Invalid configuration or baseline: {exc}")
    return config, baseline, output


def valid(row):
    return (
        row["closed"]["sustained"]
        and ("fixed" not in row or row["fixed"]["sustained"])
        and ("capacity" not in row or all(b["max_rps"] > 0 for b in row["capacity"]["bounds"].values()))
    )


def validate_baseline(data):
    if data["workload_version"] != WORKLOAD_VERSION:
        raise ValueError("Workload version differs")
    if not {"cpu", "arch", "placement", "pinned", "revision"}.issubset(data["environment"]):
        raise ValueError("Missing baseline environment")
    config = Config(**data["config"])
    if data["config"] != asdict(config):
        raise ValueError("Incomplete workload configuration")
    for case, row in zip(config.cases(), data["results"], strict=True):
        if case != (row["controller"], row["clients"], row["index_span"]) or not valid(row):
            raise ValueError(f"Missing or invalid baseline case {case}")
        if ("capacity" in row) != config.capacity or ("fixed" in row) != (config.rate is not None):
            raise ValueError("Measurements differ from the saved configuration")
        if row["closed"]["target_rps"] is not None or row.get("fixed", {}).get("target_rps") != config.rate:
            raise ValueError("Unexpected target rate")
        for mode in ("closed", "fixed"):
            if mode in row:
                if row[mode]["rps"] <= 0 or min(p99s(row[mode]).values()) <= 0:
                    raise ValueError("Invalid timing in baseline")
        if config.capacity:
            capacity = row["capacity"]
            if type(capacity["step"]) is not int or capacity["step"] < 1:
                raise ValueError("Invalid capacity step")
            if set(capacity["bounds"]) != set(map(str, config.p99_budget)):
                raise ValueError("Invalid capacity grid or missing budgets")
    return config


def cpu_model(cpuinfo=Path("/proc/cpuinfo")):
    if cpuinfo.exists():
        fields = {}
        for line in cpuinfo.read_text().splitlines():
            if ":" not in line:
                if fields:
                    break
                continue
            key, value = (part.strip() for part in line.split(":", 1))
            fields.setdefault(key, value)
        for key in ("model name", "Model", "Hardware"):
            if fields.get(key):
                return fields[key]
        arm_ids = [
            fields[k]
            for k in ("CPU implementer", "CPU architecture", "CPU variant", "CPU part", "CPU revision")
            if k in fields
        ]
        if arm_ids:
            return " ".join(arm_ids)
    return platform.processor() or platform.machine()


def git_revision(root):
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False
    return revision, dirty


def format_revision(env):
    return f"{env['revision'][:8]}{'-dirty' if env.get('dirty') else ''}"


def environment(config, cpus, root=None):
    import ray
    import torch
    import zmq

    revision, dirty = git_revision(root or Path(__file__).resolve().parents[2])
    env = {
        "cpu": cpu_model(),
        "arch": platform.machine(),
        "placement": cpus or available_cpus(),
        "pinned": bool(cpus),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ray": ray.__version__,
        "pyzmq": zmq.__version__,
        "revision": revision,
        "dirty": dirty,
    }
    if config.controller != "python":
        from transfer_queue import _controller_engine

        env["native_sha256"] = hashlib.sha256(Path(_controller_engine.__file__).read_bytes()).hexdigest()
    return env


def metric(value, old):
    if value is None:
        return "N/A"
    delta = f" ({value / old - 1:+.1%})" if old else ""
    return f"{value:.2f}{delta}"


def report(row, previous):
    def latency(values, old):
        return "  ".join(f"{name} {metric(values[name], old.get(name))}" for name in OPERATIONS)

    for mode in ("closed", "fixed"):
        if mode not in row:
            continue
        window = row[mode]
        old = previous[mode] if previous else {}
        rate = metric(window["rps"], old.get("rps"))
        label = "closed RPC" if mode == "closed" else f"fixed @{window['target_rps']} scheduled"
        delays = latency(p99s(window), p99s(old) if old else {})
        status = "" if window["sustained"] else " UNSUSTAINED"
        print(f"  {label}  {rate} req/s  p99 ms  {delays}{status}")
        if max(window["driver_cpu_pct"]) > 95:
            print("  Warning: a load generator is near saturation. Check --drivers before interpreting throughput.")
    if "capacity" in row:
        for budget, bound in row["capacity"]["bounds"].items():
            old = previous["capacity"]["bounds"][budget]["max_rps"] if previous else None
            rate = metric(bound["max_rps"], old)
            delays = latency(bound["p99_ms"], {}) if bound["p99_ms"] else "no confirmed rate"
            print(f"  capacity @{budget} ms  {rate} req/s  scheduled p99 ms  {delays}")


def main(argv=None):
    config, baseline, output = parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    if Path.cwd().resolve() != root:
        raise SystemExit("Run from the root of the TransferQueue checkout")
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TQ_PRE_ALLOC_SAMPLE_NUM="1",
        CUDA_VISIBLE_DEVICES="",
        RAY_USAGE_STATS_ENABLED="0",
        PYTHONPATH=os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")])),
    )
    import ray

    import transfer_queue

    from .runner import controller_case, placement

    if Path(transfer_queue.__file__).resolve().parent.parent != root:
        raise SystemExit(f"Unexpected TransferQueue import from {transfer_queue.__file__}")
    cpus = placement(config.drivers)
    env = environment(config, cpus, root=root)
    if baseline:
        old = baseline["environment"]
        if any(old[k] != env[k] for k in ("arch", "cpu", "placement", "pinned")):
            raise SystemExit("CPU model or placement differs. Rerun the baseline on this machine.")
        print(f"Changes relative to {format_revision(old)}")
    print(
        f"Testing {format_revision(env)} with {config.drivers} drivers, CPU placement: {cpus or 'shared'}", flush=True
    )
    results = []
    with tempfile.TemporaryDirectory(prefix="tq", dir="/tmp") as tmp:
        os.environ["RAY_TMPDIR"] = tmp
        ray.init(
            address="local", num_cpus=2, include_dashboard=False, log_to_driver=False, object_store_memory=100 * 1024**2
        )
        try:
            for i, (backend, clients, span) in enumerate(config.cases()):
                previous = baseline["results"][i] if baseline else None
                print(f"{backend}  clients={clients}  index_span={span}", flush=True)
                with controller_case(config, backend, clients, span, cpus) as (allocated, measure):
                    row = {"controller": backend, "clients": clients, "index_span": span, "allocated_rows": allocated}
                    if allocated is not None and allocated != span:
                        print(f"  Python allocated {allocated} rows for {config.samples} active samples", flush=True)
                    row.update(benchmark(measure, config, previous))
                report(row, previous)
                results.append(row)
        finally:
            ray.shutdown()

    if output:
        data = {"workload_version": WORKLOAD_VERSION, "config": asdict(config), "environment": env, "results": results}
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as file:
            json.dump(data, file, indent=2, allow_nan=False)
            file.write("\n")
        print(f"Saved {output}")
    return 0 if all(valid(row) for row in results) else 1


if __name__ == "__main__":
    sys.exit(main())
