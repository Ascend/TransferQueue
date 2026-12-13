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

"""Measure SimpleStorage over loopback TCP. Run without workload options for two GET tables."""

import argparse
import json
import math
from contextlib import nullcontext
from itertools import product
from pathlib import Path

import torch

import transfer_queue

from .matrix import Workload, run


def workloads(args):
    """Use the same workload and runner for the two default comparisons and custom grids."""
    if args.default_tables:
        # The two tables share the 16-row, 4 MiB measurement.
        sizes = [(16, kib) for kib in (64, 256, 1024, 4096, 16384)] + [(64, 4096), (256, 4096)]
    else:
        sizes = product(args.rows, args.cell_kib or args.total_kib or [4096])
    for op, layout, fields, (rows, kib) in product(args.op, args.layout, args.fields, sizes):
        if layout == "ragged" and rows < 2:
            raise ValueError("ragged requires at least two rows")
        if layout == "mixed" and fields < 2:
            raise ValueError("mixed requires at least two fields")
        if not math.isfinite(kib * 1024) or kib <= 0 or kib * 1024 % 1:
            raise ValueError("sizes must be positive whole numbers of bytes")
        size = int(kib * 1024)
        step = 1 if layout == "text" else getattr(torch, args.dtype).itemsize
        if layout == "ragged":
            step *= 2
        if args.cell_kib:
            if size % step:
                raise ValueError("cell size must fit whole elements, with an even element count for ragged")
            cell = size
        else:
            cell = size // (rows * fields * step) * step
            if not cell:
                raise ValueError("total size too small for the requested rows, fields and dtype")
        for block in args.block_rows if layout == "blocks" else [rows]:
            yield Workload(op, layout, rows, fields, cell, block, args.dtype, None if args.cell_kib else size)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m scripts.storage_benchmark", description=__doc__)
    grid = parser.add_argument_group("Workload", "Lists run every combination. Choose a total size or a cell size.")
    grid.add_argument("--rows", type=int, nargs="+", help="rows per batch (16)")
    grid.add_argument("--fields", type=int, nargs="+", help="columns per row (2)")
    size = grid.add_mutually_exclusive_group()
    size.add_argument("--total-kib", type=float, nargs="+", help="target KiB per batch across all fields (4096)")
    size.add_argument("--cell-kib", type=float, nargs="+", help="mean KiB per row in one field")
    grid.add_argument(
        "--layout",
        choices=["regular", "reverse", "nested", "ragged", "blocks", "text", "mixed"],
        nargs="+",
        metavar="LAYOUT",
        help="regular (default), reverse, nested, ragged, blocks, text or mixed",
    )
    grid.add_argument("--dtype", choices=["float32", "bfloat16", "int64"], help="tensor element type (float32)")
    grid.add_argument(
        "--op",
        choices=["get", "put", "cycle"],
        nargs="+",
        metavar="OP",
        help="get (default), put or cycle (write then read)",
    )
    grid.add_argument("--block-rows", type=int, nargs="+", help="rows per PUT for layout blocks (1)")
    grid.add_argument("--clients", type=int, nargs="+", help="concurrent processes sharing one storage unit (1)")
    timing = parser.add_argument_group("Measurement")
    timing.add_argument("--warmup", type=int, default=5, help="untimed iterations per client after verification (5)")
    timing.add_argument("--iterations", type=int, default=100, help="timed iterations per client in each round (100)")
    timing.add_argument("--rounds", type=int, default=1, help="repeat setup, warmup and timing per combination (1)")
    timing.add_argument("--output", type=Path, help="save to a new .jsonl file (streaming) or .json report")
    args = parser.parse_args(argv)
    args.default_tables = not any(
        (
            args.rows,
            args.fields,
            args.total_kib,
            args.cell_kib,
            args.layout,
            args.dtype,
            args.op,
            args.clients,
            args.block_rows,
        )
    )
    args.rows = args.rows or [16]
    args.fields = args.fields or [2]
    args.layout = args.layout or ["regular"]
    args.op = args.op or ["get"]
    args.dtype = args.dtype or "float32"
    args.clients = args.clients or [1]
    if args.block_rows and "blocks" not in args.layout:
        parser.error("--block-rows requires --layout blocks")
    args.block_rows = args.block_rows or [1]
    if (
        min(*args.rows, *args.fields, *args.clients, *args.block_rows, args.iterations, args.rounds) < 1
        or args.warmup < 0
    ):
        parser.error("counts must be positive and warmup nonnegative")
    if args.output:
        if args.output.suffix not in (".json", ".jsonl"):
            parser.error("--output expects .json or .jsonl")
        if args.output.exists():
            parser.error(f"{args.output} already exists")
    try:
        args.cases = list(workloads(args))
    except ValueError as exc:
        parser.error(str(exc))
    return args


def format_size(nbytes):
    for scale, unit in [(2**20, "MiB"), (1024, "KiB")]:
        if nbytes >= scale:
            return f"{nbytes / scale:.5g} {unit}"
    return f"{nbytes} B"


def print_tables(results):
    for title, rows in (
        ("1. How does payload size affect a GET of 16 rows?", [r for r in results if r["rows"] == 16]),
        ("2. How does row count affect a 4 MiB GET?", [r for r in results if r["payload_bytes"] == 4 * 2**20]),
    ):
        print(f"\n{title}")
        print("Round    Total/GET   Rows    Tensor size  Frames  Worker p50  Client p50")
        for row in rows:
            get = row["get"]
            print(
                f"{row['round']:>5} {format_size(row['payload_bytes']):>12} {row['rows']:>6} "
                f"{format_size(row['cell_bytes']):>14} {get['response_frames']:>7} "
                f"{get['worker']['p50_ms']:>8.3f} ms {get['rpc']['p50_ms']:>8.3f} ms"
            )


def print_case(row):
    block = f" block_rows={row['block_rows']}" if row["layout"] == "blocks" else ""
    print(
        f"{row['op']} {row['layout']}{block} rows={row['rows']} fields={row['fields']} "
        f"cell={format_size(row['cell_bytes'])} total={format_size(row['payload_bytes'])} "
        f"clients={row['clients']} round={row['round']} | {row['mib_per_s']:.1f} MiB/s"
    )
    for op in ("put", "get"):
        if op in row:
            result = row[op]
            worker, rpc = result["worker"], result["rpc"]
            print(
                f"  {op.upper()} frames={result['response_frames']} | p50/p99 ms | "
                f"worker {worker['p50_ms']:.3f}/{worker['p99_ms']:.3f} | "
                f"client {rpc['p50_ms']:.3f}/{rpc['p99_ms']:.3f}",
                flush=True,
            )


def main(argv=None):
    args = parse_args(argv)
    print(f"TransferQueue source | {transfer_queue.__file__}")
    count = len(args.cases) * len(args.clients) * args.rounds
    print(f"SimpleStorage | TCP loopback | 1 storage unit | {args.dtype} | {count} measurements")
    print(f"Per client per round | warmup={args.warmup} | measured={args.iterations}")
    if args.default_tables:
        print("GET | 1 client | 2 fields | Worker ends at reply enqueue. Client covers the round trip. p50 = median.")
    results = []
    with args.output.open("x") if args.output else nullcontext() as output:
        for index, row in enumerate(run(args)):
            if index == 0:
                print(f"PyTorch CPU threads | worker {row['worker_torch_threads']} | 1 per client")
            if args.default_tables or (args.output and args.output.suffix == ".json"):
                results.append(row)
            if output and args.output.suffix == ".jsonl":
                print(json.dumps(row), file=output, flush=True)
            if not args.default_tables:
                print_case(row)
        if output and args.output.suffix == ".json":
            json.dump({"results": results}, output, indent=2)
            output.write("\n")
    if args.default_tables:
        print_tables(results)
    if args.output:
        print(f"Saved results to {args.output}")
    else:
        print("\nUse --output results.jsonl for all metrics.")


if __name__ == "__main__":
    main()
