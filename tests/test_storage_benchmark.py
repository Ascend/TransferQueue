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

"""Check the CLI, default GET tables and timing boundaries."""

import json
from types import SimpleNamespace

import pytest
import torch

from scripts.storage_benchmark import __main__ as bench
from scripts.storage_benchmark import client
from transfer_queue.storage.payload_transfer import Operation


@pytest.mark.parametrize(
    "options",
    [
        "--iterations 0",
        "--warmup -1",
        "--total-kib 0",
        "--rows 0",
        "--fields 0",
        "--cell-kib nan",
        "--cell-kib 1 --total-kib 2",
        "--total-kib 1 --rows 16 256 --fields 2",
        "--cell-kib 0.00390625 --layout ragged",
        "--block-rows 1 --layout regular",
        "--output results.csv",
    ],
)
def test_invalid_workloads_fail_before_startup(options):
    with pytest.raises(SystemExit):
        bench.parse_args(options.split())


def test_existing_output_is_preserved(tmp_path):
    output = tmp_path / "results.jsonl"
    output.write_text("previous run")
    with pytest.raises(SystemExit):
        bench.main(["--output", str(output)])
    assert output.read_text() == "previous run"


def test_default_tables_share_one_reference(tmp_path, capsys):
    path = tmp_path / "results.json"
    bench.main(["--warmup", "0", "--iterations", "2", "--output", str(path)])
    results = json.loads(path.read_text())["results"]
    assert [(r["rows"], r["payload_bytes"] // 1024) for r in results] == [
        (16, kib) for kib in (64, 256, 1024, 4096, 16384)
    ] + [(64, 4096), (256, 4096)]
    assert all(r["get"]["count"] == 2 and r["fields"] == 2 and r["clients"] == 1 for r in results)
    output = capsys.readouterr().out
    assert output.count("Worker p50") == 2
    reference = [line for line in output.splitlines() if "128 KiB" in line]
    assert len(reference) == 2 and reference[0] == reference[1]


def test_fixed_total_and_fixed_cell_have_different_scaling():
    common = "--rows 16 64 --fields 2".split()
    fixed = bench.parse_args([*common, "--total-kib", "4096"])
    growing = bench.parse_args([*common, "--cell-kib", "128"])
    assert [case.cell_bytes for case in fixed.cases] == [128 * 1024, 32 * 1024]
    assert [case.cell_bytes for case in growing.cases] == [128 * 1024, 128 * 1024]
    assert all(case.target_total_bytes is None for case in growing.cases)
    assert [case.layout for case in bench.parse_args(["--rows", "8"]).cases] == ["regular"]


def test_total_rounds_down_to_aligned_cells():
    args = bench.parse_args("--rows 3 --fields 2 --total-kib 2 --layout regular ragged text".split())
    assert [case.cell_bytes for case in args.cases] == [340, 336, 341]
    assert all(case.target_total_bytes == 2048 for case in args.cases)


@pytest.mark.asyncio
async def test_rpc_measurement_excludes_setup_and_warmup(monkeypatch):
    case = bench.parse_args("--rows 2 --fields 1 --cell-kib 1 --layout reverse".split()).cases[0]
    calls = []
    stored = {}

    async def request(peer, header, *, send=None):
        calls.append(header.operation)
        if header.operation == Operation.PUT:
            assert header.params["global_indexes"] == [0, 1]
            stored.update(send)
            return
        assert header.params["global_indexes"] == [1, 0]
        return SimpleNamespace(payload={"f0": list(reversed(stored["f0"].unbind()))})

    monkeypatch.setattr(client, "_barrier", SimpleNamespace(wait=lambda: None), raising=False)
    ticks = iter([0, 1, 3, 5, 6, 7, 9, 12, 13, 14])
    monkeypatch.setattr(client, "perf_counter_ns", lambda: next(ticks))
    _, _, latencies, cycles = await client.exercise(SimpleNamespace(request=request), None, case, 0, 1, 2)
    assert latencies == {"GET": [2, 3], "PUT": []}
    assert cycles == [5, 6]
    assert calls == [Operation.PUT] + [Operation.GET] * 4
    with pytest.raises(ValueError, match="Incorrect GET"):
        client.verify({"f0": [torch.zeros(1)]}, {"f0": [torch.ones(1)]})


def test_loopback_get_size_sweep(tmp_path):
    path = tmp_path / "results.jsonl"
    bench.main(
        [
            *"--total-kib 8 128 --layout regular reverse nested ragged --rows 4 --warmup 0 --iterations 2".split(),
            "--output",
            str(path),
        ]
    )
    results = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["layout"], r["payload_bytes"]) for r in results] == [
        (layout, kib * 1024) for layout in ("regular", "reverse", "nested", "ragged") for kib in (8, 128)
    ]
    for row in results:
        cell = row["payload_bytes"] // (row["fields"] * row["rows"])
        assert row["max_cell_bytes"] == (cell * 3 // 2 if row["layout"] == "ragged" else cell)
        assert row["get"]["response_frames"] > 0
        assert row["get"]["count"] == 2
        assert row["mib_per_s"] * row["seconds"] == pytest.approx(2 * row["payload_bytes"] / 2**20)
