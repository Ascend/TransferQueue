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

from threading import Barrier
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


def test_default_tables_share_one_reference():
    args = bench.parse_args(["--warmup", "0", "--iterations", "2"])
    assert args.default_tables
    assert [(c.rows, c.target_total_bytes // 1024) for c in args.cases] == [
        (16, kib) for kib in (64, 256, 1024, 4096, 16384)
    ] + [(64, 4096), (256, 4096)]
    assert all(c.op == "get" and c.fields == 2 for c in args.cases)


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
async def test_rpc_measurement_excludes_setup_and_warmup():
    case = bench.parse_args("--rows 2 --fields 1 --cell-kib 1 --layout reverse".split()).cases[0]
    calls = []
    stored = {}

    async def request(peer, header, *, send=None):
        calls.append(header.operation)
        if header.operation == Operation.PUT:
            assert header.params["global_indexes"] == [0, 1]
            stored.update(send.fields)
            return
        assert header.params["global_indexes"] == [1, 0]
        return SimpleNamespace(payload={"f0": list(reversed(stored["f0"].unbind()))})

    _, _, latencies, cycles = await client.exercise(SimpleNamespace(request=request), None, case, 0, 1, 2, Barrier(1))
    assert len(latencies["GET"]) == len(cycles) == 2
    assert not latencies["PUT"]
    assert calls == [Operation.PUT] + [Operation.GET] * 4


def test_verification_rejects_incorrect_rows():
    with pytest.raises(ValueError, match="Incorrect GET"):
        client.verify({"f0": [torch.zeros(1)]}, {"f0": [torch.ones(1)]})
