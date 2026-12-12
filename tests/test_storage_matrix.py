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

"""Test the workload grid and aggregation across independent ZMQ clients."""

import json

import pytest
import torch

from scripts.storage_benchmark import __main__ as bench
from scripts.storage_benchmark import client, matrix
from transfer_queue.utils.serial_utils import decode, encode


@pytest.mark.parametrize("layout", ["regular", "reverse", "nested", "ragged", "blocks", "text", "mixed"])
def test_manager_selection_and_put_layout(layout):
    case = matrix.Workload("get", layout, 5, 2, 128, 2 if layout == "blocks" else 5, "bfloat16")
    writes, read, expected = client.prepare(case, 1)
    assert len(writes) == case.puts == (3 if layout == "blocks" else 1)
    assert [i for h, _ in writes for i in h.params["global_indexes"]] == list(range(5, 10))
    assert read.params["global_indexes"] == (list(range(9, 4, -1)) if layout == "reverse" else list(range(5, 10)))
    rows = {"f0": [], "f1": []}
    for header, fields in writes:
        frames = encode(fields)
        count = len(header.params["global_indexes"])
        tensors = {"text": 0, "mixed": 1}.get(layout, 2)
        assert len(frames) == 1 + tensors * (count if layout in ("nested", "ragged") else 1)
        for key, values in decode(frames).items():
            rows[key].extend(values)
    for name, values in rows.items():
        if layout == "reverse":
            values.reverse()
        if isinstance(values[0], str):
            assert values == expected[name]
            assert all(len(t.encode()) == 128 for t in values)
        else:
            torch.testing.assert_close(values, expected[name])
            assert all(t.dtype == torch.bfloat16 for t in values)
            assert [t.nbytes for t in values] == ([64, 192, 64, 192, 128] if layout == "ragged" else [128] * 5)


def test_grid_varies_block_size_only_for_block_layout():
    cases = bench.parse_args(
        ("--layout regular blocks --op put cycle --rows 4 8 --fields 1 2 --block-rows 1 4 --cell-kib 0.25 64").split()
    ).cases
    assert len(set(cases)) == 2 * 2 * 2 * 2 * 3
    assert {c.cell_bytes for c in cases} == {256, 65536}
    assert all(c.puts == 1 for c in cases if c.layout == "regular")


@pytest.mark.parametrize(
    "options",
    [
        ["--layout", "mixed", "--fields", "1"],
        ["--layout", "ragged", "--rows", "1"],
        ["--cell-kib", "0.001"],
        ["--clients", "0"],
        ["--rounds", "0"],
        ["--layout", "blocks", "--block-rows", "0"],
    ],
)
def test_reject_invalid_matrix(options, tmp_path):
    with pytest.raises(SystemExit):
        bench.parse_args(["--output", str(tmp_path / "out.jsonl"), *options])


def test_two_clients_block_writes_and_get_timings(tmp_path):
    path = tmp_path / "matrix.jsonl"
    bench.main(
        [
            *"--op cycle --rows 5 --fields 2 --layout blocks mixed text --block-rows 2".split(),
            *"--clients 2 --cell-kib 1 --warmup 1 --iterations 3 --rounds 2".split(),
            "--output",
            str(path),
        ]
    )
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 6
    assert {(r["layout"], r["round"]) for r in records} == {
        (layout, trial) for layout in ("blocks", "mixed", "text") for trial in (1, 2)
    }
    for record in records:
        writes = 3 if record["layout"] == "blocks" else 1
        assert record["get"]["count"] == 6
        assert record["put"]["count"] == writes * 6
        assert record["ops_per_s"] * record["seconds"] == pytest.approx((writes + 1) * 6)
        assert record["mib_per_s"] * record["seconds"] == pytest.approx(6 * 2 * 5 * 2 / 1024)
        assert record["get"]["response_frames"] > 0
        assert record["source"]
        assert record["rss_peak_mib"] >= record["rss_start_mib"] > 0
        for op in ("put", "get"):
            for side in ("rpc", "worker"):
                latency = record[op][side]
                assert 0 < latency["p50_ms"] <= latency["p95_ms"] <= latency["p99_ms"]
