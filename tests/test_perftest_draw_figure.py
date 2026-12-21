# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Unit tests for scripts/performance_test/draw_figure.py."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("pandas")


def _load_draw_figure():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "performance_test" / "draw_figure.py"
    spec = importlib.util.spec_from_file_location("tq_draw_figure", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_csv(
    path: Path,
    *,
    label: str,
    workload: str,
    size_label: str,
    size_gb: float,
    puts: list[float],
    gets: list[float],
    group: str = "",
) -> None:
    fieldnames = [
        "label",
        "workload",
        "size_label",
        "group",
        "backend",
        "device",
        "total_data_size_gb",
        "put_time",
        "get_time",
        "put_gbit_per_sec",
        "get_gbit_per_sec",
        "total_gbit_per_sec",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for pg, gg in zip(puts, gets, strict=True):
            pt = (size_gb * 8) / pg
            gt = (size_gb * 8) / gg
            tg = (size_gb * 16) / (pt + gt)
            writer.writerow(
                {
                    "label": label,
                    "workload": workload,
                    "size_label": size_label,
                    "group": group,
                    "backend": label,
                    "device": "cpu",
                    "total_data_size_gb": size_gb,
                    "put_time": pt,
                    "get_time": gt,
                    "put_gbit_per_sec": pg,
                    "get_gbit_per_sec": gg,
                    "total_gbit_per_sec": tg,
                }
            )


def test_load_results_drops_worst_and_validates_columns(tmp_path):
    mod = _load_draw_figure()
    _write_csv(
        tmp_path / "run.csv",
        label="SimpleStorage (ZMQ)",
        workload="Simple",
        size_label="Small",
        size_gb=0.28125,
        puts=[10.0, 20.0, 22.0, 24.0],
        gets=[8.0, 14.0, 15.0, 16.0],
    )
    df = mod.load_results(tmp_path, drop_worst=1)
    assert len(df) == 3
    assert df["put_gbit_per_sec"].min() == pytest.approx(20.0)

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "bad.csv").write_text("backend,total_gbit_per_sec\nSimpleStorage,10.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        mod.load_results(bad_dir)


def test_draw_figure_cli_renders_multi_workload_and_compare(tmp_path, monkeypatch, capsys):
    mod = _load_draw_figure()
    for wk in ("Simple", "Complex"):
        for grp, sz, gb in (
            ("Single Client", "Medium", 7.5),
            ("4 Clients", "4x Large", 219.7),
            ("4 Clients", "4x Medium", 30.0),
        ):
            _write_csv(
                tmp_path / f"zmq_{wk}_{sz}.csv",
                label="SimpleStorage (ZMQ)",
                workload=wk,
                size_label=sz,
                size_gb=gb,
                puts=[30.0, 35.0, 36.0],
                gets=[12.0, 13.0, 14.0],
                group=grp,
            )
            _write_csv(
                tmp_path / f"mc_{wk}_{sz}.csv",
                label="SimpleStorage (MooncakeTE RDMA)",
                workload=wk,
                size_label=sz,
                size_gb=gb,
                puts=[180.0, 200.0, 210.0],
                gets=[15.0, 16.0, 17.0],
                group=grp,
            )

    monkeypatch.setattr(
        "sys.argv",
        [
            "draw_figure.py",
            "--results_dir",
            str(tmp_path),
            "--drop_worst",
            "1",
            "--output_name",
            "out_cmp",
            "--compare",
            "SimpleStorage (ZMQ)",
            "SimpleStorage (MooncakeTE RDMA)",
        ],
    )
    mod.main()
    assert (tmp_path / "out_cmp.png").exists()
    assert (tmp_path / "out_cmp.pdf").exists()
    captured = capsys.readouterr().out
    assert "| Workload | Group | Size | Backend | PUT (Gbps) | GET (Gbps) | Total (Gbps) |" in captured
    assert "SimpleStorage (MooncakeTE RDMA)" in captured
    assert captured.index("4x Medium") < captured.index("4x Large")

    monkeypatch.setattr(
        "sys.argv",
        ["draw_figure.py", "--results_dir", str(tmp_path), "--compare", "MissingBackend", "SimpleStorage (ZMQ)"],
    )
    with pytest.raises(ValueError, match="--compare label"):
        mod.main()
