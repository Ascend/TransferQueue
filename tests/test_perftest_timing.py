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

"""Check the throughput benchmark's timing boundaries without starting a Ray cluster."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.performance_test import perftest


def test_actor_timing_excludes_result_release(monkeypatch):
    """A slow destructor must only affect the time observed outside the reader."""
    now = 0

    def put(**kwargs):
        nonlocal now
        now += 2

    class Batch:
        def __del__(self):
            nonlocal now
            now += 10

    def get(**kwargs):
        nonlocal now
        now += 3
        return Batch()

    monkeypatch.setattr(perftest, "time", SimpleNamespace(perf_counter=lambda: now))
    monkeypatch.setattr(perftest.tq, "kv_batch_put", put)
    monkeypatch.setattr(perftest.tq, "kv_batch_get", get)
    actor = perftest.TQClientActor.__ray_metadata__.modified_class({})

    assert actor.put("train") == 2
    assert actor.get_data("train", ["key"]) == 3
    assert now == 15


def test_throughput_uses_actor_durations_and_keeps_driver_times(monkeypatch):
    """Count only the two actor durations in the round-trip throughput."""
    monkeypatch.setattr(perftest.TQThroughputTester, "_initialize_clients", lambda self: None)
    tester = perftest.TQThroughputTester(
        backend_config_path=str(Path(perftest.__file__).with_name("perftest_config.yaml")),
        device="cpu",
        global_batch_size=1,
        field_num=1,
        seq_len=1,
        num_test_iterations=1,
        head_node_ip="127.0.0.1",
    )
    tester.writer = Mock()
    tester.reader = Mock()
    tester.total_data_size_gb = 1
    tester.writer.put.remote.return_value = 2
    tester.reader.get_data.remote.return_value = 4
    monkeypatch.setattr(perftest, "ray", SimpleNamespace(get=lambda value: value))
    ticks = iter([0, 3, 10, 25])
    monkeypatch.setattr(perftest, "time", SimpleNamespace(perf_counter=lambda: next(ticks), sleep=lambda _: None))

    result = tester.run_throughput_test(skip_dataset_create=True)
    assert (result["put_time"], result["get_time"]) == (2, 4)
    assert (result["driver_put_time"], result["driver_get_time"]) == (3, 15)
    assert result["put_gbit_per_sec"] == 4
    assert result["get_gbit_per_sec"] == 2
    assert result["total_gbit_per_sec"] == 16 / 6
