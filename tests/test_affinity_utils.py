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

from __future__ import annotations

import errno
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from transfer_queue.storage import simple_storage
from transfer_queue.storage.bootstrap import simple_storage_bootstrap
from transfer_queue.storage.payload_transfer.base import PayloadPeerInfo
from transfer_queue.utils import affinity_utils as au
from transfer_queue.utils.affinity_utils import (
    LocalAffinityPlan,
    apply_numa_affinity,
    discover_numa_cpus,
    parse_cpu_list,
    plan_storage_unit_affinity,
    resolve_affinity_enabled,
)


def test_parse_cpu_list():
    assert parse_cpu_list("0-3,8,10-11") == frozenset({0, 1, 2, 3, 8, 10, 11})
    assert parse_cpu_list(" 4 , 6-7 ") == frozenset({4, 6, 7})
    with pytest.raises(ValueError, match="Invalid CPU range"):
        parse_cpu_list("5-2")


def test_discover_numa_cpus(tmp_path: Path):
    (tmp_path / "node0").mkdir()
    (tmp_path / "node0" / "cpulist").write_text("0-3\n", encoding="utf-8")
    (tmp_path / "node2").mkdir()
    (tmp_path / "node2" / "cpulist").write_text("8-11\n", encoding="utf-8")
    (tmp_path / "node10").mkdir()
    (tmp_path / "node10" / "cpulist").write_text("12-15\n", encoding="utf-8")
    (tmp_path / "node_ignored").mkdir()
    (tmp_path / "node3").mkdir()
    (tmp_path / "node3" / "cpulist").write_text("bad-range\n", encoding="utf-8")

    discovered = discover_numa_cpus(sys_node_root=tmp_path)
    assert list(discovered.keys()) == [0, 2, 10]
    assert discovered[0] == frozenset(range(0, 4))
    assert discovered[2] == frozenset(range(8, 12))
    assert discovered[10] == frozenset(range(12, 16))

    fallback = discover_numa_cpus(sys_node_root=tmp_path / "missing")
    assert set(fallback.keys()) == {0}
    assert len(fallback[0]) >= 1


def test_plan_storage_unit_affinity_spreads_and_respects_cpuset():
    numa_map = {0: frozenset(range(0, 8)), 1: frozenset(range(8, 16))}

    plans = [
        plan_storage_unit_affinity(
            local_rank=rank,
            local_world_size=4,
            numa_cpus=numa_map,
            allowed_cpus=frozenset(range(0, 16)),
        )
        for rank in range(4)
    ]
    assert [p.numa_node for p in plans] == [0, 1, 0, 1]
    assert plans[0].cpu_set == frozenset(range(0, 8))
    assert plans[1].cpu_set == frozenset(range(8, 16))

    # Container cpuset restricted to 4 cores on NUMA 1: never escapes container cpuset.
    restricted = plan_storage_unit_affinity(
        local_rank=0,
        local_world_size=2,
        numa_cpus=numa_map,
        allowed_cpus=frozenset({10, 11, 12, 13}),
    )
    assert restricted.numa_node == 1
    assert restricted.cpu_set == frozenset({10, 11, 12, 13})

    # Distinct run_ids spread single-unit jobs across NUMA nodes deterministically.
    seen_numas = {
        plan_storage_unit_affinity(
            local_rank=0,
            local_world_size=1,
            run_id=f"run-{i}",
            numa_cpus=numa_map,
            allowed_cpus=frozenset(range(0, 16)),
        ).numa_node
        for i in range(16)
    }
    assert seen_numas == {0, 1}

    with pytest.raises(ValueError, match="local_rank"):
        plan_storage_unit_affinity(local_rank=-1)
    with pytest.raises(ValueError, match="local_world_size"):
        plan_storage_unit_affinity(local_world_size=0)


def test_apply_numa_affinity_linux_guard_and_best_effort(monkeypatch):
    plan = LocalAffinityPlan(numa_node=1, cpu_set=frozenset({4, 5, 6, 7}))
    calls: list[tuple[int, set[int]]] = []

    monkeypatch.setattr(au.os, "sched_setaffinity", lambda pid, cpus: calls.append((pid, set(cpus))), raising=False)

    # Non-Linux must be a strict no-op without calling sched_setaffinity.
    monkeypatch.setattr(au.sys, "platform", "darwin")
    assert apply_numa_affinity(plan) is False
    assert calls == []

    # Linux applies sched_setaffinity.
    monkeypatch.setattr(au.sys, "platform", "linux")
    assert apply_numa_affinity(plan) is True
    assert calls == [(0, {4, 5, 6, 7})]

    # Restricted container OSError degrades gracefully without raising.
    def _deny(_pid, _cpus):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(au.os, "sched_setaffinity", _deny, raising=False)
    assert apply_numa_affinity(plan) is False


def test_resolve_affinity_enabled():
    assert resolve_affinity_enabled(None) is False
    assert resolve_affinity_enabled({}) is False
    assert resolve_affinity_enabled({"enabled": False}) is False
    assert resolve_affinity_enabled({"enabled": True}) is True
    assert resolve_affinity_enabled({"enabled": "true"}) is True
    assert resolve_affinity_enabled({"enabled": "false"}) is False
    assert resolve_affinity_enabled(OmegaConf.create({"enabled": True})) is True
    with pytest.raises(ValueError, match="Invalid affinity.enabled"):
        resolve_affinity_enabled({"enabled": "maybe"})
    with pytest.raises(ValueError, match="Invalid affinity config"):
        resolve_affinity_enabled("true")  # type: ignore[arg-type]


def test_bootstrap_passes_local_rank_per_node(monkeypatch):
    created_configs: list[dict] = []

    class _FakeActorHandle:
        def __init__(self, idx: int):
            self.idx = idx
            self.get_bootstrap_info = SimpleNamespace(remote=lambda: f"ref-{self.idx}")

    class _FakeOptionBuilder:
        def remote(self, config):
            created_configs.append(dict(config))
            return _FakeActorHandle(len(created_configs) - 1)

    class _FakeUnitClass:
        @staticmethod
        def options(**_kwargs):
            return _FakeOptionBuilder()

    strategies = [
        SimpleNamespace(node_id="node-A"),
        SimpleNamespace(node_id="node-B"),
        SimpleNamespace(node_id="node-A"),
        SimpleNamespace(node_id="node-B"),
    ]
    monkeypatch.setattr(
        simple_storage_bootstrap,
        "get_node_round_robin_scheduling_strategies",
        lambda n, required_node_resource=None: strategies[:n],
    )
    monkeypatch.setattr(simple_storage_bootstrap, "SimpleStorageUnit", _FakeUnitClass)
    monkeypatch.setattr(
        simple_storage_bootstrap.ray,
        "get",
        lambda refs: [
            (
                SimpleNamespace(id=f"su-{i}"),
                PayloadPeerInfo(backend="zmq", address=f"tcp://127.0.0.1:{i}"),
            )
            for i in range(len(refs))
        ],
    )

    conf = OmegaConf.create(
        {
            "backend": {
                "storage_backend": "SimpleStorage",
                "SimpleStorage": {
                    "num_data_storage_units": 4,
                    "total_storage_size": 16,
                },
            }
        },
        flags={"allow_objects": True},
    )
    simple_storage_bootstrap.initialize_simple_storage(conf)

    assert [(c["_local_rank"], c["_local_world_size"]) for c in created_configs] == [
        (0, 2),
        (0, 2),
        (1, 2),
        (1, 2),
    ]


def test_simple_storage_unit_affinity_and_worker_thread_clamp(monkeypatch):
    unit_cls = simple_storage.SimpleStorageUnit.__ray_metadata__.modified_class
    unit = unit_cls.__new__(unit_cls)
    unit.storage_unit_id = "SU_TEST"

    # Disabled by default.
    assert unit._init_affinity({}) is None

    # When enabled but apply_numa_affinity fails (e.g. non-Linux or seccomp), returns None.
    plan = LocalAffinityPlan(numa_node=0, cpu_set=frozenset({0, 1, 2, 3}))
    monkeypatch.setattr(simple_storage, "plan_storage_unit_affinity", lambda **_kw: plan)
    monkeypatch.setattr(simple_storage, "apply_numa_affinity", lambda _p: False)
    assert unit._init_affinity({"affinity": {"enabled": True}}) is None

    # When enabled and applied, _worker_routine clamps PyTorch threads to the unit's CPU count.
    monkeypatch.setattr(simple_storage, "apply_numa_affinity", lambda _p: True)
    unit._affinity_plan = unit._init_affinity({"affinity": {"enabled": True}})
    assert unit._affinity_plan == plan

    recorded_threads: list[int] = []
    monkeypatch.setattr(simple_storage, "TQ_NUM_THREADS", 8)
    monkeypatch.setattr(
        simple_storage,
        "set_pytorch_auto_parallel_threads",
        lambda target_num_threads=None, info="": recorded_threads.append(target_num_threads),
    )
    unit._perf_monitor = SimpleNamespace()
    unit._worker_loop = lambda _monitor: None
    unit._worker_routine()
    assert recorded_threads == [4]
