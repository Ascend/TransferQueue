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
from transfer_queue.storage.payload_transfer.base import PayloadPeerInfo, PayloadTransferFactory
from transfer_queue.storage.payload_transfer.mooncake_te import transfer as mooncake_te_transfer
from transfer_queue.utils import affinity_utils as au
from transfer_queue.utils.affinity_utils import (
    LocalAffinityPlan,
    apply_numa_affinity,
    discover_numa_cpus,
    parse_cpu_list,
    plan_storage_unit_affinity,
    resolve_affinity_enabled,
)
from transfer_queue.utils.rdma_utils import (
    RdmaDeviceInfo,
    discover_rdma_devices,
    normalize_device_filter,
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
    assert resolve_affinity_enabled(None, is_rdma_backend=True) is True
    assert resolve_affinity_enabled({}) is False
    assert resolve_affinity_enabled({}, is_rdma_backend=True) is True
    assert resolve_affinity_enabled({"enabled": "auto"}) is False
    assert resolve_affinity_enabled({"enabled": "auto"}, is_rdma_backend=True) is True
    assert resolve_affinity_enabled({"enabled": False}, is_rdma_backend=True) is False
    assert resolve_affinity_enabled({"enabled": True}) is True
    assert resolve_affinity_enabled({"enabled": "true"}) is True
    assert resolve_affinity_enabled({"enabled": "false"}) is False
    assert resolve_affinity_enabled(OmegaConf.create({"enabled": True})) is True
    with pytest.raises(ValueError, match="Invalid affinity.enabled"):
        resolve_affinity_enabled({"enabled": "maybe"})
    with pytest.raises(ValueError, match="Invalid affinity config"):
        resolve_affinity_enabled("true")  # type: ignore[arg-type]


def _make_ib_device(
    root: Path,
    name: str,
    *,
    numa_node: int = 0,
    port_state: str = "4: ACTIVE",
    phys_state: str = "5: LinkUp",
    link_layer: str = "Ethernet",
    rate: str = "400 Gb/sec (4X NDR)",
    netdev: str | None = "eth0",
    netdev_up: bool = True,
) -> None:
    port_dir = root / name / "ports" / "1"
    port_dir.mkdir(parents=True)
    (port_dir / "state").write_text(port_state + "\n", encoding="utf-8")
    (port_dir / "phys_state").write_text(phys_state + "\n", encoding="utf-8")
    (port_dir / "link_layer").write_text(link_layer + "\n", encoding="utf-8")
    (port_dir / "rate").write_text(rate + "\n", encoding="utf-8")
    dev_dir = root / name / "device"
    dev_dir.mkdir(parents=True)
    (dev_dir / "numa_node").write_text(f"{numa_node}\n", encoding="utf-8")
    if netdev is not None:
        nd = dev_dir / "net" / netdev
        nd.mkdir(parents=True)
        (nd / "operstate").write_text("up\n" if netdev_up else "down\n", encoding="utf-8")
        (nd / "carrier").write_text("1\n" if netdev_up else "0\n", encoding="utf-8")


def test_discover_rdma_devices_filters_strips_ports_and_warns_on_empty_whitelist(tmp_path: Path, caplog, monkeypatch):
    monkeypatch.delenv("TQ_RDMA_DEVICES", raising=False)
    assert normalize_device_filter(" mlx5_0:1 , mlx5_2:2 , mlx5_0 ") == "mlx5_0,mlx5_2"
    assert normalize_device_filter(["hns_0:1", "hns_1"]) == "hns_0,hns_1"

    _make_ib_device(tmp_path, "mlx5_0", numa_node=0, rate="400 Gb/sec", netdev="eth1")
    _make_ib_device(tmp_path, "mlx5_1", numa_node=1, rate="400 Gb/sec", netdev="eth2")
    # Slow 25G management NIC should be filtered out automatically when 400G HCAs exist.
    _make_ib_device(tmp_path, "mlx5_mgmt", numa_node=0, rate="25 Gb/sec", netdev="eth0")
    # Inactive port and down RoCE netdev should be skipped.
    _make_ib_device(tmp_path, "mlx5_down_port", numa_node=0, port_state="1: DOWN", rate="400 Gb/sec", netdev="eth3")
    _make_ib_device(tmp_path, "mlx5_down_net", numa_node=1, rate="400 Gb/sec", netdev="eth4", netdev_up=False)

    discovered = discover_rdma_devices(sys_ib_root=tmp_path)
    assert [(d.name, d.numa_node) for d in discovered] == [("mlx5_0", 0), ("mlx5_1", 1)]

    # Explicit whitelist strips :port suffixes and overrides the slow-NIC heuristic.
    explicit = discover_rdma_devices(sys_ib_root=tmp_path, allowed_devices="mlx5_mgmt:1,mlx5_1:1")
    assert [d.name for d in explicit] == ["mlx5_mgmt", "mlx5_1"]

    # Explicit whitelist matching 0 active devices emits a clear warning.
    with caplog.at_level("WARNING"):
        empty = discover_rdma_devices(sys_ib_root=tmp_path, allowed_devices="mlx5_99:1")
    assert empty == []
    assert "mlx5_99" in caplog.text


def test_plan_storage_unit_affinity_interleaves_rdma_nics_and_respects_cpuset():
    numa_map = {0: frozenset(range(0, 8)), 1: frozenset(range(8, 16))}
    nics = [
        RdmaDeviceInfo(name="mlx5_0", numa_node=0, rate_gbps=400.0),
        RdmaDeviceInfo(name="mlx5_1", numa_node=0, rate_gbps=400.0),
        RdmaDeviceInfo(name="mlx5_2", numa_node=1, rate_gbps=400.0),
        RdmaDeviceInfo(name="mlx5_3", numa_node=1, rate_gbps=400.0),
    ]
    plans = [
        plan_storage_unit_affinity(
            local_rank=r,
            local_world_size=4,
            numa_cpus=numa_map,
            rdma_devices=nics,
            allowed_cpus=frozenset(range(0, 16)),
        )
        for r in range(4)
    ]
    assert [(p.numa_node, p.nic_devices) for p in plans] == [
        (0, ("mlx5_0",)),
        (1, ("mlx5_2",)),
        (0, ("mlx5_1",)),
        (1, ("mlx5_3",)),
    ]

    # Single unit on a multi-NUMA host gets all eligible high-speed NICs without single-NUMA lock.
    lone = plan_storage_unit_affinity(
        local_rank=0,
        local_world_size=1,
        numa_cpus=numa_map,
        rdma_devices=nics,
        allowed_cpus=frozenset(range(0, 16)),
    )
    assert lone.numa_node is None
    assert lone.cpu_set == frozenset(range(0, 16))
    assert lone.nic_devices == ("mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3")

    # 1 < local_world_size < num_nics: partition each NUMA's local NICs across units on that NUMA.
    eight_nics = [RdmaDeviceInfo(name=f"mlx5_{i}", numa_node=0 if i < 4 else 1, rate_gbps=400.0) for i in range(8)]
    two_units = [
        plan_storage_unit_affinity(
            local_rank=r,
            local_world_size=2,
            numa_cpus=numa_map,
            rdma_devices=eight_nics,
            allowed_cpus=frozenset(range(0, 16)),
        )
        for r in range(2)
    ]
    assert [(p.numa_node, p.nic_devices) for p in two_units] == [
        (0, ("mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3")),
        (1, ("mlx5_4", "mlx5_5", "mlx5_6", "mlx5_7")),
    ]

    four_units = [
        plan_storage_unit_affinity(
            local_rank=r,
            local_world_size=4,
            numa_cpus=numa_map,
            rdma_devices=eight_nics,
            allowed_cpus=frozenset(range(0, 16)),
        )
        for r in range(4)
    ]
    assert [(p.numa_node, p.nic_devices) for p in four_units] == [
        (0, ("mlx5_0", "mlx5_1")),
        (1, ("mlx5_4", "mlx5_5")),
        (0, ("mlx5_2", "mlx5_3")),
        (1, ("mlx5_6", "mlx5_7")),
    ]

    # Container restricted to NUMA 1 CPUs only picks NUMA 1 NICs (even for local_world_size=1).
    restricted_lone = plan_storage_unit_affinity(
        local_rank=0,
        local_world_size=1,
        numa_cpus=numa_map,
        rdma_devices=nics,
        allowed_cpus=frozenset({8, 9, 10, 11}),
    )
    assert restricted_lone.numa_node == 1
    assert restricted_lone.nic_devices == ("mlx5_2", "mlx5_3")
    assert restricted_lone.cpu_set == frozenset({8, 9, 10, 11})

    restricted = plan_storage_unit_affinity(
        local_rank=0,
        local_world_size=2,
        numa_cpus=numa_map,
        rdma_devices=nics,
        allowed_cpus=frozenset({8, 9, 10, 11}),
    )
    assert restricted.numa_node == 1
    assert restricted.nic_devices == ("mlx5_2",)
    assert restricted.cpu_set == frozenset({8, 9, 10, 11})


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

    assert unit._init_affinity({}) is None

    # Explicit affinity.enabled=False on mooncake_te short-circuits without scanning RDMA devices.
    def _fail_probe(*_a, **_kw):
        raise AssertionError("probe_rdma_devices must not be called when affinity.enabled is False")

    monkeypatch.setattr(mooncake_te_transfer, "probe_rdma_devices", _fail_probe)
    assert (
        PayloadTransferFactory.plan_server_affinity(
            {"affinity": {"enabled": False}, "payload_transfer": {"backend": "mooncake_te"}}
        )
        is None
    )

    # Keep the assigned RDMA NICs even if the CPU mask cannot be applied.
    plan = LocalAffinityPlan(numa_node=0, cpu_set=frozenset({0, 1, 2, 3}))
    monkeypatch.setattr(PayloadTransferFactory, "plan_server_affinity", classmethod(lambda cls, _cfg: plan))
    monkeypatch.setattr(simple_storage, "apply_numa_affinity", lambda _p: False)
    assert unit._init_affinity({"affinity": {"enabled": True}}) is None

    rdma_plan = LocalAffinityPlan(numa_node=1, cpu_set=frozenset({8, 9, 10, 11}), nic_devices=("mlx5_2",))
    monkeypatch.setattr(PayloadTransferFactory, "plan_server_affinity", classmethod(lambda cls, _cfg: rdma_plan))
    preserved = unit._init_affinity({"affinity": {"enabled": True}})
    assert preserved == LocalAffinityPlan(numa_node=1, cpu_set=frozenset(), nic_devices=("mlx5_2",))

    # When enabled and applied, _worker_routine clamps PyTorch threads to the unit's CPU count.
    monkeypatch.setattr(PayloadTransferFactory, "plan_server_affinity", classmethod(lambda cls, _cfg: plan))
    monkeypatch.setattr(simple_storage, "apply_numa_affinity", lambda _p: True)
    unit._affinity_plan = unit._init_affinity({"affinity": {"enabled": True}})
    assert unit._affinity_plan == plan

    recorded_threads: list[int] = []
    monkeypatch.setenv("TQ_NUM_THREADS", "8")
    monkeypatch.setattr(au, "get_process_cpu_affinity", lambda: frozenset(range(8)))
    monkeypatch.setattr(
        au,
        "set_pytorch_auto_parallel_threads",
        lambda target_num_threads, info: recorded_threads.append(target_num_threads),
    )
    unit._perf_monitor = SimpleNamespace()
    unit._worker_loop = lambda _monitor: None
    unit._worker_routine()
    assert recorded_threads == [4]


@pytest.mark.parametrize("override, available, expected", [(None, 8, 4), ("8", 8, 8), ("8", 2, 2)])
def test_storage_worker_threads_without_affinity_plan(monkeypatch, override, available, expected):
    """Workers still respect their actual CPU mask when NUMA binding is disabled."""
    monkeypatch.delenv("TQ_NUM_THREADS", raising=False)
    if override is not None:
        monkeypatch.setenv("TQ_NUM_THREADS", override)
    monkeypatch.setattr(au, "get_process_cpu_affinity", lambda: frozenset(range(available)))
    recorded: list[int] = []
    monkeypatch.setattr(
        au, "set_pytorch_auto_parallel_threads", lambda target_num_threads, info: recorded.append(target_num_threads)
    )
    au.configure_storage_worker_threads(None, "worker")
    assert recorded == [expected]
