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

"""Unit tests for NUMA/NIC topology discovery, affinity planning, and bootstrap rank propagation."""

from __future__ import annotations

import ctypes
import mmap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from omegaconf import OmegaConf

from transfer_queue.storage.bootstrap import simple_storage_bootstrap
from transfer_queue.storage.payload_transfer.base import PayloadPeerInfo
from transfer_queue.utils import affinity_utils as au
from transfer_queue.utils import common
from transfer_queue.utils.affinity_utils import (
    get_rdma_device_ipv4,
    normalize_device_filter,
    resolve_affinity_device_whitelist,
)
from transfer_queue.utils.enum_utils import Role
from transfer_queue.utils.zmq_utils import ZMQServerInfo


def _make_ib_device(
    root: Path,
    name: str,
    *,
    state: str = "4: ACTIVE",
    phys_state: str = "5: LinkUp",
    rate: str = "400 Gb/sec (4X NDR)",
    link_layer: str = "Ethernet",
    numa_node: int = 0,
    netdev: str | None = "eth0",
    operstate: str = "up",
) -> None:
    port_dir = root / name / "ports" / "1"
    port_dir.mkdir(parents=True)
    (port_dir / "state").write_text(state, encoding="utf-8")
    (port_dir / "phys_state").write_text(phys_state, encoding="utf-8")
    (port_dir / "rate").write_text(rate, encoding="utf-8")
    (port_dir / "link_layer").write_text(link_layer, encoding="utf-8")

    dev_dir = root / name / "device"
    dev_dir.mkdir(parents=True)
    (dev_dir / "numa_node").write_text(str(numa_node), encoding="utf-8")
    if netdev is not None:
        nd = dev_dir / "net" / netdev
        nd.mkdir(parents=True)
        (nd / "operstate").write_text(operstate, encoding="utf-8")
        (nd / "carrier").write_text("1" if operstate == "up" else "0", encoding="utf-8")


def test_parse_cpu_list_handles_ranges_and_singles():
    assert au.parse_cpu_list("0-3,8,10-12") == frozenset({0, 1, 2, 3, 8, 10, 11, 12})
    assert au.parse_cpu_list("4") == frozenset({4})
    assert au.parse_cpu_list("") == frozenset()
    with pytest.raises(ValueError, match="Invalid CPU range"):
        au.parse_cpu_list("5-2")


def test_discover_numa_cpus_parses_sysfs_and_falls_back(tmp_path):
    (tmp_path / "node0").mkdir()
    (tmp_path / "node0" / "cpulist").write_text("0-7,16-23\n", encoding="utf-8")
    (tmp_path / "node1").mkdir()
    (tmp_path / "node1" / "cpulist").write_text("8-15,24-31\n", encoding="utf-8")
    (tmp_path / "not_a_node").mkdir()

    result = au.discover_numa_cpus(tmp_path)
    assert result == {
        0: frozenset(range(0, 8)) | frozenset(range(16, 24)),
        1: frozenset(range(8, 16)) | frozenset(range(24, 32)),
    }

    fallback = au.discover_numa_cpus(tmp_path / "missing")
    assert 0 in fallback and len(fallback[0]) > 0


def test_discover_rdma_devices_filters_inactive_down_and_management_nics(tmp_path, monkeypatch):
    monkeypatch.delenv("TQ_RDMA_DEVICES", raising=False)
    _make_ib_device(tmp_path, "mlx5_0", rate="400 Gb/sec", numa_node=0, netdev="ens0", operstate="up")
    _make_ib_device(tmp_path, "mlx5_1", rate="400 Gb/sec", numa_node=1, netdev="ens1", operstate="up")
    _make_ib_device(tmp_path, "mlx5_2", state="1: DOWN", rate="400 Gb/sec", numa_node=0, netdev="ens2")
    _make_ib_device(tmp_path, "mlx5_3", rate="400 Gb/sec", numa_node=1, netdev="ens3", operstate="down")
    _make_ib_device(tmp_path, "mlx5_mgmt", rate="25 Gb/sec", numa_node=0, netdev="eth_mgmt", operstate="up")
    _make_ib_device(tmp_path, "mlx5_ib", rate="400 Gb/sec", link_layer="InfiniBand", numa_node=-1, netdev=None)

    found = au.discover_rdma_devices(tmp_path)
    assert [(d.name, d.numa_node) for d in found] == [
        ("mlx5_0", 0),
        ("mlx5_ib", 0),  # numa_node=-1 normalized to 0
        ("mlx5_1", 1),
    ]

    # Explicit whitelist overrides rate filtering and allows selecting a specific device.
    explicit = au.discover_rdma_devices(tmp_path, allowed_devices=["mlx5_mgmt", "mlx5_1"])
    assert [d.name for d in explicit] == ["mlx5_mgmt", "mlx5_1"]

    # Env var TQ_RDMA_DEVICES acts as whitelist when allowed_devices is None.
    monkeypatch.setenv("TQ_RDMA_DEVICES", "mlx5_0")
    via_env = au.discover_rdma_devices(tmp_path)
    assert [d.name for d in via_env] == ["mlx5_0"]


def test_plan_storage_unit_affinity_interleaves_across_numa_and_nics():
    numa_cpus = {0: frozenset(range(0, 16)), 1: frozenset(range(16, 32))}
    devices = [
        au.RdmaDeviceInfo("mlx5_0", numa_node=0, rate_gbps=400.0),
        au.RdmaDeviceInfo("mlx5_1", numa_node=0, rate_gbps=400.0),
        au.RdmaDeviceInfo("mlx5_2", numa_node=1, rate_gbps=400.0),
        au.RdmaDeviceInfo("mlx5_3", numa_node=1, rate_gbps=400.0),
    ]
    allowed = frozenset(range(0, 32))

    plans = [
        au.plan_storage_unit_affinity(
            local_rank=rank,
            local_world_size=4,
            numa_cpus=numa_cpus,
            rdma_devices=devices,
            allowed_cpus=allowed,
        )
        for rank in range(4)
    ]

    assert [(p.numa_node, p.nic_devices) for p in plans] == [
        (0, ("mlx5_0",)),
        (1, ("mlx5_2",)),
        (0, ("mlx5_1",)),
        (1, ("mlx5_3",)),
    ]
    assert plans[0].cpu_set == numa_cpus[0]
    assert plans[1].cpu_set == numa_cpus[1]


def test_plan_storage_unit_affinity_respects_single_numa_container_cpuset():
    """Container pinned to NUMA 1 CPUs must only pick NUMA 1 NICs even if host sysfs exposes NUMA 0."""
    numa_cpus = {0: frozenset(range(0, 16)), 1: frozenset(range(16, 32))}
    devices = [
        au.RdmaDeviceInfo("mlx5_0", numa_node=0),
        au.RdmaDeviceInfo("mlx5_1", numa_node=0),
        au.RdmaDeviceInfo("mlx5_2", numa_node=1),
        au.RdmaDeviceInfo("mlx5_3", numa_node=1),
    ]
    plans = [
        au.plan_storage_unit_affinity(
            local_rank=rank,
            local_world_size=2,
            numa_cpus=numa_cpus,
            rdma_devices=devices,
            allowed_cpus=frozenset(range(16, 24)),
        )
        for rank in range(2)
    ]
    assert [(p.numa_node, p.nic_devices) for p in plans] == [(1, ("mlx5_2",)), (1, ("mlx5_3",))]
    assert all(p.cpu_set == frozenset(range(16, 24)) for p in plans)


def test_plan_storage_unit_affinity_never_strands_unit_on_nicless_numa():
    """Disaggregated CPU nodes with NICs only on NUMA 0 keep units on NUMA 0."""
    numa_cpus = {0: frozenset(range(0, 16)), 1: frozenset(range(16, 32))}
    devices = [
        au.RdmaDeviceInfo("mlx5_0", numa_node=0, rate_gbps=200.0),
        au.RdmaDeviceInfo("mlx5_1", numa_node=0, rate_gbps=200.0),
    ]
    plans = [
        au.plan_storage_unit_affinity(
            local_rank=rank,
            local_world_size=2,
            numa_cpus=numa_cpus,
            rdma_devices=devices,
            allowed_cpus=frozenset(range(0, 32)),
        )
        for rank in range(2)
    ]
    assert [(p.numa_node, p.nic_devices) for p in plans] == [(0, ("mlx5_0",)), (0, ("mlx5_1",))]


def test_plan_storage_unit_affinity_pin_cores_and_container_cpuset():
    numa_cpus = {0: frozenset(range(0, 16)), 1: frozenset(range(16, 32))}
    allowed = frozenset(range(0, 8)) | frozenset(range(16, 24))
    devices = [
        au.RdmaDeviceInfo("mlx5_0", numa_node=0),
        au.RdmaDeviceInfo("mlx5_1", numa_node=0),
        au.RdmaDeviceInfo("mlx5_2", numa_node=1),
        au.RdmaDeviceInfo("mlx5_3", numa_node=1),
    ]

    plans = [
        au.plan_storage_unit_affinity(
            local_rank=rank,
            local_world_size=4,
            pin_cores=True,
            numa_cpus=numa_cpus,
            rdma_devices=devices,
            allowed_cpus=allowed,
        )
        for rank in range(4)
    ]

    assert plans[0].cpu_set == frozenset(range(0, 4))
    assert plans[2].cpu_set == frozenset(range(4, 8))
    assert plans[1].cpu_set == frozenset(range(16, 20))
    assert plans[3].cpu_set == frozenset(range(20, 24))
    assert all(p.pinned_cores for p in plans)
    for i in range(4):
        for j in range(i + 1, 4):
            assert plans[i].cpu_set.isdisjoint(plans[j].cpu_set)


def test_plan_client_affinity_handles_integer_pytorch_pci_bus_id_and_pcie_switch(tmp_path, monkeypatch):
    """PyTorch exposes integer pci_domain_id/pci_bus_id/pci_device_id; NUMA 1 GPUs must resolve to NUMA 1."""
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "9")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(pci_domain_id=0, pci_bus_id=0xC1, pci_device_id=0),
    )

    # Simulate PCIe switch tree where GPU 0000:c1:00.0 shares switch /pci0000:c0/0000:c0:01.0 with mlx5_6.
    sw_a = tmp_path / "sys" / "pci0000:90" / "0000:90:01.0"
    sw_b = tmp_path / "sys" / "pci0000:c0" / "0000:c0:01.0"
    gpu_real = sw_b / "0000:c1:00.0"
    nic5_real = sw_a / "0000:91:00.0"
    nic6_real = sw_b / "0000:c2:00.0"
    for p in (gpu_real, nic5_real, nic6_real):
        p.mkdir(parents=True)
    (gpu_real / "numa_node").write_text("1", encoding="utf-8")

    pci_root = tmp_path / "pci_devices"
    pci_root.mkdir()
    (pci_root / "0000:c1:00.0").symlink_to(gpu_real)

    numa_cpus = {0: frozenset(range(0, 16)), 1: frozenset(range(16, 32))}
    devices = [
        au.RdmaDeviceInfo("mlx5_1", numa_node=0, pci_sysfs_path="/sys/devices/pci0000:10/0000:14:00.0"),
        au.RdmaDeviceInfo("mlx5_5", numa_node=1, pci_sysfs_path=str(nic5_real)),
        au.RdmaDeviceInfo("mlx5_6", numa_node=1, pci_sysfs_path=str(nic6_real)),
    ]

    plan = au.plan_client_affinity(
        numa_cpus=numa_cpus,
        rdma_devices=devices,
        allowed_cpus=frozenset(range(0, 32)),
        sys_pci_root=pci_root,
    )
    assert plan.numa_node == 1
    assert plan.nic_devices == ("mlx5_6",)
    assert plan.pinned_cores is False


def test_plan_client_affinity_ray_cuda_visible_devices_spreads_across_nics(tmp_path, monkeypatch):
    """Under Ray single-GPU CUDA_VISIBLE_DEVICES=k, current_device()==0 still spreads across NICs."""
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(pci_domain_id=0, pci_bus_id=0x10, pci_device_id=0),
    )
    (tmp_path / "0000:10:00.0").mkdir()
    (tmp_path / "0000:10:00.0" / "numa_node").write_text("0", encoding="utf-8")

    numa_cpus = {0: frozenset(range(0, 16)), 1: frozenset(range(16, 32))}
    devices = [
        au.RdmaDeviceInfo("mlx5_0", numa_node=0),
        au.RdmaDeviceInfo("mlx5_1", numa_node=0),
        au.RdmaDeviceInfo("mlx5_2", numa_node=0),
        au.RdmaDeviceInfo("mlx5_3", numa_node=0),
    ]
    selected = []
    for phys_gpu in range(4):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", str(phys_gpu))
        plan = au.plan_client_affinity(
            numa_cpus=numa_cpus,
            rdma_devices=devices,
            allowed_cpus=frozenset(range(0, 32)),
            sys_pci_root=tmp_path,
        )
        selected.append(plan.nic_devices)
    assert selected == [("mlx5_0",), ("mlx5_1",), ("mlx5_2",), ("mlx5_3",)]


def test_plan_client_affinity_local_rank_and_cpu_driver(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    numa_cpus = {0: frozenset(range(0, 16)), 1: frozenset(range(16, 32))}
    devices = [
        au.RdmaDeviceInfo("mlx5_0", numa_node=0),
        au.RdmaDeviceInfo("mlx5_1", numa_node=0),
        au.RdmaDeviceInfo("mlx5_2", numa_node=1),
        au.RdmaDeviceInfo("mlx5_3", numa_node=1),
    ]

    # Unpinned LOCAL_RANK=0..3 without CUDA interleaves across BOTH NUMA 0 and NUMA 1 NICs.
    rank_plans = []
    for lr in range(4):
        monkeypatch.setenv("LOCAL_RANK", str(lr))
        p = au.plan_client_affinity(
            numa_cpus=numa_cpus,
            rdma_devices=devices,
            allowed_cpus=frozenset(range(0, 32)),
        )
        rank_plans.append((p.numa_node, p.nic_devices))
    assert rank_plans == [
        (0, ("mlx5_0",)),
        (1, ("mlx5_2",)),
        (0, ("mlx5_1",)),
        (1, ("mlx5_3",)),
    ]

    # CPU-only driver pinned to NUMA 0 gets NUMA 0 NICs; unpinned multi-NUMA driver exposes all NICs.
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    cpu_numa0 = au.plan_client_affinity(
        numa_cpus=numa_cpus,
        rdma_devices=devices,
        allowed_cpus=frozenset(range(0, 8)),
    )
    assert cpu_numa0.numa_node == 0
    assert cpu_numa0.nic_devices == ("mlx5_0", "mlx5_1")

    cpu_unpinned = au.plan_client_affinity(
        numa_cpus=numa_cpus,
        rdma_devices=devices,
        allowed_cpus=frozenset(range(0, 32)),
    )
    assert cpu_unpinned.numa_node == 0
    assert cpu_unpinned.nic_devices == ("mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3")


def test_device_filter_helpers_normalize_and_resolve_affinity_whitelist():
    assert normalize_device_filter(["mlx5_0", " mlx5_1 "]) == "mlx5_0,mlx5_1"
    assert normalize_device_filter("  ") is None
    assert normalize_device_filter(None) is None
    with pytest.raises(ValueError, match="Invalid RDMA devices specification"):
        normalize_device_filter(123)

    assert resolve_affinity_device_whitelist({"affinity": {"devices": ["mlx5_0", "mlx5_1"]}}) == "mlx5_0,mlx5_1"
    assert resolve_affinity_device_whitelist({"affinity": {"devices": "mlx5_2"}}) == "mlx5_2"
    assert resolve_affinity_device_whitelist({}) is None
    assert resolve_affinity_device_whitelist(None) is None

    # OmegaConf DictConfig / ListConfig (the actual runtime YAML config type).
    oc = OmegaConf.create({"affinity": {"devices": ["mlx5_0", "mlx5_1"]}})
    assert resolve_affinity_device_whitelist(oc) == "mlx5_0,mlx5_1"


def test_plan_client_affinity_ray_cuda_visible_devices_before_cuda_init(tmp_path: Path, monkeypatch):
    """Single-GPU Ray workers with CUDA_VISIBLE_DEVICES resolve 1 local NIC even before CUDA init."""
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    # Build fake PCIe topology: GPU 1 on NUMA 1 sharing switch sw1 with mlx5_1.
    sw0 = tmp_path / "devices" / "pci0000:00" / "0000:00:01.0" / "sw0"
    sw1 = tmp_path / "devices" / "pci0000:80" / "0000:80:01.0" / "sw1"
    gpu1_real = sw1 / "0000:81:00.0"
    nic0_real = sw0 / "0000:17:00.0"
    nic1_real = sw1 / "0000:82:00.0"
    for p, numa in ((gpu1_real, "1"), (nic0_real, "0"), (nic1_real, "1")):
        p.mkdir(parents=True)
        (p / "numa_node").write_text(f"{numa}\n")
    pci_root = tmp_path / "pci"
    pci_root.mkdir()
    (pci_root / "0000:81:00.0").symlink_to(gpu1_real)

    proc_nvidia = tmp_path / "proc_nvidia"
    g1_info = proc_nvidia / "0000:81:00.0"
    g1_info.mkdir(parents=True)
    (g1_info / "information").write_text("Model: NVIDIA L20\nBus Location: 00000000:81:00.0\nDevice Minor: 1\n")

    devices = [
        au.RdmaDeviceInfo("mlx5_0", 0, 400.0, "eth1", "0000:17:00.0", str(nic0_real)),
        au.RdmaDeviceInfo("mlx5_1", 1, 400.0, "eth2", "0000:82:00.0", str(nic1_real)),
    ]
    numa_cpus = {0: frozenset(range(0, 16)), 1: frozenset(range(16, 32))}

    # With procfs available -> exact GPU NUMA 1 + PIX switch NIC mlx5_1.
    plan = au.plan_client_affinity(
        numa_cpus=numa_cpus,
        rdma_devices=devices,
        allowed_cpus=frozenset(range(0, 32)),
        sys_pci_root=pci_root,
        proc_nvidia_root=proc_nvidia,
    )
    assert plan.numa_node == 1
    assert plan.nic_devices == ("mlx5_1",)

    # Without procfs -> still picks 1 single NIC by physical ordinal (NOT all NICs!).
    plan_no_proc = au.plan_client_affinity(
        numa_cpus=numa_cpus,
        rdma_devices=devices,
        allowed_cpus=frozenset(range(0, 32)),
        sys_pci_root=pci_root,
        proc_nvidia_root=tmp_path / "missing_proc",
    )
    assert len(plan_no_proc.nic_devices) == 1
    assert plan_no_proc.nic_devices == ("mlx5_1",)


def test_get_rdma_device_ipv4_resolves_roce_netdev(tmp_path: Path, monkeypatch):
    ib_root = tmp_path / "infiniband"
    _make_ib_device(ib_root, "mlx5_1", netdev="eth1", operstate="up")
    monkeypatch.setattr(au, "get_netdev_ipv4", lambda nd: "26.72.72.194" if nd == "eth1" else None)
    assert get_rdma_device_ipv4("mlx5_1", sys_ib_root=ib_root) == "26.72.72.194"
    assert get_rdma_device_ipv4("mlx5_missing", sys_ib_root=ib_root) is None


def test_bind_buffer_memory_is_best_effort_on_real_mmap():
    mm = mmap.mmap(-1, 64 * 1024)
    try:
        buf = (ctypes.c_char * 1).from_buffer(mm)
        addr = ctypes.addressof(buf)
        del buf
        au.bind_buffer_memory(addr, 64 * 1024, numa_node=0, hugepage=True, dontfork=True)
    finally:
        mm.close()


def test_resolve_affinity_enabled():
    assert au.resolve_affinity_enabled(None, is_rdma_backend=False) is False
    assert au.resolve_affinity_enabled(None, is_rdma_backend=True) is True
    assert au.resolve_affinity_enabled({"enabled": "auto"}, is_rdma_backend=False) is False
    assert au.resolve_affinity_enabled({"enabled": "auto"}, is_rdma_backend=True) is True
    assert au.resolve_affinity_enabled({"enabled": True}, is_rdma_backend=False) is True
    assert au.resolve_affinity_enabled({"enabled": False}, is_rdma_backend=True) is False
    with pytest.raises(ValueError, match="Invalid affinity.enabled"):
        au.resolve_affinity_enabled({"enabled": "invalid"}, is_rdma_backend=True)


def test_set_pytorch_auto_parallel_threads_respects_sched_getaffinity(monkeypatch):
    monkeypatch.setattr(common, "CPU_COUNT", 64)
    monkeypatch.setattr(common.os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    set_calls: list[int] = []
    monkeypatch.setattr(common.torch, "set_num_threads", set_calls.append)

    assert common.get_available_cpu_count() == 4
    actual = common.set_pytorch_auto_parallel_threads(target_num_threads=8, info="test")
    assert actual == 4
    assert set_calls == [4]

    def _raise_oserror(_pid: int) -> set[int]:
        raise OSError("not supported")

    monkeypatch.setattr(common.os, "sched_getaffinity", _raise_oserror)
    assert common.get_available_cpu_count() == 64


def test_bootstrap_propagates_per_node_local_rank_and_world_size(monkeypatch):
    node_a, node_b = "aa" * 28, "bb" * 28
    strategies = [
        MagicMock(node_id=node_a),
        MagicMock(node_id=node_b),
        MagicMock(node_id=node_a),
        MagicMock(node_id=node_b),
        MagicMock(node_id=node_a),
    ]
    recorded_configs: list[dict] = []

    def fake_remote(*, config):
        recorded_configs.append(dict(config))
        return MagicMock()

    storage_unit = MagicMock()
    storage_unit.options.return_value.remote.side_effect = fake_remote

    monkeypatch.setattr(
        simple_storage_bootstrap,
        "get_node_round_robin_scheduling_strategies",
        lambda *a, **k: strategies,
    )
    monkeypatch.setattr(simple_storage_bootstrap, "SimpleStorageUnit", storage_unit)
    bootstrap_returns = [
        (ZMQServerInfo(Role.STORAGE, f"u{i}", "127.0.0.1", {"put_get_socket": 5000 + i}), PayloadPeerInfo("zmq", None))
        for i in range(5)
    ]
    monkeypatch.setattr(simple_storage_bootstrap.ray, "get", lambda _refs: bootstrap_returns)

    conf = OmegaConf.create(
        {
            "backend": {
                "storage_backend": "SimpleStorage",
                "SimpleStorage": {"num_data_storage_units": 5, "total_storage_size": None},
            }
        },
        flags={"allow_objects": True},
    )
    simple_storage_bootstrap.initialize_simple_storage(conf)

    assert [(c["_local_rank"], c["_local_world_size"]) for c in recorded_configs] == [
        (0, 3),
        (0, 2),
        (1, 3),
        (1, 2),
        (2, 3),
    ]


def test_simple_storage_unit_init_affinity_auto_skips_zmq_and_explicit_opt_in_applies(monkeypatch):
    """affinity.enabled=auto skips ZMQ (no RDMA backend), while enabled=True plans and applies affinity."""
    from transfer_queue.storage import simple_storage as ss

    applied: list[au.LocalAffinityPlan] = []
    planned: list[dict[str, object]] = []

    def fake_plan(
        *,
        local_rank: int,
        local_world_size: int,
        run_id: str | None = None,
        pin_cores: bool = False,
        allowed_devices: object = None,
    ) -> au.LocalAffinityPlan:
        planned.append(
            {
                "local_rank": local_rank,
                "local_world_size": local_world_size,
                "run_id": run_id,
                "pin_cores": pin_cores,
                "allowed_devices": allowed_devices,
            }
        )
        return au.LocalAffinityPlan(
            numa_node=0,
            cpu_set=frozenset({0, 1}),
            nic_devices=("mlx5_0",),
            pinned_cores=pin_cores,
        )

    monkeypatch.setattr(ss, "plan_storage_unit_affinity", fake_plan)
    monkeypatch.setattr(ss, "apply_numa_affinity", applied.append)

    unit_cls = ss.SimpleStorageUnit.__ray_metadata__.modified_class
    dummy = unit_cls.__new__(unit_cls)
    dummy.storage_unit_id = "test-su"

    # 1. Default / affinity.enabled=auto skips ZMQ when no RDMA backend is active.
    assert dummy._init_affinity({}) is None
    assert dummy._init_affinity({"affinity": {"enabled": "auto"}}) is None
    assert dummy._init_affinity({"affinity": {"enabled": False}}) is None
    assert planned == []
    assert applied == []

    # 2. Explicit affinity.enabled=True plans & applies affinity with rank, devices, and pin_cores.
    plan = dummy._init_affinity(
        {
            "affinity": {"enabled": True, "devices": ["mlx5_0", "mlx5_1"], "pin_cores": True},
            "_local_rank": 1,
            "_local_world_size": 2,
            "_run_id": "run-123",
        }
    )
    assert plan is not None
    assert plan.pinned_cores is True
    assert planned == [
        {
            "local_rank": 1,
            "local_world_size": 2,
            "run_id": "run-123",
            "pin_cores": True,
            "allowed_devices": "mlx5_0,mlx5_1",
        }
    ]
    assert applied == [plan]
