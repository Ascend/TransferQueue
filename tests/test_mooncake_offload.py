# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The TransferQueue Team
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for MooncakeStore SSD offload configuration and bootstrap."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from transfer_queue.storage.bootstrap import mooncake_bootstrap
from transfer_queue.storage.clients import mooncake_client as mc

CONFIG_PATH = Path(__file__).resolve().parents[1] / "transfer_queue" / "config.yaml"


class _FakeReplicateConfig:
    def __init__(self):
        self.with_hard_pin = False


class _FakeStore:
    def setup(self, *args):
        return 0


def _load_default_config():
    return OmegaConf.load(CONFIG_PATH)


@pytest.mark.parametrize(
    ("as_dict", "offload_value", "hard_pin", "expected_hard_pin"),
    [
        (False, {"enabled": True}, None, False),
        (False, {"enabled": False}, None, True),
        (False, None, None, True),
        (False, {"enabled": True}, True, True),
        (False, {"enabled": False}, False, False),
        (True, {"enabled": True}, None, False),
        (True, {"enabled": False}, None, True),
    ],
    ids=[
        "dictconfig-offload-enabled-auto",
        "dictconfig-offload-disabled-auto",
        "dictconfig-offload-none-auto",
        "dictconfig-offload-enabled-explicit-true",
        "dictconfig-offload-disabled-explicit-false",
        "dict-offload-enabled-auto",
        "dict-offload-disabled-auto",
    ],
)
def test_mooncake_client_hard_pin_auto_disables_for_dictconfig_and_dict(
    monkeypatch, as_dict, offload_value, hard_pin, expected_hard_pin
):
    monkeypatch.setattr(mc, "MOONCAKE_STORE_IMPORTED", True)
    monkeypatch.setattr(mc, "MOONCAKE_BUFFER_POOL_IMPORTED", False)
    monkeypatch.setattr(mc, "ReplicateConfig", _FakeReplicateConfig, raising=False)
    monkeypatch.setattr(mc, "MooncakeDistributedStore", _FakeStore, raising=False)

    conf = _load_default_config().backend.MooncakeStore
    conf.local_hostname = "127.0.0.1"
    conf.hard_pin = hard_pin
    conf.offload = offload_value
    client_cfg = OmegaConf.to_container(conf, resolve=True) if as_dict else conf

    client = mc.MooncakeStoreClient(client_cfg)

    assert client.replica_config.with_hard_pin is expected_hard_pin


def test_bootstrap_omits_long_lease_overrides_when_offload_enabled(monkeypatch, tmp_path):
    conf = _load_default_config()
    conf.backend.MooncakeStore.local_hostname = "127.0.0.1"
    conf.backend.MooncakeStore.offload.enabled = True
    conf.backend.MooncakeStore.offload.file_storage_path = str(tmp_path / "mc_offload")
    conf.backend.MooncakeStore.offload.eviction_high_watermark_ratio = 0.7
    conf.backend.MooncakeStore.offload.eviction_ratio = 0.2

    monkeypatch.setattr(mooncake_bootstrap.psutil, "process_iter", lambda attrs: iter([]))
    monkeypatch.setattr(mooncake_bootstrap.time, "sleep", lambda _: None)

    launched_cmds = []

    def fake_popen(cmd, **kwargs):
        launched_cmds.append(list(cmd))
        proc = Mock()
        proc.pid = 1000 + len(launched_cmds)
        proc.poll.return_value = None
        return proc

    monkeypatch.setattr(mooncake_bootstrap.subprocess, "Popen", fake_popen)

    result = mooncake_bootstrap.initialize_mooncake_storage(conf)

    assert isinstance(result, dict)
    assert set(result) == {"master_process", "offload_client_process"}
    assert len(launched_cmds) == 2

    master_cmd, client_cmd = launched_cmds
    assert master_cmd[0] == "mooncake_master"
    assert "--enable_offload=true" in master_cmd
    assert "--offload_on_evict=true" in master_cmd
    assert "--eviction_high_watermark_ratio=0.7" in master_cmd
    assert "--eviction_ratio=0.2" in master_cmd
    assert not any(arg.startswith("-default_kv_lease_ttl=") for arg in master_cmd)
    assert not any(arg.startswith("-default_kv_soft_pin_ttl=") for arg in master_cmd)
    assert "--allow_evict_soft_pinned_objects=false" not in master_cmd

    assert client_cmd[0] == "mooncake_client"
    assert "-enable_offload=true" in client_cmd


@pytest.mark.parametrize("offload_value", [{"enabled": False}, None], ids=["disabled", "none"])
def test_bootstrap_keeps_eviction_suppression_when_offload_disabled(monkeypatch, offload_value):
    conf = _load_default_config()
    conf.backend.MooncakeStore.offload = offload_value

    monkeypatch.setattr(mooncake_bootstrap.psutil, "process_iter", lambda attrs: iter([]))
    monkeypatch.setattr(mooncake_bootstrap.time, "sleep", lambda _: None)

    launched_cmds = []

    def fake_popen(cmd, **kwargs):
        launched_cmds.append(list(cmd))
        proc = Mock()
        proc.pid = 2000
        proc.poll.return_value = None
        return proc

    monkeypatch.setattr(mooncake_bootstrap.subprocess, "Popen", fake_popen)

    result = mooncake_bootstrap.initialize_mooncake_storage(conf)

    assert not isinstance(result, dict)
    assert len(launched_cmds) == 1

    master_cmd = launched_cmds[0]
    assert master_cmd[0] == "mooncake_master"
    assert not any(arg.startswith("-default_kv_lease_ttl=") for arg in master_cmd)
    assert not any(arg.startswith("-default_kv_soft_pin_ttl=") for arg in master_cmd)
    assert not any(arg.startswith("--allow_evict_soft_pinned_objects=") for arg in master_cmd)
    assert "--eviction_high_watermark_ratio=1.0" in master_cmd
    assert "--eviction_ratio=0.0" in master_cmd
    assert "--enable_offload=true" not in master_cmd
