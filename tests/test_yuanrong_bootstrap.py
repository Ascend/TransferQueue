# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The TransferQueue Team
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

import subprocess

import pytest

from transfer_queue.storage.bootstrap import yuanrong_bootstrap as bootstrap


@pytest.mark.parametrize("is_head", [True, False])
@pytest.mark.parametrize("ds_version", ["0.8.1", "0.10.0", "0.10.1"])
def test_worker_lifecycle(mocker, ds_version, is_head):
    """Only the Coordinator head should start and stop a separate service."""
    mocker.patch.object(bootstrap, "version", return_value=ds_version)
    mocker.patch.object(bootstrap.shutil, "which", return_value="dscli")
    run = mocker.patch.object(bootstrap.subprocess, "run")
    run.return_value.returncode = 0
    run.return_value.stdout = "[  OK  ]"
    worker = "10.0.0.1:31501" if is_head else "10.0.0.2:31501"
    address = "10.0.0.1:2379"
    coordinator = ds_version == "0.10.1"
    owns_coordinator = coordinator and is_head

    started = bootstrap.start_datasystem_worker(worker, address, is_head, "--shared_memory_size_mb 512")
    expected = ["dscli", "start", "-a" if owns_coordinator else "-w", "--worker_address", worker]
    expected.extend(["--coordinator_address" if coordinator else "--metastore_address", address])
    if is_head and not coordinator:
        expected.extend(["--start_metastore_service", "true"])
    expected.extend(["--arena_per_tenant", "1"])
    if ds_version == "0.8.1":
        expected.extend(["--enable_worker_worker_batch_get", "true"])
    assert run.call_args.args[0] == [*expected, "--shared_memory_size_mb", "512"]

    if owns_coordinator:
        assert run.call_args.kwargs["timeout"] > 2 * 90
    bootstrap.stop_datasystem_worker(worker, started)
    stops = [["dscli", "stop", "--worker_address", worker]]
    if owns_coordinator:
        stops.append(["dscli", "stop", "--coordinator_address", address])
    assert [call.args[0] for call in run.call_args_list[1:]] == stops


@pytest.mark.parametrize("flag", ["--remote_h2d_device_ids", "--ascend_device_ids"])
@pytest.mark.parametrize("ds_version", ["0.8.1", "0.10.0", "0.10.1"])
def test_npu_worker_args(mocker, monkeypatch, ds_version, flag):
    """Both flag spellings restore device visibility for a CPU-only actor."""
    mocker.patch.object(bootstrap, "version", return_value=ds_version)
    mocker.patch.object(bootstrap.shutil, "which", return_value="dscli")
    run = mocker.patch.object(bootstrap.subprocess, "run")
    run.return_value = subprocess.CompletedProcess([], 0, "[  OK  ]")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    for name in ("DS_D2H_MEMCPY_POLICY", "DS_H2D_MEMCPY_POLICY"):
        monkeypatch.delenv(name, raising=False)
    bootstrap.start_datasystem_worker("host:31501", "host:2379", True, f"{flag} 0,1")
    expected = "--ascend_device_ids" if ds_version == "0.10.1" else "--remote_h2d_device_ids"
    assert run.call_args.args[0][-2:] == [expected, "0,1"]
    env = run.call_args.kwargs["env"]
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
    assert env["DS_D2H_MEMCPY_POLICY"] == env["DS_H2D_MEMCPY_POLICY"] == "direct"


@pytest.mark.parametrize(
    "args", ["--ascend_device_ids", "--remote_h2d_device_ids 0,x", "--ascend_device_ids=0 --remote_h2d_device_ids 1"]
)
def test_invalid_device_args(args):
    """Reject ambiguous or malformed device lists before starting services."""
    with pytest.raises(RuntimeError, match="device ID"):
        bootstrap._normalize_npu_args(args, True)


@pytest.mark.parametrize("failure", [subprocess.CompletedProcess([], 1), subprocess.TimeoutExpired("dscli", 90)])
def test_coordinator_stop_after_worker_failure(mocker, failure):
    """An absent or hung worker must not prevent Coordinator cleanup."""
    run = mocker.patch.object(bootstrap.subprocess, "run", side_effect=[failure, subprocess.CompletedProcess([], 0)])
    bootstrap.stop_datasystem_worker("host:31501", "host:2379")
    assert [call.args[0] for call in run.call_args_list] == [
        ["dscli", "stop", "--worker_address", "host:31501"],
        ["dscli", "stop", "--coordinator_address", "host:2379"],
    ]
