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

    bootstrap.stop_datasystem_worker(worker, started)
    stop = ["dscli", "stop", "--worker_address", worker]
    if owns_coordinator:
        stop.extend(["--coordinator_address", address])
    assert run.call_args.args[0] == stop
