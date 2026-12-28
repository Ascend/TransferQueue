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

"""Worker initialization shared by the SimpleStorage transports."""

import os

from transfer_queue.utils.affinity_utils import LocalAffinityPlan, get_process_cpu_affinity
from transfer_queue.utils.common import set_pytorch_auto_parallel_threads


def configure_storage_worker_threads(plan: LocalAffinityPlan | None, info: str) -> None:
    """Limit PyTorch intra-op parallelism on the calling SimpleStorage worker."""
    # Repeated small merges can spend more time synchronizing a large thread team than copying.
    threads = min(int(os.environ.get("TQ_NUM_THREADS", 4)), len(get_process_cpu_affinity()))
    if plan is not None and plan.cpu_set:
        threads = min(threads, len(plan.cpu_set))
    set_pytorch_auto_parallel_threads(target_num_threads=max(1, threads), info=info)
