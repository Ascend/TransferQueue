# Copyright 2025 Huawei Technologies Co., Ltd.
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

import os

from .aux_output import AUX_HIDDEN_SLOT, AUX_SLOT, AUX_TEACHER_HIDDEN_SLOT, AUX_TEACHER_SLOT, AuxRef
from .client import TransferQueueClient
from .controller import PUBLIC_PARTITION
from .dataloader import StreamingDataLoader, StreamingDataset
from .interface import (
    async_kv_batch_get,
    async_kv_batch_get_by_meta,
    async_kv_batch_put,
    async_kv_batch_update,
    async_kv_clear,
    async_kv_clear_unlinked_public,
    async_kv_describe,
    async_kv_exists,
    async_kv_link,
    async_kv_list,
    async_kv_put,
    async_kv_update,
    close,
    dump_data_by_key,
    get_aux_store,
    get_client,
    get_metrics_endpoint,
    init,
    kv_batch_get,
    kv_batch_get_by_meta,
    kv_batch_put,
    kv_batch_update,
    kv_clear,
    kv_clear_unlinked_public,
    kv_describe,
    kv_exists,
    kv_link,
    kv_list,
    kv_put,
    kv_update,
    load_checkpoint,
    load_data_by_key,
    save_checkpoint,
)
from .kv_lock import (
    GlobalLease,
    LockLostError,
    async_kv_global_lock,
    async_kv_local_lock,
    kv_global_lock,
    kv_local_lock,
    kv_lock_list,
)
from .metadata import BatchMeta, KVBatchMeta
from .sampler import BaseSampler
from .sampler.grpo_group_n_sampler import GRPOGroupNSampler
from .sampler.rank_aware_sampler import RankAwareSampler
from .sampler.seqlen_balanced_sampler import SeqlenBalancedSampler
from .sampler.sequential_sampler import SequentialSampler
from .storage import StorageKeyNotFoundError

__all__ = (
    [
        # High-Level KV Interface
        "init",
        "close",
        "get_metrics_endpoint",
        "kv_put",
        "kv_batch_put",
        "kv_batch_update",
        "kv_batch_get",
        "kv_batch_get_by_meta",
        "kv_list",
        "kv_describe",
        "kv_exists",
        "kv_clear",
        "kv_link",
        "kv_clear_unlinked_public",
        "kv_update",
        "async_kv_put",
        "async_kv_batch_put",
        "async_kv_batch_update",
        "async_kv_batch_get",
        "async_kv_batch_get_by_meta",
        "async_kv_list",
        "async_kv_describe",
        "async_kv_exists",
        "async_kv_clear",
        "async_kv_link",
        "async_kv_clear_unlinked_public",
        "async_kv_update",
        "KVBatchMeta",
        "AUX_SLOT",
        "AUX_TEACHER_SLOT",
        "AUX_HIDDEN_SLOT",
        "AUX_TEACHER_HIDDEN_SLOT",
        "AuxRef",
        "PUBLIC_PARTITION",
    ]
    + [
        # KV key locks: process-local and cluster-wide
        "kv_local_lock",
        "async_kv_local_lock",
        "kv_global_lock",
        "async_kv_global_lock",
        "kv_lock_list",
        "GlobalLease",
        "LockLostError",
    ]
    + [
        # Checkpoint Interface
        "save_checkpoint",
        "load_checkpoint",
    ]
    + [
        # Selective Data Dump Interface
        "dump_data_by_key",
        "load_data_by_key",
    ]
    + [
        # High-Level StreamingDataLoader Interface
        "StreamingDataset",
        "StreamingDataLoader",
    ]
    + [
        # Low-Level Native Interface
        "get_client",
        "get_aux_store",
        "BatchMeta",
        "TransferQueueClient",
        "StorageKeyNotFoundError",
    ]
    + [
        # Sampler
        "BaseSampler",
        "GRPOGroupNSampler",
        "SequentialSampler",
        "RankAwareSampler",
        "SeqlenBalancedSampler",
    ]
)

version_folder = os.path.dirname(os.path.join(os.path.abspath(__file__)))

with open(os.path.join(version_folder, "version/version")) as f:
    __version__ = f.read().strip()
