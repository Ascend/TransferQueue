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

from collections.abc import Callable
from itertools import accumulate
from typing import Any

import torch
import zmq
from tensordict import TensorDict
from torch import Tensor

from transfer_queue.metadata import BatchMeta
from transfer_queue.storage.clients.mooncake_client import MooncakeStoreClient
from transfer_queue.storage.managers.base import KVStorageManager, StorageManagerFactory
from transfer_queue.utils.zmq_utils import ZMQServerInfo


@StorageManagerFactory.register("MooncakeStore")
class MooncakeStorageManager(KVStorageManager):
    """Storage manager for MooncakeStorage backend.

    Key update (upsert) is supported natively via the MooncakeStore client's
    ``batch_upsert_from`` (zero-copy tensor path) and ``upsert_batch`` (raw bytes
    path). See ``mooncake-integration/store/store_py.cpp`` upstream for the
    pybind bindings.
    """

    storage_client: MooncakeStoreClient

    def __init__(
        self,
        controller_info: ZMQServerInfo,
        config: dict[str, Any],
        zmq_context: zmq.asyncio.Context | None = None,
    ):
        config["client_name"] = "MooncakeStoreClient"
        super().__init__(controller_info, config, zmq_context=zmq_context)

    async def get_data(
        self,
        metadata: BatchMeta,
        data_parser: Callable[[Any, Any], Any] | None = None,
        parser_args: list | None = None,
    ) -> TensorDict:
        """Read pooled CPU tensors directly into their final field storage."""
        if (
            data_parser is not None
            or not metadata.size
            or not metadata.field_names
            or not self.storage_client.uses_pooled_cpu_get
        ):
            return await super().get_data(metadata, data_parser, parser_args)

        keys = self._generate_keys(metadata.field_names, metadata.global_indexes)
        shapes, dtypes, custom_backend_meta = self._get_shape_type_custom_backend_meta_list(metadata)
        values, packed = await self._run_storage_operation(
            self._read_pooled_fields, metadata, keys, shapes, dtypes, custom_backend_meta
        )
        return self._merge_tensors_to_tensordict(metadata, values, packed=packed)

    def _read_pooled_fields(
        self,
        metadata: BatchMeta,
        keys: list[str],
        shapes: list[torch.Size],
        dtypes: list[torch.dtype],
        backend_meta: list[Any],
    ) -> tuple[list[Any], dict[str, Tensor]]:
        """Preallocate scalar, fixed-size and leading-ragged CPU fields before reading into their row views."""
        field_names = sorted(metadata.field_names)
        size = metadata.size

        destinations: list[Tensor | None] = [None] * len(keys)
        packed: dict[str, Tensor] = {}
        for i, field in enumerate(field_names):
            start = i * size
            dtype = dtypes[start]
            if dtype is None:
                continue

            end = start + size
            field_shapes = shapes[start:end]
            first_shape = field_shapes[0]
            is_uniform = metadata.field_schema[field].get("per_sample_shapes") is None

            if is_uniform and first_shape and first_shape[0] > 0:
                # A contiguous batch gives as_nested_tensor a zero-copy jagged view;
                # its internal arange uses the row length as step, which must be positive.
                batch = torch.empty((size, *first_shape), dtype=dtype, device="cpu")
                destinations[start:end] = batch.unbind()
                packed[field] = torch.nested.as_nested_tensor(batch, layout=torch.jagged, device="cpu")
            elif all(len(s) == 0 for s in field_shapes):
                scalars = torch.empty(size, dtype=dtype, device="cpu")
                destinations[start:end] = scalars.unbind()
                packed[field] = scalars
            elif all(s and s[1:] == first_shape[1:] for s in field_shapes):
                tail = first_shape[1:]
                lengths = [s[0] for s in field_shapes]
                offsets = list(accumulate(lengths, initial=0))
                field_values = torch.empty((offsets[-1], *tail), dtype=dtype, device="cpu")
                destinations[start:end] = field_values.split(lengths)
                packed[field] = torch.nested.nested_tensor_from_jagged(
                    field_values,
                    offsets=torch.tensor(offsets, dtype=torch.int64, device="cpu"),
                    min_seqlen=min(lengths),
                    max_seqlen=max(lengths),
                )

        values = self.storage_client.get(
            keys=keys,
            shapes=shapes,
            dtypes=dtypes,
            custom_backend_meta=backend_meta,
            _destinations=destinations if packed else None,
        )
        return values, packed

    def close(self) -> None:
        """Drain workers and release transfer buffers while keeping shared storage mounted."""
        super().close()
        client = getattr(self, "storage_client", None)
        if client is not None:
            client.close(unmount=False)
