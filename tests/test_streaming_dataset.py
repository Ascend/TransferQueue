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

import gc
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from transfer_queue.dataloader.streaming_dataloader import StreamingDataLoader
from transfer_queue.dataloader.streaming_dataset import StreamingDataset, chunk_batch_fn
from transfer_queue.metadata import BatchMeta, extract_field_schema


def test_chunk_batch_fn_dense():
    td = TensorDict(
        {"a": torch.arange(6).reshape(3, 2), "b": torch.arange(3).reshape(3, 1)},
        batch_size=(3,),
    )
    meta = BatchMeta(global_indexes=[0, 1, 2], partition_ids=["p"] * 3)
    chunks = chunk_batch_fn(td, meta, micro_batch_size=2)
    assert len(chunks) == 2
    assert chunks[0][0].batch_size == (2,)
    assert chunks[1][0].batch_size == (1,)
    assert torch.equal(chunks[0][0]["a"], torch.tensor([[0, 1], [2, 3]]))
    assert torch.equal(chunks[0][0]["b"], torch.tensor([[0], [1]]))
    assert torch.equal(chunks[1][0]["a"], torch.tensor([[4, 5]]))
    assert torch.equal(chunks[1][0]["b"], torch.tensor([[2]]))


def test_chunk_batch_fn_mixed_dense_and_jagged():
    values = [torch.tensor([1, 2]), torch.tensor([3, 4, 5]), torch.tensor([6])]
    nested = torch.nested.as_nested_tensor(values, layout=torch.jagged)
    td = TensorDict({"a": nested, "b": torch.arange(3)}, batch_size=(3,))
    meta = BatchMeta(global_indexes=[0, 1, 2], partition_ids=["p"] * 3, field_schema=extract_field_schema(td))
    chunks = chunk_batch_fn(td, meta, micro_batch_size=2)
    assert len(chunks) == 2
    assert chunks[0][0].batch_size == (2,)
    assert chunks[1][0].batch_size == (1,)
    assert chunks[0][0]["a"].is_nested
    assert torch.equal(chunks[0][0]["a"][0], torch.tensor([1, 2]))
    assert torch.equal(chunks[0][0]["a"][1], torch.tensor([3, 4, 5]))
    assert torch.equal(chunks[0][0]["b"], torch.tensor([0, 1]))
    assert chunks[1][0]["a"].is_nested
    assert torch.equal(chunks[1][0]["a"][0], torch.tensor([6]))
    assert torch.equal(chunks[1][0]["b"], torch.tensor([2]))
    assert [chunk_meta.global_indexes for _, chunk_meta in chunks] == [[0, 1], [2]]
    for chunk_td, chunk_meta in chunks:
        assert chunk_meta.get_shapes("a") == [tuple(value.shape) for value in chunk_td["a"].unbind()]
        assert chunk_meta.get_shapes("b") == [(1,)] * len(chunk_meta)


def test_streaming_dataset_closes_owned_client_on_close_context_and_gc(monkeypatch):
    """StreamingDataset reuses its client across passes and closes it on close(), context exit, and GC."""
    created: list[object] = []

    class _FakeTQClient:
        def __init__(self, client_id, controller_info):
            self.client_id = client_id
            self.closed = False
            self.storage_inited = False
            created.append(self)

        def initialize_storage_manager(self, *, manager_type, config):
            self.storage_inited = True

        def check_consumption_status(self, task_name, partition_id):
            return True

        def close(self):
            self.closed = True

    monkeypatch.setattr("transfer_queue.dataloader.streaming_dataset.TransferQueueClient", _FakeTQClient)

    cfg = OmegaConf.create(
        {
            "controller": {"zmq_info": SimpleNamespace(id="c0")},
            "backend": {"storage_backend": "SimpleStorage", "SimpleStorage": {}},
        },
        flags={"allow_objects": True},
    )

    # 1. Explicit close() and multi-pass client reuse on the same dataset.
    ds = StreamingDataset(
        config=cfg,
        batch_size=2,
        micro_batch_size=1,
        data_fields=["a"],
        partition_id="p0",
        task_name="t0",
        dp_rank=0,
        should_check_consumption_status=True,
    )
    assert list(ds) == []
    assert list(ds) == []
    assert len(created) == 1 and created[0].storage_inited and not created[0].closed
    ds.close()
    assert created[0].closed
    ds.close()  # idempotent

    # 2. Context manager exit closes owned client.
    with StreamingDataset(
        config=cfg,
        batch_size=2,
        micro_batch_size=1,
        data_fields=["a"],
        partition_id="p0",
        task_name="t0",
        dp_rank=0,
        should_check_consumption_status=True,
    ) as ctx_ds:
        assert list(ctx_ds) == []
        assert len(created) == 2 and not created[1].closed
    assert created[1].closed

    # 3. Dropping reference + GC closes owned client automatically, and StreamingDataLoader.close() forwards.
    ds_gc = StreamingDataset(
        config=cfg,
        batch_size=2,
        micro_batch_size=1,
        data_fields=["a"],
        partition_id="p0",
        task_name="t0",
        dp_rank=0,
        should_check_consumption_status=True,
    )
    assert list(ds_gc) == []
    assert len(created) == 3 and not created[2].closed
    del ds_gc
    gc.collect()
    assert created[2].closed

    ds_loader = StreamingDataset(
        config=cfg,
        batch_size=2,
        micro_batch_size=1,
        data_fields=["a"],
        partition_id="p0",
        task_name="t0",
        dp_rank=0,
        should_check_consumption_status=True,
    )
    loader = StreamingDataLoader(ds_loader, num_workers=0)
    assert list(loader) == []
    assert len(created) == 4 and not created[3].closed
    loader.close()
    assert created[3].closed


def test_chunk_batch_fn_strided():
    values = [torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6], [7, 8]])]
    nested = torch.nested.as_nested_tensor(values, layout=torch.strided)
    td = TensorDict({"a": nested}, batch_size=(2,))
    meta = BatchMeta(global_indexes=[0, 1], partition_ids=["p"] * 2)
    chunks = chunk_batch_fn(td, meta, micro_batch_size=1)
    assert len(chunks) == 2
    assert chunks[0][0].batch_size == (1,)
    assert chunks[0][0]["a"].is_nested
    assert torch.equal(chunks[0][0]["a"][0], torch.tensor([[1, 2], [3, 4]]))
    assert chunks[1][0].batch_size == (1,)
    assert chunks[1][0]["a"].is_nested
    assert torch.equal(chunks[1][0]["a"][0], torch.tensor([[5, 6], [7, 8]]))
