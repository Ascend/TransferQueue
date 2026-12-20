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

import pickle
from threading import Thread

import pytest
import torch
import zmq
from omegaconf import OmegaConf
from tensordict import TensorDict

from transfer_queue.client import TransferQueueClient
from transfer_queue.dataloader.streaming_dataloader import StreamingDataLoader
from transfer_queue.dataloader.streaming_dataset import StreamingDataset, chunk_batch_fn
from transfer_queue.metadata import BatchMeta, extract_field_schema
from transfer_queue.utils.enum_utils import Role
from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType, ZMQServerInfo


class _MinimalController:
    """In-process ZMQ ROUTER answering HANDSHAKE and GET_CONSUMPTION for real TransferQueueClient tests."""

    def __init__(self, *, consumed: bool = True) -> None:
        self.controller_id = "ctrl_streaming_test"
        self.consumed = consumed
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.ROUTER)
        port = self.socket.bind_to_random_port("tcp://127.0.0.1")
        self.zmq_server_info = ZMQServerInfo(
            role=Role.CONTROLLER,
            id=self.controller_id,
            ip="127.0.0.1",
            ports={
                "request_handle_socket": port,
                "handshake_socket": port,
                "data_status_update_socket": port,
            },
        )
        self.running = True
        self.thread = Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        poller = zmq.Poller()
        poller.register(self.socket, zmq.POLLIN)
        while self.running:
            socks = dict(poller.poll(50))
            if self.socket not in socks:
                continue
            frames = self.socket.recv_multipart(copy=False)
            identity = frames.pop(0)
            req = ZMQMessage.deserialize(frames)
            if req.request_type == ZMQRequestType.HANDSHAKE:
                resp = ZMQMessage.create(
                    request_type=ZMQRequestType.HANDSHAKE_ACK,
                    sender_id=self.controller_id,
                    receiver_id=req.sender_id,
                    body={"message": "ok"},
                )
            elif req.request_type == ZMQRequestType.GET_CONSUMPTION:
                resp = ZMQMessage.create(
                    request_type=ZMQRequestType.CONSUMPTION_RESPONSE,
                    sender_id=self.controller_id,
                    receiver_id=req.sender_id,
                    body={"global_index": [0], "consumption_status": [1 if self.consumed else 0]},
                )
            else:
                continue
            self.socket.send_multipart([identity, *resp.serialize()])

    def stop(self) -> None:
        self.running = False
        self.thread.join(timeout=2.0)
        self.socket.close(linger=0)
        self.context.term()


def _static_fetch_batch_fn(tq_client, data_fields, batch_size, partition_id, task_name, sampling_config, batch_index):
    td = TensorDict({"a": torch.arange(batch_size, dtype=torch.float32).unsqueeze(-1)}, batch_size=(batch_size,))
    meta = BatchMeta(global_indexes=list(range(batch_size)), partition_ids=[partition_id] * batch_size)
    return td, meta


def _make_dataset_config(controller_info: ZMQServerInfo, *, include_zmq_info: bool = True):
    su_info = ZMQServerInfo(role=Role.STORAGE, id="su_0", ip="127.0.0.1", ports={"put_get_socket": 19999})
    storage_cfg = {"zmq_info": {"su_0": su_info}} if include_zmq_info else {}
    return OmegaConf.create(
        {
            "controller": {"zmq_info": controller_info},
            "backend": {"storage_backend": "SimpleStorage", "SimpleStorage": storage_cfg},
        },
        flags={"allow_objects": True},
    )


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


def test_streaming_dataset_real_client_close_atomic_init_and_pickle_guard(monkeypatch):
    """Real TransferQueueClient rolls back on init failure, guards pickle while active, and closes cleanly."""
    controller = _MinimalController(consumed=True)
    created_clients: list[TransferQueueClient] = []
    orig_client_cls = TransferQueueClient

    def _spy_client(client_id, controller_info):
        client = orig_client_cls(client_id, controller_info)
        created_clients.append(client)
        return client

    monkeypatch.setattr("transfer_queue.dataloader.streaming_dataset.TransferQueueClient", _spy_client)

    try:
        # 1. Partial-init safety: close() works on an uninitialized instance without AttributeError.
        StreamingDataset.__new__(StreamingDataset).close()

        # 2. Failed initialize_storage_manager rolls back and closes the real TransferQueueClient atomically.
        bad_ds = StreamingDataset(
            config=_make_dataset_config(controller.zmq_server_info, include_zmq_info=False),
            batch_size=2,
            micro_batch_size=1,
            data_fields=["a"],
            partition_id="p0",
            task_name="t0",
            dp_rank=0,
            should_check_consumption_status=True,
        )
        with pytest.raises(ValueError, match="zmq_info"):
            list(bad_ds)
        assert bad_ds._tq_client is None
        assert len(created_clients) == 1
        failed_client = created_clients[0]
        assert failed_client._loop.is_closed()
        assert not failed_client._thread.is_alive()
        assert not failed_client._finalizer.alive

        # Retrying after fixing config creates a fresh client and succeeds.
        bad_ds.config = _make_dataset_config(controller.zmq_server_info, include_zmq_info=True)
        loader = StreamingDataLoader(bad_ds, num_workers=0)
        assert list(loader) == []
        assert len(created_clients) == 2
        active_client = created_clients[1]
        assert bad_ds._tq_client is active_client
        assert active_client._thread.is_alive()

        # 3. Re-iterating reuses the same client; pickling with an active client fails fast.
        assert list(loader) == []
        assert len(created_clients) == 2
        with pytest.raises(RuntimeError, match="active TransferQueueClient"):
            pickle.dumps(bad_ds)

        # Populate buffer to verify close() clears buffered batches and resets batch_index.
        bad_ds.buffer.append(
            (
                TensorDict({"a": torch.zeros(2, 1)}, batch_size=(2,)),
                BatchMeta(global_indexes=[0, 1], partition_ids=["p0"] * 2),
            )
        )
        bad_ds.batch_index = 1

        # 4. loader.close() shuts down the real client cleanly, clears buffer, is idempotent, and re-enables pickling.
        loader.close()
        assert bad_ds._tq_client is None
        assert bad_ds.buffer == []
        assert bad_ds.batch_index == 0
        assert active_client._loop.is_closed()
        assert not active_client._thread.is_alive()
        assert not active_client._finalizer.alive
        loader.close()
        assert pickle.loads(pickle.dumps(bad_ds))._tq_client is None
    finally:
        controller.stop()


def test_streaming_dataloader_close_shuts_down_persistent_workers():
    """StreamingDataLoader.close() shuts down persistent worker processes and clears _iterator."""
    controller = _MinimalController(consumed=False)
    ds = StreamingDataset(
        config=_make_dataset_config(controller.zmq_server_info, include_zmq_info=True),
        batch_size=2,
        micro_batch_size=1,
        data_fields=["a"],
        partition_id="p0",
        task_name="t0",
        dp_rank=0,
        should_check_consumption_status=False,
        fetch_batch_fn=_static_fetch_batch_fn,
    )
    loader = StreamingDataLoader(ds, num_workers=1, persistent_workers=True, prefetch_factor=1)
    try:
        it = iter(loader)
        batch, meta = next(it)
        assert batch.batch_size == (1,)
        assert meta.size == 1
        assert loader._iterator is not None
        workers = list(loader._iterator._workers)
        assert len(workers) == 1 and workers[0].is_alive()

        loader.close()
        assert loader._iterator is None
        for w in workers:
            w.join(timeout=5.0)
            assert not w.is_alive()
        # Idempotent second close.
        loader.close()
    finally:
        loader.close()
        controller.stop()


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
