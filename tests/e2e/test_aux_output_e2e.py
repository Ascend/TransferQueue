# Copyright 2026 Huawei Technologies Co., Ltd.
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

"""End-to-end coverage for auxiliary object-store references, reads, and checkpoints."""

import sys
import types
from unittest.mock import Mock
from uuid import uuid4

import pytest
import ray
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorStack, TensorDict

import transfer_queue as tq
from transfer_queue.metadata import BatchMeta
from transfer_queue.utils.serial_utils import decode, encode

ROUTES_SLOT = "__routes__"
TOPK_SLOT = "__topk__"
HIDDEN_SLOT = "__hidden__"


@pytest.fixture(scope="module")
def ray_cluster():
    started_here = not ray.is_initialized()
    if started_here:
        ray.init(address="local", num_cpus=4, include_dashboard=False)
    yield
    if started_here:
        ray.shutdown()


def test_aux_ref_segments_and_msgpack():
    spans = [("v1/aa", 0, 2), ("v1/bb", 2, 4), ("v2/tail-1", 4, 5)]
    reference = tq.AuxRef.from_spans(spans, seq_len=7)
    assert [segment.dir_prefix for segment in reference.segments] == ["v1/", "v2/"]
    assert reference.to_spans() == spans

    padding_reference = reference.zero_like(3)
    assert padding_reference.to_spans() == []
    assert padding_reference.probe_span() == ("v1/aa", 0, 1)

    with pytest.raises(ValueError, match="contiguous"):
        tq.AuxRef.from_spans([("v1/aa", 0, 2), ("v1/bb", 3, 4)], seq_len=4)

    metadata = BatchMeta(
        global_indexes=[0],
        partition_ids=["train"],
        field_schema={},
        _custom_backend_meta=[{ROUTES_SLOT: reference.to_meta()}],
    )
    restored = decode(encode({"metadata": metadata}))["metadata"]
    assert tq.AuxRef.from_meta(restored._custom_backend_meta[0][ROUTES_SLOT]) == reference


def test_aux_output_kv_and_checkpoint_roundtrip(ray_cluster, tmp_path, monkeypatch):
    monkeypatch.setenv("TQ_RAY_NAMESPACE", f"tq-aux-{uuid4().hex}")
    base_config = OmegaConf.create(
        {"backend": {"SimpleStorage": {"num_data_storage_units": 1, "total_storage_size": 32}}}
    )
    tq.init(base_config)
    try:
        with pytest.raises(RuntimeError, match="aux_object_store is not configured"):
            tq.get_aux_store()
    finally:
        tq.close()

    objects: dict[str, bytes] = {}
    experts = torch.tensor([1, 2, 3], dtype=torch.uint16).view(3, 1, 1)
    ids = torch.arange(8, dtype=torch.int32).reshape(4, 2)
    hidden = torch.arange(12, dtype=torch.float32).reshape(4, 3).to(torch.bfloat16)
    payloads = {
        b"routes": (0, {"routed_experts": experts[:2]}),
        b"tail": (2, {"routed_experts": experts[2:]}),
        b"teacher": (0, {"topk_token_ids": ids, "topk_logprobs": -ids.float()}),
        b"hidden": (0, {"hidden_states": hidden}),
    }

    def read_aux_fields_batch(store, spans_list, fields, *, out=None):
        rows = []
        for row_index, spans in enumerate(spans_list):
            row = {}
            for field in fields:
                chunks = []
                for key, start, end in spans:
                    offset, data = payloads[store.get(key)]
                    chunks.append(data[field][start - offset : end - offset])
                row[field] = torch.cat(chunks)
                if out is not None and out[row_index] is not None and field in out[row_index]:
                    out[row_index][field].copy_(row[field])
            rows.append((row, None, None))
        return rows

    store = Mock(
        get=objects.get,
        put_batch=lambda keys, values: objects.update(zip(keys, values, strict=True)),
        close=Mock(),
    )
    create_store = Mock(return_value=store)
    object_store_module = types.SimpleNamespace(
        create_aux_object_store=create_store,
        read_aux_fields_batch=read_aux_fields_batch,
        _get_batch=lambda active_store, keys, *_: {key: memoryview(active_store.get(key)) for key in keys},
    )
    for name, module in (
        ("vllm", types.ModuleType("vllm")),
        ("vllm.distributed", types.ModuleType("vllm.distributed")),
        ("vllm.distributed.aux_output_connector", types.ModuleType("vllm.distributed.aux_output_connector")),
        ("vllm.distributed.aux_output_connector.object_store", object_store_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setenv("TQ_RAY_NAMESPACE", f"tq-aux-{uuid4().hex}")
    tq.init(
        OmegaConf.merge(
            base_config,
            {
                "aux_object_store": {
                    "enable": True,
                    "object_store": "pkg.CustomStore",
                    "object_store_extra_config": {"bucket": "aux-test"},
                    "restore_key_prefix": "new/",
                    "slots": {
                        ROUTES_SLOT: {"routed_experts": "routed_experts"},
                        TOPK_SLOT: {"teacher_ids": "topk_token_ids", "teacher_logprobs": "topk_logprobs"},
                        HIDDEN_SLOT: {"hidden_states": "hidden_states"},
                    },
                }
            },
        )
    )
    try:
        references = {
            ROUTES_SLOT: tq.AuxRef.from_spans([("v1/aa", 0, 2), ("v2/tail-1", 2, 3)], seq_len=4),
            TOPK_SLOT: tq.AuxRef.from_spans([("teacher/bb", 1, 3)], seq_len=4),
            HIDDEN_SLOT: tq.AuxRef.from_spans([("hidden/cc", 0, 4)], seq_len=4),
        }
        keys = ["sample", "pad"]
        fields = TensorDict({"score": torch.ones(2, 1)}, batch_size=[2])
        for slot, reference in references.items():
            fields[slot] = NonTensorStack(reference, reference.zero_like(2))
        tq.kv_batch_put(keys, "train", fields=fields)

        assert set(tq.kv_exists(["sample"], "train")["sample"]) == {
            "hidden_states",
            "routed_experts",
            "score",
            "teacher_ids",
            "teacher_logprobs",
        }
        raw = tq.kv_batch_get(keys, "train", resolve_aux=False)
        create_store.assert_not_called()
        for slot, reference in references.items():
            assert raw[slot][0] == reference

        objects.update({"v1/aa": b"routes", "v2/tail-1": b"tail", "teacher/bb": b"teacher", "hidden/cc": b"hidden"})
        pad = tq.kv_batch_get(["pad"], "train")
        assert tq.get_aux_store() is store
        create_store.assert_called_once_with("pkg.CustomStore", {"bucket": "aux-test"})
        assert not pad["routed_experts"].values().any()

        checkpoint_dir = tmp_path / "ckpt"
        tq.save_checkpoint(checkpoint_dir)
        tq.kv_clear(keys, "train")
        objects.clear()
        tq.load_checkpoint(checkpoint_dir)
        assert len(objects) == 4 and all(key.startswith("new/") for key in objects)

        restored = tq.kv_batch_get(keys, "train")
        torch.testing.assert_close(restored["score"].to_padded_tensor(0), fields["score"])
        routes = restored["routed_experts"]
        assert routes.dtype == torch.int16 and routes.offsets().tolist() == [0, 4, 6]
        assert routes.values().flatten().tolist() == [1, 2, 3, 0, 0, 0]
        expected_ids = torch.zeros(6, 2, dtype=torch.int32)
        expected_ids[1:3] = ids[1:3]
        torch.testing.assert_close(restored["teacher_ids"].values(), expected_ids)
        torch.testing.assert_close(restored["teacher_logprobs"].values(), -expected_ids.float())
        assert restored["hidden_states"].dtype == torch.bfloat16
        torch.testing.assert_close(restored["hidden_states"].values()[:4], hidden)

        tq.kv_clear(keys, "train", fields=["routed_experts"])
        assert "routed_experts" not in tq.kv_exists(["sample"], "train")["sample"]
    finally:
        tq.close()
    store.close.assert_called_once()
