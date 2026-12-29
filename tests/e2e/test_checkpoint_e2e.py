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

"""End-to-end tests for save_checkpoint and load_checkpoint.

Run with:
    pytest tests/e2e/test_checkpoint_e2e.py -v
"""

import json
import os
import pickle
from unittest.mock import Mock

import pytest
import ray
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorStack, TensorDict

import transfer_queue as tq

os.environ["RAY_DEDUP_LOGS"] = "0"

_TQ_CONFIG = OmegaConf.create(
    {
        "backend": {
            "storage_backend": "SimpleStorage",
            "SimpleStorage": {
                "total_storage_size": 200,
                "num_data_storage_units": 2,
            },
        },
    }
)
_AUX_OBJECT_STORE = {
    "object_store": "mooncake",
    "extra_config": {"hard_pin": True},
    "restore_key_prefix": "new/",
}


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ray_init():
    if not ray.is_initialized():
        ray.init(namespace="TestCheckpointE2E")
    yield
    if ray.is_initialized():
        ray.shutdown()


@pytest.fixture(scope="module", params=[{}], ids=["simple_storage"])
def tq_system(ray_init, request):
    tq.init(OmegaConf.merge(_TQ_CONFIG, request.param))
    yield
    tq.close()


@pytest.fixture
def controller(tq_system):
    return ray.get_actor("TransferQueueController", namespace="transfer_queue")


@pytest.fixture(autouse=True)
def cleanup_partitions(controller):
    yield
    try:
        for pid in ray.get(controller.list_partitions.remote()):
            ray.get(controller.clear_partition.remote(pid))
    except Exception:
        pass


@pytest.fixture
def checkpoint_dir(tmp_path):
    return tmp_path / "checkpoint"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _assert_tensor_equal(a, b, msg=""):
    if (isinstance(a, torch.Tensor) and a.is_nested) or (isinstance(b, torch.Tensor) and b.is_nested):
        for t1, t2 in zip(list(a), list(b), strict=True):
            assert torch.equal(t1, t2), f"{msg} mismatch"
    else:
        assert torch.equal(a, b), f"{msg} mismatch"


# ---------------------------------------------------------------------------
# basic save / load roundtrip
# ---------------------------------------------------------------------------


class TestCheckpointRoundtrip:
    """Standard data → save → verify files → wipe → load → verify data."""

    @pytest.mark.parametrize("tq_system", [{"aux_object_store": _AUX_OBJECT_STORE}], indirect=True, ids=["aux_output"])
    def test_aux_output_fields(self, tq_system, checkpoint_dir, monkeypatch):
        from transfer_queue.aux_output import client_ops
        from transfer_queue.aux_output.adapter import VllmAuxStoreAdapter

        # Store bytes separately from keys so reads after restore exercise the remapped directories.
        objects = {"v1/aa": b"routes", "v2/tail-1": b"tail", "teacher/bb": b"teacher"}
        ids = torch.arange(8, dtype=torch.int32).reshape(4, 2)
        payloads = {
            b"routes": (0, {"routed_experts": torch.tensor([1, 2], dtype=torch.uint16).view(2, 1, 1)}),
            b"tail": (2, {"routed_experts": torch.tensor([3], dtype=torch.uint16).view(1, 1, 1)}),
            b"teacher": (0, {"topk_token_ids": ids, "topk_logprobs": -ids.float(), "hidden_states": ids.bfloat16()}),
        }
        store = Mock(get=objects.get, put_batch=lambda keys, values: objects.update(zip(keys, values, strict=True)))

        def read_fields(store, spans_list, fields, *, out=None):
            rows = []
            for i, spans in enumerate(spans_list):
                row = {}
                for field in fields:
                    chunks = []
                    for key, start, end in spans:
                        offset, data = payloads[store.get(key)]
                        chunks.append(data[field][start - offset : end - offset])
                    row[field] = torch.cat(chunks)
                    if out is not None:
                        out[i][field].copy_(row[field])
                rows.append((row, None, None))
            return rows

        def get_batch(store, keys, deadline, timeout_s):
            return {key: memoryview(store.get(key)) for key in keys}

        batch_reader = Mock(wraps=get_batch)
        adapter = VllmAuxStoreAdapter(store, read_fields, get_batch_fn=batch_reader)
        factory = Mock(return_value=adapter)
        monkeypatch.setattr(client_ops, "create_aux_store_adapter", factory)
        route = tq.AuxRef.from_spans([("v1/aa", 0, 2), ("v2/tail-1", 2, 3)], seq_len=4)
        teacher = tq.AuxRef.from_spans([("teacher/bb", 1, 3)], seq_len=4)
        fields = TensorDict(
            {
                "score": torch.ones(2, 1),
                tq.AUX_SLOT: NonTensorStack(route, route.zero_like(2)),
                tq.AUX_TEACHER_SLOT: NonTensorStack(teacher, teacher.zero_like(2)),
                tq.AUX_TEACHER_HIDDEN_SLOT: NonTensorStack(teacher, teacher.zero_like(2)),
            },
            batch_size=[2],
        )
        keys = ["sample", "pad"]
        meta = tq.kv_batch_put(keys, "train", fields=fields)
        assert set(meta.fields) == {
            "score",
            "routed_experts",
            "teacher_ids",
            "teacher_logprobs",
            "teacher_hidden_states",
        }
        raw = tq.kv_batch_get(keys, "train", resolve_aux=False)
        assert raw[tq.AUX_SLOT][0] == route and raw[tq.AUX_TEACHER_SLOT][0] == teacher
        scores = tq.kv_batch_get(keys, "train", select_fields=["score"])
        _assert_tensor_equal(scores["score"], fields["score"])
        factory.assert_not_called()

        # A padding-only read probes the field shapes and dtypes before the first real sample.
        pad = tq.kv_batch_get(["pad"], "train")
        assert not pad["routed_experts"].values().any() and pad["teacher_hidden_states"].dtype == torch.bfloat16
        assert tq.get_aux_store() is adapter
        factory.assert_called_once_with("mooncake", {"hard_pin": True})

        tq.save_checkpoint(checkpoint_dir)
        metadata = json.loads((checkpoint_dir / "metadata.json").read_text())
        assert metadata["aux_saved"] and metadata["storage_saved"]
        assert len(json.loads((checkpoint_dir / "aux_manifest.json").read_text())["objects"]) == 3

        # A failed batch read must leave the previous checkpoint usable.
        tq.kv_put("sample", "train", fields={"score": torch.zeros(1)})
        batch_reader.side_effect = RuntimeError("auxiliary object dropped")
        with pytest.raises(RuntimeError, match="dropped"):
            tq.save_checkpoint(checkpoint_dir)

        with monkeypatch.context() as unconfigured:
            unconfigured.setattr(tq.get_client(), "_aux", None)
            with pytest.raises(RuntimeError, match="aux_object_store is not configured"):
                tq.kv_batch_put(keys, "train", fields=fields)
            with pytest.raises(RuntimeError, match="aux_object_store is not configured"):
                tq.load_checkpoint(checkpoint_dir)
        _assert_tensor_equal(
            tq.kv_batch_get(["sample"], "train", select_fields=["score"])["score"],
            torch.zeros(1, 1),
        )

        tq.kv_clear(keys, "train")
        objects.clear()
        tq.load_checkpoint(checkpoint_dir)
        assert len(objects) == 3 and all(key.startswith("new/") for key in objects)
        restored = tq.kv_batch_get(keys, "train")
        _assert_tensor_equal(restored["score"], fields["score"])
        routes = restored["routed_experts"]
        assert routes.dtype == torch.int16 and routes.offsets().tolist() == [0, 4, 6]
        assert routes.values().flatten().tolist() == [1, 2, 3, 0, 0, 0]
        expected = torch.zeros(6, 2, dtype=torch.int32)
        expected[1:3] = ids[1:3]
        torch.testing.assert_close(restored["teacher_ids"].values(), expected)
        torch.testing.assert_close(restored["teacher_logprobs"].values(), -expected.float())
        torch.testing.assert_close(restored["teacher_hidden_states"].values(), expected.bfloat16())

        with pytest.raises(ValueError, match="must be cleared together"):
            tq.kv_clear(["sample"], "train", fields=["teacher_ids"])
        tq.kv_clear(
            ["sample"], "train", fields=["routed_experts", "teacher_ids", "teacher_logprobs", "teacher_hidden_states"]
        )
        assert tq.kv_exists(["sample"], "train") == {"sample": ["score"]}

    def test_tensor_fields(self, tq_system, checkpoint_dir, controller):
        # Define test data
        keys = ["k0", "k1"]
        partition_id = "p_tensor"
        input_ids = torch.tensor([[1, 2], [3, 4]])
        attention_mask = torch.ones(2, 2)

        # Put
        tq.kv_batch_put(
            keys=keys,
            partition_id=partition_id,
            fields=TensorDict({"input_ids": input_ids, "attention_mask": attention_mask}, batch_size=len(keys)),
            tags=[{} for _ in keys],
        )

        # Save
        tq.save_checkpoint(checkpoint_dir)

        # Check saved state: expected files exist
        assert (checkpoint_dir / "metadata.json").exists()
        rust = ray.get(controller.get_config.remote()).controller.backend == "rust"
        controller_state_file = "controller_state.msgpack" if rust else "controller_state.pkl"
        assert (checkpoint_dir / controller_state_file).exists()
        su_dir = checkpoint_dir / "simple_storage"
        assert su_dir.exists()
        assert (su_dir / "storage_unit_info.json").exists()
        with open(checkpoint_dir / "metadata.json") as f:
            meta = json.load(f)
        assert meta["storage_saved"] is True

        # Wipe controller state so load has real work to do
        ray.get(controller.clear_partition.remote(partition_id))
        assert ray.get(controller.list_partitions.remote()) == []

        # Load
        tq.load_checkpoint(checkpoint_dir)

        # Check loaded state: partition and data restored
        assert partition_id in ray.get(controller.list_partitions.remote())
        retrieved = tq.kv_batch_get(keys=keys, partition_id=partition_id)
        _assert_tensor_equal(retrieved["input_ids"], input_ids)
        _assert_tensor_equal(retrieved["attention_mask"], attention_mask)

    def test_controller_metadata(self, tq_system, checkpoint_dir, controller):
        # Define test data
        keys = ["a0", "a1", "a2"]
        partition_id = "p_meta"
        input_ids = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        tags = [{"idx": i} for i in range(3)]

        # Put
        tq.kv_batch_put(
            keys=keys,
            partition_id=partition_id,
            fields=TensorDict({"input_ids": input_ids, "attention_mask": torch.ones(3, 3)}, batch_size=len(keys)),
            tags=tags,
        )

        # Save
        tq.save_checkpoint(checkpoint_dir)

        # Wipe
        ray.get(controller.clear_partition.remote(partition_id))

        # Load
        tq.load_checkpoint(checkpoint_dir)

        # Check loaded state: key mapping and tags intact
        snapshot = ray.get(controller.get_partition_snapshot.remote(partition_id))
        for i, key in enumerate(keys):
            assert key in snapshot.keys_mapping
            gidx = snapshot.keys_mapping[key]
            assert snapshot.custom_meta[gidx]["idx"] == i

    def test_multiple_partitions(self, tq_system, checkpoint_dir, controller):
        # Define test data
        partitions_data = {f"part_{i}": (torch.full((2, 4), i, dtype=torch.long), torch.ones(2, 4)) for i in range(3)}

        # Put
        for pid, (iids, mask) in partitions_data.items():
            tq.kv_batch_put(
                keys=[f"{pid}_k0", f"{pid}_k1"],
                partition_id=pid,
                fields=TensorDict({"input_ids": iids, "attention_mask": mask}, batch_size=2),
                tags=[{}, {}],
            )

        # Save
        tq.save_checkpoint(checkpoint_dir)

        # Wipe
        for pid in partitions_data:
            ray.get(controller.clear_partition.remote(pid))

        # Load
        tq.load_checkpoint(checkpoint_dir)

        # Check loaded state
        for pid, (iids, _) in partitions_data.items():
            retrieved = tq.kv_batch_get(keys=[f"{pid}_k0", f"{pid}_k1"], partition_id=pid, select_fields=["input_ids"])
            _assert_tensor_equal(retrieved["input_ids"], iids)

    def test_user_metadata_preserved(self, tq_system, checkpoint_dir):
        # Define test data
        keys = ["m0"]

        # Put
        tq.kv_batch_put(
            keys=keys,
            partition_id="p_usermeta",
            fields=TensorDict(
                {"input_ids": torch.tensor([[10, 20]]), "attention_mask": torch.ones(1, 2)}, batch_size=1
            ),
            tags=[{}],
        )

        # Save with user metadata
        tq.save_checkpoint(checkpoint_dir, metadata={"iteration": 42, "loss": 0.5})

        # Check saved state: user metadata written correctly
        with open(checkpoint_dir / "metadata.json") as f:
            meta = json.load(f)
        assert meta["user_metadata"]["iteration"] == 42
        assert meta["user_metadata"]["loss"] == pytest.approx(0.5)

    def test_non_tensor_fields(self, tq_system, checkpoint_dir, controller):
        # Define test data
        keys = ["t0", "t1"]
        partition_id = "p_str"
        input_ids = torch.tensor([[1, 2], [3, 4]])
        fields = TensorDict(
            {"input_ids": input_ids, "text": NonTensorStack("hello", "world")},
            batch_size=2,
        )

        # Put
        tq.kv_batch_put(keys=keys, partition_id=partition_id, fields=fields, tags=[{}, {}])

        # Save
        tq.save_checkpoint(checkpoint_dir)

        # Wipe
        ray.get(controller.clear_partition.remote(partition_id))

        # Load
        tq.load_checkpoint(checkpoint_dir)

        # Check loaded state
        retrieved = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["input_ids"])
        _assert_tensor_equal(retrieved["input_ids"], input_ids)

    def test_nested_tensor_fields(self, tq_system, checkpoint_dir, controller):
        # Define test data
        keys = ["j0", "j1", "j2"]
        partition_id = "p_jagged"

        # Put (variable-length sequences)
        for i, key in enumerate(keys):
            tq.kv_put(
                key=key,
                partition_id=partition_id,
                fields=TensorDict({"seq": torch.arange(i + 1, dtype=torch.float).unsqueeze(0)}, batch_size=1),
                tag=None,
            )

        # Save
        tq.save_checkpoint(checkpoint_dir)

        # Wipe
        ray.get(controller.clear_partition.remote(partition_id))

        # Load
        tq.load_checkpoint(checkpoint_dir)

        # Check loaded state
        retrieved = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["seq"])
        for i, component in enumerate(retrieved["seq"].unbind()):
            _assert_tensor_equal(component, torch.arange(i + 1, dtype=torch.float))


# ---------------------------------------------------------------------------
# include_storage=False (SimpleStorage override)
# ---------------------------------------------------------------------------


class TestIncludeStorageFalse:
    """For SimpleStorage, include_storage=False is silently forced to True."""

    def test_storage_saved_is_true(self, tq_system, checkpoint_dir):
        # Define test data + Put
        tq.kv_batch_put(
            keys=["n0"],
            partition_id="p_nometa",
            fields=TensorDict({"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}, batch_size=1),
            tags=[{}],
        )

        # Save with include_storage=False
        tq.save_checkpoint(checkpoint_dir, include_storage=False)

        # Check saved state: storage_saved must be True and directory must exist
        with open(checkpoint_dir / "metadata.json") as f:
            meta = json.load(f)
        assert meta["storage_saved"] is True
        assert (checkpoint_dir / "simple_storage").exists()

    def test_both_restored_after_load(self, tq_system, checkpoint_dir, controller):
        # Define test data
        keys = ["n0", "n1"]
        partition_id = "p_nometa2"
        input_ids = torch.tensor([[5, 6], [7, 8]])

        # Put
        tq.kv_batch_put(
            keys=keys,
            partition_id=partition_id,
            fields=TensorDict({"input_ids": input_ids, "attention_mask": torch.ones(2, 2)}, batch_size=len(keys)),
            tags=[{} for _ in keys],
        )

        # Save
        tq.save_checkpoint(checkpoint_dir, include_storage=False)

        # Wipe
        ray.get(controller.clear_partition.remote(partition_id))

        # Load
        tq.load_checkpoint(checkpoint_dir)

        # Check loaded state: both controller and storage restored
        assert partition_id in ray.get(controller.list_partitions.remote())
        snapshot = ray.get(controller.get_partition_snapshot.remote(partition_id))
        for key in keys:
            assert key in snapshot.keys_mapping
        retrieved = tq.kv_batch_get(keys=keys, partition_id=partition_id)
        _assert_tensor_equal(retrieved["input_ids"], input_ids)


# ---------------------------------------------------------------------------
# error handling
# ---------------------------------------------------------------------------


class TestCheckpointErrors:
    def test_save_raises_if_not_initialized(self, tmp_path):
        import transfer_queue.interface as iface

        original = iface._TQ_CONTROLLER
        try:
            iface._TQ_CONTROLLER = None
            with pytest.raises(RuntimeError, match="not initialized"):
                tq.save_checkpoint(tmp_path / "ck")
        finally:
            iface._TQ_CONTROLLER = original

    def test_load_raises_if_not_initialized(self, tmp_path):
        import transfer_queue.interface as iface

        original = iface._TQ_CONTROLLER
        try:
            iface._TQ_CONTROLLER = None
            with pytest.raises(RuntimeError, match="not initialized"):
                tq.load_checkpoint(tmp_path / "ck")
        finally:
            iface._TQ_CONTROLLER = original

    def test_load_raises_if_dir_missing(self, tq_system, tmp_path):
        with pytest.raises(FileNotFoundError):
            tq.load_checkpoint(tmp_path / "nonexistent")

    def test_load_raises_if_metadata_missing(self, tq_system, tmp_path):
        ck = tmp_path / "ck"
        ck.mkdir()
        with pytest.raises(FileNotFoundError, match="metadata.json"):
            tq.load_checkpoint(ck)

    def test_load_raises_on_storage_unit_count_mismatch(self, tq_system, tmp_path, checkpoint_dir):
        # Define test data + Put + Save
        tq.kv_batch_put(
            keys=["e0"],
            partition_id="p_err",
            fields=TensorDict({"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}, batch_size=1),
            tags=[{}],
        )
        tq.save_checkpoint(checkpoint_dir)

        # Tamper: add a fake extra SU entry so count differs
        su_info_path = checkpoint_dir / "simple_storage" / "storage_unit_info.json"
        with open(su_info_path) as f:
            su_info = json.load(f)
        su_info.append({"position": 99, "storage_unit_id": "fake"})
        with open(su_info_path, "w") as f:
            json.dump(su_info, f)

        with pytest.raises(ValueError, match="count mismatch"):
            tq.load_checkpoint(checkpoint_dir)

    def test_no_storage_overwrite_on_invalid_controller_checkpoint(self, tq_system, checkpoint_dir, controller):
        partition_id = "p_invalid_ctrl"
        tq.kv_batch_put(
            keys=["k0"],
            partition_id=partition_id,
            fields=TensorDict({"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}, batch_size=1),
            tags=[{"step": 1}],
        )
        tq.save_checkpoint(checkpoint_dir)

        live_ids = torch.tensor([[9, 9]])
        tq.kv_batch_put(
            keys=["k0"],
            partition_id=partition_id,
            fields=TensorDict({"input_ids": live_ids, "attention_mask": torch.ones(1, 2)}, batch_size=1),
            tags=[{"step": 2}],
        )

        if ray.get(controller.get_config.remote()).controller.backend == "rust":
            ctrl_path = checkpoint_dir / "controller_state.msgpack"
            valid_bytes = ctrl_path.read_bytes()
            ctrl_path.write_bytes(valid_bytes[:8])
        else:
            ctrl_path = checkpoint_dir / "controller_state.pkl"
            valid_bytes = ctrl_path.read_bytes()
            state = pickle.loads(valid_bytes)
            gidx = next(iter(state["partitions"][partition_id].global_indexes))
            state["partitions"][partition_id].custom_meta = {gidx: {"bad": torch.ones(1)}}
            ctrl_path.write_bytes(pickle.dumps(state))

        with pytest.raises(RuntimeError, match="Invalid controller checkpoint"):
            tq.load_checkpoint(checkpoint_dir)
        retrieved = tq.kv_batch_get(keys=["k0"], partition_id=partition_id, select_fields=["input_ids"])
        _assert_tensor_equal(retrieved["input_ids"], live_ids)

        # Restore valid controller state file and verify tampered metadata.json never skips storage restore.
        ctrl_path.write_bytes(valid_bytes)
        meta_path = checkpoint_dir / "metadata.json"
        for bad_meta in ("{}", '{"storage_saved": false}'):
            meta_path.write_text(bad_meta)
            with pytest.raises(RuntimeError):
                tq.load_checkpoint(checkpoint_dir)
            retrieved = tq.kv_batch_get(keys=["k0"], partition_id=partition_id, select_fields=["input_ids"])
            _assert_tensor_equal(retrieved["input_ids"], live_ids)

    def test_no_partial_state_on_failed_save(self, tq_system, tmp_path):
        # Define test data + Put
        tq.kv_batch_put(
            keys=["f0"],
            partition_id="p_fail",
            fields=TensorDict({"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}, batch_size=1),
            tags=[{}],
        )

        ck = tmp_path / "ck"

        import unittest.mock as mock

        with mock.patch(
            "transfer_queue.client.TransferQueueClient.save_storage_checkpoint",
            side_effect=RuntimeError("simulated dump failure"),
        ):
            with pytest.raises(RuntimeError, match="simulated dump failure"):
                tq.save_checkpoint(ck)

        # Check saved state: no partial directory left
        assert not ck.exists()
        assert not (tmp_path / "ck.tmp").exists()
