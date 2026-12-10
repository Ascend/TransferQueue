# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

import pickle
from concurrent.futures import ThreadPoolExecutor
from shutil import copytree
from threading import Barrier
from time import monotonic, sleep
from typing import Any
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

import numpy as np
import pytest
import ray
import torch
from msgspec import msgpack
from omegaconf import OmegaConf
from tensordict import TensorDict

import transfer_queue as tq
from transfer_queue.utils.checkpoint_utils import validate_checkpoint


@pytest.fixture
def ray_cluster(monkeypatch):
    monkeypatch.setenv("TQ_PRE_ALLOC_SAMPLE_NUM", "1")
    monkeypatch.setenv("TQ_METRICS_COLLECT_INTERVAL", "1")
    started_here = not ray.is_initialized()
    if started_here:
        ray.init(address="local", num_cpus=2, include_dashboard=False)
    yield
    if started_here:
        ray.shutdown()


def test_rust_controller_init_bridge_fifo_and_metrics(monkeypatch, ray_cluster):
    namespace = f"tq-rust-controller-{uuid4().hex}"
    monkeypatch.setenv("TQ_RAY_NAMESPACE", namespace)
    monkeypatch.delenv("TQ_ENABLE_KV_GLOBAL_LOCK", raising=False)
    try:
        # TQ_CONTROLLER_BACKEND takes precedence over an explicit `controller.backend` in `conf`,
        # and default `SequentialSampler` runs on the built-in Rust insertion-order FIFO fast path.
        monkeypatch.setenv("TQ_CONTROLLER_BACKEND", "rust")
        final_conf = tq.init(
            OmegaConf.create(
                {
                    "controller": {"backend": "python", "sampler": "SequentialSampler"},
                    "metrics": {"enabled": True},
                    "backend": {"SimpleStorage": {"num_data_storage_units": 1, "total_storage_size": 128}},
                },
                flags={"allow_objects": True},
            )
        )
        assert final_conf.controller.backend == "rust"

        actor = ray.get_actor("TransferQueueController", namespace=namespace)
        assert ray.get(actor.get_config.remote()).controller.backend == "rust"

        client = tq.get_client()
        assert client.get_production_status(["sample"], "absent") == (None, None)
        assert client.get_consumption_status("trainer", "absent") == (None, None)

        allocated = client.get_meta(["sample"], 64, "train", mode="insert")
        allocated.update_custom_meta([{"seq": i} for i in range(64)])
        client.put(TensorDict({"sample": torch.arange(64).unsqueeze(1)}, batch_size=[64]), allocated)
        indexes, ready = client.get_production_status(["sample"], "train")
        assert indexes.dtype == torch.long and ready.dtype == torch.int8
        assert indexes.tolist() == allocated.global_indexes and ready.all()

        start = Barrier(16, timeout=10)
        with ThreadPoolExecutor(max_workers=16) as pool:
            futures = [
                pool.submit(lambda: (start.wait(), client.get_meta(["sample"], 4, "train", task_name="trainer"))[1])
                for _ in range(16)
            ]
            batches = [future.result(timeout=15) for future in futures]
        assert sorted(idx for batch in batches for idx in batch.global_indexes) == allocated.global_indexes

        _, consumed = client.get_consumption_status("trainer", "train")
        assert consumed.dtype == torch.int8 and consumed.all()
        assert sorted(ray.get(actor.get_partition_index_range.remote("train"))) == allocated.global_indexes
        snapshot = ray.get(actor.get_partition_snapshot.remote("train"))
        assert snapshot.consumption_status["trainer"].all()
        assert snapshot.custom_meta[allocated.global_indexes[0]] == {"seq": 0}

        # Verify built-in insertion-order FIFO across recycled low GlobalIndex slots:
        # clear the first 4 slots, insert 4 brand-new samples (which reuse those low GlobalIndexes),
        # and verify a fresh consumer task receives the older 60 samples BEFORE the 4 newcomers.
        early_slice = allocated.select_samples([0, 1, 2, 3])
        client.clear_samples(early_slice)
        newcomer_meta = client.get_meta(["sample"], 4, "train", mode="insert")
        assert newcomer_meta.global_indexes == early_slice.global_indexes
        client.put(TensorDict({"sample": torch.arange(100, 104).unsqueeze(1)}, batch_size=[4]), newcomer_meta)

        older_fetched = client.get_meta(["sample"], 60, "train", task_name="fifo_reader")
        assert older_fetched.global_indexes == allocated.global_indexes[4:]
        newer_fetched = client.get_meta(["sample"], 4, "train", task_name="fifo_reader")
        assert newer_fetched.global_indexes == newcomer_meta.global_indexes

        _assert_controller_metrics(tq.get_metrics_endpoint(), partition_id="train", samples=64.0, get_meta_total=20.0)

        tq.close()
        with pytest.raises(ray.exceptions.RayActorError):
            ray.get(actor.get_config.remote(), timeout=10)
    finally:
        tq.close()


def test_rust_checkpoint_validation_and_cross_backend_rejection(monkeypatch, ray_cluster, tmp_path):
    monkeypatch.delenv("TQ_CONTROLLER_BACKEND", raising=False)
    partition = "checkpoint"
    python_checkpoint = tmp_path / "python"
    rust_checkpoint = tmp_path / "rust"
    missing_field_checkpoint = tmp_path / "missing_field"

    with pytest.raises(ValueError, match="Could not find sampler torch"):
        tq.init(OmegaConf.create({"controller": {"backend": "rust", "sampler": "torch"}}))

    for backend in ("python", "rust"):
        namespace = f"tq-checkpoint-{uuid4().hex}"
        monkeypatch.setenv("TQ_RAY_NAMESPACE", namespace)
        tq.init(
            OmegaConf.create(
                {
                    "controller": {"backend": backend},
                    "backend": {"SimpleStorage": {"num_data_storage_units": 1, "total_storage_size": 8}},
                }
            )
        )
        try:
            if backend == "python":
                tq.kv_put("local", partition, {"value": torch.tensor([11])}, tag={"name": "python"})
                tq.save_checkpoint(python_checkpoint)
                continue

            actor = ray.get_actor("TransferQueueController", namespace=namespace)
            tq.kv_put("local", partition, {"value": torch.tensor([1])}, tag={"name": "local"})
            tq.kv_put("shared", tq.PUBLIC_PARTITION, {"value": torch.tensor([2])})
            tq.kv_link("linked", partition, "shared", "value")
            created_at = ray.get(actor.get_partition_snapshot.remote(partition)).created_at
            tq.save_checkpoint(rust_checkpoint)

            assert validate_checkpoint(rust_checkpoint, "rust", storage_units=1) is True
            assert validate_checkpoint(rust_checkpoint, "rust", storage_units=2) is False
            assert validate_checkpoint(rust_checkpoint, "python") is False
            assert validate_checkpoint(python_checkpoint, "rust") is False

            # Strip a nested PartitionState field (`active`) to verify preflight uses Rust's typed decoder,
            # and verify corrupt/non-dict `sampler_state` bytes are rejected before touching storage.
            copytree(rust_checkpoint, missing_field_checkpoint)
            ctrl_path = missing_field_checkpoint / "controller_state.msgpack"
            raw = ctrl_path.read_bytes()
            decoded = msgpack.decode(raw[8:], strict=False)
            bad_sampler_checkpoint = tmp_path / "bad_sampler_state"
            copytree(rust_checkpoint, bad_sampler_checkpoint)
            (bad_sampler_checkpoint / "controller_state.msgpack").write_bytes(
                raw[:8] + msgpack.encode({**decoded, "sampler_state": pickle.dumps(["not", "a", "dict"])})
            )
            assert validate_checkpoint(bad_sampler_checkpoint, "rust") is False

            del decoded["partitions"][partition]["active"]
            ctrl_path.write_bytes(raw[:8] + msgpack.encode(decoded))
            assert validate_checkpoint(missing_field_checkpoint, "rust") is False

            tq.kv_put("local", partition, {"value": torch.tensor([99])}, tag={"step": 99})
            with pytest.raises(ValueError, match="incompatible with the rust backend"):
                tq.load_checkpoint(python_checkpoint)
            with pytest.raises(RuntimeError, match="Invalid controller checkpoint"):
                tq.load_checkpoint(missing_field_checkpoint)
            assert tq.kv_batch_get(["local"], partition)["value"][0].tolist() == [99]
            assert tq.kv_list(partition)[partition]["local"] == {"name": "local", "step": 99}

            tq.load_checkpoint(rust_checkpoint)
            assert ray.get(actor.get_partition_snapshot.remote(partition)).created_at == created_at
            assert tq.kv_batch_get(["local"], partition)["value"][0].tolist() == [1]
            assert tq.kv_list(partition)[partition]["local"] == {"name": "local"}
            assert tq.kv_describe("linked", partition)["linked"]["links"] == {"value": "shared"}
            tq.kv_clear("linked", partition)
            marked_meta, marked_keys = ray.get(actor.mark_unlinked_public_clearing.remote())
            assert marked_keys == ["shared"] and marked_meta.size == 1
        finally:
            tq.close()


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_controller_custom_samplers_view_and_checkpoint_parity(monkeypatch, ray_cluster, tmp_path, backend):
    class _InspectAndWeightedSampler(tq.BaseSampler):
        """Custom sampler exercising PartitionMetaView, ndarray sampling_config, and replacement."""

        def __init__(self) -> None:
            super().__init__()
            self._states["rng"] = 42

        def sample(
            self,
            ready_indexes: list[int],
            batch_size: int,
            weights: np.ndarray | None = None,
            with_replacement: bool = False,
            bad_index: bool = False,
            forced_index: int | None = None,
            raise_key_error: bool = False,
            **kwargs: Any,
        ) -> Any:
            assert self._states["rng"] == 42
            if raise_key_error:
                raise KeyError("boom_in_custom_sampler")
            if bad_index:
                return [999999], [999999]
            if forced_index is not None:
                return [forced_index], [forced_index]
            partition = kwargs["partition"]
            assert kwargs["partition_id"] == "custom"
            assert kwargs["task_name"] == "weighted"
            assert partition.partition_id == kwargs["partition_id"]
            assert "tokens" in partition.get_field_names()
            schema = partition.get_field_schema(["tokens"], ready_indexes)
            assert schema["tokens"]["is_nested"] is True
            assert len(schema["tokens"]["per_sample_shapes"]) == len(ready_indexes)
            keys = partition.get_keys(global_indexes=ready_indexes)
            tags = partition.get_custom_meta(global_indexes=ready_indexes)
            assert keys.items() <= partition.get_keys().items()
            assert tags.items() <= partition.get_custom_meta().items()
            assert not hasattr(partition, "production_status")

            if len(ready_indexes) < batch_size:
                return [], []

            if weights is not None:
                assert isinstance(weights, np.ndarray)
                order = np.argsort(-weights[: len(ready_indexes)]).tolist()
                selected = [ready_indexes[i] for i in order[:batch_size]]
            else:
                selected = sorted(
                    ready_indexes,
                    key=lambda idx: (tags.get(idx, {}).get("score", 0), keys.get(idx, "")),
                    reverse=True,
                )[:batch_size]
            consumed: list[int] | set[int] = [] if with_replacement else set(selected)
            return [selected, consumed] if with_replacement else (selected, consumed)

    monkeypatch.delenv("TQ_CONTROLLER_BACKEND", raising=False)
    namespace = f"tq-{backend}-sampler-{uuid4().hex}"
    monkeypatch.setenv("TQ_RAY_NAMESPACE", namespace)
    ckpt_dir = tmp_path / f"sampler_ckpt_{backend}"

    tq.init(
        OmegaConf.create(
            {
                "controller": {
                    "backend": backend,
                    "sampler": tq.SeqlenBalancedSampler(n_samples_per_prompt=2, dp_size=2),
                },
                "backend": {"SimpleStorage": {"num_data_storage_units": 1, "total_storage_size": 64}},
            },
            flags={"allow_objects": True},
        )
    )
    try:
        actor = ray.get_actor("TransferQueueController", namespace=namespace)
        client = tq.get_client()

        # 1. SeqlenBalancedSampler: reads `total_lengths` via PartitionMetaView.get_custom_meta,
        # balances two prompt groups across 2 DP ranks, and serves dp_rank=1 from cache after
        # checkpoint save/restore even when unconsumed ready samples < global batch requirement.
        meta = client.get_meta(["x"], 4, "grpo", mode="insert")
        lengths = [10, 10, 100, 100]
        meta.update_custom_meta([{"total_lengths": length} for length in lengths])
        client.put(TensorDict({"x": torch.arange(4).unsqueeze(1)}, batch_size=[4]), meta)

        rank0 = client.get_meta(
            ["x"],
            2,
            "grpo",
            task_name="train",
            sampling_config={"dp_rank": 0, "batch_index": 0},
        )
        assert rank0.size == 2

        tq.save_checkpoint(ckpt_dir)
        assert validate_checkpoint(ckpt_dir, backend, storage_units=1) is True

        # Clear partition (wipes sampler cache), verify dp_rank=1 misses, then restore checkpoint
        # and verify dp_rank=1 recovers its exact cached balanced assignment!
        client.clear_partition("grpo")
        assert (
            client.get_meta(
                ["x"],
                2,
                "grpo",
                task_name="train",
                sampling_config={"dp_rank": 1, "batch_index": 0},
            ).size
            == 0
        )

        tq.load_checkpoint(ckpt_dir)
        rank0_replay = client.get_meta(
            ["x"],
            2,
            "grpo",
            task_name="train",
            sampling_config={"dp_rank": 0, "batch_index": 0},
        )
        rank1_restored = client.get_meta(
            ["x"],
            2,
            "grpo",
            task_name="train",
            sampling_config={"dp_rank": 1, "batch_index": 0},
        )
        assert rank0_replay.global_indexes == rank0.global_indexes
        assert rank1_restored.size == 2
        assert sorted(rank0.global_indexes + rank1_restored.global_indexes) == meta.global_indexes

        # 2. Hot-swap to custom BaseSampler subclass via `register_sampler`: test PartitionMetaView
        # (custom_meta, keys, nested field schema), ndarray in multi-frame sampling_config,
        # with-replacement sampling, error fast-fail, and reset back to SequentialSampler.
        ray.get(actor.register_sampler.remote(_InspectAndWeightedSampler()))
        tq.kv_batch_put(
            keys=["k0", "k1", "k2"],
            partition_id="custom",
            fields=TensorDict(
                {
                    "tokens": torch.nested.as_nested_tensor(
                        [torch.arange(2), torch.arange(3), torch.arange(4)],
                        layout=torch.jagged,
                    )
                },
                batch_size=[3],
            ),
            tags=[{"score": 10}, {"score": 50}, {"score": 30}],
        )

        # With-replacement + multi-frame NumPy array + stale partition_id/task_name override check.
        weights = np.array([0.1, 0.2, 0.9], dtype=np.float64)
        w_batch = client.get_meta(
            ["tokens"],
            2,
            "custom",
            task_name="weighted",
            sampling_config={
                "weights": weights,
                "with_replacement": True,
                "partition_id": "stale_partition",
                "task_name": "stale_task",
            },
        )
        assert w_batch.size == 2

        # Because `with_replacement=True` returned `consumed=[]`, all 3 rows remain unconsumed.
        # Non-replacement returns `set(selected)` to verify iterable extraction parity.
        tag_batch = client.get_meta(["tokens"], 2, "custom", task_name="weighted")
        assert tag_batch.size == 2
        assert [m["score"] for m in tag_batch.custom_meta] == [50, 30]

        # Out-of-range or active-but-unready index returned by custom sampler fails fast.
        with pytest.raises(RuntimeError, match="unknown or inactive global_index"):
            client.get_meta(
                ["tokens"],
                1,
                "custom",
                task_name="weighted",
                sampling_config={"bad_index": True},
            )
        unready_meta = client.get_meta(["tokens"], 1, "custom", mode="insert")
        unready_idx = unready_meta.global_indexes[0]
        with pytest.raises(RuntimeError, match="unready global_index"):
            client.get_meta(
                ["tokens"],
                1,
                "custom",
                task_name="weighted",
                sampling_config={"forced_index": unready_idx},
            )

        # Loading a default SequentialSampler checkpoint (`sampler_state=None` on Rust) must both
        # preserve custom `_states["rng"]` AND clear stale per-partition caches; Python exceptions
        # inside custom samplers must retain their Python traceback.
        if backend == "rust":
            with pytest.raises(
                RuntimeError, match=r"Traceback \(most recent call last\):[\s\S]*boom_in_custom_sampler"
            ):
                client.get_meta(
                    ["tokens"],
                    1,
                    "custom",
                    task_name="weighted",
                    sampling_config={"raise_key_error": True},
                )

            seq_ckpt = tmp_path / "seq_ckpt_rust"
            ray.get(actor.register_sampler.remote(tq.SequentialSampler))
            tq.save_checkpoint(seq_ckpt)

            balanced = tq.SeqlenBalancedSampler(n_samples_per_prompt=1, dp_size=2)
            ray.get(actor.register_sampler.remote(balanced))
            # Dirty the in-memory `SeqlenBalancedSampler` cache after checkpoint time, then roll back
            # to `seq_ckpt` (which has `sampler_state=None`) and verify stale cache was invalidated.
            client.get_meta(
                ["tokens"],
                1,
                "custom",
                task_name="dirty_rank_task",
                sampling_config={"dp_rank": 0, "batch_index": 0},
            )
            tq.load_checkpoint(seq_ckpt)
            assert (
                client.get_meta(
                    ["tokens"],
                    2,
                    "custom",
                    task_name="dirty_rank_task",
                    sampling_config={"dp_rank": 1, "batch_index": 0},
                ).size
                == 0
            )

            ray.get(actor.register_sampler.remote(_InspectAndWeightedSampler()))
            tq.load_checkpoint(seq_ckpt)
            rem_custom = client.get_meta(
                ["tokens"],
                1,
                "custom",
                task_name="weighted",
                sampling_config={"with_replacement": True},
            )
            assert rem_custom.size == 1 and rem_custom.custom_meta[0]["score"] == 10

        # Switching back to SequentialSampler restores default/built-in FIFO sampling.
        ray.get(actor.register_sampler.remote(tq.SequentialSampler))
        rem = client.get_meta(["tokens"], 1, "custom", task_name="weighted")
        assert rem.size == 1 and rem.custom_meta[0]["score"] == 10
    finally:
        tq.close()


def _assert_controller_metrics(
    endpoint: str | None, *, partition_id: str, samples: float, get_meta_total: float
) -> None:
    assert endpoint is not None
    opener = build_opener(ProxyHandler({}))
    deadline = monotonic() + 12
    while True:
        with opener.open(f"http://{endpoint}/metrics", timeout=3) as response:
            metrics = response.read().decode()
        if f'tq_partition_samples_total{{partition_id="{partition_id}"}} {samples}' in metrics:
            assert f'tq_controller_request_total{{op_type="GET_META"}} {get_meta_total}' in metrics
            return
        assert monotonic() < deadline, metrics
        sleep(0.2)
