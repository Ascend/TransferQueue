#!/usr/bin/env python3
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

import argparse
import csv
import hashlib
import logging
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import ray
import torch
from omegaconf import OmegaConf
from omegaconf.errors import ConfigAttributeError, ConfigKeyError
from tensordict import NonTensorStack, TensorDict

import transfer_queue as tq

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

STANDARD_SIZE_LABELS: dict[tuple[int, int, int], str] = {
    (1024, 9, 8192): "Small",
    (4096, 15, 32768): "Medium",
    (8192, 18, 100000): "Large",
}

# Valid runtime keys parsed by storage backends that are intentionally omitted from default config.yaml.
_OPTIONAL_RUNTIME_SCHEMA: dict[str, Any] = {
    "backend": {
        "SimpleStorage": {
            "payload_transfer": {
                "mooncake_te": {
                    "request_timeout_s": None,
                    "confirm_grace_timeout_s": None,
                },
                "nixl": {
                    "request_timeout_s": None,
                    "confirm_grace_timeout_s": None,
                },
            },
        },
        "MooncakeStore": {"client_name": None},
        "Yuanrong": {"client_name": None},
    },
}


def create_test_case(
    batch_size: int | None = None,
    seq_length: int | None = None,
    field_num: int | None = None,
    device: str = "cpu",
) -> tuple[TensorDict, float]:
    """Create a test case with tensor data formats.

    Creates TensorDict with:
    - Regular tensors: (batch_size, seq_length) shape, each element is float32

    Args:
        batch_size: Batch size for the test case
        seq_length: Maximum sequence length (used for regular tensors and
            as upper bound for nested tensor lengths)
        field_num: Total number of fields to create (distributed across types)
        device: Device to create tensors on ("cpu", "npu", or "gpu")

    Returns:
        Tuple of (TensorDict, total_size_gb)
    """
    bytes_per_element = 4  # float32

    # Each regular tensor field: batch_size * seq_length * 4 bytes
    regular_field_size_bytes = batch_size * seq_length * bytes_per_element
    regular_field_size_gb = regular_field_size_bytes / (1024**3)

    # Total size = sum of all field types
    total_size_gb = regular_field_size_gb * field_num

    logger.info(f"Total data size: {total_size_gb:.6f} GB")

    # Determine torch device
    torch_device = None
    if device == "npu":
        torch_device = "npu:0"
    elif device == "gpu":
        torch_device = "cuda:0"

    # Set seeds for reproducibility (within this process)
    # For non-NPU: arithmetic progression lengths from 1 to seq_length for each nested field
    # For NPU: nested fields become regular tensors of seq_length // 2

    batch_size_tuple = (batch_size,)

    prompt_batch = TensorDict(batch_size=batch_size_tuple)

    # 1. Regular tensor fields
    for i in range(field_num):
        field_name = f"field_{i}"
        tensor_data = torch.randn(batch_size, seq_length, dtype=torch.float32, device=torch_device)
        prompt_batch.set(field_name, tensor_data)

    return prompt_batch, total_size_gb


def create_complex_test_case(
    batch_size: int | None = None,
    seq_length: int | None = None,
    field_num: int | None = None,
    device: str = "cpu",
) -> tuple[TensorDict, float]:
    """Create a test case with complex data formats.

    Creates TensorDict with:
    - Regular tensors: (batch_size, seq_length) shape, each element is float32
    - Nested Tensors (non-NPU): variable-length sequences with lengths forming an
      arithmetic progression from 1 to seq_length (average length ≈ seq_length/2)
    - Nested Tensors (NPU): regular tensors of shape (batch_size, seq_length//2)
    - NonTensorStack wrapped strings: each string size ~= seq_length * 4 bytes
      (to match memory footprint of one tensor element)

    Args:
        batch_size: Batch size for the test case
        seq_length: Maximum sequence length (used for regular tensors and
            as upper bound for nested tensor lengths)
        field_num: Total number of fields to create (distributed across types)
        device: Device to create tensors on ("cpu", "npu", or "gpu")

    Returns:
        Tuple of (TensorDict, total_size_gb)
    """
    bytes_per_element = 4  # float32

    # Calculate field distribution (1/3 each type, last fields may be regular)
    num_regular_fields = (field_num + 2) // 3
    num_nested_fields = (field_num + 2) // 3
    num_nontensor_fields = field_num - num_regular_fields - num_nested_fields

    # Each regular tensor field: batch_size * seq_length * 4 bytes
    regular_field_size_bytes = batch_size * seq_length * bytes_per_element
    regular_field_size_gb = regular_field_size_bytes / (1024**3)

    # Nested tensor field: average length = (1 + seq_length) / 2 (arithmetic progression),
    # so avg size = batch_size * (1 + seq_length) / 2 * 4 bytes
    # For NPU, nested fields become regular tensors of seq_length // 2
    if device == "npu":
        avg_nested_length = seq_length // 2
        nested_field_size_bytes = int(batch_size * avg_nested_length * bytes_per_element)
    else:
        avg_nested_length = (1 + seq_length) / 2
        nested_field_size_bytes = int(batch_size * avg_nested_length * bytes_per_element)
    nested_field_size_gb = nested_field_size_bytes / (1024**3)

    # NonTensorStack string field: each string ~= seq_length * 4 bytes to match one tensor element
    # Total for field: batch_size strings * seq_length * 4 bytes each
    string_size_per_elem = seq_length * bytes_per_element
    nontensor_field_size_bytes = batch_size * string_size_per_elem
    nontensor_field_size_gb = nontensor_field_size_bytes / (1024**3)

    # Total size = sum of all field types
    total_size_gb = (
        regular_field_size_gb * num_regular_fields
        + nested_field_size_gb * num_nested_fields
        + nontensor_field_size_gb * num_nontensor_fields
    )

    logger.info(f"Total data size: {total_size_gb:.6f} GB")

    # Determine torch device
    torch_device = None
    if device == "npu":
        torch_device = "npu:0"
    elif device == "gpu":
        torch_device = "cuda:0"

    # Set seeds for reproducibility (within this process)
    # For non-NPU: arithmetic progression lengths from 1 to seq_length for each nested field
    # For NPU: nested fields become regular tensors of seq_length // 2

    batch_size_tuple = (batch_size,)

    prompt_batch = TensorDict(batch_size=batch_size_tuple)

    # 1. Regular tensor fields
    for i in range(num_regular_fields):
        field_name = f"field_{i}"
        tensor_data = torch.randn(batch_size, seq_length, dtype=torch.float32, device=torch_device)
        prompt_batch.set(field_name, tensor_data)

    # 2. Nested Tensor fields (variable-length sequences) or regular tensors for NPU
    if device != "npu":
        step = (seq_length - 1) / (batch_size - 1) if batch_size > 1 else 0
        lengths = [max(1, min(int(round(1 + j * step)), seq_length)) for j in range(batch_size)]
        total_elements = sum(lengths)

    for i in range(num_nested_fields):
        field_name = f"nested_field_{i}"

        if device == "npu":
            # For NPU: create a regular tensor of seq_length // 2
            tensor_data = torch.randn(batch_size, seq_length // 2, dtype=torch.float32, device=torch_device)
            prompt_batch.set(field_name, tensor_data)
        else:
            flat_data = torch.randn(total_elements, dtype=torch.float32, device=torch_device)
            nested_tuple = torch.split(flat_data, lengths)
            nested_tensor = torch.nested.as_nested_tensor(nested_tuple, layout=torch.jagged)
            prompt_batch.set(field_name, nested_tensor)

    # 3. NonTensorStack wrapped strings
    # Each string ~= seq_length * 4 bytes to match one tensor element's memory footprint
    string_char_count = seq_length * bytes_per_element  # 4 bytes per char (unicode)

    for i in range(num_nontensor_fields):
        field_name = f"nontensor_field_{i}"
        bytes_needed = string_char_count // 2
        string_data = [os.urandom(bytes_needed).hex() for _ in range(batch_size)]

        prompt_batch.set(field_name, NonTensorStack.from_list(string_data))

    return prompt_batch, total_size_gb


def _row_digests(batch: TensorDict, keys: list[str]) -> tuple[list[str], dict[str, list[bytes]]]:
    """Hash each logical CPU row so dense and nested representations compare equally."""
    if batch.batch_size != (len(keys),) or len(set(keys)) != len(keys):
        raise ValueError("Verification requires exactly one row per key")

    # LIST may return keys in a different order from PUT. Sort keys once and
    # hash each row's type/shape header with its bytes to locate exact failures.
    order = sorted(range(len(keys)), key=keys.__getitem__)
    sorted_keys = [keys[i] for i in order]
    digests: dict[str, list[bytes]] = {}
    for field in batch.keys():
        rows = list(batch[field])
        field_digests = []
        for i in order:
            row = rows[i]
            if isinstance(row, torch.Tensor):
                header = (row.dtype, tuple(row.shape))
                payload = row.detach().contiguous().flatten().view(torch.uint8).numpy()
            elif isinstance(row, str):
                payload = row.encode("utf-8")
                header = ("str", len(payload))
            else:
                raise TypeError(f"Unexpected value for {keys[i]!r}, field {field!r}: {type(row).__name__}")
            digest = hashlib.sha256(repr(header).encode("utf-8"))
            digest.update(payload)
            field_digests.append(digest.digest())
        digests[field] = field_digests
    return sorted_keys, digests


@ray.remote
class TQClientActor:
    """Ray actor that uses tq.init(config) to initialize."""

    def __init__(self, config: dict[str, Any], use_complex_case: bool = False):
        self.config = config
        self.use_complex_case = use_complex_case
        mooncake_cfg = config.get("backend", {}).get("MooncakeStore", {})
        self.use_gdr = bool(mooncake_cfg.get("use_gdr", False))
        self.gdr_device = 0
        self.test_data = None
        self.total_data_size_gb = 0.0
        self.test_keys = None

    def initialize(self) -> dict[str, Any]:
        """Initialize transfer_queue with the config and report verified runtime transport metadata."""
        if self.use_gdr:
            torch.cuda.set_device(self.gdr_device)
        tq.init(OmegaConf.create(self.config))
        info: dict[str, Any] = {}
        try:
            sm = getattr(tq.get_client(), "storage_manager", None)
            pt = getattr(sm, "payload_transfer", None)
            if pt is not None:
                info["payload_transfer_class"] = type(pt).__name__
                actual_proto = getattr(pt, "actual_protocol", None)
                if actual_proto:
                    info["actual_protocol"] = str(actual_proto).lower()
        except Exception:
            pass
        return info

    def create_test_case(
        self,
        batch_size: int | None = None,
        seq_length: int | None = None,
        field_num: int | None = None,
        device: str = "cpu",
    ) -> tuple[list[str], float]:
        """Create test case on the actor."""
        if self.use_complex_case:
            self.test_data, self.total_data_size_gb = create_complex_test_case(
                batch_size, seq_length, field_num, device
            )
        else:
            self.test_data, self.total_data_size_gb = create_test_case(batch_size, seq_length, field_num, device)
        # Create keys for each sample in the batch
        self.test_keys = [f"test_key_{i}" for i in range(batch_size)]
        return list(self.test_data.keys()), self.total_data_size_gb

    def create_verify_test_case(self, batch_size: int) -> None:
        """Mix element sizes and ragged rows around common packing boundaries."""
        sizes = (1, 3, 7, 15, 31, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 65535, 65537)
        lengths = [sizes[i % len(sizes)] for i in range(batch_size)]
        offsets = torch.tensor([0, *lengths]).cumsum(0)
        count = sum(lengths)
        data = TensorDict(batch_size=(batch_size,))
        data["dense"] = torch.randn(batch_size, 33, dtype=torch.float32)

        # Keep uint8 at lower addresses so address-ordered PUTs pack it before FP32.
        # Only the source needs padding to align the FP32 view.
        fp32_start = (count + 3) // 4
        storage = torch.empty(fp32_start + count, dtype=torch.float32)
        u8 = storage.view(torch.uint8)[:count].random_(0, 256)
        fp32 = storage[fp32_start:].normal_()
        data["u8"] = torch.nested.nested_tensor_from_jagged(u8, offsets)
        data["fp32"] = torch.nested.nested_tensor_from_jagged(fp32, offsets)
        data["bf16"] = torch.nested.nested_tensor_from_jagged(torch.randn(count, dtype=torch.bfloat16), offsets)

        self.test_keys = [f"test_key_{i}" for i in range(batch_size)]
        data["text"] = NonTensorStack.from_list(
            [f"{key}-{os.urandom(n).hex()}" for key, n in zip(self.test_keys, lengths, strict=True)]
        )
        self.test_data = data

    def put(self, partition_id: str, *, verify: bool = False) -> float | tuple[list[str], dict[str, list[bytes]]]:
        """Return the writer's PUT duration in seconds or the source digests for verification."""
        expected = _row_digests(self.test_data, self.test_keys) if verify else None
        start = time.perf_counter()
        tq.kv_batch_put(keys=self.test_keys, partition_id=partition_id, fields=self.test_data)
        if expected is not None:
            self.test_data = None
            return expected
        return time.perf_counter() - start

    def list_keys(self, partition_id: str) -> list[str]:
        """List keys in a partition using kv_list."""
        partition_info = tq.kv_list(partition_id=partition_id)
        if partition_id in partition_info:
            return list(partition_info[partition_id].keys())
        return []

    def get_data(
        self, partition_id: str, keys: list[str] | None = None, move_to_gpu: bool = False, *, verify: bool = False
    ) -> float | tuple[list[str], dict[str, list[bytes]]]:
        """Return seconds until the batch is ready, including requested H2D, or its verification digests."""
        if keys is None:
            keys = self.test_keys
        start = time.perf_counter()
        result = tq.kv_batch_get(keys=keys, partition_id=partition_id)
        if verify:
            return _row_digests(result, keys)
        if move_to_gpu:
            cpu_tensors = [v for v in result.values() if torch.is_tensor(v) and not v.is_cuda]
            torch.cuda.synchronize()
            for t in cpu_tensors:
                t.to(self.gdr_device)
            torch.cuda.synchronize()
        # Evaluate the duration while the reader still owns the result. Releasing it can be expensive.
        return time.perf_counter() - start

    def delete(self, partition_id: str, keys: list[str] | None = None) -> None:
        """Delete data from storage using kv_clear."""
        if keys is None:
            keys = self.test_keys
        tq.kv_clear(keys=keys, partition_id=partition_id)

    def close(self) -> None:
        """Close transfer_queue."""
        tq.close()


def _resolve_loopback_host(address: str, head_node_ip: str) -> str:
    """Replace a loopback host in host:port or URL with head_node_ip for inter-node runs."""
    raw = str(address).strip()
    if not raw or raw.upper() == "P2PHANDSHAKE":
        return raw
    has_scheme = "://" in raw
    parsed = urlparse(raw if has_scheme else f"//{raw}")
    if parsed.hostname not in {"localhost", "127.0.0.1", "::1"} or parsed.port is None:
        return raw
    host = f"[{head_node_ip}]" if ":" in head_node_ip and not head_node_ip.startswith("[") else head_node_ip
    netloc = f"{host}:{parsed.port}"
    return parsed._replace(netloc=netloc).geturl() if has_scheme else netloc


class TQThroughputTester:
    """Main throughput tester for TransferQueue backends."""

    def __init__(
        self,
        backend_config_path: str,
        device: str,
        global_batch_size: int,
        field_num: int,
        seq_len: int,
        num_test_iterations: int,
        head_node_ip: str,
        backend: str | None = None,
        controller_backend: str | None = None,
        worker_node_ip: str | None = None,
        output_csv: str | None = None,
        use_complex_case: bool = False,
        overrides: list[str] | None = None,
        label: str | None = None,
        size_label: str | None = None,
        group: str = "",
    ):
        """Initialize the throughput tester.

        Args:
            backend_config_path: Path to backend config YAML file
            backend: Override storage_backend in config (e.g. "SimpleStorage")
            controller_backend: Override controller.backend in config ("python" or "rust")
            device: Device type ("cpu", "npu", "gpu")
            global_batch_size: Global batch size
            field_num: Number of fields
            seq_len: Sequence length
            num_test_iterations: Number of test iterations
            head_node_ip: Head node IP address
            worker_node_ip: Worker node IP address (required for Yuanrong; enables inter-node mode for MooncakeStore)
            output_csv: Path to output CSV file (optional)
            use_complex_case: Whether to use complex test case (nested + nontensor fields)
            overrides: Optional OmegaConf dotlist overrides
                (e.g. ``["backend.SimpleStorage.payload_transfer.backend=mooncake_te"]``)
            label: Optional display label written to the CSV ``label`` column
            size_label: Optional size label written to the CSV ``size_label`` column (e.g. "Small", "Medium", "Large")
            group: Optional group label written to the CSV ``group`` column for multi-section plots
        """
        self.backend_config_path = backend_config_path
        self.backend_override = backend
        self.controller_backend_override = controller_backend
        self.overrides = overrides or []
        self.device = device
        self.global_batch_size = global_batch_size
        self.field_num = field_num
        self.seq_len = seq_len
        self.num_test_iterations = num_test_iterations
        self.head_node_ip = head_node_ip
        self.worker_node_ip = worker_node_ip
        self.output_csv = output_csv
        self.use_complex_case = use_complex_case
        self.size_label = size_label
        self.group = group

        # Prepare full config for tq.init()
        self.full_config = self._prepare_config()

        # Get backend from config
        self.backend = self.full_config["backend"]["storage_backend"]

        # GDR is configured via backend.MooncakeStore.use_gdr (no separate CLI flag).
        self.use_gdr = bool(self.full_config["backend"].get("MooncakeStore", {}).get("use_gdr", False))
        self._explicit_label = label
        self.label = label or self._default_label()

        # Yuanrong always runs inter-node; MooncakeStore runs inter-node when worker_node_ip is provided.
        self.use_inter_node = self.backend == "Yuanrong" or (
            self.backend == "MooncakeStore" and self.worker_node_ip is not None
        )

        # Validate arguments
        self._validate_args()

        # Initialize clients
        self._initialize_clients()

    def _validate_args(self) -> None:
        """Validate input arguments."""
        # Check worker_node_ip for Yuanrong
        if self.use_inter_node and self.worker_node_ip is None:
            raise ValueError("worker_node_ip is required for Yuanrong backend")

        # GDR only applies to MooncakeStore on GPU; reject other combos up front.
        if self.use_gdr:
            if self.backend != "MooncakeStore":
                raise ValueError(
                    f"backend.MooncakeStore.use_gdr=true requires the MooncakeStore backend, got '{self.backend}'."
                )
            if self.device != "gpu":
                raise ValueError(
                    f"backend.MooncakeStore.use_gdr=true requires --device gpu "
                    f"(CUDA tensors are needed for the GDR path), got '{self.device}'."
                )

    def _default_label(self, runtime_info: dict[str, Any] | None = None) -> str:
        """Derive a descriptive display label from the resolved config and runtime transport info."""
        if self.backend == "SimpleStorage":
            pt_cfg = self.full_config["backend"].get("SimpleStorage", {}).get("payload_transfer") or {}
            pt_backend = str(pt_cfg.get("backend", "zmq")).strip().lower()
            pt_cls = (runtime_info or {}).get("payload_transfer_class")
            if pt_cls == "MooncakeTEPayloadTransfer" or pt_backend == "mooncake_te":
                runtime_proto = str((runtime_info or {}).get("actual_protocol") or "").strip().upper()
                cfg_proto = str((pt_cfg.get("mooncake_te") or {}).get("protocol") or "").strip().upper()
                proto = runtime_proto if runtime_proto in {"RDMA", "TCP"} else cfg_proto
                if proto in {"RDMA", "TCP"}:
                    return f"SimpleStorage (MooncakeTE {proto})"
                return "SimpleStorage (MooncakeTE)"
            if pt_cls == "NixlPayloadTransfer" or pt_backend == "nixl":
                return "SimpleStorage (NIXL)"
            if pt_backend == "zmq":
                return "SimpleStorage (ZMQ)"
            return f"SimpleStorage ({pt_backend})"
        if self.backend == "MooncakeStore":
            if self.use_gdr:
                return "MooncakeStore (GDR)"
            proto = str(self.full_config["backend"].get("MooncakeStore", {}).get("protocol", "")).upper()
            return f"MooncakeStore ({proto})" if proto in {"RDMA", "TCP"} else "MooncakeStore"
        if self.backend == "Yuanrong":
            return "openYuanrong"
        return self.backend

    @staticmethod
    def _validate_and_merge_overrides(config: Any, overrides: list[str]) -> Any:
        """Validate dotlist overrides against the known config schema and merge into ``config``."""
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"Invalid --override {item!r}: expected 'key=value' format")

        override_cfg = OmegaConf.from_dotlist(overrides)
        default_cfg_path = Path(tq.__file__).resolve().parent / "config.yaml"
        schema_parts = [_OPTIONAL_RUNTIME_SCHEMA]
        if default_cfg_path.is_file():
            schema_parts.append(OmegaConf.load(default_cfg_path))
        schema_parts.append(config)
        schema_cfg = OmegaConf.merge(*schema_parts)
        schema_cfg = OmegaConf.create(OmegaConf.to_container(schema_cfg, resolve=False))
        OmegaConf.set_struct(schema_cfg, True)
        # Allow arbitrary key/value entries inside free-form env-var maps (e.g. Yuanrong.ucx_env_vars).
        yuanrong_cfg = schema_cfg.get("backend", {}).get("Yuanrong")
        if yuanrong_cfg is not None and "ucx_env_vars" in yuanrong_cfg and yuanrong_cfg["ucx_env_vars"] is not None:
            OmegaConf.set_struct(yuanrong_cfg["ucx_env_vars"], False)
        try:
            OmegaConf.merge(schema_cfg, override_cfg)
        except (ConfigAttributeError, ConfigKeyError) as exc:
            raise ValueError(f"Unknown config key in --override {overrides}: {exc}") from exc

        return OmegaConf.merge(config, override_cfg)

    def _prepare_config(self) -> dict[str, Any]:
        """Prepare the config by directly reading the backend_config file.

        Returns:
            Configuration dictionary
        """
        # Directly read the backend_config file, no merging with default
        config = OmegaConf.load(self.backend_config_path)

        # Apply arbitrary OmegaConf dotlist overrides before explicit CLI flags.
        has_total_storage_override = False
        if self.overrides:
            has_total_storage_override = any(
                item.split("=", 1)[0].strip() == "backend.SimpleStorage.total_storage_size" for item in self.overrides
            )
            config = self._validate_and_merge_overrides(config, self.overrides)
            logger.info(f"Applied config overrides: {self.overrides}")

        # Override storage_backend if specified via CLI
        if self.backend_override is not None:
            config.backend.storage_backend = self.backend_override
            logger.info(f"Overriding storage_backend to: {self.backend_override}")

        if self.controller_backend_override is not None:
            config.controller.backend = self.controller_backend_override
            logger.info(f"Overriding controller.backend to: {self.controller_backend_override}")

        # Auto-size SimpleStorage capacity unless the user explicitly overrode total_storage_size.
        total_storage_size = self.global_batch_size * self.num_test_iterations
        if config.backend.storage_backend == "SimpleStorage" and not has_total_storage_override:
            config.backend.SimpleStorage.total_storage_size = total_storage_size

        # Inter-node MooncakeStore clients on the worker cannot reach a loopback address bound on head.
        if (
            config.backend.storage_backend == "MooncakeStore"
            and self.worker_node_ip is not None
            and self.worker_node_ip != self.head_node_ip
        ):
            mooncake_cfg = config.backend.get("MooncakeStore")
            if mooncake_cfg:
                for key in ("master_server_address", "metadata_server"):
                    if key in mooncake_cfg and mooncake_cfg[key] is not None:
                        resolved = _resolve_loopback_host(mooncake_cfg[key], self.head_node_ip)
                        if resolved != mooncake_cfg[key]:
                            logger.info(f"Rewriting MooncakeStore.{key} from {mooncake_cfg[key]} to {resolved}")
                            mooncake_cfg[key] = resolved

        return OmegaConf.to_container(config, resolve=True)

    def _initialize_clients(self) -> None:
        """Initialize writer and reader TQClientActors."""
        # Determine node placement
        if self.use_inter_node:
            writer_node = self.head_node_ip
            reader_node = self.worker_node_ip
        else:
            writer_node = reader_node = self.head_node_ip

        logger.info(f"Writer is on {writer_node}, Reader is on {reader_node}")

        # Prepare base options
        writer_options = {
            "num_cpus": 0.001,
            "resources": {f"node:{writer_node}": 0.001},
        }
        reader_options = {
            "num_cpus": 0.001,
            "resources": {f"node:{reader_node}": 0.001},
        }

        # Add device-specific options
        if self.device == "gpu":
            writer_options["num_gpus"] = 1
            reader_options["num_gpus"] = 1
        elif self.device == "npu":
            writer_options["resources"]["NPU"] = 1
            reader_options["resources"]["NPU"] = 1

        # Prepare configs for writer and reader
        # Host is auto-detected on each node for Yuanrong backend
        writer_config = self.full_config
        reader_config = self.full_config

        # Create writer and reader actors
        self.writer = TQClientActor.options(**writer_options).remote(writer_config, self.use_complex_case)
        self.reader = TQClientActor.options(**reader_options).remote(reader_config, self.use_complex_case)

        # Initialize transfer_queue
        logger.info(f"Using {self.backend} as storage backend.")

        # Writer first: ensures storage bootstrap binds to the head address before reader attaches.
        writer_info = ray.get(self.writer.initialize.remote())
        ray.get(self.reader.initialize.remote())
        if not self._explicit_label:
            self.label = self._default_label(writer_info)

    def run_verification(self, *, use_verify_case: bool = True) -> None:
        """Verify one untimed CPU round trip by comparing per-row SHA-256 digests."""
        if use_verify_case:
            ray.get(self.writer.create_verify_test_case.remote(self.global_batch_size))
        else:
            ray.get(self.writer.create_test_case.remote(self.global_batch_size, self.seq_len, self.field_num))
        partition_id = "train_0"
        expected_keys, expected = ray.get(self.writer.put.remote(partition_id, verify=True))
        try:
            keys = ray.get(self.reader.list_keys.remote(partition_id))
            if sorted(keys) != expected_keys:
                missing = sorted(set(expected_keys) - set(keys))
                extra = sorted(set(keys) - set(expected_keys))
                raise ValueError(
                    f"Key mismatch (got {len(keys)}, expected {len(expected_keys)}): "
                    f"missing={missing[:5]} ({len(missing)}), extra={extra[:5]} ({len(extra)})"
                )
            actual_keys, actual = ray.get(self.reader.get_data.remote(partition_id, keys, verify=True))
            missing_fields = sorted(expected.keys() - actual.keys())
            extra_fields = sorted(actual.keys() - expected.keys())
            if missing_fields or extra_fields:
                raise ValueError(f"Field mismatch: missing={missing_fields}, extra={extra_fields}")
            mismatches = {}
            for field in sorted(expected):
                bad = [k for k, exp, act in zip(actual_keys, expected[field], actual[field], strict=True) if exp != act]
                if bad:
                    mismatches[field] = f"{len(bad)} rows (first: {bad[:5]})"
            if mismatches:
                raise ValueError(f"Row mismatch: {mismatches}")
        except BaseException:
            try:
                ray.get(self.writer.delete.remote(partition_id=partition_id))
            except Exception:
                logger.warning("Failed to delete the batch after a verification error", exc_info=True)
            raise
        ray.get(self.writer.delete.remote(partition_id=partition_id))
        logger.info(f"Verification passed for {len(keys)} rows and {len(actual)} fields")

    def run_throughput_test(self, skip_dataset_create=False) -> dict[str, Any]:
        """Run the throughput test and print results.

        Returns:
            Dictionary with test results
        """
        # Create test data
        if not skip_dataset_create:
            logger.info("Creating large batch for throughput test...")
            start_create_data = time.perf_counter()
            data_fields, self.total_data_size_gb = ray.get(
                self.writer.create_test_case.remote(
                    batch_size=self.global_batch_size,
                    seq_length=self.seq_len,
                    field_num=self.field_num,
                    device=self.device,
                )
            )
            end_create_data = time.perf_counter()
            logger.info(f"Total Data Size: {self.total_data_size_gb:.6f} GB")
            logger.info(f"Data creation time: {end_create_data - start_create_data:.8f}s")

        partition_id = "train_0"

        # PUT operation using kv_batch_put
        logger.info("Starting PUT operation (kv_batch_put)...")
        start_put = time.perf_counter()
        put_time = ray.get(self.writer.put.remote(partition_id=partition_id))
        driver_put_time = time.perf_counter() - start_put
        put_gbit_per_sec = (self.total_data_size_gb * 8) / put_time
        put_gbyte_per_sec = self.total_data_size_gb / put_time

        time.sleep(2)

        # LIST_KEYS operation using kv_list
        logger.info("Starting LIST_KEYS operation (kv_list)...")
        keys = ray.get(self.reader.list_keys.remote(partition_id=partition_id))

        time.sleep(2)

        # GET_DATA operation using kv_batch_get; move_to_gpu adds H2D into get_time
        move_to_gpu = self.device == "gpu" and not self.use_gdr
        logger.info("Starting GET_DATA operation (kv_batch_get)...")
        start_get_data = time.perf_counter()
        get_time = ray.get(self.reader.get_data.remote(partition_id=partition_id, keys=keys, move_to_gpu=move_to_gpu))
        driver_get_time = time.perf_counter() - start_get_data
        get_gbit_per_sec = (self.total_data_size_gb * 8) / get_time
        get_gbyte_per_sec = self.total_data_size_gb / get_time

        time.sleep(2)

        # DELETE operation using kv_clear
        logger.info("Starting DELETE operation (kv_clear)...")
        ray.get(self.writer.delete.remote(partition_id=partition_id, keys=keys))

        # Print summary
        total_gbit_per_sec = (self.total_data_size_gb * 16) / (put_time + get_time)
        total_gbyte_per_sec = (self.total_data_size_gb * 2) / (put_time + get_time)

        logger.info("=" * 60)
        logger.info("THROUGHPUT TEST SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Backend: {self.backend}")
        logger.info(f"Device: {self.device}")
        logger.info(f"GDR: {self.use_gdr}")
        logger.info(f"Total Data Size: {self.total_data_size_gb:.6f} GB")
        logger.info(f"PUT Time: {put_time:.8f}s (actor), {driver_put_time:.8f}s (driver)")
        logger.info(f"GET Time: {get_time:.8f}s (actor), {driver_get_time:.8f}s (driver)")
        logger.info(f"PUT Throughput: {put_gbit_per_sec:.8f} Gb/s ({put_gbyte_per_sec:.8f} GB/s)")
        logger.info(f"GET Throughput: {get_gbit_per_sec:.8f} Gb/s ({get_gbyte_per_sec:.8f} GB/s)")
        logger.info(f"Total Throughput: {total_gbit_per_sec:.8f} Gb/s ({total_gbyte_per_sec:.8f} GB/s)")
        logger.info("=" * 60)

        # Return results (only Gb/s for CSV, not GB/s)
        size_label = (
            self.size_label
            or STANDARD_SIZE_LABELS.get((self.global_batch_size, self.field_num, self.seq_len))
            or f"{self.global_batch_size}x{self.field_num}x{self.seq_len}"
        )
        return {
            "label": self.label,
            "workload": "Complex" if self.use_complex_case else "Simple",
            "size_label": size_label,
            "group": self.group,
            "backend": self.backend,
            "device": self.device,
            "use_gdr": self.use_gdr,
            "total_data_size_gb": self.total_data_size_gb,
            "put_time": put_time,
            "get_time": get_time,
            "put_gbit_per_sec": put_gbit_per_sec,
            "get_gbit_per_sec": get_gbit_per_sec,
            "total_gbit_per_sec": total_gbit_per_sec,
            "driver_put_time": driver_put_time,
            "driver_get_time": driver_get_time,
        }

    def close(self) -> None:
        """Close the transfer_queue clients."""
        ray.get([self.writer.close.remote(), self.reader.close.remote()])


def write_results_to_csv(results: list[dict[str, Any]], output_path: str) -> None:
    """Write test results to CSV file.

    Args:
        results: List of result dictionaries
        output_path: Path to output CSV file
    """
    if not results:
        return

    fieldnames = list(results[0].keys())

    with open(output_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(result)

    logger.info(f"Results written to {output_path}")


def main() -> None:
    """Main entry point for the perftest script."""
    parser = argparse.ArgumentParser(description="TransferQueue Throughput Test")
    parser.add_argument(
        "--backend_config",
        type=str,
        required=True,
        help="Path to backend config YAML file",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="Override storage_backend in config (e.g. SimpleStorage, Yuanrong, MooncakeStore)",
    )
    parser.add_argument(
        "--controller_backend",
        type=str,
        choices=["python", "rust"],
        default=None,
        help="Override controller.backend in config (python or rust)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "npu", "gpu"],
        help="Device to use (default: cpu)",
    )
    parser.add_argument(
        "--global_batch_size",
        type=int,
        help="Global batch size (default: 301 for the verification case, 1024 for Simple and Complex)",
    )
    parser.add_argument(
        "--field_num",
        type=int,
        default=10,
        help="Number of fields for Simple and Complex (default: 10)",
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=8192,
        help="Sequence length for Simple and Complex (default: 8192)",
    )
    parser.add_argument(
        "--num_test_iterations",
        type=int,
        default=4,
        help="Number of test iterations (default: 4)",
    )
    parser.add_argument(
        "--head_node_ip",
        type=str,
        required=True,
        help="Head node IP address",
    )
    parser.add_argument(
        "--worker_node_ip",
        type=str,
        default=None,
        help="Worker node IP address (required for Yuanrong; enables inter-node mode for MooncakeStore)",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Path to output CSV file (optional)",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help=(
            "Validated OmegaConf dotlist config override "
            "(repeatable, e.g. backend.SimpleStorage.payload_transfer.backend=mooncake_te or "
            "backend.MooncakeStore.protocol=tcp)"
        ),
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Display label recorded in CSV for plotting (auto-derived from config if omitted)",
    )
    parser.add_argument(
        "--size_label",
        type=str,
        default=None,
        help="Workload size label recorded in CSV for plotting (e.g. Small, Medium, Large)",
    )
    parser.add_argument(
        "--group",
        type=str,
        default="",
        help="Optional group header recorded in CSV for multi-section plotting",
    )
    parser.add_argument(
        "--use_complex_case",
        action=argparse.BooleanOptionalAction,
        help="Select Complex or Simple explicitly, overriding the default mixed-dtype case with --verify",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run one untimed CPU round trip and verify every row (ignores --num_test_iterations and --output_csv)",
    )

    args = parser.parse_args()
    if args.verify and args.device != "cpu":
        parser.error(f"--verify requires --device cpu, got {args.device!r}")
    use_verify_case = args.verify and args.use_complex_case is None
    if args.global_batch_size is None:
        # 301 rows let Mooncake's 400-key tensor batches span fields of different dtypes.
        args.global_batch_size = 301 if use_verify_case else 1024

    # Create and run tester
    tester = TQThroughputTester(
        backend_config_path=args.backend_config,
        device=args.device,
        global_batch_size=args.global_batch_size,
        field_num=args.field_num,
        seq_len=args.seq_len,
        num_test_iterations=1 if args.verify else args.num_test_iterations,
        head_node_ip=args.head_node_ip,
        backend=args.backend,
        controller_backend=args.controller_backend,
        worker_node_ip=args.worker_node_ip,
        output_csv=args.output_csv,
        use_complex_case=bool(args.use_complex_case),
        overrides=args.override,
        label=args.label,
        size_label=args.size_label,
        group=args.group,
    )

    try:
        if args.verify:
            tester.run_verification(use_verify_case=use_verify_case)
        else:
            # Run test multiple times for consistent results using a for loop
            all_results = []
            for i in range(args.num_test_iterations):
                logger.info("-" * 60)
                logger.info(f"Iteration {i + 1}/{args.num_test_iterations}")
                logger.info("-" * 60)
                result = tester.run_throughput_test(skip_dataset_create=(i != 0))
                all_results.append(result)
                time.sleep(10)

            # Write to CSV if output path is specified
            if args.output_csv:
                write_results_to_csv(all_results, args.output_csv)
    except BaseException:
        try:
            tester.close()
        except Exception:
            logger.warning("Closing TransferQueue after failure failed", exc_info=True)
        raise

    # Close transfer_queue
    tester.close()

    if not args.verify:
        logger.info("Throughput test completed successfully!")


if __name__ == "__main__":
    main()
