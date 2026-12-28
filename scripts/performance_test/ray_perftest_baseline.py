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
import logging
import os
import time
from typing import Any

import ray
import torch
from tensordict import NonTensorStack, TensorDict

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

STANDARD_SIZE_LABELS: dict[tuple[int, int, int], str] = {
    (1024, 9, 8192): "Small",
    (4096, 15, 32768): "Medium",
    (8192, 18, 100000): "Large",
}


def create_test_case(
    batch_size: int | None = None,
    seq_length: int | None = None,
    field_num: int | None = None,
    device: str = "cpu",
) -> tuple[TensorDict, float]:
    """Create a test case with only regular tensors.

    Creates TensorDict with:
    - Regular tensors: (batch_size, seq_length) shape, each element is float32

    Args:
        batch_size: Batch size for the test case
        seq_length: Maximum sequence length
        field_num: Total number of fields to create
        device: Device to create tensors on ("cpu", "npu", or "gpu")

    Returns:
        Tuple of (TensorDict, total_size_gb)
    """
    bytes_per_element = 4  # float32

    # Each regular tensor field: batch_size * seq_length * 4 bytes
    regular_field_size_bytes = batch_size * seq_length * bytes_per_element
    regular_field_size_gb = regular_field_size_bytes / (1024**3)

    total_size_gb = regular_field_size_gb * field_num

    logger.info(f"Total data size: {total_size_gb:.6f} GiB")

    # Determine torch device
    torch_device = None
    if device == "npu":
        torch_device = "npu:0"
    elif device == "gpu":
        torch_device = "cuda:0"

    batch_size_tuple = (batch_size,)

    prompt_batch = TensorDict(batch_size=batch_size_tuple)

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

    logger.info(f"Total data size: {total_size_gb:.6f} GiB")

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


@ray.remote
class RemoteDataStore:
    """Ray remote actor that stores and retrieves data directly (without ray.put)."""

    def __init__(self):
        self.stored_data = None

    def put_data(self, data: TensorDict) -> None:
        self.stored_data = data

    def get_data(self) -> TensorDict:
        return self.stored_data

    def clear_data(self) -> None:
        self.stored_data = None


class RayBaselineTester:
    """Ray baseline throughput tester - measures raw Ray data transfer performance."""

    def __init__(
        self,
        global_batch_size: int,
        field_num: int,
        seq_len: int,
        num_test_iterations: int,
        head_node_ip: str,
        worker_node_ip: str | None = None,
        output_csv: str | None = None,
        use_complex_case: bool = False,
        label: str = "Ray",
        size_label: str | None = None,
        group: str = "",
    ):
        """Initialize the Ray baseline tester.

        Args:
            global_batch_size: Global batch size
            field_num: Number of fields
            seq_len: Sequence length
            num_test_iterations: Number of measured iterations
            head_node_ip: Head node IP address
            worker_node_ip: Worker node IP address
            output_csv: Path to output CSV file (optional)
            use_complex_case: Whether to use complex test case (nested + nontensor fields)
            label: Display label written to the CSV ``label`` column
            size_label: Optional size label written to the CSV ``size_label`` column
            group: Optional group label written to the CSV ``group`` column
        """
        self.global_batch_size = global_batch_size
        self.field_num = field_num
        self.seq_len = seq_len
        self.num_test_iterations = num_test_iterations
        self.head_node_ip = head_node_ip
        self.worker_node_ip = worker_node_ip
        self.output_csv = output_csv
        self.use_complex_case = use_complex_case
        self.label = label
        self.size_label = size_label
        self.group = group

        # Initialize remote store on worker node
        self._initialize_remote_store()

    def _initialize_remote_store(self) -> None:
        """Initialize the RemoteDataStore actor on worker node."""
        writer_node = self.head_node_ip
        reader_node = self.worker_node_ip if self.worker_node_ip else self.head_node_ip

        logger.info(f"Writer is on {writer_node}, Reader is on {reader_node}")

        self.remote_store = RemoteDataStore.options(
            num_cpus=0.001,
            resources={f"node:{reader_node}": 0.001},
        ).remote()

        logger.info(f"RemoteDataStore created on {reader_node}")

    def run_iterations(self) -> list[dict[str, Any]]:
        """Warm up once, then measure repeated round trips on the same dataset."""
        logger.info("Warm-up (excluded from results)")
        self.run_throughput_test()
        results = []
        for i in range(self.num_test_iterations):
            logger.info(f"Measured iteration {i + 1}/{self.num_test_iterations}")
            results.append(self.run_throughput_test(skip_dataset_create=True))
        return results

    def run_throughput_test(self, skip_dataset_create=False) -> dict[str, Any]:
        """Run the throughput test and print results.

        Returns:
            Dictionary with test results
        """
        # Create test data
        if not skip_dataset_create:
            logger.info("Creating large batch for throughput test...")
            start_create_data = time.perf_counter()
            if self.use_complex_case:
                self.test_data, self.total_data_size_gb = create_complex_test_case(
                    batch_size=self.global_batch_size,
                    seq_length=self.seq_len,
                    field_num=self.field_num,
                    device="cpu",
                )
            else:
                self.test_data, self.total_data_size_gb = create_test_case(
                    batch_size=self.global_batch_size,
                    seq_length=self.seq_len,
                    field_num=self.field_num,
                    device="cpu",
                )
            end_create_data = time.perf_counter()
            logger.info(f"Data creation time: {end_create_data - start_create_data:.8f}s")

        # PUT operation - pass data directly to remote actor
        logger.info("Starting PUT operation...")
        start_put = time.perf_counter()
        ray.get(self.remote_store.put_data.remote(self.test_data))
        end_put = time.perf_counter()
        put_time = end_put - start_put
        put_gbit_per_sec = (self.total_data_size_gb * 8) / put_time

        # GET operation - retrieve data from remote actor
        logger.info("Starting GET operation...")
        start_get = time.perf_counter()
        _ = ray.get(self.remote_store.get_data.remote())
        end_get = time.perf_counter()
        get_time = end_get - start_get
        get_gbit_per_sec = (self.total_data_size_gb * 8) / get_time

        # Clear data
        ray.get(self.remote_store.clear_data.remote())

        # Calculate total throughput
        total_gbit_per_sec = (self.total_data_size_gb * 16) / (put_time + get_time)

        # Print summary
        logger.info("=" * 60)
        logger.info("RAY BASELINE THROUGHPUT TEST SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total Data Size: {self.total_data_size_gb:.6f} GiB")
        logger.info(f"PUT Time: {put_time:.8f}s")
        logger.info(f"GET Time: {get_time:.8f}s")
        logger.info(f"PUT Throughput: {put_gbit_per_sec:.8f} Gibit/s")
        logger.info(f"GET Throughput: {get_gbit_per_sec:.8f} Gibit/s")
        logger.info(f"Total Throughput (round-trip): {total_gbit_per_sec:.8f} Gibit/s")
        logger.info("=" * 60)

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
            "backend": "RayBaseline",
            "device": "cpu",
            "total_data_size_gb": self.total_data_size_gb,
            "put_time": put_time,
            "get_time": get_time,
            "put_gbit_per_sec": put_gbit_per_sec,
            "get_gbit_per_sec": get_gbit_per_sec,
            "total_gbit_per_sec": total_gbit_per_sec,
        }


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
    """Main entry point for the Ray baseline perftest script."""
    parser = argparse.ArgumentParser(description="Ray Baseline Throughput Test")
    parser.add_argument(
        "--global_batch_size",
        type=int,
        default=1024,
        help="Global batch size (default: 1024)",
    )
    parser.add_argument(
        "--field_num",
        type=int,
        default=10,
        help="Number of fields (default: 10)",
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=8192,
        help="Sequence length (default: 8192)",
    )
    parser.add_argument(
        "--num_test_iterations",
        type=int,
        default=5,
        help="Measured iterations after one warm-up (default: 5)",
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
        help="Worker node IP address (optional)",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Path to output CSV file (optional)",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="Ray",
        help="Display label recorded in CSV for plotting (default: Ray)",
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
        action="store_true",
        default=False,
        help="Use complex test case with nested tensors and nontensor fields (default: False, simple case)",
    )

    args = parser.parse_args()
    if args.num_test_iterations < 1:
        parser.error("--num_test_iterations must be positive")

    # Create and run tester
    tester = RayBaselineTester(
        global_batch_size=args.global_batch_size,
        field_num=args.field_num,
        seq_len=args.seq_len,
        num_test_iterations=args.num_test_iterations,
        head_node_ip=args.head_node_ip,
        worker_node_ip=args.worker_node_ip,
        output_csv=args.output_csv,
        use_complex_case=args.use_complex_case,
        label=args.label,
        size_label=args.size_label,
        group=args.group,
    )

    all_results = tester.run_iterations()
    if args.output_csv:
        write_results_to_csv(all_results, args.output_csv)

    logger.info("Ray baseline throughput test completed successfully!")


if __name__ == "__main__":
    main()
