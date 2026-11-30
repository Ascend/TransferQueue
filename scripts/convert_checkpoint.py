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

"""Convert a trusted, legacy Python checkpoint to partition-local state rows."""

import argparse
import pickle
import shutil
import tempfile
from pathlib import Path

import torch

from transfer_queue.utils.checkpoint_utils import PYTHON_CONTROLLER_CHECKPOINT_VERSION, validate_checkpoint


def convert_checkpoint(source: Path, destination: Path) -> None:
    """Convert into a new directory, copying payload files and leaving the source untouched."""
    source, destination = source.resolve(), destination.resolve()
    if destination.is_relative_to(source):
        raise ValueError("The destination must be outside the source checkpoint directory")
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    controller_file = source / "controller_state.pkl"
    if not controller_file.is_file():
        raise ValueError("Expected a legacy Python checkpoint containing controller_state.pkl")
    with controller_file.open("rb") as stream:
        state = pickle.load(stream)
    if "format_version" in state:
        raise ValueError("This script only converts legacy, unversioned Python checkpoints")

    for partition in state["partitions"].values():
        if "row_mapping" in vars(partition):
            raise ValueError("Checkpoint already contains partition-local rows")
        indexes = partition.global_indexes | partition.pre_allocated_global_indexes
        # clear_consumption=False leaves historical consumption after payloads are cleared.
        # Those rows must survive conversion without becoming active again.
        consumption = vars(partition).pop("consumption_status")
        for consumed in consumption.values():
            indexes.update(consumed.nonzero().flatten().tolist())
        indexes = sorted(indexes)
        rows = torch.tensor(indexes, dtype=torch.long)
        capacity = max(len(indexes), 1)
        old_production = vars(partition).pop("production_status")
        partition._production_status = old_production.new_zeros((capacity, old_production.shape[1]))
        partition._production_status[: len(indexes)] = old_production[rows]
        partition._consumption_status = {}
        for task, consumed in consumption.items():
            compact = consumed.new_zeros(capacity)
            compact[: len(indexes)] = consumed[rows]
            partition._consumption_status[task] = compact
        partition.row_mapping = {index: row for row, index in enumerate(indexes)}
        partition._next_row = len(indexes)
        partition._free_rows = []
        partition._global_capacity = old_production.shape[0]

    state["format_version"] = PYTHON_CONTROLLER_CHECKPOINT_VERSION
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        converted = Path(temporary) / "checkpoint"
        shutil.copytree(source, converted)
        with (converted / controller_file.name).open("wb") as stream:
            pickle.dump(state, stream, protocol=pickle.HIGHEST_PROTOCOL)
        if not validate_checkpoint(converted):
            raise ValueError("Converted checkpoint failed validation; the destination was not created")
        converted.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Legacy Python checkpoint directory (trusted files only)")
    parser.add_argument("destination", type=Path, help="New checkpoint directory; must not exist")
    args = parser.parse_args()
    convert_checkpoint(args.source, args.destination)
    print(f"Converted checkpoint saved to {args.destination}")


if __name__ == "__main__":
    main()
