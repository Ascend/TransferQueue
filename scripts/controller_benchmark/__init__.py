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

"""Controller-only benchmark using real ZMQ requests from local mock clients."""

import itertools
import os
from dataclasses import dataclass, field

# Bump when changing the request mix, sampling policy or measurement definitions.
WORKLOAD_VERSION = 1
OPERATIONS = ("fetch", "kv", "notify")
MIX = ("fetch", "kv", "fetch", "notify")


def available_cpus():
    """Return the CPUs available to this process (Linux affinity mask, else logical CPU range)."""
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


@dataclass
class Config:
    """All workload settings needed to run the same cases on another checkout."""

    controller: str = "python"
    clients: list[int] = field(default_factory=lambda: [32])
    samples: int = 4096
    fields: int = 16
    batch_size: int | None = None
    request_fields: int | None = None
    index_span: list[int] | None = None
    duration: int = 10
    warmup: int = 3
    drivers: int | None = None
    rate: int | None = None
    capacity: bool = False
    p99_budget: list[int] | None = None

    def __post_init__(self):
        if self.controller not in ("python", "rust", "both"):
            raise ValueError("Unknown controller")
        if self.index_span is None:
            self.index_span = [self.samples, 64 * self.samples]
        if self.batch_size is None:
            self.batch_size = min(self.samples, 32)
        if self.request_fields is None:
            self.request_fields = min(self.fields, 6)
        if self.capacity and self.p99_budget is None:
            self.p99_budget = [25, 50]
        if not self.capacity and self.p99_budget is not None:
            raise ValueError("--p99-budget requires --capacity")
        for values in (self.clients, self.index_span, self.p99_budget):
            if values is None:
                continue
            if not values or len(set(values)) != len(values) or any(type(v) is not int or v < 1 for v in values):
                raise ValueError("Connections, index spans and budgets must be distinct positive integers per list")
        if min(self.index_span) < self.samples:
            raise ValueError("Each --index-span must be at least --samples")
        if not 1 <= self.batch_size <= self.samples or not 1 <= self.request_fields <= self.fields:
            raise ValueError("Require 1 <= batch-size <= samples and 1 <= request-fields <= fields")
        if self.duration < 1 or self.warmup < 0:
            raise ValueError("Duration must be positive and warmup nonnegative")
        if self.rate is not None and self.rate * self.duration < len(MIX):
            raise ValueError("--rate must schedule at least four requests per window")
        if self.drivers is None:
            available = len(available_cpus())
            self.drivers = min(8, min(self.clients), max(1, available - 4))
        if not 1 <= self.drivers <= min(self.clients):
            raise ValueError("Need at least one driver and at least one connection per driver")

    def cases(self):
        backends = ("python", "rust") if self.controller == "both" else (self.controller,)
        for i, (clients, span) in enumerate(itertools.product(self.clients, self.index_span)):
            # Alternate backends to reduce the impact of machine drift.
            for backend in backends[::-1] if i % 2 else backends:
                yield backend, clients, span
