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

"""Measure a single SimpleStorage worker from socket readiness through reply enqueue."""

from array import array
from threading import Lock
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch

from transfer_queue.storage.simple_storage import SimpleStorageUnit


class TimedStorageUnit(SimpleStorageUnit.__ray_metadata__.modified_class):
    """Include reply serialization and ZMQ enqueue, which happen after the storage handler returns."""

    def __init__(self):
        self.request_lock = Lock()
        self.samples = None
        self.torch_threads = None
        with patch("transfer_queue.storage.simple_storage.get_node_ip_address", return_value="127.0.0.1"):
            super().__init__({})

    def start_measurement(self):
        """Start recording after the last warmup reply has been sent and accounted for."""
        with self.request_lock:
            self.samples = {op: (array("Q"), set()) for op in ("GET", "PUT")}

    def finish_measurement(self, rows):
        """Collect the last reply before clearing this round's storage."""
        with self.request_lock, self._storage_lock:
            samples = self.samples
            self.samples = None
            self.storage_data.clear(list(range(rows)))
            return samples

    def _process_one_worker_request(self, router_socket, monitor):
        # A client can receive a reply before _send_multipart_reply records its duration.
        with self.request_lock:
            if self.torch_threads is None:
                self.torch_threads = torch.get_num_threads()
            self.operation = None
            self.started_ns = perf_counter_ns()
            super()._process_one_worker_request(router_socket, monitor)

    def _handle_payload(self, header, data):
        self.operation = header.operation.value
        return super()._handle_payload(header, data)

    def _send_multipart_reply(self, router_socket, identity, response_frames):
        super()._send_multipart_reply(router_socket, identity, response_frames)
        if self.samples is not None and self.operation in self.samples:
            times, frames = self.samples[self.operation]
            times.append(perf_counter_ns() - self.started_ns)
            frames.add(len(response_frames))


def summarize(ns):
    p50, p95, p99 = np.percentile(ns, [50, 95, 99]) / 1e6
    return {"p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99)}
