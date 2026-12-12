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

"""Metadata fixtures and mock clients. Each DEALER has at most one RPC in flight."""

import asyncio
import itertools
import math
import random
from collections import deque
from dataclasses import dataclass
from time import perf_counter, process_time
from uuid import uuid4

import torch
import zmq
import zmq.asyncio

from transfer_queue.utils.serial_utils import encode_field_schema
from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType, create_zmq_socket

from . import MIX, OPERATIONS, Config
from .results import Metrics

PARTITION = "controller-benchmark"
PADDING_CHUNK = 65536
RPC = {
    "connect": (ZMQRequestType.GET_LIST_PARTITIONS, ZMQRequestType.LIST_PARTITIONS_RESPONSE),
    "insert": (ZMQRequestType.GET_META, ZMQRequestType.GET_META_RESPONSE),
    "fetch": (ZMQRequestType.GET_META, ZMQRequestType.GET_META_RESPONSE),
    "kv": (ZMQRequestType.KV_RETRIEVE_META, ZMQRequestType.KV_RETRIEVE_META_RESPONSE),
    "notify": (ZMQRequestType.NOTIFY_DATA_UPDATE, ZMQRequestType.NOTIFY_DATA_UPDATE_ACK),
    "reset": (ZMQRequestType.RESET_CONSUMPTION, ZMQRequestType.RESET_CONSUMPTION_RESPONSE),
}


class Connection:
    def __init__(self, context, info):
        self.identity = f"bench-{uuid4().hex}"
        self.server = info.id
        self.socket = create_zmq_socket(context, zmq.DEALER, info.ip, self.identity.encode())
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDTIMEO, 30_000)
        self.socket.setsockopt(zmq.RCVTIMEO, 30_000)
        self.socket.connect(info.to_addr("request_handle_socket"))

    def close(self):
        self.socket.close(linger=0)

    async def call(self, operation, body):
        request_type, expected = RPC[operation]
        request = ZMQMessage.create(request_type, self.identity, body, self.server)
        await self.socket.send_multipart(request.serialize())
        frames = await self.socket.recv_multipart(copy=False)
        reply = ZMQMessage.deserialize(frames)
        if reply.request_type != expected or reply.receiver_id != self.identity:
            raise RuntimeError(f"Unexpected {reply.request_type} response to {operation}: {reply.body}")
        if operation in ("notify", "reset") and not reply.body["success"]:
            raise RuntimeError(f"{operation} failed: {reply.body}")
        return reply.body


def schema(fields):
    return encode_field_schema(
        {name: {"dtype": torch.float32, "shape": (32,), "is_nested": False, "is_non_tensor": False} for name in fields}
    )


def keys(start, count):
    return [f"key-{i:08d}" for i in range(start, start + count)]


async def populate(info, config, span):
    """Reserve lower indexes in a separate partition to control sparsity without adding live rows."""
    with zmq.asyncio.Context() as context:
        conn = Connection(context, info)
        try:
            padding = span - config.samples
            for start in range(0, padding, PADDING_CHUNK):
                await conn.call(
                    "insert",
                    {
                        "partition_id": "padding",
                        "mode": "insert",
                        "batch_size": min(PADDING_CHUNK, padding - start),
                        "data_fields": [],
                    },
                )
            fields = schema([f"field-{i:03d}" for i in range(config.fields)])
            indexes = []
            for start in range(0, config.samples, 4096):
                batch = keys(start, min(4096, config.samples - start))
                reply = await conn.call("kv", {"partition_id": PARTITION, "keys": batch, "create": True})
                rows = reply["metadata"].global_indexes
                indexes.extend(rows)
                await conn.call(
                    "notify", {"partition_id": PARTITION, "global_indexes": rows, "field_schema": fields, "ready": True}
                )
            if sorted(indexes) != list(range(padding, span)):
                raise RuntimeError("Controller indexes differ from the requested span")
            return indexes
        finally:
            conn.close()


@dataclass
class FetchTask:
    name: str
    submitted: int = 0
    pending: int = 0


class Driver:
    def __init__(self, config: Config, rank, indexes, connections):
        self.config = config
        self.rank = rank
        self.connections = connections
        self.keys = keys(0, config.samples)
        self.indexes = indexes
        self.fields = [f"field-{i:03d}" for i in range(config.request_fields)]
        self.schema = schema(self.fields)
        # Each process has private consumption buffers, so a reset cannot race a peer's fetch.
        # Keep enough tasks per driver that small fixtures do not serialize connections on reset.
        self.budget = max(1, (config.samples * 3 // 4) // config.batch_size)
        default_tasks = len(range(rank, max(16, 2 * config.drivers), config.drivers))
        min_tasks = max(2, math.ceil(len(connections) / self.budget) + 1)
        self.tasks = [f"task-{rank}-{i}" for i in range(max(default_tasks, min_tasks))]

    def fetch_body(self, name, size):
        return {
            "partition_id": PARTITION,
            "data_fields": self.fields,
            "batch_size": size,
            "task_name": name,
            "mode": "fetch",
        }

    async def reset(self, *, initialize=False):
        conn = self.connections[0]
        for name in self.tasks:
            if initialize:
                await conn.call("fetch", self.fetch_body(name, 1))
            await conn.call("reset", {"partition_id": PARTITION, "task_name": name})
        self.available = deque(FetchTask(name) for name in self.tasks)
        self.ready = asyncio.Event()
        self.random = random.Random(42 + self.rank)

    async def request(self, conn, operation, planned=None):
        size = self.config.batch_size
        if operation == "fetch":
            while not self.available:
                self.ready.clear()
                await self.ready.wait()
            task = self.available[0]
            task.submitted += 1
            task.pending += 1
            if task.submitted == self.budget:
                self.available.popleft()
            body = self.fetch_body(task.name, size)
        else:
            start = self.random.randrange(self.config.samples - size + 1)
            indexes = self.indexes[start : start + size]
            if operation == "kv":
                body = {"partition_id": PARTITION, "keys": self.keys[start : start + size], "create": False}
            else:
                body = {
                    "partition_id": PARTITION,
                    "global_indexes": indexes,
                    "field_schema": self.schema,
                    "ready": True,
                }

        sent = perf_counter()
        reply = await conn.call(operation, body)
        end = perf_counter()
        if operation == "kv" and reply["metadata"].global_indexes != indexes:
            raise RuntimeError("KV reply does not match the requested keys")
        if operation == "fetch" and reply["metadata"].size != size:
            raise RuntimeError(f"Expected {size} ready samples, got {reply['metadata'].size}")
        metric = self.metrics[operation]
        metric.rpc_ms.append((end - sent) * 1000)
        if planned is not None:
            metric.scheduled_ms.append((end - planned) * 1000)
        if end < self.stop:
            metric.completed[int(end - self.start)] += 1

        # Charge reset traffic to the window, but keep it out of business latency and throughput.
        if operation == "fetch":
            task.pending -= 1
            if not task.pending and task.submitted == self.budget:
                await conn.call("reset", {"partition_id": PARTITION, "task_name": task.name})
                self.resets += 1
                self.available.append(FetchTask(task.name))
                self.ready.set()

    async def schedule(self, queue, rate, total):
        drivers = self.config.drivers
        for n in range((total + drivers - 1) // drivers):
            # Advance the rank shift every two rounds so every driver gets an even operation mix
            # even when `drivers == 2 (mod 4)`.
            i = n * drivers + (self.rank + n // 2) % drivers
            if i >= total:
                break
            planned = self.start + i / rate
            delay = planned - perf_counter()
            if delay > 0 or n % 8 == 0:
                await asyncio.sleep(max(0, delay))
            operation = MIX[i % len(MIX)]
            if queue.full():
                self.metrics[operation].unsent += 1
            else:
                queue.put_nowait((operation, planned))
        for _ in self.connections:
            await queue.put(None)

    async def run(self, start, seconds, rate, *, drain_grace=5.0):
        self.metrics = {op: Metrics() for op in OPERATIONS}
        self.start, self.stop = start, start + seconds
        self.resets = 0
        mix = itertools.cycle(MIX)
        queue = asyncio.Queue(max(32, len(self.connections), (rate or 0) // (4 * self.config.drivers)))
        drain_deadline = self.stop + drain_grace

        async def issue(conn):
            if rate is None:
                while perf_counter() < self.stop:
                    await self.request(conn, next(mix))
            else:
                while item := await queue.get():
                    operation, planned = item
                    if perf_counter() >= drain_deadline:
                        # Bound post-window drain so severely overloaded runs report UNSUSTAINED
                        # instead of hitting the parent pipe timeout.
                        self.metrics[operation].unsent += 1
                        continue
                    await self.request(conn, operation, planned)

        await asyncio.sleep(max(0, start - perf_counter()))
        cpu = process_time()
        jobs = [issue(conn) for conn in self.connections]
        if rate is not None:
            jobs.append(self.schedule(queue, rate, rate * seconds))
        await asyncio.gather(*jobs)
        if rate is not None:
            await asyncio.sleep(max(0, self.stop - perf_counter()))
        return self.metrics, self.resets, 100 * (process_time() - cpu) / (perf_counter() - start)
