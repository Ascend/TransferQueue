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

"""Generate one client's data and time sequential requests to a shared storage unit."""

import asyncio
from time import perf_counter_ns

import torch
import zmq.asyncio
from tensordict import NonTensorStack, TensorDict

from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager
from transfer_queue.storage.payload_transfer import Operation, RequestHeader, ZmqPayloadTransfer
from transfer_queue.utils.zmq_utils import STORAGE_MANAGER_IDENTITY_PREFIX, ZMQSocketPool


def verify(payload, data):
    if payload is None or payload.keys() != data.keys():
        raise ValueError("GET returned the wrong fields")
    for name, values in payload.items():
        if not isinstance(values, list):
            raise ValueError(f"Expected a list of rows for {name}")
        for index, (row, expected) in enumerate(zip(values, data[name], strict=True)):
            if isinstance(expected, torch.Tensor):
                matches = isinstance(row, torch.Tensor) and row.dtype == expected.dtype and torch.equal(row, expected)
            else:
                matches = row == expected
            if not matches:
                raise ValueError(f"Incorrect GET result for {name} at index {index}")


def prepare(case, rank):
    """Pass real regular and nested batches through the same selection used by the storage manager."""
    dtype = getattr(torch, case.dtype)
    width = case.cell_bytes // dtype.itemsize
    generator = torch.Generator().manual_seed(42 + rank)
    data = {}
    expected = {}
    for col in range(case.fields):
        name = f"f{col}"
        if case.layout == "text" or (case.layout == "mixed" and col == 0):
            strings = [f"{i}-{col}-{rank}".ljust(case.cell_bytes, "x")[: case.cell_bytes] for i in range(case.rows)]
            expected[name] = strings
            data[name] = TensorDict({name: NonTensorStack(*strings)}, batch_size=[case.rows])[name]
            continue
        tensor = torch.randint(0, 127, (case.rows, width), dtype=dtype, generator=generator)
        rows = list(tensor.unbind())
        if case.layout == "ragged":
            half = width // 2
            lengths = [width - half, width + half] * (case.rows // 2) + [width] * (case.rows % 2)
            rows = list(tensor.flatten().split(lengths))
        expected[name] = rows
        data[name] = torch.nested.nested_tensor(rows) if case.layout in ("nested", "ragged") else tensor

    start = rank * case.rows
    indexes = list(range(start, start + case.rows))
    writes = []
    for offset in range(0, case.rows, case.block_rows):
        stop = min(case.rows, offset + case.block_rows)
        positions = list(range(offset, stop))
        fields = {k: AsyncSimpleStorageManager._select_by_positions(v, positions) for k, v in data.items()}
        put = RequestHeader(Operation.PUT, {"global_indexes": indexes[offset:stop], "data_parser": None})
        writes.append((put, fields))
    if case.layout == "reverse":
        indexes.reverse()
        for values in expected.values():
            values.reverse()
    get = RequestHeader(
        Operation.GET, {"global_indexes": indexes, "fields": list(data), "data_parser": None, "parser_args": None}
    )
    return writes, get, expected


def init_client(barrier):
    global _barrier
    _barrier = barrier
    torch.set_num_threads(1)


async def exercise(client, peer, case, rank, warmup, iterations):
    writes, get, expected = prepare(case, rank)
    for header, fields in writes:
        await client.request(peer, header, send=fields)
    verify((await client.request(peer, get)).payload, expected)
    del expected

    calls = [] if case.op == "get" else writes
    if case.op != "put":
        calls = [*calls, (get, None)]
    for _ in range(warmup):
        for header, fields in calls:
            await client.request(peer, header, send=fields)

    # The worker drains setup replies before any client starts the timed window.
    _barrier.wait()
    _barrier.wait()
    latencies = {"GET": [], "PUT": []}
    cycles = []
    start = perf_counter_ns()
    for _ in range(iterations):
        begin = perf_counter_ns()
        for header, fields in calls:
            tick = perf_counter_ns()
            reply = await client.request(peer, header, send=fields)
            latencies[header.operation.value].append(perf_counter_ns() - tick)
            del reply
        cycles.append(perf_counter_ns() - begin)
    return start, perf_counter_ns(), latencies, cycles


def run_rank(peer, case, rank, warmup, iterations):
    try:
        with zmq.asyncio.Context() as context:
            pool = ZMQSocketPool(
                context, STORAGE_MANAGER_IDENTITY_PREFIX + str(rank), "put_get_socket", timeout=60, maxsize=1
            )
            client = ZmqPayloadTransfer(owner_id=f"bench-{rank}", pool=pool)
            try:
                return asyncio.run(exercise(client, peer, case, rank, warmup, iterations))
            finally:
                client.shutdown()
                pool.close()
    except BaseException:
        _barrier.abort()
        raise
