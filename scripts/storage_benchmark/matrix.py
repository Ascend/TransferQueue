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

"""Compare storage operations across a grid of row sizes, field counts, layouts and independent clients."""

import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from threading import BrokenBarrierError

import numpy as np
import psutil
import torch
import zmq

import transfer_queue

from .client import init_client, run_rank
from .worker import TimedStorageUnit, summarize


@dataclass(frozen=True)
class Workload:
    op: str
    layout: str
    rows: int
    fields: int
    cell_bytes: int
    block_rows: int
    dtype: str
    target_total_bytes: int | None = None

    @property
    def puts(self):
        return (self.rows + self.block_rows - 1) // self.block_rows


def measure(unit, pool, barrier, case, clients, warmup, iterations):
    process = psutil.Process()
    peer = unit.get_payload_peer_info()
    counts = {"GET": int(case.op != "put"), "PUT": case.puts if case.op != "get" else 0}

    def abort_on_failure(job):
        # Client initialization can fail before run_rank reaches the barrier.
        if job.cancelled() or job.exception() is not None:
            barrier.abort()

    jobs = []
    try:
        for rank in range(clients):
            job = pool.submit(run_rank, peer, case, rank, warmup, iterations)
            job.add_done_callback(abort_on_failure)
            jobs.append(job)
        barrier.wait()
        unit.start_measurement()
        rss_start = rss_peak = process.memory_info().rss
        barrier.wait()
    except BrokenBarrierError:
        for job in jobs:
            if not isinstance(job.exception(), BrokenBarrierError):
                job.result()
        raise
    except BaseException:
        barrier.abort()
        raise

    pending = jobs
    while pending:
        _, pending = wait(pending, timeout=0.005)
        rss_peak = max(rss_peak, process.memory_info().rss)
    results = [job.result() for job in jobs]
    seconds = (max(x[1] for x in results) - min(x[0] for x in results)) / 1e9
    loops = clients * iterations
    samples = unit.finish_measurement(clients * case.rows)

    payload = case.cell_bytes * case.fields * case.rows
    record = dict(
        asdict(case),
        clients=clients,
        worker_torch_threads=unit.torch_threads,
        iterations=iterations,
        warmup=warmup,
        payload_bytes=payload,
        max_cell_bytes=case.cell_bytes * 3 // 2 if case.layout == "ragged" else case.cell_bytes,
        seconds=seconds,
        rss_start_mib=rss_start / 2**20,
        rss_peak_mib=rss_peak / 2**20,
        ops_per_s=loops * sum(counts.values()) / seconds,
        mib_per_s=payload * loops * (2 if case.op == "cycle" else 1) / 2**20 / seconds,
        cycle=summarize(np.concatenate([cycles for _, _, _, cycles in results])),
    )
    if platform.system() == "Linux":
        # This high-water mark covers the worker process lifetime. Run a single
        # condition in a fresh process to compare peaks including short spikes.
        import resource

        record["process_peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    for op, per_loop in counts.items():
        if not per_loop:
            continue
        times = np.concatenate([elapsed[op] for _, _, elapsed, _ in results])
        worker, frames = samples[op]
        if len(times) != len(worker) or len(times) != loops * per_loop or len(frames) != 1:
            raise RuntimeError(f"Inconsistent {op} counts or reply layout")
        (frame_count,) = frames
        record[op.lower()] = dict(
            count=len(times), rpc=summarize(times), worker=summarize(worker), response_frames=frame_count
        )
    return record


def run(args):
    """Reuse one storage unit and one process per client across all rounds of a workload."""
    ctx = multiprocessing.get_context("spawn")
    unit = TimedStorageUnit()
    try:
        for clients in args.clients:
            barrier = ctx.Barrier(clients + 1, timeout=90)
            with ProcessPoolExecutor(
                max_workers=clients, mp_context=ctx, initializer=init_client, initargs=(barrier,)
            ) as pool:
                for case in args.cases:
                    for trial in range(1, args.rounds + 1):
                        result = measure(unit, pool, barrier, case, clients, args.warmup, args.iterations)
                        result.update(
                            source=transfer_queue.__file__,
                            round=trial,
                            torch=torch.__version__,
                            pyzmq=zmq.__version__,
                            python=platform.python_version(),
                        )
                        yield result
    finally:
        unit.shutdown()
