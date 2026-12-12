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

"""Start a fresh Controller per case and synchronize load generators on the local clock."""

import asyncio
import gc
import multiprocessing
import os
import time
from contextlib import contextmanager, suppress
from pathlib import Path

import psutil
import ray
import zmq.asyncio

import transfer_queue
from transfer_queue.controller import TransferQueueController

from .results import summarize
from .workload import PARTITION, Connection, Driver, populate


def placement(drivers, sys_cpu=Path("/sys/devices/system/cpu"), cpus=None):
    """Prefer distinct physical cores on one NUMA node. Small CI runners share CPUs."""
    if cpus is None:
        if not hasattr(os, "sched_getaffinity"):
            return []
        cpus = sorted(os.sched_getaffinity(0))
    nodes = {}
    for cpu in cpus:
        root = sys_cpu / f"cpu{cpu}"
        topology = root / "topology"
        siblings = topology / "thread_siblings_list"
        core = topology / "core_id"
        if siblings.exists():
            core_key = siblings.read_text().strip()
        elif core.exists():
            pkg = topology / "physical_package_id"
            core_key = (pkg.read_text().strip() if pkg.exists() else "", core.read_text().strip())
        else:
            return []
        node = next(root.glob("node*"), root.parent).name
        cores = nodes.setdefault(node, {})
        cores.setdefault(core_key, cpu)
        if len(cores) == drivers + 4:
            return list(cores.values())
    return []


def configure_actor(actor, cpus):
    if cpus:
        for thread in psutil.Process().threads():
            with suppress(ProcessLookupError):
                os.sched_setaffinity(thread.id, cpus)
    return os.getpid(), transfer_queue.__file__


def run_driver(pipe, *args):
    try:
        asyncio.run(driver_loop(pipe, *args))
    except Exception as exc:
        pipe.send(RuntimeError(f"Load generator failed: {exc!r}"))
    finally:
        pipe.close()


async def driver_loop(pipe, config, info, indexes, rank, count, cpus):
    if cpus:
        os.sched_setaffinity(0, [cpus[4 + rank]])
    with zmq.asyncio.Context() as context:
        context.set(zmq.MAX_SOCKETS, min(4096, context.get(zmq.SOCKET_LIMIT)))
        connections = [Connection(context, info) for _ in range(count)]
        try:
            for i in range(0, count, 32):
                await asyncio.gather(*(conn.call("connect", {}) for conn in connections[i : i + 32]))
            driver = Driver(config, rank, indexes, connections)
            await driver.reset(initialize=True)
            pipe.send(None)
            while command := pipe.recv():
                if command == "reset":
                    await driver.reset()
                    gc.collect()
                    pipe.send(None)
                else:
                    start, seconds, rate, collect = command
                    result = await driver.run(start, seconds, rate)
                    pipe.send(result if collect else None)
                    del result
        finally:
            for conn in connections:
                conn.close()


def dispatch(pipes, command, timeout=90):
    for pipe in pipes:
        pipe.send(command)
    return receive(pipes, timeout)


def receive(pipes, timeout):
    results = []
    deadline = time.monotonic() + timeout
    for pipe in pipes:
        if not pipe.poll(max(0, deadline - time.monotonic())):
            raise TimeoutError("Load generator did not respond")
        result = pipe.recv()
        if isinstance(result, Exception):
            raise result
        results.append(result)
    return results


@contextmanager
def controller_case(config, backend, clients, span, cpus):
    if backend == "rust":
        from transfer_queue.rust_controller import RustControllerActor

        actor = RustControllerActor.remote()
    else:
        actor = TransferQueueController.remote()

    ctx = multiprocessing.get_context("spawn")
    pipes, workers = [], []
    try:
        info = ray.get(actor.get_zmq_server_info.remote(), timeout=90)
        pid, source = ray.get(actor.__ray_call__.remote(configure_actor, cpus[:4]), timeout=30)
        if Path(source).resolve() != Path(transfer_queue.__file__).resolve():
            raise RuntimeError(f"Ray loaded a different TransferQueue from {source}")
        process = psutil.Process(pid)
        indexes = asyncio.run(populate(info, config, span))
        allocated = None
        if backend == "python":
            # Read the row count directly so we do not clone status tensors or inflate Controller RSS.
            allocated = ray.get(
                actor.__ray_call__.remote(lambda a: a.partitions[PARTITION].allocated_samples_num), timeout=30
            )

        for rank in range(config.drivers):
            parent, child = ctx.Pipe()
            count = len(range(rank, clients, config.drivers))
            args = (child, config, info, indexes, rank, count, cpus)
            worker = ctx.Process(target=run_driver, args=args)
            worker.start()
            child.close()
            pipes.append(parent)
            workers.append(worker)
        receive(pipes, 120)

        def measure(rate, seconds, *, scout=False):
            warmup = min(config.warmup, 1) if scout else config.warmup
            if warmup:
                dispatch(pipes, (time.perf_counter() + 0.08, warmup, rate, False), warmup + 60)
            dispatch(pipes, "reset")
            start = time.perf_counter() + 0.08
            for pipe in pipes:
                pipe.send((start, seconds, rate, True))
            time.sleep(max(0.0, start - time.perf_counter()))
            process.cpu_percent()
            samples = receive(pipes, seconds + 60)
            cpu = process.cpu_percent()
            result = summarize(samples, seconds, rate)
            result["controller_cpu_pct"] = cpu
            result["controller_rss_bytes"] = process.memory_info().rss
            if config.capacity and rate is not None:
                phase = "probe" if scout else "trial"
                print(f"  {phase} @{rate} req/s  completed {result['rps']:.1f} req/s", flush=True)
            return result

        yield allocated, measure
    finally:
        for pipe in pipes:
            with suppress(OSError):
                pipe.send(None)
            pipe.close()
        for worker in workers:
            worker.join(timeout=3)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=3)
        with suppress(ray.exceptions.RayError):
            ray.get(actor.shutdown.remote(), timeout=10)
        ray.kill(actor)
