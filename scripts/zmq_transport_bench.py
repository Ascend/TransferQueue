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

"""Cross-host SimpleStorage payload benchmark without Ray.

Measures the data plane only: ``ZmqPayloadTransfer`` PUT/GET of batched tensors against one
``SimpleStorageUnit``, the same requests ``AsyncSimpleStorageManager`` sends per unit. No
controller is involved. Pick the ZeroMQ binding with ``--zmq-backend`` on both hosts.

Storage host:
    python scripts/zmq_transport_bench.py serve --ip 192.168.11.100 --zmq-backend pyomq

Client host, with the ``endpoint`` from the server's ready line:
    python scripts/zmq_transport_bench.py drive --endpoint tcp://192.168.11.100:PORT --zmq-backend pyomq

The client prints one JSON line per (op, size): aggregate MB/s and per-request p50/p99 latency.
"""

import argparse
import asyncio
import json
import os
import signal
import threading
import time
from urllib.parse import urlsplit

SIZES = "64K,256K,1M,4M,16M,64M"
UNITS = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
# int64 token ids + float32 log-probs per position, as in an RL rollout batch.
BYTES_PER_POSITION = 8 + 4


def parse_size(text: str) -> int:
    text = text.strip().upper()
    if text[-1] in UNITS:
        return int(float(text[:-1]) * UNITS[text[-1]])
    return int(text)


def make_batch(batch: int, size: int):
    import torch

    seq_len = max(1, size // (batch * BYTES_PER_POSITION))
    return {
        "input_ids": torch.randint(0, 150_000, (batch, seq_len), dtype=torch.int64),
        "old_log_probs": torch.randn(batch, seq_len, dtype=torch.float32),
    }


def percentile(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def serve(args: argparse.Namespace) -> None:
    from transfer_queue.storage import simple_storage
    from transfer_queue.utils.zmq_backend import TQ_ZMQ_BACKEND

    # Bind the address the client dials rather than whatever Ray would pick.
    simple_storage.get_node_ip_address = lambda: args.ip
    unit = simple_storage.SimpleStorageUnit.__ray_metadata__.modified_class({})
    info = unit.get_zmq_server_info()
    ready = {"event": "ready", "zmq_backend": TQ_ZMQ_BACKEND, "endpoint": info.to_addr("put_get_socket")}
    print(json.dumps(ready), flush=True)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    stop.wait(args.duration or None)
    unit.shutdown()


async def timed_phase(transfer, peer, headers, payloads, iters: int) -> list[float]:
    """Run ``iters`` rounds of one request per worker; return every request's latency."""
    latencies: list[float] = []

    async def worker(header, payload):
        for _ in range(iters):
            started = time.perf_counter()
            await transfer.request(peer, header, send=payload)
            latencies.append(time.perf_counter() - started)

    await asyncio.gather(*(worker(h, p) for h, p in zip(headers, payloads, strict=True)))
    return latencies


async def drive(args: argparse.Namespace) -> None:
    import torch

    from transfer_queue.storage.payload_transfer import Operation, PayloadPeerInfo, RequestHeader, ZmqPayloadTransfer
    from transfer_queue.utils.enum_utils import Role
    from transfer_queue.utils.zmq_backend import TQ_ZMQ_BACKEND, zmq
    from transfer_queue.utils.zmq_utils import STORAGE_MANAGER_IDENTITY_PREFIX, ZMQServerInfo, ZMQSocketPool

    url = urlsplit(args.endpoint)
    server = ZMQServerInfo(Role.STORAGE, "bench-unit", url.hostname, {"put_get_socket": url.port})
    peer = PayloadPeerInfo("zmq", server)
    context = zmq.asyncio.Context()
    owner = f"{STORAGE_MANAGER_IDENTITY_PREFIX}bench"
    pool = ZMQSocketPool(context, owner, "put_get_socket", timeout=args.timeout, maxsize=args.concurrency)
    transfer = ZmqPayloadTransfer(owner_id=owner, pool=pool)
    try:
        for size in (parse_size(s) for s in args.sizes.split(",")):
            indexes = [list(range(w * args.batch, (w + 1) * args.batch)) for w in range(args.concurrency)]
            payloads = [make_batch(args.batch, size) for _ in indexes]
            nbytes = sum(t.numel() * t.element_size() for t in payloads[0].values())
            iters = args.iters or max(5, min(200, (1 << 30) // nbytes))
            puts = [RequestHeader(Operation.PUT, {"global_indexes": i}) for i in indexes]
            gets = [RequestHeader(Operation.GET, {"global_indexes": i, "fields": list(payloads[0])}) for i in indexes]

            await timed_phase(transfer, peer, puts, payloads, 2)
            # GET returns one tensor per sample.
            reply = await transfer.request(peer, gets[0])
            for field, sent_tensor in payloads[0].items():
                assert torch.equal(torch.stack(reply.payload[field]), sent_tensor), f"GET returned other {field}"

            for op, headers, sent in (("put", puts, payloads), ("get", gets, [None] * len(gets))):
                started = time.perf_counter()
                latencies = await timed_phase(transfer, peer, headers, sent, iters)
                elapsed = time.perf_counter() - started
                result = {
                    "zmq_backend": TQ_ZMQ_BACKEND,
                    "binding_version": zmq.__version__,
                    "op": op,
                    "bytes": nbytes,
                    "batch": args.batch,
                    "concurrency": args.concurrency,
                    "requests": len(latencies),
                    "mb_s": round(nbytes * len(latencies) / elapsed / 1e6, 1),
                    "p50_ms": round(percentile(latencies, 0.50) * 1e3, 3),
                    "p99_ms": round(percentile(latencies, 0.99) * 1e3, 3),
                }
                print(json.dumps(result), flush=True)
    finally:
        transfer.shutdown()
        pool.close()
        context.destroy(linger=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--zmq-backend", choices=("pyomq", "pyzmq"), help="sets TQ_ZMQ_BACKEND")
    sub = parser.add_subparsers(dest="mode", required=True)
    server = sub.add_parser("serve", parents=[common], help="run one SimpleStorageUnit")
    server.add_argument("--ip", default="127.0.0.1", help="address to bind and advertise")
    server.add_argument("--duration", type=float, default=0, help="exit after N seconds (0: until SIGINT)")
    client = sub.add_parser("drive", parents=[common], help="PUT/GET against a serving unit")
    client.add_argument("--endpoint", required=True, help="tcp://host:port from the server's ready line")
    client.add_argument("--sizes", default=SIZES, help=f"payload bytes per request (default {SIZES})")
    client.add_argument("--batch", type=int, default=16, help="samples per request")
    client.add_argument("--concurrency", type=int, default=1, help="requests in flight")
    client.add_argument("--iters", type=int, default=0, help="requests per worker and op (0: up to 1 GiB, 5..200)")
    client.add_argument("--timeout", type=int, default=120, help="per-request send/recv timeout in seconds")
    args = parser.parse_args()
    # Must precede the first transfer_queue import, which selects the binding.
    if args.zmq_backend:
        os.environ["TQ_ZMQ_BACKEND"] = args.zmq_backend
    if args.mode == "serve":
        serve(args)
    else:
        asyncio.run(drive(args))


if __name__ == "__main__":
    main()
