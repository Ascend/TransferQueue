# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Integration tests for MooncakeTEPayloadTransfer against real mooncake.engine.TransferEngine."""

from __future__ import annotations

import asyncio
import importlib.util
import subprocess
import sys
import threading
from typing import Any

import pytest
import torch

from transfer_queue.storage.payload_transfer import (
    MooncakeTEPayloadTransfer,
    Operation,
    PayloadReply,
    RequestHeader,
)

_HAS_MOONCAKE = (
    importlib.util.find_spec("mooncake") is not None and importlib.util.find_spec("mooncake.engine") is not None
)


async def _run_real_mooncake_tcp_loopback() -> None:
    stored_by_su: list[dict[int, dict[str, Any]]] = [{}, {}]
    locks = [threading.Lock(), threading.Lock()]

    def make_handler(su_idx: int):
        def handle(header: RequestHeader, data: dict[str, Any] | None) -> PayloadReply:
            idx = header.params["global_indexes"][0]
            with locks[su_idx]:
                if header.operation == Operation.PUT and data is not None:
                    stored_by_su[su_idx][idx] = data
                    return PayloadReply(meta={"ok": True})
                return PayloadReply(payload=stored_by_su[su_idx][idx])

        return handle

    # P2PHANDSHAKE requires a bare host IP (without explicit port) so each engine binds its own ephemeral RPC port.
    servers = [
        MooncakeTEPayloadTransfer(
            owner_id=f"real-srv-{i}",
            config={
                "protocol": "tcp",
                "local_hostname": "127.0.0.1",
                "client_buffer_pool_bytes": 256 * 1024,
                "max_chunk_bytes": 64 * 1024,
                "inline_threshold_bytes": 64 * 1024,
            },
        )
        for i in range(2)
    ]
    clients = [
        MooncakeTEPayloadTransfer(
            owner_id=f"real-cli-{i}",
            config={
                "protocol": "tcp",
                "local_hostname": "127.0.0.1",
                "client_buffer_pool_bytes": 128 * 1024,
                "max_chunk_bytes": 128 * 1024,
                "inline_threshold_bytes": 64 * 1024,
                "request_timeout_s": 5.0,
            },
        )
        for i in range(2)
    ]
    for c in clients:
        c.start_client()
    try:
        peers = [srv.listen(handle=make_handler(i)) for i, srv in enumerate(servers)]
        for srv, peer in zip(servers, peers, strict=True):
            assert peer.address["protocol"] == "tcp"
            assert peer.address["segment"] == f"127.0.0.1:{srv.engine.get_rpc_port()}"  # type: ignore[union-attr]
            assert srv.buffer_pool is not None and srv.buffer_pool.capacity_bytes == 64 * 1024
            assert srv.buffer_pool.active_slots == 1

        small = {"x": torch.tensor([1, 2, 3], dtype=torch.int64), "s": ["hi"]}
        large = {"x": torch.arange(32 * 1024, dtype=torch.float32)}  # 128 KiB
        await asyncio.gather(
            clients[0].request(peers[0], RequestHeader(Operation.PUT, {"global_indexes": [0]}), send=small),
            clients[0].request(peers[0], RequestHeader(Operation.PUT, {"global_indexes": [1]}), send=large),
            clients[1].request(peers[1], RequestHeader(Operation.PUT, {"global_indexes": [1]}), send=large),
        )

        replies = await asyncio.wait_for(
            asyncio.gather(
                clients[0].request(peers[0], RequestHeader(Operation.GET, {"global_indexes": [1], "fields": ["x"]})),
                clients[1].request(peers[1], RequestHeader(Operation.GET, {"global_indexes": [1], "fields": ["x"]})),
                clients[0].request(peers[1], RequestHeader(Operation.GET, {"global_indexes": [1], "fields": ["x"]})),
                clients[1].request(peers[0], RequestHeader(Operation.GET, {"global_indexes": [1], "fields": ["x"]})),
            ),
            timeout=5.0,
        )
        for rep in replies:
            assert rep.payload is not None
            torch.testing.assert_close(rep.payload["x"], large["x"])
        for c in clients:
            assert c.buffer_pool is not None and c.buffer_pool.active_slots == 0
    finally:
        for c in clients:
            c.shutdown()
        for srv in servers:
            srv.shutdown()


@pytest.mark.skipif(not _HAS_MOONCAKE, reason="mooncake.engine.TransferEngine not installed")
def test_real_mooncake_tcp_loopback_multi_su_mixed_end_to_end():
    """Run real mooncake.engine.TransferEngine multi-SU loopback in an isolated child process."""
    # Isolate C++ TransferEngine / TcpTransport teardown from the shared pytest process.
    proc = subprocess.run(
        [sys.executable, __file__],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Mooncake TCP loopback subprocess failed (rc={proc.returncode}):\n{proc.stderr}"


if __name__ == "__main__":
    asyncio.run(_run_real_mooncake_tcp_loopback())
