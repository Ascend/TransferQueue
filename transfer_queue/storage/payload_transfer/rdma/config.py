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

"""Shared configuration dataclass, defaults, and helpers for one-sided RDMA payload transfers."""

from __future__ import annotations

import os
import resource
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from transfer_queue.storage.payload_transfer.rdma.signaling import DEFAULT_MAX_FRAME_BYTES
from transfer_queue.utils.affinity_utils import LocalAffinityPlan

# Default staging and signaling parameters shared across RDMA PayloadTransfer backends.
DEFAULT_RDMA_BUFFER_POOL_BYTES = 512 * 1024 * 1024  # 512 MiB client pool
DEFAULT_RDMA_SERVER_BUFFER_BYTES = 32 * 1024 * 1024  # 32 MiB SU staging buffer
DEFAULT_RDMA_INLINE_THRESHOLD_BYTES = 160 * 1024  # 160 KiB
DEFAULT_RDMA_MAX_PENDING_REQUESTS = 256
DEFAULT_RDMA_CONFIRM_GRACE_TIMEOUT_S = 35.0


def extract_backend_config(config: Mapping[str, Any] | None, backend_key: str) -> Mapping[str, Any]:
    """Return the ``payload_transfer.<backend_key>`` mapping from a SimpleStorage config, or ``{}``."""
    if not isinstance(config, Mapping):
        return {}
    raw_payload = config.get("payload_transfer")
    if not isinstance(raw_payload, Mapping):
        return {}
    nested = raw_payload.get(backend_key)
    return nested if isinstance(nested, Mapping) else {}


def memlock_hint(requested_bytes: int) -> str:
    """Return an actionable memlock hint if ``RLIMIT_MEMLOCK`` is below ``requested_bytes``."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    except (OSError, ValueError):
        return ""
    if soft != resource.RLIM_INFINITY and soft < requested_bytes:
        return (
            f" (RLIMIT_MEMLOCK soft={soft} B / hard={hard} B < requested {requested_bytes} B; "
            "configure `ulimit -l unlimited`, grant container IPC_LOCK, or lower client_buffer_pool_bytes / "
            "server_buffer_bytes)"
        )
    return ""


def parse_common_rdma_settings(
    conf: Mapping[str, Any],
    *,
    default_confirm_grace_s: float = DEFAULT_RDMA_CONFIRM_GRACE_TIMEOUT_S,
) -> dict[str, Any]:
    """Parse and validate staging, inline, and timeout fields shared by RDMA settings subclasses."""
    raw_pool = conf.get("client_buffer_pool_bytes")
    pool_bytes = DEFAULT_RDMA_BUFFER_POOL_BYTES if raw_pool is None else int(raw_pool)
    raw_client_buf = conf.get("client_buffer_bytes")
    client_buffer_bytes = None if raw_client_buf is None else int(raw_client_buf)
    raw_server_buf = conf.get("server_buffer_bytes")
    server_buffer_bytes = DEFAULT_RDMA_SERVER_BUFFER_BYTES if raw_server_buf is None else int(raw_server_buf)
    raw_inline = conf.get("inline_threshold_bytes")
    inline_threshold_bytes = DEFAULT_RDMA_INLINE_THRESHOLD_BYTES if raw_inline is None else int(raw_inline)

    raw_timeout = conf.get("request_timeout_s")
    timeout = (
        float(os.environ.get("TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT", 200)) if raw_timeout is None else float(raw_timeout)
    )
    raw_grace = conf.get("confirm_grace_timeout_s")
    grace = default_confirm_grace_s if raw_grace is None else float(raw_grace)

    for name, val in (
        ("client_buffer_pool_bytes", pool_bytes),
        ("server_buffer_bytes", server_buffer_bytes),
        ("request_timeout_s", timeout),
        ("confirm_grace_timeout_s", grace),
    ):
        if val <= 0:
            raise ValueError(f"{name} must be > 0, got {val}")
    if inline_threshold_bytes < 0:
        raise ValueError(f"inline_threshold_bytes must be >= 0, got {inline_threshold_bytes}")
    if client_buffer_bytes is not None:
        if client_buffer_bytes <= 0:
            raise ValueError(f"client_buffer_bytes must be > 0, got {client_buffer_bytes}")
        if client_buffer_bytes > pool_bytes:
            raise ValueError(
                f"client_buffer_bytes ({client_buffer_bytes}) must be <= client_buffer_pool_bytes ({pool_bytes})"
            )
        if client_buffer_bytes > server_buffer_bytes:
            raise ValueError(
                f"client_buffer_bytes ({client_buffer_bytes}) must be <= server_buffer_bytes ({server_buffer_bytes})"
            )

    return {
        "local_hostname": conf.get("local_hostname"),
        "client_buffer_pool_bytes": pool_bytes,
        "client_buffer_bytes": client_buffer_bytes,
        "server_buffer_bytes": server_buffer_bytes,
        "inline_threshold_bytes": inline_threshold_bytes,
        "request_timeout_s": timeout,
        "confirm_grace_timeout_s": grace,
    }


@dataclass(frozen=True)
class RdmaSettings:
    """Common validated settings shared by one-sided RDMA payload transfer backends."""

    owner_id: str
    local_hostname: str | None = None
    devices: str | None = None
    affinity_plan: LocalAffinityPlan | None = None
    client_buffer_pool_bytes: int = DEFAULT_RDMA_BUFFER_POOL_BYTES
    client_buffer_bytes: int | None = None
    server_buffer_bytes: int = DEFAULT_RDMA_SERVER_BUFFER_BYTES
    inline_threshold_bytes: int = DEFAULT_RDMA_INLINE_THRESHOLD_BYTES
    request_timeout_s: float = 200.0
    confirm_grace_timeout_s: float = DEFAULT_RDMA_CONFIRM_GRACE_TIMEOUT_S

    @property
    def numa_node(self) -> int | None:
        """Return the preferred NUMA node for registered staging memory."""
        return self.affinity_plan.numa_node if self.affinity_plan is not None else None

    @property
    def max_frame_bytes(self) -> int:
        """Return the signaling frame cap, auto-scaling above ``inline_threshold_bytes``."""
        return max(DEFAULT_MAX_FRAME_BYTES, self.inline_threshold_bytes + 16 * 1024 * 1024)

    @property
    def effective_client_buffer_bytes(self) -> int:
        """Return the per-request client buffer size (matches ``server_buffer_bytes`` capped by pool)."""
        if self.client_buffer_bytes is not None:
            return self.client_buffer_bytes
        return min(self.server_buffer_bytes, self.client_buffer_pool_bytes)
