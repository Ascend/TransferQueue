# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The TransferQueue Team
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

import asyncio
import os
import time
from collections import defaultdict
from collections.abc import Mapping
from operator import itemgetter
from pathlib import Path
from typing import Any, Callable, NamedTuple

import torch
import zmq
from omegaconf import DictConfig
from tensordict import NonTensorStack, TensorDict

from transfer_queue.metadata import BatchMeta, extract_field_schema
from transfer_queue.storage.exceptions import StorageKeyNotFoundError
from transfer_queue.storage.managers.base import StorageManager, StorageManagerFactory
from transfer_queue.storage.payload_transfer import (
    DirectTensorDestination,
    Operation,
    PayloadPeerInfo,
    PayloadReply,
    PayloadTransfer,
    PayloadTransferFactory,
    RequestHeader,
    StorageRejected,
    TransferError,
    TransferTimeout,
)
from transfer_queue.storage.payload_transfer.direct_get import Column
from transfer_queue.utils.common import log_heavy_operation
from transfer_queue.utils.logging_utils import get_logger
from transfer_queue.utils.tensor_utils import _pack_tensor_values
from transfer_queue.utils.zmq_utils import (
    TQ_SOCKET_POOL_SIZE,
    ZMQMessage,
    ZMQRequestType,
    ZMQServerInfo,
    ZMQSocketPool,
)

logger = get_logger(__name__)

TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT = int(os.environ.get("TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT", 200))  # seconds

# Attempts per storage-unit request, including the first. Each backend isolates
# failed sockets or peer handles internally before a retry.
TQ_SIMPLE_STORAGE_MAX_ATTEMPTS = int(os.environ.get("TQ_SIMPLE_STORAGE_MAX_ATTEMPTS", 3))

# Timeout for the post-failure probe, which only has to answer whether the unit still serves.
TQ_SIMPLE_STORAGE_PROBE_TIMEOUT = int(os.environ.get("TQ_SIMPLE_STORAGE_PROBE_TIMEOUT", 10))

# A selective dump or load sends one request per unit covering all of its rows, so its duration
# grows with the selection and shared-filesystem speed rather than with a batch.
TQ_SIMPLE_STORAGE_DUMP_TIMEOUT = int(os.environ.get("TQ_SIMPLE_STORAGE_DUMP_TIMEOUT", 3600))


_SHAREABLE_PARSER_ARG_TYPES = (type(None), bool, int, float, str)


def _parser_arg_identity(parser_arg: Any, pos: int) -> tuple:
    """Return a key equal for two plain parser_args (scalars and lists of them) of equal type and value.

    Any other argument, such as a tensor, gets one unique to batch position ``pos``: a linked
    row is then parsed once per such key instead of being shared across keys.
    """

    def identity(value: Any) -> tuple | None:
        if isinstance(value, _SHAREABLE_PARSER_ARG_TYPES):
            return (type(value), value)
        if isinstance(value, list | tuple):
            items = [identity(item) for item in value]
            return None if None in items else (type(value), tuple(items))
        return None

    key = identity(parser_arg)
    return ("position", pos) if key is None else ("value", key)


class StorageUnitTimeout(RuntimeError):
    """A storage unit did not answer within the send/recv timeout.

    Distinct from an error the unit reported: only a missing answer or transient transport
    failure is worth retrying on a fresh connection.
    """


def _request_context(params: dict[str, Any], data: dict[str, Any] | None) -> str:
    fields = list(data) if data is not None else list(params.get("fields", ()))
    return f"samples={len(params['global_indexes'])} fields={fields}"


def _describe_unit_state(body: dict[str, Any]) -> str:
    """Summarize a successful probe: the unit is serving again, plus its own counters.

    Draws no conclusion about the timed-out request: the counters are cumulative per
    operation and carry no request identity, so no value of them locates one request.
    """
    parts = [
        f"requests_arrived={body.get('requests_arrived')}",
        f"arrivals_by_op={body.get('arrivals_by_op')}",
        f"active_keys={body.get('active_keys')}",
        f"rss_gb={body.get('process_rss_bytes', 0) / 2**30:.2f}",
    ]
    op_stats = body.get("op_stats") or {}
    if op_stats:
        parts.append(f"completed={ {op: stats.get('request_count') for op, stats in op_stats.items()} }")
    else:
        # Only with Prometheus enabled; an empty dict would read as "served nothing".
        parts.append("completed=unavailable(prometheus_disabled)")
    return f"verdict=unit_serving_again ({' '.join(parts)})"


def _build_update_field_schema(
    global_indexes: list[int],
    per_unit: list[tuple[list[int], dict[str, dict[str, Any]]]],
) -> dict[str, dict[str, Any]]:
    """Assemble field schemas in batch order from per-unit shapes and batch positions."""
    repeated_positions = None
    if len(set(global_indexes)) < len(global_indexes):
        # Metadata-based updates can repeat a row. All occurrences must describe the
        # last stored value, even when earlier occurrences had different shapes.
        last_positions = {idx: pos for pos, idx in enumerate(global_indexes)}
        repeated_positions = [last_positions[idx] for idx in global_indexes]
    dtypes: dict[str, Any] = {}
    shapes: dict[str, list[tuple | None]] = defaultdict(lambda: [None] * len(global_indexes))
    non_tensor: set[str] = set()
    for batch_positions, described in per_unit:
        for field_name, description in described.items():
            unit_shapes = description["shapes"]
            if unit_shapes is None:
                non_tensor.add(field_name)
                continue
            dtypes[field_name] = description["dtype"]
            ordered = shapes[field_name]
            # Serialization turns the unit's tuples into lists; shapes are compared and hashed here.
            for pos, shape in zip(batch_positions, unit_shapes, strict=True):
                ordered[pos] = tuple(shape)

    field_schema: dict[str, dict[str, Any]] = {}
    for field_name in non_tensor | set(shapes):
        # A column is only a tensor column when every unit stored tensors for it.
        if field_name in non_tensor:
            field_schema[field_name] = {"dtype": None, "shape": None, "is_nested": False, "is_non_tensor": True}
            continue
        ordered = shapes[field_name]
        if None in ordered:
            raise ValueError(f"Missing stored shape for field {field_name!r}")
        if repeated_positions is not None:
            ordered = [ordered[pos] for pos in repeated_positions]
        is_nested = len(set(ordered)) > 1
        field_schema[field_name] = {
            "dtype": dtypes[field_name],
            "shape": None if is_nested else ordered[0],
            "is_nested": is_nested,
            "is_non_tensor": False,
        }
        if is_nested:
            field_schema[field_name]["per_sample_shapes"] = ordered
    return field_schema


_SU_SUBDIR = "simple_storage"
_SU_INFO_FILE = "storage_unit_info.json"


class RoutingGroup(NamedTuple):
    """Routing result for a single storage unit."""

    global_indexes: list[int]  # global indexes routed to this SU
    batch_positions: list[int]  # corresponding positions in the original batch


class _ReadMapping(NamedTuple):
    """Map a source row and parser argument to output positions."""

    global_index: int
    parser_arg: Any
    output_positions: list[int]


class _RoutedGetRequest(NamedTuple):
    """Single StorageUnit GET request after hash routing."""

    su_id: str
    global_indexes: list[int]
    fields: tuple[str, ...]
    rows: list[_ReadMapping]

    def destinations(self, columns: dict[str, Column]) -> dict[str, DirectTensorDestination] | None:
        """Build per-field direct destinations sharing this SU request's output row positions."""
        fields = [f for f in self.fields if f in columns]
        if not fields:
            return None
        # For aligned kv_link groups, write only slot 0 per group; Column.finish() broadcasts the rest.
        rows = tuple(row.output_positions[0] for row in self.rows)
        # Compress equal-step positions into a range so the codec takes its O(1) 1-D/2-D slice path.
        step = rows[1] - rows[0] if len(rows) > 1 else 1
        positions: range | tuple[int, ...] = rows
        if step > 0 and all(pos == rows[0] + i * step for i, pos in enumerate(rows)):
            positions = range(rows[0], rows[-1] + 1, step)
        return {f: DirectTensorDestination(columns[f], positions) for f in fields}


def _request_group_size(rows: list[_ReadMapping]) -> int:
    """Return the uniform output fan-out group size for one routed SU request, or ``0`` if ineligible.

    ``1`` denotes 1-to-1 rows (any order, uniform or ragged). ``G > 1`` denotes aligned fixed-size
    contiguous ``kv_link`` groups ``[k*G, ..., (k+1)*G - 1]`` eligible for post-receive bulk
    broadcast ``grouped[:, 1:].copy_(grouped[:, :1])`` on uniform fields.
    """
    group_size = len(rows[0].output_positions)
    if group_size == 1:
        return 1 if all(len(r.output_positions) == 1 for r in rows) else 0
    if group_size > 1 and all(
        len(r.output_positions) == group_size
        and r.output_positions[0] % group_size == 0
        and r.output_positions[-1] - r.output_positions[0] == group_size - 1
        for r in rows
    ):
        return group_size
    return 0


def _preallocate_get_fields(metadata: BatchMeta, routed_requests: list[_RoutedGetRequest]) -> dict[str, Column]:
    """Allocate a column only if all its requests agree on the output group size."""
    groups: dict[str, int] = {}
    for req in routed_requests:
        size = _request_group_size(req.rows)
        for field in req.fields:
            if groups.setdefault(field, size) != size:
                groups[field] = 0

    columns = {}
    for field, group_size in groups.items():
        if group_size and metadata.size % group_size == 0:
            column = Column.allocate(metadata.field_schema.get(field), metadata.size, group_size)
            if column is not None:
                columns[field] = column
    return columns


@StorageManagerFactory.register("SimpleStorage")
class AsyncSimpleStorageManager(StorageManager):
    """Asynchronous storage manager that handles multiple storage units.

    This manager provides async put/get/clear operations across multiple SimpleStorageUnit
    instances using ZMQ communication and dynamic socket management.
    """

    def __init__(
        self,
        controller_info: ZMQServerInfo,
        config: DictConfig,
        zmq_context: zmq.asyncio.Context | None = None,
    ):
        super().__init__(controller_info, config, zmq_context=zmq_context)
        try:
            # Storage-unit RPC, on whichever context the base class settled on.
            self.storage_rpc_pool = ZMQSocketPool(
                self.zmq_context,
                self.storage_manager_id,
                "put_get_socket",
                timeout=TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT,
            )
            self.storage_probe_pool = ZMQSocketPool(
                self.zmq_context,
                f"{self.storage_manager_id}_probe",
                "put_get_socket",
                timeout=TQ_SIMPLE_STORAGE_PROBE_TIMEOUT,
                maxsize=1,
            )
            self.storage_dump_pool = ZMQSocketPool(
                self.zmq_context,
                f"{self.storage_manager_id}_dump",
                "put_get_socket",
                timeout=TQ_SIMPLE_STORAGE_DUMP_TIMEOUT,
            )

            self.config = config
            server_infos: ZMQServerInfo | dict[str, ZMQServerInfo] | None = config.get("zmq_info", None)
            if server_infos is None:
                raise ValueError("AsyncSimpleStorageManager requires non-empty 'zmq_info' in config.")

            self.storage_unit_infos = self._register_servers(server_infos)
            raw_peers = config.get("payload_peers")
            self._payload_peers = self._resolve_payload_peers(raw_peers)
            self.payload_transfer = PayloadTransferFactory.create_client(
                owner_id=self.storage_manager_id,
                config=config,
                peers=self._payload_peers if raw_peers is not None else None,
                pool=self.storage_rpc_pool,
            )
            self._warn_if_pool_can_exhaust_context(len(self.storage_unit_infos))
        except BaseException:
            self.close()
            raise

    def _resolve_payload_peers(self, raw_peers: Any) -> dict[str, PayloadPeerInfo]:
        """Normalize peer discovery descriptors once during manager initialization."""
        if raw_peers is None:
            return {su_id: PayloadPeerInfo("zmq", info) for su_id, info in self.storage_unit_infos.items()}
        resolved: dict[str, PayloadPeerInfo] = {}
        for su_id, peer in raw_peers.items():
            if not isinstance(peer, PayloadPeerInfo):
                raise TypeError(f"Invalid payload peer for {su_id}: {peer!r}")
            resolved[su_id] = peer
        return resolved

    def _warn_if_pool_can_exhaust_context(self, num_units: int) -> None:
        """Warn when the pool may park more sockets than the context can hold.

        The cap is per (owner, address), so it multiplies by storage-unit count while the
        context ceiling does not. At a few thousand units the product passes ZMQ_MAX_SOCKETS,
        where a lease fails with EMFILE instead of degrading.
        """
        try:
            budget = self.zmq_context.get(zmq.MAX_SOCKETS)
        except zmq.ZMQError:  # pragma: no cover - context already terminating
            return
        worst_case = (TQ_SOCKET_POOL_SIZE + 1) * num_units
        if worst_case > budget:
            logger.warning(
                f"[{self.storage_manager_id}]: storage RPC pool may hold up to "
                f"({TQ_SOCKET_POOL_SIZE} + 1 probe) x {num_units} = {worst_case} idle sockets, above this "
                f"context's ZMQ_MAX_SOCKETS ({budget}). Concurrent requests can then fail to "
                f"open a socket. Lower TQ_SOCKET_POOL_SIZE or raise TQ_CLIENT_ZMQ_MAX_SOCKETS "
                f"(with enough file descriptors, see ulimit -n)."
            )

    def _register_servers(self, server_infos: "ZMQServerInfo | dict[Any, ZMQServerInfo]"):
        """Register and validate server information.

        Args:
            server_infos: ZMQServerInfo | dict[Any, ZMQServerInfo])
                ZMQServerInfo or dict of server infos to register.

        Returns:
            Dictionary with server IDs as keys and ZMQServerInfo objects as values.

        Raises:
            ValueError: If server_infos format is invalid.
        """
        server_infos_transform = {}

        if isinstance(server_infos, ZMQServerInfo):
            server_infos_transform[server_infos.id] = server_infos
        elif isinstance(server_infos, Mapping):
            for k, v in server_infos.items():
                if not isinstance(v, ZMQServerInfo):
                    raise ValueError(f"Invalid server info for key {k}: {v}")
                server_infos_transform[v.id] = v
        else:
            raise ValueError(f"Invalid server infos: {server_infos}")

        return server_infos_transform

    def _group_by_hash(self, global_indexes: list[int]) -> dict[str, RoutingGroup]:
        """Group samples by global_idx % num_su, return {storage_id: RoutingGroup}.

        Routing depends solely on global_idx, independent of batch_size, key ordering,
        or number of calls. The same global_idx always routes to the same SU across
        put/get/clear operations.

        NOTE: Dynamic SU scaling requires a data migration mechanism (not yet supported).
        """
        storage_unit_keys = list(self.storage_unit_infos.keys())
        num_units = len(storage_unit_keys)
        gi_lists: dict[str, list[int]] = defaultdict(list)
        pos_lists: dict[str, list[int]] = defaultdict(list)
        for pos, global_idx in enumerate(global_indexes):
            key = storage_unit_keys[global_idx % num_units]
            gi_lists[key].append(global_idx)
            pos_lists[key].append(pos)
        return {key: RoutingGroup(gi_lists[key], pos_lists[key]) for key in gi_lists}

    def _describe_storage_unit(self, storage_unit_id: str) -> str:
        """Return ``ip:port`` (plus optional transport peer details) for diagnostics.

        The unit id is a random uuid4 fragment that carries no location, so a bare id in an
        error message cannot be traced back to a node. Diagnostics must not mask a failure.
        """
        info = self.storage_unit_infos.get(storage_unit_id)
        if info is None:
            return "endpoint unknown (unit not registered with this manager)"
        desc = f"{info.ip}:{info.ports.get('put_get_socket')}"
        peers = getattr(self, "_payload_peers", None)
        peer = peers.get(storage_unit_id) if isinstance(peers, Mapping) else None
        transfer = getattr(self, "payload_transfer", None)
        if isinstance(transfer, PayloadTransfer) and peer is not None:
            extra = transfer.describe_peer(peer)
            if extra:
                desc = f"{desc}, {extra}"
        return desc

    async def _probe_storage_unit(self, target_storage_unit: str) -> dict[str, Any]:
        """Read the unit's counters through the dedicated probe pool.

        Served by the same worker thread as put and get, so an answer proves the unit is serving.
        """
        async with self.storage_probe_pool.alease(self.storage_unit_infos[target_storage_unit]) as socket:
            request_msg = ZMQMessage.create(
                request_type=ZMQRequestType.GET_METRICS,  # type: ignore[arg-type]
                sender_id=f"{self.storage_manager_id}_probe",
                receiver_id=target_storage_unit,
                body={},
            )
            await socket.send_multipart(request_msg.serialize())
            messages = await socket.recv_multipart(copy=False)
            response_msg = ZMQMessage.deserialize(messages)
            if response_msg.request_type != ZMQRequestType.METRICS_RESPONSE:
                raise RuntimeError(f"unexpected probe response type {response_msg.request_type}")
            return response_msg.body

    async def _diagnose_storage_unit(self, target_storage_unit: str) -> str:
        """Report whether the unit is reachable and serving after a request to it timed out.

        Returns one log line and never raises: it runs while another failure is being reported.
        Says nothing about where that request went; no per-request state exists to show it.
        """
        info = self.storage_unit_infos.get(target_storage_unit)
        if info is None:
            return "verdict=unknown(unit_not_registered)"

        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(info.ip, info.ports.get("put_get_socket")), timeout=5
            )
            writer.close()
            tcp = "tcp=up"
        except Exception as e:
            tcp = f"tcp=down({type(e).__name__})"

        peers = getattr(self, "_payload_peers", None)
        peer = peers.get(target_storage_unit) if isinstance(peers, Mapping) else None
        transfer = getattr(self, "payload_transfer", None)
        if isinstance(transfer, PayloadTransfer) and peer is not None:
            extra = await transfer.diagnose_peer(peer)
            if extra:
                tcp = f"{tcp} {extra}"

        try:
            body = await self._probe_storage_unit(target_storage_unit=target_storage_unit)
        except zmq.error.Again:
            return f"{tcp} verdict=unit_not_serving (no probe answer in {TQ_SIMPLE_STORAGE_PROBE_TIMEOUT}s)"
        except Exception as e:
            return f"{tcp} verdict=unknown (probe failed: {type(e).__name__}: {e})"

        return f"{tcp} {_describe_unit_state(body)}"

    @staticmethod
    def _select_by_positions(field_data, positions: list[int]):
        """Slice a single field's data by non-contiguous batch positions.

        This method optimizes selection to minimize memory overhead and network fragmentation:
        - Nested tensors: Unbinds into a list of views (end-to-end zero-copy).
        - Regular tensors (step == 1): Returns a contiguous slice (end-to-end zero-copy).
        - Regular tensors (step > 1): Returns a strided view (shares storage). Note that
          downstream serialization will force a `.contiguous()` copy, but slicing is still
          faster than `index_select` and the peak memory period is reduced.
        - Regular tensors (irregular): Falls back to `index_select` to assemble a single
          contiguous tensor, preventing excessive ZMQ multipart frames.
        - NonTensorStack: tolist → select → re-wrap.
        - List: Direct index selection via `itemgetter`.
        - Numpy arrays / Others: Advanced indexing (memory copy).
        """

        n = len(positions)
        if n == 0:
            raise ValueError("No positions specified for selection.")

        # --- Handle PyTorch Tensors ---
        if isinstance(field_data, torch.Tensor):
            if field_data.is_nested:
                # Nested tensors cannot be directly sliced into a single tensor view.
                # Unbinding and selecting returns a list of individual views (zero-copy),
                # which is acceptable for nested structures.
                unbound = field_data.unbind()
                getter = itemgetter(*positions) if len(positions) > 1 else lambda seq: (seq[positions[0]],)
                selected = getter(unbound)
                return list(selected)
            else:
                # --- Smart Slicing for Regular Tensors ---
                # Goal: Return a single underlying memory view (zero-copy) to avoid both
                # memory allocation overhead and downstream ZMQ frame fragmentation.

                # Case 1: Single element selection (returns a single-row view)
                if n == 1:
                    # Single element is natively contiguous
                    return field_data[positions[0] : positions[0] + 1]

                # Case 2: Check if positions form a constant-stride sequence
                step = positions[1] - positions[0]
                is_constant_stride = True
                for i in range(2, n):
                    if positions[i] - positions[i - 1] != step:
                        is_constant_stride = False
                        break

                # If perfectly regular (e.g., [0, 2, 4]), use Python slicing to get a view
                if is_constant_stride and step > 0:
                    # Note:
                    # A strided slice (step > 1) creates a non-contiguous view.
                    # While it shares storage here, the downstream MsgpackEncoder will force
                    # a .contiguous() copy before extracting the buffer. However, this pure
                    # Python slicing is still more efficient than falling back to index_select,
                    # and it reduces memory peak period.
                    return field_data[positions[0] : positions[-1] + 1 : step]

                # Case 3: Fallback for irregular indices (Typically this will not happen!)
                # We intentionally accept a memory copy here to assemble a single contiguous
                # tensor. Returning a list of individual views for irregular indices would
                # generate excessive multipart ZMQ frames, severely degrading network performance.
                else:
                    idx_tensor = torch.tensor(positions, device=field_data.device)
                    return torch.index_select(field_data, dim=0, index=idx_tensor)

        # --- Handle Non-Tensor Types ---
        elif isinstance(field_data, NonTensorStack):
            items = field_data.tolist()
            getter = itemgetter(*positions) if len(positions) > 1 else lambda seq: (seq[positions[0]],)
            selected = getter(items)
            return NonTensorStack(*selected)
        elif isinstance(field_data, list):
            getter = itemgetter(*positions) if len(positions) > 1 else lambda seq: (seq[positions[0]],)
            selected = getter(field_data)
            return list(selected)
        else:
            return field_data[positions]

    async def put_data(
        self, data: TensorDict, metadata: BatchMeta, data_parser: Callable[[Any], Any] | None = None
    ) -> None:
        """
        Send data to remote StorageUnit based on metadata.

        Routes each sample to its target SU using global_idx % num_su (hash routing).
        Complexity: O(F) for schema extraction + O(S) for data distribution.

        Args:
            data: TensorDict containing the data to store.
            metadata: BatchMeta containing storage location information.
            data_parser: Optional callable to parse reference data (e.g., URLs) into real
                         content. The input is a plain dict (not TensorDict) mapping
                         field_name -> batched values. For a regular tensor column the
                         value is a batched tensor; for nested tensors (jagged or strided)
                         and NonTensorStack columns the values are extracted into a list.
                         Return a dict with the same keys, element counts, and inner order,
                         replacing entries with new values rather than mutating input
                         buffers in place. Executed distributedly on each SimpleStorageUnit.
        """

        logger.debug(f"[{self.storage_manager_id}]: receive put_data request, putting {metadata.size} samples.")

        batch_size = metadata.size

        if batch_size == 0:
            return

        field_schema = extract_field_schema(data)

        routing = self._group_by_hash(metadata.global_indexes)
        tasks = []
        for su_id, group in routing.items():
            storage_data = {f: self._select_by_positions(data[f], group.batch_positions) for f in data.keys()}
            tasks.append(
                self._put_to_single_storage_unit(
                    group.global_indexes,
                    storage_data,
                    target_storage_unit=su_id,
                    data_parser=data_parser,
                )
            )

        try:
            await asyncio.gather(*tasks)
        except Exception as e:
            # The offending unit is named in the error itself; the full routing list can run to
            # hundreds of ids, which buries it.
            logger.error(
                f"[{self.storage_manager_id}]: put_data failed. "
                f"partition_id={metadata.partition_ids[0]}, "
                f"num_samples={metadata.size}, "
                f"num_storage_units={len(routing)}, "
                f"error={type(e).__name__}: {e}"
            )
            raise

        partition_id = metadata.partition_ids[0]
        await self.notify_data_update(
            partition_id,
            metadata.global_indexes,
            field_schema,
        )

    async def update_data(
        self,
        metadata: BatchMeta,
        values: TensorDict,
        merge_fn: Callable[[Any, Any], Any],
        merge_plan: dict[str, dict[str, Any]],
        finalize: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Merge or add values on each owner unit and notify the controller.

        Each unit reports the values it stored; this assembles one batch-level
        field_schema. ``finalize`` decides whether the fields become ready.
        """
        logger.debug(f"[{self.storage_manager_id}]: receive update_data request, updating {metadata.size} samples.")

        if metadata.size == 0:
            return {}
        if values.batch_size[0] != metadata.size:
            raise ValueError(
                f"Batch size of values ({values.batch_size[0]}) does not match metadata size ({metadata.size})"
            )
        field_names = list(values.keys())

        routing = self._group_by_hash(metadata.global_indexes)
        tasks = []
        for su_id, group in routing.items():
            storage_data = {f: self._select_by_positions(values[f], group.batch_positions) for f in field_names}
            unit_columns = {
                f: {**merge_plan[f], "held": [merge_plan[f]["held"][p] for p in group.batch_positions]}
                for f in field_names
            }
            tasks.append(
                self._update_to_single_storage_unit(
                    group.global_indexes,
                    storage_data,
                    merge_fn,
                    unit_columns,
                    target_storage_unit=su_id,
                )
            )

        try:
            described = await asyncio.gather(*tasks)
        except Exception as e:
            logger.error(
                f"[{self.storage_manager_id}]: update_data failed. "
                f"partition_id={metadata.partition_ids[0]}, "
                f"num_samples={metadata.size}, "
                f"num_storage_units={len(routing)}, "
                f"error={type(e).__name__}: {e}"
            )
            raise

        field_schema = _build_update_field_schema(
            metadata.global_indexes,
            [(group.batch_positions, fields) for group, fields in zip(routing.values(), described, strict=True)],
        )

        try:
            published = await self.notify_data_update(
                metadata.partition_ids[0],
                metadata.global_indexes,
                field_schema,
                ready=finalize,
            )
        except RuntimeError as e:
            raise RuntimeError(
                f"Storage update committed, but controller notification failed: {e}; do not retry this merge blindly"
            ) from e
        if not published:
            raise RuntimeError(
                "Storage update committed, but the controller did not accept its metadata; "
                "do not retry this merge blindly"
            )
        return field_schema

    def _describe_payload_request(self, target: str, header: RequestHeader, data: dict[str, Any] | None) -> str:
        direction = "from" if header.operation == Operation.GET else "to"
        return f"{direction} {target} at {self._describe_storage_unit(target)} {_request_context(header.params, data)}"

    async def _request_payload(
        self,
        target: str,
        operation: Operation,
        params: dict[str, Any],
        *,
        data: dict[str, Any] | None = None,
        destinations: dict[str, DirectTensorDestination] | None = None,
        max_attempts: int = 1,
    ) -> PayloadReply:
        """Send one payload request to ``target``, retrying transient transport errors up to ``max_attempts``."""
        op_name = operation.value.lower()
        header = RequestHeader(operation, params)
        # Floored at one: a nonpositive count would skip the request and report success, which for
        # put would publish metadata for data that was never sent.
        attempts_allowed = max(1, max_attempts)

        for attempt in range(1, attempts_allowed + 1):
            started = time.perf_counter()
            try:
                peer = self._payload_peers[target]
                if destinations is not None:
                    reply = await self.payload_transfer.request(peer, header, send=data, destinations=destinations)
                else:
                    reply = await self.payload_transfer.request(peer, header, send=data)
                break
            except StorageRejected as exc:
                endpoint = self._describe_storage_unit(target)
                error_type = StorageKeyNotFoundError if operation == Operation.GET and exc.missing_key else RuntimeError
                raise error_type(f"Failed to {op_name} data on storage unit {target} ({endpoint}): {exc}") from exc
            except TransferError as exc:
                endpoint = self._describe_storage_unit(target)
                request_context = _request_context(params, data)
                request_error: RuntimeError
                if isinstance(exc, TransferTimeout):
                    size = f"; serialized_mb={exc.wire_bytes / 2**20:.1f}" if operation != Operation.GET else ""
                    detail = str(exc) or f"no answer in {TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT}s"
                    request_error = StorageUnitTimeout(
                        f"{detail} during {op_name} at storage unit {target} ({endpoint}){size}"
                    )
                else:
                    request_error = RuntimeError(
                        f"Failed to {op_name} data on storage unit {target} ({endpoint}): {type(exc).__name__}: {exc}"
                    )

                if exc.transient and attempt < attempts_allowed:
                    logger.warning(
                        f"[{self.storage_manager_id}]: {op_name} retry {attempt + 1}/{attempts_allowed} "
                        f"on a new connection. {request_context} {request_error}"
                    )
                    continue
                if isinstance(exc, TransferTimeout):
                    logger.error(
                        f"[{self.storage_manager_id}]: {op_name} failed after {attempt} attempts. "
                        f"{request_context} {request_error} {await self._diagnose_storage_unit(target)}"
                    )
                elif exc.transient:
                    logger.error(
                        f"[{self.storage_manager_id}]: {op_name} failed after {attempt} attempts. "
                        f"{request_context} {request_error}"
                    )
                raise request_error from exc
            except Exception as exc:
                endpoint = self._describe_storage_unit(target)
                raise RuntimeError(
                    f"Failed to {op_name} data on storage unit {target} ({endpoint}): {type(exc).__name__}: {exc}"
                ) from exc

        log_heavy_operation(
            self.storage_manager_id,
            op_name,
            time.perf_counter() - started,
            reply.wire_bytes,
            self._describe_payload_request,
            target,
            header,
            data,
        )
        return reply

    async def _put_to_single_storage_unit(
        self,
        global_indexes: list[int],
        storage_data: dict[str, Any],
        target_storage_unit: str,
        data_parser: Callable[[Any], Any] | None = None,
    ):
        # Parser-backed puts are not replayed: the public API does not constrain parser side effects.
        await self._request_payload(
            target_storage_unit,
            Operation.PUT,
            {"global_indexes": global_indexes, "data_parser": data_parser},
            data=storage_data,
            max_attempts=1 if data_parser is not None else TQ_SIMPLE_STORAGE_MAX_ATTEMPTS,
        )

    async def _update_to_single_storage_unit(
        self,
        global_indexes: list[int],
        storage_data: dict[str, Any],
        merge_fn: Callable[[Any, Any], Any],
        merge_plan: dict[str, dict[str, Any]],
        target_storage_unit: str,
    ) -> dict[str, dict[str, Any]]:
        # A merge reads stored state, so _request_payload's default max_attempts=1 prevents double folding.
        reply = await self._request_payload(
            target_storage_unit,
            Operation.UPDATE,
            {"global_indexes": global_indexes, "merge_fn": merge_fn, "merge_plan": merge_plan},
            data=storage_data,
        )
        return reply.meta.get("stored_shapes", {})

    @staticmethod
    def _pack_field_values(values: list) -> torch.Tensor | NonTensorStack:
        """
        Pack a list of per-sample values into a batched container.

        For pure tensor lists (no None), this tries nested tensor
        (jagged layout first, then strided fallback), then falls back to
        ``NonTensorStack``. Scalar tensors are stacked densely.
        Mixed types, non-tensor values, or lists containing None placeholders
        are grouped into a ``NonTensorStack``.

        Args:
            values: List of per-sample values to pack. May contain None for
                unfilled batch positions.

        Returns:
            A ``torch.Tensor`` (nested or dense) when all values are tensors,
            otherwise a ``NonTensorStack``.

        Raises:
            ValueError: If *values* is empty.
        """
        if not values:
            raise ValueError("_pack_field_values received empty values list; caller should filter empty batches")
        if all(isinstance(v, torch.Tensor) for v in values):
            return _pack_tensor_values(values, logger)
        return NonTensorStack(*values)

    async def get_data(
        self,
        metadata: BatchMeta,
        data_parser: Callable[[Any, Any], Any] | None = None,
        parser_args: list | None = None,
    ) -> TensorDict:
        """
        Retrieve data from remote StorageUnit based on metadata.

        Routes to each SU using global_idx % num_su (hash routing). A linked field is read
        from its source row, once however many samples link to it, or with ``parser_args`` once
        per distinct plain parser_arg of those samples.

        Args:
            metadata: BatchMeta that contains metadata for data retrieval.
            data_parser: Optional ``data_parser(data, args)`` each SU applies to its part of the
                batch before replying. See ``transfer_queue.kv_batch_get``.
            parser_args: Optional per-sample arguments aligned with ``metadata.global_indexes``;
                each SU receives the slice for its samples as ``args``.

        Returns:
            TensorDict containing the retrieved data.
        """

        logger.debug(f"[{self.storage_manager_id}]: receive get_data request, getting {metadata.size} samples.")

        if metadata.size == 0:
            return TensorDict({}, batch_size=0)

        # Parsers see each row's fields together. Own rows keep each occurrence's argument;
        # links share a read only when the source, field set and parser argument match.
        rows_by_fields: dict[tuple[str, ...], list[_ReadMapping]] = defaultdict(list)
        linked_rows: dict[tuple, _ReadMapping] = {}
        for pos, (global_index, links) in enumerate(zip(metadata.global_indexes, metadata._links, strict=True)):
            parser_arg = None if parser_args is None else parser_args[pos]
            own = tuple(f for f in metadata.field_names if f not in links)
            if own:
                rows_by_fields[own].append(_ReadMapping(global_index, parser_arg, [pos]))
            fields_by_source: dict[int, list[str]] = defaultdict(list)
            for field in metadata.field_names:
                if field in links:
                    fields_by_source[links[field]].append(field)
            for source, source_fields in fields_by_source.items():
                fields = tuple(source_fields)
                linked = (source, fields, _parser_arg_identity(parser_arg, pos))
                if linked not in linked_rows:
                    linked_rows[linked] = _ReadMapping(source, parser_arg, [])
                    rows_by_fields[fields].append(linked_rows[linked])
                linked_rows[linked].output_positions.append(pos)

        use_direct_get = data_parser is None and bool(
            getattr(getattr(self, "payload_transfer", None), "supports_direct_get", False)
        )
        routed_requests: list[_RoutedGetRequest] = [
            _RoutedGetRequest(su_id, group.global_indexes, fields, [rows[p] for p in group.batch_positions])
            for fields, rows in rows_by_fields.items()
            for su_id, group in self._group_by_hash([row.global_index for row in rows]).items()
        ]
        columns = _preallocate_get_fields(metadata, routed_requests) if use_direct_get else {}
        tasks = [
            self._get_from_single_storage_unit(
                req.global_indexes,
                list(req.fields),
                target_storage_unit=req.su_id,
                data_parser=data_parser,
                parser_args=None if parser_args is None else [row.parser_arg for row in req.rows],
                destinations=req.destinations(columns) if columns else None,
            )
            for req in routed_requests
        ]
        try:
            results = await asyncio.gather(*tasks)
        except Exception as e:
            # The offending unit is named in the error itself; the full routing list can run to
            # hundreds of ids, which buries it.
            log = logger.debug if isinstance(e, StorageKeyNotFoundError) else logger.error
            log(
                f"[{self.storage_manager_id}]: get_data failed. "
                f"partition_id={metadata.partition_ids[0]}, "
                f"num_samples={metadata.size}, "
                f"num_requests={len(routed_requests)}, "
                f"error={type(e).__name__}: {e}"
            )
            raise

        # _get_from_single_storage_unit already verified every requested field is in exactly one of
        # reply.direct_fields or reply.payload, so any appearance in reply.payload means at least
        # one SU fell back and we must repack that field (combining successful direct rows + slabs).
        direct_fields = set(columns)
        if columns:
            for reply in results:
                if reply.payload:
                    direct_fields.difference_update(reply.payload)

        fallback: dict[str, list[Any]] = {
            field: [None] * metadata.size for field in metadata.field_names if field not in direct_fields
        }
        if fallback:
            for req, reply in zip(routed_requests, results, strict=True):
                for field in req.fields:
                    if field not in fallback:
                        continue
                    if field in reply.direct_fields:
                        values = (columns[field].row(row.output_positions[0]) for row in req.rows)
                    else:
                        assert reply.payload is not None
                        values = reply.payload.pop(field)
                    for row, value in zip(req.rows, values, strict=True):
                        for pos in row.output_positions:
                            fallback[field][pos] = value
        packed = {field: columns[field].finish() for field in direct_fields}
        # Free reply containers and abandoned preallocated columns before repacking fallback fields.
        del results, columns

        tensor_data = {
            field: packed[field] if field in packed else self._pack_field_values(fallback.pop(field))
            for field in metadata.field_names
        }
        return TensorDict(tensor_data, batch_size=len(metadata))

    async def _get_from_single_storage_unit(
        self,
        global_indexes: list[int],
        fields: list[str],
        target_storage_unit: str,
        data_parser: Callable[[Any, Any], Any] | None = None,
        parser_args: list | None = None,
        destinations: dict[str, DirectTensorDestination] | None = None,
    ) -> PayloadReply:
        """Get data from a single SU by global index keys."""
        # Parser-backed gets are not replayed, matching put: the public API does not constrain parser side effects.
        reply = await self._request_payload(
            target_storage_unit,
            Operation.GET,
            {
                "global_indexes": global_indexes,
                "fields": fields,
                "data_parser": data_parser,
                "parser_args": parser_args,
            },
            destinations=destinations,
            max_attempts=1 if data_parser is not None else TQ_SIMPLE_STORAGE_MAX_ATTEMPTS,
        )
        if destinations or reply.direct_fields:
            direct = reply.direct_fields
            ordinary = (reply.payload or {}).keys()
            if (
                not direct.issubset(destinations or ())
                or not direct.isdisjoint(ordinary)
                or direct | ordinary != set(fields)
            ):
                raise ValueError(f"Inconsistent direct GET reply from {target_storage_unit} for {fields}")
        return reply

    async def clear_data(self, metadata: BatchMeta, fields: list[str] | None = None) -> None:
        """Clear data in remote StorageUnit.

        Routes to each SU using global_idx % num_su (hash routing).

        Args:
            metadata: BatchMeta that contains metadata for data clearing.
            fields: If given, delete only these fields and keep the samples.
        """

        logger.debug(f"[{self.storage_manager_id}]: receive clear_data request, clearing {metadata.size} samples.")

        if metadata.size == 0:
            return

        routing = self._group_by_hash(metadata.global_indexes)

        tasks = [
            self._clear_single_storage_unit(group.global_indexes, fields=fields, target_storage_unit=su_id)
            for su_id, group in routing.items()
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Logged rather than raised: the caller no longer wants this data, and failing its cleanup
        # would stop the job. The unit keeps the payloads until their indexes are reused and cleared.
        for (su_id, group), result in zip(routing.items(), results, strict=True):
            if isinstance(result, Exception):
                logger.error(
                    f"[{self.storage_manager_id}]: Failed to clear {len(group.global_indexes)} samples "
                    f"(fields={fields or 'all'}) on storage unit {su_id}; they stay in its memory: "
                    f"{type(result).__name__}: {result}"
                )

    async def _storage_request(
        self,
        socket: zmq.Socket,
        target: str,
        operation: ZMQRequestType,
        body: dict[str, Any],
        *,
        copy: bool = False,
    ) -> ZMQMessage:
        """Exchange one administrative request using its caller's socket lease."""
        request = ZMQMessage.create(
            request_type=operation,
            sender_id=self.storage_manager_id,
            receiver_id=target,
            body=body,
        )
        await socket.send_multipart(request.serialize(), copy=copy)
        return ZMQMessage.deserialize(await socket.recv_multipart(copy=False))

    async def _clear_single_storage_unit(self, global_indexes, fields=None, target_storage_unit=None):
        async with self.storage_rpc_pool.alease(self.storage_unit_infos[target_storage_unit]) as socket:
            response_msg = await self._storage_request(
                socket,
                target_storage_unit,
                ZMQRequestType.CLEAR_DATA,
                {"global_indexes": global_indexes, "fields": fields},
                copy=True,
            )

            if response_msg.request_type != ZMQRequestType.CLEAR_DATA_RESPONSE:
                raise RuntimeError(
                    f"Failed to clear storage {target_storage_unit}: "
                    f"{response_msg.body.get('message', 'Unknown error')}"
                )

    def get_zmq_server_info(self) -> dict[str, ZMQServerInfo]:
        """Get ZMQ server information for all storage units.

        Returns:
            Dictionary mapping storage unit IDs to their ZMQServerInfo.
        """
        return self.storage_unit_infos

    async def _save_single_storage_unit(self, path: str, target_storage_unit: str):
        async with self.storage_rpc_pool.alease(self.storage_unit_infos[target_storage_unit]) as socket:
            try:
                response_msg = await self._storage_request(
                    socket, target_storage_unit, ZMQRequestType.SAVE_STORAGE_CHECKPOINT, {"path": path}
                )
                if (
                    response_msg.request_type != ZMQRequestType.SAVE_STORAGE_CHECKPOINT_RESPONSE
                    or not response_msg.body.get("success")
                ):
                    raise RuntimeError(
                        f"Storage unit {target_storage_unit} failed to save checkpoint to {path}: "
                        f"{response_msg.body.get('message', 'unknown error')}"
                    )
            except Exception as e:
                raise RuntimeError(
                    f"[{self.storage_manager_id}]: Error dumping storage unit {target_storage_unit}: {str(e)}"
                ) from e

    async def _load_single_storage_unit(self, path: str, target_storage_unit: str):
        async with self.storage_rpc_pool.alease(self.storage_unit_infos[target_storage_unit]) as socket:
            try:
                response_msg = await self._storage_request(
                    socket, target_storage_unit, ZMQRequestType.LOAD_STORAGE_CHECKPOINT, {"path": path}
                )
                if (
                    response_msg.request_type != ZMQRequestType.LOAD_STORAGE_CHECKPOINT_RESPONSE
                    or not response_msg.body.get("success")
                ):
                    raise RuntimeError(
                        f"Storage unit {target_storage_unit} failed to load checkpoint from {path}: "
                        f"{response_msg.body.get('message', 'unknown error')}"
                    )
            except Exception as e:
                raise RuntimeError(
                    f"[{self.storage_manager_id}]: Error restoring for storage unit {target_storage_unit}: {str(e)}"
                ) from e

    async def _dump_single_shard(
        self,
        path: str,
        target_storage_unit: str,
        fields_by_index: dict[int, list[str]],
    ) -> dict[str, Any]:
        """Ask one storage unit to write the rows it owns into a shard file."""
        async with self.storage_dump_pool.alease(self.storage_unit_infos[target_storage_unit]) as socket:
            try:
                response_msg = await self._storage_request(
                    socket,
                    target_storage_unit,
                    ZMQRequestType.DUMP_ROWS,
                    {"path": path, "fields_by_index": fields_by_index},
                )
                if response_msg.request_type != ZMQRequestType.DUMP_ROWS_RESPONSE or not response_msg.body.get(
                    "success"
                ):
                    raise RuntimeError(
                        f"Storage unit {target_storage_unit} failed to dump rows to {path}: "
                        f"{response_msg.body.get('message', 'unknown error')}"
                    )
                missing_rows = response_msg.body["missing_rows"]
                if missing_rows:
                    # The controller reported these rows as produced, so a unit that has no
                    # data for them means the two disagree. Never write a half table.
                    raise RuntimeError(
                        f"Storage unit {target_storage_unit} holds no data for requested rows: {missing_rows[:20]}"
                    )
                return response_msg.body
            except Exception as e:
                raise RuntimeError(
                    f"[{self.storage_manager_id}]: Error dumping shard from storage unit "
                    f"{target_storage_unit}: {str(e)}"
                ) from e

    async def dump_rows_by_index(
        self,
        shard_dir: str,
        fields_by_index: dict[int, list[str]],
    ) -> dict[str, Any]:
        """Dump the given rows into one shard per storage unit, in parallel.

        Each unit pickles its own rows in its own process, so the payload never passes
        through the caller. A unit that owns none of the rows is skipped rather than
        writing an empty shard.

        Args:
            shard_dir: Directory to write shard files into.
            fields_by_index: Global index of each row to dump -> its produced fields.

        Returns:
            ``{"shards", "row_schema"}``: one ``{"file", "storage_unit_id", "rows",
            "row_offsets"}`` entry per written shard, and each dumped row's
            ``{field: (dtype, shape) or None}`` as the owner unit holds it.

        Raises:
            RuntimeError: A unit holds no data for a row it was asked to dump.
        """
        shard_dir_path = Path(shard_dir)
        shard_dir_path.mkdir(parents=True, exist_ok=True)

        routing = self._group_by_hash(sorted(fields_by_index))
        targets = [(su_id, group.global_indexes) for su_id, group in routing.items()]
        paths = [str(shard_dir_path / f"shard_{pos}_{su_id}.pkl") for pos, (su_id, _) in enumerate(targets)]

        results = await asyncio.gather(
            *(
                self._dump_single_shard(
                    path,
                    target_storage_unit=su_id,
                    fields_by_index={index: fields_by_index[index] for index in indexes},
                )
                for path, (su_id, indexes) in zip(paths, targets, strict=True)
            ),
            return_exceptions=True,
        )
        shards = []
        row_schema = {}
        total_rows = 0
        for path, (su_id, _), result in zip(paths, targets, results, strict=True):
            if isinstance(result, BaseException):
                raise result
            offsets = result["row_offsets"]
            total_rows += len(offsets)
            row_schema.update(result["row_schema"])
            shards.append(
                {
                    "file": Path(path).name,
                    "storage_unit_id": su_id,
                    "rows": len(offsets),
                    "row_offsets": offsets,
                }
            )

        logger.info(
            f"[{self.storage_manager_id}]: dumped {total_rows} rows across {len(targets)} shards to {shard_dir_path}"
        )
        return {"shards": shards, "row_schema": row_schema}

    async def load_rows_by_index(self, partition_id: str, shards: list[dict[str, Any]]) -> int:
        """Have current owner units read assigned byte ranges concurrently, then publish metadata.

        Metadata is published only after every unit succeeded, so writes to new keys stay
        invisible after a failure, while fields existing keys already produced are
        overwritten in place. Retrying rewrites the same target indexes.

        Returns:
            Payload bytes read by the units.
        """
        assignments = defaultdict(list)
        for shard in shards:
            rows = shard["records"]
            for unit_id, group in self._group_by_hash([row["target_index"] for row in rows]).items():
                assignments[unit_id].append(
                    {
                        **shard,
                        "records": [rows[pos] for pos in group.batch_positions],
                    }
                )
        results = await asyncio.gather(
            *(self._load_selected_rows(shards, target_storage_unit=unit_id) for unit_id, shards in assignments.items()),
            return_exceptions=True,
        )
        loaded = []
        for result in results:
            if isinstance(result, BaseException):
                raise result
            loaded.append(result)
        # One update per (shard, unit, batch, field set): sequential round trips would
        # dominate a wide cross-topology load. The notify pool bounds the concurrency.
        await asyncio.gather(
            *(
                self.notify_data_update(
                    partition_id, update["global_indexes"], update["field_schema"], ready=update["ready"]
                )
                for result in loaded
                for update in result["updates"]
            )
        )
        bytes_read = sum(result["bytes_read"] for result in loaded)
        logger.info(
            "[%s]: loaded %s bytes across %s units",
            self.storage_manager_id,
            bytes_read,
            len(assignments),
        )
        return bytes_read

    async def _load_selected_rows(
        self,
        shards: list[dict[str, Any]],
        target_storage_unit: str,
    ) -> dict[str, Any]:
        async with self.storage_dump_pool.alease(self.storage_unit_infos[target_storage_unit]) as socket:
            response = await self._storage_request(
                socket, target_storage_unit, ZMQRequestType.LOAD_ROWS, {"shards": shards}
            )
            if response.request_type != ZMQRequestType.LOAD_ROWS_RESPONSE or not response.body.get("success"):
                raise RuntimeError(
                    f"Storage unit {target_storage_unit} failed to load rows: {response.body.get('message')}"
                )
            return response.body

    async def save_checkpoint(self, checkpoint_dir: str) -> None:
        """Dump all storage units to the storage_units/ subdirectory of checkpoint_dir.

        Writes a storage_units/su_info.json manifest for load_checkpoint to use.
        Validates current SU count matches the manifest on load.
        """
        import json

        su_dir = Path(checkpoint_dir) / _SU_SUBDIR
        su_dir.mkdir(parents=True, exist_ok=True)

        su_ids = list(self.storage_unit_infos.keys())
        paths = [str(su_dir / f"su_{pos}_{su_id}.pkl") for pos, su_id in enumerate(su_ids)]
        tasks = [
            self._save_single_storage_unit(path, target_storage_unit=su_id)
            for su_id, path in zip(su_ids, paths, strict=False)
        ]
        await asyncio.gather(*tasks)

        su_info_list = [{"position": pos, "storage_unit_id": su_id} for pos, su_id in enumerate(su_ids)]
        with open(su_dir / _SU_INFO_FILE, "w") as f:
            json.dump(su_info_list, f)

        logger.info(f"[{self.storage_manager_id}]: saved {len(su_ids)} storage units to {su_dir}")

    async def load_checkpoint(self, checkpoint_dir: str) -> None:
        """Restore all storage units from the storage_units/ subdirectory of checkpoint_dir."""
        import json

        su_dir = Path(checkpoint_dir) / _SU_SUBDIR
        su_info_path = su_dir / _SU_INFO_FILE
        if not su_info_path.exists():
            raise FileNotFoundError(f"Storage unit manifest not found: {su_info_path}")

        with open(su_info_path) as f:
            su_info_list = json.load(f)

        su_ids = list(self.storage_unit_infos.keys())
        if len(su_ids) != len(su_info_list):
            raise ValueError(
                f"Storage unit count mismatch: checkpoint has {len(su_info_list)}, current system has {len(su_ids)}."
            )

        entries = sorted(su_info_list, key=lambda e: e["position"])
        tasks = [
            self._load_single_storage_unit(
                str(su_dir / f"su_{entry['position']}_{entry['storage_unit_id']}.pkl"),
                target_storage_unit=su_ids[entry["position"]],
            )
            for entry in entries
        ]
        await asyncio.gather(*tasks)

        logger.info(f"[{self.storage_manager_id}]: restored {len(su_ids)} storage units from {su_dir}")

    def close(self) -> None:
        """Shut down the payload adapter and release socket pools before their shared context."""
        try:
            transfer = getattr(self, "payload_transfer", None)
            if transfer is not None:
                transfer.shutdown()
        finally:
            for name in ("storage_rpc_pool", "storage_probe_pool", "storage_dump_pool"):
                pool = getattr(self, name, None)
                if pool is not None:
                    pool.close()
            super().close()
