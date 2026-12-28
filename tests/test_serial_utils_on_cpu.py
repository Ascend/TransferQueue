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


import dataclasses
import enum
from unittest.mock import patch

import numpy as np
import pytest
import torch
import zmq
from msgspec import msgpack
from tensordict import LazyStackedTensorDict, NonTensorData, NonTensorStack, TensorDict

from transfer_queue.metadata import BatchMeta
from transfer_queue.utils.serial_utils import (
    _PICKLE_FALLBACK_SENTINEL,
    CUSTOM_TYPE_BATCH_META,
    CUSTOM_TYPE_TENSOR_LIST,
    MsgpackDecoder,
    MsgpackEncoder,
    PackedCallable,
    PackedTensorList,
    _is_pickle_fallback,
    decode,
    decode_bytes,
    decode_field_schema,
    encode,
    encode_bytes,
    encode_field_schema,
    merge_adjacent_cpu_tensors,
    split_tensor_list,
    validate_metadata_dicts,
)
from transfer_queue.utils.tensor_utils import JaggedColumn
from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQMessageDecodeError, ZMQRequestType


def test_packed_callable_keeps_wire_format_and_survives_whole_message_pickle():
    def merge(old, new):
        return old + new

    packed = PackedCallable(merge)
    assert packed(2, 3) == 5
    params = encode_bytes({"merge_fn": packed})
    assert params == encode_bytes({"merge_fn": merge})
    assert decode_bytes(params)["merge_fn"](2, 3) == 5

    frames = encode({"merge_fn": packed, "large": 2**70})
    assert _is_pickle_fallback(frames[0])
    assert decode(frames)["merge_fn"](2, 3) == 5


def test_packed_callable_preserves_pickle_fallback_when_cloudpickle_fails():
    with patch("cloudpickle.dumps", side_effect=TypeError("unsupported callable")):
        assert decode(encode(PackedCallable(max)))(2, 3) == 3


def test_tensor_list_extension_keeps_row_shapes_and_copies_readonly_input_once():
    flat = torch.arange(5, dtype=torch.bfloat16)
    shapes = [(), (0, 3), (2, 2)]
    header, buffer = encode(PackedTensorList(flat, shapes))
    ext = msgpack.decode(header)
    assert ext.code == CUSTOM_TYPE_TENSOR_LIST == 7
    assert msgpack.decode(ext.data) == [["bfloat16", [[], [0, 3], [2, 2]], 1]]
    immutable = bytes(buffer)
    result = decode([header, immutable])
    assert isinstance(result, list)
    torch.testing.assert_close(result, [flat[0], flat[:0].view(0, 3), flat[1:].view(2, 2)])
    assert result[0].untyped_storage() is result[2].untyped_storage()
    result[0].fill_(42)
    assert immutable == bytes(buffer)
    assert result[2][0, 0].item() == 1


def test_large_tensor_list_splits_on_row_boundaries_without_copying(monkeypatch):
    monkeypatch.setattr(PackedTensorList, "FRAME_BYTES", 8)
    flat = torch.arange(20, dtype=torch.int16)[2:17]
    shapes = [(2,), (0,), (1, 2), (6,), (), (2, 2)]
    frames = encode(PackedTensorList(flat, shapes))
    assert [frame.nbytes for frame in frames[1:]] == [8, 12, 2, 8]
    rows = decode(frames)
    offset = 0
    for row, shape in zip(rows, shapes, strict=True):
        assert row.shape == shape
        if row.numel():
            assert row.data_ptr() == flat[offset].data_ptr()
        offset += row.numel()
    assert offset == flat.numel()
    with pytest.raises(ValueError, match="frame index"):
        decode(frames[:-1])

    # Trailing empty rows stay attached to an oversized row instead of creating an empty frame.
    oversized_with_empty = encode(PackedTensorList(flat[:6], [(6,), (0, 3)]))
    assert [frame.nbytes for frame in oversized_with_empty[1:]] == [12]
    decoded = decode(oversized_with_empty)
    assert [row.shape for row in decoded] == [(6,), (0, 3)]
    torch.testing.assert_close(decoded[0], flat[:6])


def test_tensor_list_pickle_fallback_returns_only_selected_rows():
    flat = torch.arange(1000)[10:15]
    frames = encode({"rows": PackedTensorList(flat, [(2,), (3,)]), "large": 2**70})
    assert _is_pickle_fallback(frames[0])
    result = decode(frames)
    assert result["large"] == 2**70
    assert isinstance(result["rows"], list)
    torch.testing.assert_close(result["rows"], [flat[:2], flat[2:]])
    assert result["rows"][0].untyped_storage().nbytes() == flat.nbytes


@pytest.mark.parametrize(
    "meta, reason",
    [
        (["int32", [[1]], 0], "frame index"),
        (["int32", [[1]], 2], "frame index"),
        (["int32", [[-1]], 1], "shapes"),
        (["int32", [], 1], "shapes"),
        (["int32", [[0], []], 1], "expected 4"),
        (["int32", [[1], [2]], 1], "expected 12"),
        (["bad_dtype", [[], []], 1], "Invalid Torch dtype"),
    ],
)
def test_tensor_list_rejects_invalid_metadata(meta, reason):
    header = msgpack.encode(msgpack.Ext(CUSTOM_TYPE_TENSOR_LIST, msgpack.encode([meta])))
    with pytest.raises(ZMQMessageDecodeError, match=reason):
        ZMQMessage.deserialize([header, b"12345678"])


def test_tensor_list_accepts_prefixed_torch_dtype_consistently():
    header = msgpack.encode(msgpack.Ext(CUSTOM_TYPE_TENSOR_LIST, msgpack.encode([["torch.int32", [[2]], 1]])))
    expected = torch.tensor([7, 9], dtype=torch.int32)
    decoded = decode([header, bytes(expected.view(torch.uint8).numpy())])
    assert len(decoded) == 1
    torch.testing.assert_close(decoded[0], expected)


def test_merge_adjacent_cpu_tensors_and_split_tensor_list():
    """merge_adjacent_cpu_tensors merges adjacent same-storage views and avoids distinct overlapping storages."""
    from transfer_queue.storage.payload_transfer.codec import prepare_payload_plan

    slab_a = torch.arange(20, dtype=torch.int32)
    slab_b = torch.arange(100, 120, dtype=torch.int32)
    noncontig = torch.arange(6, dtype=torch.int32).view(2, 3).t()
    rows = [
        torch.empty(0, 2, dtype=torch.int32),
        slab_a[2:5],
        torch.empty(0, 3, dtype=torch.int32),
        slab_a[5:7].view(1, 2),
        noncontig,
        slab_b[1:4],
        slab_b[4:8].view(2, 2),
        torch.empty(0, dtype=torch.int32),
    ]
    runs = list(merge_adjacent_cpu_tensors(rows))
    assert len(runs) == 3
    assert runs[0].data_ptr() == slab_a[2].data_ptr()
    assert runs[2].data_ptr() == slab_b[1].data_ptr()
    torch.testing.assert_close(runs[0], slab_a[2:7])
    torch.testing.assert_close(runs[1], noncontig.contiguous().view(-1))
    torch.testing.assert_close(runs[2], slab_b[1:8])

    assert list(merge_adjacent_cpu_tensors([torch.empty(0, 1), torch.empty(0, 4)])) == []
    assert split_tensor_list(torch.empty(0), []) == []

    # Distinct UntypedStorage wrappers over the same base pointer with different capacities must not merge.
    arr = np.arange(1024, dtype=np.float32)
    short_view = torch.from_numpy(arr[:256])
    wide_view = torch.from_numpy(arr)[256:512]
    assert short_view.untyped_storage().data_ptr() == wide_view.untyped_storage().data_ptr()
    assert short_view.untyped_storage() is not wide_view.untyped_storage()
    distinct_runs = list(merge_adjacent_cpu_tensors([short_view, wide_view]))
    assert len(distinct_runs) == 2
    torch.testing.assert_close(distinct_runs[0], short_view)
    torch.testing.assert_close(distinct_runs[1], wide_view)

    plan = prepare_payload_plan({"x": [short_view, wide_view]})
    try:
        assert plan.total_bytes == short_view.nbytes + wide_view.nbytes
    finally:
        plan.close()


def test_non_tensor_stack_and_non_tensor_data_roundtrip():
    """NonTensorStack, LazyStackedTensorDict, and NonTensorData in TensorDict round-trip losslessly."""
    bare = NonTensorStack("alpha", "beta", "gamma")
    decoded_bare = decode(encode(bare))
    assert isinstance(decoded_bare, NonTensorStack)
    assert decoded_bare.batch_size == bare.batch_size
    assert decoded_bare.tolist() == ["alpha", "beta", "gamma"]

    mixed = NonTensorStack(torch.tensor([1, 2]), None)
    decoded_mixed = decode(encode(mixed))
    assert isinstance(decoded_mixed, NonTensorStack)
    mixed_items = decoded_mixed.tolist()
    assert torch.equal(mixed_items[0], torch.tensor([1, 2]))
    assert mixed_items[1] is None

    # Heterogeneous LazyStackedTensorDict (whose .items() raises on stacking) must round-trip via pickle.
    lazy = LazyStackedTensorDict.maybe_dense_stack(
        [
            TensorDict({"x": torch.tensor([1, 2])}, batch_size=[]),
            TensorDict({"x": torch.tensor([3, 4, 5])}, batch_size=[]),
        ]
    )
    decoded_lazy = decode(encode(lazy))
    assert isinstance(decoded_lazy, LazyStackedTensorDict)
    assert torch.equal(decoded_lazy[0]["x"], torch.tensor([1, 2]))
    assert torch.equal(decoded_lazy[1]["x"], torch.tensor([3, 4, 5]))

    # Contiguous singleton with non-unit stride (is_contiguous() == True, stride(-1) != 1) must encode cleanly.
    singleton = torch.arange(10, dtype=torch.float32)[5:7:2]
    assert singleton.is_contiguous() and singleton.stride() == (2,)
    decoded_singleton = decode(encode(singleton))
    assert torch.equal(decoded_singleton, singleton)
    nested_with_singleton = torch.nested.as_nested_tensor([singleton, torch.arange(3, dtype=torch.float32)])
    decoded_nested = decode(encode(nested_with_singleton))
    assert torch.equal(decoded_nested.unbind()[0], singleton)

    td = TensorDict(
        {
            "tensor": torch.arange(6, dtype=torch.float32).view(2, 3),
            "texts": NonTensorStack("p0", "p1"),
            "label": "constant_tag",
            "nested": TensorDict({"tags": NonTensorStack(["a"], ["b", "c"])}, batch_size=2),
        },
        batch_size=2,
    )
    frames = encode(td)
    assert len(frames) == 2  # Tensor field still uses zero-copy aux buffer
    decoded_td = decode(frames)
    assert isinstance(decoded_td, TensorDict)
    assert decoded_td.batch_size == td.batch_size
    assert torch.equal(decoded_td["tensor"], td["tensor"])
    assert isinstance(decoded_td.get("texts"), NonTensorStack)
    assert decoded_td.get("texts").tolist() == ["p0", "p1"]
    assert isinstance(decoded_td.get("label"), NonTensorData)
    assert decoded_td["label"] == "constant_tag"
    assert decoded_td["nested"].get("tags").tolist() == [["a"], ["b", "c"]]


def test_batch_meta_round_trips_through_native_msgpack():
    """A standard MessagePack decoder can read a populated BatchMeta payload."""
    tags = [{"source": ["rollout", 5, 0.5, False, None], "empty": []}, {}]
    backend_meta = [{"scalar": None, "nested": {"n_chunks": 2}}, {"scalar": "strategy"}]
    metadata = BatchMeta(
        global_indexes=[np.int64(101), 7],
        partition_ids=["train", "train"],
        field_schema={
            "scalar": {"dtype": torch.bfloat16, "shape": ()},
            "nested": {"dtype": torch.int64, "is_nested": True, "per_sample_shapes": [(3,), None]},
        },
        production_status=np.array([1, 0], dtype=np.int8),
        custom_meta=tags,
        _custom_backend_meta=backend_meta,
        _links=[{"scalar": 1}, {}],
        extra_info={"large_int": 2**70},
    )
    assert all(type(index) is int for index in metadata.global_indexes)
    frames = encode({"payload": [metadata]})
    (frame,) = frames
    extension = msgpack.decode(frame)["payload"][0]
    assert isinstance(extension, msgpack.Ext)
    assert extension.code == CUSTOM_TYPE_BATCH_META
    wire = msgpack.decode(extension.data)
    assert wire["global_indexes"] == [101, 7]
    assert wire["custom_meta"] == tags
    assert wire["custom_backend_meta"] == backend_meta
    assert "extra_info" not in wire
    assert wire["production_status"] == b"\x01\x00"
    assert wire["field_schema"]["scalar"] == {"dtype": "bfloat16", "shape": []}
    assert wire["field_schema"]["nested"]["per_sample_shapes"] == [[3], None]

    restored = decode(frames)["payload"][0]
    assert isinstance(restored, BatchMeta)
    assert restored.global_indexes == [101, 7]
    assert restored.partition_ids == ["train", "train"]
    assert restored.get_dtypes("scalar") == [torch.bfloat16, torch.bfloat16]
    assert restored.get_shapes("scalar") == [(), ()]
    assert restored.get_shapes("nested") == [(3,), None]
    assert restored.custom_meta == tags
    assert restored._custom_backend_meta == backend_meta
    assert restored._links == metadata._links
    assert restored.extra_info == {}
    assert metadata.extra_info == {"large_int": 2**70}
    assert restored.production_status.dtype == np.int8
    assert restored.production_status.tolist() == [1, 0]
    assert restored.production_status.flags.writeable


@pytest.mark.parametrize("extra", [{}, {"labels": ["a", "b"]}])
def test_batch_meta_preserves_controller_shapes_and_extra_fields(extra):
    schema = {
        "scalar": {"dtype": torch.int64, "shape": (), "is_nested": False, "is_non_tensor": False},
        "tokens": {
            "dtype": torch.float32,
            "shape": None,
            "is_nested": True,
            "is_non_tensor": False,
            "per_sample_shapes": [(8, 2), None, (0, 2)],
            **extra,
        },
    }
    metadata = BatchMeta([7, 4, 9], ["train"] * 3, field_schema=schema)
    restored = decode(encode(metadata))
    assert restored.field_schema == schema
    assert restored.select_samples([2, 0]).get_shapes("tokens") == [(0, 2), (8, 2)]


@pytest.mark.parametrize("dtype", [torch.int64, "int64", "torch.int64", "torch.long", None])
def test_field_dtype_uses_canonical_wire_name(dtype):
    fields = {"ids": {"dtype": dtype}}
    wire = encode_field_schema(fields)
    restored = decode_field_schema(wire)
    assert wire["ids"]["dtype"] == (None if dtype is None else "int64")
    assert restored["ids"]["dtype"] is (None if dtype is None else torch.int64)
    assert fields["ids"]["dtype"] is dtype
    assert wire["ids"] is not fields["ids"]
    assert restored["ids"] is not wire["ids"]


def test_validate_metadata_dicts_enforces_lossless_native_msgpack():
    @dataclasses.dataclass
    class SampleTag:
        step: int = 1

    class Rank(enum.IntEnum):
        ZERO = 0

    shared = ["a", 1]
    valid = {
        "none": None,
        "bool": True,
        "ints": [-(2**63), 2**64 - 1],
        "float": 1.5,
        "bytes": b"ok",
        "shared_a": shared,
        "shared_b": shared,
        "nested": {"k": "v"},
    }
    validate_metadata_dicts([{}, valid], "tags")

    with pytest.raises(ValueError, match="tags entries must be dicts, got list"):
        validate_metadata_dicts([["not", "dict"]], "tags")
    with pytest.raises(ValueError, match="tags dict keys must be str for native MessagePack, got int"):
        validate_metadata_dicts([{1: "a"}], "tags")
    with pytest.raises(ValueError, match="tags dict keys must be str for native MessagePack, got int"):
        validate_metadata_dicts([{"nested": {1: "a"}}], "tags")
    with pytest.raises(ValueError, match="reserved marker '__tq_tensordict__'"):
        validate_metadata_dicts([{"nested": {"__tq_tensordict__": True}}], "tags")

    for bad in ({1, 2}, frozenset([1]), (1, 2), bytearray(b"a"), SampleTag(), Rank.ZERO, torch.ones(1), np.int64(1)):
        with pytest.raises(ValueError, match="tags values must be native MessagePack types"):
            validate_metadata_dicts([{"bad": bad}], "tags")

    for out_of_range in (-(2**63) - 1, 2**64):
        with pytest.raises(ValueError, match="64-bit native MessagePack range"):
            validate_metadata_dicts([{"bad": out_of_range}], "tags")

    cycle: list = []
    cycle.append(cycle)
    with pytest.raises(ValueError, match="circular references"):
        validate_metadata_dicts([{"cycle": cycle}], "tags")

    with pytest.raises(ValueError, match="native MessagePack"):
        validate_metadata_dicts([{"surrogate": "\ud800"}], "tags")


def test_batch_meta_encoding_rejects_unknown_dtype():
    metadata = BatchMeta([7], ["train"], {"ids": {"dtype": "unknown_dtype"}})
    with pytest.raises(RuntimeError, match="Invalid Torch dtype"):
        encode(metadata)


@pytest.mark.parametrize("value", [torch.ones(1), np.int64(1), 2**70], ids=["tensor", "numpy-int", "large-int"])
def test_batch_meta_encoding_rejects_non_msgpack_metadata(value):
    metadata = BatchMeta([7], ["train"], custom_meta=[{"value": value}])
    with pytest.raises(RuntimeError, match="Failed to encode BatchMeta as native MessagePack"):
        encode(metadata)


@pytest.mark.parametrize("field", ["sender_id", "receiver_id", "request_id", "timestamp"])
def test_zmq_decode_error_reports_missing_field_and_frame_count(field):
    message = ZMQMessage.create(ZMQRequestType.GET_META_RESPONSE, "controller", {"metadata": None})
    (frame,) = message.serialize()
    envelope = msgpack.decode(frame)
    del envelope[field]
    received = zmq.Frame(msgpack.encode(envelope))

    with pytest.raises(ZMQMessageDecodeError, match=rf"KeyError: '{field}'.*num_frames=1"):
        ZMQMessage.deserialize([received])


def test_empty_and_missing_batch_meta_are_distinct_on_wire():
    """An empty fetch and a missing partition carry distinct metadata."""
    empty = ZMQMessage.create(ZMQRequestType.GET_META_RESPONSE, "controller", {"metadata": BatchMeta.empty()})
    (frame,) = empty.serialize()
    extension = msgpack.decode(frame)["body"]["metadata"]
    assert isinstance(extension, msgpack.Ext)
    assert extension.code == CUSTOM_TYPE_BATCH_META
    assert msgpack.decode(extension.data) == {
        "global_indexes": [],
        "partition_ids": [],
        "field_schema": {},
        "production_status": b"",
    }
    restored = ZMQMessage.deserialize([frame]).body["metadata"]
    assert isinstance(restored, BatchMeta)
    assert restored.size == 0
    assert not restored.is_ready

    missing = ZMQMessage.create(ZMQRequestType.GET_PARTITION_META_RESPONSE, "controller", {"metadata": None})
    assert ZMQMessage.deserialize(missing.serialize()).body["metadata"] is None


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ],
)
def test_tensor_serialization(dtype):
    encoder = MsgpackEncoder()
    decoder = MsgpackDecoder()

    tensor = torch.randn(100, 10, dtype=dtype)
    serialized = encoder.encode(tensor)
    deserialized = decoder.decode(serialized)
    assert torch.allclose(tensor, deserialized)
    assert deserialized.shape == tensor.shape
    assert isinstance(deserialized.shape, torch.Size)


def test_zmq_msg_serialization():
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    # construct complex msg body with nested tensor, jagged tensor, normal tensor, numpy array
    msg = ZMQMessage(
        request_type=ZMQRequestType.PUT_DATA,
        sender_id="test_sender",
        receiver_id="test_receiver",
        request_id="test_request",
        timestamp="test_timestamp",
        body={
            "data": TensorDict(
                {
                    "nested_tensor": torch.nested.as_nested_tensor(
                        [torch.randn(4, 3), torch.randn(2, 4)], layout=torch.strided
                    ),
                    "jagged_tensor": torch.nested.as_nested_tensor(
                        [torch.randn(4, 5), torch.randn(4, 54)], layout=torch.jagged
                    ),
                    "normal_tensor": torch.randn(2, 10, 3),
                    "numpy_array": torch.randn(2, 2).numpy(),
                },
                batch_size=2,
            )
        },
    )
    encoded_msg = msg.serialize()
    decoded_msg = ZMQMessage.deserialize(encoded_msg)
    assert decoded_msg.request_type == msg.request_type
    # TensorDict converts numpy arrays to Tensors on insertion,
    # so decoding yields a Tensor (not np.ndarray).
    assert torch.allclose(decoded_msg.body["data"]["numpy_array"], msg.body["data"]["numpy_array"])
    assert torch.allclose(decoded_msg.body["data"]["normal_tensor"], msg.body["data"]["normal_tensor"])
    assert msg.body["data"]["nested_tensor"].layout == decoded_msg.body["data"]["nested_tensor"].layout
    assert msg.body["data"]["jagged_tensor"].layout == decoded_msg.body["data"]["jagged_tensor"].layout
    for i in range(len(msg.body["data"]["nested_tensor"].unbind())):
        assert torch.allclose(
            decoded_msg.body["data"]["nested_tensor"][i],
            msg.body["data"]["nested_tensor"][i],
        )
    for i in range(len(msg.body["data"]["jagged_tensor"].unbind())):
        assert torch.allclose(
            decoded_msg.body["data"]["jagged_tensor"][i],
            msg.body["data"]["jagged_tensor"][i],
        )


@pytest.mark.parametrize(
    "make_view",
    [
        lambda x: x[:, :5],
        lambda x: x[::2],
        lambda x: x[..., 1:],
        lambda x: x.transpose(0, 1),
        lambda x: x[1:-1, 2:8:2],
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ],
)
def test_tensor_serialization_with_views(dtype, make_view):
    encoder = MsgpackEncoder()
    decoder = MsgpackDecoder()

    base = torch.randn(16, 16, dtype=dtype)
    view = make_view(base)

    print("is_view_like:", view._base is not None, "is_contiguous:", view.is_contiguous())

    serialized = encoder.encode(view)
    deserialized = decoder.decode(serialized)

    assert deserialized.shape == view.shape
    assert deserialized.dtype == view.dtype
    assert torch.allclose(view, deserialized)


def test_tensordict_nested_serialization():
    """Test serialization of deeply nested TensorDict structures."""
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    # Create nested TensorDict - all tensors must match batch_size
    inner_td = TensorDict(
        {"level3_tensor": torch.randn(2, 3), "level3_data": torch.tensor([1, 2, 3]).expand(2, -1)}, batch_size=2
    )

    middle_td = TensorDict({"level2_inner": inner_td, "level2_tensor": torch.randn(2, 4, 5)}, batch_size=2)

    outer_td = TensorDict(
        {
            "level1_middle": middle_td,
            "level1_tensor": torch.randn(2, 10),
        },
        batch_size=2,
    )

    msg = ZMQMessage(
        request_type=ZMQRequestType.PUT_DATA,
        sender_id="test",
        receiver_id="test",
        request_id="test",
        timestamp=0.0,
        body={"data": outer_td},
    )

    encoded_msg = msg.serialize()
    decoded_msg = ZMQMessage.deserialize(encoded_msg)

    assert decoded_msg.body["data"].batch_size == outer_td.batch_size
    assert torch.allclose(decoded_msg.body["data"]["level1_tensor"], outer_td["level1_tensor"])
    assert (
        decoded_msg.body["data"]["level1_middle"]["level2_tensor"].shape
        == outer_td["level1_middle"]["level2_tensor"].shape
    )
    assert torch.allclose(
        decoded_msg.body["data"]["level1_middle"]["level2_inner"]["level3_tensor"],
        outer_td["level1_middle"]["level2_inner"]["level3_tensor"],
    )


def test_tensordict_with_mixed_batch_sizes():
    """Test TensorDict with different batch size configurations."""
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    # Test with various batch sizes
    for batch_size in [1, 5, 10, 32]:
        td = TensorDict(
            {
                "data": torch.randn(batch_size, 10),
                "labels": torch.randint(0, 100, (batch_size,)),
                "metadata": torch.randn(batch_size, 5),
            },
            batch_size=batch_size,
        )

        msg = ZMQMessage(
            request_type=ZMQRequestType.PUT_DATA,
            sender_id="test",
            receiver_id="test",
            request_id="test",
            timestamp=0.0,
            body={"data": td},
        )

        encoded_msg = msg.serialize()
        decoded_msg = ZMQMessage.deserialize(encoded_msg)

        assert decoded_msg.body["data"].batch_size == td.batch_size
        assert torch.allclose(decoded_msg.body["data"]["data"], td["data"])
        assert torch.equal(decoded_msg.body["data"]["labels"], td["labels"])


def test_tensordict_empty_tensor():
    """Test TensorDict handling of empty tensor."""
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    # Create TensorDict with some empty/zero fields
    td = TensorDict(
        {
            "normal_tensor": torch.randn(3, 5),
            "empty_tensor": torch.empty(3, 0),
            "zeros_tensor": torch.zeros(3, 10),
        },
        batch_size=3,
    )

    msg = ZMQMessage(
        request_type=ZMQRequestType.PUT_DATA,
        sender_id="test",
        receiver_id="test",
        request_id="test",
        timestamp=0.0,
        body={"data": td},
    )

    encoded_msg = msg.serialize()
    decoded_msg = ZMQMessage.deserialize(encoded_msg)

    assert decoded_msg.body["data"].batch_size == td.batch_size
    assert decoded_msg.body["data"]["empty_tensor"].shape == td["empty_tensor"].shape
    assert torch.allclose(decoded_msg.body["data"]["zeros_tensor"], td["zeros_tensor"])


def test_tensordict_with_various_tensor_layouts():
    """Test TensorDict with various tensor layouts (strided, jagged, etc.)."""
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    # Create TensorDict with different layouts
    td = TensorDict(
        {
            "strided": torch.randn(2, 5, 3),
            "jagged": torch.nested.as_nested_tensor([torch.randn(3, 4), torch.randn(2, 4)], layout=torch.jagged),
            "nested": torch.nested.as_nested_tensor([torch.randn(4, 3), torch.randn(2, 4)], layout=torch.strided),
        },
        batch_size=2,
    )

    msg = ZMQMessage(
        request_type=ZMQRequestType.PUT_DATA,
        sender_id="test",
        receiver_id="test",
        request_id="test",
        timestamp=0.0,
        body={"data": td},
    )

    encoded_msg = msg.serialize()
    decoded_msg = ZMQMessage.deserialize(encoded_msg)

    assert decoded_msg.body["data"].batch_size == td.batch_size
    assert decoded_msg.body["data"]["strided"].shape == td["strided"].shape
    assert decoded_msg.body["data"]["jagged"].layout == td["jagged"].layout
    assert decoded_msg.body["data"]["nested"].layout == td["nested"].layout


def test_tensordict_with_scalar_tensors():
    """Test TensorDict containing scalar tensors."""
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    td = TensorDict(
        {
            "scalar_float": torch.tensor(3.14).expand(5, 1),
            "scalar_int": torch.tensor(42).expand(5, 1),
            "vector": torch.randn(5, 1),
        },
        batch_size=5,
    )

    msg = ZMQMessage(
        request_type=ZMQRequestType.PUT_DATA,
        sender_id="test",
        receiver_id="test",
        request_id="test",
        timestamp=0.0,
        body={"data": td},
    )

    encoded_msg = msg.serialize()
    decoded_msg = ZMQMessage.deserialize(encoded_msg)

    assert decoded_msg.body["data"].batch_size == td.batch_size
    assert decoded_msg.body["data"]["scalar_float"].shape == td["scalar_float"].shape
    assert decoded_msg.body["data"]["scalar_int"].shape == td["scalar_int"].shape


def test_zero_copy_serialization_large_tensors():
    """Test zero-copy serialization with large tensors."""
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    # Create large tensors - jagged tensor has 3 items, so batch_size should be 3
    # But we can't mix jagged with regular tensors in the same TensorDict with different batch sizes
    # So let's test them separately
    td = TensorDict(
        {
            "large_tensor": torch.randn(3, 100, 200),
        },
        batch_size=3,
    )

    msg = ZMQMessage(
        request_type=ZMQRequestType.PUT_DATA,
        sender_id="test",
        receiver_id="test",
        request_id="test",
        timestamp=0.0,
        body={"data": td},
    )

    encoded_msg = msg.serialize()
    decoded_msg = ZMQMessage.deserialize(encoded_msg)

    assert decoded_msg.body["data"].batch_size == td.batch_size
    assert decoded_msg.body["data"]["large_tensor"].shape == td["large_tensor"].shape

    # Also test jagged tensor separately
    td_jagged = TensorDict(
        {
            "large_jagged": torch.nested.as_nested_tensor(
                [torch.randn(50, 100), torch.randn(30, 100), torch.randn(40, 100)], layout=torch.jagged
            ),
        },
        batch_size=3,
    )

    msg_jagged = ZMQMessage(
        request_type=ZMQRequestType.PUT_DATA,
        sender_id="test",
        receiver_id="test",
        request_id="test",
        timestamp=0.0,
        body={"data": td_jagged},
    )

    encoded_msg_jagged = msg_jagged.serialize()
    decoded_msg_jagged = ZMQMessage.deserialize(encoded_msg_jagged)

    assert decoded_msg_jagged.body["data"].batch_size == td_jagged.batch_size


def test_zero_copy_serialization_dtype_preservation():
    """Test that zero-copy preserves all tensor dtypes."""
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    # Use only float dtypes for randn, use appropriate functions for other types
    dtypes = [torch.float16, torch.float32, torch.float64]

    td_dict = {}
    for i, dtype in enumerate(dtypes):
        key = f"tensor_{str(dtype).replace('torch.', '')}"
        td_dict[key] = torch.randn(2, 3, dtype=dtype)

    # Add integer types using appropriate initializers
    td_dict["tensor_int8"] = torch.randint(-128, 127, (2, 3), dtype=torch.int8)
    td_dict["tensor_int16"] = torch.randint(-32768, 32767, (2, 3), dtype=torch.int16)
    td_dict["tensor_int32"] = torch.randint(-1000, 1000, (2, 3), dtype=torch.int32)
    td_dict["tensor_int64"] = torch.randint(-1000, 1000, (2, 3), dtype=torch.int64)
    td_dict["tensor_bool"] = torch.randint(0, 2, (2, 3), dtype=torch.bool)

    dtypes_all = list(dtypes) + [torch.int8, torch.int16, torch.int32, torch.int64, torch.bool]

    td = TensorDict(td_dict, batch_size=2)

    msg = ZMQMessage(
        request_type=ZMQRequestType.PUT_DATA,
        sender_id="test",
        receiver_id="test",
        request_id="test",
        timestamp=0.0,
        body={"data": td},
    )

    encoded_msg = msg.serialize()
    decoded_msg = ZMQMessage.deserialize(encoded_msg)

    for dtype in dtypes_all:
        key = f"tensor_{str(dtype).replace('torch.', '')}"
        assert decoded_msg.body["data"][key].dtype == td[key].dtype


# ============================================================================
# Edge Case and Error Handling Tests
# ============================================================================
def test_serialization_with_extreme_shapes():
    """Test serialization with extreme tensor shapes."""
    encoder = MsgpackEncoder()
    decoder = MsgpackDecoder()

    # Very thin tensors
    thin_tensor = torch.randn(1000, 1)
    serialized = encoder.encode(thin_tensor)
    deserialized = decoder.decode(serialized)
    assert torch.allclose(thin_tensor, deserialized)

    # Very wide tensors
    wide_tensor = torch.randn(1, 1000)
    serialized = encoder.encode(wide_tensor)
    deserialized = decoder.decode(serialized)
    assert torch.allclose(wide_tensor, deserialized)


def test_serialization_memory_contiguity():
    """Test that serialized tensors maintain proper memory layout."""
    encoder = MsgpackEncoder()
    decoder = MsgpackDecoder()

    # Create non-contiguous tensor
    base = torch.randn(10, 10)
    non_contiguous = base[::2, ::2]

    serialized = encoder.encode(non_contiguous)
    deserialized = decoder.decode(serialized)

    assert deserialized.shape == non_contiguous.shape
    assert torch.allclose(non_contiguous, deserialized)


@pytest.mark.parametrize("batch_size", [0, 1, 100])
def test_tensordict_boundary_batch_sizes(batch_size):
    """Test TensorDict with boundary batch sizes."""
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    if batch_size == 0:
        # Empty TensorDict
        td = TensorDict({}, batch_size=0)
        msg = ZMQMessage(
            request_type=ZMQRequestType.PUT_DATA,
            sender_id="test",
            receiver_id="test",
            request_id="test",
            timestamp=0.0,
            body={"data": td},
        )
        encoded_msg = msg.serialize()
        decoded_msg = ZMQMessage.deserialize(encoded_msg)
        assert decoded_msg.body["data"].batch_size == torch.Size([0])
    else:
        td = TensorDict({"data": torch.randn(batch_size, 5)}, batch_size=batch_size)

        msg = ZMQMessage(
            request_type=ZMQRequestType.PUT_DATA,
            sender_id="test",
            receiver_id="test",
            request_id="test",
            timestamp=0.0,
            body={"data": td},
        )
        encoded_msg = msg.serialize()
        decoded_msg = ZMQMessage.deserialize(encoded_msg)

        assert decoded_msg.body["data"].batch_size == td.batch_size
        assert torch.allclose(decoded_msg.body["data"]["data"], td["data"])


def test_serialization_with_special_values():
    """Test serialization with special float values."""
    encoder = MsgpackEncoder()
    decoder = MsgpackDecoder()

    # Test with special values
    special_tensor = torch.tensor([[float("inf"), float("-inf"), float("nan")], [0.0, -0.0, 1e-10]])

    serialized = encoder.encode(special_tensor)
    deserialized = decoder.decode(serialized)

    # Check regular values
    assert torch.allclose(deserialized[1, :], special_tensor[1, :])
    # Check NaN (can't use allclose for NaN)
    assert torch.isnan(deserialized[0, 2]) and torch.isnan(special_tensor[0, 2])
    # Check infinities
    assert torch.isinf(deserialized[0, 0]) and deserialized[0, 0] > 0
    assert torch.isinf(deserialized[0, 1]) and deserialized[0, 1] < 0


def test_nested_jagged_tensor_serialization():
    """Test serialization of nested jagged tensors (challenging for zero-copy)."""
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    # Create nested jagged structure
    inner_jagged1 = torch.nested.as_nested_tensor([torch.randn(3, 5), torch.randn(2, 5)], layout=torch.jagged)
    inner_jagged2 = torch.nested.as_nested_tensor([torch.randn(4, 5), torch.randn(1, 5)], layout=torch.jagged)

    outer_td = TensorDict(
        {
            "nested_jagged1": inner_jagged1,
            "nested_jagged2": inner_jagged2,
            "normal_tensor": torch.randn(2, 10),
        },
        batch_size=2,
    )

    msg = ZMQMessage(
        request_type=ZMQRequestType.PUT_DATA,
        sender_id="test",
        receiver_id="test",
        request_id="test",
        timestamp=0.0,
        body={"data": outer_td},
    )

    encoded_msg = msg.serialize()
    decoded_msg = ZMQMessage.deserialize(encoded_msg)

    assert decoded_msg.body["data"].batch_size == outer_td.batch_size
    assert decoded_msg.body["data"]["nested_jagged1"].layout == torch.jagged
    assert decoded_msg.body["data"]["nested_jagged2"].layout == torch.jagged

    # Verify individual components
    for i in range(len(outer_td["nested_jagged1"].unbind())):
        assert torch.allclose(decoded_msg.body["data"]["nested_jagged1"][i], outer_td["nested_jagged1"][i])


def test_single_nested_tensor_serialization():
    """Test serialization of nested tensor with only one element (edge case for zero-copy)."""
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    # Create nested tensor with only one element
    # This is the critical edge case where a nested tensor with 1 element
    # must be distinguished from a regular tensor during deserialization
    single_nested = torch.nested.as_nested_tensor([torch.randn(4, 3)], layout=torch.strided)
    # For normal tensor, expand to batch_size=1 to match the nested tensor's batch dimension
    normal_tensor = torch.randn(1, 4, 3)

    # Create TensorDict with both types
    td = TensorDict(
        {
            "single_nested_tensor": single_nested,
            "normal_tensor": normal_tensor,
        },
        batch_size=1,
    )

    msg = ZMQMessage(
        request_type=ZMQRequestType.PUT_DATA,
        sender_id="test",
        receiver_id="test",
        request_id="test",
        timestamp=0.0,
        body={"data": td},
    )

    encoded_msg = msg.serialize()
    decoded_msg = ZMQMessage.deserialize(encoded_msg)

    # Verify batch sizes
    assert decoded_msg.body["data"].batch_size == td.batch_size

    # Verify normal tensor
    assert torch.allclose(decoded_msg.body["data"]["normal_tensor"], td["normal_tensor"])
    assert decoded_msg.body["data"]["normal_tensor"].shape == td["normal_tensor"].shape

    # Verify single nested tensor is properly reconstructed as nested
    assert decoded_msg.body["data"]["single_nested_tensor"].is_nested
    assert decoded_msg.body["data"]["single_nested_tensor"].layout == torch.strided
    assert len(decoded_msg.body["data"]["single_nested_tensor"].unbind()) == 1
    assert torch.allclose(decoded_msg.body["data"]["single_nested_tensor"][0], td["single_nested_tensor"][0])

    # Ensure the nested tensor with single element is correctly distinguished from regular tensor
    # Both should have the same data but different types
    assert not decoded_msg.body["data"]["normal_tensor"].is_nested
    assert decoded_msg.body["data"]["single_nested_tensor"].is_nested


def test_large_string_serialization():
    """Test serialization of large strings (>10KB).

    Note: msgpack natively handles str type, so enc_hook is not called for strings.
    This test verifies large strings are correctly serialized/deserialized.
    """
    encoder = MsgpackEncoder()
    decoder = MsgpackDecoder()

    # Create a string larger than 10KB
    large_string = "x" * 11000  # ~11KB

    serialized = encoder.encode({"text": large_string})

    # Verify content is correctly restored
    decoded = decoder.decode(serialized)
    assert decoded["text"] == large_string
    assert len(decoded["text"]) == len(large_string)


def test_large_string_in_zmq_message():
    """Test large string in ZMQMessage body."""
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

    large_text = "Hello World! " * 1000  # ~13KB

    msg = ZMQMessage(
        request_type=ZMQRequestType.PUT_DATA,
        sender_id="test",
        receiver_id="test",
        request_id="test",
        timestamp=0.0,
        body={
            "large_text": large_text,
            "tensor": torch.randn(10, 10),  # Combined with tensor
        },
    )

    encoded_msg = msg.serialize()
    decoded_msg = ZMQMessage.deserialize(encoded_msg)

    assert decoded_msg.body["large_text"] == large_text
    assert torch.allclose(decoded_msg.body["tensor"], msg.body["tensor"])


def test_non_ascii_large_string():
    """Test large string with non-ASCII characters (UTF-8 handling)."""
    encoder = MsgpackEncoder()
    decoder = MsgpackDecoder()

    # Create large string with various UTF-8 characters
    unicode_chars = "你好世界🌍🚀 émojis and ümläuts "
    large_unicode_string = unicode_chars * 500  # ~12KB

    serialized = encoder.encode({"unicode_text": large_unicode_string})
    decoded = decoder.decode(serialized)

    assert decoded["unicode_text"] == large_unicode_string


# ============================================================================
# Thread Safety Tests (ContextVar-based isolation)
# ============================================================================
class TestSerialThreadSafety:
    """Test thread safety of MsgpackEncoder/MsgpackDecoder with ContextVar.

    These tests verify that the ContextVar-based fix properly isolates
    aux_buffers across multiple threads, preventing buffer/metadata mismatch
    errors that previously occurred when multiple threads used the global
    _encoder/_decoder instances concurrently.

    Historical issue: Before the fix, aux_buffers was stored as instance
    variable, causing race conditions where int8 tensor buffers could be
    associated with long tensor metadata, resulting in:
    "self.size(-1) must be divisible by 8 to view Byte as Long"
    """

    @staticmethod
    def _create_test_message(thread_id: int, iteration: int) -> dict:
        """Create test message simulating GET_CONSUMPTION response structure.

        Uses different dtypes and varying sizes to maximize the chance of
        detecting buffer/metadata mismatches under concurrent access.
        """
        num_samples = 30 + (iteration % 10)
        # torch.long: 8 bytes per element
        global_index = torch.arange(num_samples, dtype=torch.long)
        # torch.int8: 1 byte per element
        consumption_status = torch.zeros(num_samples + iteration % 5, dtype=torch.int8)

        return {
            "request_type": "CONSUMPTION_RESPONSE",
            "sender_id": f"controller_{thread_id}",
            "receiver_id": f"client_{thread_id}",
            "request_id": f"req_{thread_id}_{iteration}",
            "body": {
                "partition_id": f"partition_{thread_id}",
                "global_index": global_index,
                "consumption_status": consumption_status,
            },
        }

    def test_global_encoder_thread_safety(self):
        """Test that global _encoder/_decoder instances are thread-safe.

        This test verifies the ContextVar-based fix by using the global
        shared encoder/decoder instances across multiple threads with
        concurrent serialize/deserialize operations.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        from transfer_queue.utils.serial_utils import _decoder, _encoder

        num_threads = 8
        iterations_per_thread = 50
        errors: list[str] = []
        success_count = 0

        def worker(thread_id: int) -> tuple[int, list[str]]:
            """Worker function that uses global encoder/decoder."""
            local_success = 0
            local_errors: list[str] = []

            for i in range(iterations_per_thread):
                try:
                    msg = self._create_test_message(thread_id, i)

                    # Use global shared encoder (thread-safe with ContextVar)
                    serialized = list(_encoder.encode(msg))

                    # Use global shared decoder
                    deserialized = _decoder.decode(serialized)

                    # Verify data correctness
                    original_global_index = msg["body"]["global_index"]
                    decoded_global_index = deserialized["body"]["global_index"]

                    if not torch.equal(original_global_index, decoded_global_index):
                        raise ValueError(
                            f"Data mismatch! Original shape: {original_global_index.shape}, "
                            f"Decoded shape: {decoded_global_index.shape}"
                        )

                    original_status = msg["body"]["consumption_status"]
                    decoded_status = deserialized["body"]["consumption_status"]
                    if not torch.equal(original_status, decoded_status):
                        raise ValueError(
                            f"consumption_status mismatch! Original: {original_status.shape}, "
                            f"Decoded: {decoded_status.shape}"
                        )

                    local_success += 1

                except Exception as e:
                    local_errors.append(f"Thread {thread_id}, Iter {i}: {type(e).__name__}: {e}")

            return local_success, local_errors

        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = {executor.submit(worker, tid): tid for tid in range(num_threads)}

            for future in as_completed(futures):
                s, e = future.result()
                success_count += s
                errors.extend(e)

        # All operations should succeed with the ContextVar fix
        total_ops = num_threads * iterations_per_thread
        assert success_count == total_ops, (
            f"Thread safety test failed: {len(errors)} errors out of {total_ops} operations.\n"
            f"Sample errors: {errors[:5]}"
        )

    def test_mixed_dtype_concurrent_serialization(self):
        """Test concurrent serialization of tensors with different dtypes.

        This test specifically targets the historical bug where buffer index
        mismatches occurred between int8 and int64 tensors, causing view errors.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        from transfer_queue.utils.serial_utils import _decoder, _encoder

        num_threads = 16
        iterations = 30

        # Use different dtypes with different byte sizes to maximize
        # the chance of triggering buffer/metadata mismatches
        dtype_configs = [
            (torch.int8, (50,)),  # 1 byte per element
            (torch.long, (50,)),  # 8 bytes per element
            (torch.float16, (50, 10)),  # 2 bytes per element
            (torch.float32, (50, 10)),  # 4 bytes per element
            (torch.bfloat16, (50, 10)),  # 2 bytes per element
        ]

        def worker(thread_id: int) -> tuple[int, list[str]]:
            local_success = 0
            local_errors: list[str] = []

            for i in range(iterations):
                try:
                    # Select dtype configuration based on thread_id and iteration
                    dtype, shape = dtype_configs[(thread_id + i) % len(dtype_configs)]

                    if dtype in (torch.int8, torch.long):
                        tensor = torch.randint(-128, 127, shape, dtype=dtype)
                    else:
                        tensor = torch.randn(*shape, dtype=dtype)

                    msg = {
                        "thread_id": thread_id,
                        "iteration": i,
                        "tensor": tensor,
                        "nested": {"inner_tensor": torch.randn(10, dtype=torch.float32)},
                    }

                    serialized = list(_encoder.encode(msg))
                    deserialized = _decoder.decode(serialized)

                    # Verify tensor correctness
                    if not torch.equal(deserialized["tensor"], tensor):
                        raise ValueError(f"Tensor mismatch for {dtype}")

                    if not torch.allclose(deserialized["nested"]["inner_tensor"], msg["nested"]["inner_tensor"]):
                        raise ValueError("Nested tensor mismatch")

                    local_success += 1

                except Exception as e:
                    local_errors.append(f"Thread {thread_id}, Iter {i}: {type(e).__name__}: {e}")

            return local_success, local_errors

        errors: list[str] = []
        success_count = 0

        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = {executor.submit(worker, tid): tid for tid in range(num_threads)}
            for future in as_completed(futures):
                s, e = future.result()
                success_count += s
                errors.extend(e)

        total_ops = num_threads * iterations
        assert success_count == total_ops, (
            f"Mixed dtype test failed: {len(errors)} errors out of {total_ops}.\nSample errors: {errors[:5]}"
        )


# ============================================================================
# Numpy Serialization Tests
# ============================================================================
class TestNumpySerialization:
    """Test numpy array serialization with various dtypes.

    These tests verify:
    1. The fix for the TypeError when using torch.from_numpy() with unsupported
       numpy dtypes (e.g., object arrays). The fix uses pickle fallback for
       incompatible types while maintaining zero-copy for numeric types.
    2. Numeric numpy arrays round-trip as np.ndarray (not torch.Tensor),
       preserving dtype and shape exactly, using zero-copy path.
    """

    # --- Object / string array tests (formerly TestNumpyArrayTypeCompatibility) ---

    def test_numpy_object_array_strings(self):
        """Test numpy object array with string elements."""
        encoder = MsgpackEncoder()
        decoder = MsgpackDecoder()

        # String array (dtype=object or unicode)
        str_arr = np.array(["hello", "world", "test"])

        serialized = encoder.encode(str_arr)
        deserialized = decoder.decode(serialized)

        assert np.array_equal(deserialized, str_arr)
        assert deserialized.dtype == str_arr.dtype

    def test_numpy_object_array_mixed_types(self):
        """Test numpy object array with mixed Python types."""
        encoder = MsgpackEncoder()
        decoder = MsgpackDecoder()

        # Mixed type array (explicitly object dtype)
        mixed_arr = np.array([1, "two", 3.0, None], dtype=object)

        serialized = encoder.encode(mixed_arr)
        deserialized = decoder.decode(serialized)

        assert np.array_equal(deserialized, mixed_arr)
        assert deserialized.dtype == np.object_

    def test_numpy_object_array_dicts(self):
        """Test numpy object array containing Python dicts."""
        encoder = MsgpackEncoder()
        decoder = MsgpackDecoder()

        # Array of dicts
        dict_arr = np.array([{"a": 1}, {"b": 2}, {"c": 3}], dtype=object)

        serialized = encoder.encode(dict_arr)
        deserialized = decoder.decode(serialized)

        assert len(deserialized) == len(dict_arr)
        for orig, decoded in zip(dict_arr, deserialized, strict=False):
            assert orig == decoded

    def test_numpy_numeric_arrays_zero_copy(self):
        """Test that numeric numpy arrays use zero-copy path and return np.ndarray."""
        encoder = MsgpackEncoder()
        decoder = MsgpackDecoder()

        numeric_dtypes = [
            np.float32,
            np.float64,
            np.int32,
            np.int64,
            np.int8,
            np.uint8,
            np.bool_,
        ]

        for dtype in numeric_dtypes:
            if dtype == np.bool_:
                arr = np.array([True, False, True], dtype=dtype)
            elif np.issubdtype(dtype, np.integer):
                arr = np.array([1, 2, 3], dtype=dtype)
            else:
                arr = np.array([1.0, 2.0, 3.0], dtype=dtype)

            serialized = encoder.encode(arr)

            # Zero-copy must produce multiple buffers (metadata + data buffer)
            assert len(serialized) > 1, f"Expected zero-copy for dtype {dtype}"

            deserialized = decoder.decode(serialized)

            # After the fix: deserialized must be np.ndarray, not torch.Tensor
            assert isinstance(deserialized, np.ndarray), (
                f"Expected np.ndarray but got {type(deserialized)} for dtype={dtype}"
            )
            assert deserialized.dtype == arr.dtype
            assert np.array_equal(deserialized, arr)

    def test_numpy_object_array_in_zmq_message(self):
        """Test numpy object array inside ZMQMessage."""
        from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

        # Create message with both object array and regular tensors
        obj_arr = np.array(["prompt_1", "prompt_2", "prompt_3"], dtype=object)

        msg = ZMQMessage(
            request_type=ZMQRequestType.PUT_DATA,
            sender_id="test",
            receiver_id="test",
            request_id="test",
            timestamp=0.0,
            body={
                "prompts": obj_arr,
                "tensor_data": torch.randn(3, 10),
            },
        )

        encoded_msg = msg.serialize()
        decoded_msg = ZMQMessage.deserialize(encoded_msg)

        # Verify object array
        assert np.array_equal(decoded_msg.body["prompts"], obj_arr)

        # Verify tensor (should work with zero-copy)
        assert torch.allclose(decoded_msg.body["tensor_data"], msg.body["tensor_data"])

    def test_numpy_unicode_string_array(self):
        """Test numpy unicode string array (dtype='<U...')."""
        encoder = MsgpackEncoder()
        decoder = MsgpackDecoder()

        # Unicode string array with Chinese characters
        unicode_arr = np.array(["你好", "世界", "测试"])

        serialized = encoder.encode(unicode_arr)
        deserialized = decoder.decode(serialized)

        assert np.array_equal(deserialized, unicode_arr)

    # --- Native serialization tests (formerly TestNumpyNativeSerialization) ---

    @pytest.mark.parametrize(
        "dtype",
        [
            # Numeric / bool / complex (original coverage)
            np.float16,
            np.float32,
            np.float64,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
            np.bool_,
            np.complex64,
            np.complex128,
            # Extended types now also covered via exclusion-based check
            np.datetime64,  # kind='M', stored as int64
            np.timedelta64,  # kind='m', stored as int64
            np.dtype("S10"),  # kind='S', fixed-length bytes
        ],
    )
    def test_numpy_roundtrip_preserves_type(self, dtype):
        """All buffer-compatible ndarrays must come back as np.ndarray, not torch.Tensor."""
        encoder = MsgpackEncoder()
        decoder = MsgpackDecoder()

        dtype = np.dtype(dtype)  # normalise in case a dtype instance was passed
        if dtype == np.dtype("bool"):
            arr = np.array([True, False, True, True], dtype=dtype)
        elif dtype.kind == "c":  # complex
            arr = np.array([1 + 2j, 3 + 4j], dtype=dtype)
        elif dtype.kind == "M":  # datetime64
            arr = np.array(["2024-01", "2024-02"], dtype=dtype)
        elif dtype.kind == "m":  # timedelta64
            arr = np.array([1, 2], dtype=dtype)
        elif dtype.kind == "S":  # fixed-length bytes
            arr = np.array([b"hello", b"world"], dtype=dtype)
        elif np.issubdtype(dtype, np.integer):
            arr = np.array([1, 2, 3, 4], dtype=dtype)
        else:
            arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=dtype)

        serialized = encoder.encode(arr)
        deserialized = decoder.decode(serialized)

        assert isinstance(deserialized, np.ndarray), f"Expected np.ndarray, got {type(deserialized)} for dtype={dtype}"
        assert deserialized.dtype == arr.dtype
        assert deserialized.shape == arr.shape
        assert np.array_equal(deserialized, arr)

    def test_numpy_non_contiguous_roundtrip(self):
        """Non-C-contiguous arrays must be made contiguous before serialization."""
        encoder = MsgpackEncoder()
        decoder = MsgpackDecoder()

        base = np.arange(100, dtype=np.float64).reshape(10, 10)
        arr = base[::2, ::2]  # non-contiguous view
        assert not arr.flags["C_CONTIGUOUS"]

        serialized = encoder.encode(arr)
        deserialized = decoder.decode(serialized)

        assert isinstance(deserialized, np.ndarray)
        assert np.array_equal(deserialized, arr)

    def test_numpy_multidim_shape_preserved(self):
        """Shape must survive a round-trip for multi-dimensional arrays."""
        encoder = MsgpackEncoder()
        decoder = MsgpackDecoder()

        arr = np.arange(60, dtype=np.int32).reshape(3, 4, 5)
        serialized = encoder.encode(arr)
        deserialized = decoder.decode(serialized)

        assert isinstance(deserialized, np.ndarray)
        assert deserialized.shape == (3, 4, 5)
        assert np.array_equal(deserialized, arr)

    def test_numpy_empty_array_roundtrip(self):
        """Empty arrays must round-trip correctly."""
        encoder = MsgpackEncoder()
        decoder = MsgpackDecoder()

        arr = np.empty((0,), dtype=np.float32)
        serialized = encoder.encode(arr)
        deserialized = decoder.decode(serialized)

        assert isinstance(deserialized, np.ndarray)
        assert deserialized.shape == (0,)
        assert deserialized.dtype == np.float32

    def test_numpy_object_array_still_uses_pickle(self):
        """Object arrays (kind='O' or hasobject) must fall back to pickle."""
        encoder = MsgpackEncoder()
        decoder = MsgpackDecoder()

        # dtype=object — kind 'O', cannot be viewed as a contiguous byte buffer
        arr = np.array(["a", "b", "c"], dtype=object)
        serialized = encoder.encode(arr)

        # Pickle-fallback produces a single buffer (no aux tensor buffer appended)
        assert len(serialized) == 1, "Object array should not use zero-copy path"

        deserialized = decoder.decode(serialized)
        assert isinstance(deserialized, np.ndarray)
        assert np.array_equal(deserialized, arr)


# ============================================================================
# Whole-Message Pickle Fallback Tests
# ============================================================================
class TestPickleFallback:
    """Tests for the whole-message pickle fallback shared by ``encode`` and ``decode``.

    Two independent defects made this path unusable end to end:

    1. ``encode`` only caught ``TypeError``/``ValueError``, but msgspec reports
       unrepresentable values with ``OverflowError``, ``RecursionError`` and its own
       ``MsgspecError`` — none of which derive from ``ValueError`` — so the fallback was
       skipped and the exception escaped to the caller.
    2. ``decode`` located the marker frame with ``frames[0] == _PICKLE_FALLBACK_SENTINEL``.
       Every receiver calls ``recv_multipart(copy=False)`` and therefore holds
       ``zmq.Frame`` objects, which define no ``__eq__`` against ``bytes``, so the
       comparison was always False and the marker was handed to msgpack instead.
    """

    @staticmethod
    def _as_received(frames):
        """Rebuild frames the way ``recv_multipart(copy=False)`` delivers them."""
        return [zmq.Frame(memoryview(frame).tobytes()) for frame in frames]

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(2**70, id="above_uint64_max"),
            pytest.param(-(2**70), id="below_int64_min"),
        ],
    )
    def test_oversized_int_falls_back_instead_of_raising(self, value):
        """msgspec raises OverflowError here, which is an ArithmeticError, not a ValueError."""
        obj = {"global_step": 7, "offset": value}

        frames = encode(obj)

        assert len(frames) == 2, "expected the two-frame pickle fallback layout"
        assert bytes(frames[0]) == _PICKLE_FALLBACK_SENTINEL
        assert decode(frames) == obj

    def test_self_referential_container_falls_back(self):
        """msgspec raises RecursionError on cycles; pickle memoizes them."""
        obj = {"name": "cyclic"}
        obj["self"] = obj

        frames = encode(obj)

        assert len(frames) == 2
        decoded = decode(frames)
        assert decoded["name"] == "cyclic"
        assert decoded["self"] is decoded, "pickle should restore the cycle"

    def test_fallback_round_trips_through_zmq_frames(self):
        """The core regression: the marker must still be recognised inside a zmq.Frame."""
        obj = {"offset": 2**70, "indexes": torch.arange(8)}

        frames = self._as_received(encode(obj))
        decoded = decode(frames)

        assert decoded["offset"] == 2**70
        assert torch.equal(decoded["indexes"], obj["indexes"])

    @pytest.mark.parametrize(
        "wrap",
        [
            pytest.param(bytes, id="bytes"),
            pytest.param(bytearray, id="bytearray"),
            pytest.param(memoryview, id="memoryview"),
            pytest.param(zmq.Frame, id="zmq_frame"),
        ],
    )
    def test_marker_detected_for_every_buffer_type(self, wrap):
        """Senders emit bytes; receivers hold zmq.Frame. Both must be recognised."""
        assert _is_pickle_fallback(wrap(_PICKLE_FALLBACK_SENTINEL))

    @pytest.mark.parametrize(
        "payload",
        [
            pytest.param(b"", id="empty"),
            pytest.param(b"\xa2ab", id="same_size_msgpack_str"),
            pytest.param(b"\xc1\xfe", id="truncated_marker"),
            pytest.param(b"\xc1\xfe\xed\x00", id="marker_plus_trailing_byte"),
        ],
    )
    def test_non_marker_frames_are_not_mistaken_for_fallback(self, payload):
        """A msgpack header frame that merely resembles the marker must not divert decode."""
        assert not _is_pickle_fallback(payload)
        assert not _is_pickle_fallback(zmq.Frame(payload))

    def test_zmq_message_fallback_survives_a_real_socket(self):
        """End-to-end over the transport that hid the bug: ROUTER + recv_multipart(copy=False)."""
        from transfer_queue.utils.zmq_utils import (
            ZMQMessage,
            ZMQRequestType,
            create_zmq_socket,
            format_zmq_address,
            get_free_port,
        )

        ip = "127.0.0.1"
        ctx = zmq.Context()
        router = dealer = None
        try:
            port = get_free_port(ip)
            router = create_zmq_socket(ctx, zmq.ROUTER, ip)
            router.bind(format_zmq_address(ip, port))
            dealer = create_zmq_socket(ctx, zmq.DEALER, ip, identity=b"fallback-probe")
            dealer.connect(format_zmq_address(ip, port))

            # 2**70 has no msgpack representation, so this message takes the pickle path.
            msg = ZMQMessage.create(
                request_type=ZMQRequestType.NOTIFY_DATA_UPDATE,
                sender_id="storage-1",
                body={"partition_id": "p0", "offset": 2**70},
            )
            sent = msg.serialize()
            assert len(sent) == 2, "expected the pickle fallback layout"
            dealer.send_multipart(sent)

            assert router.poll(10_000), "message never arrived"
            frames = router.recv_multipart(copy=False)
            frames.pop(0)  # ROUTER identity prefix, as the controller does

            received = ZMQMessage.deserialize(frames)
            assert received.sender_id == "storage-1"
            assert received.request_type == ZMQRequestType.NOTIFY_DATA_UPDATE
            assert received.body["offset"] == 2**70
            assert received.body["partition_id"] == "p0"
        finally:
            for sock in (dealer, router):
                if sock is not None and not sock.closed:
                    sock.close(linger=0)
            ctx.term()


def test_jagged_column_matches_row_frames_and_pickles_only_the_selected_rows():
    """Keep empty and repeated rows in order without sending holes or unselected rows."""
    values = torch.arange(4096, dtype=torch.bfloat16).view(-1, 2)
    seq = torch.nested.nested_tensor_from_jagged(
        values, offsets=torch.tensor([0, 5, 10, 2048]), lengths=torch.tensor([3, 0, 4])
    )
    column = JaggedColumn.from_nested(seq)
    assert column is not None
    selected = column.select([2, 1, 0, 2])
    rows = [values[10:14], values[5:5], values[:3], values[10:14]]
    frames = encode({"seq": selected})
    assert list(map(bytes, frames)) == list(map(bytes, encode({"seq": rows})))
    assert len(frames) == 1 + len(rows)

    fallback = encode({"seq": selected, "overflow": 2**80})
    assert _is_pickle_fallback(fallback[0])
    assert len(fallback[1]) < values.nbytes
    restored = decode(fallback)["seq"]
    torch.testing.assert_close(restored, rows)
    assert all(t.untyped_storage().nbytes() == t.nbytes for t in restored)
