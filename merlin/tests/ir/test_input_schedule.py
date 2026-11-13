"""Finite exact input schedules lift to per-step frontier inputs of one application."""

import struct
from dataclasses import replace

import pytest

from merlin.semantic_compiler.input_schedule import lift_input_schedule, verify_input_schedule_lifting
from merlin.semantic_compiler.model import (
    ConstantBinding,
    KernelRequest,
    SemanticNode,
    TensorType,
    pointwise_identity_maps,
)
from merlin.semantic_compiler.source_preparation import prepare_source, verify_source_preparation

F32 = TensorType((1,), "f32", "raw-bit-pattern")


def _binary(node_id, op, left, right):
    return SemanticNode(
        node_id,
        op,
        (left, right),
        F32,
        (("numeric_semantics", f"ieee754-{op.replace('_', '-')}-rne-v1"),),
        index_maps=pointwise_identity_maps(1, 2),
    )


def _source():
    """t is a scheduled scalar; e=(t*c)+c is its closure; y=x+e and t'=t+dt are runtime/frontier."""
    nodes = (
        SemanticNode("t", "input", (), F32, effect="input"),
        SemanticNode("x", "input", (), F32, effect="input"),
        SemanticNode("c", "constant", (), F32, effect="constant"),
        SemanticNode("dt", "constant", (), F32, effect="constant"),
        _binary("m", "f32_mul", "t", "c"),
        _binary("e", "f32_add", "m", "c"),
        _binary("y", "f32_add", "x", "e"),
        _binary("next_t", "f32_add", "t", "dt"),
    )
    constants = (
        ConstantBinding("c", "f32-le-raw", struct.pack("<f", 3.0).hex()),
        ConstantBinding("dt", "f32-le-raw", struct.pack("<f", -0.1).hex()),
    )
    return KernelRequest(
        nodes,
        ("y", "next_t"),
        ("external", "external"),
        (("t", "external"), ("x", "external")),
        "synthetic",
        lowering_policy="diagnostic",
        constants=constants,
    )


def _schedule():
    values, t = [], struct.unpack("<f", struct.pack("<f", 1.0))[0]
    dt = struct.unpack("<f", struct.pack("<f", -0.1))[0]
    for _ in range(10):
        values.append(struct.pack("<f", t))
        t = struct.unpack("<f", struct.pack("<f", t + dt))[0]  # source iterative F32 update
    return values


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def test_closure_frontier_becomes_runtime_inputs_with_exact_per_step_bytes():
    source, schedule = _source(), _schedule()
    prepare = lambda request: prepare_source(request)  # noqa: E731
    lifted, receipt = lift_input_schedule(source, "t", schedule, prepare)
    assert [key for key, _ in lifted.input_storages] == ["x", "e", "next_t"]
    assert {node.id for node in lifted.nodes} == {"x", "c", "dt", "e", "y", "next_t"}
    assert lifted.node("e").effect == "input" and lifted.node("y").inputs == ("x", "e")
    rows = {row["node_id"]: row["values_hex"] for row in receipt["lifted_inputs"]}
    for step, value in enumerate(schedule):
        t = struct.unpack("<f", value)[0]
        assert bytes.fromhex(rows["e"][step]) == struct.pack("<f", _f32(_f32(t * 3.0) + 3.0))
        expected_next = schedule[step + 1] if step + 1 < len(schedule) else struct.pack("<f", _f32(t + _f32(-0.1)))
        assert bytes.fromhex(rows["next_t"][step]) == expected_next
    assert verify_input_schedule_lifting(lifted, receipt, prepare).digest() == source.digest()
    with pytest.raises(ValueError):
        verify_input_schedule_lifting(lifted, dict(receipt, schedule_hex=receipt["schedule_hex"][:-1]), prepare)


def test_prepare_source_records_and_replays_lifting_then_pruning():
    source, schedule = _source(), _schedule()
    prepared, record = prepare_source(source, input_schedules=(("t", schedule),))
    assert record["schema"] == "merlin.source_preparation.v6"
    assert verify_source_preparation(prepared, record).digest() == source.digest()


def test_direct_runtime_use_or_unfoldable_closure_refuses():
    source = _source()
    direct = replace(source, nodes=(*source.nodes[:-1], _binary("next_t", "f32_add", "t", "x")))
    with pytest.raises(ValueError, match="read directly"):
        lift_input_schedule(direct, "t", _schedule(), prepare_source)
    with pytest.raises(ValueError, match="does not fold"):
        lift_input_schedule(source, "t", _schedule(), lambda request: (request, {}))
