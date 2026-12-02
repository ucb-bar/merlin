"""Session-invariant work moves into a once-per-inference preamble; the step reads its frontier."""

import pytest

from merlin.semantic_compiler.model import ConstantBinding, KernelRequest, SemanticNode, TensorType
from merlin.semantic_compiler.session_hoisting import split_session, verify_session_hoisting
from merlin.semantic_compiler.source_preparation import prepare_source, verify_source_preparation

F32 = TensorType((2, 4), "f32", "raw-bit-pattern")


def _node(name, op, inputs, effect="pure"):
    return SemanticNode(name, op, tuple(inputs), F32, effect=effect)


def _source():
    nodes = (
        _node("kv", "input", (), "input"),
        _node("x", "input", (), "input"),
        _node("w", "input", (), "input"),
        _node("c", "constant", (), "constant"),
        _node("wp", "prep", ("w",)),  # weight-only: static, never hoisted
        _node("k", "proj", ("kv", "wp")),  # invariant
        _node("k2", "scale", ("k", "c")),  # invariant frontier
        _node("y", "attend", ("x", "k2")),  # per step
        _node("z", "mix", ("y", "kv")),  # per step reading the invariant input directly
    )
    return KernelRequest(
        nodes,
        ("z", "kv"),
        ("external", "external"),
        (("kv", "external"), ("x", "external"), ("w", "external")),
        "test-target",
        "diagnostic",
        constants=(ConstantBinding("c", "f32-le-raw", "00" * 32),),
    )


def test_preamble_publishes_the_invariant_frontier_and_step_reads_it():
    source = _source()
    preamble, receipt = split_session(source, ("kv",), ("w",), "preamble")
    assert receipt["frontier"] == ["k2"]
    assert [n.id for n in preamble.nodes] == ["kv", "w", "c", "wp", "k", "k2"]
    assert preamble.outputs == ("k2",)
    step, step_receipt = split_session(source, ("kv",), ("w",), "step")
    assert [(n.id, n.op) for n in step.nodes] == [
        ("kv", "input"),
        ("x", "input"),
        ("w", "input"),
        ("wp", "prep"),
        ("k2", "input"),
        ("y", "attend"),
        ("z", "mix"),
    ]
    assert step.input_storages[-1] == ("k2", "external")
    assert {b.node_id for b in step.constants} == set()
    for part, record in ((preamble, receipt), (step, step_receipt)):
        assert verify_session_hoisting(part, record).digest() == source.digest()


def test_nothing_invariant_leaves_the_source_unchanged_and_bad_declarations_are_refused():
    source = _source()
    same, record = split_session(source, ("x",), ("w",), "step")  # everything reading x is per step
    assert same.digest() == source.digest() and record["frontier"] == []
    with pytest.raises(ValueError):
        split_session(source, ("k",), ("w",), "step")  # not an input
    with pytest.raises(ValueError):
        split_session(source, ("kv",), ("kv",), "step")  # both invariant and static


def test_tampered_receipts_are_refused():
    source = _source()
    step, record = split_session(source, ("kv",), ("w",), "step")
    with pytest.raises(ValueError):
        verify_session_hoisting(step, {**record, "frontier": []})
    with pytest.raises(ValueError):
        verify_session_hoisting(step, {**record, "part": "preamble"})


def test_source_preparation_wraps_session_receipts_for_both_parts():
    for part in ("preamble", "step"):
        prepared, record = prepare_source(_source(), session_invariant_inputs=("kv",), session_part=part)
        assert record["schema"] == "merlin.source_preparation.v10"
        verify_source_preparation(prepared, record)


class SinkRules:
    identity = "test.sink_rules.v1"

    def distributive(self, node):
        return node.op == "f32_to_bf16"

    def data_independent(self, node):
        return False


def _sink_source(tail_shape=(6, 2, 4)):
    def t(shape, dtype="f32"):
        return TensorType(shape, dtype, "raw-bit-pattern")

    nodes = (
        SemanticNode("kv", "input", (), t((4, 8)), effect="input"),
        SemanticNode("x", "input", (), t((2, 8)), effect="input"),
        SemanticNode("cat", "concat", ("kv", "x"), t((6, 8)), (("axis", 0),)),
        SemanticNode("flat", "reshape", ("cat",), t((48,))),
        SemanticNode("rows", "reshape", ("flat",), t(tail_shape)),
        SemanticNode("conv", "f32_to_bf16", ("rows",), t(tail_shape, "bf16")),
        SemanticNode("use", "consume", ("conv",), t(tail_shape, "bf16")),
    )
    return KernelRequest(
        nodes, ("use",), ("external",), (("kv", "external"), ("x", "external")), "test-target", "diagnostic"
    )


def test_concat_sinks_through_composite_reshapes_and_conversions_into_the_preamble():
    source = _sink_source()
    preamble, record = split_session(source, ("kv",), (), "preamble", SinkRules())
    assert record["sunk_concats"] == [{"concat": "cat", "chain": ["flat", "rows", "conv"], "companions": []}]
    assert record["frontier"] == ["conv_cat0"]
    assert [n.type.shape for n in preamble.nodes if n.id == "conv_cat0"] == [(4, 2, 4)]
    step, step_record = split_session(source, ("kv",), (), "step", SinkRules())
    nodes = {n.id: n for n in step.nodes}
    assert nodes["conv"].op == "concat" and nodes["conv"].inputs == ("conv_cat0", "conv_cat1")
    assert nodes["conv_cat0"].op == "input" and nodes["conv_cat1"].type.shape == (2, 2, 4)
    for part, receipt in ((preamble, record), (step, step_record)):
        assert verify_session_hoisting(part, receipt, SinkRules()).digest() == source.digest()
    with pytest.raises(ValueError):
        verify_session_hoisting(step, step_record, None)  # rules identity is part of the receipt


def test_concat_does_not_sink_through_a_reshape_that_mixes_the_axis():
    source = _sink_source(tail_shape=(4, 3, 4))  # rows of 12 straddle the concat boundary
    _, record = split_session(source, ("kv",), (), "step", SinkRules())
    assert record["sunk_concats"] == []


class StorageRules:
    identity = "test.storage_rules.v1"

    def operand_storage(self, node):
        return {1: (1, 0)} if node.op == "contract" and dict(node.attrs).get("rhs_perm") == "1,0" else {}

    def without_operand_storage(self, node, index):
        return SemanticNode(node.id, node.op, node.inputs, node.type, ())


def test_invariant_operand_storage_is_materialized_once_in_the_preamble():
    def t(shape):
        return TensorType(shape, "f32", "raw-bit-pattern")

    nodes = (
        SemanticNode("kv", "input", (), t((4, 3)), effect="input"),
        SemanticNode("x", "input", (), t((2, 3)), effect="input"),
        SemanticNode("v", "copy", ("kv",), t((4, 3))),
        SemanticNode("y", "contract", ("x", "v"), t((2, 4)), (("rhs_perm", "1,0"),)),
    )
    source = KernelRequest(
        nodes, ("y",), ("external",), (("kv", "external"), ("x", "external")), "test-target", "diagnostic"
    )
    preamble, record = split_session(source, ("kv",), (), "preamble", StorageRules())
    assert record["materialized_storage"] == [
        {"reader": "y", "input": 1, "value": "v", "perm": [1, 0], "node": "v_storage_10"}
    ]
    assert preamble.outputs == ("v_storage_10",)
    assert {n.id: n.type.shape for n in preamble.nodes}["v_storage_10"] == (3, 4)
    step, step_record = split_session(source, ("kv",), (), "step", StorageRules())
    y = {n.id: n for n in step.nodes}["y"]
    assert y.inputs == ("x", "v_storage_10") and y.attrs == ()
    for part, receipt in ((preamble, record), (step, step_record)):
        assert verify_session_hoisting(part, receipt, StorageRules()).digest() == source.digest()
