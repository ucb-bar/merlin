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
