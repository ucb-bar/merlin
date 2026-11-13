"""Producer and consumer representations must connect exactly or through an explicit transition."""

from __future__ import annotations

import pytest

from merlin.xdsl_dialects.lowering.dispatch_program import Buffer, DispatchProgram, Node
from merlin.xdsl_dialects.lowering.global_plan import (
    DEVICE_DRAM,
    HOST_MEMORY,
    BufferRepresentation,
    CycleInterval,
    GlobalPlan,
    RegionAlternative,
    TransitionAlternative,
    ValueRepresentation,
    verify_representation_flow,
)

HOST = ValueRepresentation(HOST_MEMORY, "dense", "f32")
TILES = ValueRepresentation(DEVICE_DRAM, "bf16_tiles", "f32", encoding="bf16-exact")
DENSE = ValueRepresentation(DEVICE_DRAM, "dense", "f32", encoding="bf16-exact")


def program() -> DispatchProgram:
    return DispatchProgram(
        "app",
        [0],
        {
            "x": Buffer("x", [4], "f32", "arg", 0),
            "y": Buffer("y", [4], "f32", "intermediate"),
            "z": Buffer("z", [4], "f32", "intermediate"),
        },
        [Node("dispatch", "p", ["x"], ["y"]), Node("dispatch", "c", ["y"], ["z"])],
        ["z"],
    )


def plan(produced, consumed, *, inputs=HOST, result=HOST, transitions=()):
    cycles = CycleInterval.unknown("fixture")
    producer = RegionAlternative(
        "p",
        (0,),
        "p",
        "accelerator",
        cycles,
        (BufferRepresentation("x", inputs),),
        (BufferRepresentation("y", produced),),
    )
    consumer = RegionAlternative(
        "c",
        (1,),
        "c",
        "accelerator",
        cycles,
        (BufferRepresentation("y", consumed),),
        (BufferRepresentation("z", result),),
    )
    return GlobalPlan((producer, consumer), tuple(transitions), cycles)


def transition(identifier, source, destination, producer="p", consumer="c", buffer="y"):
    return TransitionAlternative(
        identifier, "relayout", buffer, producer, consumer, source, destination, CycleInterval.point(0, "fixture")
    )


def test_equal_representations_connect_without_transition():
    assert verify_representation_flow(program(), plan(HOST, HOST)) == []
    assert verify_representation_flow(program(), plan(TILES, TILES)) == []


def test_mismatched_edge_is_refused():
    (problem,) = verify_representation_flow(program(), plan(TILES, DENSE))
    assert "no connecting transition" in problem and "'y'" in problem


def test_explicit_transition_connects_and_must_match_both_ends():
    assert verify_representation_flow(program(), plan(TILES, DENSE, transitions=[transition("t", TILES, DENSE)])) == []
    problems = verify_representation_flow(program(), plan(TILES, DENSE, transitions=[transition("t", HOST, DENSE)]))
    assert any("no connecting transition" in item for item in problems)
    assert any("connects no selected edge" in item for item in problems)
    duplicate = [transition("t", TILES, DENSE), transition("u", TILES, DENSE)]
    assert any(
        "ambiguous" in item for item in verify_representation_flow(program(), plan(TILES, DENSE, transitions=duplicate))
    )


@pytest.mark.parametrize("side", ["input", "result"])
def test_application_boundary_needs_host_or_boundary_transition(side):
    kwargs = {"inputs": TILES} if side == "input" else {"result": TILES}
    (problem,) = verify_representation_flow(program(), plan(HOST, HOST, **kwargs))
    assert "boundary transition" in problem
    upload = (
        transition("up", HOST, TILES, producer=None, consumer="p", buffer="x")
        if side == "input"
        else transition("down", TILES, HOST, producer="c", consumer=None, buffer="z")
    )
    assert verify_representation_flow(program(), plan(HOST, HOST, **kwargs, transitions=[upload])) == []
    assert verify_representation_flow(program(), plan(HOST, HOST, **kwargs), device_placements=()) == []


def test_application_plan_refuses_a_provider_plan_with_a_mismatched_edge():
    from merlin.compile.application_plan import application_plan
    from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType, pointwise_identity_maps
    from merlin.semantic_compiler.target_binding import NativeCompilationError

    kind = TensorType((4,), "f32", "raw-bit-pattern")
    x = SemanticNode("x", "input", (), kind, effect="input")
    y = SemanticNode("y", "f32_neg", ("x",), kind, index_maps=pointwise_identity_maps(1, 1))
    z = SemanticNode("z", "f32_neg", ("y",), kind, index_maps=pointwise_identity_maps(1, 1))
    source = KernelRequest((x, y, z), ("z",), ("external",), (("x", "external"),), "fixture", "diagnostic")

    class Provider:
        def __init__(self, selected):
            self.selected = selected

        def plan(self, request):
            return self.selected

    assert application_plan(source, Provider(plan(HOST, HOST))) is not None
    with pytest.raises(NativeCompilationError, match="representations do not connect"):
        application_plan(source, Provider(plan(TILES, DENSE)))
