"""Byte-range views: algebraic proof, plan rewrite, arena aliasing and refusal."""

from __future__ import annotations

import pytest

from merlin.compile.byte_views import (
    BYTE_VIEW,
    byte_view_offset,
    checked_view_offset,
    select_byte_views,
    view_storage,
)
from merlin.semantic_compiler.model import IndexMap, KernelRequest, SemanticNode, TensorType
from merlin.xdsl_dialects.lowering.arena_plan import ArenaPlanError, ArenaRequirements, plan_bounded_arena
from merlin.xdsl_dialects.lowering.dispatch_program import Buffer, DispatchProgram, Node
from merlin.xdsl_dialects.lowering.global_plan import (
    HOST_MEMORY,
    BufferRepresentation,
    CycleInterval,
    GlobalPlan,
    RegionAlternative,
    ValueRepresentation,
)
from merlin.xdsl_dialects.lowering.global_plan_emission import dispatch_digest


def f32(*shape):
    return TensorType(shape, "f32", "ieee-f32")


def identity(rank):
    return IndexMap(rank, tuple(tuple(int(i == j) for j in range(rank)) for i in range(rank)), (0,) * rank)


def request(op, out_shape, in_shape=(4, 6), source_map=None, out_type=None):
    maps = () if source_map is None else (source_map, identity(len(out_shape)))
    return KernelRequest(
        (
            SemanticNode("x", "input", (), f32(*in_shape), effect="input"),
            SemanticNode("y", op, ("x",), out_type or f32(*out_shape), index_maps=maps),
        ),
        ("y",),
        ("external",),
        (("x", "external"),),
        "synthetic",
    )


def rows(start, count):  # rows [start, start+count) of a [4, 6] tensor
    return IndexMap(2, ((1, 0), (0, 1)), (start, 0))


def test_reshape_and_contiguous_row_slices_are_byte_views():
    assert byte_view_offset(request("reshape", (24,))) == 0
    assert byte_view_offset(request("copy", (2, 12))) == 0
    assert byte_view_offset(request("gather", (2, 6), source_map=rows(1, 2))) == 24
    # A leading size-one loop never varies, whatever its coefficient.
    one = IndexMap(3, ((5, 1, 0), (0, 0, 1)), (2, 0))
    assert byte_view_offset(request("gather", (1, 2, 6), source_map=one)) == 48


@pytest.mark.parametrize(
    "op,shape,mapping,out_type",
    [
        ("gather", (4, 3), IndexMap(2, ((1, 0), (0, 1)), (0, 0)), None),  # column slice: strided rows
        ("gather", (4, 3), IndexMap(2, ((1, 0), (0, 1)), (0, 3)), None),  # offset column slice
        ("gather", (6, 4), IndexMap(2, ((0, 1), (1, 0)), (0, 0)), None),  # transpose
        ("gather", (3, 6), IndexMap(2, ((1, 0), (0, 1)), (2, 0)), None),  # leaves the tensor
        ("reshape", (25,), None, None),  # element count differs
        ("reshape", (24,), None, TensorType((24,), "bf16", "bf16")),  # element type differs
        ("add", (4, 6), None, None),  # arithmetic
    ],
)
def test_non_contiguous_or_typed_changes_are_not_byte_views(op, shape, mapping, out_type):
    try:
        region = request(op, shape, source_map=mapping, out_type=out_type)
    except ValueError:
        return  # the source graph itself refuses the shape
    assert byte_view_offset(region) is None


def plan_for(region, kind="layout_device"):
    host = ValueRepresentation(HOST_MEMORY, "dense", "f32")
    return GlobalPlan(
        (
            RegionAlternative(
                "region_0",
                (0,),
                "source_" + kind,
                "accelerator",
                CycleInterval.unknown("fixture"),
                (BufferRepresentation("x", host),),
                (BufferRepresentation("y", host),),
                metadata=(("kind", kind),),
            ),
        ),
        (),
        CycleInterval.unknown("fixture"),
    )


def chained(source_op="gather"):
    """x -> view y -> p -> z, where y is not a result; z is the result."""
    return KernelRequest(
        (
            SemanticNode("x", "input", (), f32(4, 6), effect="input"),
            SemanticNode("y", source_op, ("x",), f32(2, 6), index_maps=(rows(1, 2), identity(2))),
            SemanticNode("z", "neg", ("y",), f32(2, 6)),
        ),
        ("z",),
        ("external",),
        (("x", "external"),),
        "synthetic",
    )


def test_plan_rewrite_selects_only_proven_non_result_regions_and_outlining_rechecks():
    region = request("gather", (2, 6), source_map=rows(1, 2))
    # The view produces the application result: caller-owned storage, kept.
    assert select_byte_views(region, plan_for(region)).selected[0].placement == "accelerator"
    source = chained()
    host = ValueRepresentation(HOST_MEMORY, "dense", "f32")
    alternatives = plan_for(region).selected[0]
    plan = GlobalPlan(
        (
            alternatives,
            RegionAlternative(
                "region_1",
                (1,),
                "source_pointwise",
                "accelerator",
                CycleInterval.unknown("fixture"),
                (BufferRepresentation("y", host),),
                (BufferRepresentation("z", host),),
                metadata=(("kind", "pointwise"),),
            ),
        ),
        (),
        CycleInterval.unknown("fixture"),
    )
    rewritten = select_byte_views(source, plan)
    view = rewritten.selected[0]
    assert (view.placement, dict(view.metadata)["byte_offset"]) == (BYTE_VIEW, "24")
    assert rewritten.selected[1] == plan.selected[1]
    sliced = request("gather", (2, 6), source_map=rows(1, 2))
    assert checked_view_offset(sliced, view) == 24
    from dataclasses import replace

    forged = replace(view, metadata=(("byte_offset", "0"), ("kind", "byte_view")))
    with pytest.raises(ValueError, match="not a proven contiguous byte range"):
        checked_view_offset(sliced, forged)
    from merlin.compile.semantic_regions import outline_semantic_regions

    outlined = outline_semantic_regions(source, entry="app", plan=rewritten)
    assert [node.kind for node in outlined.emission.dispatch.nodes] == ["view", "dispatch"]
    with pytest.raises(ValueError, match="not a proven contiguous byte range"):
        outline_semantic_regions(source, entry="app", plan=replace(rewritten, selected=(forged, plan.selected[1])))
    aliases, external = view_storage(outlined.emission.dispatch, rewritten)
    assert (aliases, external) == ((), (("y", "x", 24),))


def graph():
    """arg a; p: a -> t; view u = t[64:]; view w = u[0:]; q: (t?) u -> r; view e = a[16:]; s: e -> r2."""
    buffers = {
        "a": Buffer("a", [64], "f32", "arg", 0),
        "t": Buffer("t", [64], "f32", "intermediate"),
        "u": Buffer("u", [32], "f32", "intermediate"),
        "w": Buffer("w", [32], "f32", "intermediate"),
        "m": Buffer("m", [64], "f32", "intermediate"),
        "e": Buffer("e", [16], "f32", "intermediate"),
        "r": Buffer("r", [32], "f32", "intermediate"),
    }
    nodes = [
        Node("dispatch", "p", ["a"], ["t"]),
        Node("view", "byte_view", ["t"], ["u"]),
        Node("view", "byte_view", ["u"], ["w"]),
        Node("dispatch", "m", ["a"], ["m"]),  # must not overwrite t while w is live
        Node("view", "byte_view", ["a"], ["e"]),
        Node("dispatch", "q", ["w", "m", "e"], ["r"]),
    ]
    return DispatchProgram("app", [0], buffers, nodes, ["r"])


def requirements(program, aliases=(("u", "t", 128), ("w", "u", 0)), external=(("e", "a", 64),)):
    count = len(program.nodes)
    return ArenaRequirements(
        1 << 20,
        tuple(2 * i for i in range(count)),
        tuple(2 * i + 1 for i in range(count)),
        aliases=aliases,
        external_views=external,
        dispatch_digest=dispatch_digest(program),
    )


def test_arena_places_views_inside_parents_and_keeps_parents_live():
    program = graph()
    memory = plan_bounded_arena(program, requirements(program))
    offsets = memory.offsets
    assert offsets["u"] == offsets["t"] + 128 and offsets["w"] == offsets["u"]
    assert "e" not in offsets  # caller-owned storage, addressed as a + 64
    # m is produced while the view chain of t is live: disjoint from t.
    assert offsets["m"] >= offsets["t"] + 256 or offsets["m"] + 256 <= offsets["t"]
    assert memory.stats["external_views"] == [["e", "a", 64]]


@pytest.mark.parametrize(
    "external,message",
    [
        ((("e", "a", 200),), "in-bounds"),  # 64 B view at 200 leaves a 256 B input
        ((("e", "t", 0),), "caller-owned"),  # parent is an arena intermediate
        ((("m", "a", 0),), "view node"),  # m is produced by a dispatch, not a view
    ],
)
def test_arena_refuses_invalid_external_views(external, message):
    program = graph()
    with pytest.raises(ArenaPlanError, match=message):
        plan_bounded_arena(
            program, requirements(program, external=external + ((("e", "a", 64),) if external[0][0] == "m" else ()))
        )


def test_parameter_declaration_hook_is_optional_and_receives_bound_ids():
    from merlin.compile.semantic_application import _declare_parameters

    class Adapter:
        declared = None

        def declare_application_parameters(self, node_ids):
            self.declared = node_ids

    class Parameters:
        node_ids = ("arg3", "arg7")

    adapter = Adapter()
    _declare_parameters(adapter, Parameters())
    assert adapter.declared == ("arg3", "arg7")
    _declare_parameters(adapter, None)
    assert adapter.declared == ()
    _declare_parameters(object(), Parameters())  # adapters without the hook are unchanged
