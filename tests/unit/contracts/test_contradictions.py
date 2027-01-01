"""Two statements of the same fact must agree, and a policy must be stated."""

import re
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from merlin.contracts import load_design
from merlin.contracts.assembly import Assembly
from merlin.contracts.authored import load_systems, load_target
from merlin.contracts.hardware.components import Component, Core
from merlin.contracts.hardware.tiles import (
    OuterAccumulator,
    PanelReads,
    RowWrites,
    TileControl,
    TileIssue,
)
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.issue_rules import BlockProduct, IssueRules
from merlin.contracts.isa.lane_ops import WarpControl
from merlin.contracts.isa.operands import (
    Tile,
    check_views,
    equation_key,
    own,
    rescale,
    select_tile,
)
from merlin.contracts.numerics.declarations import Float, ScalarArithmetic
from merlin.contracts.numerics.elementwise import _check_operands
from merlin.contracts.numerics.integer import Int, ThreadMath

DESIGNS = Path("examples/designs")


def instruction(span, **tile):
    view = {"memory": "file", "at": ["this", "dst"], "columns": None, "format": None, **tile}
    view.setdefault("rows", None)
    return {"id": "MOVE", "register_operands": [{"register_file": "file", "field": "dst", "span": span}],
            "cases": [{"reads": [], "writes": [view]}]}


def test_a_register_view_needs_the_span_of_its_format():
    state = {"file": {"rows": 8, "lanes": 8, "format": "byte"}}
    formats = {"byte": {"bits": 8}, "half": {"bits": 16}, "nibble": {"bits": 4}}
    for span, tile in ((1, {}), (2, {"format": "half"}), (1, {"format": "half", "columns": 4}), (1, {"format": "nibble"}),
                       (4, {"format": "half", "columns": 16}), (2, {"rows": 16}), (1, {"rows": 1})):
        check_views(instruction(span, **tile), state, formats)
        with pytest.raises(ValueError, match="its tile needs"):
            check_views(instruction(span + 1, **tile), state, formats)


def test_atlas_refuses_a_packed_view_of_a_pair():
    design = load_design(DESIGNS / "atlas/spec")
    isa = deepcopy(design.isa)
    add = next(row for row in isa["instructions"] if row["id"] == "VADD_BF16")
    add["cases"][0]["writes"][0]["format"] = None
    with pytest.raises(ValueError, match="VADD_BF16: destination has 2 registers, its tile needs 1"):
        replace(design, isa=isa).validate()


def test_block_products_match_their_format_codes():
    isa = load_target(DESIGNS / "mx_gemmini/spec").isa
    products = isa.issue.block_products["COMPUTE_PRELOADED"]
    assert len(products) > 1 and all(isinstance(p, BlockProduct) for p in products)
    select = own.fmt_a, own.fmt_w, own.uselut
    roles = {"formats": select[:2], "table": select[2]}
    for index, product in enumerate(products):
        code, table = product.format.config_code, int(product.format.native is not None)
        IssueRules().reductions("RUN", select=select, cases={(code, code, table): product}, **roles)
        other = products[index - 1].format.config_code
        for wrong in ((other, other, table), (code, other, table), (code, code, 1 - table)):
            with pytest.raises(ValueError, match="disagrees with its formats"):
                IssueRules().reductions("RUN", select=select, cases={wrong: product}, **roles)
        # The selectors can come in any order, share one format field or have no table bit.
        IssueRules().reductions("RUN", select=select[::-1], cases={(table, code, code): product}, **roles)
        IssueRules().reductions("RUN", select=select[:1], cases={(code,): product}, formats=select[:1], table=None)
        with pytest.raises(ValueError, match="disagrees with its formats"):
            IssueRules().reductions("RUN", select=select[::-1], cases={(1 - table, code, code): product}, **roles)
        for missing in ({}, {"formats": select[:2]}, {"formats": (own.fmt_a, own.fmt_a), "table": own.uselut},
                        {"formats": (own.other,), "table": None}):
            with pytest.raises(ValueError, match="names distinct selectors"):
                IssueRules().reductions("RUN", select=select, cases={(code, code, table): product}, **missing)


def test_selected_equations_are_distinct():
    kinds = bits("kind", 0).select(first=0, second=1)
    rules = ScalarArithmetic(Float(e=5, m=10), "nearest_even", ("add",)).lanes
    x, y, z = (Tile("store", value, format="word") for value in (own.x, own.y, own.z))

    class Repeated:
        first = z.write(x + x)
        second = z.write(x + y)

    class Same:
        first = z.write(x + y)
        second = z.write(x + y)

    class Swapped:
        first = z.write(x + Tile("store", own.y, format="word"))
        second = z.write(y + x)

    class Alias:
        first = z.write(x + Tile("store", own.x, format="word"))
        second = z.write(x + y)

    for table, message in ((Repeated, "same operand twice"), (Alias, "same operand twice"),
                           (Same, "same equation"), (Swapped, "same equation")):
        with pytest.raises(ValueError, match=message):
            select_tile(kinds, table, numerics=rules)


def test_a_channel_field_names_every_ring_slot():
    catalog = load_target(DESIGNS / "atlas/spec").isa
    wait = catalog["DMA_WAIT_ANY"]
    IssueRules().wait(wait, ("DMA_LOAD_ANY",), channel="channel", ring_slots=8)
    with pytest.raises(ValueError, match="cannot name 9 slots"):
        IssueRules().wait(wait, ("DMA_LOAD_ANY",), channel="channel", ring_slots=9)


def test_policies_have_no_default():
    for build in (
        lambda: ThreadMath(word=Int(32)),
        lambda: PanelReads(inner="rhs", lhs_release="first"),
        lambda: TileControl("precision", "rows", "columns", "depth"),
        lambda: OuterAccumulator(8, 32, (0,), "add", "row"),
        lambda: WarpControl.barrier(None, None, id_shift=0, drains=()),
    ):
        with pytest.raises(TypeError, match="missing"):
            build()


def test_a_cluster_barrier_covers_every_core():
    (system,), _ = load_systems(DESIGNS / "radiance/spec")
    issuer = system.component("simt")
    for changes in ({"barrier_scope": "core"}, {"max_participants": 8}):
        families = tuple((name, replace(family, block=replace(family.block, **changes))) for name, family in issuer.families)
        other = replace(issuer, families=families)
        cores = tuple(Core(core.name, tuple(other if c is issuer else c for c in core.components)) for core in system.cores)
        with pytest.raises(ValueError, match="does not cover every warp"):
            replace(system, cores=cores)


def test_words_are_distinct_across_tables():
    from merlin.contracts.isa.encoding import validate_modes

    design = load_design(DESIGNS / "rvv/spec")
    modes = deepcopy(design.isa["instructions"])
    validate_modes(modes)
    multiply, fold = (next(row for row in modes if row["id"] == name) for name in ("VMUL_VV", "VREDSUM_VS"))
    multiply["match"] = fold["match"]
    with pytest.raises(ValueError, match="overlapping instruction"):
        validate_modes(modes)


def test_a_field_holds_its_maximum():
    bits("count", 3, 0, maximum=15)
    with pytest.raises(ValueError, match="4 bits cannot hold 16"):
        bits("count", 3, 0, maximum=16)


def test_the_loop_keeps_the_operand_that_the_array_holds():
    from merlin.contracts.formulas import Symbols
    from merlin.contracts.isa.matrix import Matmul
    from merlin.contracts.isa.traversal import ProductStages

    v = Symbols()
    for design, tile in (("gemmini", v.mesh_dim), ("mx_gemmini", v.DIM)):
        stages = ProductStages.resident(load_target(DESIGNS / design / "spec").isa)
        assert stages.resident_operand == "rhs"
        domain = Matmul(v.I, v.J, v.K, tile=tile, stationary="rhs", offset_limit=v.limit).grid.domain
        stages.stationary(domain, "rhs")
        with pytest.raises(ValueError, match="the array keeps rhs, the loop says lhs"):
            stages.stationary(domain, "lhs")


def test_the_resident_launch_lies_inside_the_local_footprint():
    """MX states the launch of a resident product and, separately, the footprint rule that must cover it."""
    design = Assembly("examples.designs.mx_gemmini.spec")
    loop = design.isa.LoopWS
    values = design.command_binding()["hardware_loops"]["LOOP_WS"]["values"]

    def evaluate(text, known):
        names = set(re.findall(r"[A-Za-z_][\w.]*", text))
        return Expr(text, names)({name: known.get(name) for name in names})

    def covered(launch):
        skips = {name: evaluate(text, launch) for name, text in values.items() if name.startswith("skip_")}
        known = launch | skips
        # One false term makes the rule false, even while the sizes are unknown.
        return evaluate(str(loop.local), known | {"executes": evaluate(values["executes"], known)}) != 0

    launch = dict(loop.resident_launch)
    assert covered(launch)
    for change in ({"resadd": 1}, {"spad_only": 0}, {"skip_stages": 0}, {"skip_stages": launch["skip_stages"] | 8}):
        assert not covered(launch | change)


@pytest.mark.parametrize("index,message", [
    (["this", "rs1"], "rs1 selects"), (["+", ["this", "rs1"], 1], "no effect uses destination"), (0, "no effect uses destination"),
])
def test_an_effect_uses_the_register_operands_of_its_instruction(index, message):
    """Atlas VLOAD writes the matrix register named by its destination."""
    design = load_design(DESIGNS / "atlas/spec")
    load = next(row for row in design.isa["instructions"] if row["id"] == "VLOAD")
    write, = load["cases"][0]["writes"]
    write["at"] = ["+", write["at"], 1]
    check_views(load, design.isa["state"], design.numerics["formats"])
    write["at"] = index
    with pytest.raises(ValueError, match=message):
        check_views(load, design.isa["state"], design.numerics["formats"])


@pytest.mark.parametrize("name,change,message", [
    ("VEXP", lambda reads: reads * 2, "exp takes 1 operands, not 2"),
    ("VADD_BF16", lambda reads: [*reads, reads[0]], "add takes 2 operands, not 3"),
    ("VMATPUSH_AFP8_MXU0", lambda reads: reads[:1], "widen takes 2 operands, not 1"),
    ("VMATPUSH_AFP8_MXU0", lambda reads: reads[::-1], "lanes first"),
    ("VMATPUSH_AFP8_MXU0", lambda reads: [reads[0], 300], "a parameter that fits"),
])
def test_an_operation_takes_the_operands_of_its_arithmetic(name, change, message):
    design = load_design(DESIGNS / "atlas/spec")
    case, = next(row for row in design.isa["instructions"] if row["id"] == name)["cases"]
    case["reads"] = change(case["reads"])
    with pytest.raises(ValueError, match=message):
        design.validate()


def test_a_saturating_sum_takes_two_operands():
    rule, tile = {"operations": ["saturating_sum"], "rounding": "exact"}, {"memory": "file"}
    _check_operands({}, "SUM", {"numerical": rule, "reads": [tile, tile]})
    for count in (1, 3):
        with pytest.raises(ValueError, match="saturating_sum takes 2 operands"):
            _check_operands({}, "SUM", {"numerical": rule, "reads": [tile] * count})


def test_conversions_to_two_formats_are_two_equations():
    x = Tile("store", own.x)
    keys = {equation_key(Tile("store", own.z).write(rescale(x, own.f, to=to))) for to in ("i8", "i16", "i8")}
    assert len(keys) == 2
    with pytest.raises(TypeError, match="one number"):
        rescale(own.f, x, to="i8")


def test_a_tile_word_differs_from_every_word_of_its_core():
    (system,), _ = load_systems(DESIGNS / "kodiak/spec")
    vector, matrix = system.component("vector"), system.component("matrix")
    unit = matrix.tile.unit
    Core("hart", (vector, matrix))
    update = replace(unit.encoding.update, base=0x02000057)  # the unmasked VADD_VV
    changed = replace(unit, encoding=replace(unit.encoding, update=update))
    for other in (Component.outer("matrix", vector, changed, unresolved=matrix.unresolved), replace(matrix, role="second")):
        with pytest.raises(ValueError, match="repeats another instruction word"):
            Core("hart", (vector, other) if other.role == "matrix" else (vector, matrix, other))


def test_row_writes_are_stated():
    with pytest.raises(TypeError, match="track_last"):
        RowWrites(return_stages=1, reserved_registers=None)


def test_the_slot_selector_names_every_slot():
    from examples.designs.iris.spec.sys import Instructions

    def unit(selector):
        return OuterAccumulator.encoded(
            Instructions, operand_bits=8, accumulator_bits=32, slots=(0, 1, 2, 3), depth=4, operand_registers=8,
            issue=TileIssue.VECTOR_COLUMNS, overflow="wrap", writes_on_width_change=2, selector_slot=selector,
            signed=(3, 1 << 8), readout=(1, 2 << 3),
        )

    assert unit(bits("slot", 30, 29)).slots == (0, 1, 2, 3)
    with pytest.raises(ValueError, match="cannot name every accumulator slot"):
        unit(bits("slot", 30, 30))
