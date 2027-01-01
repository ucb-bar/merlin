"""Independent register and lifecycle checks for vector-fed accumulator tiles."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from merlin.contracts.authored import load_systems
from merlin.contracts.hardware.components import Component, Core
from merlin.contracts.hardware.lanes import ScalableVector
from merlin.contracts.hardware.tiles import (
    OuterAccumulator,
    PanelReads,
    RowWrites,
    TileControl,
    TileIssue,
)
from merlin.testgen.qualification.systems import qualify_system
from merlin.testgen.qualification.tiles import qualify_tiles, replay_tile
from merlin.verification.tiles import TileTrace


def system(name):
    return load_systems(Path("examples/designs") / name / "spec")[0][0]


def geometry(name):
    return system(name).component("matrix").tile


def test_outer_product_names_and_effects_are_independent():
    from merlin.contracts.isa.fields import bits
    from merlin.contracts.isa.tile_words import TileOp as tile

    bank, x, y = bits("slot", 4), bits("lhs", 7, 6), bits("rhs", 9, 8)

    class Words:
        CLEAR = tile.zero(1, bank)
        DOT = tile.accumulate_outer(2, bank, x, y)
        GET = tile.read_row(3, bank, x.renamed("index"), y.renamed("vector"))

    def bind(isa, **changes):
        return OuterAccumulator.encoded(
            isa, operand_bits=4, accumulator_bits=16, slots=(0, 1), issue=TileIssue.DECODED, overflow="wrap", **changes)

    unit = bind(Words, mnemonic=str.lower)
    assert unit.commands == ("clear", "dot", "get")
    assert unit.encoding.update.encode(slot=1, lhs=2, rhs=1) == 0x192
    with pytest.raises(ValueError, match="distinct tile effect"):
        bind(type("Duplicate", (), {"X": Words.DOT, "Y": Words.DOT}))
    with pytest.raises(ValueError, match="all tile setters"):
        bind(Words, signed=(1, 2))


def test_panel_groups_follow_the_declared_axis_and_aliases():
    vector = ScalableVector(16).mode(register_bits=128, dlen=32, element_bits=8, active=2)
    unit = OuterAccumulator(8, 32, (0,), "add", "row", zero="reset", issue=TileIssue.DECODED, overflow="wrap",
                            panel_reads=PanelReads(inner="lhs", lhs_release="last", rhs_release="first"))
    tile = unit.bind("file", "groups", vector)
    reads = tile.read_windows(3, 7)
    assert [(g.register, g.group, g.first, g.last, g.protected_through) for g in reads] == [
        (3, i, i, i + 12, i + 12) for i in range(4)
    ] + [(7, i, i * 4, i * 4 + 3, i * 4) for i in range(4)]
    assert len(tile.read_windows(3, 3)) == 4
    assert not any(g.exposed for g in tile.read_windows(3, 3))
    # Two ports clearing early still leave a gap when both read the same register.
    early = replace(unit, panel_reads=PanelReads("rhs", "first", "first")).bind("file", "groups", vector)
    assert [list(g.exposed)[-1] for g in early.read_windows(7, 7)] == [12, 13, 14, 15]
    safe = replace(unit, panel_reads=PanelReads("rhs", "last", "last")).bind("file", "groups", vector)
    assert not any(g.exposed for g in safe.read_windows(7, 3))
    one = unit.bind("file", "groups", replace(vector, dlen=128))
    assert not any(g.exposed for g in one.read_windows(7, 3))
    with pytest.raises(ValueError, match="datapath"):
        unit.bind("file", "groups", replace(vector, dlen=None))
    with pytest.raises(ValueError, match="operand window"):
        tile.read_windows(16, 0)
    with pytest.raises(ValueError, match="first or last"):
        PanelReads("lhs", "unknown", "last")
    with pytest.raises(ValueError, match="fixed"):
        replace(geometry("iris").unit, panel_reads=PanelReads("rhs", "last", "last"))
    with pytest.raises(ValueError, match="unspecified"):
        geometry("iris").read_windows(0, 8)


def test_group_read_claim_has_separate_alias_probe():
    report = qualify_tiles(geometry("kodiak"))
    cases = report["read_intent"]["cases"]
    assert [(c["sources"], c["unprotected_issues"]) for c in cases] == [
        ([0, 0], []), ([0, 1], [1, 3])
    ]
    assert report["row_writeback"]["unreserved_groups"] == list(range(2, 8))
    assert report["row_writeback"]["untracked_groups"] == [7]


def test_independent_narrow_instance_no_family_name():
    mode = ScalableVector(16).mode(register_bits=128, element_bits=8)
    unit = OuterAccumulator(
        operand_bits=8, accumulator_bits=32, slots=(2, 5), depth=2, operand_registers=4,
        control=TileControl("precision", "rows", "columns", "steps", 1),
        zero="clear", update="product", read_row="out", issue=TileIssue.DECODED, overflow="wrap",
    )
    tile = unit.bind("registers", "narrow", replace(mode, active=4))
    assert tile.edge == 16 and tile.operands(5, 2) == (5, 7)
    piped = replace(unit, row_writes=RowWrites(return_stages=1, reserved_registers=None, track_last=True))
    with pytest.raises(ValueError, match="datapath"):
        piped.bind("registers", "narrow", tile.vector)
    groups = piped.bind("registers", "narrow", replace(tile.vector, dlen=64)).write_groups(4, 3, 5)
    assert [(g.register, g.group, g.latency) for g in groups] == [(4, 0, 2), (4, 1, 2), (5, 0, 2)]
    assert all(g.reserved and g.tracked for g in groups)
    a = np.array([[-128, 127, 0], [0, -127, 10], [5, 4, 3]], dtype=np.int8)
    b = np.array([[120], [-128], [-1]], dtype=np.int8)
    actual, case = replay_tile(tile, 5, a, b, None)
    np.testing.assert_array_equal(actual, a.T.astype(np.int32) @ b)
    assert case["accesses"] == {"clear": 1, "product": 2, "out": 3}
    with pytest.raises(ValueError, match="operand window base"):
        tile.operands(6, 1)
    for change in ({"depth": 3}, {"slots": (1, 1)}, {"zero": None}, {"read_row": "clear"}):
        with pytest.raises(ValueError):
            replace(unit, **change)


def test_fixed_width_wrap_and_register_group():
    tile = geometry("kodiak")
    assert tile.edge == 64
    assert tile.row_group(12) == range(12, 16)
    for base in (1, 16, 29):
        with pytest.raises(ValueError):
            tile.row_group(base)
    with pytest.raises(ValueError, match="full physical"):
        tile.equation(63, 64, 1)
    with pytest.raises(ValueError, match="slot"):
        replay_tile(tile, 0, np.zeros((1, 64), np.int8), np.zeros((1, 64), np.int8), None)
    panels = np.full((2, 64), -128, np.int8)
    seed = np.full(64, 2**31 - 1, np.int32)
    actual, case = replay_tile(tile, 1, panels, panels, seed)
    assert np.all(actual == -(2**31) + 32767)
    assert case["accesses"] == {"OPMVINBCAST": 1, "OPMACC": 2, "OPMVOUT": 64}


def test_incomplete_initialization_and_atomic_update():
    trace = TileTrace(geometry("kodiak"))
    dims = {"rows": 64, "columns": 64, "depth": 1}
    trace.configure(trace.output, **dims)
    trace.vectors.write(8, trace.output, list(range(64)))
    trace.load(1, 8, row=0)
    trace.configure(trace.inputs, **dims)
    with pytest.raises(ValueError, match="uninitialized"):
        trace.update(1, 0, 1)
    for i in (0, 1):
        trace.vectors.write(i, trace.inputs, [1] * 64)
    with pytest.raises(ValueError, match="missing accumulator row 1"):
        trace.update(1, 0, 1)
    trace.configure(trace.output, **dims)
    assert trace.read(1, 0, 12) == tuple(range(64))
    assert trace.events[-1].destination == (12, 13, 14, 15)
    with pytest.raises(ValueError, match="no discard"):
        trace.discard()


def test_clamped_type_transition_and_discard():
    tile = geometry("iris")
    trace = TileTrace(tile)
    assert tile.edge == 32 and tile.operands(8, 4) == (8, 10, 12, 14)
    dims = {"rows": 1, "columns": 2, "depth": 3}
    with pytest.raises(ValueError, match="precision transition"):
        trace.configure(trace.inputs, **dims)
    with pytest.raises(ValueError, match="extents"):
        trace.configure(trace.inputs, rows=1, columns=2, depth=5, writes=2)
    trace.configure(trace.inputs, **dims, writes=2)
    for slot in (0, 3):
        trace.zero(slot)
    for k in range(3):
        trace.vectors.write(2 * k, trace.inputs, [128, *([None] * 31)])
        trace.vectors.write(8 + 2 * k, trace.inputs, [1, 255, *([None] * 30)])
    trace.update(3, 0, 8)
    assert trace.events[-1].sources == (0, 2, 4, 8, 10, 12)
    with pytest.raises(ValueError, match="precision"):
        trace.read(3, 0, 16)
    with pytest.raises(ValueError, match="precision transition"):
        trace.configure(trace.output, **dims)
    trace.configure(trace.output, **dims, writes=2)
    assert trace.read(0, 0, 16) == (0, 0)
    assert trace.read(3, 0, 16) == (-384, 384)
    assert trace.vectors.read(16, trace.output)[2:] == (None,) * 30
    trace.configure(trace.inputs, rows=1, columns=1, depth=1, writes=2)
    trace.zero(3)
    trace.update(3, 0, 8)
    trace.configure(trace.output, **dims, writes=2)
    assert trace.read(3, 0, 16) == (-128, 384)
    trace.configure(trace.output, rows=1, columns=3, depth=1)
    with pytest.raises(ValueError, match="missing accumulator"):
        trace.read(3, 0, 16)
    trace.discard()
    trace.configure(trace.output, **dims, writes=2)
    with pytest.raises(ValueError, match="missing accumulator"):
        trace.read(3, 0, 16)


def test_component_requires_the_same_register_geometry_and_control():
    parent = system("kodiak")
    matrix = parent.component("matrix")
    with pytest.raises(ValueError, match="co-located"):
        Core("moved", (matrix, system("iris").cores[0].components[0]))
    with pytest.raises(ValueError, match="derive"):
        replace(matrix, commands=("other",))
    with pytest.raises(ValueError, match="engine"):
        Component.outer("invalid", system("rvv").component("vector"), matrix.tile.unit, unresolved=("test",))
    sources = []
    (s,), _ = load_systems(Path("examples/designs/iris/spec"), components=sources)
    receipt = qualify_system(s, sources)
    assert not receipt["compiler_executed"] and not receipt["device_executed"]
    assert "hart2/matrix" not in receipt["components"]
    matrix = receipt["components"]["hart1/matrix"]["outer_accumulator"]
    assert len(matrix["cases"]) == 8 and not matrix["encoding_checked"]


def test_shared_vector_state_is_checked_again_at_each_issue():
    from merlin.contracts import load_design
    from merlin.contracts.isa.encoding import encode
    from merlin.verification.tiles import VectorIssueError
    from merlin.verification.vector_registers import VectorFile, VectorRegisters

    tile = geometry("kodiak")
    source = load_design("examples/designs/rvv/spec")
    cpu = VectorRegisters(source, register_bits=tile.vector.register_bits)
    with pytest.raises(ValueError, match="live vector state"):
        TileTrace(tile, VectorFile(cpu.engine, cpu.register_bits))
    with pytest.raises(ValueError, match="incompatible vector file"):
        TileTrace(tile, VectorRegisters(source, register_bits=256).vectors)
    trace = TileTrace(tile, cpu.vectors)
    trace.configure(trace.output, rows=64, columns=64, depth=1)
    fields = {"rd": 3, "rs1": 2, "vtype": cpu.control.encode(32, 4)}
    setup = encode(cpu.modes, "VSETVLI", fields)
    cpu.scalars[2] = 0
    cpu.step(setup)
    trace.load(1, 8)
    assert trace.read(1, 0, 0) is None and not trace.events
    assert cpu.vectors.read(0, trace.output) == (None,) * 64
    cpu.scalars[2] = 1
    cpu.step(setup)
    cpu.vectors.write(8, trace.output, list(range(64)))
    trace.load(1, 8)
    cpu.step(encode(cpu.modes, "VSETVLI", {**fields, "vtype": cpu.control.encode(8)}))
    with pytest.raises(VectorIssueError, match="mode"):
        trace.read(1, 0, 0)
    cpu.state.enabled = False
    with pytest.raises(ValueError, match="disabled"):
        cpu.step(setup)
    cpu.state.enabled = True
    cpu.step(setup)
    assert trace.read(1, 63, 0) == tuple(range(64))
    assert len(trace.events) == 2


def test_tile_setters_change_the_next_vector_operation_and_vector_setters_end_tile_mode():
    from merlin.contracts import load_design
    from merlin.contracts.isa.encoding import encode
    from merlin.verification.tiles import VectorIssueError
    from merlin.verification.vector_registers import VectorRegisters

    tile = geometry("iris")
    unit = replace(tile.unit, control=replace(tile.unit.control, columns="set_width"))
    cpu = VectorRegisters(load_design("examples/designs/rvv/spec"), register_bits=tile.vector.register_bits)
    trace = TileTrace(replace(tile, unit=unit), cpu.vectors)
    setup = unit.encoding.setup
    precision = setup.precision.encode(result=0, mode=1, format=2)
    columns = setup.columns.encode(result=5, request=3)
    cpu.step(encode(cpu.modes, "VSETIVLI", {"rd": 5, "avl": 1, "vtype": 0}))
    trace.configure_words(((precision, {1: 1, 2: 16}),) * 2 + ((columns, {3: 3}),))
    assert cpu.setting.instruction == "set_width" and cpu.setting.encoded == 0xD2
    assert cpu.scalars[5] == 3 and 0 not in cpu.scalars
    for reg in (8, 16):
        cpu.vectors.write(reg, trace.output, [255] * tile.edge)
    add = encode(cpu.modes, "VADD_VV", {"vd": 24, "vs2": 8, "vs1": 16, "vm": 1})
    assert cpu.step(add).values[:3] == (510, 510, 510)
    cpu.step(encode(cpu.modes, "VSETIVLI", {"rd": 5, "avl": 3, "vtype": 0xD2}))
    with pytest.raises(VectorIssueError, match="mode"):
        trace.read(0, 0, 0)


def test_signed_setup_and_canonical_tile_words():
    trace = TileTrace(geometry("iris"))
    enc = trace.unit.encoding
    setup = enc.setup
    mode = setup.precision.encode(result=5, mode=1, format=2)
    column = setup.columns.encode(result=5, request=3)
    row = setup.rows.encode(result=5, request=3)
    depth = setup.depth.encode(result=5, request=3)
    transition = ((mode, {1: 3, 2: 256}),) * 2
    extents = ((column, {3: 55}), (row, {3: 1}), (depth, {3: 10}))
    trace.configure_words(transition + extents)
    assert (trace.rows, trace.columns, trace.depth) == (1, 32, 4)
    trace.issue(enc.zero.encode(slot=2), {})
    with pytest.raises(ValueError, match="precision writes"):
        trace.configure_words(((mode, {1: 3, 2: 0}),) * 2 + extents)
    with pytest.raises(ValueError, match="signed tile mode"):
        trace.issue(enc.update.encode(slot=2, lhs=0, rhs=8), {})
    with pytest.raises(ValueError):
        trace.configure_words(transition[:1] + extents)
    with pytest.raises(ValueError):
        trace.issue(enc.read_row.encode(vector=0, index=1), {1: 1 << 31})
    with pytest.raises(ValueError, match="unknown tile word"):
        trace.issue(enc.update.encode(slot=2, lhs=0, rhs=8) ^ 128, {})


def test_tile_pattern_overlap_is_rejected():
    from merlin.contracts.isa.fields import bits
    from merlin.contracts.isa.tile_words import TileWord

    with pytest.raises(ValueError, match="overlapping"):
        TileWord(0, (bits("src", 7, 4), bits("dst", 5, 3)))
    with pytest.raises(ValueError, match="ambiguous"):
        enc = geometry("kodiak").unit.encoding
        replace(enc, write_row=replace(enc.write_row, base=enc.broadcast.base))


def test_broadcast_ignores_scalar_field_without_losing_the_observed_bits():
    from merlin.contracts.isa.fields import bits

    trace = TileTrace(geometry("kodiak"))
    form = trace.unit.encoding.broadcast
    canonical = form.encode(slot=3, vector=8)
    assert canonical == 0xB28061D7
    for rs1 in range(32):
        word = canonical | rs1 << 15
        assert form.encode(**form.decode(word)) == word
    trace.configure(trace.output, rows=64, columns=64, depth=1)
    trace.vectors.write(8, trace.output, list(range(64)))
    trace.issue(form.encode(slot=1, vector=8, index=10), {})
    assert trace.read(1, 63, 12) == tuple(range(64))
    with pytest.raises(ValueError, match="overlapping"):
        replace(form, ignored=(bits("unused", 20, 15),))
    with pytest.raises(ValueError, match="noncanonical"):
        form.decode(canonical ^ (1 << 25))
    with pytest.raises(ValueError, match="invalid tile operand"):
        form.encode(slot=1, vector=8, index=32)
    with pytest.raises(ValueError, match="slot"):
        trace.issue(canonical, {})
