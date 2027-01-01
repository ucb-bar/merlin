"""Small independent hardware declarations test the shared authoring primitives."""

from dataclasses import replace
from itertools import product

import pytest

from merlin.contracts.formulas import Symbols
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.operands import InstructionCase, own
from merlin.contracts.isa.projections import BlockOutputs
from merlin.contracts.isa.registers import VectorTransfer
from merlin.contracts.isa.rocc import Form, Instruction, SourceRegisters, bits, word
from merlin.contracts.isa.spatial import WindowAxis
from merlin.contracts.isa.traffic import Traffic
from merlin.contracts.isa.traversal import Launches
from merlin.contracts.numerics.blocks import BlockScale, PackedLayout

v = Symbols()


def test_command_views_keep_missing_and_empty_effects_distinct():
    isa = [Instruction(name, word(0x2B), i, []) for i, name in enumerate(("GET", "WAIT", "PUT"))]
    port = Traffic(isa, {"read": "GET"})
    port.add("load", "read", reads={"bytes": 12})
    port.add("sync", "WAIT", local={})
    port.add("store", "PUT", writes={"bytes": 8})
    views = port.views(Launches({}, {}))
    assert views["effects"] == {"WAIT": {}}
    assert views["reads"] == {"read": {"bytes": 12}}
    assert views["writes"] == {"PUT": {"bytes": 8}}
    for name in ("GET", "MISSING"):
        with pytest.raises(ValueError, match="unknown or repeated"):
            port.add("load", name)


def test_selector_inference_checks_missing_minterms():
    variants = tuple(InstructionCase([]) for _ in range(4))
    for case, (dense, tile) in zip(variants, product((False, True), repeat=2), strict=True):
        case.conditions = [(own.dense, dense), (own.tile, tile)]
        case.block = {"packing": 1 + dense, "tile": 4 if tile else None, "row_step": 4}
    block = BlockOutputs(v.x, v.y, v.scale, v.m, v.n, 8, 1, 32, variants, source_format="short")
    args = {"memory": "ram", "group": v.group, "width": v.width}
    effect = block.local(**args)
    assert "bytes.short" in str(effect["reads"][0]["rows"])
    with pytest.raises(ValueError, match="input format"):
        replace(block, source_format=None).local(**args)
    rows = Expr(str(effect["writes"][0]["rows"]), {"m", "n", "width", "dense"})
    assert [rows({"m": 4, "n": 8, "width": 4, "dense": i}) for i in (0, 1)] == [8, 4]
    with pytest.raises(ValueError, match="guard"):
        replace(block, variants=variants[1:]).local(**args)
    registers = SourceRegisters(rs1=(bits("dense", 1, 0), bits("tile", 2)))
    form = Form("pack", "Pack rows", registers, cases=variants)
    with pytest.raises(ValueError, match="Boolean"):
        BlockOutputs.from_command(Instruction("PACK", word(0x0B), 0, [form]), elements=8)


def test_interleaved_storage_and_shared_exponent():
    packed = PackedLayout(activation="rows", weight="columns")
    assert packed.offset("activation", 3, 4, pitch=9, density=2) == (13, 4)
    assert packed.offset("weight", 3, 4, pitch=9, density=2) == (29, 0)
    with pytest.raises(ValueError, match="outside"):
        packed.offset("activation", 0, 9, pitch=9, density=2)
    scale = BlockScale(elements=3, bias=7, minimum_absmax=0.125, nonfinite_code=15)
    assert scale.encode([0, -9, 1]) == 10
    assert scale.encode([1, float("inf"), 0]) == 15


def test_window_visits_nonzero_taps_in_an_expanded_image():
    """An expanded image holds a sample at every second position, so a tap reaches the outputs of one parity."""
    window = WindowAxis(v.outputs, v.taps, v.pad, v.tail)
    counts = [Expr(str(n), {"outputs", "pad", "expanded"}) for n in window.visits(v.expanded, v.outputs)]
    for outputs, pad, tap in product(range(1, 8), range(4), range(2)):
        expected = sum((i - pad - tap) % 2 == 0 for i in range(outputs))
        assert counts[tap]({"outputs": outputs, "pad": pad, "expanded": 1}) == expected
        assert counts[tap]({"outputs": outputs, "pad": pad, "expanded": 0}) == outputs
    with pytest.raises(ValueError, match="lanes"):
        window.visits(v.expanded, v.outputs, 0)


def test_aligned_rows_must_fit_one_bank():
    port = VectorTransfer(
        memory="lines", row=v.start, rows=v.count, row_bytes=v.width, capacity=v.capacity, bank_rows=v.bank
    )
    effects = {"FETCH": {}, "SEND": {}}
    port.bind(effects, load="FETCH", store="SEND")
    fits = Expr(str(effects["FETCH"]["requires"]), {"start", "count", "capacity", "bank"})
    assert [fits({"start": i, "count": 4, "capacity": 18, "bank": 6}) for i in (0, 1, 4, 8, 12, 16)] == [
        1,
        0,
        0,
        1,
        1,
        0,
    ]
    with pytest.raises(ValueError, match="distinct"):
        port.bind(effects, load="SEND", store="SEND")


def test_block_overwrites_require_a_prior_read_in_each_monotone_walk():
    from merlin.contracts.isa.blocks import BlockWalk

    for packing, tile, groups in product((1, 2), (None, 4), (1, 2, 4)):
        walk = BlockWalk(8, 8 * groups, 8, 2, 4, packing, tile)
        # Independent row trace. One input occupies four rows and each output occupies two.
        points = list(product(range(8), range(groups)))
        for offset in range(-40, 128, 2):
            safe = True
            for sequence in (points, sorted(points, key=lambda p: p[::-1])):
                written = set()
                for r, b in sequence:
                    source = 4 * (r * groups + b)
                    if written.intersection(range(source, source + 4)):
                        safe = False
                    row = r // packing
                    for col in range(2 * b, 2 * b + 2):
                        at = row * 2 * groups + col
                        if tile:
                            at = (row // 4 * 2 * groups + col) * 4 + row % 4
                        written.add(offset + at)
            assert (walk.conflict(40, 40 + offset) is None) == safe


def test_malformed_block_geometry_fails_before_traversal():
    from merlin.contracts.isa.blocks import BlockWalk

    with pytest.raises(ValueError, match="storage row"):
        BlockWalk(8, 128, 32, 8, 16, 2, 8)
    with pytest.raises(ValueError, match="whole storage"):
        BlockWalk(32, 31, 32, 8, 16, 1, None)


def test_row_bands_leave_tail_holes_in_physical_storage():
    from merlin.contracts.isa.access import RowBands

    for height, cols, pitch in product(range(1, 22), range(1, 9), (1, 2, 4, 8, 16)):
        layout = RowBands(height, cols, pitch)
        by_position = [layout.offset(i) for i in range(height * cols)]
        by_band = [row for lo, hi in layout.intervals() for row in range(lo, hi)]
        assert sorted(by_position) == by_band
        assert len(set(by_band)) == height * cols and max(by_band) < layout.capacity
        if height % pitch:
            assert layout.capacity - len(by_band) == cols * (pitch - height % pitch)
