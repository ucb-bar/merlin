"""Scalable integer instructions have different obligations from a fixed-size SIMD view."""

from dataclasses import replace
from fractions import Fraction

import pytest

from examples.designs.rvv.spec.config import RVV, RvvConfig
from examples.designs.rvv.spec.isa import RvvISA
from examples.designs.rvv.spec.isa_encoding import RvvEncoding
from merlin.contracts import load_design
from merlin.contracts.hardware.families import describe, read_family
from merlin.contracts.hardware.lanes import ScalableVector
from merlin.contracts.hardware.strips import IllegalMode, StripControl
from merlin.contracts.isa.encoding import decode, encode
from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.rv32 import (
    Commands,
    Format,
    InstructionCatalog,
    InstructionForm,
    RegisterBankEncoding,
)
from merlin.contracts.isa.vector_memory import TransferBinding
from merlin.contracts.isa.vector_ops import Lane, VectorBinding

CONTROL = RvvEncoding.vtype


def test_descriptions_match_every_selector_in_declared_decode_order():
    form = InstructionForm(0x0B, selectors=(bits("op", 8, 7), bits("kind", 10, 9)))
    with pytest.raises(ValueError):
        form.table(SET=(1,))
    commands = form.table(SET=(1, 0), CLEAR=(2, 0))
    assert commands.selectors["CLEAR"] == {"op": 2, "kind": 0}
    catalog = InstructionCatalog()
    with pytest.raises(ValueError, match="unmatched effects"):
        catalog.family(commands, SET="Set bit.")
    catalog.family(commands, CLEAR="Clear bit.", SET="Set bit.")
    assert [i.name for i in catalog.instructions] == ["CLEAR", "SET"]


def test_all_type_bits_and_fractional_edge():
    assert read_family(describe(RVV)) == RVV
    accepted = {}
    for raw in range(1 << 11):
        try:
            sew, lmul, ta, ma = CONTROL.decode(raw)
        except IllegalMode:
            continue
        assert CONTROL.encode(sew, lmul, tails=ta, masked=ma) == raw
        accepted[raw] = (sew, lmul, ta, ma)
    expected = {
        w << 3 | (g & 7) | t << 6 | m << 7: (8 << w, Fraction(2) ** g, bool(t), bool(m))
        for w in range(4) for g in range(w - 3, 4) for t in (0, 1) for m in (0, 1)
    }
    assert len(accepted) == 88
    assert accepted == expected
    with pytest.raises(IllegalMode):
        RVV.mode(register_bits=256, element_bits=16, group=Fraction(1, 8))


def test_other_engine_field_order_and_width_constraints():
    control = StripControl(
        width=bits("size", 1, 0), group=bits("scale", 5, 4),
        tails=bits("tail", 3), masked=bits("masked", 2),
        minimum_bits=16, maximum_bits=32, mask_register=7, restart=True,
    )
    engine = ScalableVector(8, control=control)
    assert read_family(describe(engine)) == engine
    assert control.decode(0b110100) == (16, Fraction(1, 2), False, True)
    with pytest.raises(IllegalMode):
        control.decode(0b110101)
    with pytest.raises(ValueError, match="overlapping"):
        replace(control, tails=bits("conflict", 4))
    with pytest.raises(ValueError, match="register file"):
        replace(engine, registers=4)
    with pytest.raises(ValueError):
        control.encode(16, True)


def test_live_vector_fields_order_and_arithmetic_width():
    modes = RvvISA().build()
    assert len(modes) == 61
    for mode in modes:
        if "vector_transfer" in mode:
            TransferBinding.read(mode)
        else:
            VectorBinding.read(mode)
    fields = {"vd": 8, "vs2": 12, "vs1": 4, "vm": 0}
    assert decode(modes, encode(modes, "VSUB_VV", fields)) == ("VSUB_VV", fields)
    assert RvvConfig(vl=7).vl == 7
    assert RvvConfig(vl=1, sew=32).sew == 32


def test_vector_fields_and_engine_disagreement_refused():
    design = load_design("examples/designs/rvv/spec")
    engine = design.software["dataflow"]["families"]["vector"]
    engine["registers"] = 16
    with pytest.raises(ValueError, match="exceeds the bank"):
        design.validate()
    engine["registers"] = 32
    row = next(m for m in design.isa["instructions"] if m["id"] == "VSUB_VV")
    row["vector_operation"]["function"]["word"] = "add"
    with pytest.raises(ValueError, match="vector equation"):
        design.validate()
    row["vector_operation"]["function"]["word"] = "sub"
    row["register_operands"][1:] = row["register_operands"][1:][::-1]
    with pytest.raises(ValueError, match="register fields"):
        design.validate()
    row["vector_operation"]["bypass"] = "vs1"
    with pytest.raises(ValueError, match="bypass"):
        design.validate()


def test_lane_equation_uses_the_declared_register_order():
    bank = RegisterBankEncoding("samples", count=8)
    out = bank.write(9, 7, name="out")
    x = bank.read(17, 15, name="signal")
    y = bank.read(22, 20, name="baseline")
    mask = bits("all", 24)
    form = InstructionForm(0x0B, (out, x, y, mask), (bits("function", 14, 12),))
    codes = Commands.by(form, "function", DIFFERENCE=3)
    catalog = InstructionCatalog()
    class Samples:
        DIFFERENCE = Lane(out).write(Lane(x) - Lane(y))

    catalog.equations(Samples, codes, bypass=mask)
    result = VectorBinding.read(catalog.build()[0])
    assert result.ports.sources == ("signal", "baseline")
    assert result.rule.record()["function"] == {"word": "sub"}
    with pytest.raises(ValueError, match="source order"):
        catalog.vector_arithmetic(codes, bypass=mask, DIFFERENCE=Lane(out).write(Lane(y) - Lane(x)))


def test_scalar_controls_keep_their_encoded_operands():
    from merlin.contracts.isa.lane_memory import LaneFence
    from merlin.contracts.isa.lane_ops import WarpOp
    from merlin.contracts.isa.vector_ops import set_length

    bank = RegisterBankEncoding("words", count=8, hardwired_zero=True)
    dst, count = bank.write(9, 7, name="result"), bank.read(17, 15, name="count")
    mode = bits("type_bits", 25, 20)
    kind = bits("kind", 12, 10)

    class Controls:
        CONFIGURE = set_length(dst, count, mode)
        MASK = WarpOp.ACTIVE
        DRAIN = LaneFence(("buffer",))

    form = InstructionForm(0x0B, (dst, count, mode), (kind,), width=64)
    setup = form.select(CONFIGURE=0)
    status = form.with_operands(dst).select(MASK=1)
    fence = form.with_operands().select(DRAIN=2)
    catalog = InstructionCatalog()
    with pytest.raises(ValueError, match="fixed selector"):
        replace(form, fixed=(("kind", 1),)).select(kind=2, DRAIN=2)
    with pytest.raises(ValueError, match="encoded operands"):
        catalog.equations(Controls, replace(setup, form=form.with_operands(dst, mode, count)), status, fence)
    with pytest.raises(ValueError, match="invalid lane fence"):
        catalog.equations(Controls, setup, status, replace(fence, form=form.with_operands(count)))
    catalog.equations(Controls, setup, status, fence)
    length, mask, drain = catalog.build()
    assert VectorBinding.read(length).ports.sources == ("count",)
    assert WarpOp.read(mask) == WarpOp.ACTIVE
    assert LaneFence.read(drain).drains == ("buffer",)


def test_tile_equation_binds_direct_sources_in_order():
    from merlin.contracts.isa.operands import Tile, own

    bank = RegisterBankEncoding("samples", count=8)
    ports = bank.write(9, 7, name="out"), bank.read(17, 15, name="signal"), bank.read(22, 20, name="baseline")
    codes = Format(0x0B, ports, function=bits("function", 14, 12)).select(DIFFERENCE=3)
    out = Tile("samples", own.out)
    signal, baseline = Tile("samples", own.signal), Tile("samples", own.baseline)

    class Filter:
        DIFFERENCE = out.write(signal - baseline, "Remove the baseline.")

    catalog = InstructionCatalog()
    rules = {"sub": {"rule": "subtract"}}
    with pytest.raises(ValueError, match="operand order"):
        catalog.tile_equations(Filter, codes, numerics=rules, operands={"DIFFERENCE": (ports[0], ports[2], ports[1])})
    with pytest.raises(ValueError, match="missing numerical"):
        catalog.tile_equations(Filter, codes, numerics={})
    assert catalog.tile_equations(Filter, codes, numerics=rules) == {"DIFFERENCE": "sub"}
    row, = catalog.build()
    case, = row["cases"]
    assert [read["at"] for read in case["reads"]] == [["this", "signal"], ["this", "baseline"]]
    assert case["numerical"] == rules["sub"]


def test_selected_tile_uses_encoding_order_and_leaves_other_codes_undescribed():
    from merlin.contracts.isa.operands import Tile, describe, select_tile
    from merlin.contracts.numerics.declarations import Float, ScalarArithmetic

    port = ScalarArithmetic(Float(e=5, m=10), "nearest_even", ("multiply", "add"))
    rules = port.lanes(muls="multiply", adds="add")
    codes = ("GAIN", "RESERVED", "OFFSET")

    def adjust(mode, level):
        pixels = Tile("image")

        class Filter:
            OFFSET = pixels.write(pixels + level, "Shift intensity.")
            GAIN = pixels.write(pixels * level, "Scale intensity.")

        select_tile(mode, codes, Filter, numerics=rules)

    cases, forbidden = describe(adjust)
    assert not forbidden
    assert [(c["when"][-1][0][-1], c["op"]) for c in cases] == [(0, "muls"), (2, "adds")]
    assert [c["numerical"]["operations"] for c in cases] == [["multiply"], ["add"]]
    with pytest.raises(ValueError, match="one lane rule"):
        port.lanes(muls="multiply")
    codes = ("GAIN", "RESERVED")
    with pytest.raises(ValueError, match="matching selectors"):
        describe(adjust)


def test_independent_lane_access_table():
    from merlin.contracts.isa.lane_memory import AccessType, LaneMemory, LaneSpace
    from merlin.contracts.isa.lane_ops import WarpControl
    from merlin.contracts.isa.rv32 import signed

    bank = RegisterBankEncoding("samples", count=8)
    dst = bank.write(9, 7, name="sample")
    ptr = bank.read(17, 15, name="pointer")
    step = signed("step", bits("low", 28, 20))
    stream = LaneMemory(LaneSpace("stream", base="pointer", bits=32))
    family = Format(0x0B, (dst, ptr, step), kind=bits("kind", 12), size=bits("size", 14, 13))
    load = family.select(kind=1, FETCH=2)
    mask = Commands.by(InstructionForm(0x2B, (ptr,), (bits("action", 12),)), "action", RESUME=0)

    class Device:
        FETCH = dst.write(stream.load(ptr + step, AccessType.I16))
        RESUME = WarpControl.join(ptr)

    isa = InstructionCatalog()
    isa.equations(Device, load, mask)
    fetch, resume = isa.build()
    assert fetch["lane_transfer"]["signed"] and resume["mask_control"] == "join"
    with pytest.raises(ValueError, match="encoded operands"):
        isa.equations(Device, replace(load, form=load.form.with_operands(dst, ptr)), mask)
    with pytest.raises(ValueError, match="selector"):
        family.select(FETCH=1)

    bind = InstructionCatalog().family(mask).instruction()

    @bind
    def RESUME():
        "Resume sampling."

    assert RESUME.name == "RESUME"
    with pytest.raises(ValueError, match="no instruction named"):
        bind(lambda: None)
