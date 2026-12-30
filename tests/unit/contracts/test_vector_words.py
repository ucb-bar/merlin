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
from merlin.contracts.isa.vector_memory import TransferBinding
from merlin.contracts.isa.vector_ops import VectorBinding

CONTROL = RvvEncoding.vtype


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
    assert len(modes) == 53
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
