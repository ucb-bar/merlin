"""A six-bit input, ten-bit sum and custom word names expose packing assumptions."""

from dataclasses import replace

import pytest

from merlin.contracts.isa.operands import Tile
from merlin.contracts.numerics.declarations import BinaryFloat, lane
from merlin.contracts.numerics.dot import NarrowDot, Vertical, direct_lanes


def test_dot_derives_bounds_and_preserves_rounding_boundaries():
    dot = NarrowDot(
        operand=BinaryFloat("tiny.raw", 3, 2, 3),
        accumulator=BinaryFloat("sum.raw", 4, 5, 7),
        readout=BinaryFloat("wide.raw", 4, 11, 7),
        max_code=30,
        scale_bits=4,
        pack_exponents=(-2, 3),
    )
    tree = dot.anchored_sum(instruction_k=6, wrap_bits=20, version=1)
    assert tree["operand_dtype"] == "tiny"
    assert tree["encoding"]["admitted_codes"] == [[0, 0], [4, 30], [36, 62]]
    assert tree["encoding"]["finite_max"] == 24
    assert tree["scale"]["exponent"] == [-7, 7]
    assert tree["scale"]["sum"] == [-11, 7]
    assert tree["accumulation"]["overflow"] == "wrap_i20"
    assert tree["accumulation"]["headroom_bits"] == 4
    assert tree["accumulation"]["aligned_fraction_bits"] == 19
    custom = dot.anchored_sum(instruction_k=6, wrap_bits=20, version=1, headroom_bits=2)
    assert custom["accumulation"]["headroom_bits"] == 2
    with pytest.raises(ValueError, match="headroom"):
        dot.anchored_sum(instruction_k=6, wrap_bits=20, version=1, headroom_bits=20)
    assert tree["accumulation"]["continuation"] == "seed_previous_sum"
    assert tree["reduction_cadence"] == "per_instruction"
    step = dot.rounded_mac(flush_subnormals=True, signed_zero=False)
    assert step["reduction_cadence"] == "per_step"
    exact = step["conversion_contract"]["sum_pack_exact"]
    assert exact["sum_fraction_low_zero_bits"] == 3
    assert exact["e4m0_max_finite_code"] == 14
    for value in range(1024):
        assert dot.widen(value) == value * 64
        for scale in range(16):
            exponent = (value // 32) % 16
            normal = 0 < exponent < 15 and scale - 2 <= exponent <= scale + 3
            assert dot.exact_pack(value, scale) == (scale < 15 and (value == 0 or (normal and value % 8 == 0)))
    with pytest.raises(ValueError, match="packed exponents"):
        replace(dot, pack_exponents=(-2, 4))
    with pytest.raises(ValueError, match="widening"):
        replace(dot, readout=dot.accumulator)
    with pytest.raises(ValueError, match="biases"):
        replace(dot, scale_bits=5)
    with pytest.raises(ValueError, match="positive"):
        dot.anchored_sum(instruction_k=0, wrap_bits=20, version=1)


def test_direct_arithmetic_checks_links_and_leaves_orientation_local():
    rules = {"blend": lane("multiply"), "flip": lane("reverse")}
    row = lane("reduce")
    bound = direct_lanes(rules, fused=Vertical("blend", ports="input"), down=Vertical(row))
    assert bound["flip"] == {"rule": "flip"}
    operand = Tile("samples")
    write = operand.write(bound.flip(operand))
    assert write.bind(bound["flip"]).value.numerical == {"rule": "flip"}
    with pytest.raises(ValueError, match="different numerical table"):
        write.bind(bound["flip"].copy())
    with pytest.raises(AttributeError, match="no declared"):
        bound.reverse(operand)
    assert bound["fused"] == {"rule": "blend", "vertical_input": True}
    assert bound["down"] == {**row, "vertical_input": True, "vertical_output": True}
    assert "vertical_input" not in row
    assert direct_lanes(rules)["mul"] == {"rule": "blend"}
    assert "mul" not in direct_lanes(rules, composites=("blend",))
    with pytest.raises(ValueError, match="requires its own primitive"):
        direct_lanes({"mul": lane("reverse")})
    with pytest.raises(ValueError, match="duplicate"):
        direct_lanes(rules, flip="blend")
    with pytest.raises(ValueError, match="unknown"):
        direct_lanes(rules, multiply="wrong")


def test_column_sum_starts_at_positive_zero_and_rounds_only_on_exit():
    import numpy as np

    from merlin.verification.command_stream import Abstained
    from merlin.verification.tile_numerics import evaluate

    # Each addition of 1/512 would round away in BF16. Together they exceed half an ulp.
    x = np.array([[0x8000, 0x3f80]] + 3 * [[0x8000, 0x3b00]], dtype=np.uint16)
    for mode, result in (("truncate", 0x3f80), ("nearest_even", 0x3f81)):
        row = lane("column_sum_f32_sequential", rounding=mode)
        assert evaluate({}, row, [x], x.shape).tolist() == [[0, result]] * len(x)
    with pytest.raises(Abstained, match="rounding"):
        evaluate({}, lane("column_sum_f32_sequential"), [x], x.shape)


def test_group_sum_keeps_subtotals_wide_and_omits_the_tail():
    import numpy as np

    from merlin.contracts.numerics.dot import LaneSequence
    from merlin.verification.command_stream import Abstained
    from merlin.verification.tile_numerics import evaluate, evaluate_rows

    rules = {
        "difference": lane("subtract", rounding="nearest_even", nan=0x7fc0),
        "area": lane("row_sum_f32_tree_broadcast", rounding="nearest_even", nan=0x7fc0),
    }
    blend = LaneSequence("difference", secondary="area")
    bound = direct_lanes(rules, stream=blend)
    # An early BF16 cast would turn 1 + 1/256 into 1 before subtracting 1.
    x = np.array([[0x3f80, 0x3b80], [0xbf80, 0], [0, 0]], dtype=np.uint16)
    y = np.array([[0, 0], [0x3f80, 0]], dtype=np.uint16)
    numerics = {"elementwise": rules}
    out, totals = evaluate_rows(numerics, bound["stream"], [x, y], group=2, broadcast=True)
    assert totals.tolist() == [[0x3b80] * 2]
    assert out[2].tolist() == [0xbf80, 0]
    with pytest.raises(Abstained, match="two destinations"):
        evaluate(numerics, bound["stream"], [x, y], x.shape)
    with pytest.raises(Abstained, match="second source"):
        evaluate_rows(numerics, bound["stream"], [x, y[:1]], group=2, broadcast=True)
    with pytest.raises(ValueError, match="row reduction"):
        direct_lanes(rules, stream=replace(blend, secondary="difference"))
