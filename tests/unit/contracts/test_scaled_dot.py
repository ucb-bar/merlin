"""An independent six-lane dot and the public precision profiles."""

from dataclasses import replace

import pytest

from merlin.contracts.numerics.blocks import (
    E8M0,
    BlockScale,
    PackedFormat,
    PackedLayout,
)
from merlin.contracts.numerics.declarations import BinaryFloat, Float
from merlin.contracts.numerics.scaled import (
    BlockProduct,
    LanePrecision,
    LaneSchedule,
    ScaledDot,
    Truncate,
    first,
    next_,
    remaining,
)


def test_unequal_lane_groups_and_unavailable_modes():
    byte = BinaryFloat("e5m2", 5, 2, 15)
    result = BinaryFloat("fp16.raw", 5, 10, 15)
    layout = PackedLayout(activation="columns", weight="rows")
    source = PackedFormat("byte", byte, 5, 1, (6,), layout)
    product = BlockProduct("dot", source, Truncate(2, flush_below_exp=-8), "example_dot", "External reference")
    scales = BlockScale(elements=12, bias=127, minimum_absmax=2.0**-16, nonfinite_code=255)
    lanes = LaneSchedule((6,), ((2, 4, 3), (3, 5, 6)))
    precision = LanePrecision(first(2, Float(e=4, m=3)), next_(3, Float(e=5, m=6)), remaining(result))
    assert precision.schedule(6, accumulator=result) == lanes
    with pytest.raises(ValueError, match="bias"):
        LanePrecision(first(1, replace(byte, bias=0)), remaining(result))
    assert E8M0(block=12, minimum_absmax=2.0**-16) == scales
    with pytest.raises(ValueError, match="remaining"):
        precision.schedule(6, accumulator=byte)
    arithmetic = ScaledDot(accumulator=result, scale=scales, direct=product, lanes=(lanes,))
    assert replace(arithmetic, intermediate=byte).intermediate == byte
    with pytest.raises(ValueError, match="bias"):
        replace(arithmetic, intermediate=replace(byte, bias=0))
    contract = arithmetic.contract("test", 6, source, vector=result, lane_bits=16, extra_formats={}, zero_seed=(product,))
    assert contract["formats"]["operand"] == byte.record()
    assert contract["formats"]["fp16"] == result.record()
    assert contract["formats"]["lane_storage"] == {"kind": "unsigned_integer", "bits": 16}
    assert contract["policy"]["initial_accumulator"] == {"dot": "zero"}
    assert contract["reductions"] == arithmetic.reductions()
    with pytest.raises(ValueError, match="distinct"):
        arithmetic.contract("test", 6, source, vector=result, lane_bits=16, extra_formats={},
                            zero_seed=(replace(product, name="other"),))
    with pytest.raises(TypeError, match="numerical format"):
        arithmetic.contract("test", 6, source, vector=result, lane_bits=16, extra_formats={"in": "half"})
    with pytest.raises(ValueError, match="narrower"):
        arithmetic.contract("test", 6, source, vector=result, lane_bits=15, extra_formats={})
    for collision in ("operand", "lane_storage", "fp16"):
        with pytest.raises(ValueError, match="overwrite"):
            arithmetic.contract("test", 6, source, vector=result, lane_bits=16, extra_formats={collision: byte})
    policy = arithmetic.policy(6, source, vector=result)
    assert policy["lane_precision_by_mesh"]["6"] == [[4, 3]] * 2 + [[5, 6]] * 3 + [[5, 10]]
    assert policy["scale_block"] == policy["operand_scale"]["elements"] == 12
    assert "optional_scale_codecs" not in policy
    assert "moe_expert_formats" not in policy
    assert "mixed_k_mask" not in policy
    assert (
        arithmetic.reductions()["dot"]["policy"]["product"] == "truncate_to_2_fraction_bits_flush_below_2pow_minus8"
    )
    with pytest.raises(ValueError, match="mesh"):
        arithmetic.policy(8, source, vector=result)
    with pytest.raises(ValueError, match="last lane"):
        replace(arithmetic, lanes=(LaneSchedule((6,), ((6, 4, 3),)),))
    with pytest.raises(ValueError, match="one lane schedule"):
        replace(arithmetic, lanes=(lanes, lanes))
    with pytest.raises(ValueError, match="unknown projection"):
        arithmetic.select("missing")
    with pytest.raises(ValueError, match="saturation"):
        Truncate(2, saturate=0)


def test_projection_selection_and_precision_boundaries():
    from examples.designs.mx_gemmini.spec import nums

    for fmt in nums.DOT.formats:
        for width in (4, 8, 16, 32):
            if width not in fmt.decoder_meshes:
                with pytest.raises(ValueError, match="mesh"):
                    nums.numerics(width, fmt)
                continue
            contract = nums.numerics(width, fmt)
            for reduction in contract["reductions"].values():
                for key in ("operand", "partial_sum", "accumulator", "result"):
                    assert reduction[key] in contract["formats"]
            policy = contract["policy"]
            assert policy["selected_projection"] == fmt.name
            assert policy["host_packing"] == fmt.packing.equations()
            assert policy["moe_fp4_weight_scale"]["exponent_shift"] == 2
            assert policy["operand_scale"]["exponent_shift"] == 0
            prefix = [[4, 4]] * 8 + [[4, 5]] * 2 + [[4, 6]] * 5 if width >= 16 else []
            assert policy["lane_precision_by_mesh"][str(width)] == prefix + [[8, 7]] * (width - len(prefix))
