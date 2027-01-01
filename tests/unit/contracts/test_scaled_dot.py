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
from merlin.contracts.numerics.scaled import BlockProduct, ScaledDot, Truncate


def test_unequal_lane_groups_and_unavailable_modes():
    byte = BinaryFloat("e5m2", 5, 2, 15)
    result = BinaryFloat("fp16.raw", 5, 10, 15)
    layout = PackedLayout(activation="columns", weight="rows")
    source = PackedFormat("byte", byte, 5, 1, (6,), layout)
    product = BlockProduct("dot", source, Truncate(2, flush_below_exp=-8))
    scales = BlockScale(elements=12, bias=127, minimum_absmax=2.0**-16, nonfinite_code=255)
    lanes = (Float(e=4, m=3),) * 2 + (Float(e=5, m=6),) * 3 + (result,)

    def dot(a, b, scale_a, scale_b, old, clip):
        total = 0
        for i, fmt in enumerate(lanes):
            term = clip(a[i] * b[i])
            total = fmt.round(fmt.round(total) + fmt.round(term))
        return result.round(old + result.round(total * scale_a * scale_b))

    arithmetic = ScaledDot(accumulator=result, scale=scales, direct=product, accumulate=dot)
    from merlin.contracts.isa.operands import Tile, own

    x, y = Tile("line"), Tile("filter")
    indices = own.j, own.n, own.channel
    with pytest.raises(ValueError, match="name the scaled product"):
        arithmetic(x, y, scales=indices)
    weighted = replace(arithmetic, operation="weighted")
    result_op = weighted(x, y, scales=indices)
    assert result_op.identity == "weighted" and result_op.reads == (x, y, *indices)
    with pytest.raises(ValueError, match="three scale indices"):
        weighted(x, y, scales=indices[:2])
    valid = lanes
    lanes = (replace(byte, bias=0),) + valid[1:]
    with pytest.raises(ValueError, match="bias"):
        replace(arithmetic)
    lanes = valid
    assert E8M0(block=12, minimum_absmax=2.0**-16) == scales
    with pytest.raises(ValueError, match="expected"):
        replace(arithmetic, accumulator=byte)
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
    lanes = (byte,) * 6
    with pytest.raises(ValueError, match="last lane"):
        replace(arithmetic)
    lanes = valid
    with pytest.raises(ValueError, match="term order"):
        replace(arithmetic, accumulate=lambda a, *args: dot(a[::-1], *args))
    with pytest.raises(ValueError, match="expected"):
        replace(arithmetic, accumulate=lambda a, b, sa, sb, old, clip: dot(a, b, sa, sb, old, lambda x: x))
    with pytest.raises(ValueError, match="unknown projection"):
        arithmetic.select("missing")
    with pytest.raises(ValueError, match="saturation"):
        Truncate(2, saturate=0)


def test_projection_selection_and_precision_boundaries():
    from examples.designs.mx_gemmini.spec import nums

    for fmt in nums.dot.formats:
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
            assert "moe_fp4_weight_scale" not in policy
            assert policy["operand_scale"]["exponent_shift"] == 0
            prefix = [[4, 4]] * 8 + [[4, 5]] * 2 + [[4, 6]] * 5 if width >= 16 else []
            assert policy["lane_precision_by_mesh"][str(width)] == prefix + [[8, 7]] * (width - len(prefix))
