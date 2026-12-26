"""Numerical declarations retain explicit arithmetic and representation boundaries."""

import pytest

from merlin.contracts.numerics.declarations import BinaryFloat, external_reduction, lane


def test_binary_layout_includes_sign():
    custom = BinaryFloat("compact", exponent_bits=5, fraction_bits=4, bias=15)
    assert custom.bits == custom.record()["bits"] == 10
    with pytest.raises(ValueError, match="field widths"):
        BinaryFloat("invalid", exponent_bits=0, fraction_bits=4, bias=0)


def test_lane_and_reduction_boundaries():
    assert lane("clip", format="half", nan=0)["nan"] == 0
    with pytest.raises(ValueError, match="reason"):
        external_reduction(unsupported=" ")
