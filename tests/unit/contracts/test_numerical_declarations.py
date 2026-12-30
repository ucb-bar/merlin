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


def test_independent_codebook_with_an_alternate_grid():
    from merlin.contracts.numerics.declarations import LUT, Codebook

    table = LUT(8, 5)
    assert (table.index_bits, table.table_bytes) == (3, 5)
    with pytest.raises(ValueError, match="exhaustive BF16"):
        table.references(magnitude="0" * 64)
    with pytest.raises(ValueError, match="whole bytes"):
        _ = LUT(4, 3).table_bytes
    layout = table.codebook(group_size=4, activation_fit="group", weight_fit="tensor", max_iterations=12)
    assert layout.storage(16) == 20
    assert layout == Codebook.from_record(layout.record())
    for field, value in (("group_size", 3), ("entries", 7), ("weight_fit", "column"), ("max_iterations", False)):
        with pytest.raises(ValueError, match="codebook"):
            Codebook.from_record({**layout.record(), field: value})
    with pytest.raises(ValueError, match="incomplete"):
        layout.storage(15)


def test_binary_layout_round_trip_does_not_infer_a_bias_from_the_name():
    custom = BinaryFloat("small", 3, 4, 2)
    assert BinaryFloat.from_record(custom.record()) == custom
    assert not custom.matches(BinaryFloat("small", 3, 4, 3).record())
    assert custom.matches(BinaryFloat("also_small", 3, 4, 2).record())
    raw = {"kind": "floating", "bits": 8, "name": "e3m4"}
    with pytest.raises(ValueError, match="missing binary"):
        BinaryFloat.from_record(raw)
    with pytest.raises(ValueError, match="storage width"):
        BinaryFloat.from_record({**custom.record(), "bits": 9})
    with pytest.raises(ValueError, match="integer bias"):
        BinaryFloat("small", 3, 4, True)
    with pytest.raises(ValueError, match="missing binary"):
        BinaryFloat.from_record({**raw, "name": "fp8.e4m3.raw"})
