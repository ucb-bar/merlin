"""Independent example with different pixel, output and input grouping."""

from dataclasses import replace

import pytest

from merlin.contracts.formulas import Formula
from merlin.contracts.isa.effect_expression import Expr
from merlin.contracts.isa.equations import Bytes, PairedRows, Rows
from merlin.contracts.isa.raster import FilterSweep, Raster, clipped_span
from merlin.contracts.isa.spatial import FilterTile, SpatialTile, WindowAxis


def number(value):
    return Expr(str(value), set())({})


def test_asymmetric_raster_tail_and_pair_starts():
    n = Formula.constant
    tile = SpatialTile(n(2), n(3), n(7), n(11))
    image = Raster(tile, (n(5), n(9)), Bytes(16), pixels=n(3), channels=n(4))
    offsets = [
        (b * 45 + y * 9 + x) * 16 + c
        for b in range(2)
        for y in range(3)
        for x in range(0, 7, 3)
        for c in range(0, 11, 4)
    ]
    assert number(image.visits(n(1), channels=n(4))) == len(offsets)
    assert number(image.last.value) == max(offsets)
    port = PairedRows(split=n(1), width=Bytes(4), pitch=Bytes(32), offset=Bytes(16), second_when=n(1))
    body, tail, second, last = image.paired("raster", n(32), port, tail="edge", remainder=image.tail)
    assert [number(r["address"]) for r in (body, tail, second, last)] == [
        32,
        128,
        48,
        144,
    ]
    assert number(body["repeat"][-1][0]) == 3
    assert number(second["repeat"][-1][0]) == 2
    assert number(tail["rows"]) == 1 and number(last["rows"]) == 0
    with pytest.raises(TypeError, match="byte pitch"):
        replace(image, pitch=Rows(16))


def test_clipped_dilated_input_and_filter_groups():
    n = Formula.constant
    axis = WindowAxis(n(4), n(3), n(1), n(2))
    assert number(clipped_span(axis, n(2), n(3))) == 11
    tile = FilterTile(n(2), n(5), n(7), n(11))
    kernel = FilterSweep(tile, (n(5), n(7), n(16)), Bytes(2), lanes=n(3))
    assert number(kernel.groups(n(4), taps=n(2))) == 3 * 2 * 3 * 3
    assert number(kernel.dense("full", n(0)).width.value) == 22
    small = kernel.depthwise("diagonal", n(0), outputs=n(4))
    assert number(small.width.value) == 8 and number(small.rows.value) == 3
    with pytest.raises(ValueError, match="filter width"):
        replace(kernel, inner=(n(5), n(4)))
