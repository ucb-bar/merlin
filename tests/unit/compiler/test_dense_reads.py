from itertools import product
from math import prod

import pytest
from xdsl.ir.affine import AffineExpr, AffineMap

from merlin.compiler.schedule.dense_reads import repeated_dense_read_period

d = AffineExpr.dimension
z = AffineExpr.constant(0)


@pytest.mark.parametrize("source,logical,exprs,outer", [
    ((6,), (3, 2, 3), (3 * d(1) + d(2),), 0),
    ((2, 1, 3, 4), (2, 5, 3, 4), (d(0), z, d(2), d(3)), 1),
    ((2, 3, 4), (2, 5, 3, 4), (d(0), d(2), d(3)), 1),
])
def test_period_matches_every_dense_address(source, logical, exprs, outer):
    read = AffineMap(len(logical), 0, exprs)
    period = repeated_dense_read_period(source, logical, read, group_rank=outer)
    assert period == prod(source[outer:])
    for i, coord in enumerate(product(*(range(n) for n in logical))):
        actual = sum(n * prod(source[j + 1:]) for j, n in enumerate(read.eval(coord, ())))
        assert actual == i // prod(logical[outer:]) * period + i % period


@pytest.mark.parametrize("expr", [d(1) + 1, 2 - d(1), d(0), d(1) % 3, d(1) // 2, d(3), AffineExpr.symbol(0)])
def test_refuses_offset_reversal_wrong_axis_and_non_linear_read(expr):
    assert repeated_dense_read_period((3,), (4, 3), AffineMap(2, 0, (expr,))) is None
