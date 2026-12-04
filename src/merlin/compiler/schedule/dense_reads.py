"""Repeated dense reads, migrated from perf/model-traffic-reduction at 719dbbd04."""

from math import prod

from xdsl.ir.affine import AffineBinaryOpExpr, AffineBinaryOpKind, AffineMap, AffineSymExpr


def repeated_dense_read_period(source_shape, view_shape, read: AffineMap, *, group_rank=0):
    """Return the repeated source period in elements within each outer group.

    The caller supplies an identity-written dense view of unchanged elements.
    A successful proof covers the entire source suffix in physical order and
    leaves the outer source groups in order. Symbols and nonlinear reads
    cannot establish that property here.
    """
    rank = len(view_shape)
    if (not rank or not source_shape or read.num_symbols or read.num_dims != rank
            or len(read.results) != len(source_shape) or type(group_rank) is not int or not 0 <= group_rank <= min(rank, len(source_shape))
            or tuple(source_shape[:group_rank]) != tuple(view_shape[:group_rank])
            or any(n <= 0 for n in (*source_shape, *view_shape))):
        return None
    period = prod(source_shape[group_rank:])
    if prod(view_shape[group_rank:]) <= period:
        return None

    zero = [0] * rank
    basis = [tuple(int(i == j) for j in range(rank)) for i in range(rank)]
    flat_offset, flat_strides = 0, [0] * rank
    for axis, expr in enumerate(read.results):
        if (any(d < 0 or d >= rank for d in expr.used_dims()) or any(isinstance(term, AffineSymExpr) for term in expr.dfs())
                or not expr.is_pure_affine() or any(isinstance(term, AffineBinaryOpExpr)
                and term.kind not in (AffineBinaryOpKind.Add, AffineBinaryOpKind.Mul) for term in expr.dfs())):
            return None
        offset = expr.eval(zero, ())
        coefficients = [expr.eval(unit, ()) - offset for unit in basis]
        distances = [c * (n - 1) for c, n in zip(coefficients, view_shape, strict=True)]
        if offset + sum(min(0, d) for d in distances) < 0 or offset + sum(max(0, d) for d in distances) >= source_shape[axis]:
            return None
        stride = prod(source_shape[axis + 1:])
        flat_offset += offset * stride
        for i, c in enumerate(coefficients):
            flat_strides[i] += c * stride
    if flat_offset:
        return None
    for first in range(group_rank, rank + 1):
        if prod(view_shape[first:]) != period:
            continue
        expected = ([prod(source_shape[i + 1:]) for i in range(group_rank)] + [0] * (first - group_rank)
                    + [prod(view_shape[i + 1:]) for i in range(first, rank)])
        if all(n == 1 or actual == wanted for n, actual, wanted in zip(view_shape, flat_strides, expected, strict=True)):
            return period
    return None
