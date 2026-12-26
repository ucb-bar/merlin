"""Does a flat command schedule compute its matrix product, whatever the hardware overlaps?

This is the checker ``products.lean`` proves right, line for line: if :func:`check_product` accepts, the output
is ``A * B`` for every pair of inputs and every order the machine may take inside an epoch. An epoch ends with
a wait for everything issued in it. The checker knows no target and no pass.

Commands are plain tuples, with every operand evaluated. Memories are numbered from 1; 0 is the output.
"""

from __future__ import annotations

from typing import NamedTuple


class ProductError(ValueError):
    """The schedule computes something else, or commands of one epoch conflict."""


class Load(NamedTuple):
    right: bool
    host_row: int
    host_col: int
    rows: int
    cols: int
    space: int
    row: int

    def reads(self):
        return ()

    def writes(self):
        return self.space, self.row, self.rows, 0, self.cols


class Product(NamedTuple):
    left_space: int
    left_row: int
    right_space: int
    right_row: int
    sum_space: int
    sum_row: int
    rows: int
    depth: int
    cols: int
    add: bool

    def reads(self):
        operands = ((self.left_space, self.left_row, self.rows, 0, self.depth),
                    (self.right_space, self.right_row, self.depth, 0, self.cols))
        return (*operands, self.writes()) if self.add else operands

    def writes(self):
        return self.sum_space, self.sum_row, self.rows, 0, self.cols


class Store(NamedTuple):
    sum_space: int
    sum_row: int
    host_row: int
    host_col: int
    rows: int
    cols: int

    def reads(self):
        return ((self.sum_space, self.sum_row, self.rows, 0, self.cols),)

    def writes(self):
        return 0, self.host_row, self.rows, self.host_col, self.cols


class Copy(NamedTuple):
    """Rows of another memory get the first columns of these rows, like weights that move into the unit."""

    space: int
    row: int
    to_space: int
    to_row: int
    rows: int
    cols: int

    def reads(self):
        return ((self.space, self.row, self.rows, 0, self.cols),)

    def writes(self):
        return self.to_space, self.to_row, self.rows, 0, self.cols


class Zero(NamedTuple):
    space: int
    row: int
    rows: int
    cols: int

    def reads(self):
        return ()

    def writes(self):
        return self.space, self.row, self.rows, 0, self.cols


def _apart(a, b):
    return (a[0] != b[0] or a[1] + a[2] <= b[1] or b[1] + b[2] <= a[1] or a[3] + a[4] <= b[3] or b[3] + b[4] <= a[3])


def _need(condition, *message):
    if not condition:
        raise ProductError(" ".join(map(str, message)))


def _overlap(epoch):
    """No two commands of an epoch conflict."""
    for i, a in enumerate(epoch):
        for b in epoch[i + 1:]:
            _need(_apart(a.writes(), b.writes()) and all(_apart(a.writes(), r) for r in b.reads())
                  and all(_apart(b.writes(), r) for r in a.reads()),
                  a, "and", b, "conflict and nothing waits between them")


def check_product(m, k, n, epochs):
    """Accept ``epochs``, a list of command lists, as the product of an ``m x k`` and a ``k x n`` matrix."""
    held, stored = {}, [[] for _ in range(m)]
    for epoch in epochs:
        _overlap(epoch)
        for op in epoch:
            _need(all(value >= 0 for value in op), op, "has a negative operand")
            for i in range(op.rows):
                if type(op) is Load:
                    _need(op.space != 0 and op.host_row + i < (k if op.right else m)
                          and op.host_col + op.cols <= (n if op.right else k), op, "reads outside its matrix")
                    held[op.space, op.row + i] = ("input", op.right, op.host_row + i, op.host_col, op.cols)
                elif type(op) is Product:
                    if i == 0 or op.sum_space == op.right_space:  # else its own sums leave the weights as they are
                        weights = _weights(held, op)
                    _product(held, op, i, *weights)
                elif type(op) is Copy:
                    known = held.get((op.space, op.row + i))
                    width = 3 if known and known[0] == "sum" else 4
                    _need(known is not None and op.to_space != 0 and op.cols <= known[width],
                          op, "copies a row that does not hold that much of a matrix")
                    held[op.to_space, op.to_row + i] = (*known[:width], op.cols, *known[width + 1:])
                elif type(op) is Zero:
                    _need(op.space != 0, op, "is not on the chip")
                    held.pop((op.space, op.row + i), None)
                else:
                    _need(type(op) is Store, op, "is no part of a matrix product")
                    known = held.get((op.sum_space, op.sum_row + i))
                    _need(known is not None and known[0] == "sum" and known[1:3] == (op.host_row + i, op.host_col)
                          and op.cols <= known[3], op, "stores a row of something else")
                    _need(sorted(known[4]) == list(range(k)), op, "stores a sum without each step of K exactly once")
                    stored[op.host_row + i].append((op.host_col, op.cols)) if op.host_row + i < m else None
    for i, rows in enumerate(stored):
        for j in range(n):
            _need(any(first <= j < first + cols for first, cols in rows), f"output {i}, {j} is never stored")


def _weights(held, op):
    """The first step of K and the column of a tile of B, whose rows hold one step after the other."""
    first = held.get((op.right_space, op.right_row))
    _need(first is not None and first[:2] == ("input", True), op, "multiplies rows that hold no such inputs")
    _, _, step, column, _ = first
    for d in range(op.depth):
        weight = held.get((op.right_space, op.right_row + d))
        _need(weight is not None and weight[:4] == ("input", True, step + d, column) and op.cols <= weight[4],
              op, f"multiplies step {step + d} of K with something else")
    return step, column


def _product(held, op, i, first, column):
    left = held.get((op.left_space, op.left_row + i))
    _need(left is not None and left[:2] == ("input", False), op, "multiplies rows that hold no such inputs")
    _, _, row, step, width = left
    _need(op.sum_space != 0 and op.depth <= width, op, "reads past its left tile")
    _need(step == first or not op.depth, op, f"multiplies step {step} of K with step {first}")
    added, at = tuple(range(step, step + op.depth)), (op.sum_space, op.sum_row + i)
    if op.add:
        known = held.get(at)
        _need(known is not None and known[:3] == ("sum", row, column) and op.cols <= known[3],
              op, "adds to a row of something else")
        added = known[4] + added
    held[at] = ("sum", row, column, op.cols, added)
