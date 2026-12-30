"""Does a flat command schedule compute its convolution, saturating sum or maximum pool?

It reads the commands of :mod:`.products`, whose proved rule covers a product of two matrices, and two more: a load that
adds to rows, and a store of the maximum over rows. This rule is tested, not proved. It follows which input rows and which
steps of K every row in a memory adds up, and what a store writes must be exactly what its output elements need:

* a convolution multiplies one row of the image per pixel with one block of weights per tap of its window. Its steps of K
  are the channels of every tap whose pixel is inside the image. The pixel and the tap together say which output they
  reach. A matrix product is the case of one tap. A row may also hold neighbouring pixels of an image row, which reach
  the same output through neighbouring taps if the window is not dilated.
* a sum adds the same elements of both inputs, and a constant.
* a pool takes the maximum over the pixels of a window, and a constant for those outside the image.

An element of a tensor has one number, as if the tensor were a single line.
"""

from __future__ import annotations

from functools import lru_cache
from math import prod
from typing import NamedTuple

import numpy as np

from merlin.verification.products import Copy, Load, Product, ProductError, Store, Zero, _need

LEFT, RIGHT, EXTRA = 0, 1, 2  # the inputs, in order: the last is a bias, or a row that repeats one constant


class FillZero(NamedTuple):
    """The spec guarantees zeros here. A partial copy's unspecified tail cannot make this claim."""

    space: int
    row: int
    rows: int
    cols: int


class Add(NamedTuple):
    """A load that adds to rows of sums."""

    which: int
    host_row: int
    host_col: int
    rows: int
    cols: int
    space: int
    row: int


class Highest(NamedTuple):
    """Write the maximum over some rows of sums."""

    space: int
    sum_rows: tuple
    host_row: int
    host_col: int
    cols: int
    rows: int = 1


class Row(NamedTuple):
    """What the first ``cols`` columns of a row add up: rows of inputs, as (input, element), and steps of one output row."""

    cols: int
    inputs: tuple = ()
    output: tuple | None = None  # (output row, first column)
    steps: int = 0               # one bit for each step of K

    def element(self, which):
        """Where in this input the row begins, if it holds nothing else."""
        return self.inputs[0][1] if len(self.inputs) == 1 and self.inputs[0][0] == which and self.output is None else None


class Window:
    """Which output row a pixel of an image ``[batch, rows, columns, channels]`` reaches under each tap."""

    def __init__(self, image, geometry):
        _need(len(image) == 4 and len(geometry) == 10 and min(geometry[:6]) >= 1 and min(geometry) >= 0, "the window is not described")
        self.batch, *self.image, self.channels = image
        (*self.kernel, a, b, c, d, top, left, bottom, right) = geometry
        self.stride, self.dilation, self.before = (a, b), (c, d), (top, left)
        self.outputs = [(size + first + last - gap * (taps - 1) - 1) // step + 1 for size, first, last, gap, taps, step in zip(
            self.image, self.before, (bottom, right), self.dilation, self.kernel, self.stride)]
        _need(min(self.outputs) >= 1, "the window does not fit the image")
        self.reach, self.needs = lru_cache(None)(self._reach), lru_cache(None)(self._needs)

    def _reach(self, pixel, tap):
        """The output row of a pixel under a tap, or None."""
        rest, column = divmod(pixel, self.image[1])
        found, row = divmod(rest, self.image[0])
        for axis, (at, step) in enumerate(zip((row, column), divmod(tap, self.kernel[1]))):
            place, off = divmod(at + self.before[axis] - step * self.dilation[axis], self.stride[axis])
            if off or not 0 <= place < self.outputs[axis]:
                return None
            found = found * self.outputs[axis] + place
        return found

    def under(self, position):
        """The pixel under each tap for an output row; None outside the image."""
        rest, column = divmod(position, self.outputs[1])
        batch, row = divmod(rest, self.outputs[0])
        for tap in range(prod(self.kernel)):
            y, x = (at * self.stride[axis] - self.before[axis] + step * self.dilation[axis]
                    for axis, (at, step) in enumerate(zip((row, column), divmod(tap, self.kernel[1]))))
            inside = 0 <= y < self.image[0] and 0 <= x < self.image[1]
            yield (batch * self.image[0] + y) * self.image[1] + x if inside else None

    def _needs(self, position):
        """The steps of K of an output row, as bits: every channel of every tap whose pixel is inside the image."""
        channels = (1 << self.channels) - 1
        return sum(channels << tap * self.channels for tap, pixel in enumerate(self.under(position)) if pixel is not None)


class Contraction:
    """``sum over taps and channels of pixel[channel] * weights[tap, channel, column]``, and a bias."""

    def __init__(self, shapes, window):
        image, weights, *bias, output = shapes
        self.window = Window(image if window else (1, 1, *image), window or (1,) * 6 + (0,) * 4)
        self.k, self.n = prod(self.window.kernel) * self.window.channels, weights[-1]
        _need(prod(weights) == self.k * self.n and output == (self.window.batch * prod(self.window.outputs), self.n)
              and bias in ([], [(self.n,)]), "the tensors are not those of one matrix product")
        self.bias = bool(bias)

    def multiply(self, held, op):
        def input(space, row, which, cols):
            found = held.get((space, row))
            at = found.element(which) if found and cols <= found.cols else None
            _need(at is not None, op, "multiplies rows that hold no such inputs")
            return at

        weights = [input(op.right_space, op.right_row + d, RIGHT, op.cols) for d in range(op.depth)]
        step, column = divmod(weights[0], self.n)
        _need(weights == [*range(weights[0], weights[0] + op.depth * self.n, self.n)] and column + op.cols <= self.n,
              op, "multiplies weights that are no tile")
        (tap, first), window = divmod(step, self.window.channels), self.window
        beyond = (first + op.depth - 1) // window.channels  # how many neighbouring pixels and taps follow
        _need(not beyond or window.dilation[1] == 1 and tap % window.kernel[1] + beyond < window.kernel[1],
              op, "multiplies weights of more than one row of the window")
        steps = (1 << op.depth) - 1 << step
        for i in range(op.rows):
            at = op.sum_space, op.sum_row + i
            left = held.get((op.left_space, op.left_row + i))
            if left is not None and left.cols >= op.depth and left == Row(left.cols):
                # Zero contributes no K bits. At the store the bitset must still
                # contain every in-bounds tap, even when its sample value was zero.
                known = held.get(at) if op.add else Row(op.cols)
                _need(known is not None and op.cols <= known.cols, op, "adds to an unknown row")
                held[at] = known._replace(cols=op.cols)
                continue
            pixel, channel = divmod(input(op.left_space, op.left_row + i, LEFT, op.depth), window.channels)
            _need(channel == first, op, "multiplies a channel of the image with weights of another")
            _need(pixel % window.image[1] + beyond < window.image[1], op, "goes past the end of an image row")
            position, known = window.reach(pixel, tap), held.get(at) if op.add else Row(op.cols)
            _need(position is not None, op, "multiplies a pixel that no output reads under this tap")
            _need(known is not None and known.output in (None, (position, column)) and op.cols <= known.cols, op, "adds to a row of something else")
            _need(not known.steps & steps, op, "adds a step of K twice")
            held[at] = Row(op.cols, known.inputs, (position, column), known.steps | steps)

    def wants(self, rows, element, cols):
        position, column = divmod(element, self.n)
        steps = self.window.needs(position)
        return column + cols <= self.n and len(rows) == 1 and rows[0].steps == steps and (
            rows[0].output == (position, column) or not steps) and rows[0].inputs == (((EXTRA, column),) if self.bias else ())


class Sum:
    """``clamp(a + b + constant)``, in any layout that the tensors share."""

    def __init__(self, shapes, constant):
        _need(len({*shapes[:2], shapes[-1]}) == 1, "the tensors are not those of one sum")
        self.constant = ((EXTRA, 0),) if constant else ()

    def wants(self, rows, element, cols):
        return [sorted(row.inputs) for row in rows] == [[(LEFT, element), (RIGHT, element), *self.constant]] and not rows[0].steps


class Pool:
    """The maximum over windows of an image, whose padding is a constant."""

    def __init__(self, shapes, window):
        self.window = Window(shapes[0], window)
        _need(shapes[-1] == (self.window.batch, *self.window.outputs, self.window.channels), "the tensors are not those of one pool")

    def wants(self, rows, element, cols):
        channels = self.window.channels
        position, lane = divmod(element, channels)
        found = [((RIGHT, 0) if pixel is None else (LEFT, pixel * channels + lane),) for pixel in self.window.under(position)]
        return lane + cols <= channels and sorted(row.inputs for row in rows) == sorted(found) and not any(row.steps for row in rows)


def check(problem, shapes, commands):
    """Accept the ``commands`` if they compute the ``problem`` on tensors of these ``shapes``, the last one the output.

    They take effect in this order, so nothing may be left to wait for."""
    held, widths, stored = {}, [shape[-1] for shape in shapes], np.zeros(prod(shapes[-1]), bool)
    for op in commands:
        if type(op) in (Load, Add):
            which = int(op[0])
            for i in range(op.rows):
                at, element = (op.space, op.row + i), (op.host_row + i) * widths[which] + op.host_col
                row = Row(op.cols, ((which, element),))
                if type(op) is Add:
                    known = held.get(at)
                    _need(known is not None and known.cols == op.cols, op, "adds to a row of something else")
                    row = known._replace(inputs=known.inputs + row.inputs)
                held[at] = row
        elif type(op) is Product:
            _need(isinstance(problem, Contraction) and op.depth > 0, op, "is no part of this operation")
            problem.multiply(held, op)
        elif type(op) is Copy:
            for i in range(op.rows):
                known = held.get((op.space, op.row + i))
                _need(known is not None and op.cols <= known.cols, op, "copies a row that does not hold that much")
                held[op.to_space, op.to_row + i] = known._replace(cols=op.cols)
        elif type(op) is FillZero:
            for i in range(op.rows):
                held[op.space, op.row + i] = Row(op.cols)
        elif type(op) is Zero:
            for i in range(op.rows):
                held.pop((op.space, op.row + i), None)
        else:
            for i in range(op.rows):
                rows = [held.get((op[0], at)) for at in (op.sum_rows if type(op) is Highest else (op.sum_row + i,))]
                element = (op.host_row + i) * widths[-1] + op.host_col
                _need(None not in rows and min(row.cols for row in rows) >= op.cols and problem.wants(rows, element, op.cols),
                      op, "stores a row of something else, or before all of it is added")
                stored[element:element + op.cols] = True
    _need(stored.all(), f"{int((~stored).sum())} output elements are never stored")
