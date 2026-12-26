"""Schedule a whole convolution as matrix products over its window, from the design's facts alone.

A convolution sums the same product at every tap of its window: tap ``(r, c)`` multiplies the image, moved by
that many rows and columns, with its own block of weights. So one weight tile stays in the unit while every
pixel it applies to streams past, and an image row is loaded once for all the taps that read it:

    for a block of output positions, for a block of filters:
        for each channel tile: load it for every pixel the block reads
            for each tap: load its weights; for each filter tile: hold them, stream the pixels, add to the sums
        store the sums

What several blocks share is loaded once, before them. Channels run outermost, so the rows a load writes were last read
long ago, and the unit computes while it loads.

Blocks that follow each other can take turns between two halves of the rows. Then the unit stores one block and loads
the next while it computes the one between, with the transfers spread among the products. The planner estimates the
cycles of every block that fits, with and without turns, and picks the fastest.

Weights that only one block uses need not fit on the chip together: later ones take the rows of those already used.

Pixels outside the image are zero, so a tap skips them instead of loading zeros.

Pixels that are neighbours in a window row are neighbours in memory too. When one pixel's channels leave most of the
unit's K empty, a whole row of the window is one deep tap: a load brings the row's channels at every output position.

One load brings several tiles that are neighbours in a host row, and puts them a tile's rows apart. So the filter
tiles of a tap lie side by side on the chip, and so do the channel tiles of a product's pixels. A window of several
taps reads its pixels at every offset, which needs the pixels of one channel tile in consecutive rows instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from itertools import count, groupby, pairwise, product
from math import prod
from types import SimpleNamespace

from merlin.common.placed_ir import PLACEMENT
from merlin.compiler.discovery.convolution_window import Convolution
from merlin.compiler.interface import structured
from merlin.compiler.schedule.blocks import Compute, Load, Preload, Store
from merlin.compiler.schedule.commands.ir import (
    DTYPE_BYTES, CommandSchedule, Const, Loop, TensorArg, Var, add, as_expr, evaluate, free_vars, mul, select,
)
from merlin.compiler.schedule.commands.primitives import _map_calls, _subst_call
from merlin.compiler.schedule.nests.counted import LoadBias, ScaledStore
from merlin.compiler.semantic.convolution import Window2D
from merlin.compiler.target.systolic.dense.products import ScheduleRefused, adapter, resolve
from merlin.contracts.numerics.arithmetic import bounded_signed_dot
from merlin.contracts.numerics.readout import GroupedScale, scale_bits, scaled_i8_binding


@dataclass(frozen=True)
class Reach:
    """What ``length`` neighbouring outputs along one axis read, counted from the first pixel of their first window."""

    length: int
    stride: int
    dilation: int
    taps: int
    low: int     # first pixel inside the image
    high: int    # one past the last
    part: tuple[int, int] | None = None   # the K steps of a tap these outputs read; None for all

    def outputs(self, tap):
        """The outputs whose pixel under ``tap`` is inside the image, as ``(first, one past the last)``."""
        inside = [i for i in range(self.length) if self.low <= i * self.stride + tap * self.dilation < self.high]
        return (inside[0], inside[-1] + 1) if inside else (0, 0)

    def pixels(self):
        return sorted({i * self.stride + tap * self.dilation for tap in range(self.taps)
                       for i in range(*self.outputs(tap))})


def _reaches(extent, outputs, length, taps, stride, dilation, padding):
    """Cut an axis into blocks of ``length`` outputs; equal neighbours share one row ``(first, how many, reach)``."""
    span = (length - 1) * stride + (taps - 1) * dilation + 1
    blocks = []
    for first in range(0, outputs, length):
        base = first * stride - padding
        blocks.append((first, Reach(min(length, outputs - first), stride, dilation, taps,
                                    max(0, -base), max(0, min(span, extent - base)))))
    return _equal(blocks)


def _slices(extent, outputs, length, taps, stride, padding, channels):
    """Cut the columns into blocks like :func:`_reaches`, for a window row that is one tap of ``taps * channels``.

    Outputs whose windows leave the image read only a part of that tap, so they are blocks of their own.
    """
    def inside(at):
        return channels * max(0, padding - at * stride), channels * min(taps, extent + padding - at * stride)

    blocks, first = [], 0
    while first < outputs:
        size = next((size for size in range(1, min(length, outputs - first)) if inside(first + size) != inside(first)),
                    min(length, outputs - first))
        blocks.append((first, Reach(size, stride, 1, 1, 0, size * stride, inside(first))))
        first += size
    return _equal(blocks)


def _equal(blocks):
    rows = []
    for reach, group in groupby(blocks, key=lambda block: block[1]):
        group = list(group)
        rows.append((group[0][0], len(group), reach))
    return rows


def cut(extent, size):
    """``extent`` in tiles of ``size``, as ``(first tile, how many, elements in each)``."""
    whole, tail = divmod(extent, size)
    return ([(0, whole, size)] if whole else []) + ([(whole, 1, tail)] if tail else [])


def _within(first, end, size):
    """The part ``first`` to ``end`` of tiles of ``size``: ``(first tile, how many, elements in each, where in it)``."""
    tiles = [(at, min(end, (at + 1) * size) - max(first, at * size), max(first - at * size, 0))
             for at in range(first // size, -(-end // size))]
    groups = (list(group) for _, group in groupby(tiles, key=lambda tile: tile[1:]))
    return [(group[0][0], len(group), *group[0][1:]) for group in groups]


def _roll(pieces, moving):
    """``pieces`` as ``(some of them, how often they repeat, how far their first ``moving`` numbers go each time)``."""
    at = 0
    while at < len(pieces):
        best = 1, 1, (0,) * moving
        for size in range(1, (len(pieces) - at) // 2 + 1):
            step = tuple(b - a for a, b in zip(pieces[at][:moving], pieces[at + size]))
            times = 1
            while pieces[at + times * size:at + (times + 1) * size] == [
                    (*(a + times * s for a, s in zip(piece, step)), *piece[moving:]) for piece in pieces[at:at + size]]:
                times += 1
            if times > 1 and size * times > best[0] * best[1]:
                best = size, times, step
        size, times, step = best
        yield pieces[at:at + size], times, step
        at += size * times


#: How many transfers may stand before one product while blocks overlap. Units queue a few commands of each kind.
QUEUED = 4

#: For :meth:`_Planner.cost`: the cycles that a tile's row of data takes and that each memory request adds, and the part
#: of them that overlapping does not hide. Measured on one machine. On another they may pick a slower block, never a
#: wrong one.
MOVE, WAIT = 1.6, 1 / 4


@dataclass(frozen=True)
class Block:
    """How much one pass over the array computes: output rows and columns, and filter tiles."""

    rows: int
    columns: int
    filters: int
    weights_first: bool   # keep the weights and reload the image, not the other way round
    turns: int = 1        # with two, neighbouring blocks use different halves of the rows, so they overlap


def _divided(steps, pieces=None):
    """``steps`` as at least ``pieces`` of them if their loops allow, each loop as several shorter ones; None writes all out."""
    loops = sum(isinstance(step, Loop) for step in steps)
    if not loops or pieces and len(steps) >= pieces:
        return tuple(steps)
    out, each = [], pieces and -(-(pieces - len(steps) + loops) // loops)
    for step in steps:
        if not isinstance(step, Loop):
            out.append(step)
            continue
        runs = min(each or step.extent, step.extent)
        for first, end in pairwise(at * step.extent // runs for at in range(runs + 1)):
            index = Const(first) if end - first == 1 else add(Var(step.var), first)
            body = _map_calls(step.body, lambda call: _subst_call(call, step.var, index))
            out += [Loop(step.var, end - first, body)] if end - first > 1 else _divided(body, each and -(-each // runs))
    return tuple(out)


def _between(moves, products):
    """``products`` with the transfers ``moves`` spread between them, because a transfer that finds its queue full
    blocks everything behind it."""
    def whole(steps):
        """A product and the command that names its result are one step."""
        found = []
        for step in steps:
            if found and not isinstance(step, Loop) and step.instr.startswith("compute"):
                found[-1] += (step,)
            else:
                found.append((step,))
        return found

    moves = _divided(moves)
    steps = whole(_divided(tuple(products), -(-len(moves) // QUEUED))) or [()]
    for at, step in enumerate(steps):
        yield from moves[-(-at * len(moves) // len(steps)):-(-(at + 1) * len(moves) // len(steps))]
        yield from step


class Loops:
    """Names a routine's loops and knows how often each runs."""

    def __init__(self):
        self.names, self.times = count(), {}

    def loop(self, times, body):
        """``body(index)`` for each index, as a loop only when there is more than one."""
        if times == 1:
            return tuple(body(Const(0)))
        name = f"i{next(self.names)}"
        self.times[name] = times
        return (Loop(name, times, tuple(body(Var(name)))),)

    def chain(self, runs, turns):
        """Blocks that follow each other: each computes while the unit stores the one before and starts the one after.

        ``runs`` lists equal blocks as ``(how many, block)``. ``block(index, turn)`` gives the loads that start its sums,
        its products and its stores. Neighbours have different turns, so they use different rows; with one turn they
        cannot overlap.
        """
        if turns == 1:
            for times, block in runs:
                yield from self.loop(times, lambda at: [call for part in block(at, 0) for call in part])
            return
        blocks = [(block, at) for times, block in runs for at in range(times)]

        def part(at, which, further=0):
            if not 0 <= at < len(blocks):
                return ()
            block, index = blocks[at]
            return tuple(block(add(index, further), at % 2)[which])

        def step(at, further=0):
            return _between(part(at - 1, 2, further) + part(at + 1, 0, further), part(at, 1, further))

        yield from part(0, 0)
        first = 0
        for times, _ in runs:
            pairs, last = max(times - 2, 0) // 2, first + times
            yield from step(first)
            if pairs:   # the blocks inside a run differ only in their turn
                yield from self.loop(pairs, lambda i: [
                    call for at in (first + 1, first + 2) for call in step(at, mul(i, 2))])
            for at in range(first + 1 + 2 * pairs, last):
                yield from step(at)
            first = last
        yield from part(len(blocks) - 1, 2)


class _Planner(Loops):
    def __init__(self, conv, unit, bias, exit_):
        super().__init__()
        self.window, self.filters, self.unit, self.bias, self.exit = conv.window, conv.filters, unit, bias, exit_
        self.batch, self.height, self.width, self.depth = self.window.input_shape
        self.m, self.k, self.n = unit.tile
        w, self.channels, self.kernel = self.window, self.depth, self.window.kernel
        self.sliced = (w.dilation[1] == 1 and max(w.padding[1::2]) < w.kernel[1]
                       and -(-w.kernel[1] * self.depth // self.k) < w.kernel[1] * -(-self.depth // self.k))
        if self.sliced:   # a row of the window is one tap
            self.kernel, self.depth = (w.kernel[0], 1), w.kernel[1] * self.depth
        self.taps = [(r, c) for r in range(self.kernel[0]) for c in range(self.kernel[1])]
        self.parts = -(-self.depth // self.k)
        self.side_by_side = self.kernel[1] == 1   # the channel tiles of the same pixels
        self.wide = unit.wide if self.side_by_side else 1

    # ---- one choice of block ----

    def axes(self, block):
        w, (rows, columns) = self.window, self.window.output_spatial
        return (_reaches(self.height, rows, block.rows, w.kernel[0], w.stride[0], w.dilation[0], w.padding[0]),
                _slices(self.width, columns, block.columns, w.kernel[1], w.stride[1], w.padding[1], self.channels)
                if self.sliced else
                _reaches(self.width, columns, block.columns, w.kernel[1], w.stride[1], w.dilation[1], w.padding[1]))

    def lines(self, reach):
        """The pixels of one image row a block reads, as runs ``[first, how many]`` of pixels ``stride`` apart.

        Outputs side by side read pixels ``stride`` apart, so these must land in neighbouring rows.
        """
        runs = []
        for pixel in sorted(reach.pixels(), key=lambda pixel: (pixel % reach.stride, pixel)):
            if runs and pixel == runs[-1][0] + runs[-1][1] * reach.stride:
                runs[-1][1] += 1
            else:
                runs.append([pixel, 1])
        return runs

    def lanes(self, reach):
        """How many channel tiles one load of the image brings."""
        return 1 if reach.part and reach.part[0] else self.wide

    def loads(self, reach):
        """The loads that bring a pixel's channels: ``(first, how many, elements in each, where in it)``."""
        return _within(*reach.part or (0, self.depth), self.k * self.lanes(reach))

    def used(self, down, across):
        """The taps that see a pixel of the image in one of these blocks, and the part of their K steps that does."""
        parts = [x.part or (0, self.depth) for *_, x in across]
        return [r * self.kernel[1] + c for r, c in self.taps if any(len(range(*y.outputs(r))) for *_, y in down)
                and any(len(range(*x.outputs(c))) for *_, x in across)], (min(a for a, _ in parts), max(b for _, b in parts))

    def image_rows(self, across, down):
        line = max(len(reach.pixels()) for _, _, reach in across)
        if self.side_by_side:
            line = -(-line // self.m) * self.m
        return line, max(len(reach.pixels()) for _, _, reach in down), self.parts

    def places(self, block):
        """How many blocks of output positions the image takes."""
        down, across = self.axes(block)
        return self.batch * sum(times for _, times, _ in down) * sum(times for _, times, _ in across)

    def wide_stores(self, block):
        """How many filter tiles one store of this block writes.

        They must hold the same positions a tile's rows apart. So a tile's rows of positions of every filter come before
        the next, and a product must start at a multiple of that many, as it does when the block is one row of outputs.
        """
        _, across = self.axes(block)
        aligned = block.rows == self.kernel[1] == 1 and all(x.outputs(0)[0] == 0 for *_, x in across)
        same = self.exit is not None and len(set(self.exit[0])) == 1
        return min(self.unit.wide_store, block.filters) if aligned and same else 1

    def sum_rows(self, block):
        """The rows that one filter tile of a block's sums takes."""
        positions = block.rows * block.columns
        return -(-positions // self.m) * self.m if self.wide_stores(block) > 1 else positions

    def ring(self, block):
        """How many channel tiles of a block's weights stay on the chip, or None when the block does not fit.

        Weights that several blocks use all stay. Others are used once, so later ones take their rows, at least a load
        of the image behind: the unit still reads the last ones while the next arrive.
        """
        down, across = self.axes(block)
        shared = block.weights_first or self.filters <= block.filters * self.n
        room = self.unit.operand_rows - (block.turns if shared else 1) * prod(self.image_rows(across, down))
        fit = min(self.parts, room // (block.filters * len(self.taps) * self.k))
        if fit < self.parts:
            fit = 0 if shared and self.places(block) > 1 or fit < 2 * self.wide else fit // self.wide * self.wide
        return fit if fit and block.turns * self.sum_rows(block) * block.filters <= self.unit.sum_rows else None

    def cost(self, block):
        """About how many cycles a block's plan takes.

        The unit computes while it loads what a block alone needs, and with two turns also while it stores, so a block takes
        the longer of the two. The overlap is not perfect: ``WAIT`` of the time that moving data takes is added. What
        several blocks share is loaded before them, while nothing computes.
        """
        def moves(size, width):
            return MOVE * (size / self.k + size / width)

        (down, across), places = self.axes(block), self.places(block)
        groups = -(-self.filters // (block.filters * self.n))
        # Each line of pixels is cut into products of its own, and a short one costs at least half a tile. The last product
        # of a weight tile costs a whole one, because the next weights enter behind it.
        pixels = sum(i * j * (y.length * (x.length + max(self.m // 2 - x.length % self.m, 0) * (x.length % self.m > 0))
                              + -x.length % self.m) for _, i, y in down for _, j, x in across)
        compute = self.batch * pixels * len(self.taps) * self.parts * -(-self.filters // self.n) / (places * groups)
        image = (sum(times * len(y.pixels()) for _, times, y in down) * sum(times * len(x.pixels()) for _, times, x in across)
                 * self.batch * self.depth / places)
        image = moves(image, self.k * self.wide)
        weights = moves(len(self.taps) * self.depth * self.filters / groups,
                        block.filters * self.n / -(-block.filters // self.unit.wide))
        size = 1 if self.exit else self.unit.sum_bytes
        stores = moves(self.batch * prod(self.window.output_spatial) * self.filters * size / (places * groups),
                       self.n * size * self.wide_stores(block))
        if block.weights_first or groups == 1:
            rows, columns = (sum(times for _, times, _ in axis) for axis in (down, across))
            chains = groups * self.batch * (rows if columns > 1 else 1)
            shared, alone, first = (groups * weights, image, image) if places > 1 else (0, image + weights, image)
        else:
            chains, shared, alone, first = places, places * image, weights, 0
        if block.turns > 1:   # the first loads and the last stores of a chain of blocks overlap no products
            overlapped, ends = max(compute, alone + stores), chains * (first + stores)
        else:
            overlapped, ends = max(compute, alone) + stores, 0
        return shared + ends + places * groups * (overlapped + WAIT * (alone + stores))

    def choose(self):
        """The block whose plan takes least time."""
        rows, columns = self.window.output_spatial
        costs = {}
        for filters, limit, turns, first in product(range(1, -(-self.filters // self.n) + 1),
                                                    (rows, self.m, 8, 4, 3, 2, 1), (1, 2), (False, True)):
            room = self.unit.sum_rows // turns // filters
            for wide in dict.fromkeys(-(-columns // parts) for parts in range(1, columns + 1)):
                block = Block(min(rows, room // wide, limit), wide, filters, first, turns)
                if block.rows and block not in costs and self.ring(block):
                    costs[block] = self.cost(block)
        if not costs:
            raise ScheduleRefused(f"no block of this window fits {self.unit.operands} and {self.unit.sums}")
        # Blocks that overlap are written out, in a program many times as long to compile and check, so that has to gain 3%.
        return min(costs, key=lambda block: costs[block] * (1.03 if block.turns > 1 else 1))

    # ---- the loops ----

    def pick(self, values, index, known=()):
        """``values[index]`` for an index that depends on loops; one value when all agree."""
        known = dict(known)
        if not (open_ := sorted(free_vars(index) - known.keys())):
            return Const(values[evaluate(index, known)])
        chosen = None
        for i in reversed(range(self.times[open_[0]])):
            value = self.pick(values, index, {**known, open_[0]: i})
            chosen = value if chosen is None else select(Var(open_[0]), i, value, chosen)
        return chosen

    def schedule(self, block, encode):
        down, across = self.axes(block)
        line, tall, _ = self.image_rows(across, down)
        w, (out_rows, out_columns) = self.window, self.window.output_spatial
        groups = cut(self.filters, block.filters * self.n)
        ring, wide_store = self.ring(block), self.wide_stores(block)
        self.weights_at = self.unit.operand_rows - block.filters * len(self.taps) * ring * self.k

        def weight_row(tap, slot, tile):
            return self.weights_at + ((tap * ring + slot) * block.filters + tile) * self.k

        def image_row(part, pixel, turn):
            """Where a channel tile of the block's ``pixel`` lies; side by side, a tile starts at the pixel."""
            return (pixel * self.parts + part * self.m if self.side_by_side else part * tall * line + pixel
                    ) + turn * (self.weights_at // 2 // self.m * self.m)

        def sum_row(tile, position, turn):
            """Where one filter tile of the block keeps the sums of an output position."""
            place = position * block.filters + tile * self.m if wide_store > 1 else tile * self.sum_rows(block) + position
            return place + turn * (self.unit.sum_rows // 2)

        def weights(start, size, taps, q, slot, rows, inner):
            """Channel tile ``q`` of the ``size`` filters from filter tile ``start`` on, under ``taps``."""
            wide = self.unit.wide
            for tile, times, columns in cut(size, self.n * wide):
                for some, repeats, (step,) in _roll([(tap,) for tap in taps], 1):
                    for tap, in some:
                        def one(j, t):
                            return [encode(Load("weight", (0, 0), (tap + t * step) * self.depth + q * self.k + inner,
                                                (start + (j + tile) * wide) * self.n, rows, columns,
                                                weight_row(tap + t * step, slot, (j + tile) * wide) + inner, 1))]

                        yield from self.loop(times, lambda j: self.loop(repeats, lambda t: one(j, t)))

        def image(top, left, y, x, turn, q, columns, inner):
            """Load ``q`` of the channels of every pixel that the block at ``top`` and ``left`` reads."""
            wide, skipped = self.lanes(x), (x.part or (0,))[0] // self.channels   # pixels before the image
            for some, repeats, step in _roll([(pixel, slot) for slot, pixel in enumerate(y.pixels())], 2):
                for pixel, slot in some:
                    at = 0
                    for first, size in self.lines(x):
                        for piece, pieces, rows in cut(size, self.m):
                            def one(v, i):
                                source = (top + pixel + v * step[0]) * self.width + left + first + skipped
                                along = (i + piece) * self.m
                                target = image_row(q * wide, (slot + v * step[1]) * line + at + along, turn)
                                return [encode(Load("lhs", (0, 0), source + along * x.stride,
                                                    q * self.k * wide + (inner - skipped * self.channels),
                                                    rows, columns, target, x.stride))]

                            yield from self.loop(repeats, lambda v: self.loop(pieces, lambda i: one(v, i)))
                        at += size

        def streams(y, x):
            """Each tap with the pixels it multiplies: ``(first sum row, first image row, how many, whether they start sums)``."""
            slots = {pixel: slot for slot, pixel in enumerate(y.pixels())}
            columns_at = {pixel: at for at, pixel in enumerate(
                first + i * x.stride for first, length in self.lines(x) for i in range(length))}
            started = set(range(y.length * x.length)) if self.bias else set()
            for r, c in sorted(self.taps, key=lambda tap: -len(range(*y.outputs(tap[0]))) * len(range(*x.outputs(tap[1])))):
                runs = []
                for row, column in product(range(*y.outputs(r)), range(*x.outputs(c))):
                    at = row * x.length + column
                    source = (slots[row * y.stride + r * w.dilation[0]] * line
                              + columns_at[column * x.stride + c * w.dilation[1]])
                    if runs and [at, source, at not in started] == [
                            runs[-1][0] + runs[-1][2], runs[-1][1] + runs[-1][2], runs[-1][3]]:
                        runs[-1][2] += 1
                    else:
                        runs.append([at, source, 1, at not in started])
                started.update(row * x.length + column for row, column in product(range(*y.outputs(r)), range(*x.outputs(c))))
                if runs:
                    yield r * self.kernel[1] + c, [(at + i, source + i, min(self.m, length - i), begins)
                                                   for at, source, length, begins in runs for i in range(0, length, self.m)]
            if len(started) < y.length * x.length:
                raise ScheduleRefused("an output reads no pixel of the image, and no bias starts its sum")

        def biases(start, size, y, x, turn):
            if self.bias:
                for tile, times, columns in cut(size, self.n):
                    for piece, pieces, rows in cut(y.length * x.length, self.m):
                        yield from self.loop(times, lambda j: self.loop(pieces, lambda i: [encode(LoadBias(
                            (start + j + tile) * self.n, rows, columns, sum_row(j + tile, (i + piece) * self.m, turn)))]))

        def sums(start, size, y, x, turn, image_turn, load_image, load_weights):
            """Add the products of one load of channels after another, each operand loaded just before its first use.

            The rows a load writes were last read one block earlier, so it runs while the unit still computes.
            """
            taps, loads, lanes = list(streams(y, x)), self.loads(x), self.lanes(x)
            held = -(-ring // lanes)   # the loads of channels whose weights stay
            for load, times, columns, inner in loads:
                parts, lead = _within(inner, inner + columns, self.k), min(times, -load % held)

                def step(at, slot, loops):
                    yield from load_image(at, columns, inner)
                    for (tap, pieces), (part, repeats, depth, skip) in product(taps, parts):
                        def multiply(q):
                            begun = 0 if (first, part) == (loads[0][0], parts[0][0]) else 1
                            for index, often in ((q, repeats), *loops):
                                begun = select(index, 0, begun, 1) if often > 1 and begun != 1 else begun
                            tile, kept = (lanes * index + part + q for index in (at, slot))
                            yield from load_weights(start, size, [tap], tile, kept, depth, skip)
                            for some, many, filters in cut(size, self.n):
                                yield from self.loop(many, lambda j: stream(
                                    pieces, weight_row(tap, kept, j + some) + skip, lambda position: sum_row(j + some, position, turn),
                                    lambda source: image_row(tile, source, image_turn), begun, filters, depth))

                        yield from self.loop(repeats, multiply)

                for first, rounds, length in ([(load, 1, lead)] if lead else []) + [
                        (load + lead + round_ * held, rounds, length) for round_, rounds, length in cut(times - lead, held)]:
                    yield from self.loop(rounds, lambda g: self.loop(length, lambda p: step(
                        first + g * held + p, first % held + p, ((g, rounds), (p, length)))))

        def stream(pieces, held, total, pixel, begun, columns, depth):
            """The first pixels bring the weights along; they stay for the rest."""
            for fresh, group in ((True, pieces[:1]), (False, pieces[1:])):
                for some, repeats, step in _roll(group, 2):
                    def turn(v):
                        for at, source, rows, begins in some:
                            yield encode(Preload(*((held, (0, 0)) if fresh else (None, None)), total(at + v * step[0]),
                                                 begun if begins else 1, rows, columns, depth))
                            yield encode(Compute(pixel(source + v * step[1]), (0, 0), rows, depth, fresh))

                    yield from self.loop(repeats, turn)

        def stores(start, size, top, left, y, x, turn):
            for tile, times, columns in cut(size, self.n * wide_store):
                whole = x.length == out_columns
                for piece, pieces, rows in cut(x.length * (y.length if whole else 1), self.m):
                    def one(j, row, i):
                        first = (j + tile) * wide_store
                        return [encode(self.store(
                            start + first, (top + row) * out_columns + left + (i + piece) * self.m,
                            (start + first) * self.n, rows, columns,
                            sum_row(first, row * x.length + (i + piece) * self.m, turn)))]

                    yield from self.loop(times, lambda j: self.loop(1 if whole else y.length, lambda row: self.loop(
                        pieces, lambda i: one(j, row, i))))

        def places(block_at):
            """The block at every place, in a chain along each row of them."""
            def at(b):
                if sum(times for _, times, _ in across) == 1:
                    (left, _, x), = across
                    return self.chain([(tops, lambda v, turn, top=top, y=y: block_at(
                        turn, b, top + v * y.length, left, y, x)) for top, tops, y in down], block.turns)
                return [call for top, tops, y in down for call in self.loop(tops, lambda v: self.chain([(
                    lefts, lambda h, turn, left=left, x=x: block_at(turn, b, top + v * y.length, left + h * x.length, y, x))
                    for left, lefts, x in across], block.turns))]
            return self.loop(self.batch, at)

        def every_group(body):
            for first, times, size in groups:
                yield from self.loop(times, lambda g: body((g + first) * block.filters, size))

        def all_weights(start, size):
            taps, steps = self.used(down, across)
            for part, parts, rows, inner in _within(*steps, self.k):
                yield from self.loop(parts, lambda q: weights(start, size, taps, part + q, part + q, rows, inner))

        def image_of(turn, b, top, left, y, x):
            """The loads of a block's image, one by one."""
            at = b * self.height + top * w.stride[0] + -w.padding[0], left * w.stride[1] + -w.padding[1]
            return lambda *load: image(*at, y, x, turn, *load)

        def whole_image(*at):
            for load, times, columns, inner in self.loads(at[-1]):
                yield from self.loop(times, lambda p: image_of(*at)(load + p, columns, inner))

        def one_block(start, size, turn, at, load_image, load_weights, image_turn=0, first=()):
            b, top, *rest = at
            return ((*first, *biases(start, size, *rest[1:], turn)),
                    sums(start, size, *rest[1:], turn, image_turn, load_image, load_weights),
                    stores(start, size, b * out_rows + top, *rest, turn))

        def loaded(*_):
            return ()

        if block.weights_first or sum(times for _, times, _ in groups) == 1:
            once = self.places(block) == 1

            def at_place(start, size, turn, *at):
                load_weights = weights if once else loaded
                if block.turns == 1:
                    return one_block(start, size, turn, at, image_of(turn, *at), load_weights)
                return one_block(start, size, turn, at, loaded, load_weights, turn, whole_image(turn, *at))

            return tuple(every_group(lambda start, size: (
                *(() if once else all_weights(start, size)), *places(partial(at_place, start, size)))))

        def every_filter(b, top, left, y, x):
            at = b, top, left, y, x
            yield from whole_image(0, *at)
            yield from self.chain([(times, lambda g, turn, first=first, size=size: one_block(
                (g + first) * block.filters, size, turn, at, loaded, weights)) for first, times, size in groups], block.turns)

        return self.loop(self.batch, lambda b: [call for (top, tops, y), (left, lefts, x) in product(down, across)
                                                for call in self.loop(tops, lambda v: self.loop(lefts, lambda h: every_filter(
                                                    b, top + v * y.length, left + h * x.length, y, x)))])

    def store(self, tile, *fields):
        if self.exit is None:
            return Store(*fields)
        bits, relu = self.exit
        return ScaledStore(*fields, scale_bits=self.pick(bits, as_expr(tile)), relu=relu)


def plan_window(conv, design, *, name: str = "window", mapping: str | None = None, bias: bool = False,
                scale=None, relu: bool = False, shapes=None) -> CommandSchedule:
    """Plan ``conv`` on an image with its channels last and weights with their filters last.

    A ``scale`` makes each store return bytes. ``shapes`` are those of the image and weights when they are flattened:
    a window of one tap over ``[m, k]`` and ``[k, n]`` is a matrix product.
    """
    unit, window, filters = resolve(design, mapping), conv.window, conv.filters
    if (unit.operand_bytes, unit.sum_bytes) != (DTYPE_BYTES["i8"], DTYPE_BYTES["i32"]):
        raise ScheduleRefused(f"{unit.mapping} does not add bytes into 32-bit sums")
    if not bounded_signed_dot(design, unit.mapping, prod(window.kernel) * window.input_shape[-1]):
        raise ScheduleRefused(f"the {unit.mapping} numerical contract cannot represent the reduction")
    if scale is not None:
        scaled_i8_binding(design, unit.mapping, relu=relu)
        if isinstance(scale, GroupedScale) and not scale.fits(unit.tile[2]):
            raise ScheduleRefused(f"one store takes one scale, and its {unit.tile[2]} columns need several")
        scale = [scale_bits(scale.at(at) if isinstance(scale, GroupedScale) else scale)
                 for at in range(0, filters, unit.tile[2])]
    positions, depth = window.input_shape[0] * prod(window.output_spatial), window.input_shape[-1]
    image, weights = shapes or (window.input_shape, (*window.kernel, depth, filters))
    tensors = [TensorArg("lhs", image, "i8", "read"), TensorArg("rhs", weights, "i8", "read"),
               *([TensorArg("bias", (filters,), "i32", "read")] if bias else []),
               TensorArg("output", (positions, filters), "i32" if scale is None else "i8", "write")]
    if prod(window.kernel) == 1 and window.stride == (1, 1) and not any(window.padding):  # a product of all its pixels
        conv = Convolution(Window2D((1, 1, positions, depth), (1, 1)), None, None, None, None, filters, False)
    planner = _Planner(conv, unit, bias, None if scale is None else (scale, int(relu)))
    body = planner.schedule(planner.choose(), adapter(tensors).encode)
    return CommandSchedule(name, tuple(tensors), body, window=() if len(image) == 2 else (
        *window.kernel, *window.stride, *window.dilation, *window.padding))


def plan_function(function, design, *, name: str, mapping: str) -> CommandSchedule:
    """Plan an outlined convolution, or a product that ends in a bias or a scale. The body is checked first.

    The host hands the routine its operands in the order and layout this plans for.
    """
    block, attributes = function.body.block, function.attributes[PLACEMENT].data
    if "window" in attributes:
        conv = structured.window(SimpleNamespace(operands=block.args, results=block.last_op.operands),
                                 block=block, attributes=attributes)
        readout, bias = structured.window_readout(block), len(block.args) == 3
        weights = conv.weights.type.get_shape()
        shapes = conv.window.input_shape, tuple(weights[axis] for axis in conv.weight_permutation or range(len(weights)))
    else:
        readout, *others = structured.projections(function, block=block, attributes=attributes, scaled_only=False)
        shapes = tuple(block.args[at].type.get_shape() for at in readout.operands)
        if others or len(shapes[0]) != 2:
            raise ScheduleRefused("the dispatch is not one matrix product")
        ((m, k), (_, n)), bias = shapes, readout.bias is not None
        conv = Convolution(Window2D((1, 1, m, k), (1, 1)), None, None, None, None, n, False)
    return plan_window(conv, design, name=name, mapping=mapping, bias=bias, scale=readout.scale, relu=readout.relu,
                       shapes=shapes)
