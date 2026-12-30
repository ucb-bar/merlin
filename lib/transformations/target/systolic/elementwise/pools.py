"""Schedule the maximum over windows of a byte tensor on a unit whose stores can pool.

A store reads a small image from the partial-sum memory, one pixel a row, and writes the maximum over each window.
The border is filled with the lowest byte, so padding never wins. The tensors are ``[batch, rows, columns, channels]``.

    for each block of output pixels, and each tile of channels:
        fill the pixels outside the image, load those inside
        store the block

Blocks take turns in the memory's banks, so one loads while the last is stored.
"""

from __future__ import annotations

from itertools import groupby

from merlin.compiler.schedule.commands.ir import CommandSchedule, TensorArg
from merlin.compiler.target.systolic.dense.products import ScheduleRefused, resolve
from merlin.compiler.target.systolic.dense.windows import Loops, cut
from merlin.compiler.target.systolic.elementwise.sums import _call
from merlin.contracts.isa.operands import pooling_rows

LOWEST = -128


def _blocks(extent, outputs, per, size, stride, before):
    """Blocks of ``per`` outputs along one axis: ``(first block, how many, (outputs, pixels before the image, inside it))``."""
    def block(at):
        count, first = min(per, outputs - at * per), at * per * stride - before
        outside = max(0, -first)
        return count, outside, min(extent, first + (count - 1) * stride + size) - first - outside

    groups = [(shape, len(list(group))) for shape, group in groupby(map(block, range(-(-outputs // per))))]
    return [(sum(times for _, times in groups[:i]), times, shape) for i, (shape, times) in enumerate(groups)]


def plan_pool(window, design, *, name: str = "pool", storage: str | None = None) -> CommandSchedule:
    """Plan the maximum of signed bytes over ``window``, a square one without dilation."""
    unit, loops = resolve(design), Loops()
    bank = min(pooling_rows(design.isa, unit.sums), unit.sum_rows)
    (size, *sizes), (stride, *strides) = window.kernel, window.stride
    if not bank or storage not in (None, unit.sums) or unit.operand_bytes != 1:
        raise ScheduleRefused(f"no store of {design.name} takes the maximum of bytes in {unit.sums}")
    if sizes != [size] or strides != [stride] or window.dilation != (1, 1) or size * size > bank:
        raise ScheduleRefused(f"no store pools a window of {window.kernel} by {window.stride}")
    m, _, n = unit.tile
    batch, height, width, channels = window.input_shape
    rows, columns = window.output_spatial
    extent = lambda outputs: (outputs - 1) * stride + size  # noqa: E731

    def cost(across):
        """Loads per output, then rows, of a block ``across`` outputs wide and as high as a bank allows."""
        high = min(rows, (bank // extent(across) - size) // stride + 1)
        return extent(high) * -(-extent(across) // m) / (high * across), extent(high) * extent(across), high, across

    *_, high, across = min(cost(c) for c in range(1, columns + 1) if extent(c) * size <= bank)
    top, left = window.padding[:2]

    def block(image, y, x, channel, lanes, area, down, over):
        (out_rows, above, lines), (out_columns, before, pixels) = down, over
        line = extent(out_columns)

        def fill(first, count):
            for at, times, size_ in cut(count, m):
                yield from loops.loop(times, lambda i: [_call("sum_fill", rows=size_, cols=lanes, value=LOWEST,
                                                              accumulator_row=area + first + (i + at) * m)])

        def load(row):
            """One line of the image: its border, then its pixels."""
            held = (row + above) * line
            at = ((image * height + y * (high * stride) + row + (above - top)) * width + x * (across * stride) + (before - left)) * channels
            for first, count in ((0, before), (before + pixels, line - before - pixels)):
                yield from fill(held + first, count)
            for first, times, count in cut(pixels, m):
                yield from loops.loop(times, lambda i: [_call(
                    "sum_load", ("input", at + (i + first) * (m * channels) + channel), rows=count, cols=lanes, stride=channels,
                    accumulator_row=area + held + before + (i + first) * m, accumulate=0)])

        yield from fill(0, above * line)
        yield from loops.loop(lines, lambda row: tuple(load(row)))
        yield from fill((above + lines) * line, (extent(out_rows) - above - lines) * line)
        yield _call("pool_store", ("output", ((image * rows + y * high) * columns + x * across) * channels + channel),
                    out_rows=out_rows, out_columns=out_columns, line=columns, rows=extent(out_rows), columns=line, cols=lanes,
                    stride=channels, accumulator_row=area)

    def deep(image, y, x, down, over):
        """Every tile of channels, as many at a time as there are banks."""
        turns = unit.sum_rows // bank
        for first, times, lanes in cut(channels, n):
            for at, rounds, together in cut(times, turns):
                yield from loops.loop(rounds, lambda i: [call for turn in range(together) for call in block(
                    image, y, x, ((i + at) * turns + first + turn) * n, lanes, turn * bank, down, over)])

    body = loops.loop(batch, lambda image: [
        call for row, down_times, down in _blocks(height, rows, high, size, stride, top)
        for call in loops.loop(down_times, lambda y: [
            call for column, over_times, over in _blocks(width, columns, across, size, stride, left)
            for call in loops.loop(over_times, lambda x: tuple(deep(image, y + row, x + column, down, over)))])])
    tensors = (TensorArg("input", tuple(window.input_shape), "i8", "read"),
               TensorArg("output", (batch, rows, columns, channels), "i8", "write"))
    return CommandSchedule(name, tensors, body, offset=LOWEST,
                           window=(*window.kernel, *window.stride, *window.dilation, *window.padding))
