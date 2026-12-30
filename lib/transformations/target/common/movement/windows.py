"""Split an NHWC window gather into strided rows and explicit padding.

All offsets are in logical elements. A target must still admit the physical
pitch, row widths, zero fill and synchronization. Never read a padded address.
"""

from dataclasses import dataclass
from math import prod

from merlin.compiler.semantic.convolution import Window2D


@dataclass(frozen=True)
class RowSpan:
    local: int
    rows: int
    first: int | None
    stride: int


def _validate(window, start, rows, tap, channel, columns):
    if type(window) is not Window2D:
        raise ValueError("expected a typed convolution window")
    window.__post_init__()
    if len(tap) != 2 or any(type(i) is not int for i in (start, rows, *tap, channel, columns)):
        raise ValueError("expected static integer coordinates")
    total = window.input_shape[0] * prod(window.output_spatial)
    if not (0 <= start < start + rows <= total and 0 <= channel < channel + columns <= window.input_shape[3]
            and all(0 <= t < k for t, k in zip(tap, window.kernel, strict=True))):
        raise ValueError("window fragment outside its logical extent")


def window_spans(window, start, rows, tap, channel, columns):
    """Partition a tile by output scanline and the valid interval of one tap."""
    _validate(window, start, rows, tap, channel, columns)
    _, height, width, channels = window.input_shape
    oh, ow = window.output_spatial
    sy, sx = window.stride
    dy, dx = window.dilation
    top, left, _, _ = window.padding
    x_shift = tap[1] * dx - left
    begin = -(x_shift // sx)
    end = (width - 1 - x_shift) // sx + 1
    spans = []
    used = 0
    while used < rows:
        image, pos = divmod(start + used, oh * ow)
        y, x = divmod(pos, ow)
        iy = y * sy + tap[0] * dy - top
        stop = min(ow, x + rows - used)
        lo = min(stop, max(x, begin))
        hi = min(stop, max(lo, end))
        if not 0 <= iy < height or lo == hi:
            spans.append(RowSpan(used, stop - x, None, 0))
        else:
            if lo > x:
                spans.append(RowSpan(used, lo - x, None, 0))
            first = ((image * height + iy) * width + lo * sx + x_shift) * channels + channel
            spans.append(RowSpan(used + lo - x, hi - lo, first, sx * channels))
            if hi < stop:
                spans.append(RowSpan(used + hi - x, stop - hi, None, 0))
        used += stop - x
    return tuple(spans)


def check_spans(window, start, rows, tap, channel, columns, spans):
    """Independently expand every proposed destination and check scalar NHWC indexing."""
    _validate(window, start, rows, tap, channel, columns)
    _, height, width, channels = window.input_shape
    oh, ow = window.output_spatial
    used = 0
    for span in spans:
        if (type(span) is not RowSpan or type(span.local) is not int or span.local != used
                or type(span.rows) is not int or not 0 < span.rows <= rows - used
                or type(span.stride) is not int or span.stride < 0
                or (span.first is not None and type(span.first) is not int)
                or (span.first is None and span.stride != 0)):
            raise ValueError("invalid window span or destination coverage")
        for i in range(span.rows):
            line, x = divmod(start + used + i, ow)
            b, y = divmod(line, oh)
            iy = y * window.stride[0] - window.padding[0] + tap[0] * window.dilation[0]
            ix = x * window.stride[1] - window.padding[1] + tap[1] * window.dilation[1]
            expected = None
            if 0 <= iy < height and 0 <= ix < width:
                expected = ((b * height + iy) * width + ix) * channels + channel
            actual = None if span.first is None else span.first + i * span.stride
            if actual != expected:
                raise ValueError("window span changes a source element or padding")
        used += span.rows
    if used != rows:
        raise ValueError("incomplete window span coverage")


def emit_window_spans(window, builder, transfer, *, start, rows, tap, channel, base):
    """Lower bounded runs without unrolling pixels. The parent owns all coordinate bounds.

    transfer(first, pitch, local, count, zero) receives a positive dynamic count.
    A zero fill always uses the sentinel (0, 0), never an image pointer.
    """
    if type(window) is not Window2D or type(rows) is not int or rows <= 0:
        raise ValueError("expected a positive static row count")
    _, height, width, channels = window.input_shape
    oh, ow = window.output_spatial
    sy, sx = window.stride
    dy, dx = window.dilation
    top, left, _, _ = window.padding
    if width + left + sx >= 1 << 63 or rows > window.input_shape[0] * oh * ow:
        raise ValueError("span exceeds its window or signed index range")
    op, select, cmp = builder.op, builder.select, builder.cmp

    def minimum(a, b):
        return select(cmp("ult", a, b), a, b)

    def prefix(bound, offset, count):
        # Number of positions with offset + i * sx < bound. Clamp before subtracting.
        last = select(cmp("ult", offset, bound), offset, bound)
        distance = op("sub", bound, last)
        return minimum(count, op("udiv", op("add", distance, sx - 1), sx))

    def fill(local, count):
        builder.branch(cmp("ult", 0, count), lambda: transfer(0, 0, local, count, True), lambda: None)

    used = 0
    for _ in range(1 + (rows + ow - 2) // ow):
        line, x = op("udiv", op("add", start, used), ow), op("urem", op("add", start, used), ow)
        b, y = op("udiv", line, oh), op("urem", line, oh)
        count = minimum(op("sub", rows, used), op("sub", ow, x))
        local = op("add", base, used)
        iy = op("sub", op("add", op("mul", y, sy), op("mul", tap[0], dy)), top)
        offset = op("add", op("mul", x, sx), op("mul", tap[1], dx))
        lo, hi = prefix(left, offset, count), prefix(left + width, offset, count)
        valid = op("and", cmp("ult", iy, height), cmp("ult", lo, hi), "i1")

        def load():
            fill(local, lo)
            ix = op("sub", op("add", offset, op("mul", lo, sx)), left)
            pixel = op("add", op("mul", op("add", op("mul", b, height), iy), width), ix)
            first = op("add", op("mul", pixel, channels), channel)
            transfer(first, sx * channels, op("add", local, lo), op("sub", hi, lo), False)
            fill(op("add", local, hi), op("sub", count, hi))

        builder.branch(valid, load, lambda: fill(local, count))
        used = op("add", used, count)


@dataclass(frozen=True)
class ReductionRun:
    """Matching offsets in a padded NHWC window and its flattened HWIO weights."""

    input_delta: int
    weight_row: int
    depth: int


def reduction_runs(window: Window2D, tile_k: int, *, padded_shape: tuple[int, ...]) -> tuple[ReductionRun, ...]:
    """Join consecutive reduction indices while preserving the original order.

    The caller owns a contiguous, zero-padded input, including all four halo
    sides. Add input_delta to the top-left address of the output's receptive
    field. No block may depend on a channel or a tap of the next scanline.
    Only use with an exact reduction, or one whose rounding boundaries match.
    """
    if type(window) is not Window2D or type(tile_k) is not int or tile_k <= 0:
        raise ValueError("expected a typed window and positive reduction width")
    batch, h, w, c = window.input_shape
    top, left, bottom, right = window.padding
    shape = (batch, h + top + bottom, w + left + right, c)
    if (padded_shape != shape or any(type(i) is not int for i in padded_shape)
            or prod(shape) >= 1 << 63):
        raise ValueError("expected the complete bounded padded NHWC shape")
    kh, kw = window.kernel
    dy, dx = window.dilation
    group = kw if dx == 1 else 1
    width = c * group
    return tuple(
        ReductionRun((y * dy * shape[2] + x * dx) * c + offset,
                     (y * kw + x) * c + offset, min(tile_k, width - offset))
        for y in range(kh)
        for x in range(0, kw, group)
        for offset in range(0, width, tile_k)
    )


def check_reduction_runs(window, tile_k, runs, *, padded_shape):
    """Check every input and filter coordinate against the scalar tap equation."""
    if type(window) is not Window2D or type(tile_k) is not int or tile_k <= 0:
        raise ValueError("expected a typed window and positive reduction width")
    n, h, w, c = window.input_shape
    top, left, bottom, right = window.padding
    if (padded_shape != (n, top + h + bottom, left + w + right, c)
            or any(type(i) is not int for i in padded_shape) or prod(padded_shape) >= 1 << 63):
        raise ValueError("invalid padding or extent")
    k = 0
    for run in runs:
        if (type(run) is not ReductionRun or any(type(v) is not int for v in
                (run.input_delta, run.weight_row, run.depth)) or not 0 < run.depth <= tile_k
                or run.weight_row != k):
            raise ValueError("incorrect reduction order, coverage or depth")
        for i in range(run.depth):
            tap, channel = divmod(k, c)
            y, x = divmod(tap, window.kernel[1])
            expected = (y * window.dilation[0] * padded_shape[2] + x * window.dilation[1]) * c + channel
            if y >= window.kernel[0] or run.input_delta + i != expected:
                raise ValueError("reduction run reads a different input")
            k += 1
    if k != prod(window.kernel) * c:
        raise ValueError("incomplete reduction")
