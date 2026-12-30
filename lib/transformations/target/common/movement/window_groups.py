"""Share direct window transfers across a rectangular group of output tiles.

The caller owns contiguous NHWC and HWIO views. Each step covers the same
K interval for all outputs. Hold one input tile per spatial tile, stream one
weight tile at a time and keep every output live until the final step.
Offsets are in elements. The backend owns allocation, issue and completion.
"""

from dataclasses import dataclass
from math import prod

from merlin.compiler.semantic.convolution import Window2D
from merlin.compiler.semantic.panels import Panel, panel_choices
from merlin.compiler.target.common.movement.windows import RowSpan, window_spans
from merlin.contracts.hardware import partials
from merlin.contracts.numerics.arithmetic import bounded_signed_dot


@dataclass(frozen=True)
class WindowStep:
    weight_row: int
    depth: int
    inputs: tuple[tuple[RowSpan, ...], ...]


def _tiles(start, rows, tile_m):
    return tuple((i, min(start + rows - i, tile_m)) for i in range(start, start + rows, tile_m))


def _masks(inputs):
    # Scanline breaks are common across taps. A change of mask is a
    # mandatory cut: a contiguous real load cannot implement mixed padding.
    return tuple(tuple((s.rows, s.first is None) for s in spans) for spans in inputs)


def window_steps(window, start, rows, tile_m, tile_k):
    """Partition one group of flattened positions. No padded image is allocated."""
    if (type(window) is not Window2D or any(type(i) is not int or i <= 0 for i in (rows, tile_m, tile_k))
            or type(start) is not int or not 0 <= start < start + rows <= window.input_shape[0] * prod(window.output_spatial)):
        raise ValueError("invalid group extent")
    channels = window.input_shape[-1]
    blocks = _tiles(start, rows, tile_m)
    kh, kw = window.kernel
    result = []
    for y in range(kh):
        x = 0
        while x < kw:
            def gather(column):
                return tuple(window_spans(window, first, count, (y, column), 0, channels)
                             for first, count in blocks)

            first = gather(x)
            end = x + 1
            if window.dilation[1] == 1 and channels % tile_k:
                mask = _masks(first)
                while end < kw and _masks(gather(end)) == mask:
                    end += 1
            width = (end - x) * channels
            for offset in range(0, width, tile_k):
                inputs = tuple(tuple(
                    s if s.first is None else RowSpan(s.local, s.rows, s.first + offset, s.stride)
                    for s in spans) for spans in first)
                result.append(WindowStep((y * kw + x) * channels + offset, min(tile_k, width - offset), inputs))
            x = end
    return tuple(result)


def check_window_steps(window, start, rows, tile_m, tile_k, steps):
    """Check every source interval against the original scalar window equation."""
    if type(window) is not Window2D:
        raise ValueError("expected a window")
    batch, h, w, c = window.input_shape
    oh, ow = window.output_spatial
    if (any(type(i) is not int or i <= 0 for i in (rows, tile_m, tile_k))
            or type(start) is not int or not 0 <= start < start + rows <= batch * oh * ow):
        raise ValueError("invalid group extent")
    k = 0
    for step in steps:
        if (type(step) is not WindowStep or type(step.weight_row) is not int or step.weight_row != k
                or type(step.depth) is not int or not 0 < step.depth <= tile_k
                or len(step.inputs) != (rows + tile_m - 1) // tile_m):
            raise ValueError("incorrect weight interval or input tile count")
        for index, spans in enumerate(step.inputs):
            used = 0
            extent = min(tile_m, rows - index * tile_m)
            for s in spans:
                if (type(s) is not RowSpan or any(type(v) is not int for v in (s.local, s.rows, s.stride))
                        or s.local != used or not 0 < s.rows <= extent - used or s.stride < 0
                        or (s.first is not None and type(s.first) is not int)
                        or (s.first is None and s.stride)):
                    raise ValueError("invalid window destination")
                for j in range(s.rows):
                    b, pos = divmod(start + index * tile_m + used + j, oh * ow)
                    y, x = divmod(pos, ow)
                    # A unit-stride segment inside one tap is contiguous. Check
                    # its first element and each crossing into a different tap.
                    offset = 0
                    while offset < step.depth:
                        tap, channel = divmod(k + offset, c)
                        ky, kx = divmod(tap, window.kernel[1])
                        iy = y * window.stride[0] + ky * window.dilation[0] - window.padding[0]
                        ix = x * window.stride[1] + kx * window.dilation[1] - window.padding[1]
                        expected = None
                        if 0 <= iy < h and 0 <= ix < w:
                            expected = ((b * h + iy) * w + ix) * c + channel
                        actual = None if s.first is None else s.first + j * s.stride + offset
                        if actual != expected:
                            raise ValueError("window step changes source or padding")
                        offset += c - channel
                used += s.rows
            if used != extent:
                raise ValueError("incomplete input tile")
        k += step.depth
    if k != prod(window.kernel) * c:
        raise ValueError("incomplete window depth")


def _limits(design, mapping, window, filters, *, reserved_inputs=0, reserved_results=0):
    """Return logical groups for exact signed windows, with reservations in storage rows.

    Requires disjoint row-addressed operand and result storage and a proved
    signed dot. Bias and any scaled readout remain outside the dot. A target
    must still check physical addresses, transfer limits and command ordering.
    """
    if type(window) is not Window2D or type(filters) is not int or filters < 1:
        raise ValueError("expected a window and a positive filter count")
    spec = design.software["mappings"][mapping]
    if any(type(v) is not int or v < 0 for v in (reserved_inputs, reserved_results)):
        raise ValueError("invalid reserved row count")
    depth = prod(window.kernel) * window.input_shape[3]
    if max(depth * filters, prod(window.output_spatial) * window.input_shape[0] * filters) >= 1 << 63:
        raise ValueError("window exceeds signed index range")
    if not bounded_signed_dot(design, mapping, depth):
        raise ValueError("cannot regroup a reduction without an exact signed dot")
    if spec["operation"] != "matmul" or spec["transpose_weights"]:
        raise ValueError("requires a K by N weight tile")
    facts = partials.derive(design, mapping)
    if not facts.get("continues", (0,))[0] or "live_tiles" not in facts:
        raise ValueError("unknown partial-sum storage or continuation")
    src = design.memory(spec["operand_storage"])
    dst = design.memory(spec["result_storage"])
    if (spec["operand_storage"] == spec["result_storage"]
            or any(s["address_unit"]["kind"] != "local_row" for s in (src, dst))):
        raise ValueError("requires separate row-addressed storage")
    m, n, k = spec["tile"]

    def rows(height, width, memory):
        return height * ((width + memory["row_elements"] - 1) // memory["row_elements"])

    inputs = (src["rows"] - reserved_inputs - rows(k, n, src)) // rows(m, k, src)
    results = (dst["rows"] - reserved_results) // rows(m, n, dst)
    if min(inputs, results) <= 0:
        raise ValueError("insufficient rows for a live tile")
    return spec["tile"], min(results, facts["live_tiles"][0]), inputs


def window_panels(design, mapping, window, filters, *, reserved_inputs=0, reserved_results=0):
    """Non-dominated rectangular groups after reserving operand and accumulator rows."""
    tile, results, inputs = _limits(design, mapping, window, filters, reserved_inputs=reserved_inputs,
                                    reserved_results=reserved_results)
    return panel_choices(prod(window.output_spatial), filters, tile, results, max_lhs_tiles=inputs)


def emit_window_group(design, mapping, window, filters, panel, lower, *, reserved_inputs=0, reserved_results=0):
    """Emit checked logical loads, products and final stores. Callbacks are synchronous.

    Each input is loaded once per group and step, each weight once per column
    tile and step. The backend maps local input and result slot indices to
    physical storage. Apply bias, scaling and narrowing once at final store.
    """
    if type(panel) is not Panel or not callable(lower):
        raise ValueError("expected an output panel and a lowering callback")
    tile, slots, inputs = _limits(design, mapping, window, filters, reserved_inputs=reserved_inputs,
                                  reserved_results=reserved_results)
    m, n, k = tile
    if (any(type(v) is not int or v <= 0 for v in (panel.rows, panel.columns))
            or panel.rows * panel.columns > slots or panel.rows > inputs):
        raise ValueError("panel exceeds available storage")
    count = prod(window.output_spatial)
    for image in range(window.input_shape[0]):
        for first in range(0, count, panel.rows * m):
            start = image * count + first
            rows = min(panel.rows * m, count - first)
            blocks = _tiles(start, rows, m)
            steps = window_steps(window, start, rows, m, k)
            check_window_steps(window, start, rows, m, k, steps)
            for col in range(0, filters, n * panel.columns):
                columns = _tiles(col, min(n * panel.columns, filters - col), n)
                for step in steps:
                    for i, spans in enumerate(step.inputs):
                        for span in spans:
                            lower("input", i, span, step.depth)
                    for j, (x, width) in enumerate(columns):
                        lower("weight", step.weight_row, x, step.depth, width)
                        for i, (_, height) in enumerate(blocks):
                            lower("product", i, i * len(columns) + j, height, width, step.depth, step.weight_row == 0)
                for i, (y, height) in enumerate(blocks):
                    for j, (x, width) in enumerate(columns):
                        lower("store", i * len(columns) + j, y, x, height, width)
