"""Logical work and full-tile demand for discovered contraction regions."""

from math import prod

from merlin.compiler.frontend import ir
from merlin.compiler.semantic.panels import panel_choices


def output_panels(rows, columns, tile, *, accumulator_bits, storage_bytes):
    """Compare logical input sweeps when a rectangular group holds live partial sums.

    Count full output tiles, including tails. A group streams one reduction slice
    at a time and shares each input tile within that group. No reuse between
    groups is assumed. Actual allocation and transfer legality remain unchecked.
    """
    m, n, _ = tile
    if any(type(v) is not int or v <= 0 for v in (rows, columns, m, n, accumulator_bits, storage_bytes)):
        raise ValueError("output panels require positive static extents and a storage budget")
    tile_bytes = (m * n * accumulator_bits + 7) // 8
    slots = storage_bytes // tile_bytes
    grid_m, grid_n = (rows + m - 1) // m, (columns + n - 1) // n
    groups = []
    if slots:
        options = {(p.rows, p.columns) for p in panel_choices(rows, columns, tile, slots)}
        options.add((1, 1))
        for h, w in sorted(options):
            groups.append(dict(m_tiles=h, n_tiles=w, live_result_bytes=h * w * tile_bytes,
                               lhs_sweeps=(grid_n + w - 1) // w, rhs_sweeps=(grid_m + h - 1) // h))
    return dict(output_grid=[grid_m, grid_n], accumulator_bytes=storage_bytes,
                full_tile_bytes=tile_bytes, capacity_only_examples=groups)


def window_panels(design, mapping, convolution):
    """Per-image estimates from the actual mapping and accumulator precision."""
    spec = design.software["mappings"][mapping]
    reduction = design.numerics["reductions"][spec["reduction"]]
    bits = design.numerics["formats"][reduction["accumulator"]]["bits"]
    return output_panels(prod(convolution.window.output_spatial), convolution.filters, spec["tile"],
                         accumulator_bits=bits, storage_bytes=design.memory(spec["result_storage"])["bytes"])


def _packed(shapes, parameters):
    """Each tuple is (batch, M, N, K), in the mapping's tile order."""
    batch, m, n, k = shapes[0]
    if "row_stack" in parameters:
        return [(batch, sum(s[1] for s in shapes), n, k)]
    if "column_stack" in parameters:
        return [(batch, m, sum(s[2] for s in shapes), k)]
    if widths := parameters.get("row_batches"):
        return [(len(widths), m * widths[0], n, k)]
    return shapes


def annotate(rows, ops, sites, designs):
    """Only attach estimates to matched products. Keep semantic IDs stable."""
    mappings = {d.name: d.software.get("mappings", {}) for d in designs}
    shapes = {}
    for index, site in sites.items():
        if site.kind == "float" and (ir.fp32_matmul(ops[index]) or ir.fp32_batched_matmul(ops[index])):
            lhs, rhs = (v.type.get_shape() for v in ops[index].inputs)
            if min(*lhs, *rhs) > 0:
                shapes[site.site] = (prod(lhs[:-2]), lhs[-2], rhs[-1], lhs[-1])
        if site.kind == "integer":
            shape = ir.matrix_shape(ops[index])
            if len(shape) not in (3, 4):
                continue
            *batch, m, k, n = shape
            if min(*batch, m, n, k) > 0:
                shapes[site.site] = (prod(batch), m, n, k)

    for row in rows:
        if not all(site in shapes for site in row["sites"]):
            continue
        logical = [shapes[s] for s in row["sites"]]
        params = row["signature"].get("parameters", {})
        physical = _packed(logical, params)
        if window := params.get("direct_convolution"):
            # A packed gather may put filters on the left. Direct window
            # dispatches always write positions by filters.
            filters = window["filters"]
            _, _, _, channels = window["input_shape"]
            depth = prod(window["kernel"]) * channels
            physical = [(1, prod(logical[0]) // (filters * depth), filters, depth)]
        mapping = mappings.get(row["unit"], {}).get(row["signature"].get("mapping"), {})
        tile = mapping.get("tile")
        useful = sum(map(prod, logical))
        if useful != sum(map(prod, physical)):
            raise ValueError("grouped dispatch changed logical contraction work")
        row["work"] = {"useful_macs": useful}
        if not tile or len(tile) != 3 or any(type(t) is not int or t <= 0 for t in tile):
            continue
        padded = sum(batch * prod((d + t - 1) // t * t for d, t in zip(dims, tile, strict=True))
                     for batch, *dims in physical)
        row["work"].update(tile_mnk=list(tile), full_tile_macs=padded, shape_efficiency=useful / padded)
