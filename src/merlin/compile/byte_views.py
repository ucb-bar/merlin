"""Byte-range views: drop pure data-movement regions that copy a contiguous byte range.

A selected region is a *byte view* when its only computation reads one dense
operand and its dense result equals the operand's bytes ``[offset, offset +
result bytes)`` in the same element type. Then the consumer can read the
operand's storage directly: the region needs no copy, no launch and no
transfer. The proof is algebraic over the source operation:

* ``reshape``/``copy`` with equal element counts preserve dense row-major
  order: offset 0.
* ``gather`` with one in-bounds affine source map and an identity result map
  reads source element ``offset + sum_j c_j * i_j`` (flattened) for result
  index ``i``. The result is dense, so the read is the contiguous range iff
  every loop dimension of extent above one has flattened source stride equal
  to its dense result stride. Size-one dimensions never vary.

``select_byte_views`` (opt-in plan pass) rewrites every proven, non-result
region to placement ``view``. Outlining re-proves it and emits a ``view``
dispatch node; arena planning places the result inside its operand (or, for an
application input or constant, addresses the operand's own storage); the
generated call only checks that the bound result pointer is the operand
pointer plus the proven offset. Unproven regions keep their compiled route.
"""

from __future__ import annotations

from dataclasses import replace
from math import prod

from merlin.compile.layout_c import _element_bytes, _flat_map

BYTE_VIEW = "view"
BYTE_VIEW_IMPLEMENTATION = "byte_view"
BYTE_VIEW_POLICY = "byte-range-views-v1"


def _dense_strides(shape):
    return tuple(prod(shape[index + 1 :]) for index in range(len(shape)))


def byte_view_offset(region) -> int | None:
    """Return the proven byte offset of a byte-view region, or ``None``."""
    if region.physical_extents or region.boundary_layouts or region.output_layouts:
        return None
    pure = [node for node in region.nodes if node.effect == "pure"]
    if len(pure) != 1 or region.outputs != (pure[0].id,):
        return None
    output = pure[0]
    if output.op not in {"reshape", "copy", "gather"} or output.attrs or len(output.inputs) != 1:
        return None
    operand = region.node(output.inputs[0])
    leaves = [node for node in region.nodes if node.effect != "pure"]
    if (
        leaves != [operand]
        or operand.effect not in {"input", "constant"}
        or (operand.type.dtype, operand.type.numerical_policy) != (output.type.dtype, output.type.numerical_policy)
    ):
        return None
    try:
        width = _element_bytes(output.type.dtype)
    except ValueError:
        return None
    shape, source_shape = tuple(output.type.shape), tuple(operand.type.shape)
    if output.op in {"reshape", "copy"}:
        if output.index_maps or prod(shape) != prod(source_shape):
            return None
        return 0
    from merlin.semantic_compiler.model import pointwise_identity_maps

    if len(output.index_maps) != 2 or output.index_maps[1] != pointwise_identity_maps(len(shape), 1)[0]:
        return None
    mapping = output.index_maps[0]
    try:
        _flat_map(mapping, shape, source_shape)  # every per-dimension index stays in bounds
    except ValueError:
        return None
    source_strides = _dense_strides(source_shape)
    offset = sum(o * s for o, s in zip(mapping.offsets, source_strides, strict=True))
    result_strides = _dense_strides(shape)
    for loop, extent in enumerate(shape):
        stride = sum(row[loop] * s for row, s in zip(mapping.coefficients, source_strides, strict=True))
        if extent > 1 and stride != result_strides[loop]:
            return None
    if offset < 0 or offset + prod(shape) > prod(source_shape):
        return None
    return offset * width


def select_byte_views(source, plan):
    """Rewrite proven byte-view regions of a selected plan to placement ``view``.

    A region that produces an application result keeps its route (results are
    caller-owned storage). Ports keep their selected representations.
    """
    from merlin.compile.semantic_regions import extract_semantic_region

    pure = [node.id for node in source.nodes if node.effect == "pure"]
    selected = []
    for item in plan.selected:
        offset = None
        if len(item.nodes) == 1 and len(item.inputs) == 1 and len(item.outputs) == 1:
            region = extract_semantic_region(source, (pure[item.nodes[0]],))
            if not set(region.outputs) & set(source.outputs):
                offset = byte_view_offset(region)
        if offset is None:
            selected.append(item)
            continue
        metadata = tuple(
            sorted(
                [(key, value) for key, value in item.metadata if key not in {"kind", "byte_offset"}]
                + [("byte_offset", str(offset)), ("kind", BYTE_VIEW_IMPLEMENTATION)]
            )
        )
        selected.append(replace(item, implementation=BYTE_VIEW_IMPLEMENTATION, placement=BYTE_VIEW, metadata=metadata))
    return replace(plan, selected=tuple(selected))


def checked_view_offset(region, alternative) -> int:
    """Re-prove a selected view region; refuse a provider claim that fails."""
    offset = byte_view_offset(region)
    claimed = dict(alternative.metadata).get("byte_offset")
    if offset is None or claimed != str(offset) or alternative.implementation != BYTE_VIEW_IMPLEMENTATION:
        raise ValueError(f"selected byte view {alternative.id!r} is not a proven contiguous byte range")
    return offset


def byte_view_region(region, alternative, name):
    """Return the C call of a byte view: check the bound result pointer, copy nothing."""
    from merlin.compile.semantic_application import CompiledCRegion

    offset = checked_view_offset(region, alternative)
    operand = next(node.id for node in region.nodes if node.effect != "pure")
    symbol = name + "_byte_view"
    upper = symbol.upper()
    header = f"""#ifndef {upper}_H
#define {upper}_H
int {symbol}(void *context, const void *const *inputs, void *const *outputs);
#endif
"""
    body = f"""#include "{name}.h"
/* Byte view: result bytes are operand bytes [{offset}, {offset} + result bytes).
 * The application binds the result inside the operand; nothing is copied. */
int {symbol}(void *context, const void *const *inputs, void *const *outputs) {{
  (void)context;
  return (const unsigned char *)outputs[0] == (const unsigned char *)inputs[0] + {offset}u ? 0 : -1;
}}
"""
    return CompiledCRegion(
        symbol,
        name + ".h",
        (operand,),
        region.outputs,
        {name + ".h": header.encode(), name + ".c": body.encode()},
        (),
        (),
        {
            "kind": BYTE_VIEW_IMPLEMENTATION,
            "byte_offset": offset,
            "source_request_digest": region.digest(),
            "runtime_arithmetic": "none; result aliases operand storage",
        },
    )


def view_storage(graph, plan):
    """Return ``(aliases, external_views)`` arena requirements of view nodes.

    A view of an owned intermediate is an arena alias; a view whose storage root
    is caller-owned (application input, constant or result) addresses that
    buffer directly. Chains of views resolve to their storage root.
    """
    selected = {item.id: item for item in plan.selected}
    external = {key for key, buffer in graph.buffers.items() if buffer.kind in ("arg", "const")} | set(graph.results)
    aliases, views = [], {}
    for node in graph.nodes:
        if node.kind != "view":
            continue
        item = selected[node.prov["selected_region"]]
        if item.placement != BYTE_VIEW or len(node.inputs) != 1 or len(node.outputs) != 1:
            raise ValueError("view node differs from its selected byte view")
        (parent,), (output,) = node.inputs, node.outputs
        offset = int(dict(item.metadata)["byte_offset"])
        if output in external:
            raise ValueError("a byte view cannot define caller-owned storage")
        if parent in views:
            root, base = views[parent]
            views[output] = (root, base + offset)
        elif parent in external:
            views[output] = (parent, offset)
        else:
            aliases.append((output, parent, offset))
    return tuple(aliases), tuple((name, root, offset) for name, (root, offset) in views.items())
