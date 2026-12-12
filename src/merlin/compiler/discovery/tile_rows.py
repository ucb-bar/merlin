"""Prove that packing selected input rows preserves a pair of ordered tile reductions."""

from xdsl.dialects import builtin, func, tensor
from xdsl.ir import Operation

from merlin.compiler.frontend import ir
from merlin.contracts.dialects.virtual import virtual_tile_signatures


def selected_product_rows(concat, is_product, tile_mnk):
    """Return the two distinct producers and their ordered full-width row selections."""
    if concat.dim.value.data != 0 or len(concat.inputs) != 2:
        return None
    m, n, _ = tile_mnk
    if concat.result.type.get_shape() != (m, n):
        return None
    ranges, products = [], []
    for value in concat.inputs:
        op = value.owner
        if not isinstance(op, tensor.ExtractSliceOp) or len(op.operands) != 1:
            return None
        dot = op.source.owner
        if not is_product(dot) or dot.parent is not concat.parent or op.parent is not concat.parent:
            return None
        offsets, sizes, strides = [tuple(x.get_values()) for x in
                                   (op.static_offsets, op.static_sizes, op.static_strides)]
        if (len(offsets) != 2 or len(sizes) != 2 or strides != (1, 1)
                or offsets[1] != 0 or sizes[1] != n or offsets[0] < 0 or sizes[0] < 1
                or offsets[0] + sizes[0] > m or value.type.get_shape() != sizes
                or value.type.element_type != op.source.type.element_type
                or value.type.encoding != op.source.type.encoding
                or concat.result.type != op.source.type):
            return None
        ranges.append((offsets[0], sizes[0]))
        products.append(dot)
    if products[0] is products[1] or sum(size for _, size in ranges) != m:
        return None
    return products, ranges


def row_packing_matches(module, is_product, tile_mnk):
    """Return (concat, row ranges) for the straight-line tile language we can materialize."""
    functions = list(module.ops)
    if (len(functions) != 1 or not isinstance(functions[0], func.FuncOp)
            or len(functions[0].body.blocks) != 1):
        return []
    operations = functions[0].body.block.ops
    if any(not isinstance(op, (tensor.ExtractSliceOp, tensor.ConcatOp, func.ReturnOp))
           and not is_product(op) for op in operations):
        return []
    matches = []
    for op in operations:
        if isinstance(op, tensor.ConcatOp) and (selection := selected_product_rows(op, is_product, tile_mnk)):
            (left, right), ranges = selection
            if left.operands[1] is right.operands[1]:
                matches.append((op, ranges))
    return matches


def product_metadata_supported(op):
    return (not op.regions and not op.successors and not op.properties
            and all(key.startswith("prov.") or (op.name == "builtin.unregistered" and key == "op_name__")
                    for key in op.attributes))


def _is_virtual_product(op, name, types):
    # Unregistered IR does not enforce the generated dialect verifier. Check its exact
    # dense tensor signature and reject extra semantics a row rewrite could discard.
    return (isinstance(op, Operation) and ir.op_name(op) == name
            and product_metadata_supported(op)
            and tuple(v.type for v in op.operands) == types[:2]
            and tuple(v.type for v in op.results) == types[2:])


def row_candidates(design, module):
    """Identify a checked equality in typed or generic-form IR without changing the module."""
    if not any(isinstance(op, tensor.ConcatOp) for op in module.walk()):
        return []
    positions = {op: i for i, op in enumerate(ir.entry_function(module).body.block.ops)}
    candidates = []
    for mapping, signature in virtual_tile_signatures(design).items():
        name = f"{design.name}_tile.{mapping}"
        dtypes = (signature.element, signature.element, signature.result)
        types = tuple(builtin.TensorType(getattr(builtin, dtype), shape)
                      for dtype, shape in zip(dtypes, signature.shapes, strict=True))
        matches = row_packing_matches(module, lambda op: _is_virtual_product(op, name, types), signature.mnk)
        for op, ranges in matches:
            candidates.append({"rule": "tile-rows", "root": positions[op], "mapping": mapping,
                               "row_ranges": [list(pair) for pair in ranges], "tile_mnk": list(signature.mnk)})
    return candidates
