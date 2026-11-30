"""Equality saturation for independent rows of two pure, ordered tile products."""

from xdsl.dialects import builtin, equivalence, func, tensor
from xdsl.transforms.eqsat_add_costs import EqsatAddCostsPass
from xdsl.transforms.eqsat_create_egraphs import EqsatCreateEgraphsPass
from xdsl.transforms.eqsat_extract import EqsatExtractPass


def _row_slice(value, start, rows):
    ty = value.type
    width = ty.get_shape()[1]
    return tensor.ExtractSliceOp(value, [start, 0], [rows, width], [1, 1],
                                 builtin.TensorType(ty.element_type, (rows, width)))


def _guard(concat, tile_op, tile_mnk):
    """Require two full-width row selections, two independent tiles and an identical RHS."""
    if concat.dim.value.data != 0 or len(concat.inputs) != 2:
        return None
    m, n, k = tile_mnk
    if concat.result.type.get_shape() != (m, n):
        return None
    ranges, products = [], []
    for value in concat.inputs:
        op = value.owner
        if not isinstance(op, tensor.ExtractSliceOp) or len(op.operands) != 1:
            return None
        dot = op.source.owner
        if not isinstance(dot, tile_op) or dot.parent is not concat.parent or op.parent is not concat.parent:
            return None
        offsets, sizes, strides = [tuple(x.get_values()) for x in
                                   (op.static_offsets, op.static_sizes, op.static_strides)]
        if (len(offsets) != 2 or len(sizes) != 2 or strides != (1, 1)
                or offsets[1] != 0 or sizes[1] != n or offsets[0] < 0 or sizes[0] < 1
                or offsets[0]+sizes[0] > m or value.type.get_shape() != sizes
                or value.type.element_type != op.source.type.element_type
                or not value.type.encoding == op.source.type.encoding):
            return None
        ranges.append((offsets[0], sizes[0]))
        products.append(dot)
    if (products[0] is products[1] or products[0].operands[1] is not products[1].operands[1]
            or sum(size for _, size in ranges) != m):
        return None
    return ranges


def add_row_packing(module, ctx, tile_op, tile_mnk):
    """Add to the e-class of each legal concat using its checked input ranges."""
    module.verify()
    # Limit the pass to a single isolated straight-line function whose operations
    # this experiment can model. The upstream create pass visits top-level
    # function operations and extraction erases unused alternatives.
    functions = list(module.body.block.ops)
    if (len(functions) != 1 or not isinstance(functions[0], func.FuncOp)
            or len(functions[0].body.blocks) != 1):
        return []
    if any(not isinstance(op, (tile_op, tensor.ExtractSliceOp, tensor.ConcatOp, func.ReturnOp))
           for op in functions[0].body.block.ops):
        return []
    matches = [(op, rows) for op in module.walk() if isinstance(op, tensor.ConcatOp)
               and (rows := _guard(op, tile_op, tile_mnk)) is not None]
    if not matches:
        return []
    EqsatCreateEgraphsPass().apply(ctx, module)
    for op, ranges in matches:
        # The create pass places a singleton class between each pair of SSA operations.
        root = next(iter(op.result.uses)).operation
        slices = [value.owner.arguments[0].owner for value in op.inputs]
        products = [part.source.owner.arguments[0].owner for part in slices]
        packed = []
        for product, (start, size) in zip(products, ranges, strict=True):
            part = _row_slice(product.operands[0], start, size)
            eclass = equivalence.ClassOp(part.result)
            root.parent.insert_ops_before([part, eclass], root)
            packed.append(eclass.result)
        lhs = tensor.ConcatOp(packed, 0, products[0].operands[0].type)
        lhs_class = equivalence.ClassOp(lhs.result)
        fused = tile_op.create(operands=[lhs_class.result, products[0].operands[1]],
                               result_types=[op.result.type])
        root.parent.insert_ops_before([lhs, lhs_class, fused], root)
        root.operands = (*root.arguments, fused.results[0])
    module.verify()
    return [ranges for _, ranges in matches]


def extract_row_packing(module, ctx, choice):
    program = module.clone()
    EqsatAddCostsPass(default=1).apply(ctx, program)
    for op in program.walk():
        if isinstance(op, equivalence.ClassOp) and len(op.operands) == 2:
            op.min_cost_index = builtin.IntAttr(choice)
    EqsatExtractPass().apply(ctx, program)
    for graph in [op for op in program.walk() if isinstance(op, equivalence.GraphOp)]:
        block = graph.body.block
        for item in tuple(block.ops):
            if item is block.last_op:
                break
            item.detach()
            graph.parent.insert_op_before(item, graph)
        for value, use in zip(graph.results, block.last_op.operands, strict=True):
            value.replace_all_uses_with(use)
        graph.parent.erase_op(graph)
    program.verify()
    return program
