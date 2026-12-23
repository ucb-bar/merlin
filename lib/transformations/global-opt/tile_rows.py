"""Equality saturation for independent rows of two pure, ordered tile products."""

from xdsl.dialects import builtin, equivalence, tensor
from xdsl.transforms.eqsat_add_costs import EqsatAddCostsPass
from xdsl.transforms.eqsat_create_egraphs import EqsatCreateEgraphsPass
from xdsl.transforms.eqsat_extract import EqsatExtractPass

from merlin.compiler.discovery.tile_rows import (
    bound_row_matches,
    product_metadata_supported,
    row_packing_matches,
)
from merlin.compiler.frontend import ir


def _row_slice(value, start, rows):
    ty = value.type
    width = ty.get_shape()[1]
    return tensor.ExtractSliceOp(value, [start, 0], [rows, width], [1, 1],
                                 builtin.TensorType(ty.element_type, (rows, width)))


def add_row_packing(module, ctx, tile_op, tile_mnk):
    """Add to the e-class of each legal concat using its checked input ranges."""
    module.verify()
    matches = row_packing_matches(module, lambda op: isinstance(op, tile_op) and product_metadata_supported(op), tile_mnk)
    return add_row_choices(module, ctx, matches)


def add_row_choices(module, ctx, matches):
    """Attach exactly the alternatives admitted by discovery to their concat roots."""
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
        fused = products[0].clone()
        fused.operands = [lhs_class.result, products[0].operands[1]]
        root.parent.insert_ops_before([lhs, lhs_class, fused], root)
        root.operands = (*root.arguments, fused.results[0])
    module.verify()
    return [ranges for _, ranges in matches]


def extract_row_packing(module, ctx, choice):
    return _extract(module.clone(), ctx, choice)


def _extract(program, ctx, choice):
    EqsatAddCostsPass(default=1).apply(ctx, program)
    for op in program.walk():
        if choice is not None and isinstance(op, equivalence.ClassOp) and len(op.operands) == 2:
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


def pack_bound_rows(module, designs):
    """Apply the virtual-tile equality to verified, unseeded source products."""
    matches = bound_row_matches(module, designs)
    if not matches:
        return {"rewrites": 0}
    ctx = ir.context(dialects=(equivalence.Equivalence,))
    add_row_choices(module, ctx, matches)
    # Each candidate removes one product and uses the same number of slices and concats.
    _extract(module, ctx, None)
    return {"rewrites": len(matches)}
