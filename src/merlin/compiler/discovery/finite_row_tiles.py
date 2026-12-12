"""Split one returned rowwise recurrence across fixed-height device tiles."""

from xdsl.dialects import builtin, func, tensor
from xdsl.ir import Block, Region

from merlin.compiler.frontend import ir
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.contracts.numerics.recipes import floating_recipe

from .finite_dot import ordered_dot_witness
from .finite_projection import pure_tensor_op


def finite_row_tile_plans(design, module):
    """Split a tall output along its independent rows, preserving the source reduction order."""
    function = ir.entry_function(module)
    if len(list(module.ops)) != 1 or len(function.body.blocks) != 1:
        return []
    ops = list(function.body.block.ops)
    ret = ops[-1]
    if not isinstance(ret, func.ReturnOp) or len(ret.operands) != 1:
        return []
    (result,) = ret.operands
    if (
        not isinstance(result.type, builtin.TensorType)
        or str(result.type.element_type) != "bf16"
    ):
        return []
    plans = []
    shape = result.type.get_shape()
    if len(shape) != 2:
        return []
    height, width = shape
    positions = {op: i for i, op in enumerate(ops)}
    for mapping, signature in virtual_tile_signatures(design).items():
        m, n, k = signature.mnk
        if height <= m or width != n or signature.result != "bf16":
            continue
        recipe = floating_recipe(design, mapping)
        if not recipe or not all(pure_tensor_op(op) for op in ops[:-1]):
            continue
        witness = ordered_dot_witness(result, recipe, mapping, ops, positions, height)
        if not witness or not all(witness["operand_proofs"]):
            continue
        inputs = [ops[i].results[0].type for i in witness["operand_ops"]]
        block = Block(arg_types=inputs)
        lhs, weights = block.args
        tile_op = ir.context().get_op(f"{design.name}_tile.{mapping}")
        output_tile = builtin.TensorType(result.type.element_type, (m, n))
        products = []
        row_ranges = []
        input_starts = []
        for start in range(0, height, m):
            # Slide the last full input window back into bounds and keep only its new output rows.
            base = min(start, height - m)
            count = min(m, height - start)
            row_ranges.append([start, count])
            input_starts.append(base)
            rows = tensor.ExtractSliceOp(
                lhs,
                [base, 0],
                [m, k],
                [1, 1],
                builtin.TensorType(lhs.type.element_type, (m, k)),
            )
            product = tile_op.create(
                operands=[rows.result, weights], result_types=[output_tile]
            )
            block.add_ops([rows, product])
            value = product.results[0]
            if count < m:
                crop = tensor.ExtractSliceOp(
                    value,
                    [start - base, 0],
                    [count, n],
                    [1, 1],
                    builtin.TensorType(result.type.element_type, (count, n)),
                )
                block.add_op(crop)
                value = crop.result
            products.append(value)
        joined = tensor.ConcatOp(products, 0, result.type)
        block.add_ops([joined, func.ReturnOp(joined)])
        projected = builtin.ModuleOp(
            [func.FuncOp("forward", (inputs, [result.type]), Region(block))]
        )
        projected.verify()
        plans.append(
            {
                **witness,
                "rule": "split-ordered-dot-rows",
                "source_arguments": [
                    proof["source_argument"] for proof in witness["operand_proofs"]
                ],
                "logical_mnk": [height, n, k],
                "row_ranges": row_ranges,
                "input_row_starts": input_starts,
                "tile_program": ir.print_generic(projected),
            }
        )
    return plans
