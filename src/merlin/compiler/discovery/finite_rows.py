"""Project returned row slices of two conditional finite dots onto their actual FP8 operands."""

from xdsl.dialects import builtin, func, tensor
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp, YieldOp
from xdsl.ir import Block, Operation, Region
from xdsl.rewriter import Rewriter
from xdsl.traits import get_effects

from merlin.compiler.frontend import ir
from merlin.compiler.normalize.canonical import eliminate_dead
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.contracts.model import Design

from .tile_rows import row_candidates, selected_product_rows


def _pure_tensor_op(op: Operation) -> bool:
    if isinstance(op, (GenericOp, TransposeOp)):
        return all(
            isinstance(v.type, builtin.TensorType) for v in (*op.operands, *op.results)
        ) and all(
            isinstance(child, YieldOp) or get_effects(child) == set()
            for child in op.body.block.ops
        )
    return get_effects(op) == set()


def _project(operation_name, ops, witnesses, concat):
    """Replace only the two witnessed dots, cloning the actual slice and concat operations."""
    carriers = {}
    for witness in witnesses:
        for position, proof in zip(
            witness["operand_ops"], witness["operand_proofs"], strict=True
        ):
            carriers[position] = proof["source_argument"]
    inputs = [ops[i].results[0].type for i in carriers]
    block = Block(arg_types=inputs)
    args = dict(zip(carriers, block.args, strict=True))
    values = {}
    tile_op = ir.context().get_op(operation_name)
    for witness in witnesses:
        dot = ops[witness["root"]]
        tile = tile_op.create(
            operands=[args[i] for i in witness["operand_ops"]],
            result_types=[dot.results[0].type],
        )
        block.add_op(tile)
        values[dot.results[0]] = tile.results[0]
    for op in [*(v.owner for v in concat.inputs), concat, ops[-1]]:
        block.add_op(op.clone(value_mapper=values))
    projected = builtin.ModuleOp(
        [func.FuncOp("forward", (inputs, [concat.result.type]), Region(block))]
    )
    projected.verify()
    return projected, carriers


def operand_program(module: builtin.ModuleOp, plan: dict) -> builtin.ModuleOp:
    """Extract the actual quantizers feeding a discovered row plan, in its tile ABI order."""
    projected = module.clone()
    function = ir.entry_function(projected)
    ops = list(function.body.block.ops)
    operands = [ops[i].results[0] for i in plan["operand_ops"]]
    Rewriter.replace_op(ops[-1], func.ReturnOp(*operands))
    function.update_function_type()
    eliminate_dead(function)
    projected.verify()
    return projected


def finite_row_plans(
    design: Design, module: builtin.ModuleOp, candidates: list[dict]
) -> list[dict]:
    """Keep dot conditions and carrier SSA identities when exposing the row-packing choice."""
    function = ir.entry_function(module)
    if len(list(module.ops)) != 1 or len(function.body.blocks) != 1:
        return []
    ops = list(function.body.block.ops)
    ret = ops[-1]
    if not isinstance(ret, func.ReturnOp) or len(ret.operands) != 1:
        return []
    concat = ret.operands[0].owner
    if not isinstance(concat, tensor.ConcatOp) or not all(
        _pure_tensor_op(op) for op in ops[:-1]
    ):
        return []
    plans = []
    for mapping, sig in virtual_tile_signatures(design).items():
        dots = {
            ops[c["root"]]: c
            for c in candidates
            if c["mapping"] == mapping and all(c["operand_proofs"])
        }
        selection = selected_product_rows(concat, dots.__contains__, sig.mnk)
        if selection is None:
            continue
        products, ranges = selection
        # The projection forwards only the standard slice/concat semantics.
        slices = [v.owner for v in concat.inputs]
        if any(
            any(not name.startswith("prov.") for name in op.attributes)
            for op in [*slices, concat]
        ):
            continue
        witnesses = [dots[op] for op in products]
        projected, carriers = _project(
            f"{design.name}_tile.{mapping}", ops, witnesses, concat
        )
        matches = row_candidates(design, projected)
        plans.append(
            {
                "mapping": mapping,
                "status": "conditional",
                "source_roots": [w["root"] for w in witnesses],
                "operand_ops": list(carriers),
                "source_arguments": list(carriers.values()),
                "row_ranges": [list(r) for r in ranges],
                "tile_program": ir.print_generic(projected),
                "alternatives": ["source", "pack"] if matches else ["source"],
                "requirements": list(
                    dict.fromkeys(r for w in witnesses for r in w["requirements"])
                ),
            }
        )
    return plans
