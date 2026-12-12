"""Project host operands and static result slices around an ordered finite tile."""

from collections.abc import Sequence

from xdsl.dialects import builtin, func, tensor
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp, YieldOp
from xdsl.ir import Block, Operation, Region
from xdsl.rewriter import Rewriter
from xdsl.traits import get_effects

from merlin.compiler.frontend import ir
from merlin.compiler.normalize.canonical import eliminate_dead


def select_plan(report: dict, section: str, mapping: str) -> dict:
    """Require an unambiguous candidate for a particular projection and mapping."""
    matches = [plan for plan in report.get(section, ()) if plan["mapping"] == mapping]
    if len(matches) != 1:
        raise ValueError(
            f"{mapping}: expected one plan in {section}, found {len(matches)}"
        )
    return matches[0]


def returned_projection(report: dict, mapping: str) -> tuple[str, dict] | None:
    """Select a complete returned projection before considering the dots it contains."""
    sections = (
        "conditional_matrices",
        "conditional_row_plans",
        "conditional_row_tiles",
        "conditional_tile_slices",
    )
    matches = [
        (key, plan)
        for key in sections
        for plan in report.get(key, ())
        if plan["mapping"] == mapping
    ]
    if len(matches) > 1:
        raise ValueError(f"{mapping}: ambiguous finite output projection")
    return matches[0] if matches else None


def pure_tensor_op(op: Operation) -> bool:
    if isinstance(op, (GenericOp, TransposeOp)):
        return all(
            isinstance(v.type, builtin.TensorType) for v in (*op.operands, *op.results)
        ) and all(
            isinstance(child, YieldOp) or get_effects(child) == set()
            for child in op.body.block.ops
        )
    return get_effects(op) == set()


def operand_program(
    module: builtin.ModuleOp, positions: Sequence[int]
) -> builtin.ModuleOp:
    """Return the source operations producing the selected tile operands in ABI order."""
    projected = module.clone()
    function = ir.entry_function(projected)
    ops = list(function.body.block.ops)
    Rewriter.replace_op(ops[-1], func.ReturnOp(*(ops[i].results[0] for i in positions)))
    function.update_function_type()
    eliminate_dead(function)
    projected.verify()
    return projected


def result_bindings(module: builtin.ModuleOp, witness: dict) -> list[str]:
    """Identify every public result supplied by the two host operands and one device tile."""
    function = ir.entry_function(module)
    if len(list(module.ops)) != 1 or len(function.body.blocks) != 1:
        raise ValueError("single-tile lowering needs one straight-line function")
    ops = list(function.body.block.ops)
    if not all(pure_tensor_op(op) for op in ops[:-1]) or not isinstance(
        ops[-1], func.ReturnOp
    ):
        raise ValueError("single-tile lowering requires a pure tensor program")
    lhs, rhs = (ops[i].results[0] for i in witness["operand_ops"])
    product = ops[witness["root"]].results[0]
    names = {lhs: "lhs_fp8", rhs: "rhs_fp8", product: "result_bf16"}
    outputs = ops[-1].operands
    if product not in outputs or any(v not in names for v in outputs):
        raise ValueError("single-tile lowering cannot supply every public result")
    return [names[v] for v in outputs]


def _static_matrix_slice(op: tensor.ExtractSliceOp) -> bool:
    if len(op.operands) != 1 or any(
        not key.startswith("prov.") for key in op.attributes
    ):
        return False
    source, result = op.source.type, op.result.type
    offsets, sizes, strides = (
        tuple(p.get_values())
        for p in (op.static_offsets, op.static_sizes, op.static_strides)
    )
    return (
        len(source.get_shape()) == len(offsets) == 2
        and strides == (1, 1)
        and len(sizes) == 2
        and result.get_shape() == sizes
        and result.encoding == source.encoding
        and result.element_type == source.element_type
        and all(
            0 <= i < i + n <= bound
            for i, n, bound in zip(offsets, sizes, source.get_shape(), strict=True)
        )
    )


def finite_slice_plans(module: builtin.ModuleOp, candidates: list[dict]) -> list[dict]:
    """Expose one guarded device call when the returned matrix is a static slice of its result."""
    function = ir.entry_function(module)
    if len(list(module.ops)) != 1 or len(function.body.blocks) != 1:
        return []
    ops = list(function.body.block.ops)
    ret = ops[-1]
    if not isinstance(ret, func.ReturnOp) or len(ret.operands) != 1:
        return []
    (value,) = ret.operands
    slices = []
    while isinstance(op := value.owner, tensor.ExtractSliceOp):
        if not _static_matrix_slice(op):
            return []
        slices.append(op)
        value = op.source
    if not slices or not all(pure_tensor_op(op) for op in ops[:-1]):
        return []
    witnesses = [w for w in candidates if ops[w["root"]].results[0] is value]
    if not witnesses:
        return []
    block = Block(arg_types=[value.type])
    values = {value: block.args[0]}
    for op in reversed(slices):
        block.add_op(op.clone(value_mapper=values))
    block.add_op(ret.clone(value_mapper=values))
    output = ret.operands[0].type
    suffix = builtin.ModuleOp(
        [func.FuncOp("forward", ([value.type], [output]), Region(block))]
    )
    suffix.verify()
    return [
        {
            "mapping": w["mapping"],
            "status": "conditional",
            "source_root": w["root"],
            "operand_ops": w["operand_ops"],
            "requirements": w["requirements"],
            "result_shape": list(output.get_shape()),
            "result_program": ir.print_generic(suffix),
        }
        for w in witnesses
    ]
