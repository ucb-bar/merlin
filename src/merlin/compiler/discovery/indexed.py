"""Read indexed equations from verified scalar bodies and affine maps."""

from math import prod

from xdsl.dialects.builtin import NoneAttr, TensorType
from xdsl.ir.affine import AffineMap

from merlin.compiler.frontend import ir
from merlin.compiler.semantic.egraph import affine
from merlin.compiler.semantic.indexed import (
    contraction,
    discover_indexed,
    permutation,
    pointwise,
    reduction,
)
from merlin.compiler.semantic.saturation import Budget
from merlin.contracts.indexed import Axis, Equation, Tensor, fma, max_zero

from .convolution_window import whole_window
from .tensor_ops import generic, signed_extension


def _reduce(op, tensor):
    """Check the actual seed and scalar update, including both SSA inputs."""
    if len(op.operands) != 2 or len(op.results) != 1 or len(op.region.blocks) != 1:
        raise ValueError("requires a single tensor reduction")
    source, seed = op.operands
    result, = op.results
    block = op.region.block
    steps = list(block.ops)
    elem = ir.element_type(source.type)
    kinds = {"arith.minsi": "min", "arith.maxsi": "max", "arith.addi": "sum"}
    if (elem not in ("i8", "i32") or elem != ir.element_type(seed.type)
            or seed.type != result.type or [str(a.type) for a in block.args] != [elem, elem]
            or len(steps) != 2 or steps[0].name not in kinds
            or tuple(steps[0].operands) != tuple(block.args) or steps[1].name != "linalg.yield"
            or tuple(steps[1].operands) != tuple(steps[0].results)):
        raise ValueError("requires a signed minimum, maximum or sum of the input and accumulator")
    dims = tuple(op.dimensions.get_values())
    if dims != tuple(sorted(dims)):
        raise ValueError("expected ordered MLIR reduction dimensions")
    kind = kinds[steps[0].name]
    splat = seed.owner
    if getattr(splat, "name", None) != "tensor.splat":
        raise ValueError("requires a uniform reduction identity")
    scalar = splat.operands[0].owner
    limit = 1 << (int(elem[1:]) - 1)
    identity = {"min": limit - 1, "max": -limit, "sum": 0}[kind]
    if getattr(scalar, "name", None) != "arith.constant" or scalar.value.value.data != identity:
        raise ValueError("incorrect reduction identity")
    if kind == "sum":
        original = signed_extension(source)
        if original is None or steps[0].overflow_flags.data:
            raise ValueError("requires a widened signed byte sum without overflow flags")
        source = original
    eq = reduction(tensor(source), tensor(result), dims, operation=kind)
    if kind == "sum" and prod(eq.inputs[0].shape[i] for i in dims) * 128 >= 2**31:
        raise ValueError("unproved signed reduction range")
    return eq


def _transpose(op, tensor):
    block = op.body.block
    steps = tuple(block.ops)
    if (len(op.inputs) != 1 or len(op.outputs) != 1 or len(op.results) != 1
            or op.outputs[0].type != op.results[0].type or len(block.args) != 2
            or len(steps) != 1 or steps[0].name != "linalg.yield"
            or tuple(steps[0].operands) != (block.args[0],)):
        raise ValueError("requires a direct transpose of the input")
    return permutation(tensor(op.inputs[0]), tensor(op.results[0]), tuple(op.permutation.get_values()))


def _pointwise(op, tensor):
    """Preserve widening, modular semantics and explicit rounding boundaries."""
    block = op.body.block
    scalar, end = block.ops
    dtype = ir.element_type(op.results[0].type)
    if (end.name != "linalg.yield" or tuple(scalar.operands) != tuple(block.args[:2])
            or tuple(end.operands) != tuple(scalar.results)
            or any(ir.element_type(x.type) != dtype for x in op.inputs)):
        raise ValueError("requires an ordered binary update with matching element types")
    left, right = op.inputs
    if dtype == "f32":
        kinds = {"arith.addf": "add", "arith.subf": "sub", "arith.mulf": "mul"}
        if scalar.name not in kinds or scalar.fastmath.data or getattr(scalar, "roundingmode", None) is not None:
            raise ValueError("requires a plain FP32 update without fast math or rounding overrides")
    else:
        kinds = {"arith.addi": "add", "arith.subi": "sub", "arith.muli": "mul"}
        if dtype not in ("i8", "i16", "i32", "i64") or scalar.name not in kinds or scalar.overflow_flags.data:
            raise ValueError("requires an unflagged binary integer update in input order")
        if dtype == "i32":
            x, y = map(signed_extension, op.inputs)
            if x is not None and y is not None:
                left, right = x, y
    eq = pointwise(kinds[scalar.name], tensor(left), tensor(right), tensor(op.results[0]))
    if not generic(op, [affine(m).data for m in eq.index_maps], ["parallel"] * len(eq.axes)):
        raise ValueError("incompatible pointwise maps or iterator types")
    return eq


def _extrema(op, tensor):
    """Recover a signed min or max from the predicate and both selected SSA values."""
    block = op.body.block
    compare, select, end = block.ops
    lhs, rhs = block.args[:2]
    result = op.results[0]
    if (compare.name != "arith.cmpi" or select.name != "arith.select" or end.name != "linalg.yield"
            or tuple(compare.operands) != (lhs, rhs) or tuple(select.operands) != (compare.result, rhs, lhs)
            or tuple(end.operands) != (select.result,) or compare.predicate.value.data not in (2, 4)):
        raise ValueError("expected a signed comparison selecting between its two inputs")
    operation = "minimum" if compare.predicate.value.data == 4 else "maximum"
    eq = pointwise(operation, tensor(op.inputs[0]), tensor(op.inputs[1]), tensor(result))
    if not generic(op, [affine(m).data for m in eq.index_maps], ["parallel"] * len(eq.axes)):
        raise ValueError("incompatible extrema maps or iterator types")
    return eq


def _fused(op, tensor):
    """Only the explicit single-rounding operation establishes a fused result."""
    block = op.body.block
    scalar, end = block.ops
    if (scalar.name != "math.fma" or scalar.fastmath.data or "fastmath" in scalar.attributes
            or end.name != "linalg.yield" or tuple(scalar.operands) != tuple(block.args[:3])
            or tuple(end.operands) != tuple(scalar.results)
            or any(ir.element_type(x.type) != "f32" for x in (*op.inputs, op.results[0]))):
        raise ValueError("expected an unflagged FP32 fused multiply-add")
    result = tensor(op.results[0])
    axes = tuple(Axis(f"i{i}", n) for i, n in enumerate(result.shape))
    if (any(tensor(x).shape != result.shape for x in op.inputs)
            or not generic(op, [AffineMap.identity(len(axes))] * 4, ["parallel"] * len(axes))):
        raise ValueError("expected equal, direct FP32 lane maps")
    x, y, z = (tensor(arg)[axes] for arg in op.inputs)
    return Equation(result[axes], fma(x, y, z), "fp32_rne")


def _signed_relu(op):
    if len(op.inputs) != 1 or len(op.outputs) != 1 or len(op.results) != 1:
        return False
    x, = op.inputs
    rank = len(op.iterator_types)
    if (not rank or ir.element_type(x.type) not in ("i8", "i32") or x.type != op.results[0].type
            or rank != len(x.type.get_shape())
            or not generic(op, [AffineMap.identity(rank)] * 2, ["parallel"] * rank)):
        return False
    block = op.body.block
    if [step.name for step in block.ops] != ["arith.constant", "arith.cmpi", "arith.select", "linalg.yield"]:
        return False
    zero, lt, select, end = block.ops
    value = block.args[0]
    return (zero.value.value.data == 0 and lt.predicate.value.data == 2
            and tuple(lt.operands) == (value, zero.result)
            and tuple(select.operands) == (lt.result, zero.result, value)
            and tuple(end.operands) == (select.result,))


def _equation(op, tensor):
    if op.name == "linalg.reduce":
        return _reduce(op, tensor)
    if op.name == "linalg.transpose":
        return _transpose(op, tensor)
    if len(op.inputs) == 3 and len(op.results) == 1 and len(op.body.block.ops) == 2:
        return _fused(op, tensor)
    if len(op.inputs) == 2 and len(op.results) == 1 and len(op.body.block.ops) == 2:
        return _pointwise(op, tensor)
    if len(op.inputs) == 2 and len(op.results) == 1 and len(op.body.block.ops) == 3:
        return _extrema(op, tensor)
    if _signed_relu(op):
        result = tensor(op.results[0])
        axes = tuple(Axis(f"i{i}", n) for i, n in enumerate(result.shape))
        return Equation(result[axes], max_zero(tensor(op.inputs[0])[axes]), "exact")
    if not ir.integer_contraction(op):
        raise ValueError("unrecognized scalar body, element types or indexing")
    left, right = map(tensor, op.inputs)
    result = tensor(op.results[0])
    if len(op.iterator_types) == 7:
        conv = whole_window(op)
        if conv is None or any(conv.window.padding):
            raise ValueError("requires a direct unpadded affine window")
        eq = contraction(left, right, result, stride=conv.window.stride, dilation=conv.window.dilation)
    else:
        eq = contraction(left, right, result)
    if prod(a.extent for a in eq.axes[len(result.shape):]) * 128**2 >= 2**31:
        raise ValueError("unproved signed reduction range")
    return eq


def candidates(design, ops, limit):
    values, sites, equations, gaps = {}, {}, [], []

    def tensor(value):
        if value not in values:
            dtype = {"i8": "int8", "i16": "int16", "i32": "int32", "i64": "int64", "f32": "float32"}.get(ir.element_type(value.type))
            if not dtype or not isinstance(value.type, TensorType) or not isinstance(value.type.encoding, NoneAttr):
                raise ValueError("requires unencoded signed integer or FP32 tensors")
            values[value] = Tensor(f"v{len(values)}", value.type.get_shape(), dtype)
        return values[value]

    folded = set()
    budget = Budget()
    for i, op in enumerate(ops):
        if op.name not in ("linalg.generic", "linalg.reduce", "linalg.transpose"):
            continue
        if len(equations) + len(gaps) >= budget.nodes:
            return {"complete": False, "limit": "nodes", "matches": [], "fusion_candidates": []}
        try:
            eq = _equation(op, tensor)
            if eq.output.tensor.dtype == "float32" and eq.numerical_policy != "fp32_rne":
                raise ValueError("unsupported floating-point operation")
        except ValueError as error:
            gaps.append({"op_index": i, "reason": str(error)})
            continue
        if eq.op in ("sum", "add", "sub", "mul") and eq.numerical_policy == "exact":
            folded.update((op, j) for j in range(len(eq.inputs)))
        site = eq.output.tensor.name
        sites[site] = i
        equations.append(eq)
    modeled = {ops[index] for index in sites.values()}
    # An absorbed byte cast can still escape through a return or an opaque user.
    # Account for it only when every use was folded into a checked update.
    casts = {user.operands[i].owner for user, i in folded}
    absorbed = {cast for cast in casts if all((u.operation, u.index) in folded for u in cast.results[0].uses)}
    gaps = [gap for gap in gaps if ops[gap["op_index"]] not in absorbed]
    modeled.update(absorbed)
    preserve = {site for site, index in sites.items()
                if any(use.operation not in modeled for use in ops[index].results[0].uses)}
    report = discover_indexed(design, tuple(equations), preserve, budget)
    report.update(op_indices=sites, refusals=gaps)
    if limit is not None and len(report["matches"]) > limit:
        report.pop("extraction", None)
        report.update(complete=False, limit="matches", matches=report["matches"][:limit], fusion_candidates=[])
    return report
