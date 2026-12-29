"""Read indexed equations from verified scalar bodies and affine maps."""

from math import prod

from xdsl.ir.affine import AffineMap

from merlin.compiler.frontend import ir
from merlin.compiler.semantic.indexed import contraction, discover_indexed
from merlin.compiler.semantic.saturation import Budget
from merlin.contracts.indexed import Axis, Equation, Tensor, max_zero

from .convolution_window import whole_window


def _signed_relu(op):
    if len(op.inputs) != 1 or len(op.outputs) != 1 or len(op.results) != 1:
        return False
    x, = op.inputs
    rank = len(op.iterator_types)
    if (not rank or ir.element_type(x.type) != "i32" or x.type != op.results[0].type
            or x.type != op.outputs[0].type or rank != len(x.type.get_shape())
            or any(str(it.data) != "parallel" for it in op.iterator_types)
            or any(m.data != AffineMap.identity(rank) for m in op.indexing_maps)):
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
            dtype = {"i8": "int8", "i32": "int32"}[ir.element_type(value.type)]
            values[value] = Tensor(f"v{len(values)}", value.type.get_shape(), dtype)
        return values[value]

    budget = Budget()
    for i, op in enumerate(ops):
        if op.name != "linalg.generic":
            continue
        if len(equations) + len(gaps) >= budget.nodes:
            return {"complete": False, "limit": "nodes", "matches": [], "fusion_candidates": []}
        try:
            eq = _equation(op, tensor)
        except ValueError as error:
            gaps.append({"op_index": i, "reason": str(error)})
            continue
        site = eq.output.tensor.name
        sites[site] = i
        equations.append(eq)
    modeled = {ops[index] for index in sites.values()}
    preserve = {site for site, index in sites.items()
                if any(use.operation not in modeled for use in ops[index].results[0].uses)}
    report = discover_indexed(design, tuple(equations), preserve, budget)
    report.update(op_indices=sites, refusals=gaps)
    if limit is not None and len(report["matches"]) > limit:
        report.pop("extraction", None)
        report.update(complete=False, limit="matches", matches=report["matches"][:limit], fusion_candidates=[])
    return report
