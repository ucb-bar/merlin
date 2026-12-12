"""Recognize the source SSA recurrence of an ordered finite floating tile."""

import math

from xdsl.dialects import equivalence, func, tensor
from xdsl.dialects.builtin import FloatAttr, NoneAttr, StringAttr, TensorType
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineExpr, AffineMap
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.target.systolic.planning import (
    DenseProblem,
    DenseResources,
    dense_blocks,
)
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.numerics.recipes import (
    bf16_relu_recipe,
    floating_recipe,
    ordered_matrix_recipe,
)

from .contraction import is_relu_map


class _Mismatch(Exception):
    pass


def _require(condition):
    if not condition:
        raise _Mismatch


def _dense(value, shape, element):
    ty = value.type
    _require(isinstance(ty, TensorType) and ty.get_shape() == shape and isinstance(ty.encoding, NoneAttr)
             and str(ty.element_type) == element)


def _metadata(op):
    return all(key.startswith("prov.") for key in op.attributes)


def _point(value, shape, dtype, name, args, maps=None):
    """Recover input SSA values only for a pointwise, unflagged, single-scalar-op body."""
    _dense(value, shape, dtype)
    op = value.owner
    _require(isinstance(op, GenericOp) and _metadata(op) and len(op.results) == len(op.outputs) == 1
             and set(op.properties) == {"indexing_maps", "iterator_types", "operandSegmentSizes"}
             and len(op.inputs) == len(args) and op.outputs[0].type == value.type
             and [v.data.value for v in op.iterator_types] == ["parallel", "parallel"])
    identity = AffineMap.identity(2)
    _require([v.data for v in op.indexing_maps] == [*(maps or [identity] * len(args)), identity])
    body = op.body.block
    _require(len(list(body.ops)) == 2)
    scalar, *tail = list(body.ops)
    _require(scalar.name == name and not scalar.regions and not scalar.successors and _metadata(scalar)
             and set(scalar.properties) <= {"fastmath"} and not getattr(scalar.properties.get("fastmath"), "data", ())
             and tuple(scalar.operands) == tuple(body.args[:-1]) and len(tail) == 1 and _metadata(tail[0])
             and tail[0].name == "linalg.yield" and tuple(tail[0].operands) == tuple(scalar.results)
             and len(scalar.results) == 1)
    for item, (dims, elem) in zip(op.inputs, args, strict=True):
        _dense(item, dims, elem)
    return tuple(op.inputs)


def _column(value, rows, k, column):
    _dense(value, (rows, 1), "f32")
    op = value.owner
    _require(isinstance(op, tensor.ExtractSliceOp) and _metadata(op) and len(op.operands) == 1
             and tuple(op.static_offsets.get_values()) == (0, column)
             and tuple(op.static_sizes.get_values()) == (rows, 1)
             and tuple(op.static_strides.get_values()) == (1, 1))
    carrier, = _point(op.operands[0], (rows, k), "f32", "arith.extf", [((rows, k), "f8E4M3FN")])
    return carrier


def _transpose(value):
    op = value.owner
    _require(isinstance(op, TransposeOp) and _metadata(op)
             and tuple(op.permutation.get_values()) == (1, 0))
    body = op.body.block
    _require(len(list(body.ops)) == 1 and body.first_op.name == "linalg.yield"
             and tuple(body.first_op.operands) == (body.args[0],))
    return op.inputs[0]


def _positive_zero(value):
    zero = value.owner
    _require(isinstance(zero, tensor.SplatOp) and _metadata(zero) and len(zero.operands) == 1)
    literal = zero.operands[0].owner
    _require(getattr(literal, "name", "") == "arith.constant" and _metadata(literal)
             and isinstance(literal.value, FloatAttr) and literal.value.value.data == 0
             and math.copysign(1., literal.value.value.data) == 1. and str(literal.value.type) == "bf16")


def _relu_input(value):
    op = value.owner
    if (isinstance(op, GenericOp) and _metadata(op) and len(op.inputs) == 1
            and op.inputs[0].type == value.type and is_relu_map(op, op.inputs[0])):
        return op.inputs[0]
    return None


def bf16_vectors(design, module):
    """A bare Torch ReLU preserves -0. Require its explicit +0 normalization on arbitrary inputs."""
    block = ir.entry_function(module).body.block
    end = block.last_op
    if len(block.args) != 1 or not isinstance(end, func.ReturnOp) or len(end.operands) != 1:
        return []
    lane = bf16_relu_recipe(design)
    if not lane:
        return []
    shape = tuple(lane["tile"])
    try:
        result, = _point(end.operands[0], shape, "f32", "arith.extf", [(shape, "bf16")])
        relu, zero = _point(result, shape, "bf16", "arith.addf", [(shape, "bf16")] * 2)
        _positive_zero(zero)
        _require(_relu_input(relu) is block.args[0])
    except _Mismatch:
        return []
    return [{**lane, "status": "conditional", "requirements": [
        "finite BF16 input", "clear negative lanes including -0 before exact widening"]}]


def _match(result, recipe, positions, m, n, k):
    # The row-major weight ABI in this recurrence has shape N x K before slicing.
    _require(recipe["transpose_weights"] and recipe["reduction_cadence"] == "per_step")
    dims = (m, n)
    d0, d1 = AffineExpr.dimension(0), AffineExpr.dimension(1)
    c0 = AffineExpr.constant(0)
    outer = [AffineMap(2, 0, (d0, c0)), AffineMap(2, 0, (c0, d1))]
    carriers = None
    steps = []
    acc = result
    for i in reversed(range(k)):
        _require(acc.owner in positions)
        steps.append(positions[acc.owner])
        total, = _point(acc, dims, "bf16", "arith.truncf", [(dims, "f32")])
        widened, product = _point(total, dims, "f32", "arith.addf", [(dims, "f32")] * 2)
        acc, = _point(widened, dims, "f32", "arith.extf", [(dims, "bf16")])
        a, b = _point(product, dims, "f32", "arith.mulf", [((m, 1), "f32"), ((1, n), "f32")], outer)
        pair = (_column(a, m, k, i), _column(_transpose(b), n, k, i))
        _require(carriers is None or pair == carriers)
        carriers = pair
    _positive_zero(acc)
    _require(carriers is not None)
    return carriers, list(reversed(steps))


def _blocks(design, mapping, problem):
    """Reserve one staging tile for readout and one addressable accumulator per live output."""
    spec = design.software["mappings"][mapping]
    banned = forbidden(design)
    instructions = {op["id"]: op for op in design.isa["instructions"]}
    capacities = [(design.configuration or {}).get("constants", {}).get("ACCUMULATORS", 1)]
    for stage in spec["stages"]:
        if stage["role"] == "next_product" and problem.k <= problem.tile_k:
            continue
        if stage["instruction"] in banned:
            return []
        fields = instructions[stage["instruction"]]["operands"]
        for control in stage["controls"]:
            if control.get("selector") == "accumulator":
                capacities.append(next((1 << f["width"] for f in fields if f["name"] == control["field"]), 1))
    slots = min(capacities)
    tile_bytes = problem.tile_m * problem.tile_n * problem.accumulator_bytes
    available = design.memory(spec["operand_storage"])["bytes"]
    if spec["operand_storage"] == spec["result_storage"]:
        available -= tile_bytes
    resources = DenseResources(available, slots * tile_bytes, max_m_blocks=slots, max_n_blocks=slots,
                               partial_output_tiles=True, partial_output_blocks=True)
    return [[b.m, b.n] for b in dense_blocks(problem, resources)]


def ordered_matrices(design, module):
    """Recognize complete ordered products, optional BF16 ReLU and exact widening."""
    block = ir.entry_function(module).body.block
    end = block.last_op
    if len(block.args) != 2 or not isinstance(end, func.ReturnOp) or len(end.operands) != 1:
        return []
    lhs, rhs = block.args
    result, = end.operands
    if not all(isinstance(v.type, TensorType) and len(v.type.get_shape()) == 2 for v in (lhs, rhs, result)):
        return []
    m, k = lhs.type.get_shape()
    _, n = rhs.type.get_shape()
    positions = {op: i for i, op in enumerate(block.ops)}
    if min(m, n, k) < 1 or k > len(positions):
        return []
    plans = []
    for name in design.software["mappings"]:
        recipe = ordered_matrix_recipe(design, name)
        if recipe is None:
            continue
        try:
            _dense(lhs, (m, k), recipe["operand_dtype"])
            _dense(rhs, (k, n), recipe["operand_dtype"])
            acc, = _point(result, (m, n), "f32", "arith.extf", [((m, n), "bf16")])
            epilogue = {}
            if (product := _relu_input(acc)) is not None:
                lane = bf16_relu_recipe(design, name)
                _require(lane is not None)
                # From +0, E4M3 products are multiples of 2^-18. Cancellation gives
                # +0 and a nonzero sum cannot underflow BF16 to -0.
                epilogue = {"epilogue": "relu", "instruction": lane["instruction"],
                            "dispatches": lane["dispatches"], "activation_op": positions[acc.owner]}
                acc = product
            (a, w), steps = _match(acc, recipe, positions, m, n, k)
            _require(a is lhs and _transpose(w) is rhs)
        except _Mismatch:
            continue
        tm, tn, tk = recipe["tile_mnk"]
        blocks = _blocks(design, name, DenseProblem(m, k, n, tm, tk, tn, 1, 1, 2))
        if blocks:
            plans.append({"mapping": name, "status": "conditional", "source_steps": steps, **epilogue,
                          "logical_mnk": [m, n, k], "tile_mnk": [tm, tn, tk], "blocks": blocks,
                          "requirements": ["finite normal or signed-zero E4M3 inputs",
                                           "positive-zero padding and crop to logical M,N",
                                           "retain BF16 across increasing K panels, widen only after final panel"]})
            if epilogue:
                plans[-1]["requirements"].append("apply BF16 ReLU after the last K panel and before widening")
    return plans


def finite_dot_candidates(design, module):
    block = ir.entry_function(module).body.block
    ops = list(block.ops)
    positions = {op: i for i, op in enumerate(ops)}
    roots = [op for op in positions if isinstance(op, GenericOp) and len(op.results) == 1
             and isinstance(op.results[0].type, TensorType) and str(op.results[0].type.element_type) == "bf16"]
    candidates = []
    if not roots:
        return candidates
    for mapping in design.software["mappings"]:
        recipe = floating_recipe(design, mapping)
        if recipe is None:
            continue
        for root in roots:
            try:
                values, steps = _match(root.results[0], recipe, positions, *recipe["tile_mnk"])
                _require(all(v.owner in positions and len(v.owner.results) == 1 for v in values))
                operands = [positions[v.owner] for v in values]
            except _Mismatch:
                continue
            from .finite_operand import finite_operand_witness
            carriers = [finite_operand_witness(ops[i].results[0], recipe, positions) for i in operands]
            requirements = [
                f"argument {c['source_argument']} has finite f32 elements" if c else
                f"operation {op} produces admissible finite FP8 bytes"
                for op, c in zip(operands, carriers, strict=True)]
            requirements.append("the ordered binary32/BF16 step agrees with the declared finite accumulator")
            candidates.append({
                "rule": "ordered-finite-dot", "mapping": mapping, "root": positions[root], "operand_ops": operands,
                "source_steps": steps, "tile_mnk": recipe["tile_mnk"], "k": len(steps),
                "recurrence": "c[0]=+0; c[i+1]=RNE_BF16(f32(c[i]) + f32(a[:,i]) * f32(w[:,i]))",
                "quantizer_domain": {"operand": "E4M3FN", "exponent_range": recipe["exponent_range"],
                                     "exponent_zero": "signed_zero_only"},
                "status": "conditional",
                "operand_proofs": carriers, "requirements": requirements,
            })
    return candidates


def finite_dot_graph(design, module, witness):
    """A conditional proof artifact. Extraction requires discharge of its listed hypotheses."""
    clone = module.clone()
    if witness not in finite_dot_candidates(design, clone):
        raise ValueError("ordered product witness does not match this source")
    ops = list(ir.entry_function(clone).body.block.ops)
    root = ops[witness["root"]]
    a, w = [ops[i].results[0] for i in witness["operand_ops"]]
    tile = ir.context().get_op(f"{design.name}_tile.{witness['mapping']}").create(
        operands=[a, w], result_types=[root.results[0].type])
    original = root.clone()
    choices = equivalence.ClassOp(original.results[0], tile.results[0])
    graph = equivalence.GraphOp([root.results[0].type], Region(Block([original, tile, choices,
                                                                       equivalence.YieldOp(choices.result)])))
    graph.attributes["merlin.requires"] = StringAttr(" AND ".join(witness["requirements"]))
    Rewriter.replace_op(root, graph)
    clone.verify()
    return ir.print_generic(clone)
