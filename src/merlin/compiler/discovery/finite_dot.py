"""Recognize the source SSA recurrence of an ordered finite floating tile."""

import math

from xdsl.dialects import equivalence, func, tensor
from xdsl.dialects.builtin import FloatAttr, NoneAttr, StringAttr, TensorType
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineExpr, AffineMap
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.schedule.dense import (
    DenseProblem,
    DenseResources,
    dense_blocks,
)
from merlin.contracts.isa.policy import forbidden
from merlin.contracts.numerics.recipes import (
    COLUMN_OPERATIONS,
    bf16_vector_recipes,
    floating_recipe,
    ordered_matrix_recipe,
)

from .contraction import _elementwise_term, column_broadcast, is_relu_map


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
             and [v.data.value for v in op.iterator_types] == ["parallel"] * len(shape))
    identity = AffineMap.identity(len(shape))
    *reads, write = (v.data for v in op.indexing_maps)
    _require(write == identity)
    expected = maps or [identity] * len(args)
    if reads != expected:
        # The output identity fixes the iteration bounds. On a singleton axis
        # an input can equivalently index the induction variable or constant zero.
        _require(1 in shape and all(m.num_dims == len(shape) and not m.num_symbols for m in reads))
        dims = AffineMap(len(shape), 0, tuple(AffineExpr.constant(0) if n == 1 else AffineExpr.dimension(i)
                                              for i, n in enumerate(shape)))
        _require([m.compose(dims) for m in reads] == [m.compose(dims) for m in expected])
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


def _column_input(result, shape):
    """Recover the producer, column broadcast and exact BF16 readout from SSA."""
    # Extend MLSys find_bias_epilogues (e7df771e8) through the FP32 sum and its bit truncation.
    narrowed, = _point(result, shape, "bf16", "arith.truncf", [(shape, "f32")])
    # A region may return its result to multiple consumers. Only absorbed intermediates must be private.
    values = [narrowed]
    total = narrowed
    if isinstance(narrowed.owner, GenericOp) and narrowed.owner.body.block.first_op.name == "arith.bitcast":
        masked, = _point(narrowed, shape, "f32", "arith.bitcast", [(shape, "i32")])
        mask = masked.owner
        _require(isinstance(mask, GenericOp) and _metadata(mask) and len(mask.inputs) == 1)
        bits, = mask.inputs
        root = ("arg", "i32")
        _require(bits.type == masked.type and _elementwise_term(mask, bits, root) ==
                 ("arith.andi", "i32", root, ("const", "i32", -65536)))
        total, = _point(bits, shape, "i32", "arith.bitcast", [(shape, "f32")])
        values.extend([masked, bits, total])
    _require(isinstance(total.owner, GenericOp))
    operation = total.owner.body.block.first_op.name
    stage = next((s for s, op in COLUMN_OPERATIONS.items() if operation == f"arith.{op}f"), None)
    _require(stage is not None and (stage == "scale") == (total is narrowed))
    columns = (shape[1],)
    wide, offset = _point(total, shape, "f32", operation, [(shape, "f32"), (columns, "f32")],
                          [AffineMap.identity(2), column_broadcast(2)])
    source, = _point(wide, shape, "f32", "arith.extf", [(shape, "bf16")])
    vector, = _point(offset, columns, "f32", "arith.extf", [(columns, "bf16")])
    _require(all(v.has_one_use() for v in (*values, source, wide)))
    return source, vector, stage


def _column_requirements(lane):
    arithmetic = {"add": "one finite BF16 bias per column, finite FP32 sum, retain bits 31:16",
                  "sub": "subtract a finite BF16 column operand in FP32, retain bits 31:16",
                  "mul": "multiply by a finite BF16 column scale, round the product to nearest-even BF16"}
    operand = "bias" if lane["operation"] == "add" else "column operand"
    return [arithmetic[lane["operation"]],
            f"replicate the {operand} across rows in aligned register groups of {lane['columns_per_register']} columns per register",
            "preserve live register groups and satisfy bank, port and synchronization constraints"]


def bf16_vectors(design, module):
    """Recognize a standalone BF16 vector readout with exact widening."""
    block = ir.entry_function(module).body.block
    end = block.last_op
    if len(block.args) not in (1, 2) or not isinstance(end, func.ReturnOp) or len(end.operands) != 1:
        return []
    bias = len(block.args) == 2
    lanes = bf16_vector_recipes(design)
    if not lanes:
        return []
    shape = end.operands[0].type
    if not isinstance(shape, TensorType) or len(shape.get_shape()) != 2:
        return []
    shape = shape.get_shape()
    try:
        result, = _point(end.operands[0], shape, "f32", "arith.extf", [(shape, "bf16")])
        if bias:
            source, operand, stage = _column_input(result, shape)
            _require(source is block.args[0] and operand is block.args[1] and stage in lanes)
            lane = lanes[stage]
            requirements = _column_requirements(lane)
        else:
            _require("relu" in lanes)
            stage = "relu"
            lane = lanes[stage]
            # Torch ReLU preserves -0. Arbitrary inputs require explicit +0 normalization.
            relu, zero = _point(result, shape, "bf16", "arith.addf", [(shape, "bf16")] * 2)
            _positive_zero(zero)
            _require(_relu_input(relu) is block.args[0])
            requirements = ["finite BF16 input", "clear negative lanes including -0 before exact widening"]
        _require(tuple(lane["tile"]) == shape)
    except _Mismatch:
        return []
    return [{**lane, "status": "conditional", "requirements": requirements,
             "stage": stage, "root": list(block.ops).index(result.owner)}]


def tile_scales(design, module, mappings):
    """Find a BF16 column multiply directly consuming a contract tile's final readout."""
    from merlin.compiler.interface.tiles import SOURCE, verify_tile

    block = ir.entry_function(module).body.block
    positions = {op: i for i, op in enumerate(block.ops)}
    for op, root in positions.items():
        if not isinstance(op, GenericOp) or len(op.results) != 1:
            continue
        result, = op.results
        if not isinstance(result.type, TensorType) or len(result.type.get_shape()) != 2:
            continue
        try:
            source, column, stage = _column_input(result, result.type.get_shape())
        except _Mismatch:
            continue
        tile = source.owner
        if (stage != "scale" or column not in block.args or tile not in positions or ir.op_name(tile) != SOURCE
                or getattr(tile.attributes.get("unit"), "data", None) != design.name):
            continue
        mapping = getattr(tile.attributes.get("mapping"), "data", None)
        if mapping not in mappings:
            continue
        verify_tile(tile, design)
        lane = bf16_vector_recipes(design, mapping).get(stage)
        if lane and "fused" in lane["dispatches"] and ordered_tile_resources(design, mapping, 1, column=True):
            yield mapping, root, positions[tile], column.index, _column_requirements(lane)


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


def ordered_tile_resources(design, mapping, depth, *, column=False):
    """Return the tile resources, or None when required instructions, storage or accumulators are unavailable."""
    spec = design.software["mappings"][mapping]
    tm, tn, tk = spec["tile"]
    banned = forbidden(design)
    instructions = {op["id"]: op for op in design.isa["instructions"]}
    capacities = [(design.configuration or {}).get("constants", {}).get("ACCUMULATORS", 1)]
    for stage in spec["stages"]:
        if stage["role"] == "next_product" and depth <= tk:
            continue
        if stage["instruction"] in banned:
            return None
        fields = instructions[stage["instruction"]]["operands"]
        for control in stage["controls"]:
            if control.get("selector") == "accumulator":
                capacities.append(next((1 << f["width"] for f in fields if f["name"] == control["field"]), 1))
    slots = min(capacities)
    tile_bytes = tm * tn * 2  # BF16 accumulator
    available = design.memory(spec["operand_storage"])["bytes"]
    # The vector add reads an expanded tile of BF16 bias. A single staging
    # slot can be reused for successive materialized BF16 intermediates.
    staging = tile_bytes * (1 + column)
    if design.memory(spec["result_storage"])["bytes"] < staging:
        return None
    if spec["operand_storage"] == spec["result_storage"]:
        available -= staging
    if available < (tm + tn) * tk or slots <= 0:
        return None
    return DenseResources(available, slots * tile_bytes, max_m_blocks=slots, max_n_blocks=slots,
                          partial_output_tiles=True, partial_output_blocks=True)


def ordered_block_requests(design, mapping, shape_mkn, *, column=False):
    """Enumerate legal blocks for the concrete product within the available tile resources."""
    m, k, n = shape_mkn
    tm, tn, tk = design.software["mappings"][mapping]["tile"]
    problem = DenseProblem(m, k, n, tm, tk, tn, 1, 1, 2, bias=column)
    resources = ordered_tile_resources(design, mapping, k, column=column)
    if resources is None:
        return []
    return [
        {"block": [b.m, b.n], "lhs_tiles": b.lhs_loads, "rhs_tiles": b.rhs_loads,
         "logical_bytes": b.requested_operand_bytes, "live_panel_bytes": b.operand_bytes,
         "two_panel_sets_fit_storage": 2 * b.operand_bytes <= resources.operand_bytes}
        for b in dense_blocks(problem, resources)
    ]


def _operand_binding(value, block):
    """Identify a matrix argument or one complete batch plane selected by static tensor views."""
    if value in block.args:
        return [value.index]
    shape = value.type.get_shape()
    while isinstance(value.owner, (tensor.ExpandShapeOp, tensor.CollapseShapeOp)):
        _require(len(value.owner.operands) == 1 and _metadata(value.owner))
        value = value.owner.operands[0]
    op = value.owner
    _require(isinstance(op, tensor.ExtractSliceOp) and _metadata(op) and len(op.operands) == 1)
    arg = op.source
    _require(arg in block.args and len(arg.type.get_shape()) == 3 and arg.type.get_shape()[1:] == shape)
    offsets = tuple(op.static_offsets.get_values())
    _require(len(offsets) == 3 and offsets[1:] == (0, 0) and 0 <= offsets[0] < arg.type.get_shape()[0]
             and tuple(op.static_sizes.get_values()) == (1, *shape)
             and tuple(op.static_strides.get_values()) == (1, 1, 1))
    return [arg.index, offsets[0]]


def _ordered_result(design, name, recipe, block, positions, result, m, n, k, bias, product_only, describe_transfers):
    try:
        acc = result
        if str(result.type.element_type) == "f32":
            acc, = _point(result, (m, n), "f32", "arith.extf", [((m, n), "bf16")])
        stages = []
        epilogue = {}
        requirements = []
        if (product := _relu_input(acc)) is not None:
            # From +0, E4M3 products are multiples of 2^-18. Cancellation gives
            # +0 and a nonzero sum cannot underflow BF16 to -0.
            _require(product.has_one_use())
            stages.append("relu")
            epilogue["activation_op"] = positions[acc.owner]
            acc = product
        if bias is not None:
            biased = acc
            acc, operand, column = _column_input(biased, (m, n))
            _require(operand is bias)
            stages.insert(0, column)
        if product_only:
            epilogue.clear()
        elif stages:
            exit_name = "_".join(stages)
            lane = bf16_vector_recipes(design, name).get(exit_name)
            _require(lane is not None)
            epilogue.update(epilogue=exit_name, instruction=lane["instruction"], dispatches=lane["dispatches"])
            if bias is not None:
                epilogue.update({f"{column}_argument": bias.index, f"{column}_op": positions[biased.owner],
                                 "columns_per_register": lane["columns_per_register"]})
                requirements.extend(_column_requirements(lane))
                requirements.append("add the bias once after the final K panel, before any activation"
                                    if column == "bias" else f"apply {column} once after the final K panel")
                if "activation" in lane:
                    epilogue["activation"] = lane["activation"]
            if "activation_op" in epilogue:
                requirements.append("apply BF16 ReLU after the last K panel and before widening")
        (a, w), steps = _match(acc, recipe, positions, m, n, k)
        bindings = [_operand_binding(v, block) for v in (a, _transpose(w))]
        if bindings != [[0], [1]] or len(block.last_op.operands) != 1:
            epilogue["operand_bindings"] = bindings
    except _Mismatch:
        return None
    tm, tn, tk = recipe["tile_mnk"]
    requests = ordered_block_requests(design, name, (m, k, n), column="columns_per_register" in epilogue)
    if not requests:
        return None
    return {"mapping": name, "status": "conditional", "source_steps": steps, **epilogue,
            "logical_mnk": [m, n, k], "tile_mnk": [tm, tn, tk], "blocks": [r["block"] for r in requests],
            **({"operand_requests": requests} if describe_transfers else {}),
            "requirements": ["finite normal or signed-zero E4M3 inputs",
                             "positive-zero padding and crop to logical M,N",
                             "retain BF16 across increasing K panels, widen only after final panel", *requirements]}


def ordered_matrices(design, module, *, product_only=False, describe_transfers=False, fallback=False):
    """Recover each observable ordered product, including independently stacked batch planes."""
    block = ir.entry_function(module).body.block
    if not isinstance(block.last_op, func.ReturnOp):
        return []
    positions = {op: i for i, op in enumerate(block.ops)}
    # Stacking and reshaping outputs preserve elements. Inspect the individual
    # matrices before those views while leaving their assembly in the host IR.
    pending = list(reversed(block.last_op.operands))
    outputs = []
    seen = set()
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        if isinstance(value.owner, (tensor.ConcatOp, tensor.ExpandShapeOp, tensor.CollapseShapeOp)):
            pending.extend(reversed(value.owner.operands))
        elif (isinstance(value.type, TensorType) and len(value.type.get_shape()) == 2
              and str(value.type.element_type) in ("bf16", "f32")):
            outputs.append(value)
    plans = []
    for name in design.software["mappings"]:
        recipe = floating_recipe(design, name)
        if not recipe:
            continue
        application = ordered_matrix_recipe(design, name)
        shapes = [a.type.get_shape() for a in block.args if isinstance(a.type, TensorType)
                  and str(a.type.element_type) == recipe["operand_dtype"] and len(a.type.get_shape()) in (2, 3)]
        for result in outputs:
            if str(result.type.element_type) == "f32" and (not application or application["application_dtype"] != "f32"):
                continue
            m, n = result.type.get_shape()
            if min(m, n) < 1:
                continue
            depths = sorted({s[-1] for s in shapes if s[-2] == m and 0 < s[-1] <= len(positions)})
            columns = [a for a in block.args if isinstance(a.type, TensorType) and a.type.get_shape() == (n,)]
            for k in depths:
                for bias in (None, *columns):
                    args = design, name, recipe, block, positions, result, m, n, k, bias
                    plan = _ordered_result(*args, product_only, describe_transfers)
                    if plan is None and fallback:
                        plan = _ordered_result(*args, True, describe_transfers)
                        if plan is not None:
                            plan["product_only"] = True
                    if plan is not None and plan not in plans:
                        plans.append(plan)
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
