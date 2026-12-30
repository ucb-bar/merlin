"""Replace a spatial FP32 mean only when every quantized result is invariant."""

from math import isfinite, prod

import numpy as np
from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, TensorType, f32, i1, i8, i32, i64
from xdsl.dialects.linalg.ops import GenericOp, ReduceOp
from xdsl.ir import Block
from xdsl.ir.affine import AffineMap
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.interface import structured


def exact_gain(window, scale, zero, output_scale):
    """Prove equality for every possible sum, including every FP32 addition order.

    For a one-sided code interval there is no cancellation. A path to the
    output rounds the dequantization product, at most n additions, division,
    reciprocal and multiplication. With normal finite intermediates the
    relative error is bounded by ku/(1-ku), k=n+4, u=2^-24. Test both endpoints
    against the proposed readout. Saturation makes all larger sums trivial.
    """
    if type(window) is not int or not 1 <= window <= 4096 or zero != -128:
        return None
    if not all(isfinite(x) and 2**-48 <= x <= 2**48 for x in (scale, output_scale)):
        return None
    ratio = scale / (window * output_scale)
    gain = np.float32(ratio)
    # Include slack for the binary64 bound calculations. All centered
    # integer sums are below 2^24. An int32 accumulation is also exact.
    error = (window + 6) * 2**-24
    limit = 255 * window
    for start in range(0, limit + 1, 4096):
        sums = np.arange(start, min(start + 4096, limit + 1), dtype=np.float64)
        lower = np.minimum(127, np.rint(sums * ratio * (1 - error)))
        upper = np.minimum(127, np.rint(sums * ratio * (1 + error)))
        target = np.minimum(127, np.rint(sums.astype(np.float32) * gain))
        if not (np.array_equal(lower, target) and np.array_equal(upper, target)):
            return None
        if lower[-1] == 127:
            break
    return float(gain)


class _Mismatch(Exception):
    pass


def _require(condition):
    if not condition:
        raise _Mismatch


def _splat(v):
    _require(isinstance(v.owner, tensor.SplatOp))
    const = v.owner.operands[0].owner
    _require(isinstance(const, arith.ConstantOp))
    return const.value.value.data


def _consumer(value):
    _require(value.has_one_use())
    return next(iter(value.uses)).operation


def _expression(block):
    """Project the exact SSA expression, including argument order and types."""
    env = {v: (i, v.type) for i, v in enumerate(block.args)}
    for op in block.ops:
        _require(not op.regions and not op.successors and not getattr(op.properties.get("fastmath"), "data", ()))
        _require("roundingmode" not in op.properties and all(k.startswith("prov.") for k in op.attributes))
        for v in op.operands:
            if v not in env:
                _require(isinstance(v.owner, arith.ConstantOp) and v.type == f32)
                env[v] = ("constant", f32, v.owner.value.value.data)
        if op.name == "linalg.yield":
            _require(len(op.operands) == 1)
            return env[op.operands[0]]
        _require(len(op.results) == 1)
        result = op.results[0]
        if isinstance(op, arith.ConstantOp):
            _require(result.type == f32)
            env[result] = ("constant", f32, op.value.value.data)
        else:
            _require(op.name in {"arith.sitofp", "arith.subf", "arith.mulf", "arith.addf", "arith.divf",
                                 "math.roundeven", "arith.minimumf", "arith.maximumf", "arith.cmpf",
                                 "arith.select", "arith.fptosi"})
            if op.name == "arith.cmpf":
                _require(op.predicate.value.data == 7)  # ordered
            env[result] = (op.name, result.type, *(env[v] for v in op.operands))
    raise _Mismatch


def _map(op, shapes, output, expected):
    _require(isinstance(op, GenericOp) and len(op.outputs) == len(op.results) == 1)
    _require(op.results[0].type == op.outputs[0].type == output)
    rank = len(output.get_shape())
    _require(len(op.inputs) == len(shapes) and len(op.iterator_types) == rank)
    _require(all(it.data.value == "parallel" for it in op.iterator_types))
    maps = [AffineMap.identity(rank) if shape else AffineMap(rank, 0, ()) for shape in shapes]
    _require([m.data for m in op.indexing_maps] == [*maps, AffineMap.identity(rank)])
    _require([v.type.get_shape() for v in op.inputs] == shapes)
    _require(_expression(op.body.block) == expected)


def _match(reduce):
    ty = reduce.input.type
    _require(isinstance(ty, TensorType) and ty.has_static_shape() and ty.element_type == f32)
    shape = ty.get_shape()
    _require(len(shape) >= 3 and min(shape) > 0 and tuple(reduce.dimensions.get_values()) == tuple(range(2, len(shape))))
    batch, channels = shape[:2]
    window = prod(shape[2:])
    output = TensorType(f32, shape[:2])
    _require(len(reduce.results) == 1 and reduce.results[0].type == output and ir.is_zero_splat(reduce.init))
    _require(reduce.init.type == output and ty == TensorType(f32, shape))
    _require(_expression(reduce.region.block) == ("arith.addf", f32, (0, f32), (1, f32)))
    dq = reduce.input.owner
    centered = ("arith.subf", f32, ("arith.sitofp", f32, (0, i8)), ("arith.sitofp", f32, (2, i64)))
    _map(dq, [shape, (), ()], ty, ("arith.mulf", f32, centered, (1, f32)))
    raw, scale, zero = dq.inputs
    _require(raw.type == TensorType(i8, shape) and reduce.input.has_one_use())
    # Pointwise fusion can move the division inside the byte conversion.
    # In either representation require the same division before scaling.
    div = _consumer(reduce.results[0])
    _require(isinstance(div, GenericOp) and div.parent_block() is reduce.parent_block())
    quotient = ("arith.divf", f32, (0, f32), (1, f32))
    if len(div.inputs) == 2:
        _map(div, [shape[:2], shape[:2]], output, quotient)
        q = _consumer(div.results[0])
        _require(isinstance(q, GenericOp) and q.parent_block() is reduce.parent_block())
        _require(len(q.inputs) == 3 and q.inputs[0] is div.results[0])
        mean, scale_arg = (0, f32), 1
    else:
        q = div
        mean, scale_arg = quotient, 2
    rounded = ("math.roundeven", f32, ("arith.mulf", f32, mean, (scale_arg, f32)))
    shifted = ("arith.addf", f32, rounded, ("arith.sitofp", f32, (scale_arg + 1, i64)))
    lower = ("arith.maximumf", f32, shifted, ("constant", f32, -128.0))
    bounded = ("arith.minimumf", f32, lower, ("constant", f32, 127.0))
    finite = ("arith.cmpf", i1, bounded, bounded)
    byte = ("arith.fptosi", i8, ("arith.select", f32, finite, bounded, ("constant", f32, 0.0)))
    _map(q, [shape[:2]] * scale_arg + [(), ()], TensorType(i8, shape[:2]), byte)
    _require(div.inputs[0] is reduce.results[0] and _splat(div.inputs[1]) == window)
    _require(_splat(q.inputs[-1]) == 0)
    inv = q.inputs[-2].owner
    _map(inv, [()], TensorType(f32, ()), ("arith.divf", f32, ("constant", f32, 1.0), (0, f32)))
    gain = exact_gain(window, _splat(scale), _splat(zero), _splat(inv.inputs[0]))
    _require(gain is not None)
    return raw, q, batch, channels, window, gain


def _rewrite(reduce, raw, quantize, batch, channels, window, gain):
    block = Block()
    groups = ((0, 1), tuple(range(2, len(raw.type.get_shape()))))
    matrix = structured._collapse(block, raw, groups)
    one = arith.ConstantOp.from_int_and_width(1, i8)
    weights = tensor.SplatOp(one.result, [], TensorType(i8, (window, 1)))
    offset = arith.ConstantOp.from_int_and_width(128 * window, i32)
    bias = tensor.SplatOp(offset.result, [], TensorType(i32, (1,)))
    block.add_ops([one, weights, offset, bias])
    dot = structured.signed_dot(block, matrix, weights.result)
    dot.owner.attributes.update({k: v for k, v in reduce.attributes.items() if k.startswith("prov.")})
    total = structured.bias_add(block, dot, bias.result)
    byte = structured.scaled_readout(block, total, gain)
    flat = structured._collapse(block, byte, ((0, 1),))
    axes = ArrayAttr([ArrayAttr([IntegerAttr(i, i64) for i in (0, 1)])])
    result = tensor.ExpandShapeOp(flat, [], axes, [batch, channels], quantize.results[0].type,
                                  attributes={k: v for k, v in quantize.attributes.items() if k.startswith("prov.")})
    block.add_op(result)
    ops = list(block.ops)
    for op in ops:
        block.detach_op(op)
    Rewriter.replace_op(quantize, ops, [result.result])


def rewrite_module(module):
    """Form a standard dot. Placement still checks mapping, bias and readout."""
    reports = []
    for op in list(ir.entry_function(module).body.block.ops):
        if not isinstance(op, ReduceOp):
            continue
        try:
            args = _match(op)
        except _Mismatch:
            continue
        _rewrite(op, *args)
        reports.append({"window": args[-2], "gain_f32": args[-1], "bias": 128 * args[-2]})
    return {"rewrites": len(reports), "details": reports}
