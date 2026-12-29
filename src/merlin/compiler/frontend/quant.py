"""Admit and lower the quantization ops carried by model2MLIR int8 programs.

``quant_ext.quantize_per_tensor(x, scale, zero_point) {quant_min, quant_max, output_dtype}``
means ``clamp(round_half_even(x * f32(1 / scale)) + zero_point, quant_min, quant_max)``:
TorchAO's operation order, reciprocal first. It lowers to two ``linalg.generic`` ops,
the rank-0 reciprocal and the elementwise quantization; a NaN input becomes 0, as
PyTorch's integer cast does, instead of LLVM's poison ``fptosi``.

``quant_ext.dequantize_per_tensor(x, scale, zero_point)`` means ``(f32(x) - f32(zero_point)) * scale``.
``quant_ext.dequantize_per_channel`` subtracts in integers first. MLIR's ``i8`` states no sign, so a
dequantize reads unsigned codes exactly when its ``quant_max`` is above the signed maximum. A program
whose codes can disagree with that is refused.

Lowering derived from Merlin ``refactor/repository-layout`` 2451b8134,
src/merlin/compiler/quantization/linalg.py (``lower_quant_ext``, per-tensor quantize).
"""

from __future__ import annotations

from typing import Any

from xdsl.dialects import arith, tensor
from xdsl.dialects import math as mathd
from xdsl.dialects.builtin import (
    AffineMapAttr,
    ArrayAttr,
    FloatAttr,
    IntegerAttr,
    ModuleOp,
    StringAttr,
    TensorType,
    f32,
    i32,
)
from xdsl.dialects.func import FuncOp
from xdsl.dialects.linalg import ops as linalg
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend.ir import element_type, op_name

QUANTIZE = "quant_ext.quantize_per_tensor"
DEQUANTIZE = "quant_ext.dequantize_per_tensor"
DEQUANTIZE_CHANNELS = "quant_ext.dequantize_per_channel"
RECEIVED_OPS = {QUANTIZE, DEQUANTIZE, DEQUANTIZE_CHANNELS}
_OUTPUTS = {"int8": ("i8", -128, 127), "uint8": ("i8", 0, 255)}
_LAYOUT_OPS = {"linalg.transpose", "tensor.expand_shape", "tensor.collapse_shape", "tensor.extract_slice",
               "tensor.insert_slice", "tensor.concat"}
_ZERO_POINT_TYPES = ("i32", "i64")


def _integer_property(op: Any, name: str) -> int | None:
    attribute = op.properties.get(name, op.attributes.get(name))
    if not isinstance(attribute, IntegerAttr):
        return None
    return int(attribute.value.data)


def admission_problems(op: Any, unsigned: frozenset[int] = frozenset()) -> list[str]:
    """Return errors for the supported quantization signatures. ``unsigned`` lists the arguments that hold uint8."""
    if op_name(op) in (DEQUANTIZE, DEQUANTIZE_CHANNELS):
        return _dequantize_problems(op, unsigned)
    if op_name(op) != QUANTIZE:
        return [f"{op_name(op)} is not {QUANTIZE}"]
    problems = []
    if len(op.operands) != 3 or len(op.results) != 1:
        return ["quantize takes (value, scale, zero_point) and has one result"]
    value, scale, zero_point = (operand.type for operand in op.operands)
    result = op.results[0].type
    output = op.properties.get("output_dtype") or op.attributes.get("output_dtype")
    output = output.data if isinstance(output, StringAttr) else None
    if output not in _OUTPUTS:
        return [f"output_dtype {output!r} is not one of {sorted(_OUTPUTS)}"]
    storage, low, high = _OUTPUTS[output]
    quant_min, quant_max = _integer_property(op, "quant_min"), _integer_property(op, "quant_max")
    if quant_min is None or quant_max is None or not low <= quant_min < quant_max <= high:
        problems.append(f"quant_min/quant_max {quant_min}, {quant_max} are not ordered {output} bounds")
    if not all(isinstance(t, TensorType) for t in (value, scale, zero_point, result)):
        return problems + ["operands and result must be tensors"]
    if element_type(value) != "f32" or element_type(result) != storage:
        problems.append(f"quantizes {element_type(value)} to {element_type(result)}, expected f32 to {storage}")
    if value.get_shape() != result.get_shape() or any(d < 0 for d in value.get_shape()):
        problems.append("value and result must have one static shape")
    if scale.get_shape() != () or element_type(scale) != "f32":
        problems.append(f"scale must be a rank-0 f32 tensor, got {scale}")
    if zero_point.get_shape() != () or element_type(zero_point) not in _ZERO_POINT_TYPES:
        problems.append(f"zero_point must be a rank-0 {'/'.join(_ZERO_POINT_TYPES)} tensor, got {zero_point}")
    return problems


def _dequantize_problems(op, unsigned):
    if len(op.operands) != 3 or len(op.results) != 1:
        return ["dequantization needs values, scales, zero points and one result"]
    value, scale, zp, result = [v.type for v in (*op.operands, *op.results)]
    if not all(isinstance(t, TensorType) for t in (value, scale, zp, result)):
        return ["dequantization needs tensor operands and result"]
    if (element_type(value) not in {"i8", "i32"} or element_type(zp) not in _ZERO_POINT_TYPES
            or element_type(scale) != "f32" or element_type(result) != "f32"):
        return ["dequantization needs i8/i32 values, i32/i64 zero points and f32 scales/result"]
    shape, channels = value.get_shape(), ()
    if op_name(op) == DEQUANTIZE_CHANNELS:
        axis = _integer_property(op, "axis")
        if axis is None or not -len(shape) <= axis < len(shape):
            return [f"channel axis {axis} is outside shape {shape}"]
        channels = (shape[axis],)
    if result.get_shape() != shape or scale.get_shape() != channels or zp.get_shape() != channels:
        return ["dequantization requires one scale and zero point per tensor or channel, with unchanged result shape"]
    return _code_problems(op, unsigned)


def _signed_maximum(op):
    return (1 << (op.operands[0].type.element_type.width.data - 1)) - 1


def _reads_unsigned(op) -> bool:
    high = _integer_property(op, "quant_max")
    return high is not None and high > _signed_maximum(op)


def _code_signs(value, arguments) -> set[str]:
    """How the codes in ``value`` were written: signed, unsigned, either (they fit both) or unknown."""
    owner = value.owner
    if isinstance(owner, Block):
        if not isinstance(owner.parent_op(), FuncOp):
            return {"unknown"}
        return {"unsigned" if value.index in arguments else "signed"}
    if owner.name == "tensor.empty":
        return set()
    if op_name(owner) == QUANTIZE:
        low, high = _integer_property(owner, "quant_min"), _integer_property(owner, "quant_max")
        if low is None or high is None:
            return {"unknown"}
        return {"unsigned" if high > _OUTPUTS["int8"][2] else "signed" if low < 0 else "either"}
    if owner.name in _LAYOUT_OPS:
        return set().union(*(_code_signs(v, arguments) for v in owner.operands if isinstance(v.type, TensorType)))
    return {"unknown"}


def _code_problems(op, arguments):
    """Check the range, and that the sign it states is the sign of the codes."""
    low, high = (_integer_property(op, name) for name in ("quant_min", "quant_max"))
    byte = op.operands[0].type.element_type.width.data == 8
    signs = _code_signs(op.operands[0], arguments) if byte else {"signed"}  # wider codes are always signed
    if low is None and high is None:
        return ["the codes are unsigned, but no quant_max states it"] if "unsigned" in signs else []
    unsigned = byte and _reads_unsigned(op)
    maximum = _signed_maximum(op)
    floor, ceiling = (0, 2 * maximum + 1) if unsigned else (-maximum - 1, maximum)
    if low is None or high is None or not floor <= low < high <= ceiling:
        return ["quant_min and quant_max must be ordered bounds for the input type"]
    if unsigned and "signed" in signs or not unsigned and ("unsigned" in signs or low >= 0 and "unknown" in signs):
        return [f"quant_min and quant_max {low}, {high} do not state the sign of the codes"]
    return []


def lower_dequantize(module, unsigned=frozenset()) -> int:
    """Compute ``(value - zero_point) * scale`` in the order TorchAO rounds it.

    Per channel, the subtraction is an integer one and its result is cast to f32. Per tensor, both
    terms are cast first. Call before ``lower_quantize``: the sign check reads the quantize ops.
    """
    operations = [op for op in module.walk() if op_name(op) in (DEQUANTIZE, DEQUANTIZE_CHANNELS)]
    for op in operations:
        if problems := _dequantize_problems(op, unsigned):
            raise ValueError(f"unadmitted {op_name(op)}: {problems}")
        channels = op_name(op) == DEQUANTIZE_CHANNELS
        value, scale, zp = op.operands
        out = op.results[0].type
        rank = len(out.get_shape())
        body = Block(arg_types=[value.type.element_type, f32, zp.type.element_type, f32])
        x, factor, offset, _ = body.args
        if channels:
            if x.type != offset.type:
                extend = (arith.ExtUIOp if _reads_unsigned(op) else arith.ExtSIOp)(x, offset.type)
                body.add_op(extend)
                x = extend.result
            centered = arith.SubiOp(x, offset)
            floating = arith.SIToFPOp(centered.result, f32)
            steps = [centered, floating]
        else:
            convert = arith.UIToFPOp if _reads_unsigned(op) else arith.SIToFPOp
            terms = [convert(x, f32), arith.SIToFPOp(offset, f32)]
            floating = arith.SubfOp(*(term.result for term in terms))
            steps = [*terms, floating]
        scaled = arith.MulfOp(floating.result, factor)
        body.add_ops([*steps, scaled, linalg.YieldOp(scaled.result)])
        identity = AffineMap.identity(rank)
        axes = (identity.results[_integer_property(op, "axis") % rank],) if channels else ()
        channel = AffineMap(rank, 0, axes)
        init = tensor.EmptyOp((), out)
        lowered = linalg.GenericOp(
            inputs=(value, scale, zp), outputs=(init.tensor,), body=Region(body),
            indexing_maps=ArrayAttr([AffineMapAttr(m) for m in (identity, channel, channel, identity)]),
            iterator_types=ArrayAttr([linalg.IteratorTypeAttr(linalg.IteratorType.PARALLEL)] * rank),
            result_types=(out,))
        _carry(lowered, op, op_name(op).removeprefix("quant_ext."))
        Rewriter.replace_op(op, [init, lowered])
    return len(operations)


def _carry(new: Any, original: Any, transform: str) -> None:
    # ``prov.int8_conversion`` names the op whose result is the recorded int8 value: only the
    # lowered quantize itself keeps it, not the reciprocal feeding it.
    for key, value in original.attributes.items():
        if key.startswith("prov.") and (key != "prov.int8_conversion" or transform == "quantize_per_tensor"):
            new.attributes[key] = value
    new.attributes["prov.transform"] = StringAttr(transform)


def lower_quantize(module: ModuleOp) -> int:
    """Replace every admitted quantize with its linalg form; returns how many were lowered.

    Call only after ``admission_problems`` is empty for every quantize in ``module``.
    """
    rewrites = [op for op in module.walk() if op_name(op) == QUANTIZE]
    for op in rewrites:
        if problems := admission_problems(op):
            raise ValueError(f"unadmitted {QUANTIZE}: {problems}")
        value, scale, zero_point = op.operands
        out_type = op.results[0].type
        rank = len(out_type.get_shape())
        quant_min, quant_max = _integer_property(op, "quant_min"), _integer_property(op, "quant_max")

        reciprocal_body = Block(arg_types=[f32, f32])
        one = arith.ConstantOp(FloatAttr(1.0, f32))
        reciprocal = arith.DivfOp(one.result, reciprocal_body.args[0])
        reciprocal_body.add_ops([one, reciprocal, linalg.YieldOp(reciprocal.result)])
        reciprocal_init = tensor.EmptyOp((), scale.type)
        scalar = AffineMap(0, 0, ())
        inverse = linalg.GenericOp(
            inputs=(scale,), outputs=(reciprocal_init.tensor,), body=Region(reciprocal_body),
            indexing_maps=ArrayAttr([AffineMapAttr(scalar), AffineMapAttr(scalar)]),
            iterator_types=ArrayAttr([]), result_types=(scale.type,))
        _carry(inverse, op, "quantize_reciprocal")

        low = arith.ConstantOp(FloatAttr(float(quant_min), f32))
        high = arith.ConstantOp(FloatAttr(float(quant_max), f32))
        body = Block(arg_types=[f32, f32, zero_point.type.element_type, out_type.element_type])
        x, inverse_scale, zp, _ = body.args
        scaled = arith.MulfOp(x, inverse_scale)
        rounded = mathd.RoundEvenOp(scaled.result)
        zp_float = arith.SIToFPOp(zp, f32)
        shifted = arith.AddfOp(rounded.result, zp_float.result)
        lower_bounded = arith.MaximumfOp(shifted.result, low.result)
        bounded = arith.MinimumfOp(lower_bounded.result, high.result)
        ordered = arith.CmpfOp(bounded.result, bounded.result, "ord")
        zero = arith.ConstantOp(FloatAttr(0.0, f32))
        defined = arith.SelectOp(ordered.result, bounded.result, zero.result)
        body.add_ops([scaled, rounded, zp_float, shifted, lower_bounded, bounded, ordered, zero, defined])
        if quant_max > _OUTPUTS["int8"][2]:  # unsigned codes: the low byte of the i32 value
            converted = arith.FPToSIOp(defined.result, i32)
            body.add_op(converted)
            converted = arith.TruncIOp(converted.result, out_type.element_type)
        else:
            converted = arith.FPToSIOp(defined.result, out_type.element_type)
        body.add_ops([converted, linalg.YieldOp(converted.result)])
        identity, broadcast = AffineMap.identity(rank), AffineMap(rank, 0, ())
        init = tensor.EmptyOp((), out_type)
        quantize = linalg.GenericOp(
            inputs=(value, inverse.results[0], zero_point), outputs=(init.tensor,), body=Region(body),
            indexing_maps=ArrayAttr([AffineMapAttr(m) for m in (identity, broadcast, broadcast, identity)]),
            iterator_types=ArrayAttr([linalg.IteratorTypeAttr(linalg.IteratorType.PARALLEL)] * rank),
            result_types=(out_type,))
        _carry(quantize, op, "quantize_per_tensor")

        for helper in (reciprocal_init, low, high, init):
            _carry(helper, op, "quantize_operand")
        block = op.parent_block()
        for new in (reciprocal_init, inverse, low, high, init, quantize):
            block.insert_op_before(new, op)
        op.results[0].replace_all_uses_with(quantize.results[0])
        block.detach_op(op)
        op.erase()
    return len(rewrites)


def is_lowered_quantize(op: Any) -> bool:
    """An op produced by ``lower_quantize`` for the value quantization itself."""
    transform = op.attributes.get("prov.transform")
    return transform is not None and transform.data == "quantize_per_tensor"


def lowered_quantize_problems(op: Any) -> list[str]:
    """Check a lowered quantize body is exactly the canonical sequence."""
    expected = ["arith.mulf", "math.roundeven", "arith.sitofp", "arith.addf", "arith.maximumf",
                "arith.minimumf", "arith.cmpf", "arith.constant", "arith.select", "arith.fptosi", "linalg.yield"]
    names = [inner.name for inner in op.body.block.ops]
    if "arith.trunci" in names:
        expected.insert(-1, "arith.trunci")
    return [] if names == expected else [f"lowered quantize body {names} differs from {expected}"]


__all__ = ["QUANTIZE", "admission_problems", "is_lowered_quantize", "lower_quantize", "lowered_quantize_problems"]
