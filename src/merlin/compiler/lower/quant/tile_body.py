"""Lower declared tile arithmetic to executable standard MLIR."""

from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import AffineMapAttr, FloatAttr, TensorType, bf16, f32, i8, i32
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, IndexOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from merlin.compiler.interface.structured import signed_dot
from merlin.compiler.lower.quant import anchored, mx_block
from merlin.compiler.lower.quant.anchored import Scalar


def _finite_binary(block, signature):
    """Round each FP8 product and sum to BF16 with finite saturation.

    FP8 products are exact in FP32. The exact sum of two BF16 values can only
    affect BF16 tie-breaking when their exponents are close enough for FP32
    to keep both significands. The admitted FP8 products are normal in BF16.
    """
    lhs, rhs = block.args
    m, n, k = signature.mnk
    output = tensor.EmptyOp([], TensorType(bf16, (m, n)))
    body = Block(arg_types=[bf16])
    builder = Scalar(body)
    row, column = (builder.emit(IndexOp, axis) for axis in (0, 1))

    def native(b, value):
        bits = b.emit(arith.ExtUIOp, b.emit(arith.BitcastOp, value, i8), i32)
        normal = b.emit(arith.CmpiOp, b.emit(arith.AndIOp, bits, b.constant(120)), b.constant(0), "ne")
        wide = b.emit(arith.ExtFOp, value, f32)
        return b.emit(arith.SelectOp, normal, wide, b.emit(arith.ConstantOp, _float(0.0)))

    def narrow(b, value):
        largest = float.fromhex("0x1.fep127")
        lower = b.emit(arith.ConstantOp, _float(-largest))
        upper = b.emit(arith.ConstantOp, _float(largest))
        bounded = b.emit(arith.MinimumfOp, b.emit(arith.MaximumfOp, value, lower), upper)
        rounded = b.emit(arith.TruncFOp, bounded, bf16)
        return b.emit(arith.ExtFOp, rounded, f32)

    def mac(b, index, acc):
        a = b.emit(tensor.ExtractOp, lhs, [row, index], lhs.type.element_type)
        indices = [column, index] if signature.transposed else [index, column]
        w = b.emit(tensor.ExtractOp, rhs, indices, rhs.type.element_type)
        product = narrow(b, b.emit(arith.MulfOp, native(b, a), native(b, w)))
        return narrow(b, b.emit(arith.AddfOp, acc, product))

    value = builder.loop(k, builder.emit(arith.ConstantOp, _float(0.0)), mac)
    body.add_op(YieldOp(builder.emit(arith.TruncFOp, value, bf16)))
    op = GenericOp([], [output.tensor], Region(body), [AffineMapAttr(AffineMap.identity(2))],
                   [IteratorTypeAttr.parallel()] * 2, [output.tensor.type])
    block.add_ops([output, op])
    return op.results[0]


def _float(value):
    return FloatAttr(value, f32)


def emit(block, design, mapping):
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    signature = virtual_tile_signatures(design)[mapping]
    engine = design.reduction_policy(mapping).get("model", {}).get("engine")
    if engine == "anchored_integer_dot":
        return anchored.emit(block, signature.mnk)
    if engine == "finite_binary_reference":
        return _finite_binary(block, signature)
    if engine == "integer_reference" and not signature.transposed:
        return signed_dot(block, *block.args)
    if signature.lane_precision:
        return mx_block.emit(block, signature)
    raise ValueError(f"{design.name}.{mapping} has no standard MLIR numerical body")
