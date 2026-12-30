"""Lower declared tile arithmetic to executable standard MLIR."""

from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import AffineMapAttr, FloatAttr, TensorType, bf16, f32, i8, i16, i32
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, IndexOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from merlin.compiler.interface.structured import signed_dot
from merlin.compiler.lower.quant import anchored, mx_block
from merlin.compiler.lower.quant.anchored import Scalar


def _finite_binary(block, signature, *, host=False):
    """Round each FP8 product and sum to BF16 with finite saturation.

    FP8 products are exact in FP32. The exact sum of two BF16 values can only
    affect BF16 tie-breaking when their exponents are close enough for FP32
    to keep both significands. The admitted FP8 products are normal in BF16.
    """
    lhs, rhs, *seed = block.args
    m, n, k = signature.mnk
    output = tensor.EmptyOp([], TensorType(bf16, (m, n)))
    body = Block(arg_types=[bf16])
    builder = Scalar(body)
    row, column = (builder.emit(IndexOp, axis) for axis in (0, 1))

    def native(b, value):
        bits = b.emit(arith.ExtUIOp, b.emit(arith.BitcastOp, value, i8), i32)
        if not host:
            normal = b.emit(arith.CmpiOp, b.emit(arith.AndIOp, bits, b.constant(120)), b.constant(0), "ne")
            wide = b.emit(arith.ExtFOp, value, f32)
            return b.emit(arith.SelectOp, normal, wide, b.emit(arith.ConstantOp, _float(0.0)))
        # Scalar FP8 extf can survive LLVM conversion. Form the exact f32
        # bits from the verified E4M3 exponent and fraction instead.
        exponent = b.emit(arith.AndIOp, b.emit(arith.ShRUIOp, bits, b.constant(3)), b.constant(15))
        fraction = b.emit(arith.AndIOp, bits, b.constant(7))
        sign = b.emit(arith.ShLIOp, b.emit(arith.AndIOp, bits, b.constant(128)), b.constant(24))
        expanded = b.emit(arith.ShLIOp, b.emit(arith.AddiOp, exponent, b.constant(120)), b.constant(23))
        magnitude = b.emit(arith.OrIOp, expanded, b.emit(arith.ShLIOp, fraction, b.constant(20)))
        normal = b.emit(arith.CmpiOp, exponent, b.constant(0), "ne")
        word = b.emit(arith.SelectOp, normal, b.emit(arith.OrIOp, sign, magnitude), b.constant(0))
        return b.emit(arith.BitcastOp, word, f32)

    def bounded(b, value):
        largest = float.fromhex("0x1.fep127")
        lower = b.emit(arith.ConstantOp, _float(-largest))
        upper = b.emit(arith.ConstantOp, _float(largest))
        return b.emit(arith.MinimumfOp, b.emit(arith.MaximumfOp, value, lower), upper)

    def word(b, value):
        return b.emit(arith.ShRUIOp, b.emit(arith.BitcastOp, value, i32), b.constant(16))

    def narrow(b, value):
        value = bounded(b, value)
        if host:
            # For a finite f32, the retained bit and a 0x7fff bias implement
            # nearest-even BF16 rounding without a platform runtime helper.
            low_bit = b.emit(arith.AndIOp, word(b, value), b.constant(1))
            bits = b.emit(arith.AddiOp, b.emit(arith.BitcastOp, value, i32), b.constant(0x7fff))
            rounded = b.emit(arith.AddiOp, bits, low_bit)
            return b.emit(arith.BitcastOp, b.emit(arith.AndIOp, rounded, b.constant(-65536)), f32)
        rounded = b.emit(arith.TruncFOp, value, bf16)
        return b.emit(arith.ExtFOp, rounded, f32)

    def mac(b, index, acc):
        a = b.emit(tensor.ExtractOp, lhs, [row, index], lhs.type.element_type)
        indices = [column, index] if signature.transposed else [index, column]
        w = b.emit(tensor.ExtractOp, rhs, indices, rhs.type.element_type)
        product = narrow(b, b.emit(arith.MulfOp, native(b, a), native(b, w)))
        rounded = narrow(b, b.emit(arith.AddfOp, acc, product))
        if seed:
            # A zero product passes the addend through, including negative zero.
            return b.emit(arith.SelectOp, b.emit(arith.CmpfOp, product, zero, "oeq"), acc, rounded)
        return rounded

    zero = builder.emit(arith.ConstantOp, _float(0.0))
    initial = zero
    if seed:
        partial = builder.emit(tensor.ExtractOp, seed[0], [row, column], bf16)
        initial = builder.emit(arith.ExtFOp, partial, f32)
    value = builder.loop(k, initial, mac)
    result = (builder.emit(arith.BitcastOp, builder.emit(arith.TruncIOp, word(builder, value), i16), bf16)
              if host else builder.emit(arith.TruncFOp, value, bf16))
    body.add_op(YieldOp(result))
    op = GenericOp([], [output.tensor], Region(body), [AffineMapAttr(AffineMap.identity(2))],
                   [IteratorTypeAttr.parallel()] * 2, [output.tensor.type])
    block.add_ops([output, op])
    return op.results[0]


def _float(value):
    return FloatAttr(value, f32)


def supports_host(design, mapping):
    """Whether the verified virtual ABI has standard MLIR arithmetic."""
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    signature = virtual_tile_signatures(design).get(mapping)
    engine = design.reduction_policy(mapping).get("model", {}).get("engine")
    return signature is not None and (engine in {"anchored_integer_dot", "finite_binary_reference"}
                                      or engine == "integer_reference" and not signature.transposed
                                      or bool(signature.lane_precision))


def emit(block, design, mapping, *, host=False):
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    signature = virtual_tile_signatures(design)[mapping]
    engine = design.reduction_policy(mapping).get("model", {}).get("engine")
    if engine == "anchored_integer_dot":
        return anchored.emit(block, signature.mnk)
    if engine == "finite_binary_reference":
        return _finite_binary(block, signature, host=host)
    if engine == "integer_reference" and not signature.transposed:
        return signed_dot(block, *block.args)
    if signature.lane_precision:
        return mx_block.emit(block, signature, host=host)
    raise ValueError(f"{design.name}.{mapping} has no standard MLIR numerical body")
