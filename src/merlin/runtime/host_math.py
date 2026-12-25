"""Select the evaluation precision of strict operations in native host code, and expand casts that LLVM does not have."""

from xdsl.dialects import arith, builtin, math
from xdsl.rewriter import Rewriter


def widen_strict_exp(module) -> int:
    """Evaluate a scalar f32 exponential in f64 and round its result back to f32.

    Using the host's f32 exponential directly can shift a subsequent
    round-to-even quantization across a halfway point by one code. The host
    path uses the wider approximation and retains each surrounding f32 rounding.
    Explicit fast-math operations keep the backend's original evaluation policy.
    """
    count = 0
    for op in list(module.walk()):
        if not isinstance(op, math.ExpOp) or op.result.type != builtin.f32 or op.fastmath.data:
            continue
        extend = arith.ExtFOp(op.operand, builtin.f64)
        evaluate = math.ExpOp(extend)
        evaluate.attributes.update(op.attributes)
        narrow = arith.TruncFOp(evaluate, builtin.f32)
        Rewriter.replace_op(op, [extend, evaluate, narrow])
        count += 1
    return count


# format: (fraction bits, exponent bias, the first code that is no finite number)
FP8 = {"f8E4M3FN": (3, 7, 0x7F), "f8E5M2": (2, 15, 0x7C)}


def expand_fp8_casts(module) -> int:
    """Compute the casts between f32 and an 8-bit float with integer and f32 operations.

    LLVM has no such casts. MLIR's own expansion (``arith-expand``) narrows a number to f16 first. That rounds twice, so a
    number just beside the middle of two FP8 numbers can go to the wrong one. Here a number is rounded once, to the nearest
    and to even in the middle, as PyTorch does. A number that is too large becomes the first code that is not finite.
    """
    count = 0
    for op in list(module.walk()):
        if isinstance(op, arith.TruncFOp) and op.input.type == builtin.f32 and str(op.result.type) in FP8:
            expand = _narrow
        elif isinstance(op, arith.ExtFOp) and op.result.type == builtin.f32 and str(op.input.type) in FP8:
            expand = _widen
        else:
            continue
        Rewriter.replace_op(op, expand(op.input, op.result.type))
        count += 1
    return count


def _narrow(number, target):
    fraction, bias, top = FP8[str(target)]
    drop = 23 - fraction
    ops = []

    def add(op):
        ops.append(op)
        return op.results[0]

    def i32(value):
        return add(arith.ConstantOp.from_int_and_width(value, 32))

    bits = add(arith.BitcastOp(number, builtin.i32))
    size = add(arith.AndIOp(bits, i32(0x7FFFFFFF)))
    # A normal number: add half of the last place, and a bit less if it is even, then drop the other bits.
    odd = add(arith.AndIOp(add(arith.ShRUIOp(size, i32(drop))), i32(1)))
    rounded = add(arith.AddiOp(add(arith.AddiOp(size, odd)), i32((1 << drop - 1) - 1)))
    normal = add(arith.SubiOp(add(arith.ShRUIOp(rounded, i32(drop))), i32(127 - bias << fraction)))
    # A smaller one: next to 2**(24 - bias - fraction), the last place of f32 is that of these FP8 numbers.
    anchor = 24 - bias - fraction
    near = add(arith.AddfOp(add(arith.BitcastOp(size, builtin.f32)),
                            add(arith.ConstantOp(builtin.FloatAttr(2.0**anchor, builtin.f32)))))
    small = add(arith.SubiOp(add(arith.BitcastOp(near, builtin.i32)), i32(127 + anchor << 23)))
    code = add(arith.SelectOp(add(arith.CmpiOp(size, i32(128 - bias << 23), "ult")), small, normal))
    code = add(arith.MinUIOp(code, i32(top)))
    code = add(arith.SelectOp(add(arith.CmpiOp(size, i32(0x7F800000), "ugt")), i32(0x7F), code))
    sign = add(arith.AndIOp(add(arith.ShRUIOp(bits, i32(24))), i32(0x80)))
    add(arith.BitcastOp(add(arith.TruncIOp(add(arith.OrIOp(code, sign)), builtin.i8)), target))
    return ops


def _widen(number, target):
    fraction, bias, top = FP8[str(number.type)]
    ops = []

    def add(op):
        ops.append(op)
        return op.results[0]

    def i32(value):
        return add(arith.ConstantOp.from_int_and_width(value, 32))

    bits = add(arith.ExtUIOp(add(arith.BitcastOp(number, builtin.i8)), builtin.i32))
    code = add(arith.AndIOp(bits, i32(0x7F)))
    # With the exponent field of FP8 in that of f32, the number is too small by the difference of the biases. This also holds
    # without a leading one, because f32 then has none either.
    field = add(arith.ShLIOp(code, i32(23 - fraction)))
    finite = add(arith.MulfOp(add(arith.BitcastOp(field, builtin.f32)),
                              add(arith.ConstantOp(builtin.FloatAttr(2.0**(127 - bias), builtin.f32)))))
    other = add(arith.OrIOp(field, i32(0x7F800000)))
    size = add(arith.SelectOp(add(arith.CmpiOp(code, i32(top), "ult")), add(arith.BitcastOp(finite, builtin.i32)), other))
    sign = add(arith.ShLIOp(add(arith.AndIOp(bits, i32(0x80))), i32(24)))
    add(arith.BitcastOp(add(arith.OrIOp(size, sign)), target))
    return ops
