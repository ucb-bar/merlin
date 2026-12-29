"""Choose how native host code evaluates strict floating-point operations."""

import re
import struct

from xdsl.dialects import arith, builtin, linalg, math, tensor
from xdsl.dialects.builtin import i32
from xdsl.ir import Block
from xdsl.rewriter import Rewriter


_MOVES = {"alloca", "bitcast", "br", "cond_br", "getelementptr", "load", "mlir.constant", "mlir.poison", "mlir.undef",
          "mlir.zero", "select", "store"}


def move_bf16_as_integers(text: str) -> str:
    """Return a printed LLVM-dialect module that moves its BF16 values as i16.

    LLVM 23 keeps a BF16 value that lives across blocks in an FP32 register on RV64, and calls __truncsfbf2 to store
    it. A module that computes with a BF16 value, or passes one to a function, is returned as it is.
    """
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        # A pointer has no element type, so a global can keep its BF16 initializer. Its name can contain "bf16" too.
        types = re.sub(r'@("[^"]*"|[\w$.-]+)', "", line)
        if "bf16" not in types or line.lstrip().startswith("llvm.mlir.global"):
            continue
        operation = re.search(r"\bllvm\.((?:mlir\.)?\w+)", line)
        block = line.lstrip().startswith("^")
        if "xbf16" in line or not (block or operation and operation[1] in _MOVES):
            return text
        line = re.sub(r"\((\S+) : bf16\)( \{.*\})? : bf16",
                      lambda match: f"({_bf16_word(match[1])} : i16){match[2] or ''} : i16", line)
        lines[index] = re.sub(r"\bbf16\b", "i16", line)
    return "".join(lines)


def _bf16_word(literal):
    """Return the signed 16-bit word of a BF16 literal, which MLIR prints in decimal or as hexadecimal bits."""
    if literal.startswith("0x"):
        word = int(literal, 16)
    else:
        bits, = struct.unpack("<I", struct.pack("<f", float(literal)))
        word = (bits + 0x7FFF + (bits >> 16 & 1)) >> 16
    return word - (word >> 15 << 16)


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


def _constant(value):
    """The number a scalar always holds, through integer conversions, splats and loop inputs."""
    owner = value.owner
    if isinstance(owner, Block):
        loop = owner.parent_op()
        inputs = loop.inputs if isinstance(loop, linalg.GenericOp) else ()
        return _constant(inputs[value.index]) if value.index < len(inputs) else None
    if isinstance(owner, (arith.SIToFPOp, tensor.SplatOp)):
        return _constant(owner.operands[0])
    number = owner.value if isinstance(owner, arith.ConstantOp) else None
    return number.value.data if isinstance(number, (builtin.IntegerAttr, builtin.FloatAttr)) else None


def _quantized(op):
    """``x, zero, low, high`` of ``fptosi(clamp(roundeven(x) + zero))``, or None.

    The program may turn a clamped value that is not a number into code 0. Without that choice its
    conversion is undefined, so 0 is allowed there too.
    """
    value = op.input
    if isinstance(select := value.owner, arith.SelectOp):
        test, value = select.cond.owner, select.lhs
        if not (isinstance(test, arith.CmpfOp) and test.predicate.value.data == 7
                and test.lhs is test.rhs is value and _constant(select.rhs) == 0):
            return None
    bounds = {}
    for _ in range(2):
        if type(clamp := value.owner) not in (arith.MinimumfOp, arith.MaximumfOp) or type(clamp) in bounds:
            return None
        value, bounds[type(clamp)] = clamp.lhs, _constant(clamp.rhs)
    zero = 0
    if isinstance(add := value.owner, arith.AddfOp):
        value, zero = add.lhs, _constant(add.rhs)
    if not isinstance(value.owner, math.RoundEvenOp) or value.type != builtin.f32:
        return None
    low, high, width = bounds[arith.MaximumfOp], bounds[arith.MinimumfOp], op.result.type.width.data
    # Binary32 holds every sum of two integers this small, so moving the zero point is exact.
    if any(n is None or not abs(n) <= 1 << 22 or n != int(n) for n in (zero, low, high)):
        return None
    if width > 32 or not -(1 << (width - 1)) <= low <= 0 <= high < 1 << (width - 1):
        return None
    return value.owner.operand, int(zero), int(low), int(high)


def clamp_before_rounding(module) -> int:
    """Clamp a quantized value first, then round it straight to an integer and add the zero point.

    Rounding keeps order and leaves whole numbers alone, so whole bounds clamp equally before it.
    That leaves plain minimum and maximum instructions, and RV64 rounds and converts in one. The code of
    what is not a number is chosen last, on integers: chosen earlier, LLVM makes it a branch around the rounding.
    """
    count = 0
    for op in list(module.walk()):
        if not isinstance(op, arith.FPToSIOp) or (found := _quantized(op)) is None:
            continue
        (value, zero, low, high), new = found, []

        def add(operation):
            new.append(operation)
            return operation.results[0]

        def number(n):
            return add(arith.ConstantOp(builtin.FloatAttr(float(n), builtin.f32)))

        def integer(n):
            return add(arith.ConstantOp.from_int_and_width(n, i32))

        inside = add(arith.MinnumfOp(add(arith.MaxnumfOp(value, number(low - zero))), number(high - zero)))
        code = add(arith.FPToSIOp(add(math.RoundEvenOp(inside)), i32))
        if zero:
            code = add(arith.AddiOp(code, integer(zero)))
        code = add(arith.SelectOp(add(arith.CmpfOp(value, value, "ord")), code, integer(0)))
        if op.result.type != i32:
            add(arith.TruncIOp(code, op.result.type))
        Rewriter.replace_op(op, new)
        count += 1
    return count


# The formats below 16 bits that hold numbers. xDSL states the exponent bits, fraction bits and bias of each.
SMALL_FLOATS = (builtin.Float8E4M3FNType, builtin.Float8E5M2Type, builtin.Float6E3M2FNType, builtin.Float6E2M3FNType,
                builtin.Float4E2M1FNType)
# The scale of a block of such numbers: a power of two, without a sign and without zero.
SCALE = builtin.Float8E8M0FNUType


def expand_float_casts(module) -> int:
    """Compute the casts between f32, bf16, FP8, FP6, FP4 and block scales with integer and f32 operations.

    LLVM has no casts for the formats below 16 bits. On RISC-V its cast from f32 to bf16 calls ``__truncsfbf2``, which the libgcc of
    GCC 13 does not have. MLIR's own expansion (``arith-expand``) narrows to FP8 through f16, which rounds twice. In FP4
    it rounds halfway cases up, and numbers between -0.5 and -0.25 lose their sign. Here every number is first written as
    f32, which is exact, and then rounded once, to the nearest and to even in the middle. LLVM's cast from bf16 to f32 is
    exact and stays.
    """
    count = 0
    for op in list(module.walk()):
        if not isinstance(op, (arith.ExtFOp, arith.TruncFOp)):
            continue
        source, target = kinds = op.input.type, op.result.type
        known = all(kind in (builtin.f32, builtin.bf16) or isinstance(kind, (*SMALL_FLOATS, SCALE)) for kind in kinds)
        if not known or kinds == (builtin.bf16, builtin.f32):
            continue
        ops = []

        def add(new):
            ops.append(new)
            return new.results[0]

        if isinstance(source, SMALL_FLOATS):
            bits = _widen(add, op.input)
        elif isinstance(source, SCALE):
            bits = _widen_scale(add, op.input)
        elif source == builtin.bf16:
            half = add(arith.ExtUIOp(add(arith.BitcastOp(op.input, builtin.i16)), builtin.i32))
            bits = add(arith.ShLIOp(half, _i32(add, 16)))
        else:
            bits = add(arith.BitcastOp(op.input, builtin.i32))
        if isinstance(target, SMALL_FLOATS):
            code = _narrow(add, bits, target)
        elif isinstance(target, SCALE):
            code = _narrow_scale(add, bits)
        elif target == builtin.bf16:
            code = _narrow_bf16(add, bits, op.input if source == builtin.f32 else None)
        else:
            code = bits
        add(arith.BitcastOp(code, target))
        Rewriter.replace_op(op, ops)
        count += 1
    return count


def _i32(add, value):
    return add(arith.ConstantOp.from_int_and_width(value, 32))


def _layout(kind):
    """The fraction bits, the exponent bias, the last code without a sign, and the first that is no finite number."""
    form = kind.SEMANTICS
    last = (1 << form.exponent_bits + form.mantissa_bits) - 1
    first = {builtin.FloatNonfiniteBehavior.IEEE: last >> form.mantissa_bits << form.mantissa_bits,
             builtin.FloatNonfiniteBehavior.NAN_ONLY: last,
             builtin.FloatNonfiniteBehavior.FINITE_ONLY: None}[form.nonfinite]
    return form.mantissa_bits, form.exponent_bias, last, first


def _narrow(add, bits, target):
    """The code of the FP8, FP6 or FP4 number nearest to an f32 number.

    A number that is too large becomes infinity in f8E5M2 and NaN in f8E4M3FN, as in PyTorch, and the largest number in
    the FP6 and FP4 formats, which have neither. NaN has no code there and becomes the largest number too.
    """
    fraction, bias, last, first = _layout(target)
    drop = 23 - fraction
    size = add(arith.AndIOp(bits, _i32(add, 0x7FFFFFFF)))
    # A normal number: add half of the last place, and a bit less if it is even, then drop the other bits.
    odd = add(arith.AndIOp(add(arith.ShRUIOp(size, _i32(add, drop))), _i32(add, 1)))
    rounded = add(arith.AddiOp(add(arith.AddiOp(size, odd)), _i32(add, (1 << drop - 1) - 1)))
    normal = add(arith.SubiOp(add(arith.ShRUIOp(rounded, _i32(add, drop))), _i32(add, 127 - bias << fraction)))
    # A smaller one: next to 2**(24 - bias - fraction), the last place of f32 is that of these small numbers.
    anchor = 24 - bias - fraction
    near = add(arith.AddfOp(add(arith.BitcastOp(size, builtin.f32)),
                            add(arith.ConstantOp(builtin.FloatAttr(2.0**anchor, builtin.f32)))))
    small = add(arith.SubiOp(add(arith.BitcastOp(near, builtin.i32)), _i32(add, 127 + anchor << 23)))
    code = add(arith.SelectOp(add(arith.CmpiOp(size, _i32(add, 128 - bias << 23), "ult")), small, normal))
    code = add(arith.MinUIOp(code, _i32(add, last if first is None else first)))
    if first is not None:
        code = add(arith.SelectOp(add(arith.CmpiOp(size, _i32(add, 0x7F800000), "ugt")), _i32(add, last), code))
    width = target.bitwidth
    sign = add(arith.AndIOp(add(arith.ShRUIOp(bits, _i32(add, 32 - width))), _i32(add, 1 << width - 1)))
    return add(arith.TruncIOp(add(arith.OrIOp(code, sign)), builtin.IntegerType(width)))


def _narrow_bf16(add, bits, number):
    """The upper half of the bits of an f32 number, rounded. Without ``number``, the lower half is known to be zero."""
    if number is None:
        return add(arith.TruncIOp(add(arith.ShRUIOp(bits, _i32(add, 16))), builtin.i16))
    nan = add(arith.CmpfOp(number, number, "une"))
    odd = add(arith.AndIOp(add(arith.ShRUIOp(bits, _i32(add, 16))), _i32(add, 1)))
    rounded = add(arith.AddiOp(bits, add(arith.AddiOp(odd, _i32(add, 0x7FFF)))))
    code = add(arith.TruncIOp(add(arith.ShRUIOp(rounded, _i32(add, 16))), builtin.i16))
    return add(arith.SelectOp(nan, add(arith.ConstantOp.from_int_and_width(0x7FC0, 16)), code))


def _widen(add, number):
    """The bits of the f32 number equal to an FP8, FP6 or FP4 number."""
    fraction, bias, last, first = _layout(number.type)
    width = number.type.bitwidth
    bits = add(arith.ExtUIOp(add(arith.BitcastOp(number, builtin.IntegerType(width))), builtin.i32))
    code = add(arith.AndIOp(bits, _i32(add, last)))
    # With the exponent field of the small format in that of f32, the number is too small by the difference of the
    # biases. This also holds without a leading one, because f32 then has none either.
    field = add(arith.ShLIOp(code, _i32(add, 23 - fraction)))
    finite = add(arith.MulfOp(add(arith.BitcastOp(field, builtin.f32)),
                              add(arith.ConstantOp(builtin.FloatAttr(2.0**(127 - bias), builtin.f32)))))
    size = add(arith.BitcastOp(finite, builtin.i32))
    if first is not None:
        other = add(arith.OrIOp(field, _i32(add, 0x7F800000)))
        size = add(arith.SelectOp(add(arith.CmpiOp(code, _i32(add, first), "ult")), size, other))
    sign = add(arith.ShLIOp(add(arith.AndIOp(bits, _i32(add, 1 << width - 1))), _i32(add, 32 - width)))
    return add(arith.OrIOp(size, sign))


def _narrow_scale(add, bits):
    """The code of the power of two nearest to an f32 number, whose sign is dropped, as in PyTorch.

    The middle of two powers of two goes up. Infinity and NaN become NaN, the code after the largest power of two.
    """
    size = add(arith.AndIOp(bits, _i32(add, 0x7FFFFFFF)))
    # The smallest scale, 2**-127, is half of the smallest normal number of f32 and has no exponent field of its own.
    normal = add(arith.ExtUIOp(add(arith.CmpiOp(size, _i32(add, 1 << 23), "uge")), builtin.i32))
    rounded = add(arith.AddiOp(size, add(arith.AddiOp(normal, _i32(add, (1 << 22) - 1)))))
    code = add(arith.MinUIOp(add(arith.ShRUIOp(rounded, _i32(add, 23))), _i32(add, 255)))
    return add(arith.TruncIOp(code, builtin.i8))


def _widen_scale(add, number):
    """The bits of the f32 number equal to a block scale: the code is its exponent field."""
    code = add(arith.ExtUIOp(add(arith.BitcastOp(number, builtin.i8)), builtin.i32))
    field = add(arith.ShLIOp(code, _i32(add, 23)))
    smallest = add(arith.CmpiOp(code, _i32(add, 0), "eq"))
    number = add(arith.SelectOp(smallest, _i32(add, 1 << 22), field))
    return add(arith.SelectOp(add(arith.CmpiOp(code, _i32(add, 255), "eq")), _i32(add, 0x7FC00000), number))
