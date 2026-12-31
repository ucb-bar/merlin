"""Choose how native host code evaluates strict floating-point operations."""

import re
import struct

from xdsl.dialects import arith, builtin, linalg, math, tensor
from xdsl.dialects.builtin import f32, i32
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


def cast_fp8_once(module) -> int:
    """Compute each cast from or to FP8 with f32 and i32 operations, and return how many there were.

    LLVM has no FP8 type, and MLIR's own expansion narrows a number through f16, which rounds it twice. FP8 and BF16
    numbers are exact in f32, so here only the step from f32 to FP8 rounds: to the nearest number, and to even halfway.
    """
    fp8, count = builtin.Float8E4M3FNType(), 0
    for op in list(module.walk()):
        if not isinstance(op, (arith.ExtFOp, arith.TruncFOp, arith.FPToSIOp)):
            continue
        source, target = op.input.type, op.result.type
        if fp8 not in (source, target) or source == builtin.f64:
            continue
        new, number = [], op.input

        def add(operation):
            new.append(operation)
            return operation.results[0]

        if source == fp8:
            number = _fp8_to_f32(add, number)
        elif source != f32:
            number = add(arith.ExtFOp(number, f32))
        if target == fp8:
            _f32_to_fp8(add, number)
        elif target in (builtin.bf16, builtin.f16):
            add(arith.TruncFOp(number, target))
        elif target != f32:
            add(type(op)(number, target))
        Rewriter.replace_op(op, new)
        count += 1
    return count


def _integer(add, value):
    return add(arith.ConstantOp.from_int_and_width(value, i32))


def _fp8_to_f32(add, number):
    """In the exponent field of f32, a code stands for its number divided by 2**120, the difference of the biases."""
    bits = add(arith.ExtUIOp(add(arith.BitcastOp(number, builtin.i8)), i32))
    code = add(arith.AndIOp(bits, _integer(add, 0x7F)))
    field = add(arith.BitcastOp(add(arith.ShLIOp(code, _integer(add, 20))), f32))
    size = add(arith.MulfOp(field, add(arith.ConstantOp(builtin.FloatAttr(2.0**120, f32)))))
    is_nan = add(arith.CmpiOp(code, _integer(add, 0x7F), "eq"))
    size = add(arith.SelectOp(is_nan, _integer(add, 0x7FC00000), add(arith.BitcastOp(size, i32))))
    sign = add(arith.ShLIOp(add(arith.AndIOp(bits, _integer(add, 0x80))), _integer(add, 24)))
    return add(arith.BitcastOp(add(arith.OrIOp(size, sign)), f32))


def _f32_to_fp8(add, number):
    """Round normal numbers in the bits of f32, and smaller ones by adding 2**14, where the last place of f32 is 2**-9.

    PyTorch has no infinity in this format either: a number that is too large becomes NaN, the largest code.
    """
    bits = add(arith.BitcastOp(number, i32))
    size = add(arith.AndIOp(bits, _integer(add, 0x7FFFFFFF)))
    odd = add(arith.AndIOp(add(arith.ShRUIOp(size, _integer(add, 20))), _integer(add, 1)))
    rounded = add(arith.AddiOp(add(arith.AddiOp(size, odd)), _integer(add, (1 << 19) - 1)))
    normal = add(arith.SubiOp(add(arith.ShRUIOp(rounded, _integer(add, 20))), _integer(add, 120 << 3)))
    anchor = add(arith.ConstantOp(builtin.FloatAttr(2.0**14, f32)))
    near = add(arith.BitcastOp(add(arith.AddfOp(add(arith.BitcastOp(size, f32)), anchor)), i32))
    small = add(arith.SubiOp(near, _integer(add, 127 + 14 << 23)))
    is_small = add(arith.CmpiOp(size, _integer(add, 127 - 6 << 23), "ult"))
    code = add(arith.MinUIOp(add(arith.SelectOp(is_small, small, normal)), _integer(add, 0x7F)))
    sign = add(arith.AndIOp(add(arith.ShRUIOp(bits, _integer(add, 24))), _integer(add, 0x80)))
    return add(arith.BitcastOp(add(arith.TruncIOp(add(arith.OrIOp(code, sign)), builtin.i8)), builtin.Float8E4M3FNType()))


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
