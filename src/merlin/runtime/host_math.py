"""Select the evaluation precision of strict operations in native host code."""

import re
import struct

from xdsl.dialects import arith, builtin, math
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
        line = re.sub(r"\((\S+) : bf16\) : bf16", lambda match: f"({_bf16_word(match[1])} : i16) : i16", line)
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
