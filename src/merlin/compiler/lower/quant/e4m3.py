"""Shared integer lowering of BF16 lanes to E4M3 storage bytes."""

from xdsl.dialects import arith
from xdsl.dialects.builtin import i8, i16, i32


def pack_e4m3_bits(b, lane, scale_code):
    """Return raw E4M3 codes for a BF16 lane and a verified E8M0 shift code."""
    c, e = b.constant, b.emit
    bits = e(arith.ExtUIOp, e(arith.BitcastOp, lane, i16), i32)
    exponent = e(arith.AndIOp, e(arith.ShRUIOp, bits, c(7)), c(255))
    fraction = e(arith.AndIOp, bits, c(127))
    sign = e(arith.AndIOp, e(arith.ShRUIOp, bits, c(8)), c(128))
    q = e(arith.ShRUIOp, e(arith.OrIOp, fraction, c(128)), c(4))
    guard = e(arith.AndIOp, e(arith.ShRUIOp, fraction, c(3)), c(1))
    sticky_or_odd = e(arith.OrIOp, e(arith.AndIOp, fraction, c(7)), e(arith.AndIOp, q, c(1)))
    tie = e(arith.ExtUIOp, e(arith.CmpiOp, sticky_or_odd, c(0), "ne"), i32)
    q = e(arith.AddiOp, q, e(arith.AndIOp, guard, tie))
    carry = e(arith.ExtUIOp, e(arith.CmpiOp, q, c(16), "eq"), i32)
    mantissa = e(arith.AndIOp, q, c(7))
    shift_code = c(scale_code) if isinstance(scale_code, int) else scale_code
    adjusted = e(arith.AddiOp, e(arith.SubiOp, exponent, shift_code), carry)
    magnitude = e(arith.OrIOp, e(arith.ShLIOp, e(arith.AddiOp, adjusted, c(7)), c(3)), mantissa)
    magnitude = e(arith.MinSIOp, magnitude, c(126))
    special = e(arith.CmpiOp, exponent, c(255), "eq")
    magnitude = e(arith.SelectOp, special, c(126), magnitude)
    invalid = e(arith.OrIOp, e(arith.CmpiOp, exponent, c(0), "eq"),
                e(arith.AndIOp, special, e(arith.CmpiOp, fraction, c(0), "ne")))
    underflow = e(arith.AndIOp, e(arith.CmpiOp, exponent, c(255), "ne"),
                  e(arith.CmpiOp, adjusted, c(-6), "slt"))
    code = e(arith.SelectOp, e(arith.OrIOp, invalid, underflow), c(0), e(arith.OrIOp, sign, magnitude))
    return e(arith.TruncIOp, code, i8)
