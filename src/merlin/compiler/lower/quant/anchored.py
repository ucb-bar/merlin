"""Emit the Atlas anchored integer dot as standard MLIR."""

from xdsl.dialects import arith, math, scf, tensor
from xdsl.dialects.builtin import AffineMapAttr, IndexType, TensorType, bf16, i8, i16, i32
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, IndexOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap


class Scalar:
    """Append scalar operations and return their first result."""

    def __init__(self, block):
        self.block = block

    def emit(self, op, *args):
        op = op(*args)
        self.block.add_op(op)
        return op.results[0]

    def constant(self, value, typ=i32):
        return self.emit(arith.ConstantOp.from_int_and_width, value, typ)

    def signed(self, bits, magnitude, sign):
        return self.emit(arith.SelectOp, self.emit(arith.CmpiOp, bits, self.constant(sign), "uge"),
                         self.emit(arith.SubiOp, self.constant(0), magnitude), magnitude)

    def decode(self, value, *, fraction, exponent_mask, bias, sign, width):
        bits = self.emit(arith.ExtUIOp, self.emit(arith.BitcastOp, value, width), i32)
        fraction_bits = self.emit(arith.AndIOp, bits, self.constant((1 << fraction) - 1))
        exponent = self.emit(arith.AndIOp, self.emit(arith.ShRUIOp, bits, self.constant(fraction)),
                             self.constant(exponent_mask))
        zero = self.emit(arith.CmpiOp, exponent, self.constant(0), "eq")
        magnitude = self.emit(arith.AddiOp, fraction_bits, self.constant(1 << fraction))
        signed = self.emit(arith.SelectOp, zero, self.constant(0), self.signed(bits, magnitude, sign))
        return signed, self.emit(arith.SubiOp, exponent, self.constant(bias))

    def loop(self, depth, initial, body):
        index = IndexType()
        lower, upper, step = (self.constant(n, index) for n in (0, depth, 1))
        block = Block(arg_types=[index, initial.type])
        value = body(Scalar(block), *block.args)
        block.add_op(scf.YieldOp(value))
        return self.emit(scf.ForOp, lower, upper, step, [initial], block)


def _product(builder, lhs, rhs, row, column, index):
    b = builder
    left = b.emit(tensor.ExtractOp, lhs, [row, index], lhs.type.element_type)
    right = b.emit(tensor.ExtractOp, rhs, [column, index], rhs.type.element_type)
    fmt = {"fraction": 3, "exponent_mask": 15, "bias": 7, "sign": 128, "width": i8}
    a, ae = b.decode(left, **fmt)
    w, we = b.decode(right, **fmt)
    product = b.emit(arith.MuliOp, a, w)
    magnitude = b.emit(math.AbsIOp, product)
    carry = b.emit(arith.CmpiOp, magnitude, b.constant(128), "uge")
    exponent = b.emit(arith.AddiOp, b.emit(arith.AddiOp, ae, we), b.emit(arith.ExtUIOp, carry, i32))
    significand = b.emit(arith.SelectOp, carry, product, b.emit(arith.ShLIOp, product, b.constant(1)))
    return significand, exponent


def _align(b, value, exponent, anchor):
    zero = b.constant(0)
    distance = b.emit(arith.SubiOp, anchor, exponent)
    safe = b.emit(arith.MaxSIOp, zero, b.emit(arith.MinSIOp, distance, b.constant(31)))
    shifted = b.emit(arith.ShLIOp, b.emit(math.AbsIOp, value), b.constant(24))
    magnitude = b.emit(arith.ShRUIOp, shifted, safe)
    magnitude = b.emit(arith.SelectOp, b.emit(arith.CmpiOp, distance, b.constant(32), "sge"), zero, magnitude)
    return b.emit(arith.SelectOp, b.emit(arith.CmpiOp, value, zero, "slt"),
                  b.emit(arith.SubiOp, zero, magnitude), magnitude)


def _readout(b, total, anchor):
    c, e = b.constant, b.emit
    zero = c(0)
    magnitude = e(math.AbsIOp, total)
    lead = e(arith.SubiOp, c(31), e(math.CountLeadingZerosOp, magnitude))
    right = e(arith.MaxSIOp, zero, e(arith.SubiOp, lead, c(7)))
    left = e(arith.MaxSIOp, zero, e(arith.SubiOp, c(7), lead))
    truncated = e(arith.ShRUIOp, magnitude, right)
    remainder = e(arith.SubiOp, magnitude, e(arith.ShLIOp, truncated, right))
    midpoint = e(arith.ShLIOp, c(1), e(arith.MaxSIOp, zero, e(arith.SubiOp, right, c(1))))
    tie = e(arith.AndIOp, e(arith.CmpiOp, remainder, midpoint, "eq"),
            e(arith.CmpiOp, e(arith.AndIOp, truncated, c(1)), zero, "ne"))
    up = e(arith.OrIOp, tie, e(arith.CmpiOp, remainder, midpoint, "ugt"))
    rounded = e(arith.ShLIOp, e(arith.AddiOp, truncated, e(arith.ExtUIOp, up, i32)), left)
    carry = e(arith.CmpiOp, rounded, c(256), "eq")
    exponent = e(arith.AddiOp, e(arith.AddiOp, e(arith.AddiOp, lead, anchor), c(96)), e(arith.ExtUIOp, carry, i32))
    fraction = e(arith.AndIOp, rounded, c(127))
    bits = e(arith.OrIOp, e(arith.ShLIOp, exponent, c(7)), fraction)
    bits = e(arith.SelectOp, e(arith.CmpiOp, exponent, c(255), "sge"), c(0x7f7f), bits)
    sign = e(arith.SelectOp, e(arith.CmpiOp, total, zero, "slt"), c(0x8000), zero)
    inactive = e(arith.OrIOp, e(arith.CmpiOp, exponent, zero, "sle"), e(arith.CmpiOp, total, zero, "eq"))
    bits = e(arith.SelectOp, inactive, zero, e(arith.OrIOp, bits, sign))
    return e(arith.BitcastOp, e(arith.TruncIOp, bits, i16), bf16)


def emit(block, shape):
    """Two passes over K find the shared exponent and accumulate aligned terms."""
    lhs, rhs, *seed = block.args
    m, n, k = shape
    output = tensor.EmptyOp([], TensorType(bf16, (m, n)))
    body = Block(arg_types=[bf16])
    builder = Scalar(body)
    row, column = (builder.emit(IndexOp, axis) for axis in (0, 1))
    zero = builder.constant(0)
    inactive_exp = builder.constant(-256)
    if seed:
        value = builder.emit(tensor.ExtractOp, seed[0], [row, column], bf16)
        initial, initial_exp = builder.decode(value, fraction=7, exponent_mask=255, bias=127, sign=32768, width=i16)
        initial_exp = builder.emit(arith.SelectOp, builder.emit(arith.CmpiOp, initial, zero, "eq"),
                                   inactive_exp, initial_exp)
    else:
        initial, initial_exp = zero, inactive_exp

    def maximum(b, index, current):
        product, exponent = _product(b, lhs, rhs, row, column, index)
        active = b.emit(arith.CmpiOp, product, zero, "ne")
        return b.emit(arith.SelectOp, active, b.emit(arith.MaxSIOp, exponent, current), current)

    head = builder.loop(k, initial_exp, maximum)
    anchor = builder.emit(arith.AddiOp, head, builder.constant((k + 1).bit_length() + 1))

    def accumulate(b, index, total):
        product, exponent = _product(b, lhs, rhs, row, column, index)
        return b.emit(arith.AddiOp, total, _align(b, product, exponent, anchor))

    total = builder.loop(k, _align(builder, initial, initial_exp, anchor), accumulate)
    body.add_op(YieldOp(_readout(builder, total, anchor)))
    op = GenericOp([], [output.tensor], Region(body), [AffineMapAttr(AffineMap.identity(2))],
                   [IteratorTypeAttr.parallel()] * 2, [output.tensor.type])
    block.add_ops([output, op])
    return op.results[0]
