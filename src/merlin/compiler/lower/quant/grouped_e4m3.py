"""Lower whole-tensor BF16 scale selection and E4M3 packing to standard MLIR."""

from xdsl.dialects import arith, math, tensor
from xdsl.dialects.builtin import AffineMapAttr, NoneAttr, TensorType, bf16, i8, i16, i32
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from merlin.compiler.lower.quant.anchored import Scalar
from merlin.compiler.lower.quant.e4m3 import pack_e4m3_bits


def _exponent(b, maximum, rule):
    c, e = b.constant, b.emit
    zero = c(0)
    encoded = e(arith.ShRUIOp, maximum, c(7))
    normal = e(arith.CmpiOp, encoded, zero, "ne")
    nonzero = e(arith.CmpiOp, maximum, zero, "ne")
    highest = e(arith.SubiOp, c(31), e(math.CountLeadingZerosOp, maximum))
    exponent = e(arith.SelectOp, normal, e(arith.SubiOp, encoded, c(135)), e(arith.SubiOp, highest, c(141)))
    if rule == "nc":
        normal_bump = e(arith.CmpiOp, e(arith.AndIOp, maximum, c(127)), c(96), "ugt")
        power = e(arith.ShLIOp, c(1), e(arith.AndIOp, highest, c(7)))
        subnormal_bump = e(arith.CmpiOp, e(arith.ShLIOp, maximum, c(2)), e(arith.MuliOp, power, c(7)), "ugt")
        bump = e(arith.ExtUIOp, e(arith.SelectOp, normal, normal_bump, subnormal_bump), i32)
        exponent = e(arith.AddiOp, exponent, bump)
    return e(arith.SelectOp, nonzero, exponent, zero)


def emit(source, *, rule):
    """Return ordered operations and two SSA values, raw codes and a signed exponent.

    The packing shift is clamped to the E8M0 domain. The result exponent
    retains the original signed value for downstream arithmetic.
    """
    typ = source.type
    if (not isinstance(typ, TensorType) or typ.element_type != bf16 or not isinstance(typ.encoding, NoneAttr)
            or len(shape := typ.get_shape()) != 2 or min(shape) <= 0 or rule not in ("ref", "nc")):
        raise ValueError("grouped E4M3 requires dense rank-two BF16 and an admitted scale rule")

    tile_map = AffineMapAttr(AffineMap.identity(2))
    scalar_map = AffineMapAttr(AffineMap(2, 0, ()))
    scalar = TensorType(i32, ())
    codes_type = TensorType(i8, shape)
    graph = Block()
    b = Scalar(graph)
    e, c = b.emit, b.constant

    reduce = Block(arg_types=[bf16, i32])
    lane = Scalar(reduce)
    bits = lane.emit(arith.ExtUIOp, lane.emit(arith.BitcastOp, reduce.args[0], i16), i32)
    magnitude = lane.emit(arith.AndIOp, bits, lane.constant(0x7fff))
    finite = lane.emit(arith.CmpiOp, magnitude, lane.constant(0x7f80), "ult")
    magnitude = lane.emit(arith.SelectOp, finite, magnitude, lane.constant(0))
    greatest = lane.emit(arith.MaxSIOp, reduce.args[1], magnitude)
    reduce.add_op(YieldOp(greatest))
    initial = e(tensor.SplatOp, c(0), [], scalar)
    maximum = e(GenericOp, [source], [initial], Region(reduce), [tile_map, scalar_map],
                [IteratorTypeAttr.reduction()] * 2, [scalar])
    exponent = _exponent(b, e(tensor.ExtractOp, maximum, [], i32), rule)
    shift = e(arith.MinSIOp, e(arith.MaxSIOp, exponent, c(-127)), c(127))
    scale = tensor.FromElementsOp(e(arith.AddiOp, shift, c(127)), result_type=scalar)
    graph.add_op(scale)
    result_exponent = tensor.FromElementsOp(exponent, result_type=scalar)
    graph.add_op(result_exponent)

    pack = Block(arg_types=[bf16, i32, i8])
    packed = pack_e4m3_bits(Scalar(pack), pack.args[0], pack.args[1])
    pack.add_op(YieldOp(packed))
    output = e(tensor.EmptyOp, [], codes_type)
    codes = e(GenericOp, [source, scale.result], [output], Region(pack), [tile_map, scalar_map, tile_map],
              [IteratorTypeAttr.parallel()] * 2, [codes_type])
    ops = list(graph.ops)
    for op in ops:
        graph.detach_op(op)
    return ops, [codes, result_exponent.result]
