"""Exact unary lane contracts carried as standard parallel Linalg."""

from dataclasses import dataclass

from xdsl.dialects import arith, builtin, func, tensor
from xdsl.dialects.builtin import AffineMapAttr, Float8E4M3FNType, TensorType, bf16, i8, i16, i32
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.lower.quant.anchored import Scalar


RESULTS = {"clear_negative_bf16": bf16, "scaled_e4m3_rne": Float8E4M3FNType()}


@dataclass(frozen=True)
class Unary:
    operation: str
    shape: tuple[int, ...]
    scale_code: int | None = None
    rounding: str = "nearest_even"


def _clear_negative(b, lane):
    bits = b.emit(arith.BitcastOp, lane, i16)
    zero = b.constant(0, i16)
    negative = b.emit(arith.CmpiOp, bits, zero, "slt")
    return b.emit(arith.BitcastOp, b.emit(arith.SelectOp, negative, zero, bits), bf16)


def _pack(b, lane, scale):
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
    adjusted = e(arith.AddiOp, e(arith.SubiOp, exponent, c(scale)), carry)
    magnitude = e(arith.OrIOp, e(arith.ShLIOp, e(arith.AddiOp, adjusted, c(7)), c(3)), mantissa)
    magnitude = e(arith.MinSIOp, magnitude, c(126))
    special = e(arith.CmpiOp, exponent, c(255), "eq")
    magnitude = e(arith.SelectOp, special, c(126), magnitude)
    invalid = e(arith.OrIOp, e(arith.CmpiOp, exponent, c(0), "eq"),
                e(arith.AndIOp, special, e(arith.CmpiOp, fraction, c(0), "ne")))
    underflow = e(arith.AndIOp, e(arith.CmpiOp, exponent, c(255), "ne"),
                  e(arith.CmpiOp, adjusted, c(-6), "slt"))
    code = e(arith.SelectOp, e(arith.OrIOp, invalid, underflow), c(0), e(arith.OrIOp, sign, magnitude))
    return e(arith.BitcastOp, e(arith.TruncIOp, code, i8), RESULTS["scaled_e4m3_rne"])


def emit(source, operation, *, scale_code=None):
    """Build the admitted lane body with no target instructions."""
    if not isinstance(source.type, TensorType) or source.type.element_type != bf16:
        raise InterfaceError("unary mapping requires a BF16 tensor input")
    shape = source.type.get_shape()
    if len(shape) != 2 or min(shape) <= 0 or not isinstance(source.type.encoding, builtin.NoneAttr):
        raise InterfaceError("unary mapping requires a static rank-two tile")
    if operation == "scaled_e4m3_rne":
        if type(scale_code) is not int or not 0 <= scale_code <= 255:
            raise InterfaceError("scaled E4M3 conversion requires an explicit E8M0 byte")
    elif operation != "clear_negative_bf16" or scale_code is not None:
        raise InterfaceError("invalid unary operation or scale parameter")
    element = RESULTS[operation]
    result = TensorType(element, shape)
    empty = tensor.EmptyOp([], result)
    block = Block(arg_types=[bf16, element])
    builder = Scalar(block)
    value = (_clear_negative(builder, block.args[0]) if scale_code is None
             else _pack(builder, block.args[0], min(scale_code, 254)))
    block.add_op(YieldOp(value))
    generic = GenericOp([source], [empty.tensor], Region(block),
                        [AffineMapAttr(AffineMap.identity(2))] * 2,
                        [IteratorTypeAttr.parallel()] * 2, [result])
    return empty, generic


def _body(argument, operation, scale):
    block = Block(arg_types=[argument.type])
    empty, op = emit(block.args[0], operation, scale_code=scale)
    block.add_ops((empty, op, func.ReturnOp(op.results[0])))
    return block


def match(block, operation):
    """Check the complete typed computation, allowing only provenance differences."""
    if (len(block.args) != 1 or not isinstance(block.last_op, func.ReturnOp)
            or len(block.last_op.operands) != 1):
        raise InterfaceError("expected a single-input single-result unary body")
    if len(tuple(block.walk())) > 80:
        raise InterfaceError("unary body exceeds the scalar proof budget")
    graph = Block(arg_types=block.arg_types)
    values = dict(zip(block.args, graph.args, strict=True))
    graph.add_ops(op.clone(values) for op in block.ops)
    for op in graph.walk():
        op.attributes = {key: attr for key, attr in op.attributes.items() if not key.startswith("prov.")}
    if operation == "scaled_e4m3_rne":
        candidates = [op.rhs.owner.value.value.data for op in graph.walk()
                      if isinstance(op, arith.SubiOp) and isinstance(op.rhs.owner, arith.ConstantOp)
                      and isinstance(op.rhs.owner.value, builtin.IntegerAttr)]
    else:
        candidates = [None]
    for scale in dict.fromkeys(candidates):
        if scale is not None and not 0 <= scale <= 254:
            continue
        expected = _body(block.args[0], operation, scale)
        if ir.same_typed_graph(expected, graph):
            return Unary(operation, block.args[0].type.get_shape(), scale)
    raise InterfaceError("unary body differs from its declared arithmetic")


def verified_values(module, designs):
    """Admit types from exact unary graphs declared by the selected designs."""
    from merlin.compiler.discovery.elementwise import regions
    from merlin.contracts.numerics.elementwise import UNARY

    selected = [design for design in designs if any(
        set(semantics["operations"]) & UNARY for semantics in design.numerics.get("elementwise", {}).values()
    )]
    if not selected:
        return frozenset()
    ops = tuple(ir.entry_function(module).body.block.ops)
    return frozenset(value for design in selected for row in regions(design, ops)
                     if row["parameters"]["elementwise"]["operation"] in UNARY
                     for index in row["ops"] for value in (*ops[index].operands, *ops[index].results))
