"""Exact unary lane contracts carried as standard parallel Linalg."""

from dataclasses import dataclass
from functools import reduce

from xdsl.dialects import arith, builtin, func, tensor
from xdsl.dialects.builtin import (
    AffineMapAttr,
    Float8E4M3FNType,
    TensorType,
    bf16,
    f32,
    i16,
    i32,
)
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from merlin.common.digest import sha256_bytes
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.lower.quant.anchored import Scalar
from merlin.contracts.numerics.declarations import BF16_LUT
from merlin.contracts.numerics.elementwise import (
    EXACT,
    NODES,
    PREDICATES,
    ROWS,
    UNARY,
    table_operation,
)

SOURCES = {"transpose_e4m3": Float8E4M3FNType()}  # every other operation reads BF16


@dataclass(frozen=True)
class Unary:
    operation: str
    shape: tuple[int, ...]
    rounding: str = "nearest_even"
    nan: int | None = None


@dataclass(frozen=True)
class TableUnary:
    operation: str
    shape: tuple[int, ...]
    sha256: str
    rounding: str = "table"


def _row(source, operation, nan):
    _, width = source.type.get_shape()
    if width & (width - 1):
        raise InterfaceError("expected a power-of-two row width")
    empty = tensor.EmptyOp([], source.type)
    block = Block(arg_types=[bf16] * (width + 1))
    b = Scalar(block)
    e = b.emit
    if operation == "row_sum_f32_tree_broadcast":
        level = [e(arith.ExtFOp, x, f32) for x in block.args[:-1]]
        while len(level) > 1:
            level = [e(arith.AddfOp, x, y) for x, y in zip(level[::2], level[1::2], strict=True)]
        total, = level
        invalid = e(arith.CmpfOp, total, total, "uno")
        value = e(arith.SelectOp, invalid, e(arith.BitcastOp, b.constant(nan, i16), bf16),
                  e(arith.TruncFOp, total, bf16))
    else:
        shift, mask = b.constant(15, i16), b.constant(0x7fff, i16)

        def ordered(bits):
            # Flip the low 15 bits of negatives. This is its own inverse.
            sign = e(arith.ShRSIOp, bits, shift)
            return e(arith.XOrIOp, bits, e(arith.AndIOp, sign, mask))

        keys = [ordered(e(arith.BitcastOp, x, i16)) for x in block.args[:-1]]
        peak = reduce(lambda x, y: e(arith.MaxSIOp, x, y), keys)
        value = e(arith.BitcastOp, ordered(peak), bf16)
    block.add_op(YieldOp(value))
    maps = [AffineMapAttr(AffineMap.from_callable(lambda i, j: (i, k))) for k in range(width)]
    return empty, GenericOp([source] * width, [empty.tensor], Region(block),
                            [*maps, AffineMapAttr(AffineMap.identity(2))],
                            [IteratorTypeAttr.parallel()] * 2, [source.type])


def _transpose(source):
    """Element (j, i) of the result is element (i, j) of the source. Every code keeps its byte."""
    element = source.type.element_type
    result = TensorType(element, source.type.get_shape()[::-1])
    empty = tensor.EmptyOp([], result)
    block = Block(arg_types=[element, element])
    block.add_op(YieldOp(block.args[0]))
    maps = [AffineMapAttr(AffineMap.from_callable(lambda i, j: (j, i))), AffineMapAttr(AffineMap.identity(2))]
    return empty, GenericOp([source], [empty.tensor], Region(block), maps,
                            [IteratorTypeAttr.parallel()] * 2, [result])


def emit(source, operation, *, table=None, nan=None):
    """Build the admitted lane body with no target instructions."""
    if not isinstance(source.type, TensorType) or source.type.element_type != SOURCES.get(operation, bf16):
        raise InterfaceError("a unary lane reads a BF16 tensor, and a transpose reads E4M3 codes")
    shape = source.type.get_shape()
    if len(shape) != 2 or min(shape) <= 0 or not isinstance(source.type.encoding, builtin.NoneAttr):
        raise InterfaceError("unary mapping requires a static rank-two tile")
    if operation in UNARY:
        if table is not None or nan is not None and operation not in ROWS:
            raise InterfaceError("unexpected unary table or parameter")
        return _transpose(source) if operation == "transpose_e4m3" else _row(source, operation, nan)
    if not table_operation(operation) or not isinstance(table, bytes) or len(table) != BF16_LUT.table_bytes:
        raise InterfaceError("named unary operation needs all BF16 reference words")
    block = Block(arg_types=[bf16, bf16])
    e = Scalar(block).emit
    words = builtin.DenseIntOrFPElementsAttr(TensorType(i16, [BF16_LUT.entries]), builtin.BytesAttr(table))
    data = e(arith.ConstantOp, words)
    bits = e(arith.ExtUIOp, e(arith.BitcastOp, block.args[0], i16), i32)
    index = e(arith.IndexCastOp, bits, builtin.IndexType())
    block.add_op(YieldOp(e(arith.BitcastOp, e(tensor.ExtractOp, data, [index], i16), bf16)))
    empty = tensor.EmptyOp([], source.type)
    return empty, GenericOp([source], [empty.tensor], Region(block),
                            [AffineMapAttr(AffineMap.identity(2))] * 2,
                            [IteratorTypeAttr.parallel()] * 2, [source.type], doc=builtin.StringAttr(operation))


def _body(types, operation, table=None, nan=None):
    block = Block(arg_types=types)
    empty, op = emit(block.args[0], operation, table=table, nan=nan)
    block.add_ops((empty, op, func.ReturnOp(op.results[0])))
    return block


def match(block, operation):
    """Check the complete typed computation, allowing only provenance differences."""
    if (len(block.args) not in ((1, 2) if table_operation(operation) else (1,))
            or not isinstance(block.last_op, func.ReturnOp) or len(block.last_op.operands) != 1):
        raise InterfaceError("expected a single-input single-result unary body")
    from merlin.compiler.interface.elementwise import lane_graph, nan_words, same_lanes
    from merlin.compiler.interface.functions import match_function

    typ = block.args[0].type
    # A row body holds at most five operations for each lane it reads. An operation that the design names may hold a record,
    # whose body has at most three for each node.
    graph = lane_graph(block, budget=80 + (5 * (typ.get_shape() or (1,))[-1] if operation in ROWS and isinstance(typ, TensorType)
                                           else 3 * NODES if table_operation(operation) else 0))
    if table_operation(operation):
        tables = [op.value.data.data for op in graph.walk() if isinstance(op, arith.ConstantOp)
                  and isinstance(op.value, builtin.DenseIntOrFPElementsAttr) and op.value.type.get_shape() == (BF16_LUT.entries,)]
        if not tables:
            return match_function(block, graph, operation)
        if len(tables) == len(block.args) == 1 and same_lanes(_body(block.arg_types, operation, tables[0]), graph):
            return TableUnary(operation, typ.get_shape(), sha256_bytes(tables[0]))
        raise InterfaceError("body differs from the named unary operation")
    for nan in nan_words(graph) if operation == "row_sum_f32_tree_broadcast" else [None]:
        if same_lanes(_body(block.arg_types, operation, nan=nan), graph):
            return Unary(operation, typ.get_shape(), "exact" if operation in EXACT else "nearest_even", nan)
    raise InterfaceError("unary body differs from its declared arithmetic")


def verified_values(module, designs):
    """Admit types from exact unary graphs declared by the selected designs."""
    from merlin.compiler.discovery.elementwise import regions

    selected = [design for design in designs if any(
        semantics["rounding"] in ("table", "function") or set(semantics["operations"]) & UNARY
        for semantics in design.numerics.get("elementwise", {}).values()
    )]
    if not selected:
        return frozenset()
    ops = tuple(ir.entry_function(module).body.block.ops)
    return frozenset(value for design in selected for row in regions(design, ops)
                     if row["parameters"]["elementwise"]["operation"] not in PREDICATES
                     for index in row["ops"] for op in ops[index].walk()
                     for value in (*op.operands, *op.results))
