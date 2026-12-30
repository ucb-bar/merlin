"""Recognize exact non-product dispatches from isolated typed tensor bodies: BF16 lanes, byte sums and byte pools."""

from dataclasses import dataclass
from itertools import product
import struct

import numpy as np
from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import FloatAttr, IntegerAttr, NoneAttr, TensorType, bf16, f32, i8, i16
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Operation, Region
from xdsl.ir.affine import AffineMap

from merlin.compiler.interface import InterfaceError
from merlin.compiler.semantic.convolution import Window2D
from merlin.contracts.isa.issue import Data, NoCommand, issues, registers
from merlin.contracts.isa.operands import pooling_rows
from merlin.contracts.numerics.arithmetic import signed
from merlin.contracts.numerics.elementwise import (
    BINARY, EXACT, MAX_POOL, PREDICATES, SUM, UNARY, is_nan, reference_table, table_operation,
)
from merlin.contracts.numerics.readout import local_i8_readout, scale_bits


@dataclass(frozen=True)
class Sum:
    """Saturate the widened sum and optional offset to signed bytes, optionally applying ReLU."""

    operation: str
    offset: int
    shape: tuple[int, ...]
    relu: bool = False


@dataclass(frozen=True)
class Pool:
    """The maximum over windows of a signed byte tensor. The body is NCHW; the window describes it as NHWC."""

    operation: str
    window: Window2D

    @property
    def shape(self):
        batch, _, _, channels = self.window.input_shape
        return batch, channels, *self.window.output_spatial


@dataclass(frozen=True)
class Scalar:
    operation: str
    immediate_bits: int
    shape: tuple[int, int]
    rounding: str = "nearest_even"


def _require(condition, message):
    if not condition:
        raise InterfaceError(message)


def _metadata(op, properties=()):
    _require(set(op.properties) <= set(properties) and all(name.startswith("prov.") for name in op.attributes)
             and not op.successors, "elementwise body has unsupported semantics or control flow")


def _expressions(block, shape):
    tensor_ops, scalar_ops = set(), set()
    identity = AffineMap.identity(len(shape))

    def tensor_value(value, depth):
        _require(depth <= 3 and isinstance(value.type, TensorType) and value.type.get_shape() == shape
                 and isinstance(value.type.encoding, NoneAttr), "expected same-shape dense elementwise tensors")
        if value in block.args:
            return ("input", value.index)
        owner = value.owner
        _require(isinstance(owner, Operation) and owner.parent_block() is block and len(owner.results) == 1,
                 "elementwise operands must come from this tensor body")
        tensor_ops.add(owner)
        if isinstance(owner, tensor.SplatOp):
            _metadata(owner)
            _require(len(owner.operands) == 1 and isinstance(owner.input.owner, arith.ConstantOp)
                     and owner.input.owner.parent_block() is block,
                     "elementwise immediate must be one scalar literal")
            literal = owner.input.owner
            _metadata(literal, {"value"})
            _require(isinstance(literal.value, FloatAttr) and literal.value.type == value.type.element_type,
                     "elementwise literal and splat types disagree")
            tensor_ops.add(literal)
            return ("constant", literal.value.type, literal.value.value.data)

        _require(isinstance(owner, GenericOp) and len(owner.body.blocks) == 1 and len(owner.outputs) == 1,
                 "elementwise tensor operations must be single-result linalg.generic or splat")
        _metadata(owner, {"indexing_maps", "iterator_types", "operandSegmentSizes"})
        _require(len(owner.indexing_maps) == len(owner.operands)
                 and all(attr.data == identity for attr in owner.indexing_maps)
                 and tuple(attr.data.value for attr in owner.iterator_types) == ("parallel",) * len(shape),
                 "elementwise operation requires parallel identity indexing")
        output, = owner.outputs
        empty = output.owner
        _require(output.type == value.type and isinstance(empty, tensor.EmptyOp) and not empty.operands
                 and empty.parent_block() is block, "elementwise result must overwrite a fresh tensor")
        _metadata(empty)
        tensor_ops.add(empty)
        inner = owner.body.block
        _require(isinstance(inner.last_op, YieldOp) and len(inner.last_op.operands) == 1,
                 "elementwise operation needs a scalar result")
        _metadata(inner.last_op)
        _require(inner.last_op.operands[0].type == value.type.element_type
                 and len(inner.args) == len(owner.inputs) + 1,
                 "elementwise region argument or result types disagree")
        inputs = dict(zip(inner.args[:-1], owner.inputs, strict=True))

        def scalar_value(scalar, fuel):
            _require(fuel > 0, "elementwise scalar expression exceeds the supported depth")
            if scalar in inputs:
                _require(scalar.type == inputs[scalar].type.element_type, "elementwise input type mismatch")
                return tensor_value(inputs[scalar], depth + 1)
            op = scalar.owner
            _require(isinstance(op, Operation) and op.parent_block() is inner and len(op.results) == 1 and not op.regions,
                     "elementwise body cannot read an accumulator or external scalar")
            scalar_ops.add(op)
            if isinstance(op, (arith.ExtFOp, arith.TruncFOp)):
                _metadata(op)
                types = (bf16, f32) if isinstance(op, arith.ExtFOp) else (f32, bf16)
                _require((op.operands[0].type, scalar.type) == types, "elementwise casts must join BF16 and f32")
                tag = "extend" if types[0] == bf16 else "narrow"
                return (tag, scalar_value(op.operands[0], fuel - 1))
            _require(isinstance(op, (arith.AddfOp, arith.MulfOp)), "elementwise region needs exactly one add or multiply")
            _metadata(op, {"fastmath"})
            _require(not (op.fastmath and op.fastmath.data)
                     and all(operand.type == scalar.type for operand in op.operands),
                     "elementwise arithmetic must use one exact type without fastmath")
            operation = "add" if isinstance(op, arith.AddfOp) else "multiply"
            return (operation, scalar.type, *(scalar_value(operand, fuel - 1) for operand in op.operands))

        expression = scalar_value(inner.last_op.operands[0], 4)
        _require(all(op in scalar_ops for op in tuple(inner.ops)[:-1]), "elementwise region contains unused computations")
        return expression

    end = block.last_op
    _require(isinstance(end, func.ReturnOp) and len(end.arguments) == 1, "elementwise body must return one tensor")
    _metadata(end)
    expression = tensor_value(end.arguments[0], 0)
    _require(tensor_ops == set(tuple(block.ops)[:-1]), "elementwise body contains unused or unsupported operations")
    return expression


def scalar(block):
    """Recognize BF16 add/multiply with a tensor or an exactly representable scalar."""
    _require(len(block.args) in (1, 2), "elementwise dispatch takes one or two input tensors")
    typ = block.args[0].type
    _require(isinstance(typ, TensorType) and typ.element_type == bf16 and isinstance(typ.encoding, NoneAttr)
             and len(typ.get_shape()) == 2 and min(typ.get_shape()) > 0,
             "elementwise dispatch requires nonempty dense rank-two BF16 tensors")
    rows, columns = typ.get_shape()
    shape = (rows, columns)
    _require(block.last_op is not None and tuple(block.last_op.operand_types) == (typ,),
             "elementwise dispatch must preserve its input shape and type")
    expression = _expressions(block, shape)
    widened = expression[0] == "narrow"
    if widened:
        expression = expression[1]
    _require(len(expression) == 4 and expression[0] in ("add", "multiply"),
             "elementwise result must be one BF16 scalar add or multiply")
    operation, result_type, lhs, rhs = expression
    if lhs[0] == "constant":
        lhs, rhs = rhs, lhs
    if not widened and (lhs, rhs) == (("input", 0), ("input", len(block.args) - 1)):
        _require(all(arg.type == typ for arg in block.args), "binary lanes require matching BF16 tensors")
        return Binary(operation, shape, "nearest_even")
    expected_lhs = ("extend", ("input", 0)) if widened else ("input", 0)
    _require(len(block.args) == 1 and lhs == expected_lhs and rhs[:2] == ("constant", result_type)
             and result_type == (f32 if widened else bf16), "elementwise scalar or precision does not match the result")
    bits = int.from_bytes(struct.pack(">f", rhs[2]), "big")
    _require(bits & 0x7f800000 != 0x7f800000 and bits & 0xffff == 0,
             "elementwise immediate must be exactly representable as finite BF16")
    # With a BF16 immediate of magnitude >= 1, the f32 product is exact
    # through the BF16 subnormal boundary. f32 overflow also overflows BF16.
    # Other widened expressions need an independent proof against double rounding.
    _require(not widened or operation == "multiply" and (abs(rhs[2]) >= 1 or rhs[2] == 0),
             "widened elementwise arithmetic can double round before the BF16 boundary")
    return Scalar(operation, bits >> 16, shape)


def saturating_sum(block):
    """Recognize a sum by its value on every pair of signed bytes, however the body spells it."""
    from merlin.verification.reference import ReferenceError, evaluate_lanes

    typ = block.args[0].type
    _require(all(value.type == typ for value in (*block.args, *block.last_op.operands)) and isinstance(typ, TensorType)
             and typ.element_type == i8 and isinstance(typ.encoding, NoneAttr) and len(block.last_op.operands) == 1,
             "a saturating sum takes and returns signed byte tensors of one shape")
    lhs, rhs = (lanes.ravel() for lanes in np.meshgrid(*[np.arange(-128, 128, dtype=np.int8)] * 2))
    try:
        found, = evaluate_lanes(block, (lhs, rhs))
    except ReferenceError as error:
        raise InterfaceError(f"not a pointwise body: {error}") from None
    exact = lhs.astype(np.int64) + rhs
    # An unsaturated lane determines the offset. Check all 65,536 pairs, including
    # negative sums that distinguish the two readouts and positive saturation.
    for lower in (-128, 0):
        interior = np.flatnonzero((found > lower) & (found < 127))
        if interior.size:
            i = interior[0]
            offset = int(found[i] - exact[i])
            if np.array_equal(found, np.clip(exact + offset, lower, 127)):
                return Sum(SUM, offset, typ.get_shape(), relu=lower == 0)
    raise InterfaceError("the body is not a saturating sum")


def maximum_pool(block):
    from merlin.compiler.discovery.convolution_window import max_pool

    found = max_pool(block.last_op.operands[0].owner, -128) if len(block.last_op.operands) == 1 else None
    if found is None or found[0] is not block.args[0] or block.args[0].type.element_type != i8:
        return None
    return Pool(MAX_POOL, found[1])


@dataclass(frozen=True)
class Binary:
    operation: str
    shape: tuple[int, int]
    rounding: str
    nan: int | None = None
    immediate_bits: int | None = None
    immediate_index: int | None = None


def lane_graph(block, *, budget=80):
    """Compare exact lane bodies independently of source provenance and of integer scalars written twice."""
    if len(tuple(block.walk())) > budget:
        raise InterfaceError("lane body exceeds the scalar proof budget")
    graph = Block(arg_types=block.arg_types)
    values = dict(zip(block.args, graph.args, strict=True))
    graph.add_ops(op.clone(values) for op in block.ops)
    for op in graph.walk():
        op.attributes = {key: attr for key, attr in op.attributes.items() if not key.startswith("prov.")}
    return share_scalars(graph)


def share_scalars(block):
    """Keep one of each equal integer scalar of a block, as the cleanup of a lowered program does. A built body may hold two."""
    from xdsl.transforms.common_subexpression_elimination import CSEDriver, KnownOps

    from merlin.compiler.global_opt.transforms.structural_rewrites import eligible_scalar_operation

    class Shared(CSEDriver):
        def _simplify_operation(self, op):
            if eligible_scalar_operation(op):
                super()._simplify_operation(op)

        def _simplify_region(self, region):  # A body never comes to read a scalar from outside.
            outer, self._known_ops = self._known_ops, KnownOps()
            super()._simplify_region(region)
            self._known_ops = outer

    Shared().simplify(block)
    return block


def same_lanes(built, graph):
    """Whether a body built here is the :func:`lane_graph` of a program."""
    from merlin.compiler.frontend import ir

    return ir.same_typed_graph(share_scalars(built), graph)


def nan_words(graph):
    """Return the BF16 NaN words that a lane body names."""
    words = [op.value.value.data & 0xffff for op in graph.walk()
             if isinstance(op, arith.ConstantOp) and isinstance(op.value, IntegerAttr)]
    return list(dict.fromkeys(filter(is_nan, words)))


def emit_binary(semantics, lhs, rhs):
    """Build the lane equation of one design row with a tile, row, or raw BF16 literal."""
    from xdsl.dialects.builtin import AffineMapAttr, StringAttr, i32
    from xdsl.dialects.linalg.attrs import IteratorTypeAttr

    from merlin.compiler.lower.quant.anchored import Scalar as Builder

    operation, = semantics["operations"]
    _require(all(0 <= v <= 65535 for v in (lhs, rhs) if type(v) is int), "invalid BF16 literal")
    inputs = [v for v in (lhs, rhs) if type(v) is not int]
    _require(operation in EXACT or "nan" in semantics, f"{operation}: the design names no NaN word")
    _require(operation in BINARY and inputs and all(isinstance(v.type, TensorType)
             and v.type.element_type == bf16 and isinstance(v.type.encoding, NoneAttr) for v in inputs),
             "binary mapping requires dense BF16 inputs")
    typ = inputs[0].type
    shape = typ.get_shape()
    _require(len(shape) == 2 and min(shape) > 0 and (inputs[-1].type == typ or
             operation == "add" and inputs[-1].type.get_shape() == shape[1:]),
             "expected a tile and a matching tile or row")
    identity = AffineMapAttr(AffineMap.identity(2))
    maps = [identity if v.type == typ else AffineMapAttr(AffineMap.from_callable(lambda i, j: (j,)))
            for v in inputs]
    empty = tensor.EmptyOp([], typ)
    block = Block(arg_types=[bf16] * (len(inputs) + 1))
    b = Builder(block)
    e = b.emit
    args = iter(block.args)
    x, y = [e(arith.BitcastOp, b.constant(v, i16), bf16) if type(v) is int else next(args)
            for v in (lhs, rhs)]
    if operation in EXACT:
        def key(value):
            bits = e(arith.BitcastOp, value, i16)
            sign = e(arith.ShRSIOp, bits, b.constant(15, i16))
            return e(arith.XOrIOp, bits, e(arith.AndIOp, sign, b.constant(0x7fff, i16)))

        order = "sgt" if operation == "maximum" else "slt"
        result = e(arith.SelectOp, e(arith.CmpiOp, key(x), key(y), order), x, y)
    else:
        op = {"add": arith.AddfOp, "subtract": arith.SubfOp, "multiply": arith.MulfOp}[operation]
        total = e(op, e(arith.ExtFOp, x, f32), e(arith.ExtFOp, y, f32))
        nan = e(arith.CmpfOp, total, total, "uno")
        if semantics["rounding"] == "nearest_even":
            result = e(arith.SelectOp, nan, e(arith.BitcastOp, b.constant(semantics["nan"], i16), bf16),
                       e(arith.TruncFOp, total, bf16))
        else:
            high = e(arith.ShRUIOp, e(arith.BitcastOp, total, i32), b.constant(16))
            bits = e(arith.SelectOp, nan, b.constant(semantics["nan"]), high)
            result = e(arith.BitcastOp, e(arith.TruncIOp, bits, i16), bf16)
    block.add_op(YieldOp(result))
    doc = None if operation == "add" and len(inputs) == 2 and lhs is not rhs else StringAttr(operation)
    return empty, GenericOp(inputs, [empty.tensor], Region(block), [*maps, identity],
                            [IteratorTypeAttr.parallel()] * 2, [typ], doc=doc)


def _binary(block, operation):
    body = block.last_op.prev_op
    _require(isinstance(body, GenericOp) and len(block.args) in (1, 2), "expected binary lane operands")
    graph = lane_graph(block)
    bits = None
    if len(body.inputs) == 1:
        literal = body.body.block.first_op
        _require(isinstance(literal, arith.ConstantOp) and isinstance(literal.value, IntegerAttr)
                 and literal.value.type == i16 and len(block.args) == 1, "missing BF16 literal")
        bits = literal.value.value.data & 0xffff
    rounding = ("exact" if operation in EXACT else
                "nearest_even" if any(isinstance(op, arith.TruncFOp) for op in graph.walk()) else "truncate")
    nans = [None] if operation in EXACT else nan_words(graph)
    for nan, index in product(nans, (0, 1) if bits is not None else (None,)):
        expected = Block(arg_types=block.arg_types)
        args = list(expected.args)
        if index is not None:
            args.insert(index, bits)
        elif len(args) == 1:
            args *= 2
        empty, op = emit_binary({"operations": [operation], "rounding": rounding, "nan": nan}, *args)
        expected.add_ops([empty, op, func.ReturnOp(*op.results)])
        if same_lanes(expected, graph):
            return Binary(operation, block.args[0].type.get_shape(), rounding, nan, bits, index)
    raise InterfaceError("lane body differs from its declared arithmetic")


def complete(design, name, result):
    """Plain BF16 arithmetic leaves its NaN word open, so placement binds it to its mapping."""
    nan = design.numerics["elementwise"][design.software["elementwise_mappings"][name]["semantics"]].get("nan")
    if isinstance(result, Binary) and result.nan is None and result.operation in PREDICATES:
        return Binary(result.operation, result.shape, result.rounding, nan)
    if nan is None or not isinstance(result, Scalar):
        return result
    return Binary(result.operation, result.shape, result.rounding, nan, result.immediate_bits, 1)


def mapping(design, name, result):
    """Bind the observed computation to a declaration, never to source labels."""
    declared = design.software.get("elementwise_mappings", {}).get(name)
    _require(declared is not None, "elementwise dispatch requires a declared elementwise mapping")
    arithmetic = design.numerics["elementwise"][declared["semantics"]]
    if result.operation in (SUM, MAX_POOL):
        _require(result.operation in arithmetic["operations"]
                 and design.numerics["formats"][arithmetic["format"]] == signed(8),
                 f"the mapping computes no {result.operation} of bytes")
        if result.operation == SUM and result.relu:
            try:
                local_i8_readout(design, declared["storage"], relu=True)
            except ValueError as error:
                raise InterfaceError(str(error)) from None
        if result.operation == MAX_POOL:
            _pools(design, declared["storage"], arithmetic["format"], result.window)
        return declared
    _require("columns" in declared, "the mapping computes no BF16 lanes")
    digest = arithmetic.get("sha256")
    if arithmetic["rounding"] == "function":
        from merlin.compiler.interface.functions import function_sha256

        digest = function_sha256(design, arithmetic)
    rows, columns = result.shape
    _require(columns == declared["columns"] and rows <= declared["max_rows"]
             and result.operation in arithmetic["operations"]
             and result.rounding == arithmetic["rounding"]
             and getattr(result, "sha256", None) == digest
             and getattr(result, "nan", None) == arithmetic.get("nan")
             and getattr(result, "reduction", None) == arithmetic.get("reduction"),
             "elementwise body exceeds the mapping's shape or numerical limits")
    if isinstance(result, Binary):
        _require(set(declared["instruction"]) == {"id"} and (result.operation in EXACT or result.nan is not None),
                 "binary lanes require a direct mapping with explicit arithmetic")
    if set(declared["instruction"]) == {"id"}:
        _require(rows == declared["max_rows"], "direct mapping requires the complete declared tile")
    return declared


def _pools(design, storage, format, window):
    """Some command stores one output pixel of ``window``, into a line as long as the output's."""
    (size, *sizes), (stride, *strides) = window.kernel, window.stride
    _require(sizes == [size] and strides == [stride], "a store pools square windows only")
    most, instructions = pooling_rows(design.isa, storage), design.isa["instructions"]
    _require(size * size <= most, f"the unit cannot store this pool: a store pools at most {most} rows")
    pool = scale_bits(1.0), 0, size, stride, size, size, 1, 1, window.output_spatial[1], None
    try:
        for way in issues(instructions, "pool", [Data(storage, 0, 1, 1), *pool], Data("host", 0, None, 1, stride=0, format=format)):
            for command in (*way.settings, *way.commands):
                registers(instructions, command)
    except NoCommand as error:
        raise InterfaceError(f"the unit cannot store this pool: {error}") from None


def recognize(block, operations=None):
    """Recognize strict numerical semantics from the isolated computation."""
    body = block.last_op.prev_op if isinstance(block.last_op, func.ReturnOp) else None
    if isinstance(body, GenericOp) and body.doc is not None and body.doc.data in BINARY:
        operation = body.doc.data
        _require(operations is None or operation in operations, "binary operation differs from mapping")
        return _binary(block, operation)
    if operations is None:
        operations = (*PREDICATES, *sorted(UNARY), SUM, MAX_POOL)
        # Without a selected mapping the body suggests a name. Match still checks the full graph.
        if isinstance(body, GenericOp) and body.doc is not None and table_operation(body.doc.data):
            operations = (body.doc.data,)
    if SUM in operations and len(block.args) == 2 and block.args[1].type.element_type == i8:
        return saturating_sum(block)
    if MAX_POOL in operations and (pool := maximum_pool(block)) is not None:
        return pool
    rejection = None
    if set(operations) & PREDICATES.keys():
        try:
            result = scalar(block)
            if result.operation in operations:
                return result
        except InterfaceError as error:
            rejection = error
    if len(block.args) == 2 and "add" in operations and block.args[1].type.element_type == bf16:
        return _binary(block, "add")
    if set(operations) - PREDICATES.keys():
        from merlin.compiler.interface.unary import match

        for operation in operations:
            if operation not in PREDICATES:
                try:
                    return match(block, operation)
                except InterfaceError:
                    pass
    if rejection is not None:
        raise rejection
    raise InterfaceError("elementwise body does not match the selected numerical semantics")


def _probe(design, name, shape, arguments, body):
    """A placed program whose only dispatch computes ``body`` on tensors of one type."""
    outer, inner = (", ".join(f"%{prefix}{arg}: {shape}" for arg in arguments) for prefix in ("in_", ""))
    types = ", ".join([shape] * len(arguments))
    return _placed(design, name, f"""
        func.func @forward({outer}) -> {shape} {{
          %result = func.call @region({", ".join(f"%in_{arg}" for arg in arguments)}) : ({types}) -> {shape}
          return %result : {shape}
        }}""", f"({inner}) -> {shape}", body)


def _placed(design, name, forward, signature, body):
    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined

    module = ir.parse(f"""
      module attributes {{merlin.units = {{{design.name} = "{design.sha256}"}}}} {{
        {forward}
        func.func private @region{signature} attributes {{merlin.placement = {{
            kind = "elementwise", unit = "{design.name}", mapping = "{name}", sites = [],
            resident = array<i64>, resident_results = array<i64>}}}} {{ {body} }}
      }}
    """)
    outlined.verify(module, [design])
    return ir.print_generic(module)


def sum_witness(design, name, shape, offset, *, relu=False):
    """Draw one saturating sum over tensors of ``shape``."""
    typ = f"tensor<{'x'.join(map(str, shape))}xi8>"
    dims = ", ".join(f"d{axis}" for axis in range(len(shape)))
    identity = f"affine_map<({dims}) -> ({dims})>"
    return _probe(design, name, typ, ("a", "b"), f"""
      %empty = tensor.empty() : {typ}
      %result = linalg.generic {{indexing_maps = [{identity}, {identity}, {identity}],
          iterator_types = [{", ".join(['"parallel"'] * len(shape))}]}} ins(%a, %b : {typ}, {typ})
          outs(%empty : {typ}) {{
        ^bb0(%x: i8, %y: i8, %unused: i8):
          %wide_x = arith.extsi %x : i8 to i32
          %wide_y = arith.extsi %y : i8 to i32
          %offset = arith.constant {offset} : i32
          %low = arith.constant {0 if relu else -128} : i32
          %high = arith.constant 127 : i32
          %sum = arith.addi %wide_x, %wide_y : i32
          %moved = arith.addi %sum, %offset : i32
          %above = arith.maxsi %moved, %low : i32
          %clamped = arith.minsi %above, %high : i32
          %value = arith.trunci %clamped : i32 to i8
          linalg.yield %value : i8
      }} -> {typ}
      return %result : {typ}
    """)


def pool_witness(design, name, window):
    """Draw one maximum pool with the geometry of ``window``, between NHWC tensors as a convolution leaves them."""
    batch, height, width, channels = window.input_shape
    (size, _), (stride, _), (top, left, bottom, right) = window.kernel, window.stride, window.padding
    source, padded, result = (f"tensor<{batch}x{channels}x{h}x{w}xi8>" for h, w in (
        (height, width), (height + top + bottom, width + left + right), window.output_spatial))
    outer, last = (f"tensor<{batch}x{h}x{w}x{channels}xi8>" for h, w in ((height, width), window.output_spatial))
    return _placed(design, name, f"""
        func.func @forward(%x: {outer}) -> {last} {{
          %e0 = tensor.empty() : {source}
          %e1 = tensor.empty() : {last}
          %in = linalg.transpose ins(%x : {outer}) outs(%e0 : {source}) permutation = [0, 3, 1, 2]
          %out = func.call @region(%in) : ({source}) -> {result}
          %result = linalg.transpose ins(%out : {result}) outs(%e1 : {last}) permutation = [0, 2, 3, 1]
          return %result : {last}
        }}""", f"(%x: {source}) -> {result}", f"""
      %low = arith.constant -128 : i8
      %around = tensor.splat %low : {padded}
      %start = tensor.splat %low : {result}
      %kernel = tensor.empty() : tensor<{size}x{size}xi8>
      %pad = tensor.insert_slice %x into %around[0, 0, {top}, {left}] [{batch}, {channels}, {height}, {width}]
          [1, 1, 1, 1] : {source} into {padded}
      %result = linalg.generic {{indexing_maps = [
          affine_map<(n, c, y, x, i, j) -> (n, c, y * {stride} + i, x * {stride} + j)>,
          affine_map<(n, c, y, x, i, j) -> (i, j)>, affine_map<(n, c, y, x, i, j) -> (n, c, y, x)>],
          iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction"]}}
          ins(%pad, %kernel : {padded}, tensor<{size}x{size}xi8>) outs(%start : {result}) {{
        ^bb0(%value: i8, %unused: i8, %best: i8):
          %max = arith.maxsi %value, %best : i8
          linalg.yield %max : i8
      }} -> {result}
      return %result : {result}
    """)


def witness(design, name, operation, rows):
    """Draw a target-neutral BF16 probe at one declared shape and operation."""
    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined

    declared = design.software.get("elementwise_mappings", {}).get(name)
    _require(declared is not None and operation in design.numerics["elementwise"][declared["semantics"]]["operations"],
             "unknown elementwise probe mapping or operation")
    arithmetic = design.numerics["elementwise"][declared["semantics"]]
    if operation not in PREDICATES or "nan" in arithmetic:
        from xdsl.dialects import builtin

        from merlin.compiler.interface.functions import emit_function
        from merlin.compiler.interface.unary import SOURCES, emit

        columns, function = declared["columns"], arithmetic["rounding"] == "function"
        # The widths of the ports of a lane function. A signed lane is one cell, and a tile is filled from two of them.
        lane, *cell = ([bits for _, bits, _ in design.numerics["functions"][arithmetic["function"]]["arguments"]]
                       if function else [16])
        signed = TensorType(builtin.i32, (1, 1))
        typ = signed if lane == 32 else TensorType(SOURCES.get(operation, bf16), (rows, columns))
        inputs = [typ]
        if operation in BINARY and operation != "multiply":
            inputs.append(TensorType(bf16, (columns,)) if operation == "add" else typ)
        elif cell == [32]:
            inputs.append(signed)
        block = Block(arg_types=inputs)
        if operation in BINARY:
            ops = emit_binary(arithmetic, block.args[0], *(block.args[1:] or [0x3f90]))
        elif function:
            ops = emit_function(design, declared["semantics"], *block.args, *[127] * (cell == [8]),
                                shape=(rows, columns) if lane == 32 else None)
        else:
            table = reference_table(arithmetic) if arithmetic["rounding"] == "table" else None
            ops = emit(block.args[0], operation, table=table, nan=arithmetic.get("nan"))
        result = ops[-1].results[0]
        block.add_ops([*ops, func.ReturnOp(result)])
        module = builtin.ModuleOp([], {outlined.UNITS: builtin.DictionaryAttr({
            design.name: builtin.StringAttr(design.sha256),
        })})
        entry = func.FuncOp("forward", (block.arg_types, [result.type]))
        module.body.block.add_op(entry)
        call = outlined.insert_boundary(module, list(entry.args), Region(block), design.name, name, "elementwise")
        entry.body.block.add_ops((call, func.ReturnOp(*call.results)))
        outlined.verify(module, [design])
        return ir.print_generic(module)
    return _scalar_witness(design, name, operation, rows, declared)


def _scalar_witness(design, name, operation, rows, declared):
    shape = f"tensor<{rows}x{declared['columns']}xbf16>"
    alu = PREDICATES[operation]
    return _probe(design, name, shape, ("x",), f"""
      %scalar = arith.constant 1.125 : bf16
      %splat = tensor.splat %scalar : {shape}
      %empty = tensor.empty() : {shape}
      %result = linalg.generic {{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
          affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
          iterator_types = ["parallel", "parallel"]}} ins(%x, %splat : {shape}, {shape})
          outs(%empty : {shape}) {{
        ^bb0(%lane: bf16, %immediate: bf16, %unused: bf16):
          %value = {alu} %lane, %immediate : bf16
          linalg.yield %value : bf16
      }} -> {shape}
      return %result : {shape}
    """)
