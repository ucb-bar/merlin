"""Recognize non-product dispatches from isolated typed tensor bodies.

A plain operation on each element goes by its name and format (:func:`pointwise`). A body that spells out its rounding, a byte sum
and a byte pool go by their whole computation.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from xdsl.dialects import arith, func, math, tensor
from xdsl.dialects.builtin import FloatAttr, IntegerAttr, NoneAttr, TensorType, bf16, f32, i8, i16
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Operation, Region
from xdsl.ir.affine import AffineExpr, AffineMap

from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.tiles import _element
from merlin.compiler.semantic.convolution import Window2D
from merlin.contracts.isa.issue import Data, NoCommand, issues, registers
from merlin.contracts.isa.operands import pooling_rows
from merlin.contracts.numerics.arithmetic import signed
from merlin.contracts.numerics.elementwise import (
    BINARY, EXACT, MAX_POOL, PREDICATES, SUM, UNARY, direct, is_nan, reference_table, table_operation,
)
from merlin.contracts.numerics.readout import scale_bits


@dataclass(frozen=True)
class Sum:
    """clamp(a + b + offset) of two signed byte tensors."""

    operation: str
    offset: int
    shape: tuple[int, ...]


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
class Pointwise:
    """An operation on each element of tensors of one format and any shape. A tensor may be broadcast to the shape of the result.

    ``operands`` has the argument that each operand reads, or None for the number whose bits are ``immediate_bits``.
    """

    operation: str
    element: str
    shape: tuple[int, ...]
    operands: tuple[int | None, ...]
    immediate_bits: int | None = None
    # A named computation carries no explicit rounding. The chosen mapping supplies it.
    rounding = None

    @property
    def immediate_index(self) -> int | None:
        """Position of the scalar operand, as in the binary dispatch interface."""
        return self.operands.index(None) if None in self.operands else None


def _require(condition, message):
    if not condition:
        raise InterfaceError(message)


#: How a program writes an operation that a design declares by name, on its operands x and y. Any other name is the one of an
#: operation in the math dialect.
WRITTEN = {
    "relu": ("arith.maximumf", "x", 0.0),
    "square": ("arith.mulf", "x", "x"),
    "reciprocal": ("arith.divf", 1.0, "x"),
    "add": ("arith.addf", "x", "y"),
    "subtract": ("arith.subf", "x", "y"),
    "multiply": ("arith.mulf", "x", "y"),
    "maximum": ("arith.maximumf", "x", "y"),
    "minimum": ("arith.minimumf", "x", "y"),
} | {op.name.removeprefix("math."): (op.name, "x") for op in math.Math.operations
     if len(op.get_irdl_definition().operands) == 1}
COMMUTATIVE = {"arith.addf", "arith.mulf", "arith.maximumf", "arith.minimumf"}
LESS, GREATER = {"olt", "ole", "ult", "ule"}, {"ogt", "oge", "ugt", "uge"}


def _broadcast(indexing, shape):
    """Whether a loop reads an operand of ``shape`` as NumPy broadcasts it: along the last axes of the loop, in order."""
    first = indexing.num_dims - len(shape)
    return first >= 0 and all(
        index == AffineExpr.dimension(first + axis) or size == 1 and index == AffineExpr.constant(0)
        for axis, (index, size) in enumerate(zip(indexing.results, shape, strict=True)))


def _computed(block, element):
    """The one operation that a body applies to each element, with its operands: arguments of the body and numbers.

    A detour through FP32 leaves the operation the same. A choice between two compared numbers is their maximum or minimum.
    """
    def trace(value):
        """Follow a value through loops and casts to an argument, a number, or the operation that computes it."""
        op = value.owner
        if op is block:
            return value
        if isinstance(op, Block):
            loop = op.parent_op()
            _require(value.index < len(loop.inputs), "a loop over elements does not read its output")
            return trace(loop.inputs[value.index])
        if isinstance(op, arith.ConstantOp) and isinstance(op.value, FloatAttr):
            return op.value.value.data
        if isinstance(op, tensor.SplatOp):
            return trace(op.input)
        if isinstance(op, GenericOp):
            _require(len(op.outputs) == 1 and all(kind.data.value == "parallel" for kind in op.iterator_types)
                     and op.indexing_maps.data[-1].data == AffineMap.identity(len(op.iterator_types))
                     and all(_broadcast(indexing.data, operand.type.get_shape())
                             for indexing, operand in zip(op.indexing_maps, op.inputs)),
                     "expected a loop over the elements of its result")
            return trace(op.body.block.last_op.operands[0])
        if isinstance(op, (arith.ExtFOp, arith.TruncFOp)):
            _require({op.operands[0].type, value.type} == {element, f32}, "expected a detour through FP32")
            return trace(op.operands[0])
        return op

    op = trace(block.last_op.operands[0])
    _require(isinstance(op, Operation) and op.parent is not block and not op.regions, "expected an operation on numbers")
    name, found = op.name, [trace(operand) for operand in op.operands]
    if isinstance(op, arith.SelectOp) and isinstance(test := found[0], arith.CmpfOp):
        predicate = arith.CMPF_COMPARISON_OPERATIONS[test.predicate.value.data]
        chosen, found = found[1:], [trace(operand) for operand in test.operands]
        _require(predicate in LESS | GREATER and chosen in (found, found[::-1]), "expected the choice of a compared number")
        name = "arith.minimumf" if (chosen == found) == (predicate in LESS) else "arith.maximumf"
    _require(not any(isinstance(operand, Operation) for operand in found), "expected a single operation")
    if name in COMMUTATIVE:
        found.sort(key=lambda operand: isinstance(operand, float))
    return name, *found


def _immediate(number):
    """The BF16 word of a number. A finite number that would become infinity has none."""
    from merlin.verification.row_programs import _wide, _word

    word = _word(number)
    _require(np.isfinite(_wide(word)) or not np.isfinite(number), "the number is too large for the format")
    return word


def pointwise(block, operations):
    """Look for each of the named operations in a body that applies one operation to each element. Returns what it found by name."""
    result = block.last_op.operands[0].type if len(block.last_op.operands) == 1 else None
    _require(isinstance(result, TensorType) and block.args and all(
        isinstance(value.type, TensorType) and value.type.element_type == result.element_type for value in block.args),
        "expected tensors of one format")
    name, *operands = _computed(block, result.element_type)
    element, found = str(result.element_type), {}
    for operation in operations:
        written, *slots = WRITTEN.get(operation, (None,))
        if written != name or len(slots) != len(operands):
            continue
        bound = dict(zip(slots, operands))
        if any(operand is not bound[slot] if isinstance(slot, str) else operand != slot
               for slot, operand in zip(slots, operands)):
            continue
        reads = [operand for slot, operand in bound.items() if isinstance(slot, str)]
        arguments = tuple(None if isinstance(operand, float) else operand.index for operand in reads)
        if {*arguments} - {None} == {*range(len(block.args))}:
            immediate = next((_immediate(operand) for operand in reads if isinstance(operand, float)), None)
            found[operation] = Pointwise(operation, element, result.get_shape(), arguments, immediate)
    return found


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
    exact, inside = lhs.astype(np.int64) + rhs, (found > -128) & (found < 127)
    _require(inside.any(), "a constant result is not a sum")
    offset = int((found - exact)[inside][0])
    _require(np.array_equal(found, np.clip(exact + offset, -128, 127)), "the body is not a saturating sum")
    return Sum(SUM, offset, typ.get_shape())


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


def declaration(design, name):
    """An elementwise mapping and its arithmetic."""
    declared = design.software.get("elementwise_mappings", {}).get(name)
    _require(declared is not None, "elementwise dispatch requires a declared elementwise mapping")
    return declared, design.numerics["elementwise"][declared["semantics"]]


def mapping(design, name, result):
    """Bind the observed computation to a declaration, never to source labels.

    A plain operation needs the name and the format of the mapping, and a number if the instruction has a field for one. The
    compiler of the design cuts it into tiles.
    """
    declared, arithmetic = declaration(design, name)
    if isinstance(result, Pointwise):
        element = str(_element(design.numerics["formats"][arithmetic["format"]]))
        _require(result.operation in arithmetic["operations"] and result.element == element
                 and (direct(declared["instruction"]) or result.immediate_bits is not None),
                 "the mapping has no such operation on this format")
        return declared
    if result.operation in (SUM, MAX_POOL):
        _require(result.operation in arithmetic["operations"]
                 and design.numerics["formats"][arithmetic["format"]] == signed(8),
                 f"the mapping computes no {result.operation} of bytes")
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
        _require(direct(declared["instruction"]), "binary lanes require a direct mapping")
    if "rows" not in declared["instruction"]:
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
    """Recognize a plain operation by its name, or strict numerical semantics from the isolated computation."""
    try:
        found = pointwise(block, WRITTEN if operations is None else operations)
    except InterfaceError:
        return strict(block, operations)
    _require(found, "the body applies another operation to each element")
    return next(iter(found.values()))


def strict(block, operations=None):
    """Recognize strict numerical semantics from the isolated computation."""
    body = block.last_op.prev_op if isinstance(block.last_op, func.ReturnOp) else None
    if isinstance(body, GenericOp) and body.doc is not None and body.doc.data in BINARY:
        operation = body.doc.data
        _require(operations is None or operation in operations, "binary operation differs from mapping")
        return _binary(block, operation)
    if operations is None:
        operations = ("add", *sorted(UNARY), SUM, MAX_POOL)
        # Without a selected mapping the body suggests a name. Match still checks the full graph.
        if isinstance(body, GenericOp) and body.doc is not None and table_operation(body.doc.data):
            operations = (body.doc.data,)
    if len(block.args) == 2 and "add" in operations and block.args[1].type.element_type == bf16:
        return _binary(block, "add")
    if SUM in operations and len(block.args) == 2:
        return saturating_sum(block)
    if MAX_POOL in operations and (pool := maximum_pool(block)) is not None:
        return pool
    from merlin.compiler.interface.unary import match

    for operation in operations:
        if operation not in PREDICATES:
            try:
                return match(block, operation)
            except InterfaceError:
                pass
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


def sum_witness(design, name, shape, offset):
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
          %low = arith.constant -128 : i32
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


def pointwise_witness(design, name, operation, shape, operands=None):
    """A program with one plain operation on a tensor of ``shape``. ``operands`` has the shape or the number that x and y read."""
    declared, arithmetic = declaration(design, name)
    element, (written, *slots) = _element(design.numerics["formats"][arithmetic["format"]]), WRITTEN[operation]
    reads = dict(zip("xy", operands or (shape, shape[-1:] if direct(declared["instruction"]) else 1.125)))
    inputs = [slot for slot in "xy" if slot in slots and not isinstance(reads[slot], float)]
    dims = [f"d{axis}" for axis in range(len(shape))]

    def indexing(sizes):
        first = len(shape) - len(sizes)
        read = ("0" if size == 1 and shape[first + axis] != 1 else dims[first + axis] for axis, size in enumerate(sizes))
        return f"affine_map<({', '.join(dims)}) -> ({', '.join(read)})>"

    whole, *types = (f"tensor<{'x'.join(map(str, sizes))}x{element}>" for sizes in (shape, *(reads[slot] for slot in inputs)))
    maps = [indexing(sizes) for sizes in (*(reads[slot] for slot in inputs), shape)]
    values = [f"%{slot}" if slot in inputs else f"%number{index}" for index, slot in enumerate(slots)]
    numbers = "\n".join(f"{value} = arith.constant {reads.get(slot, slot):e} : {element}"
                        for value, slot in zip(values, slots) if slot not in inputs)
    arguments = ", ".join(f"%{slot}s: {kind}" for slot, kind in zip(inputs, types))
    names, kinds = ", ".join(f"%{slot}s" for slot in inputs), ", ".join(types)
    return _placed(design, name, f"""
        func.func @forward({arguments}) -> {whole} {{
          %result = func.call @region({names}) : ({kinds}) -> {whole}
          return %result : {whole}
        }}""", f"({arguments}) -> {whole}", f"""
      %empty = tensor.empty() : {whole}
      %result = linalg.generic {{indexing_maps = [{", ".join(maps)}],
          iterator_types = [{", ".join(['"parallel"'] * len(shape))}]}} ins({names} : {kinds}) outs(%empty : {whole}) {{
        ^bb0({", ".join(f"%{slot}: {element}" for slot in (*inputs, "unused"))}):
          {numbers}
          %value = {written} {", ".join(values)} : {element}
          linalg.yield %value : {element}
      }} -> {whole}
      return %result : {whole}
    """)


def witness(design, name, operation, rows):
    """Draw a target-neutral BF16 probe at one declared shape and operation."""
    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined

    declared, arithmetic = declaration(design, name)
    _require(operation in arithmetic["operations"], "unknown elementwise probe operation")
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
