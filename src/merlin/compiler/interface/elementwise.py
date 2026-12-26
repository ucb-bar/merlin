"""Recognize exact non-product dispatches from isolated typed tensor bodies: BF16 lanes, byte sums and byte pools."""

from dataclasses import dataclass
import struct

import numpy as np
from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import FloatAttr, NoneAttr, TensorType, bf16, f32, i8
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Operation
from xdsl.ir.affine import AffineMap

from merlin.compiler.interface import InterfaceError
from merlin.compiler.semantic.convolution import Window2D
from merlin.contracts.isa.issue import Data, NoCommand, issues, registers
from merlin.contracts.isa.operands import pooling_rows
from merlin.contracts.numerics.arithmetic import signed
from merlin.contracts.numerics.elementwise import MAX_POOL, PREDICATES, SUM, UNARY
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
        if value is block.args[0]:
            return ("input",)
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
    """Recognize strict BF16 scalar add/multiply, including an exact widened multiply."""
    _require(len(block.args) == 1, "elementwise dispatch takes exactly one input tensor")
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
    expected_lhs = ("extend", ("input",)) if widened else ("input",)
    _require(lhs == expected_lhs and rhs[:2] == ("constant", result_type)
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


def mapping(design, name, result):
    """Bind the observed computation to a declaration, never to source labels."""
    declared = design.software.get("elementwise_mappings", {}).get(name)
    _require(declared is not None, "elementwise dispatch requires a declared elementwise mapping")
    arithmetic = design.numerics["elementwise"][declared["semantics"]]
    if result.operation in (SUM, MAX_POOL):
        _require(result.operation in arithmetic["operations"]
                 and design.numerics["formats"][arithmetic["format"]] == signed(8),
                 f"the mapping computes no {result.operation} of bytes")
        if result.operation == MAX_POOL:
            _pools(design, declared["storage"], arithmetic["format"], result.window)
        return declared
    _require("columns" in declared, "the mapping computes no BF16 lanes")
    rows, columns = result.shape
    _require(columns == declared["columns"] and rows <= declared["max_rows"]
             and result.operation in arithmetic["operations"]
             and result.rounding == arithmetic["rounding"],
             "elementwise body exceeds the mapping's shape or numerical limits")
    if result.operation in UNARY:
        _require(rows == declared["max_rows"], "unary mapping requires the complete declared tile")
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
    if operations is None:
        operations = (*PREDICATES, *sorted(UNARY), SUM, MAX_POOL)
    if SUM in operations and len(block.args) == 2:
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
    if set(operations) & UNARY:
        from merlin.compiler.interface.unary import match

        for operation in operations:
            if operation in UNARY:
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


def witness(design, name, operation, rows):
    """Draw a target-neutral BF16 probe at one declared shape and operation."""
    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined

    declared = design.software.get("elementwise_mappings", {}).get(name)
    _require(declared is not None and operation in PREDICATES.keys() | UNARY,
             "unknown elementwise probe mapping or operation")
    if operation in UNARY:
        from xdsl.dialects import builtin
        from xdsl.ir import Block, Region

        from merlin.compiler.interface.unary import emit

        typ = TensorType(bf16, (rows, declared["columns"]))
        block = Block(arg_types=[typ])
        empty, compute = emit(block.args[0], operation, scale_code=127 if operation == "scaled_e4m3_rne" else None)
        result = compute.results[0]
        block.add_ops([empty, compute, func.ReturnOp(result)])
        module = builtin.ModuleOp([], {outlined.UNITS: builtin.DictionaryAttr({
            design.name: builtin.StringAttr(design.sha256),
        })})
        entry = func.FuncOp("forward", ([typ], [result.type]))
        module.body.block.add_op(entry)
        attributes = {key: builtin.StringAttr(value) for key, value in
                      {"unit": design.name, "mapping": name, "kind": "elementwise"}.items()}
        attributes.update(sites=builtin.ArrayAttr([]),
                          resident=builtin.DenseArrayBase.from_list(builtin.i64, []),
                          resident_results=builtin.DenseArrayBase.from_list(builtin.i64, []))
        call = outlined.insert(module, list(entry.args), [result.type], Region(block), attributes)
        entry.body.block.add_ops((call, func.ReturnOp(*call.results)))
        outlined.verify(module, [design])
        return ir.print_generic(module)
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
