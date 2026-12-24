"""Recognize exact BF16 elementwise dispatches from isolated typed tensor bodies."""

from dataclasses import dataclass
from itertools import product
import struct

from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import FloatAttr, IntegerAttr, NoneAttr, TensorType, bf16, f32, i16
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Operation, Region
from xdsl.ir.affine import AffineMap

from merlin.compiler.interface import InterfaceError
from merlin.contracts.numerics.elementwise import BINARY, EXACT, PREDICATES, UNARY, is_nan, reference_table, table_operation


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


@dataclass(frozen=True)
class Binary:
    operation: str
    shape: tuple[int, int]
    rounding: str
    nan: int | None = None
    immediate_bits: int | None = None
    immediate_index: int | None = None


def lane_graph(block, *, budget=80):
    """Compare exact lane bodies independently of source provenance."""
    if len(tuple(block.walk())) > budget:
        raise InterfaceError("lane body exceeds the scalar proof budget")
    graph = Block(arg_types=block.arg_types)
    values = dict(zip(block.args, graph.args, strict=True))
    graph.add_ops(op.clone(values) for op in block.ops)
    for op in graph.walk():
        op.attributes = {key: attr for key, attr in op.attributes.items() if not key.startswith("prov.")}
    return graph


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
    from merlin.compiler.frontend import ir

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
        if ir.same_typed_graph(expected, graph):
            return Binary(operation, block.args[0].type.get_shape(), rounding, nan, bits, index)
    raise InterfaceError("lane body differs from its declared arithmetic")


def complete(design, name, result):
    """A plain scalar operation leaves its NaN word open, so a placed one takes the word of its mapping."""
    nan = design.numerics["elementwise"][design.software["elementwise_mappings"][name]["semantics"]].get("nan")
    if nan is None or not isinstance(result, Scalar):
        return result
    return Binary(result.operation, result.shape, result.rounding, nan, result.immediate_bits, 1)


def mapping(design, name, result):
    """Bind the observed computation to a declaration, never to source labels."""
    declared = design.software.get("elementwise_mappings", {}).get(name)
    _require(declared is not None, "elementwise dispatch requires a declared elementwise mapping")
    arithmetic = design.numerics["elementwise"][declared["semantics"]]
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
        _require(set(declared["instruction"]) == {"id"}, "binary lanes require a direct mapping")
    if set(declared["instruction"]) == {"id"}:
        _require(rows == declared["max_rows"], "direct mapping requires the complete declared tile")
    return declared


def recognize(block, operations=None):
    """Recognize strict numerical semantics from the isolated computation."""
    body = block.last_op.prev_op if isinstance(block.last_op, func.ReturnOp) else None
    if isinstance(body, GenericOp) and body.doc is not None and body.doc.data in BINARY:
        operation = body.doc.data
        _require(operations is None or operation in operations, "binary operation differs from mapping")
        return _binary(block, operation)
    if operations is None:
        operations = (*PREDICATES, *sorted(UNARY))
        # Without a selected mapping the body suggests a name. Match still checks the full graph.
        if isinstance(body, GenericOp) and body.doc is not None and table_operation(body.doc.data):
            operations = (body.doc.data,)
    if len(block.args) == 2 and "add" in operations and block.args[1].type.element_type == bf16:
        return _binary(block, "add")
    rejection = None
    if set(operations) & PREDICATES.keys():
        try:
            result = scalar(block)
            if result.operation in operations:
                return result
        except InterfaceError as error:
            rejection = error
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
        attributes = {key: builtin.StringAttr(value) for key, value in
                      {"unit": design.name, "mapping": name, "kind": "elementwise"}.items()}
        attributes.update(sites=builtin.ArrayAttr([]),
                          resident=builtin.DenseArrayBase.from_list(builtin.i64, []),
                          resident_results=builtin.DenseArrayBase.from_list(builtin.i64, []))
        call = outlined.insert(module, list(entry.args), [result.type], Region(block), attributes)
        entry.body.block.add_ops((call, func.ReturnOp(*call.results)))
        outlined.verify(module, [design])
        return ir.print_generic(module)
    return _scalar_witness(design, name, operation, rows, declared)


def _scalar_witness(design, name, operation, rows, declared):
    from merlin.compiler.frontend import ir
    from merlin.compiler.placement import outlined

    shape = f"tensor<{rows}x{declared['columns']}xbf16>"
    alu = PREDICATES[operation]
    direct_body = f"""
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
    """
    module = ir.parse(f"""
      module attributes {{merlin.units = {{{design.name} = "{design.sha256}"}}}} {{
        func.func @forward(%input: {shape}) -> {shape} {{
          %result = func.call @region(%input) : ({shape}) -> {shape}
          return %result : {shape}
        }}
        func.func private @region(%x: {shape}) -> {shape} attributes {{merlin.placement = {{
            kind = "elementwise", unit = "{design.name}", mapping = "{name}", sites = [],
            resident = array<i64>, resident_results = array<i64>}}}} {{ {direct_body} }}
      }}
    """)
    outlined.verify(module, [design])
    return ir.print_generic(module)
