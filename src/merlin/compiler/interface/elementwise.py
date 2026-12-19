"""Recognize exact BF16 elementwise dispatches from isolated typed tensor bodies."""

from dataclasses import dataclass
import struct

from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import FloatAttr, NoneAttr, TensorType, bf16, f32
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Operation
from xdsl.ir.affine import AffineMap

from merlin.compiler.interface import InterfaceError
from merlin.contracts.numerics.elementwise import PREDICATES, UNARY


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


def mapping(design, name, result):
    """Bind the observed computation to a declaration, never to source labels."""
    declared = design.software.get("elementwise_mappings", {}).get(name)
    _require(declared is not None, "elementwise dispatch requires a declared elementwise mapping")
    arithmetic = design.numerics["elementwise"][declared["semantics"]]
    rows, columns = result.shape
    _require(columns == declared["columns"] and rows <= declared["max_rows"]
             and result.operation in arithmetic["operations"]
             and result.rounding == arithmetic["rounding"],
             "elementwise body exceeds the mapping's shape or numerical limits")
    if result.operation in UNARY:
        _require(rows == declared["max_rows"], "unary mapping requires the complete declared tile")
    return declared


def recognize(block, operations=None):
    """Recognize strict numerical semantics from the isolated computation."""
    if operations is None:
        operations = (*PREDICATES, *sorted(UNARY))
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
