"""Lanes whose arithmetic is a scalar record of the design."""

import json
from dataclasses import dataclass
from functools import lru_cache

from xdsl.dialects import arith, builtin, func, tensor
from xdsl.dialects.builtin import AffineMapAttr, TensorType, i8, i32, i64
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from merlin.common.digest import canonical_sha256
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.tiles import _element
from merlin.compiler.lower.quant.anchored import Scalar

_BINARY = {"addi": arith.AddiOp, "subi": arith.SubiOp, "muli": arith.MuliOp, "andi": arith.AndIOp,
           "ori": arith.OrIOp, "xori": arith.XOrIOp, "shli": arith.ShLIOp, "shrsi": arith.ShRSIOp}
_PURE = (*_BINARY.values(), arith.MaxSIOp, arith.ConstantOp, arith.CmpiOp, arith.SelectOp, arith.BitcastOp,
         arith.ExtSIOp, arith.ExtUIOp, arith.TruncIOp, YieldOp)
LEAST = -1 << 31  # a maximum over no lane


@dataclass(frozen=True)
class FunctionUnary:
    operation: str
    shape: tuple[int, ...]
    sha256: str
    scale_code: int | None = None
    reduction: str | None = None
    rounding: str = "function"


def _lower(record, lane, output, *, reduced):
    """Lower a scalar record in i64, with one operation for equal subexpressions."""
    block = Block(arg_types=[lane, *(builtin.IntegerType(bits) for _, bits, _ in record["arguments"][1:]), output])
    e = Scalar(block).emit
    ports = {name: (value, bits, signed)
             for (name, bits, signed), value in zip(record["arguments"], block.args, strict=False)}
    values = {}

    def value(expr):
        """Return an i64, or an i1 for a comparison."""
        key = json.dumps(expr)
        if key not in values:
            op, *args = expr
            if op == "arg":
                port, bits, signed = ports[args[0]]
                if not isinstance(port.type, builtin.IntegerType):
                    port = e(arith.BitcastOp, port, builtin.IntegerType(bits))
                result = e(arith.ExtSIOp if signed else arith.ExtUIOp, port, i64)
            elif op == "const":
                result = e(arith.ConstantOp.from_int_and_width, args[0], i64)
            elif op == "compare":
                result = e(arith.CmpiOp, integer(args[1]), integer(args[2]), args[0])
            elif op == "select":
                condition = value(args[0])
                if condition.type == i64:
                    condition = e(arith.CmpiOp, condition, integer(["const", 0]), "ne")
                result = e(arith.SelectOp, condition, integer(args[1]), integer(args[2]))
            else:
                result = e(_BINARY[op], integer(args[0]), integer(args[1]))
            values[key] = result
        return values[key]

    def integer(expr):
        result = value(expr)
        if result.type == i64:
            return result
        key = "wide", json.dumps(expr)
        if key not in values:
            values[key] = e(arith.ExtUIOp, result, i64)
        return values[key]

    word = builtin.IntegerType(record["result"][0])
    result = e(arith.TruncIOp, integer(record["expression"]), word)
    if reduced:
        result = e(arith.MaxSIOp, block.args[-1], result)
    block.add_op(YieldOp(result if output == word else e(arith.BitcastOp, result, output)))
    return Region(block)


def _loops(source, region, operation, *, reduced, output, parameter, shape):
    """Build the loops of a lane: the parameter is one cell, a literal or a value, read or reduced into.

    A signed source is one cell too, and the lane fills a tile of the given shape from the two.
    """
    setup = []
    if type(parameter) is int:
        cell = TensorType(region.block.args[1].type, (1, 1))
        setup.append(arith.ConstantOp(builtin.DenseIntOrFPElementsAttr.from_list(cell, [parameter])))
        parameter = setup[0].results[0]
    identity, origin = (AffineMapAttr(AffineMap.from_callable(f)) for f in (lambda i, j: (i, j), lambda i, j: (0, 0)))
    inputs = [source] if parameter is None or reduced else [source, parameter]
    if reduced:
        initial = parameter
    else:
        setup.append(tensor.EmptyOp([], TensorType(output, shape)))
        initial = setup[-1].results[0]
    maps = [origin if source.type.element_type == i32 else identity, *[origin] * (len(inputs) - 1),
            origin if reduced else identity]
    iterator = IteratorTypeAttr.reduction() if reduced else IteratorTypeAttr.parallel()
    return *setup, GenericOp(inputs, [initial], region, maps, [iterator] * 2, [initial.type],
                             doc=builtin.StringAttr(operation))


@lru_cache(maxsize=64)
def _lowered(key):
    record, lane, output, reduced = json.loads(key)
    region = _lower(record, _element(lane), _element(output), reduced=reduced)
    return region, region_sha256(region)


def _function(design, row):
    """Return the lowered record of a row and the digest of its operations."""
    formats = design.numerics["formats"]
    return _lowered(json.dumps([design.numerics["functions"][row["function"]], formats[row["format"]],
                                formats[row["output"]], "reduction" in row]))


def emit_function(design, name, source, parameter=None, *, shape=None):
    """Build one lane of the design from its scalar record. An 8-bit parameter is a literal, any other a value.

    Only a lane that reads two signed cells takes a shape, that of the tile which it fills.
    """
    row = design.numerics["elementwise"][name]
    region = _function(design, row)[0].clone()
    lane, *cell, output = region.block.arg_types
    typ = source.type
    if (not isinstance(typ, TensorType) or typ.element_type != lane
            or not isinstance(typ.encoding, builtin.NoneAttr) or len(typ.get_shape()) != 2 or min(typ.get_shape()) <= 0):
        raise InterfaceError(f"{name}: expected a static rank-two tile of the declared format")
    if (lane == i32) != (shape is not None) or lane == i32 and typ.get_shape() != (1, 1):
        raise InterfaceError(f"{name}: expected two signed cells and a shape exactly where the lane fills a tile")
    reduced = "reduction" in row
    if cell == [i8]:
        if type(parameter) is not int or not 0 <= parameter <= 255:
            raise InterfaceError(f"{name}: expected a literal byte")
    elif reduced and parameter is None:
        parameter = LEAST
    elif getattr(parameter, "type", parameter) != (TensorType(i32, (1, 1)) if cell or reduced else None):
        raise InterfaceError(f"{name}: expected {'one signed cell' if cell or reduced else 'no parameter'}")
    return _loops(source, region, row["operations"][0], reduced=reduced, output=output, parameter=parameter,
                  shape=shape or typ.get_shape())


def region_sha256(region):
    """Digest the operations that a lane holds. Names and provenance do not count."""
    block, = region.blocks
    values = {value: index for index, value in enumerate(block.args)}
    rows = [[str(value.type) for value in block.args]]
    for op in block.ops:
        if (not isinstance(op, _PURE) or op.regions or op.attributes
                or any(value not in values for value in op.operands)):
            raise InterfaceError("a lane function holds integer arithmetic on its own arguments only")
        rows.append([op.name, [values[value] for value in op.operands], [str(typ) for typ in op.result_types],
                     sorted((key, str(attr)) for key, attr in op.properties.items())])
        values.update((value, len(values)) for value in op.results)
    return canonical_sha256(rows)


def function_sha256(design, row):
    return _function(design, row)[1]


def match_words(design, block):
    """Find every declared function equal to this integer expression on all BF16 inputs."""
    import numpy as np

    from merlin.compiler.interface.elementwise import _metadata, lane_graph
    from merlin.contracts.numerics.elementwise import unary_words
    from merlin.verification.reference import ReferenceError, evaluate_lanes, storage_dtype

    if (len(block.args) != 1 or not isinstance(typ := block.args[0].type, TensorType)
            or typ.element_type != builtin.bf16 or len(typ.get_shape()) != 2 or min(typ.get_shape()) <= 0
            or not isinstance(block.last_op, func.ReturnOp) or block.last_op.operand_types != block.arg_types
            or not any(isinstance(op, arith.BitcastOp) for op in block.walk())):
        raise InterfaceError("expected a unary BF16 bit computation")
    graph = lane_graph(block)
    for op in graph.ops:
        if isinstance(op, GenericOp):
            _metadata(op, {"indexing_maps", "iterator_types", "operandSegmentSizes"})
            if (len(op.outputs) != 1 or not isinstance(op.outputs[0].owner, tensor.EmptyOp)
                    or any(isinstance(v.owner, tensor.EmptyOp) for v in op.inputs)
                    or any(m.data != AffineMap.identity(2) for m in op.indexing_maps)
                    or any(not isinstance(v.type, TensorType) or v.type.get_shape() != typ.get_shape()
                           or not isinstance(v.type.encoding, builtin.NoneAttr) for v in op.operands)):
                raise InterfaceError("expected unnamed, same-shape lane computations")
            region_sha256(op.body)  # Only the pure integer subset of a lane function.
            for inner in op.body.block.ops:
                if any(key not in ("value", "predicate") and getattr(attr, "data", True)
                       for key, attr in inner.properties.items()):
                    raise InterfaceError("unsupported lane arithmetic flags")
        elif isinstance(op, (tensor.EmptyOp, func.ReturnOp)):
            _metadata(op)
        else:
            raise InterfaceError("expected a pointwise computation")
    try:
        inputs = np.arange(1 << 16, dtype=np.uint16).view(storage_dtype("bf16"))
        actual, = evaluate_lanes(graph, [inputs])
    except ReferenceError as error:
        raise InterfaceError(str(error)) from None
    words = actual.view(np.uint16).astype("<u2", copy=False).tobytes()
    matches = {}
    for name, lane in design.software["elementwise_mappings"].items():
        row = design.numerics["elementwise"][lane["semantics"]]
        if row["rounding"] != "function":
            continue
        try:
            expected = unary_words(design.numerics, row)
        except ValueError:
            continue
        if words == expected:
            matches[name] = FunctionUnary(row["operations"][0], typ.get_shape(), function_sha256(design, row))
    return matches


def match_function(block, graph, operation):
    """Read a lane whose loops core knows. Its digest says which function it holds, and only a design can judge it."""
    from merlin.compiler.interface.elementwise import same_lanes

    lane = graph.last_op.prev_op
    if not isinstance(lane, GenericOp) or len(lane.outputs) != 1 or len(lane.body.blocks) != 1:
        raise InterfaceError("expected one loop around a lane function")
    reduced = all(kind.data.value == "reduction" for kind in lane.iterator_types)
    cell = lane.outputs[0] if reduced else lane.inputs[1] if len(lane.inputs) == 2 else None
    literal = None
    if cell is not None and isinstance(cell.owner, arith.ConstantOp):
        words = cell.owner.value
        if not isinstance(words, builtin.DenseIntOrFPElementsAttr) or words.type.get_shape() != (1, 1):
            raise InterfaceError("a literal parameter is one cell")
        literal, = words.get_values()
        if literal != LEAST if reduced else words.type.element_type != i8:
            raise InterfaceError("a literal is a byte, or the least i32 as the start of a maximum")
    elif cell is not None and cell.type.element_type != i32:
        raise InterfaceError("a cell that is no literal is one signed word")
    if any(typ.element_type == i32 and typ != TensorType(i32, (1, 1)) for typ in block.arg_types):
        raise InterfaceError("an operand of signed words is one cell")
    expected = Block(arg_types=block.arg_types)
    filled = len(lane.inputs) > 0 and lane.inputs[0].type.element_type == i32
    shape = (lane.results[0] if filled else block.args[0]).type.get_shape()
    # A lane that fills a tile may read one cell twice.
    same = filled and cell is lane.inputs[0]
    *setup, loops = _loops(expected.args[0], lane.body.clone(), operation, reduced=reduced,
                 output=lane.result_types[0].element_type, shape=shape,
                 parameter=literal if literal is not None else expected.args[0] if same
                 else expected.args[1] if len(expected.args) > 1 else None)
    # Two lanes may share a literal or an empty tensor, so either can come first.
    setup.sort(key=lambda op: type(op) is not type(graph.first_op))
    expected.add_ops([*setup, loops, func.ReturnOp(loops.results[0])])
    # An operand that the loops ignore would be a seed or a scale that the lane leaves out.
    if (len(block.args) == 2) != (cell is not None and literal is None and not same) or not same_lanes(expected, graph):
        raise InterfaceError("the loops of a lane function differ from its operands")
    return FunctionUnary(operation, shape, region_sha256(lane.body),
                         None if reduced or literal is None else literal & 255, "maximum" if reduced else None)
