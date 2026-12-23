"""Make each placed region a ``merlin_iface.dispatch`` and record what crosses the boundary.

A region's operations are replaced, at the position of its last operation, by one dispatch
whose operands are the values the region reads (activations, stored weights, a bias) and
whose results are the values the rest of the program reads. Its body states the region's
computation in ``merlin_iface`` operations, derived from the matched parameters, not copied
from the captured operations. Everything else stays on the host as it was.

A region is outlined only when that is exact as a program transformation: none of its
intermediate values is read outside it, and every reader of its results comes after it. A
region that fails this is refused before anything is changed.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

from xdsl.dialects.builtin import (
    ArrayAttr,
    DenseArrayBase,
    DictionaryAttr,
    Float32Type,
    FloatAttr,
    IntegerAttr,
    IntegerType,
    StringAttr,
    TensorType,
    i64,
)
from xdsl.ir import Block, BlockArgument, Operation, Region
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.compiler.frontend import ir
from merlin.compiler.interface import COMMIT, DISPATCH, MATMUL, YIELD, op_name
from merlin.compiler.normalize.canonical import eliminate_dead

#: Bundle argument kinds stored in the bundle. A program is a pure function (state such as a
#: cache arrives as an ``input`` through a session binding), so these never change between calls.
STORED = ("parameter", "buffer", "constant")
ANCHOR = "prov.int8_conversion"


class OutlineError(ValueError):
    """A placed region whose outlining would not be exact."""


_CONTEXT = None


def _op(name: str, **fields: Any) -> Operation:
    global _CONTEXT
    if _CONTEXT is None:
        _CONTEXT = ir.context()
    return _CONTEXT.get_op(name).create(**fields)


def _strings(values: list[str]) -> ArrayAttr:
    return ArrayAttr([StringAttr(v) for v in values])


def _computation(ops: list[Any], region: dict[str, Any]) -> tuple[list[list[Any]], list[Any], list[Any]]:
    """Per product (lhs, rhs, bias or None, epilogue, scale, anchor), the region's outputs, and its operations."""
    members = [ops[i] for i in region["ops"]]
    if region.get("execution") == "ordered":
        return [], [ops[region["roots"][-1]].results[0]], members
    parameters = region["parameters"]
    if parameters.keys() & {"retain", "row_stack", "batch_products"}:  # raw products with independent output tensors
        products = [[m.inputs[0], m.inputs[1], None, [], None, None] for m in members]
        return products, [m.results[0] for m in members], members
    contraction = members[0]
    bias = members[1].inputs[1] if "bias_argument" in parameters else None
    epilogue = (["relu"] if parameters.get("relu") else []) + (["scale"] if "scale" in parameters else [])
    anchor = members[-1].attributes.get(ANCHOR) if "scale" in parameters else None
    product = [contraction.inputs[0], contraction.inputs[1], bias, epilogue, parameters.get("scale"), anchor]
    return [product], [members[-1].results[0]], members


def _dispatch(unit: str, region: dict[str, Any], sites: list[str], products, output_types, kinds) -> Operation:
    operands: list[Any] = []
    for value in (v for p in products for v in p[:3] if v is not None):
        if all(value is not o for o in operands):
            operands.append(value)
    block = Block(arg_types=[v.type for v in operands])
    inner = {id(v): a for v, a in zip(operands, block.args, strict=True)}
    yielded = []
    for (lhs, rhs, bias, epilogue, scale, anchor), output_type in zip(products, output_types, strict=True):
        acc_type = _with_element(output_type, "i32")
        args = [inner[id(lhs)], inner[id(rhs)]] + ([inner[id(bias)]] if bias is not None else [])
        matmul = _op(MATMUL, operands=args, result_types=[acc_type])
        attributes: dict[str, Any] = {"epilogue": _strings(epilogue)}
        if scale is not None:
            attributes["scale"] = FloatAttr(scale, Float32Type())
        if anchor is not None:
            attributes[ANCHOR] = anchor
        commit = _op(COMMIT, operands=[matmul.results[0]], result_types=[output_type], attributes=attributes)
        block.add_ops([matmul, commit])
        yielded.append(commit.results[0])
    block.add_op(_op(YIELD, operands=yielded))
    return _region(unit, region, sites, operands, output_types, kinds, block)


def _batch_groups():
    return ArrayAttr([ArrayAttr([IntegerAttr(i, i64) for i in axes]) for axes in ((0, 1), (2,))])


def _ordered(unit, region, sites, args, previous, output, kinds, point):
    from xdsl.dialects import tensor
    from xdsl.dialects.linalg.ops import TransposeOp

    def operand(index, plane=None):
        arg = args[index]
        if plane is None:
            return arg
        # Recreate only the proven full batch slice. Preserve singleton M, K or N.
        shape = arg.type.get_shape()[1:]
        part = tensor.ExtractSliceOp.from_static_parameters(arg, [plane, 0, 0], [1, *shape])
        matrix = tensor.CollapseShapeOp.create(operands=part.results,
                    result_types=[TensorType(arg.type.element_type, shape)],
                    properties={"reassociation": _batch_groups()})
        Rewriter.insert_op([part, matrix], point)
        return matrix.results[0]

    stages = region["parameters"]["stages"]
    product = stages[0] == "product"
    if product:
        lhs, rhs = (operand(*binding) for binding in region.get("operand_bindings", ((0,), (1,))))
        # The capture is A[M,K] @ B[K,N]. The physical interface carries W[N,K].
        shape = tuple(reversed(rhs.type.get_shape()))
        init = tensor.EmptyOp([], TensorType(rhs.type.element_type, shape))
        weight = TransposeOp(rhs, init.results[0], DenseArrayBase.from_list(i64, [1, 0]))
        Rewriter.insert_op([init, weight], point)
        operands = [lhs, weight.results[0]]
    else:
        operands = [args[region["input_argument"]] if "input_argument" in region else previous]
    column = region.get("column_argument")
    if column is not None:
        operands.append(args[column])
    block = Block(arg_types=[v.type for v in operands])
    value = block.args[0]
    if product:
        mul = _op(MATMUL, operands=block.args[:2], result_types=[output.type])
        block.add_op(mul)
        value = mul.results[0]
    epilogue = stages[1:] if product else stages
    commit = _op(COMMIT, operands=[value, *([block.args[-1]] if column is not None else [])],
                 result_types=[output.type], attributes={"epilogue": _strings(epilogue)})
    block.add_ops([commit, _op(YIELD, operands=commit.results)])
    return _region(unit, region, sites, operands, [output.type], kinds, block)


def _region(unit, region, sites, operands, output_types, kinds, block):
    resident = [i for i, v in enumerate(operands) if kinds.get(_argument_index(v)) in STORED]
    attributes = {"unit": StringAttr(unit), "mapping": StringAttr(region["mapping"]), "sites": _strings(sites),
                  "resident": DenseArrayBase.from_list(i64, resident),
                  "resident_results": DenseArrayBase.from_list(i64, []),
                  "prov.original_sites": _strings(region.get("original_sites", sites))}
    if region.get("execution") == "ordered":
        attributes["contract_sha256"] = StringAttr(region["contract_sha256"])
    return _op(DISPATCH, operands=operands, result_types=output_types, attributes=attributes,
               regions=[Region(block)])


def dispatch_chain(design, dispatches):
    """Expose the external inputs and final result of a straight-line dispatch chain.

    Follow schedule.program.group at incremental-migration 1f0e21cce for inline
    dispatches. Only an adjacent, single-use edge can become private here.
    """
    from xdsl.dialects import builtin, func

    from merlin.compiler.interface import verify

    if not dispatches or any(op_name(op) != DISPATCH for op in dispatches):
        raise OutlineError("expected a nonempty chain of dispatches")
    for left, right in pairwise(dispatches):
        if (left.next_op is not right or len(left.results) != 1 or not left.results[0].has_one_use()
                or not right.operands or right.operands[0] is not left.results[0]
                or any(left.attributes[k] != right.attributes[k] for k in ("unit", "mapping"))):
            raise OutlineError("expected adjacent dispatches with a private result on the same mapping")
    operands = list(dispatches[0].operands)
    for op in dispatches[1:]:
        operands.extend(op.operands[1:])
    inputs = [v.type for v in operands]
    outputs = [v.type for v in dispatches[-1].results]
    block = Block(arg_types=inputs)
    inputs_left = iter(block.args)
    previous = ()
    for dispatch in dispatches:
        copy = dispatch.clone()
        external = [next(inputs_left) for _ in dispatch.operands[len(previous):]]
        copy.operands = [*previous, *external]
        block.add_op(copy)
        previous = copy.results
    block.add_op(func.ReturnOp(*previous))
    module = builtin.ModuleOp([func.FuncOp("forward", (inputs, outputs), Region(block))])
    stamp(module, "forward", {design.name: design.sha256})
    module.verify()
    verify(module, [design])
    return operands, module


def dispatch_program(design, dispatch):
    """Give one selected dispatch its own entry function with the exact boundary types."""
    _, module = dispatch_chain(design, [dispatch])
    return ir.print_generic(module)


def ordered_program(design, mapping):
    """Draw a single checked ordered-product probe using the same interface as placement."""
    from merlin.compiler.interface.tiles import contract_digest, tile_program

    op = ir.entry_function(ir.parse(tile_program(design, mapping))).body.block.first_op
    block = Block(arg_types=[v.type for v in op.operands])
    mul = _op(MATMUL, operands=block.args, result_types=[op.results[0].type])
    commit = _op(COMMIT, operands=mul.results, result_types=[op.results[0].type],
                 attributes={"epilogue": _strings([])})
    block.add_ops([mul, commit, _op(YIELD, operands=commit.results)])
    row = {"mapping": mapping, "execution": "ordered", "contract_sha256": contract_digest(design, mapping)}
    dispatch = _region(design.name, row, ["product"], op.operands, [op.results[0].type], {}, block)
    return dispatch_program(design, dispatch)


def _group_products(unit, region, sites, products, outputs, kinds, point):
    from xdsl.dialects import tensor

    def insert(op):
        Rewriter.insert_op(op, point)
        return op.results[0]

    batch = len(products)
    batched = "batch_products" in region["parameters"]
    groups = _batch_groups()

    def pack(values):
        first = values[0].type
        flat = TensorType(first.element_type, (sum(v.type.get_shape()[0] for v in values), first.get_shape()[1]))
        packed = insert(tensor.ConcatOp(values, 0, flat))
        if batched:
            shape = (batch, *first.get_shape())
            return insert(tensor.ExpandShapeOp(packed, [], groups, shape, TensorType(first.element_type, shape)))
        return packed

    lhs = pack([product[0] for product in products])
    rhs = pack([product[1] for product in products]) if batched else products[0][1]
    output_shape = (*lhs.type.get_shape()[:-1], rhs.type.get_shape()[-1])
    output_type = TensorType(outputs[0].type.element_type, output_shape)
    dispatch = _dispatch(unit, region, sites, [[lhs, rhs, None, [], None, None]], [output_type], kinds)
    flat = insert(dispatch)
    if batched:
        flat_type = TensorType(output_type.element_type, (batch*output_shape[1], output_shape[2]))
        flat = insert(tensor.CollapseShapeOp.create(operands=[flat], result_types=[flat_type],
                                                   properties={"reassociation": groups}))
    results = []
    offset = 0
    for output in outputs:
        size = output.type.get_shape()
        results.append(insert(tensor.ExtractSliceOp.from_static_parameters(flat, [offset, 0], size)))
        offset += size[0]
    return dispatch, results


def _with_element(value_type: Any, element: str) -> Any:
    return TensorType(IntegerType(int(element[1:])), value_type.get_shape())


def _argument_index(value: Any) -> int | None:
    return value.index if isinstance(value, BlockArgument) else None


def outline(function: Any, placed: list[tuple[str, dict[str, Any], list[str]]], kinds: dict[int, str]) -> list[Operation]:
    """Replace every placed region of ``function`` by a dispatch; returns the dispatches in program order.

    ``placed`` holds (unit, region, site names), with region op indices into the function's
    top-level operations as they are now; ``kinds`` maps an argument index to its bundle kind.
    """
    ops = list(function.body.block.ops)
    position = {id(op): i for i, op in enumerate(ops)}
    plans = []
    for unit, region, sites in placed:
        if region.get("execution") == "virtual":
            raise OutlineError("a virtual region requires virtual tile replay")
        products, outputs, members = _computation(ops, region)
        inside = {id(m) for m in members}
        last = max(position[id(m)] for m in members)
        for member in members:
            for result in member.results:
                readers = [use.operation for use in result.uses]
                outside = [r for r in readers if id(_top(r, function)) not in inside]
                if outside and all(result is not o for o in outputs):
                    raise OutlineError(f"{sites}: {member.name} is read outside its region")
                if any(position[id(_top(r, function))] < last for r in outside):
                    raise OutlineError(f"{sites}: a result is read before the region's last operation")
        plans.append((unit, region, sites))
    dispatches = []
    live = {}
    if any(region.get("execution") == "ordered" for _, region, _ in plans):
        plans.sort(key=lambda p: max(p[1]["ops"]))
    for unit, region, sites in plans:
        # Earlier dispatches may have replaced inputs of this region.
        products, outputs, members = _computation(ops, region)
        point = InsertPoint.before(max(members, key=lambda m: position[id(m)]))
        if region.get("execution") == "ordered":
            index = region["input_root"]
            previous = live.get(index) if index is not None else None
            if index is not None and previous is None:
                previous = ops[index].results[0]
            dispatch = _ordered(unit, region, sites, function.body.block.args, previous, outputs[0], kinds, point)
            Rewriter.insert_op(dispatch, point)
            results = dispatch.results
            live[region["roots"][-1]] = results[0]
        elif region["parameters"].keys() & {"row_stack", "batch_products"}:
            dispatch, results = _group_products(unit, region, sites, products, outputs, kinds, point)
        else:
            dispatch = _dispatch(unit, region, sites, products, [o.type for o in outputs], kinds)
            Rewriter.insert_op(dispatch, point)
            results = dispatch.results
        for output, result in zip(outputs, results, strict=True):
            output.replace_all_uses_with(result)
        for member in sorted(members, key=lambda m: position[id(m)], reverse=True):
            Rewriter.erase_op(member)
        dispatches.append(dispatch)
    eliminate_dead(function)
    for dispatch in dispatches:
        unit = dispatch.attributes["unit"].data
        kept = [i for i, result in enumerate(dispatch.results)
                if result.uses and all(op_name(use.operation) == DISPATCH
                                       and use.operation.attributes["unit"].data == unit for use in result.uses)]
        dispatch.attributes["resident_results"] = DenseArrayBase.from_list(i64, kept)
    return dispatches


def _top(op: Any, function: Any) -> Any:
    block = function.body.block
    while op.parent_block() is not block:
        op = op.parent_op()
    return op


def stamp(module: Any, program: str, units: dict[str, str]) -> None:
    """The module attributes of a ``merlin_iface`` module."""
    module.attributes["merlin_iface.program"] = StringAttr(program)
    module.attributes["merlin_iface.units"] = DictionaryAttr({u: StringAttr(s) for u, s in units.items()})


__all__ = ["OutlineError", "outline", "stamp"]
