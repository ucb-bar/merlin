"""Discover the float computations that a mapping of the design takes with a declared error limit.

They are matrix products of narrow floats and loops over BF16 lanes (``merlin.compiler.interface.device_float``).
"""

from dataclasses import asdict

from xdsl.dialects import arith, func
from xdsl.dialects.builtin import TensorType, bf16
from xdsl.dialects.linalg.ops import FillOp, GenericOp
from xdsl.ir import Block, Region

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.device_float import (
    FloatLanes, casts, computed_by, fits, formats, mapping, recognize, swaps, vector_operations,
)
from merlin.compiler.interface.moves import SETUP
from merlin.contracts.applications import accepted_device_error

from .elementwise import computation as lane_computation


def _rounding(root):
    """The one reader of the sums, if it only rounds them once."""
    uses = list(root.results[0].uses)
    if len(uses) != 1 or uses[0].operation.parent_block() is not root.parent_block():
        return None
    steps = casts(uses[0].operation, arith.TruncFOp)
    return uses[0].operation if steps is not None and len(steps) == 1 else None


def computation(members, *, transposed):
    """The narrow factors of a product, and a clone of it with the casts that widen them.

    With ``transposed``, a transpose of the second factor belongs to the clone. Other operations may share what is not in
    ``members``, so its copy names no site.
    """
    root, block = members[0], Block()
    needed, sources = dict.fromkeys(members), []
    for value in root.inputs:
        if casts(value.owner, arith.ExtFOp) is None:
            raise InterfaceError("a factor is not widened from a narrow format next to the product")
        needed[value.owner] = None
        sources.append(value.owner.inputs[0])
    if transposed:
        if not swaps(sources[1].owner):
            raise InterfaceError("the second factor is not transposed")
        needed[sources[1].owner] = None
        sources[1] = sources[1].owner.operands[0]
    pending = [value for op in needed for value in op.operands]
    for value in pending:
        if isinstance(value.owner, (*SETUP, FillOp)):
            needed[value.owner] = None
            pending.extend(value.owner.operands)
    values = {source: block.insert_arg(source.type, index) for index, source in enumerate(sources)}
    if len(values) == 1:
        raise InterfaceError("a float product has two different factors")
    for op in root.parent_block().ops:
        if op in needed:
            if any(value not in values for value in op.operands):
                raise InterfaceError("a float product reads another value")
            copy = op.clone(values)
            if op not in members:
                copy.attributes.pop("prov.original_sites", None)
            block.add_op(copy)
    block.add_op(func.ReturnOp(values[members[-1].results[0]]))
    return sources, Region(block)


def products(design, ops):
    """The regions, and for each other product with factors in an operand format the code of its refusal."""
    declared = formats(design)
    if not declared:
        return [], {}
    matches, refused = [], {}
    for index, root in enumerate(ops):
        if not ir.float_product(root):
            continue
        members = [root, *([rounding] if (rounding := _rounding(root)) is not None else [])]
        narrow = [value.owner.inputs[0] for value in root.inputs if casts(value.owner, arith.ExtFOp) is not None]
        for name, (operand, result, transposes) in declared.items():
            if len(narrow) != 2 or any(value.type.element_type != operand for value in narrow):
                continue
            if members[-1].results[0].type.element_type != result:
                refused[index] = "float_product_not_rounded"
                continue
            if accepted_device_error(design, name) is None:
                refused[index] = "float_product_without_error_limit"
                continue
            transposed = transposes and swaps(narrow[1].owner) and narrow[1].owner.operands[0] is not narrow[0]
            try:
                product = mapping(design, name, computation(members, transposed=transposed)[1].block)
            except InterfaceError:
                continue
            matches.append({"ops": [index, *(ops.index(op) for op in members[1:])], "mapping": name, "exit": str(result),
                            "parameters": {"device_float": asdict(product)},
                            "original_sites": list(dict.fromkeys(attr.data for op in members
                                if (attr := op.attributes.get("prov.region_id")) is not None))})
    served = {row["ops"][0] for row in matches}
    return matches, {index: code for index, code in refused.items() if index not in served}


def lanes(design, ops, *, exact=()):
    """The loops over BF16 numbers that a vector operation of the design computes, but not to the last bit.

    ``exact`` has the operations in regions that the device computes exactly. They stay there. An operation that needs no
    constant comes first, so a design with a ReLU does not use its maximum with a zero for it.
    """
    operands = vector_operations(design)
    declared = [name for name in sorted(operands, key=operands.get) if accepted_device_error(design, name) is not None]
    if not declared:
        return []
    positions, matches = {op: index for index, op in enumerate(ops)}, []
    for root in ops:
        if (positions[root] in exact or not isinstance(root, GenericOp) or len(root.results) != 1 or not root.results[0].uses
                or not isinstance(kind := root.results[0].type, TensorType) or kind.element_type != bf16
                or len(kind.get_shape()) != 2):
            continue
        candidates = [name for name in declared if fits(design, name, kind.get_shape())]
        if not candidates:
            continue
        try:
            _, members, body = lane_computation(root, positions)
            found = recognize(body.block)
        except InterfaceError:
            continue
        for name in computed_by(design, body.block, candidates) if isinstance(found, FloatLanes) else ():
            matches.append({"ops": [positions[op] for op in members], "mapping": name, "exit": str(bf16),
                            "parameters": {"device_float": asdict(found) | {"shape": list(found.shape)}},
                            "original_sites": list(dict.fromkeys(attr.data for op in members
                                if (attr := op.attributes.get("prov.region_id")) is not None))})
    return matches


def regions(design, ops, *, exact=()):
    """All regions, and the codes of the refused products."""
    found, refused = products(design, ops)
    return found + lanes(design, ops, exact=exact), refused


def is_product(region):
    return "transposed" in region["parameters"]["device_float"]


def preserved(function, designs):
    """The loops that fusion must leave alone, since a vector operation computes them."""
    ops = tuple(function.body.block.ops)
    return {id(ops[index]) for design in designs for row in lanes(design, ops) for index in row["ops"]}
