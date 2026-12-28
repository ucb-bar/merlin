"""Discover non-product regions before pointwise fusion: BF16 lanes, saturating byte sums and byte pools."""

from dataclasses import asdict
from itertools import chain

from xdsl.dialects import func, tensor
from xdsl.dialects.builtin import Float8E4M3FNType, TensorType, bf16, i8, i32
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir import Block, Region

from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.device_float import lane_mappings
from merlin.compiler.interface.elementwise import complete, mapping, recognize
from merlin.compiler.interface.moves import SETUP

from .contraction import float_products


def _dependencies(root):
    block = root.parent_block()
    members, setup, inputs = {root}, set(), []
    pending = [(value, 0) for value in root.operands]
    windowed = any(kind.data.value == "reduction" for kind in root.iterator_types)
    # A byte sum or pool may compute through wider integers. Every other region reads an i32 tensor as a cell.
    cells = () if root.results[0].type.element_type == i8 else (i32,)
    seen = set()
    while pending:
        value, depth = pending.pop()
        owner = value.owner
        if value in seen:
            continue
        seen.add(value)
        # A cell that the root reads is always an input, also when a constant or a fill makes it.
        live = value in root.inputs and isinstance(value.type, TensorType) and value.type.element_type in cells
        if isinstance(owner, SETUP) and not live:
            selected = setup
        elif windowed and isinstance(owner, tensor.InsertSliceOp):
            selected = members  # a pool pads its input
        # A lane reads E4M3 codes only as an input, so they end a region.
        elif isinstance(value.type, TensorType) and value.type.element_type in (bf16, i8, Float8E4M3FNType(), *cells):
            inputs.append(value)
            continue
        elif isinstance(owner, GenericOp):
            selected = members
        else:
            raise InterfaceError("elementwise region reads an unsupported operand")
        if depth >= 5 or owner.parent_block() is not block or owner is root or len(owner.results) != 1:
            raise InterfaceError("elementwise region is not local and bounded")
        selected.add(owner)
        pending.extend((operand, depth + 1) for operand in owner.operands)
    if len(inputs) not in (1, 2) or any(
            use.operation not in members for op in members - {root} for value in op.results for use in value.uses):
        raise InterfaceError("elementwise region needs one or two tensor inputs and private intermediate tensors")
    # A byte region takes its tensors as the search reaches them, the order of every program placed so far.
    # A lane takes them in the order of its operands.
    return inputs if root.results[0].type.element_type == i8 else inputs[::-1], members, setup


def computation(root, positions, *, shared_setup=False):
    """Clone the computation and its pure setup, binding its incoming tensors.

    With ``shared_setup``, a setup operation names every site that shares it, and its copy names none.
    """
    sources, members, setup = _dependencies(root)
    body = clone(sources, sorted(members | setup, key=positions.__getitem__), root, shared=setup if shared_setup else ())
    return sources, tuple(sorted(members, key=positions.__getitem__)), body


def clone(sources, ops, root, *, shared=()):
    """A function body with copies of ``ops``, which compute ``root`` from ``sources``. Copies of ``shared`` name no site."""
    block = Block(arg_types=[source.type for source in sources])
    values = dict(zip(sources, block.args, strict=True))
    for op in ops:
        if any(value not in values and not op.is_ancestor(value.owner)
               for nested in op.walk() for value in nested.operands):
            raise InterfaceError("elementwise region has a nested external capture")
        copy = op.clone(values)
        if op in shared:  # A copy serves this computation alone.
            copy.attributes.pop("prov.original_sites", None)
        block.add_op(copy)
    block.add_op(func.ReturnOp(values[root.results[0]]))
    return Region(block)


def _exact(design, block):
    """The mappings that compute a body to the last bit, with the parameters of their regions."""
    try:
        decoded = recognize(block)
    except InterfaceError:
        return
    for name in design.software["elementwise_mappings"]:
        lane = complete(design, name, decoded)
        try:
            mapping(design, name, lane)
        except InterfaceError:
            continue
        yield name, {"elementwise": asdict(lane) | {"shape": list(lane.shape)}}


def regions(design, ops, *, limit=None, floats=False):
    """Return matching regions in operation order, up to the optional limit.

    With ``floats``, lanes that no mapping computes exactly go to those that compute them within their error limit."""
    if not design.software.get("elementwise_mappings"):
        return []
    positions = {op: index for index, op in enumerate(ops)}
    matches = []
    for root in ops:
        if (not isinstance(root, GenericOp) or len(root.results) != 1 or not root.results[0].uses
                or not isinstance(typ := root.results[0].type, TensorType)
                or typ.element_type not in (bf16, Float8E4M3FNType(), i8, i32)
                or typ.element_type != i8 and len(typ.get_shape()) != 2):
            continue
        try:
            _, members, body = computation(root, positions)
            found = list(_exact(design, body.block))
            if floats and not found:
                found = [(name, {"device_float": {"shape": list(typ.get_shape())}})
                         for name in lane_mappings(design, body.block)]
        except InterfaceError:
            continue
        for name, parameters in found:
            matches.append({"ops": [positions[op] for op in members], "mapping": name,
                            "exit": str(typ.element_type), "parameters": parameters,
                            "original_sites": list(dict.fromkeys(attr.data for op in members
                                if (attr := op.attributes.get("prov.region_id")) is not None))})
            if len(matches) == limit:
                return matches
    return matches


def preserved(function, designs, float_designs=()):
    """Preserve design matches even when the current backend cannot emit them yet.

    For ``float_designs`` these are also inexact lanes, and the loops that widen the factors of a product."""
    if not designs:
        return set()
    ops = tuple(function.body.block.ops)
    lanes = {id(ops[i]) for design in designs for i in chain.from_iterable(
        region["ops"] for region in regions(design, ops, floats=design in float_designs))}
    return lanes | {id(value.owner) for design in float_designs for region in float_products(design, ops)
                    for value in ops[region["ops"][0]].inputs}
