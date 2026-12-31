"""Discover non-product regions before pointwise fusion: operations on each element, strict BF16 lanes, byte sums and byte pools."""

from dataclasses import asdict

from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import Float8E4M3FNType, TensorType, bf16, i8, i32
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir import Block, Region

from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.elementwise import declaration, mapping, pointwise, strict
from merlin.compiler.interface.moves import SETUP, casts
from merlin.contracts.numerics.elementwise import direct

from .contraction import float_products


def dependencies(root):
    """Return boundary tensors, private operations and clonable setup for a lane or window."""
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
        elif casts(owner, arith.ExtFOp):
            selected = setup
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
    sources, members, setup = dependencies(root)
    block = Block(arg_types=[source.type for source in sources])
    values = dict(zip(sources, block.args, strict=True))
    for op in sorted(members | setup, key=positions.__getitem__):
        if any(value not in values and not op.is_ancestor(value.owner)
               for nested in op.walk() for value in nested.operands):
            raise InterfaceError("elementwise region has a nested external capture")
        copy = op.clone(values)
        if shared_setup and op in setup:  # A copy serves this computation alone.
            copy.attributes.pop("prov.original_sites", None)
        block.add_op(copy)
    block.add_op(func.ReturnOp(values[root.results[0]]))
    return sources, tuple(sorted(members, key=positions.__getitem__)), Region(block)


def _matches(design, block):
    """The mappings that take a body, each with what it computes there.

    The operations that the mappings declare are looked for in a body that applies one operation to each element. The mapping with
    the fewest operands comes first, so a ReLU goes before a maximum with zero, and then the one whose instruction holds the
    number. Any other body is compared as a whole."""
    rows, found = design.software["elementwise_mappings"], []
    declared = {name: declaration(design, name)[1]["operations"] for name in rows}
    try:
        lanes = pointwise(block, set().union(*declared.values()))
        candidates = [(name, lanes[operation]) for name, operations in declared.items()
                      for operation in operations if operation in lanes]
        candidates.sort(key=lambda row: (len(row[1].operands), direct(rows[row[0]]["instruction"])))
    except InterfaceError:
        lane = strict(block) if _strict(block.last_op.operands[0].type) else None
        candidates = [(name, lane) for name in rows if lane is not None]
    for name, lane in candidates:
        try:
            mapping(design, name, lane)
            found.append((name, lane))
        except InterfaceError:
            continue
    return found


def _strict(kind):
    """Whether bodies with this result are compared as a whole: those of bytes, and the rows and tables of a tile."""
    return kind.element_type == i8 or len(kind.get_shape()) == 2


def regions(design, ops, *, limit=None, strict_only=False):
    """Return matching regions in operation order, up to the optional limit."""
    if not design.software.get("elementwise_mappings"):
        return []
    positions = {op: index for index, op in enumerate(ops)}
    matches = []
    for root in ops:
        if (not isinstance(root, GenericOp) or len(root.results) != 1 or not root.results[0].uses
                or not isinstance(typ := root.results[0].type, TensorType)
                or typ.element_type not in (bf16, Float8E4M3FNType(), i8, i32)
                or (strict_only or typ.element_type != bf16) and not _strict(typ)):
            continue
        try:
            _, members, body = computation(root, positions)
            found = _matches(design, body.block)
        except InterfaceError:
            continue
        for name, lane in found:
            matches.append({"ops": [positions[op] for op in members], "mapping": name,
                            "exit": str(typ.element_type),
                            "parameters": {"elementwise": asdict(lane) | {"shape": list(lane.shape)}},
                            "original_sites": list(dict.fromkeys(attr.data for op in members
                                if (attr := op.attributes.get("prov.region_id")) is not None))})
            if len(matches) == limit:
                return matches
    return matches


def preserved(function, designs):
    """Preserve design matches even when the current backend cannot emit them yet, and the loops that widen what they read.
    What stays on the host is fused after placement."""
    ops, kept = tuple(function.body.block.ops), set()
    for design in designs:
        for region in regions(design, ops) + float_products(design, ops):
            members = [ops[i] for i in region["ops"]]
            kept.update(members, (value.owner for op in members for value in op.operands if casts(value.owner, arith.ExtFOp)))
    return {id(op) for op in kept}
