"""Discover strict BF16 elementwise regions before pointwise fusion."""

from dataclasses import asdict

from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import Float8E4M3FNType, TensorType, bf16, i32
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir import Block, Region

from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.elementwise import complete, mapping, recognize


_SETUP = (arith.ConstantOp, tensor.SplatOp, tensor.EmptyOp)


def _dependencies(root):
    block = root.parent_block()
    members, setup, inputs = {root}, set(), []
    pending = [(value, 0) for value in root.operands]
    seen = set()
    while pending:
        value, depth = pending.pop()
        owner = value.owner
        if value in seen:
            continue
        seen.add(value)
        # An i32 tensor that the root reads is always an input, also when a constant or a fill makes it.
        live = value in root.inputs and isinstance(value.type, TensorType) and value.type.element_type == i32
        if isinstance(owner, _SETUP) and not live:
            selected = setup
        # A lane reads E4M3 codes only as an input, so they end a region.
        elif isinstance(value.type, TensorType) and value.type.element_type in (bf16, i32, Float8E4M3FNType()):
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
    return inputs[::-1], members, setup


def computation(root, positions):
    """Clone the computation and its pure setup, preserving BF16 input order."""
    sources, members, setup = _dependencies(root)
    block = Block(arg_types=[value.type for value in sources])
    values = dict(zip(sources, block.args, strict=True))
    for op in sorted(members | setup, key=positions.__getitem__):
        if any(value not in values and not op.is_ancestor(value.owner)
               for nested in op.walk() for value in nested.operands):
            raise InterfaceError("elementwise region has a nested external capture")
        copy = op.clone(values)
        if op in setup:  # A copy serves this computation alone, not every site that shares the original.
            copy.attributes.pop("prov.original_sites", None)
        block.add_op(copy)
    block.add_op(func.ReturnOp(values[root.results[0]]))
    return sources, tuple(sorted(members, key=positions.__getitem__)), Region(block)


def regions(design, ops, *, limit=None):
    """Return matching regions in operation order, up to the optional limit."""
    mappings = design.software.get("elementwise_mappings", {})
    if not mappings:
        return []
    positions = {op: index for index, op in enumerate(ops)}
    matches = []
    for root in ops:
        if (not isinstance(root, GenericOp) or len(root.results) != 1 or not root.results[0].uses
                or not isinstance(typ := root.results[0].type, TensorType)
                or typ.element_type not in (bf16, Float8E4M3FNType(), i32)
                or len(typ.get_shape()) != 2):
            continue
        try:
            _, members, body = computation(root, positions)
            decoded = recognize(body.block)
        except InterfaceError:
            continue
        for name in mappings:
            lane = complete(design, name, decoded)
            try:
                mapping(design, name, lane)
            except InterfaceError:
                continue
            matches.append({"ops": [positions[op] for op in members], "mapping": name,
                            "exit": str(typ.element_type),
                            "parameters": {"elementwise": asdict(lane) | {"shape": list(lane.shape)}},
                            "original_sites": list(dict.fromkeys(attr.data for op in members
                                if (attr := op.attributes.get("prov.region_id")) is not None))})
            if len(matches) == limit:
                return matches
    return matches


def preserved(function, designs, supports_region):
    """Keep exact candidate boundaries visible to the subsequent placement search."""
    if not designs:
        return set()
    ops = tuple(function.body.block.ops)
    return {id(ops[i]) for design in designs for region in regions(design, ops)
            if supports_region is None or supports_region(region) for i in region["ops"]}
