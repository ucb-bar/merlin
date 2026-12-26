"""Discover non-product regions before pointwise fusion: strict BF16 lanes, saturating byte sums and byte pools."""

from dataclasses import asdict

from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import Float8E4M3FNType, TensorType, bf16, i8
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir import Block, Region

from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.elementwise import mapping, recognize


_SETUP = (arith.ConstantOp, tensor.SplatOp, tensor.EmptyOp)


def _dependencies(root):
    block = root.parent_block()
    members, setup, inputs = {root}, set(), {}
    pending = [(value, 0) for value in root.operands]
    windowed = any(kind.data.value == "reduction" for kind in root.iterator_types)
    seen = set()
    while pending:
        value, depth = pending.pop()
        owner = value.owner
        if value in seen:
            continue
        seen.add(value)
        if isinstance(owner, _SETUP):
            selected = setup
        elif windowed and isinstance(owner, tensor.InsertSliceOp):
            selected = members  # a pool pads its input
        elif isinstance(value.type, TensorType) and value.type.element_type in (bf16, i8):
            inputs[value] = None
            continue
        elif isinstance(owner, GenericOp):
            selected = members
        else:
            raise InterfaceError("elementwise region reads an unsupported operand")
        if depth >= 5 or owner.parent_block() is not block or owner is root or len(owner.results) != 1:
            raise InterfaceError("elementwise region is not local and bounded")
        selected.add(owner)
        pending.extend((operand, depth + 1) for operand in owner.operands)
    if not 1 <= len(inputs) <= 2 or any(use.operation not in members for op in members - {root}
                               for value in op.results for use in value.uses):
        raise InterfaceError("elementwise region needs one or two tensor inputs and private intermediate tensors")
    return tuple(inputs), members, setup


def computation(root, positions):
    """Clone the computation and its pure setup, binding its incoming tensors."""
    sources, members, setup = _dependencies(root)
    block = Block(arg_types=[source.type for source in sources])
    values = dict(zip(sources, block.args, strict=True))
    for op in sorted(members | setup, key=positions.__getitem__):
        if any(value not in values and not op.is_ancestor(value.owner)
               for nested in op.walk() for value in nested.operands):
            raise InterfaceError("elementwise region has a nested external capture")
        block.add_op(op.clone(values))
    block.add_op(func.ReturnOp(values[root.results[0]]))
    return sources, tuple(sorted(members, key=positions.__getitem__)), Region(block)


def regions(design, ops, *, limit=256):
    mappings = design.software.get("elementwise_mappings", {})
    if not mappings:
        return []
    positions = {op: index for index, op in enumerate(ops)}
    matches = []
    for root in ops:
        if (not isinstance(root, GenericOp) or len(root.results) != 1 or not root.results[0].uses
                or not isinstance(typ := root.results[0].type, TensorType)
                or typ.element_type not in (bf16, Float8E4M3FNType(), i8)
                or typ.element_type != i8 and len(typ.get_shape()) != 2):
            continue
        try:
            _, members, body = computation(root, positions)
            decoded = recognize(body.block)
        except InterfaceError:
            continue
        for name in mappings:
            try:
                mapping(design, name, decoded)
            except InterfaceError:
                continue
            matches.append({"ops": [positions[op] for op in members], "mapping": name,
                            "exit": str(typ.element_type),
                            "parameters": {"elementwise": asdict(decoded) | {"shape": list(decoded.shape)}},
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
