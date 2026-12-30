"""Write a host permute that is larger than the data cache in blocks, with upstream loop tiling."""

from dataclasses import replace
from math import prod
from pathlib import Path

from xdsl.dialects.builtin import FixedBitwidthType, MemRefType, NoneAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir.affine import AffineConstantExpr, AffineMap
from xdsl.traits import is_side_effect_free

from merlin.compiler.schedule.transform import apply_sequence


def _permute(op):
    """The loop extents, the loops of each operand from outer to inner, and the element bytes of a static permute."""
    if (not isinstance(op, GenericOp) or len(op.operands) != 2 or len(op.outputs) != 1
            or not all(isinstance(value.type, MemRefType) for value in op.operands)
            or not isinstance(op.inputs[0].type.element_type, FixedBitwidthType)
            or any(kind.data.value != "parallel" for kind in op.iterator_types)):
        return None
    body = op.body.block
    if not isinstance(body.first_op, YieldOp) or tuple(body.first_op.operands) != (body.args[0],):
        return None
    maps = [attribute.data for attribute in op.indexing_maps]
    if any(not mapping.is_projected_permutation() or len(mapping.results) != mapping.num_dims for mapping in maps):
        return None
    orders = [[result.position for result in mapping.results] for mapping in maps]
    extents = dict(zip(orders[1], op.outputs[0].type.get_shape(), strict=True))
    return [extents[loop] for loop in range(len(extents))], orders, op.inputs[0].type.element_type.size


def block_sizes(extents, orders, width, cache):
    """Tile sizes under which one block covers whole cache lines of both operands, or None to keep the loops.

    Each operand asks for the loops that run along one of its lines, and every other loop moves outside the block.
    None means that a block does not fit the cache, or that no line leaves the cache between two uses as it is.
    """
    if not extents or any(extent < 1 for extent in extents) or not 0 < width <= cache.line_bytes:
        return None
    lines = []  # for each operand, how far one of its lines reaches along each loop
    for order in orders:
        left, line = cache.line_bytes // width, [1] * len(extents)
        for loop in reversed(order):
            line[loop] = min(left, extents[loop])
            left = -(-left // extents[loop])
        lines.append(line)

    def fits(box):
        return sum(prod(-(-size // reach) for size, reach in zip(box, line, strict=True))
                   for line in lines) * cache.line_bytes <= cache.bytes

    # The loops inside the outermost one along a line run between two uses of that line.
    outer = [next((loop for loop, reach in enumerate(line) if reach > 1), len(extents) - 1) for line in lines]
    sizes = [max(reach) for reach in zip(*lines, strict=True)]
    if not fits(sizes) or all(fits([1] * (loop + 1) + extents[loop + 1:]) for loop in outer):
        return None
    return [0 if size == extent else size for size, extent in zip(sizes, extents, strict=True)]


def _fused_permute(op, cache):
    """One permuted input plus small broadcasts, after tensor fusion and bufferization.

    Reorder only a pointwise body that reads its inputs and overwrites every
    output element. Reserve cache lines for the broadcast operands first.
    """
    if (not isinstance(op, GenericOp) or op.library_call or len(op.outputs) != 1 or len(op.inputs) < 2
            or op.outputs[0] in op.inputs
            or any(kind.data.value != "parallel" for kind in op.iterator_types)
            or not all(isinstance(v.type, MemRefType) and isinstance(v.type.layout, NoneAttr)
                       and isinstance(v.type.element_type, FixedBitwidthType)
                       for v in op.operands)):
        return None
    body = op.body.block
    if body.args[-1].uses or any(inner.regions or not is_side_effect_free(inner) for inner in body.ops):
        return None
    output = op.outputs[0].type
    shape = output.get_shape()
    identity = AffineMap.identity(len(shape))
    if op.indexing_maps.data[-1].data != identity or any(n <= 0 for n in shape):
        return None
    order = None
    reserved = 0
    for value, attr in zip(op.inputs, op.indexing_maps):
        mapping = attr.data
        dims = value.type.get_shape()
        if (not mapping.is_projected_permutation(allow_zero_in_results=True)
                or mapping.num_dims != len(shape)):
            return None
        expected = tuple(1 if isinstance(e, AffineConstantExpr) else shape[e.position] for e in mapping.results)
        if dims != expected:
            return None
        if len(dims) == len(shape) and mapping.is_projected_permutation():
            if order is not None or mapping == identity or value.type.element_type != output.element_type:
                return None
            order = [expr.position for expr in mapping.results]
        else:
            size = prod(dims) * value.type.element_type.size
            reserved += -(-size // cache.line_bytes) * cache.line_bytes
    if order is None or reserved >= cache.bytes:
        return None
    return block_sizes(list(shape), [order, list(range(len(shape)))], output.element_type.size,
                       replace(cache, bytes=cache.bytes - reserved))


def block_host_permutes(module, source: Path, directory: Path, cache, *, timeout, fused=False) -> tuple[Path, int]:
    """Tile the large permutes of a bufferized phase and return its new source and their number.

    The module is SOURCE as parsed. Only upstream MLIR rewrites the text, so dense constants keep their bits.
    """
    generics = [op for op in module.walk() if isinstance(op, GenericOp)]
    blocks = {}
    for index, op in enumerate(generics):
        move = _permute(op)
        sizes = block_sizes(*move, cache) if move else None
        if not move and fused:
            sizes = _fused_permute(op, cache)
        if sizes:
            blocks[index] = sizes
    if not blocks:
        return source, 0
    handle = "!transform.any_op"
    each = ", ".join([handle] * len(generics))
    lines = [f'    %all = transform.structured.match ops{{["linalg.generic"]}} in %root : ({handle}) -> {handle}',
             f"    %op:{len(generics)} = transform.split_handle %all : ({handle}) -> ({each})"]
    for index, sizes in blocks.items():
        loops = sum(size > 0 for size in sizes)
        lines.append(f"    %b{index}, %l{index}:{loops} = transform.structured.tile_using_for %op#{index}"
                     f" tile_sizes {sizes} : ({handle}) -> ({', '.join([handle] * (loops + 1))})")
    sequence = directory / "block_permutes.mlir"
    sequence.write_text("\n".join([
        "module attributes {transform.with_named_sequence} {",
        f"  transform.named_sequence @__transform_main(%root: {handle} {{transform.readonly}}) {{",
        *lines, "    transform.yield", "  }", "}", ""]))
    result = directory / "host-blocked.mlir"
    result.write_text(apply_sequence(source.read_text(), sequence, timeout=timeout))
    return result, len(blocks)
