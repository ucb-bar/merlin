"""Rewrite the static joins and slices of a host phase.

It then need not write a whole tensor to read or return parts of it.
"""

from functools import reduce

from xdsl.dialects.bufferization import MaterializeInDestinationOp
from xdsl.dialects.builtin import ArrayAttr, TensorType
from xdsl.dialects.tensor import CollapseShapeOp, ConcatOp, EmptyOp, ExpandShapeOp, ExtractSliceOp, InsertSliceOp
from xdsl.ir import Block, SSAValue
from xdsl.rewriter import InsertPoint, Rewriter


def _split_join(join: ConcatOp) -> None:
    """Insert each part of a static join into one empty tensor, as upstream's decompose_concat pattern does.

    That pattern drops the attributes of the join, and they name the captured operation that the phase computes.
    """
    if any(size < 0 for value in (*join.operands, join.result) for size in value.type.get_shape()):
        return
    empty = EmptyOp((), join.result.type)
    steps, axis, offset = [empty], join.dim.value.data, 0
    for part in join.inputs:
        shape = part.type.get_shape()
        offsets = [0] * len(shape)
        offsets[axis] = offset
        steps.append(InsertSliceOp.from_static_parameters(part, steps[-1].results[0], offsets, shape))
        steps[-1].attributes.update(join.attributes)
        offset += shape[axis]
    Rewriter.replace_op(join, steps)


def _slice_insert(insert: InsertSliceOp) -> list[InsertSliceOp]:
    """Read the slices of an insert from the two tensors that their elements come from, so no phase writes the whole result.

    Upstream's ExtractSliceOfPadTensorSwapPattern does this for a tensor.pad. It has no pass, and a pad arrives here as an
    insert into a splat. An insert with another reader stays, since its whole result is written anyway, and so does one with a
    slice in another block. Equal slices become one, or a tensor that is inserted twice would double them. The return value lists the inserts for slices that take
    elements from both tensors, since a slice can be sliced again.
    """
    cuts, places, equal, inserts = [use.operation for use in insert.result.uses], [], {}, []
    if not cuts or not all(isinstance(cut, ExtractSliceOp) and cut.parent is insert.parent for cut in cuts):
        return []
    for op, part in (insert, insert.source), *((cut, cut.result) for cut in cuts):
        offsets, sizes, strides = (values.get_values() for values in (op.static_offsets, op.static_sizes, op.static_strides))
        if op.offsets or op.sizes or op.strides or set(strides) != {1} or part.type != TensorType(part.type.element_type, sizes):
            return []
        places.append((offsets, sizes))
    (first, extent), *places = places
    for cut, place in zip(cuts, places, strict=True):
        equal.setdefault(place, []).append(cut)
    for (start, size), same in equal.items():
        cut, steps = reduce(lambda a, b: a if a.is_before_in_block(b) else b, same), []
        low = [max(pair) for pair in zip(start, first, strict=True)]
        shared = [min(a + n, b + m) - at for a, n, b, m, at in zip(start, size, first, extent, low, strict=True)]
        if min(shared) > 0:
            offsets = [at - b for at, b in zip(low, first, strict=True)]
            steps.append(ExtractSliceOp.from_static_parameters(insert.source, offsets, shared))
        if not steps or shared != list(size):
            # A slice of an empty tensor is a smaller one. The regular pipeline lacks upstream's fold, fold_tensor_empty.
            steps.append(EmptyOp((), cut.result.type) if isinstance(insert.dest.owner, EmptyOp)
                         else ExtractSliceOp.from_static_parameters(insert.dest, start, size))
        if len(steps) == 2:
            offsets = [at - a for at, a in zip(low, start, strict=True)]
            inserts.append(InsertSliceOp.from_static_parameters(*(op.results[0] for op in steps), offsets, shared))
            steps.append(inserts[-1])
        sites = dict.fromkeys(site for op in (*same, insert) for site in op.attributes.get("prov.original_sites", ()))
        for op in steps:
            op.attributes.update({**cut.attributes, **({"prov.original_sites": ArrayAttr(sites)} if sites else {})})
        for other in same:
            if other is not cut:
                Rewriter.replace_op(other, [], [cut.result])
        Rewriter.replace_op(cut, steps)
    Rewriter.erase_op(insert)
    return inserts


def _place_reshaped(result: SSAValue) -> SSAValue:
    """Join the parts of a reshaped result in the memory of that result.

    The pass eliminate-empty-tensors writes a part straight into the join that takes it, but it does not follow a
    reshape. So a join that is returned under another shape would be written once by itself and once as the result.
    The region returns the memory itself, and the copy of the reshaped join onto it folds after bufferization. A longer
    chain than a collapse and an expand can keep that copy, so it is left alone. A join with another reader keeps its
    own memory.
    """
    views, value, insert = [], result, None
    while len(views) < 2 and isinstance(value.owner, CollapseShapeOp | ExpandShapeOp):
        views.append(value.owner)
        value = value.owner.src
    while value.has_one_use() and isinstance(value.owner, InsertSliceOp):
        insert, value = value.owner, value.owner.dest
    shapes = [size for view in views for end in (view.src, view.result) for size in end.type.get_shape()]
    if not views or insert is None or not isinstance(value.owner, EmptyOp) or min(shapes) < 0:
        return result
    memory = EmptyOp((), result.type)
    steps = [memory]
    for view in views:
        place, shape = steps[-1].results[0], view.src.type
        if isinstance(view, CollapseShapeOp):
            steps.append(ExpandShapeOp(place, [], view.reassociation, shape.get_shape(), shape))
        else:
            steps.append(CollapseShapeOp.build(operands=[place], result_types=[shape],
                                               properties={"reassociation": view.reassociation}))
    Rewriter.insert_op(steps, InsertPoint.before(insert))
    insert.operands[1] = steps[-1].results[0]
    place = MaterializeInDestinationOp.build(operands=[result, memory.results[0]], result_types=[[result.type]])
    Rewriter.insert_op(place, InsertPoint.after(views[0]))
    return place.results[0]


def simplify_host_slices(block: Block) -> None:
    """Split the static joins of a phase, read slices of an insert from its two tensors, and place reshaped results."""
    for op in list(block.ops):
        if isinstance(op, ConcatOp):
            _split_join(op)
    inserts = [op for op in block.ops if isinstance(op, InsertSliceOp)]
    while inserts:
        inserts += _slice_insert(inserts.pop())
    block.last_op.operands = [_place_reshaped(result) for result in block.last_op.operands]
