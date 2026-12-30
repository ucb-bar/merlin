"""Simplify host reads and copies through tensor and buffer views."""

from xdsl.dialects import arith, builtin, memref, tensor
from xdsl.dialects.linalg.ops import CopyOp, GenericOp, TransposeOp, YieldOp
from xdsl.ir import Operation, SSAValue
from xdsl.ir.affine import AffineMap, AffineConstantExpr, AffineDimExpr
from xdsl.rewriter import Rewriter


def lower_pitched_copies(function: Operation) -> int:
    """Expose fixed row strides to LLVM before distinct allocations become arena views."""
    count = 0
    for op in list(function.walk()):
        if not isinstance(op, memref.CopyOp):
            continue
        src, dst = op.source, op.destination
        shape = src.type.get_shape()
        if len(shape) < 2 or any(n < 1 for n in shape) or shape != dst.type.get_shape():
            continue
        # Each row is contiguous. At least one operand has a gap between rows.
        strides = [v.type.get_strides() for v in (src, dst)]
        if any(s is None or s[-1] != 1 or any(x is None or x < 1 for x in s) for s in strides):
            continue
        if not any(s[-2] > shape[-1] for s in strides):
            continue
        owners = [v.owner.source.owner if isinstance(v.owner, memref.SubviewOp) else v.owner
                  for v in (src, dst)]
        if owners[0] is owners[1] or not all(isinstance(owner, memref.AllocOp) for owner in owners):
            continue
        Rewriter.replace_op(op, CopyOp([src], [dst], res=[]))
        count += 1
    return count


def _copy(op: object) -> tuple[SSAValue, AffineMap] | None:
    """Only a pure parallel copy with a canonical output can be bypassed."""
    if not isinstance(op, GenericOp) or op.library_call or len(op.inputs) != 1 or len(op.results) != 1:
        return None
    if len(op.outputs) != 1 or not all(isinstance(v.type, builtin.TensorType) for v in op.operands):
        return None
    block = op.body.block
    if (not isinstance(block.first_op, YieldOp) or block.first_op is not block.last_op
            or tuple(block.first_op.operands) != (block.args[0],)
            or any(it.data.value != "parallel" for it in op.iterator_types)):
        return None
    read, write = (attr.data for attr in op.indexing_maps)
    if read.num_symbols or write != AffineMap.identity(read.num_dims):
        return None
    return op.inputs[0], read


def _unpermute(value: SSAValue, indices: tuple[SSAValue, ...]) -> tuple[SSAValue, tuple[SSAValue, ...]]:
    op = value.owner
    if isinstance(op, TransposeOp):
        order = tuple(op.permutation.get_values())
        return op.operands[0], tuple(indices[order.index(i)] for i in range(len(order)))
    if (copy := _copy(op)) is not None:
        source, read = copy
        if read.is_projected_permutation() and len(read.results) == len(indices):
            return source, tuple(indices[dim.position] for dim in read.results)
    return value, indices


def _repeat(value: SSAValue) -> tuple[SSAValue, int, int] | None:
    expand = value.owner
    if not isinstance(expand, tensor.ExpandShapeOp):
        return None
    collapse = expand.src.owner
    if not isinstance(collapse, tensor.CollapseShapeOp):
        return None
    copy = _copy(collapse.src.owner)
    if copy is None:
        return None
    source, read = copy
    before, tiled, after = (v.type.get_shape() for v in (source, collapse.src, value))
    if (len(before) != len(tiled) or len(after) + 1 != len(tiled)
            or any(extent < 1 for extent in (*before, *tiled, *after)) or read.num_dims != len(tiled)):
        return None
    changed = [i for i, (a, b) in enumerate(zip(before, tiled)) if a != b]
    if len(changed) != 1 or (axis := changed[0]) == 0 or before[axis] != 1:
        return None
    expected = tuple(AffineConstantExpr(0) if i == axis else AffineDimExpr(i) for i in range(len(tiled)))
    merged = tiled[:axis - 1] + (tiled[axis - 1] * tiled[axis],) + tiled[axis + 1:]
    if read.results != expected or after != merged:
        return None
    return source, axis, tiled[axis]


def fold_repeated_reads(function: Operation) -> int:
    """Read (i // repeat, 0) from the source, preserving all other consumers."""
    count = 0
    for op in tuple(function.walk()):
        if not isinstance(op, tensor.ExtractOp):
            continue
        view, indices = _unpermute(op.tensor, tuple(op.indices))
        if (repeat := _repeat(view)) is None:
            continue
        source, axis, factor = repeat
        zero = arith.ConstantOp.from_int_and_width(0, builtin.IndexType())
        divisor = arith.ConstantOp.from_int_and_width(factor, builtin.IndexType())
        group = arith.DivUIOp(indices[axis - 1], divisor)
        original = (*indices[:axis - 1], group.result, zero.result, *indices[axis:])
        load = tensor.ExtractOp(source, original, op.results[0].type)
        Rewriter.replace_op(op, [zero, divisor, group, load])
        count += 1
    return count
