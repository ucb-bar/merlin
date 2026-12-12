"""Prove metadata-only forwarding at the borrowed-pointer ABI."""

from collections import defaultdict
from math import prod

from xdsl.dialects.arith import ConstantOp
from xdsl.dialects.builtin import IntegerAttr, NoneAttr, TensorType
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.dialects.tensor import CollapseShapeOp, EmptyOp, ExpandShapeOp, ExtractOp, ExtractSliceOp, FromElementsOp
from xdsl.ir.affine import AffineExpr, AffineMap

from .abi import CTYPES
from .view_map import bounded_map, dense_strides


_RESHAPES = {
    "aten.view.default", "aten.reshape.default", "aten.flatten.using_ints", "aten.unsqueeze.default",
}


def _dense_type(typ):
    return (isinstance(typ, TensorType) and isinstance(typ.encoding, NoneAttr)
            and str(typ.element_type) in CTYPES and all(n > 0 for n in typ.get_shape()))


def _reassociates(groups, collapsed, expanded):
    axes = tuple(tuple(axis.value.data for axis in group) for group in groups)
    return (len(axes) == len(collapsed) and all(axes)
            and tuple(axis for group in axes for axis in group) == tuple(range(len(expanded)))
            and all(prod(expanded[axis] for axis in group) == size
                    for group, size in zip(axes, collapsed, strict=True)))


def _yields_input(op, result, rank):
    init, body = op.outputs[0], op.body.block
    return (isinstance(init.owner, EmptyOp) and not init.owner.operands and init.has_one_use()
            and op.library_call is None and init.type == result and len(op.iterator_types) == rank
            and all(it.data.value == "parallel" for it in op.iterator_types)
            and len(body.args) == 2 and isinstance(body.first_op, YieldOp) and body.first_op is body.last_op
            and tuple(body.first_op.operands) == (body.args[0],))


def _identity_expand(op, shape):
    rank = len(shape)
    if not _yields_input(op, op.results[0].type, rank):
        return False
    source_map, output_map = (attr.data for attr in op.indexing_maps)
    return (
        output_map == AffineMap.identity(rank)
        and source_map.num_dims == rank and source_map.num_symbols == 0
        and len(source_map.results) == rank
        and all(expr == AffineExpr.dimension(axis) or (extent == 1 and expr == AffineExpr.constant(0))
                for axis, (extent, expr) in enumerate(zip(shape, source_map.results, strict=True)))
    )


def _scalar_view_input(op):
    if not isinstance(op, FromElementsOp) or len(op.operands) != 1:
        return None
    scalar = op.operands[0]
    extract = scalar.owner
    if not isinstance(extract, ExtractOp) or not scalar.has_one_use():
        return None
    constants = []
    for index in extract.indices:
        constant = index.owner
        if (not isinstance(constant, ConstantOp) or not isinstance(constant.value, IntegerAttr)
                or constant.value.value.data != 0 or not index.has_one_use()):
            return None
        constants.append(constant)
    if len(extract.indices) != len(extract.tensor.type.get_shape()):
        return None
    return extract.tensor, (*constants, extract)


def _view_input(op):
    if len(op.results) != 1 or not op.operands:
        return None
    aten = getattr(op.attributes.get("prov.aten"), "data", None)
    scalar_view = _scalar_view_input(op) if aten in _RESHAPES else None
    source = (scalar_view[0] if scalar_view else op.operands[0]).type
    result = op.results[0].type
    if not (_dense_type(source) and _dense_type(result) and source.element_type == result.element_type):
        return None
    before, after = source.get_shape(), result.get_shape()
    if prod(before) != prod(after):
        return None

    if scalar_view and (not before or not after) and op.operands[0].type == source.element_type:
        return scalar_view
    if aten in _RESHAPES and len(op.operands) == 1:
        if isinstance(op, CollapseShapeOp) and _reassociates(op.reassociation, after, before):
            return op.operands[0], ()
        if (isinstance(op, ExpandShapeOp) and tuple(op.static_output_shape.get_values()) == after
                and _reassociates(op.reassociation, before, after)):
            return op.operands[0], ()
    if aten == "aten.slice.Tensor" and isinstance(op, ExtractSliceOp) and len(op.operands) == 1:
        if (before == after == tuple(op.static_sizes.get_values())
                and tuple(op.static_offsets.get_values()) == (0,) * len(before)
                and tuple(op.static_strides.get_values()) == (1,) * len(before)):
            return op.source, ()
    if (aten in {"aten.expand.default", "aten.expand_as.default"} and isinstance(op, GenericOp)
            and len(op.inputs) == len(op.outputs) == 1 and len(op.indexing_maps) == 2
            and before == after and _identity_expand(op, before)):
        return op.inputs[0], (op.outputs[0].owner,)
    return None


def _reshape_strides(op, before, after, strides):
    groups = op.reassociation
    if isinstance(op, ExpandShapeOp):
        if (tuple(op.static_output_shape.get_values()) != after or not _reassociates(groups, before, after)):
            return None
        return tuple(step * inner for group, step in zip(groups, strides, strict=True)
                     for inner in dense_strides(tuple(after[axis.value.data] for axis in group)))

    if not _reassociates(groups, after, before):
        return None
    collapsed = []
    for group in groups:
        axes = tuple(axis.value.data for axis in group if before[axis.value.data] > 1)
        step = strides[axes[-1]] if axes else 0
        for axis in reversed(axes):
            if strides[axis] != step:
                return None
            step *= before[axis]
        collapsed.append(strides[axes[-1]] if axes else 0)
    return tuple(collapsed)


def _affine_view(op, strides):
    source, result = op.operands[0].type, op.results[0].type
    if not (_dense_type(source) and _dense_type(result) and source.element_type == result.element_type):
        return None
    before, after = source.get_shape(), result.get_shape()
    aten = getattr(op.attributes.get("prov.aten"), "data", None)

    if (aten in _RESHAPES | {"aten.select.int"} and len(op.operands) == 1
            and isinstance(op, (CollapseShapeOp, ExpandShapeOp))):
        if (mapped := _reshape_strides(op, before, after, strides)) is not None:
            return 0, mapped, ()
    if (aten in {"aten.slice.Tensor", "aten.select.int", "aten.split_with_sizes.default"}
            and isinstance(op, ExtractSliceOp) and len(op.operands) == 1):
        offsets = tuple(op.static_offsets.get_values())
        substeps = tuple(op.static_strides.get_values())
        if (tuple(op.static_sizes.get_values()) == after and len(before) == len(offsets) == len(substeps) == len(after)
                and all(0 <= start and step > 0 and start + (need - 1) * step < size
                        for start, need, step, size in zip(offsets, after, substeps, before, strict=True))):
            offset = sum(start * step for start, step in zip(offsets, strides, strict=True))
            return offset, tuple(outer * inner for outer, inner in zip(strides, substeps, strict=True)), ()
    if (aten in {"aten.expand.default", "aten.expand_as.default"} and isinstance(op, GenericOp)
            and len(op.inputs) == len(op.outputs) == 1 and len(op.indexing_maps) == 2):
        source_map, output_map = (attr.data for attr in op.indexing_maps)
        rank = len(after)
        if (rank < len(before) or len(source_map.results) != len(before) or source_map.num_dims != rank
                or source_map.num_symbols or output_map != AffineMap.identity(rank)
                or not _yields_input(op, result, rank)):
            return None
        mapped = [0] * rank
        for axis, (size, expr, step) in enumerate(zip(before, source_map.results, strides, strict=True),
                                                 start=rank - len(before)):
            if expr == AffineExpr.dimension(axis) and size == after[axis]:
                mapped[axis] = step
            elif size != 1 or expr != AffineExpr.constant(0):
                return None
        return 0, tuple(mapped), (op.outputs[0].owner,)
    return None


def forward_affine_views(commands, returns, slots, nodes, accepts):
    """Forward checked element maps accepted by every remaining backend reader.

    accepts(reader, slot, base, offset, index_shape, strides) describes the backend's
    read-only operand ABI. The reader borrows the storage of the base, a device result
    or a graph input, starting at the view's first element. Strides are in index_shape
    order. Reshapes preserve the flat element order even when their output axes cannot
    express the input's strides.

    The backend supplies the placed commands of its dense ABI. Device calls borrow
    their inputs read-only and write separate SSA output buffers. Host outlines also
    borrow their inputs read-only, and no command writes a graph input. Under that
    contract no reader can write the base while Merlin extends its lifetime to the
    last reader of any admitted alias.
    """
    producers = {slot: row for row in commands for slot in row["writes"]}
    readers = defaultdict(list)
    for row in commands:
        for slot in row["reads"]:
            readers[slot].append(row)

    by_value = {value: slot for slot, value in slots.items()}
    by_key = {op: key for key, op in nodes.items()}
    rows_by_key = {row["key"]: row for row in commands}
    candidates = {}
    for row in commands:
        if row["target"] != "host" or row["intrinsic"] or len(row["writes"]) != 1:
            continue
        op = nodes[row["key"]]
        if len(op.results) != 1 or not op.operands or not _dense_type(op.results[0].type):
            continue
        dense = _view_input(op)
        source = dense[0] if dense else op.operands[0]
        source_slot = by_value.get(source)
        if source_slot is None:
            continue
        producer = producers.get(source_slot)
        if source_slot in candidates:
            _, base, offset, index_shape, strides, _ = candidates[source_slot]
        elif (producer is None or producer["target"] == "device") and _dense_type(source.type):
            index_shape = source.type.get_shape()
            base, offset, strides = source_slot, 0, dense_strides(index_shape)
        else:
            continue
        result, = row["writes"]
        shape = op.results[0].type.get_shape()
        if index_shape != source.type.get_shape():
            if dense is None or not isinstance(op, (CollapseShapeOp, ExpandShapeOp)):
                continue
            delta, mapped, dead = 0, strides, dense[1]
            if tuple(n for n in index_shape if n != 1) == tuple(n for n in shape if n != 1):
                live_steps = iter(step for size, step in zip(index_shape, strides, strict=True) if size != 1)
                mapped = tuple(next(live_steps) if size != 1 else 0 for size in shape)
                index_shape = shape
        elif dense and strides == dense_strides(index_shape):
            delta, mapped, dead = 0, dense_strides(shape), dense[1]
            index_shape = shape
        elif (match := _affine_view(op, strides)) is not None:
            delta, mapped, dead = match
            index_shape = shape
        elif dense and isinstance(op, CollapseShapeOp):
            # A proved reshape keeps flat order. Preserve the expanded index
            # domain when collapsing it would lose a repeated or strided axis.
            delta, mapped, dead = 0, strides, dense[1]
        else:
            continue
        helper_keys = [by_key.get(helper) for helper in dead]
        if any(key not in rows_by_key or rows_by_key[key]["target"] != "host" for key in helper_keys):
            continue
        if (source_slot not in row["reads"]
                and not any(source_slot in rows_by_key[key]["reads"] for key in helper_keys)):
            continue
        mapped = tuple(step if size > 1 else 0 for size, step in zip(index_shape, mapped, strict=True))
        offset += delta
        if bounded_map(index_shape, prod(slots[base].type.get_shape()), offset, mapped):
            candidates[result] = row["key"], base, offset, index_shape, mapped, helper_keys

    # Work backwards so a host or public reader blocks the whole upstream chain.
    public = set(returns)
    alias, dropped = {}, set()
    for slot, (key, base, offset, index_shape, strides, helpers) in reversed(candidates.items()):
        uses = readers[slot]
        if slot in public or not uses:
            continue
        if any(row["key"] not in dropped
               and (row["target"] != "device" or not accepts(row, slot, base, offset, index_shape, strides))
               for row in uses):
            continue
        alias[slot] = {"base": base, "offset": offset, "strides": list(strides)}
        if index_shape != slots[slot].type.get_shape():
            alias[slot]["shape"] = list(index_shape)
        dropped.add(key)
        dropped.update(helpers)
    return [row for row in commands if row["key"] not in dropped], alias
