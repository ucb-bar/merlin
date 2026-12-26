"""Give the slices, inserts, concatenations and transposes of a program to a device with an operation for them.

A compiler asks for it by the name of the operation (:class:`merlin.contracts.isa.realize.MoveOffer`). It happens when everything
else is placed, so no other step can lose its place. A tensor with more axes is a matrix if the movement treats neighbouring axes as
one. Other movements stay on the host, and so do those of weights, which run once before the model.
"""

from __future__ import annotations

from math import prod

from xdsl.dialects import linalg, tensor
from xdsl.dialects.builtin import ArrayAttr, DenseArrayBase, StringAttr, TensorType, i64
from xdsl.ir import Region
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.common.placed_ir import entry_function
from merlin.compiler.interface.movement import INSERT, SLICE, TRANSPOSE, Move
from merlin.compiler.interface.operation import attributes
from merlin.compiler.normalize.reshape import kind_of, reshaped, shape_of
from merlin.compiler.normalize.weights import STORED
from merlin.compiler.placement.outlined import insert
from merlin.contracts.isa.realize import Device

SITE = "prov.region_id"


def _turned(shape, order):
    """The matrix that a transpose turns if neighbouring axes count as one, or None."""
    axes = [axis for axis in order if shape[axis] > 1]
    first = [axis for axis in sorted(axes) if axis < axes[0]]
    if not first or axes != sorted(axes)[len(first):] + first:
        return None
    rows = prod(shape[axis] for axis in first)
    return rows, prod(shape) // rows


def _joined(shape, offsets, part):
    """Some axes as one: its size, and where the part of it starts and how long it is. None if the part is in several pieces."""
    size, start, length = 1, 0, 1
    for whole, offset, taken in zip(shape, offsets, part, strict=True):
        if length > 1 and taken != whole:
            return None
        size, start, length = size * whole, start * whole + offset, length * taken
    return size, start, length


def _matrix(shape, offsets, part):
    """A part of a tensor as a part of a matrix: the shape of the matrix, the offsets, and the shape of the part, or None."""
    for split in reversed(range(max(len(shape), 1))):
        rows, columns = (_joined(shape[side], offsets[side], part[side]) for side in (slice(split), slice(split, None)))
        if rows and columns:
            return tuple(zip(rows, columns, strict=True))
    return None


def _part(op):
    """Where a slice or an insert is in the larger tensor, or None if the program computes it or skips numbers."""
    if op.offsets or op.sizes or op.strides or {*op.static_strides.get_values()} - {1}:
        return None
    return tuple(op.static_offsets.get_values()), tuple(op.static_sizes.get_values())


def _of_weights(entry):
    """The operations that read nothing but weights and constants."""
    block, rows = entry.body.block, entry.arg_attrs or ()
    known = {argument for argument, row in zip(block.args, rows) if (kind := row.data.get("prov.arg_kind")) and kind.data in STORED}
    found = set()
    for op in block.ops:
        reads = {value for inner in op.walk() for value in inner.operands if inner is op or not op.is_ancestor(value.owner)}
        if op.name.partition(".")[0] in ("arith", "linalg", "math", "tensor") and reads <= known:
            found.add(op)
            known.update(op.results)
    return found


class _Moves:
    def __init__(self, module, unit, offers):
        self.module, self.unit, self.offers, self.rows = module, unit, offers, []

    def visit(self, op):
        """The tensor that the device computes instead of the result of ``op``, or None."""
        self.point, self.site = InsertPoint.before(op), op.attributes.get(SITE)
        self.site = self.site.data if isinstance(self.site, StringAttr) else op.name
        if isinstance(op, linalg.TransposeOp):
            shape, order = shape_of(op.operands[0]), op.permutation.get_values()
            if (long := [axis for axis in order if shape[axis] > 1]) == sorted(long):
                return op.operands[0]
            matrix = _turned(shape, order)
            return self.call(TRANSPOSE, matrix, [op.operands[0]]) if matrix else None
        if isinstance(op, tensor.ExtractSliceOp) and (place := _part(op)):
            return self.part(SLICE, shape_of(op.source), *place, [op.source])
        if isinstance(op, tensor.InsertSliceOp) and (place := _part(op)):
            return self.part(INSERT, shape_of(op.dest), *place, [op.source, op.dest])
        if isinstance(op, tensor.ConcatOp):
            return self.concat(op)
        return None

    def concat(self, op):
        kind, axis = op.results[0].type, op.dim.value.data
        parts = [part for part in op.operands if prod(shape_of(part))]
        if len(parts) == 1:
            return parts[0]
        if not parts or (INSERT, str(kind.element_type)) not in self.offers:
            return None
        value, offset = self.add(tensor.EmptyOp([], kind)), 0
        for part in parts:
            offsets = tuple(offset if place == axis else 0 for place in range(len(kind.get_shape())))
            value = reshaped(self.add, self.part(INSERT, kind.get_shape(), offsets, shape_of(part), [part, value]), kind.get_shape())
            offset += shape_of(part)[axis]
        return value

    def part(self, kind, shape, offsets, part, values):
        matrix = _matrix(shape, offsets, part)
        return self.call(kind, matrix[0], values, *matrix[1:]) if matrix and shape != part else None

    def call(self, kind, shape, values, *more):
        offer = self.offers.get((kind, str(kind_of(values[0]))))
        if offer is None:
            return None
        step = Move(offer.operation, kind, shape, offer.element, *more)
        takes, gives = step.types()
        operands = [reshaped(self.add, value, one.get_shape()) for value, one in zip(values, takes, strict=True)]
        none = DenseArrayBase.from_list(i64, [])
        self.rows.append({"site": self.site, "unit": self.unit, **step.record()})
        return self.add(insert(self.module, operands, gives, lambda: Region(step.body()), {
            "unit": StringAttr(self.unit), "sites": ArrayAttr([]), "resident": none, "resident_results": none, **attributes(step)}))

    def add(self, op):
        Rewriter.insert_op(op, self.point)
        return op.results[0]


def select_moves(module, designs, admitted=None):
    """Replace the movements that these designs have operations for by calls, and describe each call. ``admitted(design, operation)``
    says which operations may be used."""
    rows, weights = [], _of_weights(entry_function(module))
    for design in designs:
        device = Device(design, lambda name, design=design, **more: admitted is None or admitted(design, name, **more))
        offers = {(kind, offer.element): offer for offer in device.moves for kind in offer.kinds}
        moves = _Moves(module, design.name, offers)
        for op in list(entry_function(module).body.block.ops) if offers else ():
            if op not in weights and (value := moves.visit(op)) is not None:
                result = op.results[0]
                result.replace_all_uses_with(reshaped(moves.add, value, result.type.get_shape()))
                Rewriter.erase_op(op)
        rows += moves.rows
    return rows


__all__ = ["select_moves"]
