"""The integers and the scale a capture already holds for one operand of a contraction.

A quantized capture states an operand as ``dequantize(codes, scale, zero point)`` followed, often, by
steps that only move elements. Dequantizing is elementwise, so those steps can be repeated on the
codes and the contraction can run on them. Quantizing the dequantized values again at run time is a
different computation: it replaces a calibrated scale by one read off the current input.

:func:`read` answers with the codes, or ``None`` when no dequantize is behind the operand, or raises
:class:`NotReusable` when one is and its codes cannot stand for the values exactly.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

from .quant_scope import reads_unsigned_codes, value_preserving_input

_RESHAPES = frozenset({"tensor.collapse_shape", "tensor.expand_shape", "tensor.cast"})
_PER_TENSOR = "quant_ext.dequantize_per_tensor"
_PER_CHANNEL = "quant_ext.dequantize_per_channel"
_MAX_STEPS = 16


class NotReusable(ValueError):
    """A dequantize feeds the operand, and its codes cannot replace the operand exactly."""


@dataclass
class Calibrated:
    """``operand[i] = (codes[i] - zero[i[axis]]) * scale[i[axis]]``, for signed ``i8`` codes."""

    codes: Any
    scale: Any
    #: The operand axis the scale and the zero point run over; ``None`` for one scalar of each.
    axis: int | None
    #: The zero point, or ``None`` when it is proved to be zero.
    zero: Any | None
    #: The ops that repeat the capture's movement on the codes, in order.
    ops: list = field(default_factory=list)
    #: The names of the capture's steps that were repeated.
    steps: tuple[str, ...] = ()


def _shape(value) -> list[int]:
    return [int(extent) for extent in value.type.get_shape()]


def _name(op) -> str:
    spelled = getattr(getattr(op, "op_name", None), "data", None)
    return spelled if spelled is not None else str(getattr(op, "name", ""))


def constant_integers(value) -> list[int] | None:
    """The integers of a constant, or of a tensor filled with one, else ``None``."""
    owner = getattr(value, "owner", None)
    if getattr(owner, "name", None) in ("tensor.splat", "linalg.fill") and owner.operands:
        owner = getattr(owner.operands[0], "owner", None)
    if getattr(owner, "name", None) != "arith.constant":
        return None
    attribute = owner.value
    data = getattr(getattr(attribute, "value", None), "data", None)
    if isinstance(data, int):
        return [data]
    values = getattr(attribute, "get_values", None)
    listed = list(values()) if callable(values) else []
    return listed if listed and all(isinstance(item, int) for item in listed) else None


def _is_zero(value, zero_arguments: Collection[int]) -> bool:
    from xdsl.ir import BlockArgument

    if isinstance(value, BlockArgument):
        return value.index in zero_arguments
    listed = constant_integers(value)
    return listed is not None and not any(listed)


def _axis_after(op, axis: int, before: list[int], after: list[int]) -> int:
    """Where ``axis`` of ``op``'s input sits in its result, if that axis is still indexed by itself."""
    if op.name == "tensor.cast":
        return axis
    if op.name == "linalg.transpose":
        return [int(v) for v in op.permutation.get_values()].index(axis)
    if op.name in _RESHAPES:
        groups = [[int(entry.value.data) for entry in group] for group in op.reassociation]
        if op.name == "tensor.collapse_shape":
            place = next(i for i, group in enumerate(groups) if axis in group)
            if after[place] == before[axis]:
                return place
        else:
            kept = [i for i in groups[axis] if after[i] == before[axis]]
            if kept and math.prod(after[i] for i in groups[axis]) == before[axis]:
                return kept[0]
    raise NotReusable(f"{op.name} splits or merges the axis the operand's scale runs over")


def _yields_its_input(op) -> bool:
    """A one-input ``linalg.generic`` that copies elements to other places and computes nothing."""
    if op.name != "linalg.generic" or len(op.inputs) != 1 or len(op.outputs) != 1 or len(op.results) != 1:
        return False
    if any("parallel" not in str(getattr(kind, "data", kind)).lower() for kind in op.iterator_types):
        return False
    block = op.body.blocks[0] if op.body.blocks else None
    ops = list(block.ops) if block is not None else []
    return len(ops) == 1 and len(ops[0].operands) == 1 and ops[0].operands[0] is block.args[0]


def _moves(op) -> bool:
    """Whether ``op`` only moves the elements of its first operand, all shapes being static."""
    from xdsl.dialects.builtin import TensorType

    if len(op.results) != 1 or not op.operands:
        return False
    types = (op.operands[0].type, op.results[0].type)
    if any(not isinstance(t, TensorType) or any(extent < 0 for extent in t.get_shape()) for t in types):
        return False
    if op.name in _RESHAPES | {"tensor.extract_slice"}:
        return len(op.operands) == 1
    return op.name in ("linalg.transpose", "tensor.insert_slice") or _yields_its_input(op)


def _repeat(op, codes, zero, ops: list):
    """``op`` on the codes instead of the dequantized values."""
    from xdsl.dialects import arith, tensor
    from xdsl.dialects.builtin import TensorType, i8
    from xdsl.dialects.linalg import ops as L
    from xdsl.ir import Block, Region

    out = TensorType(i8, _shape(op.results[0]))
    if op.name == "tensor.insert_slice":
        from merlin.common.mlir_query import op_name

        fill = getattr(op.operands[1], "owner", None)
        named = op_name(fill) if hasattr(fill, "operands") else ""
        value = getattr(fill.operands[0], "owner", None) if named in ("tensor.splat", "linalg.fill") else None
        padded_with = getattr(getattr(getattr(value, "value", None), "value", None), "data", None)
        listed = [0] if zero is None else constant_integers(zero)
        if padded_with != 0 or len(op.operands) != 2 or listed is None or len(set(listed)) != 1:
            raise NotReusable("the operand is padded with a value its codes are not proved to hold")
        code = arith.ConstantOp.from_int_and_width(listed[0], 8)
        base = tensor.SplatOp(code.results[0], [], out)
        ops += [code, base]
        operands = [codes, base.results[0]]
    elif op.name in ("linalg.transpose", "linalg.generic"):
        empty = tensor.EmptyOp((), out)
        ops.append(empty)
        if op.name == "linalg.transpose":
            ops.append(L.TransposeOp(codes, empty.results[0], op.permutation, out))
        else:
            body = Block(arg_types=[i8, i8])
            body.add_op(L.YieldOp(body.args[0]))
            ops.append(
                L.GenericOp((codes,), (empty.results[0],), Region(body), op.indexing_maps, op.iterator_types, (out,))
            )
        return ops[-1].results[0]
    else:
        operands = [codes]
    ops.append(
        type(op).create(
            operands=operands, result_types=[out], properties=dict(op.properties), attributes=dict(op.attributes)
        )
    )
    return ops[-1].results[0]


def _same_scalar(a, b) -> bool:
    """Whether two rank-0 tensors hold the same constant, or are one value."""
    if a is b:
        return True
    owners = [getattr(value, "owner", None) for value in (a, b)]
    constants = [
        getattr(owner.operands[0], "owner", None) if getattr(owner, "name", None) == "tensor.splat" else owner
        for owner in owners
    ]
    return all(getattr(op, "name", None) == "arith.constant" for op in constants) and (
        a.type == b.type and constants[0].value == constants[1].value
    )


def _read_concat(op, zero_arguments) -> Calibrated | None:
    """A concatenation of pieces that share one scalar scale and zero point."""
    from xdsl.dialects.builtin import TensorType, i8

    pieces = [read(value, zero_arguments) for value in op.operands]
    if any(piece is None for piece in pieces):
        return None
    first = pieces[0]
    for piece in pieces:
        zeros = (piece.zero, first.zero)
        if piece.axis is not None or not _same_scalar(piece.scale, first.scale):
            raise NotReusable("the operand concatenates pieces with scales of their own")
        if zeros != (None, None) and (None in zeros or not _same_scalar(*zeros)):
            raise NotReusable("the operand concatenates pieces with zero points of their own")
    joined = type(op).create(
        operands=[piece.codes for piece in pieces],
        result_types=[TensorType(i8, _shape(op.results[0]))],
        properties=dict(op.properties),
        attributes=dict(op.attributes),
    )
    ops = [step for piece in pieces for step in piece.ops]
    return Calibrated(joined.results[0], first.scale, None, first.zero, [*ops, joined], ("tensor.concat",))


def read(value, zero_arguments: Collection[int] = ()) -> Calibrated | None:
    """The codes behind ``value``, moved the way the capture moves them. Inserts nothing.

    ``zero_arguments`` are the arguments of the enclosing function known to hold only zeros; a zero
    point that is one of them, or a zero constant, is dropped.
    """
    from xdsl.dialects.builtin import TensorType, i8

    movement, current = [], value
    for _ in range(_MAX_STEPS):
        op = getattr(current, "owner", None)
        if not hasattr(op, "operands") or not isinstance(current.type, TensorType):
            return None
        kind = _name(op)
        if kind in (_PER_TENSOR, _PER_CHANNEL):
            break
        source = value_preserving_input(op)
        if source is not None:
            current = source
        elif op.name == "tensor.concat":
            found = _read_concat(op, zero_arguments)
            if found is None:
                return None
            return _moved(found, movement)
        elif _moves(op):
            movement.append(op)
            current = op.operands[0]
        else:
            return None
    else:
        return None
    codes, scale, zero = (*op.operands, None)[:3]
    if zero is not None and _is_zero(zero, zero_arguments):
        zero = None
    if reads_unsigned_codes(op):
        raise NotReusable("the operand's codes are unsigned")
    if not isinstance(codes.type, TensorType) or codes.type.element_type != i8:
        raise NotReusable("the operand's codes are not i8")
    axis = None
    if kind == _PER_CHANNEL:
        axis = int(op.properties.get("axis", op.attributes.get("axis")).value.data)
        axis += len(_shape(codes)) if axis < 0 else 0
    elif zero is not None and constant_integers(zero) is None:
        return None  # nothing says what this scalar zero point is; the operand is not calibrated for us
    return _moved(Calibrated(codes, scale, axis, zero), movement)


def _moved(found: Calibrated, movement: list) -> Calibrated:
    for op in reversed(movement):
        if found.axis is not None:
            if op.name not in _RESHAPES | {"linalg.transpose"}:
                raise NotReusable(f"{op.name} moves an operand whose scale runs over an axis")
            found.axis = _axis_after(op, found.axis, _shape(op.operands[0]), _shape(op.results[0]))
        found.codes = _repeat(op, found.codes, found.zero, found.ops)
        found.steps += (op.name,)
    return found


def zero_arguments(module, bundle_dir) -> frozenset[int]:
    """The arguments ``module`` uses as a zero point whose stored tensor holds only zeros.

    A capture passes a per-axis zero point as an argument, so the program alone does not say that a
    symmetric recipe left it at zero. The bundle's own weights file does.
    """
    import json
    from pathlib import Path

    from xdsl.ir import BlockArgument

    from .quant_hoist import weight_loader

    directory = Path(bundle_dir)
    manifest = directory / "weights.safetensors.manifest.json"
    wanted = {
        op.operands[2].index
        for op in module.walk()
        if _name(op) in (_PER_TENSOR, _PER_CHANNEL)
        and len(op.operands) > 2
        and isinstance(op.operands[2], BlockArgument)
    }
    if not wanted or not manifest.is_file() or not (directory / "weights.safetensors").is_file():
        return frozenset()
    load = weight_loader(directory, json.loads(manifest.read_text(encoding="utf-8")))
    stored = {index: load(index) for index in wanted}
    return frozenset(index for index, array in stored.items() if array is not None and not array.any())
