"""Identify residual additions, ReLU boundaries and their dependency slices in prepared SSA."""

import math
from dataclasses import dataclass

from . import ir


@dataclass
class Residual:
    """One residual block of a prepared program: top-level ops ``start``..``end`` (the ReLU after the add)."""

    program: str
    index: int  # which residual block of the program, in program order
    start: int
    end: int
    shortcut: str  # "identity" or "projection"
    shape: tuple[int, ...]  # the block output's
    macs: int


def producer(value):
    """The op that defines ``value``; None for a block argument."""
    return getattr(value, "op", None)


def is_relu(op) -> bool:
    """``max(x, 0)`` on f32 as ``prepare`` writes it: one input, ``cmpf olt x, 0`` and a select."""
    if op is None or op.name != "linalg.generic" or len(op.operands) != 2:
        return False
    names = [inner.name for inner in op.body.block.ops]
    return names == ["arith.constant", "arith.cmpf", "arith.select", "linalg.yield"]


def is_residual_add(op) -> bool:
    """An f32 ``linalg.generic`` adding two same-shaped tensors, both read in full (not a broadcast bias)."""
    if op.name != "linalg.generic" or len(op.operands) != 3:
        return False
    names = [inner.name for inner in op.body.block.ops]
    if names != ["arith.addf", "linalg.yield"]:
        return False
    shapes = [tuple(v.type.get_shape()) for v in op.operands]
    if len(set(shapes)) != 1 or ir.element_type(op.results[0].type) != "f32":
        return False
    maps = [str(m.data) for m in op.properties["indexing_maps"].data]
    return len(set(maps)) == 1


def _quantized_source(value):
    """The f32 tensor a projection branch quantizes: walk back along first operands to the int8 conversion."""
    op = producer(value)
    for _ in range(64):
        if op is None:
            return None
        if op.name == "linalg.generic" and ir.element_type(op.results[0].type) == "i8" and op.operands \
                and ir.element_type(op.operands[0].type) == "f32":  # fmt: skip
            return op.operands[0]
        op = producer(op.operands[0]) if op.operands else None
    return None


def residuals(module, program: str) -> list[Residual]:
    """Every residual block of a prepared program, in program order."""
    ops = list(ir.entry_function(module).body.block.ops)
    position = {id(op): i for i, op in enumerate(ops)}
    users: dict[int, list] = {}
    for op in ops:
        for v in op.operands:
            users.setdefault(id(v), []).append(op)
    found = []
    for op in ops:
        if not is_residual_add(op):
            continue
        after = users.get(id(op.results[0]), [])
        if len(after) != 1 or not is_relu(after[0]):
            continue
        relu = after[0]
        main, skip = op.operands[0], op.operands[1]
        # An identity shortcut reads the previous block's output (a ReLU) or the function's argument.
        direct = [v for v in (skip, main) if producer(v) is None or is_relu(producer(v))]
        shortcut, source = ("identity", direct[0]) if direct else ("projection", _quantized_source(skip))
        if source is None:
            continue
        origin = producer(source)
        start = position[id(origin)] + 1 if origin is not None else 0
        end = position[id(relu)]
        members = dependency_slice(relu, start, position)
        macs = sum(_macs(ops[i]) for i in members)
        found.append(Residual(program, len(found), start, end, shortcut, tuple(relu.results[0].type.get_shape()), macs))
    return found


def _macs(op) -> int:
    if op.name == "linalg.generic" and ir.integer_contraction(op):
        lhs, rhs = (v.type.get_shape() for v in op.operands[:2])
        return math.prod(lhs) * rhs[-1]
    return 0


def dependency_slice(end_op, start: int, position: dict[int, int]) -> list[int]:
    """Indices of the top-level ops ``end_op`` depends on from ``start`` on, in program order."""
    seen, todo = set(), [end_op]
    while todo:
        op = todo.pop()
        index = position.get(id(op))
        if index is None or index < start or index in seen:
            continue
        seen.add(index)
        for inner in op.walk():
            for v in inner.operands:
                source = producer(v)
                if source is not None and id(source) in position:
                    todo.append(source)
    return sorted(seen)
