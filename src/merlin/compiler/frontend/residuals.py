"""Identify residual additions, ReLU boundaries and their dependency slices in prepared SSA.

A residual block ends in ``f32``, at the ReLU that reads the sum of its branches, or in ``i8``:
both branches widen to ``i32``, add, clamp and narrow, and the clamp is also the ReLU.
"""

import math
from dataclasses import dataclass

from . import ir


@dataclass
class Residual:
    """One residual block of a prepared program: top-level ops ``start``..``end``.

    ``end`` is the ReLU after the add, or the op that narrows an integer sum."""

    program: str
    index: int  # which residual block of the program, in program order
    start: int
    end: int
    shortcut: str  # "identity" or "projection"
    shape: tuple[int, ...]  # the block output's
    macs: int
    add: int  # the op that sums the branches


#: Ops that rearrange or pad a tensor without changing the elements they keep.
LAYOUT = ("linalg.transpose", "tensor.collapse_shape", "tensor.expand_shape", "tensor.extract_slice",
          "tensor.insert_slice", "tensor.concat")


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


def _scalar_ops(op) -> list[str]:
    return [inner.name for inner in op.body.block.ops] if op is not None and op.name == "linalg.generic" else []


def _widened(value):
    """The i8 tensor that ``value`` sign-extends to i32."""
    op = producer(value)
    if _scalar_ops(op) == ["arith.extsi", "linalg.yield"] and ir.element_type(op.operands[0].type) == "i8":
        return op.operands[0]
    return None


def _narrowed(add, users):
    """The op that narrows an integer sum to i8, past an added constant and the clamp."""
    value = add.results[0]
    for _ in range(3):
        after = users.get(id(value), [])
        if len(after) != 1:
            return None
        op, names = after[0], _scalar_ops(after[0])
        if names == ["arith.trunci", "linalg.yield"] and ir.element_type(op.results[0].type) == "i8":
            return op
        if set(names) - {"arith.addi", "arith.constant", "arith.cmpi", "arith.select", "arith.maxsi", "arith.minsi",
                         "linalg.yield"} or not names:
            return None
        value = op.results[0]
    return None


def _projected_source(value):
    """The tensor read by the convolution that ends in ``value``, before that convolution's layout."""
    op, contracted = producer(value), False
    for _ in range(64):
        if op is None or not op.operands:
            return None
        if contracted and op.name not in LAYOUT:
            return op.results[0]
        contracted |= ir.integer_contraction(op)
        value = op.operands[0]
        op = producer(value)
        if op is None and contracted:
            return value
    return None


def _reads(value, source, position) -> bool:
    """Whether ``value`` is computed from ``source``."""
    first = position.get(id(producer(source)), -1)
    seen, todo = set(), [value]
    while todo:
        current = todo.pop()
        if current is source:
            return True
        op = producer(current)
        if op is not None and id(op) not in seen and position.get(id(op), -1) > first:
            seen.add(id(op))
            todo.extend(op.operands)
    return False


def _integer_block(add, users, position):
    """The start value, shortcut kind and last op of a block that sums its branches in i32."""
    if _scalar_ops(add) != ["arith.addi", "linalg.yield"] or len(add.operands) != 3:
        return None
    branches = [_widened(value) for value in add.operands[:2]]
    if None in branches or branches[0].type != branches[1].type or (end := _narrowed(add, users)) is None:
        return None
    # An identity shortcut is a value the other branch is computed from.
    for skip, main in (branches, branches[::-1]):
        if _reads(main, skip, position):
            return skip, "identity", end
    sources = [_projected_source(value) for value in branches]
    if None in sources:
        return None
    # The shortcut's convolution reads the block's input; the main branch's last one reads a later value.
    return min(sources, key=lambda v: position.get(id(producer(v)), -1)), "projection", end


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
        if integer := _integer_block(op, users, position):
            source, shortcut, last = integer
        elif is_residual_add(op):
            after = users.get(id(op.results[0]), [])
            if len(after) != 1 or not is_relu(after[0]):
                continue
            last = after[0]
            main, skip = op.operands[0], op.operands[1]
            # An identity shortcut reads the previous block's output (a ReLU) or the function's argument.
            direct = [v for v in (skip, main) if producer(v) is None or is_relu(producer(v))]
            shortcut, source = ("identity", direct[0]) if direct else ("projection", _quantized_source(skip))
        else:
            continue
        if source is None:
            continue
        origin = producer(source)
        start = position[id(origin)] + 1 if origin is not None else 0
        members = dependency_slice(last, start, position)
        macs = sum(math.prod(ir.matrix_shape(ops[i])) for i in members
                   if ops[i].name == "linalg.generic" and ir.integer_contraction(ops[i]))
        found.append(Residual(program, len(found), start, position[id(last)], shortcut,
                              tuple(last.results[0].type.get_shape()), macs, position[id(op)]))
    return found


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
