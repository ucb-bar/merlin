"""Schedule ``clamp(a + b + offset)`` of two byte tensors on a unit whose loads can add.

A load widens bytes and sets or adds to rows of the partial-sum memory, and a store narrows them again, so the
unit's array is not needed. The tensors are read as one line of bytes: the sum is the same in every layout they share.

Transfer width and readout order are independent choices. Interleaving starts
each store as soon as its rows are ready. Staging issues all additions for one
resident part before any stores. A drained part also completes its writes
before the next part reuses the same rows. Separate read and write phases
additionally wait for the last addition before issuing the first store.

    for each part of the tensors that fits the memory:
        load a, setting the rows          with an offset, set the rows to it and add a later
        fence                             only where the data mover may finish loads in any order
        load b, adding to them; store
"""

from __future__ import annotations

from math import prod

from merlin.compiler.schedule.commands.ir import DTYPE_BYTES, Call, CommandSchedule, Ptr, TensorArg, as_expr
from merlin.compiler.target.systolic.dense.products import ScheduleRefused, resolve
from merlin.compiler.target.systolic.dense.windows import Loops, cut


def _call(name, host=None, **values):
    host = () if host is None else (("host", Ptr(*host)),)
    return Call(name, (*((key, as_expr(value)) for key, value in values.items()), *host))


def plan_sum(shape, design, *, offset: int = 0, name: str = "sum", storage: str | None = None,
             transfer_tiles: int | None = None, relu: bool = False, readout: str = "interleave") -> CommandSchedule:
    """Plan the sum of two signed byte tensors of ``shape`` and ``offset``, saturated to bytes."""
    unit, (mover,), loops = resolve(design), design.software["transfers"].values(), Loops()
    if storage not in (None, unit.sums) or (unit.operand_bytes, unit.sum_bytes) != (DTYPE_BYTES["i8"], DTYPE_BYTES["i32"]):
        raise ScheduleRefused(f"{unit.mapping} does not add bytes into 32-bit sums")
    m, _, n = unit.tile
    maximum = min(unit.wide, unit.wide_store, unit.sum_rows // m)
    wide = maximum if transfer_tiles is None else transfer_tiles
    if type(wide) is not int or not 1 <= wide <= maximum:
        raise ScheduleRefused(f"sum transfers require between 1 and {maximum} tiles")
    if readout not in ("interleave", "stage", "drain", "separate"):
        raise ScheduleRefused("sum readout must interleave, stage, drain or separate")
    line, held = n * wide, unit.sum_rows // (m * wide) * m * n * wide

    def part(first, size):
        def each(commands):
            """``commands`` for every ``m`` lines from ``first`` on; the last may be fewer, and end in a short one."""
            for tile, times, count in cut(size, m * line):
                yield from loops.loop(times, lambda i: [
                    call for top, rows, columns in cut(count, line)
                    for call in commands(first + ((i + tile) * m + top) * line, (i + tile) * m * wide + top, rows, columns)])

        def load(tensor, adds):
            return lambda at, row, rows, columns: [_call(
                "sum_load", (tensor, at), rows=rows, cols=columns, stride=line, accumulator_row=row, accumulate=adds)]

        def fill(at, row, rows, columns):
            for part, parts, lanes in cut(columns, n):
                yield from loops.loop(parts, lambda i: [_call(
                    "sum_fill", rows=rows, cols=lanes, accumulator_row=row + (i + part) * m, value=offset)])

        def accumulate(at, row, rows, columns):
            for tensor in ("lhs", "rhs") if offset else ("rhs",):
                yield from load(tensor, 1)(at, row, rows, columns)

        def store(at, row, rows, columns):
            yield _call("sum_store", ("output", at), rows=rows, cols=columns, stride=line, accumulator_row=row)

        def finish(*tile):
            yield from accumulate(*tile)
            yield from store(*tile)

        yield from each(fill if offset else load("lhs", 0))
        if "load" in mover.get("unordered", ()):
            yield Call("fence", ())
        if readout == "interleave":
            yield from each(finish)
        else:
            yield from each(accumulate)
            if readout == "separate":
                yield Call("fence", ())
            yield from each(store)

    def parts():
        size = prod(shape)
        if readout in ("drain", "separate") and size > held:
            # The ABI already waits on return. Only close interior boundaries here.
            count = (size - 1) // held
            yield from loops.loop(count, lambda i: (*part(i * held, held), Call("fence", ())))
            yield from part(count * held, size - count * held)
        else:
            for start, times, length in cut(size, held):
                yield from loops.loop(times, lambda i: part((i + start) * held, length))

    body = tuple(parts())
    tensors = [TensorArg(tensor, tuple(shape), "i8", access) for tensor, access in
               (("lhs", "read"), ("rhs", "read"), ("output", "write"))]
    return CommandSchedule(name, tuple(tensors), body, offset=offset, sum_relu=relu)


def plan_function(function, design, *, name: str, mapping: str, sum_transfer_tiles: int | None = None,
                  sum_readout: str = "interleave") -> CommandSchedule:
    """Plan an outlined sum or pool. Its body is checked against the declared mapping first."""
    from merlin.compiler.interface import elementwise
    from merlin.compiler.target.systolic.elementwise.pools import plan_pool

    found = elementwise.recognize(function.body.block, (elementwise.SUM, elementwise.MAX_POOL))
    storage = elementwise.mapping(design, mapping, found)["storage"]
    if found.operation == elementwise.MAX_POOL:
        return plan_pool(found.window, design, name=name, storage=storage)
    return plan_sum(found.shape, design, offset=found.offset, name=name, storage=storage,
                    transfer_tiles=sum_transfer_tiles, relu=found.relu, readout=sum_readout)
