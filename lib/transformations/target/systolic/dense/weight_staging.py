"""Spread consecutive weights over two row banks, so that loading the next ones does not disturb the current product.

Adapted from the checked continuation 14f3c43316d7 (rhs-lookahead-banks). Only the rows of weights change: which load
comes when is up to ``overlap_loads``, which runs first. Each K tile keeps a slot of its own. No prediction about
physical bank service.
"""

from collections import Counter
from dataclasses import replace

from merlin.compiler.schedule.commands.ir import (
    Const, Loop, Scaled, Sum, Var, add, mul,
)
from merlin.compiler.schedule.commands.iterations import StripedRows, unroll
from merlin.compiler.target.common.loops.scf_commands import map_schedules
from merlin.compiler.target.systolic.dense.products import ScheduleRefused, resolve
from merlin.compiler.target.systolic.panels.readouts import _affine_window_bounds

#: The columns and the row of the commands that name weights.
ROWS = {"weight_load": ("cols", "row"), "preload": ("cols", "weight_row")}


def _walk(body):
    for op in body:
        yield op
        if isinstance(op, Loop):
            yield from _walk(op.body)


def _linear(value):
    """The variables of an index with their factors, and its constant. None if it holds a choice."""
    factors, constant = Counter(), 0
    for term in value.terms if isinstance(value, Sum) else (value,):
        expr, factor = (term.expr, term.factor) if isinstance(term, Scaled) else (term, 1)
        if isinstance(expr, Const):
            constant += expr.value * factor
        elif isinstance(expr, Var):
            factors[expr] += factor
        else:
            return None
    return factors, constant


def _rewrite(schedule, unit, depth):
    m, edge, _ = unit.tile
    if (tuple(t.dtype for t in schedule.args) != ("i8", "i8", "i32")
            or any(len(t.shape) != 2 for t in schedule.args) or schedule.args[0].shape[0] > m):
        return schedule
    base, slots = unit.operand_rows // 2, -(-schedule.args[0].shape[1] // edge)
    nodes = list(_walk(schedule.body))
    loops, calls = [[op for op in nodes if isinstance(op, Loop) is kind] for kind in (True, False)]
    domains = {op.var: (0, op.extent - 1) for op in loops}
    if len(domains) != len(loops) or any(op.iter_args or op.results or op.yields for op in loops):
        return schedule

    def end(row, width):
        """The first row after a tile that starts at ``row``."""
        return _affine_window_bounds(row, domains)[1] - (-_affine_window_bounds(width, domains)[1] // edge) * edge

    starts, paired = {}, set()  # the first row of each K tile
    for op in calls:
        if (op.instr not in {"lhs_load", "preload", "weight_load", "compute", "store"}
                or op.stages or op.awaits or op.produces or op.unit or op.sets or op.assumes):
            return schedule
        if op.instr in ("lhs_load", "compute"):
            if end(op.arg("row" if op.instr == "lhs_load" else "input_row"), op.arg("cols") if op.instr == "lhs_load" else Const(edge)) > base:
                return schedule
        if op.instr in ROWS:
            slot, row = _linear(op.arg("block0")), _linear(op.arg(ROWS[op.instr][1]))
            if slot is None or row is None or any(factor != 1 for factor in slot[0].values()):
                return schedule
            paired |= {var.name for var in slot[0]}
            for turn in range(1 + bool(slot[0])):
                tile, first = slot[1] + turn, row[1] + turn * sum(row[0][var] for var in slot[0])
                starts[tile] = min(first, starts.get(tile, first))
    pitch = starts.get(1, 0) - starts.get(0, 0)
    if any(first != starts.get(0) + tile * pitch for tile, first in starts.items()) or not 0 < (slots + 1) // 2 * pitch <= depth:
        return schedule

    layout = StripedRows(slots, pitch, depth, banks=2)

    def placed(op):
        """The K tile of some weights, and where they begin in its rows."""
        slot, (factors, first) = _linear(op.arg("block0")), _linear(op.arg(ROWS[op.instr][1]))
        return *slot, add(*(mul(factor, var) for var, factor in factors.items() if var not in slot[0]), first - pitch * slot[1])

    for op in calls:
        if op.instr in ROWS:
            *_, row = placed(op)
            if _affine_window_bounds(row, domains)[0] < base or end(row, op.arg(ROWS[op.instr][0])) > base + pitch:
                return schedule

    def staged(op):
        """The K tiles 0, 2, 4, ... follow each other in one bank, and 1, 3, 5, ... in the next."""
        pair, first, row = placed(op)
        row = layout.place(row, add(*pair), first)
        return replace(op, args=tuple((key, row if key == ROWS[op.instr][1] else value) for key, value in op.args))

    def visit(body):
        for op in body:
            if not isinstance(op, Loop):
                yield staged(op) if op.instr in ROWS else op
            elif op.var not in paired:
                yield replace(op, body=tuple(visit(op.body)))
            else:  # two turns at once, so that each command knows its bank
                yield from visit_unrolled(unroll(op, factor=layout.banks))

    def visit_unrolled(body):
        for op in body:
            if isinstance(op, Loop) and op.var in paired:
                yield replace(op, body=tuple(visit(op.body)))
            else:
                yield from visit((op,))

    return replace(schedule, body=tuple(visit(schedule.body)))


def geometry(design):
    """Resolve row bands from the actual operand mapping, with no default bank count."""
    try:
        unit = resolve(design)
    except ScheduleRefused:
        return None
    memory = design.software["memories"][unit.operands]
    if memory.get("bank_mapping") != "contiguous_rows":
        return None
    banks = memory.get("banks")
    if type(banks) is not int or banks < 4 or banks % 2 or unit.operand_rows % banks:
        return None
    return unit, unit.operand_rows // banks


def stage_weights(text, design):
    """Propose a paired schedule only for disjoint, bank-aligned operand halves."""
    layout = geometry(design)
    return map_schedules(text, lambda s: _rewrite(s, *layout)) if layout else text
