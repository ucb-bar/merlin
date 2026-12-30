"""Rewrites of a planned product's ``commands`` text, each changing one decision:

    reuse_operands   load a block once and use it for every product that needs it
    reuse_array      keep weights inside the unit while the left operand changes
    widen_loads      move several neighbouring tiles with one load
    overlap_loads    load a tile one step before its first use, while the products before it run

A pass returns a program unchanged when it finds nothing to do. Whether the result is still correct is
not decided here: Merlin checks the final schedule (:mod:`merlin.compiler.lower.checks`).
"""

from __future__ import annotations

from dataclasses import replace
from itertools import groupby

from merlin.compiler.schedule.commands.counted_loops import propose_loop_transforms
from merlin.compiler.schedule.commands.ir import Const, Loop
from merlin.compiler.target.common.loops.scf_commands import fold_known_indices, map_schedules, materialize_scf_commands
from merlin.compiler.target.systolic.dense.products import adapter, resolve


def _attempt(schedule, unchanged, *steps):
    """Apply each step that finds something to do; ``unchanged`` gets why the others did not."""
    for step in steps:
        try:
            changed, reason = step(schedule), "found nothing to change"
            if changed != schedule:
                materialize_scf_commands(fold_known_indices(changed))  # refuses a program that grew too large
                schedule, reason = changed, None
        except ValueError as error:
            reason = str(error)
        if reason and unchanged is not None:
            unchanged.setdefault(schedule.name, []).append(reason)
    return schedule


def reuse_operands(text: str, design, unchanged: dict | None = None) -> str:
    """Load a block once where every product of an outer loop reads it, then run K outermost."""
    from merlin.compiler.target.systolic.panels.retained import (
        dense_retained_compute_order, dense_retained_operand_hoists,
    )

    def hoist(role):
        def step(schedule):
            return propose_loop_transforms(
                schedule, dense_retained_operand_hoists(schedule, adapter(schedule.args), role=role))
        return step

    def k_first(schedule):
        return propose_loop_transforms(
            schedule, dense_retained_compute_order(schedule, adapter(schedule.args), order=("k", "n", "m")))

    return map_schedules(text, lambda schedule: _attempt(
        schedule, unchanged, hoist("weight"), hoist("lhs"), k_first))


def reuse_array(text: str, design, unchanged: dict | None = None) -> str:
    """Load each weight tile into the unit once, then stream every left tile past it."""
    from merlin.compiler.target.systolic.panels.array_retention import (
        DenseArrayRetentionAdmission, propose_dense_array_retention,
    )

    admission = DenseArrayRetentionAdmission("design", "exact-modular", "checked by merlin.compiler.lower.checks")
    return map_schedules(text, lambda schedule: _attempt(
        schedule, unchanged, lambda s: propose_dense_array_retention(s, adapter(s.args), admission).kernel))


def widen_loads(text: str, design, unchanged: dict | None = None) -> str:
    """Join loads of neighbouring tiles up to the longest row the data mover accepts."""
    from merlin.compiler.target.common.transfers import resolve_transfer_bounds
    from merlin.compiler.target.systolic.panels.load_coalescing import (
        TileLoadAddressLaw, TileLoadMapping, propose_tile_load_coalescing,
    )

    from merlin.contracts.hardware.facts import derive

    unit = resolve(design)
    mover, = design.software["transfers"]
    bounds = resolve_transfer_bounds(derive(design), mover, "load")
    width = unit.tile[1] * unit.operand_bytes
    most = min(unit.wide, bounds.max_row_bytes // width)
    if most < 2:
        return text

    def widen(schedule):
        project, pitch = adapter(schedule.args).project, {"lhs": schedule.args[0], "weight": schedule.args[1]}

        def mapping(call):
            if call.instr not in ("lhs_load", "weight_load"):
                return None
            op = project(call)
            law = TileLoadAddressLaw(unit.tile[1], unit.tile[0], most * unit.tile[1], unit.operand_bytes,
                                     pitch[op.role].shape[-1] * unit.operand_bytes, unit.tile[0], mover, bounds)
            return TileLoadMapping(op.role, unit.operands, (op.dram_row * law.source_pitch_bytes
                                   + op.dram_col * unit.operand_bytes), op.row, op.rows, op.cols, law)

        def wider(call, columns):
            return replace(call, args=tuple((name, Const(columns) if name == "cols" else v) for name, v in call.args))

        return propose_tile_load_coalescing(schedule, project=mapping, encode=wider, max_tiles=most, coalesce_tail=True)[0]

    return map_schedules(text, lambda schedule: _attempt(schedule, unchanged, widen))


def overlap_loads(text: str, design, unchanged: dict | None = None) -> str:
    """Load each tile one step before the products that read it, so loads and products run at the same time.

    ``for i: load(i)`` then ``for i: use(i)`` becomes ``for i: load(i); use(i)``, and that becomes
    ``load(0); for i: load(i + 1); use(i)`` with the last ``use`` apart. A unit starts only the few commands it can
    hold, so a load that follows a step's products starts when most of them are done. Each change is made when no
    command then runs too early, and the result is kept only when Merlin's checker accepts the whole schedule.
    """
    from merlin.compiler.lower.checks import check_product, check_same_commands
    from merlin.compiler.schedule.commands.primitives import (
        Cursor, PrimitiveError, _map_calls, _rebuild, _resolve, fuse,
    )

    def loads_only(statement):
        if isinstance(statement, Loop):
            return all(map(loads_only, statement.body))
        return statement.instr in ("lhs_load", "weight_load")

    def pairs(body, path=()):
        """Every loop of loads that a loop of the same length and some other commands follows."""
        for index, statement in enumerate(body):
            if not isinstance(statement, Loop):
                continue
            following = body[index + 1] if index + 1 < len(body) else None
            if (isinstance(following, Loop) and statement.extent == following.extent > 1
                    and loads_only(statement) and not loads_only(following)):
                yield Cursor(path, index)
            yield from pairs(statement.body, (*path, statement.var))

    def alone(schedule, body, loops):
        """``body`` by itself, in the first turn of the loops around it."""
        for var in reversed(loops):
            body = (Loop(var, 1, tuple(body)),)
        return replace(schedule, body=tuple(body))

    def compare(before, after):
        check_same_commands(before, after, design)

    def overlap(schedule, compare):
        refused = set()
        while cursor := next((c for c in pairs(schedule.body) if c not in refused), None):
            body, at = _resolve(schedule.body, cursor)
            pair, first = alone(schedule, body[at:at + 2], cursor.loops), replace(cursor, index=0)
            try:
                joined = fuse(pair, first)
                compare(pair, joined)
            except (PrimitiveError, ValueError):
                refused.add(cursor)
                continue
            body = *body[:at], *_resolve(joined.body, first)[0], *body[at + 2:]
            schedule, refused = replace(schedule, body=_rebuild(schedule.body, cursor.loops, body)), set()
        return schedule

    def kind(statement):
        calls = []
        _map_calls((statement,), lambda call: calls.append(loads_only(call)) or call)
        return "loads" if all(calls) else "both" if any(calls) else "products"

    def ahead(schedule, compare):
        def earlier(body, loops):
            """``body`` with each run of loads above the products between it and the loads before."""
            runs, out = [(name, tuple(group)) for name, group in groupby(body, kind)], []
            while runs:
                (name, first), *runs = runs
                if name == "products" and runs and runs[0][0] == "loads":
                    try:
                        compare(alone(schedule, first + runs[0][1], loops), alone(schedule, runs[0][1] + first, loops))
                        out += runs.pop(0)[1]
                    except ValueError:
                        pass
                out += first
            return tuple(out)

        def visit(body, loops=()):
            out = []
            for statement in body:
                if not isinstance(statement, Loop):
                    out.append(statement)
                    continue
                var, inner = statement.var, visit(statement.body, (*loops, statement.var))
                kinds = [kind(step) for step in inner]
                if statement.extent == 1 or kinds[0] != "loads" or kinds[-1] != "products":
                    out.append(replace(statement, body=earlier(inner, (*loops, var))))
                    continue

                from merlin.compiler.schedule.commands.iterations import prefetch

                cut = next(at for at, name in enumerate(kinds) if name != "loads")
                shifted = prefetch(replace(statement, body=inner), prefix=cut)
                try:
                    steady = shifted[cut]
                    previous = steady.body[cut:] + steady.body[:cut]
                    compare(alone(schedule, previous, (*loops, var)), alone(schedule, steady.body, (*loops, var)))
                    out.extend(shifted)
                except ValueError:
                    out.append(replace(statement, body=inner))
            return tuple(out)

        return replace(schedule, body=earlier(visit(schedule.body), ()))

    def attempts(schedule):
        """Every change at once, which is usually right and needs one check; then only those right by themselves."""
        yield ahead(overlap(schedule, lambda *_: None), lambda *_: None)
        joined = overlap(schedule, compare)
        yield ahead(joined, compare)
        yield joined

    def step(schedule):
        for early in attempts(schedule):
            try:
                if early != schedule:
                    check_product(early, design)
                return early
            except ValueError as error:
                reason = error
        raise reason

    return map_schedules(text, lambda schedule: _attempt(schedule, unchanged, step))
