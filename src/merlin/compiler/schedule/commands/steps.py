"""Changes a pass can ask Merlin to make to a schedule: remove, move or hoist a statement.

A pass at the ``commands`` level can define ``steps(schedule)`` in place of ``run(text)``. It returns the changes it wants,
in order: a function that rewrites a schedule, then its arguments. Any function will do, those here, those in
:mod:`merlin.compiler.schedule.commands.primitives` or the pass's own:

    def steps(schedule):
        return [(hoist, Cursor(("m", "n", "k"), 0)), (fuse, Cursor(("m",), 1))]

None of them has to be right. Merlin makes a change only when the commands issued stay the same, except for repeats whose
effect is still in place and the order of independent ones (:mod:`merlin.verification.rewrite`), and skips any other.
"""

from __future__ import annotations

from dataclasses import replace

from merlin.compiler.schedule.commands.primitives import (
    NotApplicable, _insert_before_loop, _rebuild, _require_well_formed, _resolve,
)


def _edit(kernel, cursor, change):
    """The schedule with the body that ``change`` makes from the rest of a statement's loop body and the statement."""
    body, index = _resolve(kernel.body, cursor)
    if index is None:
        raise NotApplicable("the cursor names no statement")
    changed = replace(kernel, body=change(body[:index] + body[index + 1:], body[index]))
    _require_well_formed(changed, "the change")
    return changed


def drop(kernel, cursor):
    """Remove a statement."""
    return _edit(kernel, cursor, lambda rest, _: _rebuild(kernel.body, cursor.loops, rest))


def move(kernel, cursor, to):
    """Put a statement at position ``to`` of the loop body it is in."""
    return _edit(kernel, cursor, lambda rest, moved: _rebuild(kernel.body, cursor.loops, (*rest[:to], moved, *rest[to:])))


def hoist(kernel, cursor):
    """Run a statement once before the loop it is in, not in every iteration."""
    if not cursor.loops:
        raise NotApplicable("the statement is in no loop")
    return _edit(kernel, cursor, lambda rest, moved: _insert_before_loop(
        _rebuild(kernel.body, cursor.loops, rest), cursor.loops, moved))
