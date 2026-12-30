"""Does a changed program issue the same commands, except for repeats and the order of independent ones?

Both programs are lists of the design's own commands. The spec says what each one reads and writes, and the rule proved
in ``reorder.lean`` compares the lists. So no transformation needs a proof of its own, and none has to say what it did. A
program that computes its results in another way (other tiles, other rows) is not covered:
:mod:`merlin.verification.products` judges those.
"""

from __future__ import annotations

from functools import lru_cache

from merlin.contracts.isa.operands import is_setting, partial_update, references
from merlin.verification.command_stream import Abstained, Machine, Refuted
from merlin.verification.reorder import Footprint, Range, ReorderError, check_rewrite


class _Step(tuple):
    """The settings a command uses, the command that it completes, and itself: each its name and then its fields and their values."""

    def __str__(self):
        return " then ".join(f"{name}({', '.join(f'{k}={v}' for k, v in fields if v)})" for name, *fields in self)


def _steps(machine, commands):
    """The commands, each one step with what decides its meaning, so a setting itself may go anywhere before its uses."""
    settings, steps, first = {}, [], ()
    uses = {name: sorted({(*node[1:-1],) for node in references(form) if node[0] == "last"}) for name, (_, form) in machine.commands.items()}
    for name, fields in commands:
        kind, form = machine.commands.get(name, (name, {}))
        command = name, *fields.items()
        if is_setting(form) and name.partition(".")[0] not in machine.then:
            if (update := partial_update(form)) and fields[update[0]]:
                raise ReorderError(f"{name} depends on a previous setting through a partial update")
            if first:
                raise ReorderError(f"{name} comes between {first[-1][0]} and the command that completes it")
            if isinstance(problem := machine.touch(name, fields).problem, Refuted):  # it is issued even if no command uses it
                raise ReorderError(f"{name}: {problem}")
            settings[(kind, *([fields[form["bank"]]] if form["bank"] else []))] = command
            continue
        step = _Step((*first, *(settings[use] for use in uses.get(name, ()) if use in settings), command))
        first = step if name.partition(".")[0] in machine.then else ()
        if not first:
            steps.append(step)
    if first:
        raise ReorderError(f"nothing completes the last {first[-1][0]}")
    return steps


def _footprint(machine, step, buffers) -> Footprint | None:
    """The rows on the chip and the bytes in host memory that a step reads and writes; None if the spec does not say."""
    machine.last.clear()
    *_, touch = (machine.touch(name, dict(fields)) for name, *fields in step)
    if isinstance(touch.problem, Refuted):
        raise ReorderError(f"{step[-1][0]}: {touch.problem}")
    if touch.problem or touch.op in ("config", "pool"):  # the rows that a pool writes do not follow each other
        return None

    def ranges(place, direction, other):
        rows, columns = touch.extent(place)
        if place.store:
            return [Range(place.name, place.first, place.end(rows, columns) - place.first)]
        size, pitch = machine.host_row(direction, place, other.format, rows, columns)
        end = place.at + (rows - 1) * pitch + columns * size
        buffer = next((i for i, (first, last) in enumerate(buffers) if first <= place.at and end <= last), None)
        if buffer is None:
            raise Refuted("moves bytes outside every buffer")
        return [Range(buffer, place.at + row * pitch, columns * size) for row in range(rows)]

    try:
        through = [place.through for place in touch.reads if place.through]
        reads = [r for place in (*touch.reads, *([touch.write] if touch.write.accumulate else [])) for r in ranges(place, "load", touch.write)]
        writes = [r for place in (touch.write, *through) for r in ranges(place, "store", (*touch.reads, touch.write)[0])]
    except Refuted as error:
        raise ReorderError(f"{step[-1][0]}: {error}") from None
    except Abstained:
        return None
    return Footprint(tuple(reads), tuple(writes))


def check_same_commands(design, before, after, buffers) -> None:
    """The commands ``after``, each a name and its fields, leave host memory as the commands ``before`` do.

    ``buffers`` are the first and last addresses of the host memory they may use, none of which overlap.
    """
    machine = Machine(design)
    original, changed = _steps(machine, before), _steps(machine, after)
    touched = lru_cache(maxsize=None)(lambda step: _footprint(machine, step, buffers))
    # What is only ever written on the chip, like weights that no later product reuses, orders nothing.
    read = {r.place for step in set(original) if (found := touched(step)) for r in found.reads} | {*range(len(buffers))}

    @lru_cache(maxsize=None)
    def footprint(step):
        found = touched(step)
        return found and Footprint(found.reads, tuple(r for r in found.writes if r.place in read))

    check_rewrite(original, changed, lambda at: footprint(original[at]))
