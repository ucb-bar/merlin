"""Check the commands that a graded program really issued against the order, fence and address rules of its design.

The functional simulator finishes each command at once, and the grading harness adds a fence of its own after the
call. A program with a missing fence is therefore exact there and wrong on the hardware.
"""

import subprocess
from pathlib import Path

from merlin.contracts.isa.operands import commands as forms
from merlin.contracts.isa.operands import tiles
from merlin.infra import spike_commands
from merlin.oot.grading import command_checks, rtlchecks
from merlin.oot.grading.command_checks import Check, where
from merlin.oot.grading.host_work import replay
from merlin.verification.command_stream import Machine

LINE = 64


def _opcodes(design) -> set[int]:
    return {row["match"] & 0x7F for row in design.isa["instructions"]}


def declared(target: str, design: Path | None = None):
    """The design whose commands Spike's log can show: those of one custom opcode. None for any other."""
    described = command_checks.load(target, design)
    return described if described and len(_opcodes(described)) == 1 and _opcodes(described) <= rtlchecks.CUSTOM.keys() else None


def _host_rows(design, touch):
    """``(start, end, written)`` of each row of host memory that a command uses."""
    for place in (*touch.reads, *touch.writes):
        if place.store:
            continue
        rows, columns = touch.extent(place)
        written = any(place is other for other in touch.writes)
        kind = place.format or (touch.reads[0] if written else touch.write).format
        width = columns * design.numerics["formats"][kind]["bits"] // 8
        for start in range(place.at, place.at + rows * (place.stride or 0), place.stride) if place.stride else [place.at]:
            yield start, start + width, written


def _user(pending: dict, start: int, end: int):
    """The unfinished command that uses one of these bytes."""
    return next((c for line in range(start // LINE, (end - 1) // LINE + 1)
                 for low, high, c in pending.get(line, ()) if low < end and start < high), None)


def host_order(design, events: list[dict], commands) -> Check:
    """A fence follows the last command, and separates two accesses to the same host bytes when a command makes the
    first one. A load only has to wait for a store."""
    by_event = {c.event: c for c in commands}
    pending, hazards, reloads = {True: {}, False: {}}, [], []
    for e, event in enumerate(events):
        if event["op"] == "fence":
            pending = {True: {}, False: {}}
        elif command := by_event.get(e):
            rows = list(_host_rows(design, command.touch))
            if store := next((c for start, end, written in rows if not written and (c := _user(pending[True], start, end))), None):
                reloads.append((command, store))
            for start, end, written in rows:
                for line in range(start // LINE, (end - 1) // LINE + 1):
                    pending[written].setdefault(line, []).append((start, end, command))
        else:
            span = event["addr"], event["addr"] + event.get("size", 1)
            if store := _user(pending[True], *span):
                hazards.append((event, f"{store} may still be storing"))
            elif event["op"] == "store" and (load := _user(pending[False], *span)):
                hazards.append((event, f"{load} may still be loading"))
    problems = []
    if not any(event["op"] == "fence" for event in events[commands[-1].event + 1:]):
        problems.append(f"no fence follows the last command ({commands[-1]}) before forward() returns")
    if hazards:
        event, use = hazards[0]
        problems.append(f"{len(hazards)} host access(es) to memory that {use} (first at pc 0x{event['pc']:x}), "
                        "with no fence between")
    if reloads:
        load, store = reloads[0]
        problems.append(f"{len(reloads)} command(s) load host memory that an earlier command may still be storing "
                        f"(first {load} after {store}), with no fence between")
    return Check("host_order", "error", "fail" if problems else "pass", "; ".join(problems),
                 fix_hint="commands complete asynchronously: issue a fence after the last command, before the host uses "
                          "memory that a command accesses, and before a command loads what another one stored")


def _local_rows(touch, *places) -> set[tuple[str, int]]:
    return {(place.name, place.cell(r, c)[0]) for place in places if place.store for rows, columns in [touch.extent(place)]
            for r in range(rows) for c in range(0, columns, 1 if place.transposed else place.width)}


def accumulator_adder(design, events: list[dict], commands) -> Check:
    """All banks of a memory share one adder, which mixes the operands of a load and a product that add at once.

    One bank takes its writes in turn. Loads add one after another, and so do products. Across the two kinds, a load
    waits for a product whose rows it uses, and a product for such a load.
    """
    loads = {(key.partition(".")[0], name) for key, name, _, form in forms(design.isa)
             if any(tile["memory"] == "host" for tile in tiles(form, "reads"))}
    by_event = {c.event: c for c in commands}
    adding, hazards = {True: [], False: []}, []
    for e, event in enumerate(events):
        if event["op"] == "fence":
            adding = {True: [], False: []}
        if (command := by_event.get(e)) is None or not (into := command.touch.write) or not into.store:
            continue
        touch = command.touch
        load = (command.name, command.form) in loads
        rows = _local_rows(touch, *touch.reads, *touch.writes)
        adding[not load] = [other for other in adding[not load] if other[1].isdisjoint(rows)]
        if not into.accumulate:
            continue
        added = _local_rows(touch, into)
        depth = into.store["rows"] // (design.software["memories"][into.name]["banks"] or 1)
        banks = {(name, row // depth) for name, row in added}
        if earlier := next((other for other, _, used in adding[not load] if len(banks | used) > 1), None):
            hazards.append((earlier, command))
        adding[load].append((command, added, banks))
    if not hazards:
        return Check("accumulator_adder", "error", "pass", "no load adds into one bank while a product adds into another")
    earlier, later = hazards[0]
    return Check("accumulator_adder", "error", "fail", f"{len(hazards)} command(s) may add into one accumulator bank while "
                 f"a load or a product still adds into another (first {later} after {earlier})",
                 got=where([later for _, later in hazards]),
                 fix_hint="the banks share one adder: put a fence between a load and a product that both accumulate into "
                          "different banks")


def store_activation(design, commands) -> Check:
    """The hardware rectifies a value before it scales it, and the functional simulator after."""
    machine, wrong = Machine(design), []
    for command in commands:
        for op, sources, _ in machine.effects(f"{command.name}.{command.form}", command.fields):
            if op in ("rescale", "pool") and sources[2] and sources[1] >> 31:  # the bits of an f32
                wrong.append(command)
    if not wrong:
        return Check("store_activation", "error", "pass", "no store rectifies a value that it scales by a negative number")
    return Check("store_activation", "error", "fail", f"{len(wrong)} store(s) rectify and have a negative scale "
                 f"(first {wrong[0]})", got=where(wrong),
                 fix_hint="the hardware rectifies before it scales: negate the sum and use a positive scale")


def problem(events: list[dict], design) -> str | None:
    """What is wrong with the commands in ``events``, and what to change. A rule that the spec cannot decide is a problem."""
    trace = rtlchecks.Trace("forward", events=events, returned=True)
    if not (commands := command_checks.footprints(design, events)):
        return None

    def said(checks):
        return "; ".join((check.message if check.status == "fail" else f"{check.id} cannot be decided: {check.message}")
                         + (f" (fix: {check.fix_hint})" if check.fix_hint else "") for check in checks if check.status != "pass")

    return said(rule(design, trace, commands) for rule in (
        command_checks.decode_clean, command_checks.set_before_use, command_checks.local_address_bounds)) or said([
            command_checks.transfer_limits(design, trace), host_order(design, events, commands),
            accumulator_adder(design, events, commands), store_activation(design, commands)]) or None


def measure(engine, tools, elf: Path, design, *, timeout: float, isa=None) -> str | None:
    """Rerun a linked whole-phase ELF on functional Spike and return the :func:`problem` with its commands."""
    symbols = subprocess.run([tools.bin / rtlchecks.NM, elf], capture_output=True, text=True, check=True).stdout
    entry = next(int(row[0], 16) for row in map(str.split, symbols.splitlines()) if row[-1] == "forward")
    events = replay(engine, tools, elf, spike_commands.__name__, [entry, *_opcodes(design)], timeout=timeout, isa=isa)
    return "the program did not return" if events is None else problem(events, design)
