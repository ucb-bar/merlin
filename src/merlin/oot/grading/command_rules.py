"""Check the commands that a graded program really issued against the order, fence and address rules of its design.

The functional simulator finishes each command at once, and the grading harness adds a fence of its own after the
call. A program with a missing fence is therefore exact there and wrong on the hardware.
"""

import subprocess
from pathlib import Path

from merlin.infra import spike_commands
from merlin.oot.grading import command_checks, rtlchecks
from merlin.oot.grading.command_checks import Check
from merlin.oot.grading.host_work import replay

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


def problem(events: list[dict], design) -> str | None:
    """What is wrong with the commands in ``events``, and what to change. A rule that the spec cannot decide is a problem."""
    trace = rtlchecks.Trace("forward", events=events, returned=True)
    if not (commands := command_checks.footprints(design, events)):
        return None

    def said(checks):
        return "; ".join((check.message if check.status == "fail" else f"{check.id} cannot be decided: {check.message}")
                         + (f" (fix: {check.fix_hint})" if check.fix_hint else "") for check in checks if check.status != "pass")

    return said(rule(design, trace, commands) for rule in (
        command_checks.decode_clean, command_checks.set_before_use, command_checks.local_address_bounds)) or said(
            [host_order(design, events, commands)]) or None


def measure(engine, tools, elf: Path, design, *, timeout: float, isa=None) -> str | None:
    """Rerun a linked whole-phase ELF on functional Spike and return the :func:`problem` with its commands."""
    symbols = subprocess.run([tools.bin / rtlchecks.NM, elf], capture_output=True, text=True, check=True).stdout
    entry = next(int(row[0], 16) for row in map(str.split, symbols.splitlines()) if row[-1] == "forward")
    events = replay(engine, tools, elf, spike_commands.__name__, [entry, *_opcodes(design)], timeout=timeout, isa=isa)
    return "the program did not return" if events is None else problem(events, design)
