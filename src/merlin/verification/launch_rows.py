"""Project a declared stream onto an instance's rows, independently of issue and completion."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from merlin.contracts.authored import component_binding
from merlin.contracts.isa.command_binding import checked_binding
from merlin.contracts.isa.effect_memory import constants
from merlin.contracts.isa.execution import loop_env, remember
from merlin.contracts.isa.launch_rows import project_rows
from merlin.contracts.isa.semantics import describe, partial_settings
from merlin.contracts.isa.transitions import Controllers, InvalidSettings, NoProgress
from merlin.contracts.model import Design
from merlin.contracts.views import Record


@dataclass(frozen=True)
class _Settings:
    banks: dict[str, str]
    partial_updates: dict[str, dict[str, tuple[str, frozenset[str]]]]


def project(receiver: Design, decoded: Sequence[Record]) -> Iterator[tuple[int, Record]]:
    """The requested program on the full receiver. An excluded command still fails instance admission."""
    rules = receiver.isa.get("controllers", {})
    if not any(p["instruction"] in rules for p in decoded):
        return
    binding = component_binding(receiver)
    if not binding or "spec" not in binding:
        return
    doc, layouts, loops, _, _ = checked_binding(receiver, binding, binding["spec"].get("aliases", {}))
    if not any(loop.local_rows for loop in loops.values()):
        return
    settings = _Settings(doc.get("config_banks", {}), partial_settings(describe(receiver), layouts))
    names = {layout.spec: name for name, layout in layouts.items()}
    controllers = Controllers(receiver.isa)
    fixed = constants(receiver)
    latest: Record = {}
    for index, packet in enumerate(decoded):
        instruction = packet["instruction"]
        name = names.get(instruction)
        if not name or name in doc["roles"].get("unsupported", ()):
            return
        fields = {k: v for r in packet["fields"].values() for k, v in r.items()}
        layout = layouts[name]
        prefix = packet["form"] + "." if len(layout.forms) > 1 else ""
        operands = {prefix + k: v for k, v in fields.items()}
        if name in doc["roles"].get("config", ()) and layout.setting_error(packet["form"], operands, set()):
            return
        try:
            transition = controllers.issue(index, instruction, fields, form=packet["form"])
        except (InvalidSettings, NoProgress):
            return
        if transition and transition["action"] == "launch":
            if name not in loops:
                return
            loop = loops[name]
            bank = {"values": transition["values"], "relative": set()}
            env, _ = loop_env(loop, bank, {**fixed, **latest, **operands}, set())
            if loop.local_rows:
                yield index, {"index": index, "slot": transition["slot"], **project_rows(loop.local_rows, env, set())}
            for group, condition in loop.overwrites:
                if condition(env) != 0:
                    for key in latest:
                        if key.startswith(group + "."):
                            latest[key] = None
        remember(settings, latest, set(), name, operands, set())


def covering_writes(rows: range, writes: list[tuple[int, range]]) -> Record:
    """Report full-row move destinations in the preceding batch. No inference of visibility or data identity."""
    spans = sorted((max(rows.start, where.start), min(rows.stop, where.stop), index)
                   for index, where in writes if where.start < rows.stop and rows.start < where.stop)
    cursor = rows.start
    missing = repeated = 0
    for start, stop, _ in spans:
        missing += max(0, start - cursor)
        repeated += max(0, min(cursor, stop) - start)
        cursor = max(cursor, stop)
    return {"packets": len(spans), "missing_rows": missing + rows.stop - cursor, "repeated_rows": repeated}


def screen(projections: dict[int, Record], limits: Record, shared: str | None,
           destinations: list[tuple[int, range]]) -> Record:
    """Check requested addresses even if the instance rejects an instruction elsewhere in the program."""
    launches = []
    outside = incomplete = 0
    moves = iter(destinations)
    move = next(moves, None)
    for index, launch in projections.items():
        batch = []
        while move is not None and move[0] < index:
            batch.append(move)
            move = next(moves, None)
        bad = missing = False
        for demand in launch.get("capacity", ()):
            if demand["status"] == "inactive":
                continue
            store = demand["store"]
            if store not in limits or "required_rows" not in demand:
                missing = True
                continue
            demand["limit"] = limits[store]["rows"]
            demand["in_bounds"] = demand["status"] == "resolved" and demand["required_rows"] <= demand["limit"]
            bad |= not demand["in_bounds"]
        for use in launch["uses"]:
            status = use["status"]
            if status == "inactive":
                continue
            store = use["store"]
            if store not in limits or "rows" not in use:
                missing = True
                continue
            start, stop = use["rows"]
            use["limit"] = limits[store]["rows"]
            use["in_bounds"] = status == "resolved" and stop <= use["limit"]
            bad |= not use["in_bounds"]
            if status == "resolved" and store == shared and use["direction"] == "read":
                use["preceding_moves"] = covering_writes(range(start, stop), batch)
        outside += bad
        incomplete += missing
        launches.append(launch)
    return {"scope": "requested_receiver_rows", "launches": len(launches), "outside": outside,
            "incomplete": incomplete, "examples": launches[:8], "completion_checked": False}
