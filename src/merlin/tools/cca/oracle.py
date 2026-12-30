"""Check lifted commands against the commands a real execution issues.

An execution trace lists every committed instruction. Two engines write one: Spike's
``--log-commits`` (every register write, loads included) and Rocket's ``+verbose`` commit printf
in an RTL simulation (the rs1 and rs2 values each instruction reads, and its register write
except a load's, which arrives later). A register file tracked over the trace gives each
command's operand values. The commands are the words with a RoCC custom opcode, chosen without
the target's catalog so the oracle stays independent of the classifier under test. The window
starts at the first instruction at the entry address and ends at the address after the
instruction that transferred there.

CCA starts from the execution's stack, global and thread pointers at the entry, since the
program's own addresses on the stack depend on them. The verdict is ``ok`` when every lifted
command matches the trace in order (address, and each register value both sides know), and CCA
either issued every command of the trace or stopped saying it could not continue: an unknown
value, an undecodable word, or the step budget.

The trace also records where each branch and indirect jump went, execution by execution, outside
the calls CCA skips (``ExecutedPath``). Following it (``follow``), CCA takes the direction of a
branch on an unknown value, or the target of a jump through one, from the execution, each an
assumption in its result marked ``from: trace``, and so lifts past a program's check of results
only the accelerator computed, to the end of the program. It stops where a transfer it computes
goes elsewhere than the execution's, and the comparison then covers the full command stream.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from merlin.common.disk import open_text
from merlin.infra.spike_log import commit, register_writes
from merlin.tools.cca import api
from merlin.tools.cca.lifting import ExecutedPath, _entry_pc, load_elf, load_target
from merlin.tools.cca.lifting import lift as lift_program

SCHEMA = "merlin.cca_oracle"
ENGINES = ("spike", "verilator")
ROCC_OPCODES = frozenset({0x0B, 0x2B, 0x5B, 0x7B})  # custom-0 to custom-3
ENTRY_STATE = {"sp": 2, "gp": 3, "tp": 4}  # registers CCA takes from the execution at the entry
_EXPLICIT_STOPS = ("branch on an unknown value", "indirect jump through unknown", "step budget", "called ")
_ENDS = ("returned from the entry", "the program called ")  # stops at the end of the program


def _transfer(word: int) -> str | None:
    """``branch``, ``jump`` (indirect), ``call`` (jal with a link) or ``None``, from the word alone."""
    if word & 3 == 3:
        op = word & 0x7F
        if op == 0x63:
            return "branch"
        if op == 0x67:
            return "jump"
        return "call" if op == 0x6F and word >> 7 & 31 else None
    if word & 3 == 1 and word >> 13 & 7 in (6, 7):  # c.beqz, c.bnez
        return "branch"
    if word & 3 == 2 and word >> 13 & 7 == 4 and word >> 2 & 31 == 0 and word >> 7 & 31:  # c.jr, c.jalr
        return "jump"
    return None


@dataclass(frozen=True)
class Command:
    """One executed command: its address, word, and the values of the registers it read."""
    pc: int
    word: int
    operands: dict = field(default_factory=dict)  # "rs1"/"rs2" -> value, None when the trace does not say

    def to_json(self) -> dict:
        return {"pc": f"0x{self.pc:x}", "word": f"0x{self.word:08x}",
                **{k: None if v is None else f"0x{v:x}" for k, v in self.operands.items()}}


@dataclass
class Trace:
    """The commands inside the window, whether the window ended, the registers known at the entry,
    and where the window's branches and indirect jumps went."""
    commands: list[Command]
    complete: bool
    entry_registers: dict  # register index -> value
    path: ExecutedPath = field(default_factory=ExecutedPath)
    entry_found: bool = True


def _spike(lines: Iterable[str], hart: int):
    """``(pc, word, reads, writes)`` per committed instruction; Spike prints writes only."""
    for line in lines:
        if record := commit(line, hart):
            yield record.pc, record.word, (), list(register_writes(record.effects))


def _verilator(lines: Iterable[str], hart: int):
    """``(pc, word, reads, writes)`` per committed instruction; a load's write is unknown at its commit."""
    for line in lines:
        core, colon, record = line.partition(":")
        if not colon or core != f"C{hart}":
            continue
        fields = record.split(maxsplit=2)
        if len(fields) != 3:
            continue
        cycle, valid, record = fields
        if not cycle.isdecimal() or valid != "[1]":
            continue
        fields = []
        for marker in ("pc=[", "W[r", "[", "R[r", "R[r", "inst=["):
            record = record.lstrip()
            if not record.startswith(marker):
                break
            field, end, record = record[len(marker):].partition("]")
            if not end:
                break
            fields.append(field.strip())
        if len(fields) != 6:
            continue
        pc, destination, written, left, right, word = fields
        try:
            rd, value = _register_value(destination)
            reads = [_register_value(left), _register_value(right)]
            instruction = int(pc, 16), int(word, 16), reads, [(rd, value if written == "1" else None)]
        except ValueError:
            continue
        yield instruction


def _register_value(field: str) -> tuple[int, int]:
    register, value = field.split("=", 1)
    return int(register), int(value, 16)


def commands(lines: Iterable[str], engine: str = "spike", *, entry: int | None = None, hart: int = 0,
             limit: int | None = None, skip: Iterable[int] = (), stop: Iterable[int] = ()) -> Trace:
    """The commands in a trace; the window is incomplete when it holds more than ``limit`` commands.

    With ``entry``, only commands from the first instruction at ``entry`` until the return to its
    caller or a configured terminal address in `stop` count. EOF before either is incomplete.
    The path leaves out what runs inside a call (``jal`` with a link) to a ``skip`` address, as the
    lift skips such calls.
    """
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {', '.join(ENGINES)}")
    retired = _spike(lines, hart) if engine == "spike" else _verilator(lines, hart)
    skip = frozenset(skip)
    stop = frozenset(stop)
    regs: dict[int, int] = {0: 0}
    out, inside, back, prev, at_entry = [], entry is None, None, None, {}
    path = ExecutedPath()
    pending, skipping = None, None  # (pc, transfer, size) awaiting its successor; a skipped call's return
    for pc, word, reads, writes in retired:
        regs.update(reads)
        regs[0] = 0
        if not inside:
            if pc == entry:
                inside, at_entry = True, dict(regs)
                if prev is not None:
                    back = prev[0] + (4 if prev[1] & 3 == 3 else 2)
            else:
                prev = (pc, word)
        elif pc == back or pc in stop:
            return Trace(out, True, at_entry, path)
        if inside:
            if pending is not None:
                at, transfer, size = pending
                if transfer == "branch":
                    path.branches.setdefault(at, bytearray()).append(pc != at + size)
                elif transfer == "jump":
                    path.jumps.setdefault(at, []).append(pc)
                elif pc in skip:
                    skipping = at + size
                pending = None
            if skipping == pc:
                skipping = None
            if skipping is None:
                transfer = _transfer(word)
                if transfer is not None:
                    pending = (pc, transfer, 4 if word & 3 == 3 else 2)
            if word & 0x7F in ROCC_OPCODES:
                if limit is not None and len(out) >= limit:
                    return Trace(out, False, at_entry, path)
                out.append(Command(pc, word, {"rs1": regs.get(word >> 15 & 31), "rs2": regs.get(word >> 20 & 31)}))
        for rd, value in writes:
            if value is None:
                regs.pop(rd, None)
            else:
                regs[rd] = value
    return Trace(out, entry is None, at_entry, path, entry_found=inside)


def entry_registers(trace: Trace) -> dict[str, int]:
    """The ``ENTRY_STATE`` registers the trace knows at the entry, by ABI name."""
    return {name: trace.entry_registers[i] for name, i in ENTRY_STATE.items() if i in trace.entry_registers}


def lifted_commands(lifted: dict) -> list[dict]:
    """Lifted events that are accelerator commands (catalog entries), in execution order."""
    table = lifted["commands"]
    return [e for e in lifted["events"] if table.get(e["name"], {}).get("catalog") is not None]


def _explicit(reason: str) -> bool:
    """Whether a stop says CCA could not continue, rather than that the program ended."""
    return reason.startswith(_EXPLICIT_STOPS) or reason.endswith("is neither a scalar instruction nor a decoded command")


def _event_json(event: dict) -> dict:
    return {"seq": event["seq"], "pc": f"0x{event['pc']:x}", "name": event["name"],
            **{k: None if o["value"] is None else f"0x{o['value']:x}" for k, o in event["operands"].items()}}


def compare(trace: Trace, lifted: dict) -> dict:
    """Matched prefix, first mismatch and verdict of a lift against the commands of one execution."""
    executed, trace_complete = trace.commands, trace.complete
    events = lifted_commands(lifted)
    status = lifted["status"]
    words = {site["pc"]: int(site["word"], 16) for site in lifted.get("sites", ()) if "word" in site}
    matched, unknown, mismatch = 0, 0, None
    missing_words = missing_operands = 0
    for x, e in zip(executed, events):
        wrong = [k for k, o in e["operands"].items()
                 if o["value"] is not None and x.operands.get(k) is not None and o["value"] != x.operands[k]]
        if e["pc"] in words and x.word != words[e["pc"]]:
            wrong.insert(0, "word")
        if x.pc != e["pc"] or wrong:
            mismatch = {"index": matched, "executed": x.to_json(), "lifted": _event_json(e),
                        "differs": ["pc"] * (x.pc != e["pc"]) + wrong}
            break
        unknown += sum(o["value"] is None for o in e["operands"].values())
        missing_words += e["pc"] not in words
        missing_operands += sum(
            k not in e["operands"] or x.operands.get(k) is None
            for k in e["operands"].keys() | x.operands.keys()
        )
        matched += 1
    if mismatch is None and len(events) > len(executed) and trace_complete:
        mismatch = {"index": matched, "executed": None, "lifted": _event_json(events[matched]),
                    "differs": ["lifted a command the execution did not issue"]}
    early = len(events) < len(executed)
    if mismatch is not None:
        verdict, why = "mismatch", f"command {mismatch['index']}: {', '.join(mismatch['differs'])}"
    elif not trace.entry_found:
        verdict, why = "incomplete trace", "the trace never reached the requested entry"
    elif status["reason"].startswith("left the executed path"):
        verdict, why = "diverged", status["reason"]
    elif status.get("truncated"):
        verdict, why = "truncated", f"only {len(events)} lifted commands kept; raise max_events"
    elif early and not _explicit(status["reason"]):
        verdict, why = "silent stop", (f"stopped after {len(events)} commands ({status['reason']}) " \
                                      f"while the execution issued {'more than ' * (not trace_complete)}{len(executed)}")
    elif not trace_complete:
        verdict, why = "incomplete trace", "the trace ended before the entry returned or reached a terminal call"
    else:
        verdict = "ok"
        why = "issued every command of the execution" if status["reason"].startswith(_ENDS) else "stopped explicitly"
    traced = [a for a in status.get("assumptions", ()) if a.get("from") == "trace"]
    full = verdict == "ok" and not early and trace_complete and status["reason"].startswith(_ENDS)
    return {"schema": SCHEMA, "executed": len(executed), "trace_complete": trace_complete, "lifted": len(events),
            "exact_command_match": full and matched > 0 and unknown == missing_words == missing_operands == 0,
            "missing_lifted_words": missing_words, "uncompared_operands": missing_operands,
            "cca_registers": lifted.get("program", {}).get("registers", {}),
            "matched": matched, "unknown_operands": unknown, "first_mismatch": mismatch, "cca_stopped_early": early,
            "stop": {"reason": status["reason"], "pc": f"0x{status['pc']:x}", "steps": status["steps"]},
            "assumed_from_trace": {"decisions": sum(a["applied"] for a in traced),
                                   "instructions": len({a["pc"] for a in traced})},
            "full": full, "verdict": verdict, "why": why}


def check(*, elf: Path, target: Path, facts: Path, trace: Path, engine: str = "spike", entry: str | None = None,
          registers: dict | None = None, budget: int = 1_000_000_000, max_events: int = 1_000_000,
          out: Path | None = None, follow: bool = False, html: bool = True) -> dict:
    """Lift ``elf`` and compare it with the trace of one execution; ``out`` keeps the lift and ``oracle.json``.

    ``registers`` are set on top of the ``ENTRY_STATE`` registers the trace shows at the entry. With
    ``follow``, CCA takes each decision on an unknown value from the trace's path (module docstring).
    """
    tgt = load_target(Path(target), Path(facts))
    program = load_elf(Path(elf), object_base=tgt.object_base)
    skip = {program.symbols[s] for s in tgt.skip_calls if s in program.symbols}
    stop = {program.symbols[s] for s in tgt.stop_calls if s in program.symbols}
    with open_text(trace, errors="replace") as lines:
        run = commands(lines, engine, entry=_entry_pc(program, entry), skip=skip, stop=stop)
    registers = {**entry_registers(run), **(registers or {})}
    path = run.path if follow else None
    if out is not None:
        lifted = api.lift(target=target, facts=facts, out=out, elf=elf, entry=entry, registers=registers,
                          budget=budget, max_events=max_events, path=path, html=html)
    else:
        lifted = lift_program(program, tgt, entry=entry, registers=registers, budget=budget, max_events=max_events,
                              path=path)
    result = compare(run, lifted)
    result.update(program=str(elf), trace=str(trace), engine=engine)
    if out is not None:
        (Path(out) / "oracle.json").write_text(json.dumps(result, indent=1) + "\n")
    return result
