"""Check a traced program's commands against what the design's spec says they do.

The rules read only the design's ``spec/``: how a command is encoded, which memories it reads and writes,
which settings it uses and what it computes. They name no target.

``decode_clean``          every command decodes, and sends the registers it is read from
``command_available``     every command is one this design has
``set_before_use``        every setting a command uses has been set
``local_address_bounds``  every row a command reads or writes exists
``fence_before_return``   a fence follows the last command, and no host access to an output comes while a
                          command may still be writing to the host
``output_store_coverage`` commands and host stores write every byte of every output, and none past its end
``forbidden_instructions`` no command is one the design forbids a compiler to emit
                          (``isa.<instruction>.compiler_use``; :mod:`merlin.oot.grading.forbidden`)
``transfer_limits``       every command stays inside the declared memories and data-mover limits, and no load
                          overwrites rows an earlier load may still be filling
``program_result``        the program, host code included, computes what its source says, for every input
                          (:mod:`merlin.verification.whole_program`)

Each is a pass, a finding, or not run with the reason the spec could not decide it.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from pathlib import Path

import merlin
from merlin.common.cache import tree_digest
from merlin.common.digest import canonical_sha256, sha256_file, sha256_text
from merlin.contracts.isa import decode, decode_payload
from merlin.contracts.isa.operands import commands as forms
from merlin.contracts.isa.operands import tiles
from merlin.contracts.isa.transitions import Controllers
from merlin.infra import build_receipts, phase_usage
from merlin.oot import designs
from merlin.oot.grading import execution_receipts, forbidden, measurement
from merlin.oot.grading.forbidden import spec_dir
from merlin.verification import binary, proofs, whole_program
from merlin.verification.command_stream import (
    HOST_STORE,
    Abstained,
    Machine,
    Refuted,
    Touch,
    Unset,
    check_limits,
)

BYTES = {"i8": 1, "i16": 2, "i32": 4, "i64": 8, "f16": 2, "bf16": 2, "f32": 4, "f64": 8}


@dataclass
class Check:
    id: str
    severity: str
    status: str  # "pass", "fail" or "not_run"
    message: str
    expected: object = None
    got: object = None
    ratio: float | None = None
    fix_hint: str | None = None
    evidence: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Command:
    """One traced command: its spec entry and field values, or why it does not decode."""

    index: int  # position among the commands forward() issued
    event: int  # position in the trace's events
    pc: int
    word: int
    name: str | None = None
    form: str | None = None
    fields: dict = field(default_factory=dict)
    error: str = ""
    touch: Touch | None = None

    def __str__(self):
        return f"{self.name or 'command'} #{self.index}"

    def checked_name(self):
        if self.error or self.name is None:
            raise Refuted(f"command {self.event} at {self.pc:#x} does not decode: {self.error}")
        return f"{self.name}.{self.form}"


def load(target, design=None):
    """The design whose spec describes ``target``'s commands, or None."""
    from merlin.contracts import load_design

    candidates = [design] if design is not None else designs.candidates(target)
    spec = next((s for s in map(spec_dir, candidates) if s is not None), None)
    return load_design(spec) if spec else None


# ---- reading the trace ------------------------------------------------------------------------


def decoded(design, events):
    """Every accelerator command of a trace, in issue order."""
    rows = {row["id"]: row for row in design.isa["instructions"]}
    found = []
    for at, event in enumerate(events):
        if event["op"] != "rocc":
            continue
        command = Command(len(found), at, event["pc"], event["insn"])
        try:
            name, word = decode(rows.values(), event["insn"])
            enables = {r["field"]: r["enable"]["field"] for r in rows[name]["register_operands"] if r.get("enable")}
            # A disabled input delivers zero, irrespective of stale bits in the host trace.
            disabled = {reg for reg, enable in enables.items() if not word[enable]}
            form, registers = decode_payload(rows[name], {r: 0 if r in disabled else event[r] for r in ("rs1", "rs2")})
            unsent = [r for r in registers if r in disabled]
            command = replace(command, name=name, form=form, error=f"does not send {' and '.join(unsent)}" if unsent else "",
                              fields={k: v for fields in registers.values() for k, v in fields.items()})
        except ValueError as error:
            command = replace(command, error=str(error))
        found.append(command)
    return found


def stream(design, events):
    """(position, command, field values) for the checker, in issue order; the command is None for a fence
    and HOST_STORE for a write by host code."""
    issued = {c.event: c for c in decoded(design, events)}
    for at, event in enumerate(events):
        if event["op"] == "store":
            yield at, HOST_STORE, {"address": event["addr"], "size": event["size"]}
        elif event["op"] == "fence":
            yield at, None, {}
        elif at in issued:
            command = issued[at]
            yield at, command.checked_name(), command.fields


def footprints(design, events):
    """:func:`decoded`, with what each command reads and writes."""
    machine = Machine(design)
    commands = decoded(design, events)
    previous = 0
    for i, c in enumerate(commands):
        if machine.writers and any(e["op"] == "fence" for e in events[previous:c.event]):
            machine.issue(c.event, None, {})
        if c.name:
            commands[i] = replace(c, touch=machine.touch(f"{c.name}.{c.form}", c.fields, at=c.event))
        previous = c.event + 1
    return commands


def where(commands):
    return [f"{c} @0x{c.pc:x}" for c in commands[:6]]


# ---- the rules --------------------------------------------------------------------------------


def decode_clean(design, trace, commands):
    if not commands:
        return Check("decode_clean", "error", "fail", "forward() issued no accelerator command", expected=">0 commands", got=0,
                     fix_hint="lower the program's contractions to the accelerator's commands")
    bad = [c for c in commands if c.error]
    if bad:
        return Check("decode_clean", "error", "fail", f"{len(bad)} command(s) do not decode; {bad[0]} {bad[0].error}",
                     expected="an instruction of the design's ISA, with the registers it reads", got=where(bad),
                     fix_hint="encode every command as the design's ISA declares it")
    return Check("decode_clean", "error", "pass", f"all {len(commands)} commands decode")


def command_available(design, trace, commands):
    missing = {(row["id"], form["name"]): form.get("requirement") or "" for row in design.isa["instructions"]
               for form in row.get("payloads", ()) if form.get("availability")}
    bad = [c for c in commands if (c.name, c.form) in missing]
    if bad:
        return Check("command_available", "error", "fail",
                     f"{len(bad)} command(s) this design does not have, first {bad[0]}: {missing[bad[0].name, bad[0].form]}",
                     expected="commands the design has", got=where(bad), fix_hint="use only available commands")
    interlocked = any("isolate_when" in form for row in design.isa["instructions"] for form in row.get("payloads", ()))
    rules = design.isa.get("controllers", {}).values()
    if interlocked or any(rule["kind"] == "launch" or "ring_slots" in rule for rule in rules):
        controller = Controllers(design.isa)
        previous = 0
        for cmd in commands:
            if cmd.error:
                continue
            if (interlocked or controller.live.active) and trace is not None and any(
                e["op"] == "fence" for e in trace.events[previous:cmd.event]
            ):
                controller.live.fence()
            previous = cmd.event + 1
            owner = controller.owner.get(cmd.name, cmd.name)
            rule = controller.rules.get(owner)
            if not interlocked and cmd.name not in controller.live.writers and (
                not rule or (rule["kind"] != "launch" and "ring_slots" not in rule)
            ):
                continue
            try:
                controller.issue(cmd.index, cmd.name, cmd.fields, form=cmd.form)
            except ValueError as error:
                return Check("command_available", "error", "fail", f"{cmd} {error}",
                             expected="legal settings and a free issue slot", got=where([cmd]),
                             fix_hint="check the current slot's setup, operands and outstanding transfers")
    return Check("command_available", "error", "pass", "every command is one the design has")


def set_before_use(design, trace, commands):
    bad = [c for c in commands if c.touch and isinstance(c.touch.problem, Unset)]
    if bad:
        first = {(c.name, str(c.touch.problem)): c for c in reversed(bad)}
        problems = [f"{c} {c.touch.problem}" for c in sorted(first.values(), key=lambda c: c.index)]
        return Check("set_before_use", "error", "fail", "; ".join(problems[:4]), expected="every setting set before a command uses it",
                     got=f"{len(bad)} command(s) with an unset setting", fix_hint="issue the named configuration command first")
    return Check("set_before_use", "error", "pass", "every setting is set before a command uses it")


def local_address_bounds(design, trace, commands):
    cid, past, empty, places = "local_address_bounds", [], [], 0
    for c in commands:
        touch = c.touch
        if touch is None or touch.op == "config":
            continue
        if touch.problem is not None:
            continue  # counted below
        for place in (*touch.reads, *touch.writes):
            if not place.store:
                continue
            rows, columns = touch.extent(place)
            if touch.op == "move" and 0 in (rows, columns):
                empty.append(c)
                continue
            places += 1
            end = place.end(rows, columns)
            if end > place.store["rows"] and not place.store["wraps"]:
                past.append((c, place.name, end, place.store["rows"]))
    if past or empty:
        worst = {name: max((p for p in past if p[1] == name), key=lambda p: p[2]) for name in {p[1] for p in past}}
        problems = [f"{name} access reaches row {end} of {rows}" for name, (_, _, end, rows) in sorted(worst.items())]
        problems += [f"{len(empty)} move(s) of no rows or columns"] if empty else []
        return Check(cid, "error", "fail", "local address out of bounds: " + "; ".join(problems),
                     expected={name: p[3] for name, p in worst.items()}, got=where([p[0] for p in past] + empty),
                     fix_hint="keep every local access, with all rows and columns it moves, inside the memory")
    unknown = Counter(str(c.touch.problem) for c in commands if c.touch and c.touch.problem)
    if unknown:
        return Check(cid, "error", "not_run", "; ".join(f"{n} command(s): {why}" for why, n in unknown.most_common(3)))
    return Check(cid, "error", "pass", f"all {places} local tiles stay inside their memory")


def writes_host(command):
    touch = command.touch
    return touch is not None and any(not p.store for p in touch.writes)


def may_write_host(design):
    """Commands that write the host, or whose operands the spec does not give."""
    return {(key.partition(".")[0], name) for key, name, _, form in forms(design.isa)
            if "cases" not in form or any(t["memory"] == "host" for t in tiles(form, "writes"))}


def fence_before_return(design, trace, commands):
    cid = "fence_before_return"
    if not trace.returned:
        return Check(cid, "error", "not_run", "forward() did not return in the trace")
    if not commands:
        return Check(cid, "error", "pass", "no accelerator command to fence")
    may, at, pending, hazards, unsure = may_write_host(design), {c.event: c for c in commands}, None, [], []
    for e, event in enumerate(trace.events):
        if event["op"] == "fence":
            pending = None
        elif e in at and (at[e].name, at[e].form) in may:
            known = writes_host(at[e]) or isinstance(at[e].touch.problem, Unset)
            pending = at[e] if known or pending is None else pending
        elif event["op"] in ("load", "store") and pending is not None:
            sure = writes_host(pending) or isinstance(pending.touch.problem, Unset)
            (hazards if sure else unsure).append((event, pending))
    last = commands[-1]
    fenced = any(event["op"] == "fence" for event in trace.events[last.event + 1:])
    problems = [] if fenced else [f"no fence follows the last command ({last}) before forward() returns"]
    if hazards:
        event, store = hazards[0]
        problems.append(f"{len(hazards)} host access(es) to an output while {store} may still be storing "
                        f"(first at pc 0x{event['pc']:x}), with no fence between")
    if problems:
        return Check(cid, "error", "fail", "; ".join(problems),
                     expected="a fence after the last command, and between a store and host accesses to its output",
                     got={"fence_after_last_command": fenced, "host_accesses_during_stores": len(hazards)},
                     fix_hint="commands complete asynchronously: issue a fence after the last command (and before the host "
                              "reads results), so the outputs are in memory, and their cycles counted, when forward() returns")
    if unsure:
        return Check(cid, "error", "not_run", f"the host touches an output after {unsure[0][1]}, and the spec does not say "
                                              "whether that command writes the host")
    return Check(cid, "error", "pass", "a fence follows the last command and precedes every host access to results")


def output_store_coverage(design, trace, commands):
    cid, outputs = "output_store_coverage", [p for p in trace.params if p["output"]]
    if not trace.returned:
        return Check(cid, "warn", "not_run", "forward() did not return in the trace")
    if not outputs:
        return Check(cid, "warn", "not_run", "forward() has no outputs")
    may = may_write_host(design)
    unknown = [c for c in commands if (c.name, c.form) in may and not writes_host(c)]
    if unknown:
        return Check(cid, "warn", "not_run", f"what {len(unknown)} command(s) store is not known, first {unknown[0]}: "
                                             f"{unknown[0].touch.problem}", got=where(unknown))
    at, bits, segments = {c.event: c for c in commands}, {n: f["bits"] for n, f in design.numerics["formats"].items()}, []
    for e, event in enumerate(trace.events):
        if event["op"] == "store":  # one instruction can write different outputs across executions
            segments.append((e, f"host @0x{event['pc']:x}", event["addr"], event["addr"] + event["size"]))
        elif e in at and writes_host(at[e]):
            touch = at[e].touch
            place = next(p for p in touch.writes if not p.store)
            rows, columns = touch.extent(place)
            width = columns * bits[place.format or touch.reads[0].format] // 8
            segments += [(e, f"#{at[e].index}", place.at + r * (place.stride or 0), place.at + r * (place.stride or 0) + width)
                         for r in range(rows)]
    parts, report, ratios = [], {}, []
    for p in outputs:
        size = BYTES[p["element"]]
        lo, n = p["address"], math.prod(p["shape"]) * size
        hi, written, touching, outside = lo + n, bytearray(n), {}, set()
        for event, label, start, end in segments:
            if start < hi and lo < end:
                written[max(start, lo) - lo:min(end, hi) - lo] = b"\x01" * (min(end, hi) - max(start, lo))
                touching[event] = label
            if start < lo or end > hi:
                outside.add(event)
        past = [touching[event] for event in sorted(touching.keys() & outside)]
        missing = [i for i in range(n // size) if 0 in written[i * size:(i + 1) * size]]
        covered = n // size - len(missing)
        ratios.append(covered / (n // size))
        report[p["name"]] = {"elements": n // size, "covered": covered, "stores_past_extent": sorted(past)[:8]}
        if missing or past:
            columns = p["shape"][-1] if p["shape"] else 1
            text = f"{p['name']} {list(p['shape'])}: {covered} of {n // size} elements stored"
            if missing:
                text += f" (first unstored at [row, col] {', '.join(str(list(divmod(i, columns))) for i in missing[:4])})"
            if past:
                text += f"; {len(past)} store(s) run past its end ({', '.join(sorted(past)[:4])})"
            parts.append(text)
    if parts:
        return Check(cid, "warn", "fail", "outputs not exactly covered: " + "; ".join(parts),
                     expected="every output element stored, no store past an output's extent", got=report,
                     ratio=round(min(ratios), 4),
                     fix_hint="store every output element through that output's pointer, within its extent and at the "
                              "output's element width")
    return Check(cid, "warn", "pass", f"all {len(outputs)} output(s) are exactly covered by stores", got=report, ratio=1.0)


def forbidden_instructions(design, trace, commands, policy, checks):
    """No command is one the design forbids; the coverage rule that such a command leaves undecided says so."""
    cid, bad = "forbidden_instructions", [(c, policy.instruction(c.word, c.form)) for c in commands]
    bad = [(c, name) for c, name in bad if name]
    if not bad:
        return Check(cid, "error", "pass", f"no command is one the design forbids ({len(policy.rules)} forbidden)")
    names = sorted({name for _, name in bad})
    for check in checks:
        if check.status == "not_run" and any(name in check.message for name in names):
            check.message += f"; the design forbids them ({cid})"
    return Check(cid, "error", "fail", f"{len(bad)} command(s) issue {', '.join(names)}, forbidden by "
                                       f"{', '.join(sorted({policy.rules[name].source for name in names}))}",
                 expected="no forbidden command", got=where([c for c, _ in bad]),
                 fix_hint=f"issue only instructions the design allows; {policy.rules[names[0]].reason}")


LEGALITY = (decode_clean, command_available, set_before_use, local_address_bounds, fence_before_return, output_store_coverage)


def screen(design, trace, policy=None):
    """Whether the hardware can run a program's commands; with ``policy`` (:func:`forbidden.load`), also whether it may."""
    commands = footprints(design, trace.events)
    checks = [rule(design, trace, commands) for rule in LEGALITY]
    return checks + [forbidden_instructions(design, trace, commands, policy, checks)] if policy else checks


def transfer_limits(design, trace):
    cid = "transfer_limits"
    try:
        check_limits(design, stream(design, trace.events))
    except Refuted as error:
        return Check(cid, "error", "fail", str(error))
    except Abstained as error:
        return Check(cid, "error", "not_run", str(error))
    return Check(cid, "error", "pass", "every command stays inside the declared memories and transfer limits, and no two loads race")


@cache
def _checker() -> str:
    """One digest of Merlin's code, the checker and its Lean rules among it: a change to any of it may change a verdict."""
    return tree_digest(Path(merlin.__file__).parent, ignore=shutil.ignore_patterns("__pycache__"))


def _receipt(design, source, elf, own) -> Path | None:
    """Where the verdict on this source, binary, spec and checker is kept: in the grader's private folder, which no
    compiler under test can write. ``own`` is what the check reads of the linker's map, which names folders as well.
    None when verdicts are not reused, as for final results."""
    root = os.environ.get(execution_receipts.ENV)
    if not root or measurement.fresh() or not (lake := proofs.installed()):
        return None
    tool = build_receipts.tool(Path(lake)) if Path(lake).is_file() else str(lake)
    key = canonical_sha256([sha256_text(source), sha256_file(elf), own, design.sha256, _checker(), tool])
    return Path(root) / "proofs" / f"{key}.json"


def _read_proof(path: Path) -> whole_program.Verdict | None:
    """Bind a successful proof to its inputs, even if receipts get moved or damaged."""
    try:
        record = measurement.read(path)
        verdict = whole_program.Verdict(**record["verdict"])
        if (verdict.status == "proved" and isinstance(verdict.detail, str)
                and record["sha256"] == canonical_sha256([path.stem, asdict(verdict)])):
            return verdict
    except (OSError, TypeError, ValueError, KeyError):
        pass
    return None


def _lookup(design, source, elf):
    elf = elf.absolute()
    own = binary.own_data(elf.with_suffix(".map").read_text(), elf.with_suffix(".o"))
    receipt = _receipt(design, source, elf, own)
    found = _read_proof(receipt) if receipt else None
    return own, receipt, found


def program_result(design, source, elf):
    """Whether the binary computes what its MLIR source says. Beside it are the object file that the compiler produced
    and the linker's map. A checker that fails has decided nothing. A verdict depends only on the source, the binary,
    the spec and the checker, so it is computed once for each of these (:func:`_receipt`)."""
    # A semantic abstention is a Verdict. Unexpected exceptions must reach
    # the grader so a broken proof installation never trains the author.
    own, receipt, found = _lookup(design, source, elf)
    reused = found is not None
    if found is None:
        found = whole_program.verify(source, elf.read_bytes(), design, own)
        if receipt and found.status == "proved":
            verdict = asdict(found)
            measurement.write(receipt, {"verdict": verdict, "sha256": canonical_sha256([receipt.stem, verdict])})
    status = {"proved": "pass", "wrong": "fail", "undecided": "not_run"}[found.status]
    return Check("program_result", "error", status, found.detail, evidence={"reused": reused})


def program_result_apart(spec: Path, source: str, elf: Path, timeout_s: float) -> Check:
    """:func:`program_result` in a process of its own, so that the proofs of large programs run side by side."""
    if os.environ.get(execution_receipts.ENV) and not measurement.fresh() and proofs.installed():
        from merlin.contracts import load_design

        _, _, proof = _lookup(load_design(spec), source, elf)
        build_receipts.log("proof", proof is not None)
        if proof is not None:
            return Check("program_result", "error", "pass", proof.detail, evidence={"reused": True})
    with tempfile.NamedTemporaryFile("w", suffix=".mlir") as text:
        text.write(source)
        text.flush()
        try:
            command = [sys.executable, "-m", __name__, str(spec), text.name, str(elf)]
            done = phase_usage.run("verify", command, text=True, timeout=timeout_s)
            done.check_returncode()
            return Check(**json.loads(done.stdout.splitlines()[-1]))
        except subprocess.TimeoutExpired:
            return Check("program_result", "error", "not_run", f"no verdict within {timeout_s:g} s")
        except (subprocess.CalledProcessError, IndexError, ValueError, TypeError) as exc:
            raise RuntimeError(f"whole-program verifier failed: {done.stderr[-500:]}") from exc


RULES = (*(rule.__name__ for rule in LEGALITY), "forbidden_instructions", "transfer_limits", "program_result")


if __name__ == "__main__":
    from merlin.contracts import load_design

    print(json.dumps(asdict(program_result(load_design(Path(sys.argv[1])), Path(sys.argv[2]).read_text(), Path(sys.argv[3])))))
