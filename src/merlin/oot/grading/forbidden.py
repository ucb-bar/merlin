"""The design's forbidden instructions in what an out-of-tree compiler emits.

A design's ISA may forbid its compilers some instructions (``isa.<instruction>.compiler_use``,
:mod:`merlin.contracts.isa.policy`): Gemmini forbids its hardware loops, ``LOOP_WS`` and
``LOOP_CONV_WS`` with their configuration commands, which MX-Gemmini allows. They stay in the
generated machine dialect, so a compiler can name and recognize them, but a compiled program must
not issue them. A design that forbids nothing is not scanned.

``merlin oot check`` (the ``format`` tier) compiles one small fresh program of every family the
manifest accepts with the repository's own driver (under ``codex sandbox`` when grading, that is
when ``$MERLIN_LOOP_DENY`` is set), within one time budget, and scans what it wrote:

- every stage IR for operations of a forbidden instruction: ``<dialect>.<op>`` with the machine
  dialect's op name (:func:`merlin.contracts.dialects.machine.operations`, the instruction id in lower case),
  for each dialect of the chain and the design's generated ``<target>_isa``;
- every stage IR and an assembly artifact for ``.insn r OPCODE, FUNCT3, FUNCT7`` lines and
  ``.word`` constants, decoded with the design's instruction catalog.

A finding is an error; a program the compiler could not compile is not checked (a warning) and is
left to the ``probe`` tier. Whole-phase qualification scans the compile it already does
(:func:`fail_outcome`). An object artifact is not read: the ``rtl-checks`` tier traces the commands
``forward()`` issues and reports forbidden ones (:func:`rtl_check`), and ``merlin cca check`` lifts
a linked program.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from merlin.contracts.isa.policy import Rule, forbidden

CODE = "forbidden-instructions"
CUSTOM_OPCODES = {0: 0x0B, 1: 0x2B, 2: 0x5B, 3: 0x7B}
_INSN = re.compile(r"\.insn\s+r\s+([\w]+)\s*,\s*([\w]+)\s*,\s*([\w]+)")
_WORD = re.compile(r"\.(?:word|4byte)\s+(0x[0-9a-fA-F]+|\d+)")
_CUSTOM = re.compile(r"custom[_-]?([0-3])", re.I)


@dataclass(frozen=True)
class Policy:
    """A design's forbidden instructions with what identifies them: machine op names and encodings."""

    target: str
    rules: dict[str, Rule]  # instruction id -> rule
    modes: list[dict]  # the design's instruction catalog, in decode priority
    ops: dict[str, str]  # machine op name -> instruction id, for forbidden instructions

    def instruction(self, word: int) -> str | None:
        """The forbidden instruction ``word`` encodes, or None."""
        from merlin.contracts.isa import decode

        try:
            name = decode(self.modes, word)[0]
        except ValueError:
            return None
        return name if name in self.rules else None


def spec_dir(path: Path | str | None) -> Path | None:
    """``path`` when it is a design's ``spec`` directory, else its ``spec/`` child, else None."""
    if path is None:
        return None
    path = Path(path)
    return next((p for p in (path, path / "spec") if (p / "sw.py").is_file()), None)


def load(target: str | None = None, design: Path | str | None = None) -> Policy | None:
    """The policy of ``design`` (a design directory or its ``spec/``), else of ``$MERLIN_OOT_DESIGN``, else,
    with ``target``, of its shipped design. None when there is no design or it forbids nothing."""
    from merlin.contracts import load_design
    from merlin.contracts.dialects.machine import operations
    from merlin.oot import designs

    if design is not None:
        candidates = [design]
    elif target:
        candidates = designs.candidates(target)
    else:
        candidates = [os.environ[designs.ENV]] if os.environ.get(designs.ENV) else []
    spec = next((s for s in map(spec_dir, candidates) if s is not None), None)
    if spec is None:
        return None
    loaded = load_design(spec)
    rules = forbidden(loaded)
    if not rules:
        return None
    ops = {name: op["mode"] for name, op in operations(loaded).items() if op["mode"] in rules}
    return Policy(loaded.name, rules, loaded.isa["instructions"], ops)


def _integer(token: str) -> int | None:
    custom = _CUSTOM.fullmatch(token)
    if custom:
        return CUSTOM_OPCODES[int(custom.group(1))]
    try:
        return int(token, 0)
    except ValueError:
        return None


def scan(text: str, policy: Policy, dialects: list[str]) -> list[tuple[str, str]]:
    """``(what, instruction)`` for every forbidden instruction ``text`` holds: as an operation of one of
    ``dialects``, an ``.insn r`` line or a ``.word`` constant."""
    found = []
    prefixes = "|".join(re.escape(d) for d in sorted(set(dialects), key=len, reverse=True))
    if prefixes and policy.ops:
        names = "|".join(re.escape(op) for op in sorted(policy.ops, key=len, reverse=True))
        pattern = re.compile(rf'^\s*(?:%[^=\n]*=\s*)?"?((?:{prefixes})\.({names}))\b(?![.\w])', re.M)
        found += [(m.group(1), policy.ops[m.group(2)]) for m in pattern.finditer(text)]
    for m in _INSN.finditer(text):
        opcode, funct3, funct7 = map(_integer, m.groups())
        if None not in (opcode, funct3, funct7) and opcode < 128 and funct3 < 8 and funct7 < 128:
            instruction = policy.instruction(opcode | funct3 << 12 | funct7 << 25)
            if instruction:
                found.append((m.group(0), instruction))
    for m in _WORD.finditer(text):
        word = int(m.group(1), 0)
        if word & 0x7F in CUSTOM_OPCODES.values() and (instruction := policy.instruction(word)):
            found.append((m.group(0), instruction))
    return found


def check_repository(repo: Path, design: Path | None = None, *, timeout_s: float = 60.0, budget_s: float = 90.0,
                     max_dim: int = 32) -> list[tuple[str, str, str]]:
    """``(severity, code, message)`` findings for the ``format`` tier: compile one small fresh program of
    every accepted family (each within ``timeout_s``, all within ``budget_s``) and scan them.

    ``design`` is a design directory or its ``spec/``, else ``$MERLIN_OOT_DESIGN``; without one, or
    when it forbids nothing, nothing is checked."""
    from merlin.oot.grading.input import compile_case
    from merlin.oot.grading.probe import PROGRAMS, _jail, _run, draw, eval_seed
    from merlin.oot.repository import forms
    from merlin.oot.repository.composition import resolve
    from merlin.oot.repository.manifest import ManifestError
    from merlin.oot.repository.manifest import load as load_manifest

    try:
        manifest = load_manifest(repo)
    except ManifestError:
        return []
    policy = load(None, design)
    if policy is None or manifest.kind != "compiler":
        return []
    rules = f"the {len(policy.rules)} instruction(s) the {policy.target} ISA forbids (compiler_use)"
    if manifest.build:
        return [("warning", CODE, f"not checked against {rules}: the compiler has a build step; the probe builds it")]
    kinds = tuple(k for k in manifest.accepts if k in PROGRAMS or forms.is_form(k))
    if not kinds:
        return []
    programs = draw(len(kinds), eval_seed(None), kinds=kinds, max_dim=max_dim, unit=manifest.target,
                    manifest=manifest, design=design)
    try:
        plan = resolve(repo)
        jail = _jail(()) if os.environ.get("MERLIN_LOOP_DENY") else None
    except Exception as exc:  # noqa: BLE001 - a missing sandbox or chain is reported, not fatal here
        return [("warning", CODE, f"not checked against {rules}: {exc}")]
    dialects = [*plan.dialects.values(), f"{policy.target}_isa"]
    deadline = time.monotonic() + budget_s
    findings = []
    for program in programs:
        left = min(timeout_s, deadline - time.monotonic())
        if left < 1:
            findings.append(("warning", CODE, f"not checked against {rules}: {program.name} was not compiled "
                                              f"within the {budget_s:.0f} s budget"))
            continue
        work = Path(tempfile.mkdtemp(prefix="merlin-oot-forbidden-"))
        try:
            source, out = work / f"{program.name}.mlir", work / "out"
            out.mkdir()
            error = compile_case(_run, manifest.compile, repo, plan, program, source, out, left, jail)
            stages = _stages(out)
            if error or stages is None:
                findings.append(("warning", CODE, f"not checked against {rules}: compiling {program.name} failed "
                                                  f"({error or 'no readable compile.json'}); the probe reports "
                                                  "compile failures"))
                continue
            findings += [("error", CODE, message) for message in _violations(program.name, stages, policy, dialects)]
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return findings


def _violations(name: str, stages: list[tuple[str, Path]], policy: Policy, dialects: list[str]) -> list[str]:
    """One message per forbidden instruction in the scanned stages (the first three per stage)."""
    messages = []
    for label, path in stages:
        hits = scan(path.read_text(errors="replace"), policy, dialects)
        messages += [f"{name}: {label} holds {what} ({instruction}), forbidden by {policy.rules[instruction].why()}"
                     for what, instruction in hits[:3]]
        if len(hits) > 3:
            messages.append(f"{name}: {label} holds {len(hits) - 3} more forbidden instruction(s)")
    return messages


def fail_outcome(outcome, compiled: Path, policy: Policy | None, plan) -> None:
    """Fail a ``merlin oot run`` outcome whose compile (``compiled``, the directory of its
    ``compile.json``) holds a forbidden instruction: whole-phase qualification reuses its own compile."""
    if policy is None or not (compiled / "compile.json").is_file():
        return
    stages = _stages(compiled) or []
    found = _violations(outcome.program, stages, policy, [*plan.dialects.values(), f"{policy.target}_isa"])
    if found:
        outcome.passed = False
        outcome.detail = "; ".join([*found, *([outcome.detail] if outcome.detail else [])])


def _stages(out: Path) -> list[tuple[str, Path]] | None:
    """``(label, path)`` of every stage IR and an assembly artifact a compile record names."""
    import json

    try:
        record = json.loads((out / "compile.json").read_text())
        rows = [(f"stage {s['level']} ({s['ir']})", out / str(s["ir"])) for s in record.get("stages") or ()]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    artifact = record.get("artifact")
    if isinstance(artifact, str) and Path(artifact).suffix in (".s", ".S"):
        rows.append((f"artifact {artifact}", out / artifact))
    return [(label, path) for label, path in rows if path.resolve().is_relative_to(out.resolve()) and path.is_file()]


def rtl_check(commands: list, checks: list, policy: Policy):
    """The ``forbidden_instructions`` check of ``merlin oot rtl-checks`` on one traced command stream.

    Each command's opcode and funct decode with the design's catalog. A forbidden command fails the
    check, and the store-coverage check it makes undecidable says why it was not run.
    """
    from merlin.oot.grading.rtlchecks import Check, _where

    cid = "forbidden_instructions"
    bad = [(c, policy.instruction(c.opcode | c.funct << 25)) for c in commands]
    bad = [(c, instruction) for c, instruction in bad if instruction]
    if not bad:
        return Check(cid, "error", "pass", f"no command is one the design forbids ({len(policy.rules)} forbidden)")
    names = sorted({instruction for _, instruction in bad})
    sources = sorted({policy.rules[instruction].source for instruction in names})
    for check in checks:
        if check.id == "output_store_coverage" and check.status == "not_run" and any(n in check.message for n in names):
            check.message += f"; the design forbids them ({cid})"
    return Check(cid, "error", "fail",
                 f"{len(bad)} command(s) issue {', '.join(names)}, forbidden by {', '.join(sources)}",
                 expected="no forbidden command", got=_where([c for c, _ in bad]),
                 fix_hint=f"issue only instructions the design allows; {policy.rules[names[0]].reason}")


__all__ = ["CODE", "Policy", "check_repository", "fail_outcome", "load", "rtl_check", "scan", "spec_dir"]
