"""The design's forbidden instructions in what an out-of-tree compiler emits.

A design's ISA may forbid its compilers some instructions (``isa.<instruction>.compiler_use``,
:mod:`merlin.contracts.isa.policy`): Gemmini forbids its hardware loops, ``LOOP_WS`` and
``LOOP_CONV_WS`` with their configuration commands, which MX-Gemmini allows. They stay in the
generated machine dialect, so a compiler can name and recognize them, but a compiled program must
not issue them. A design that forbids nothing is not scanned.

``merlin oot check`` (the ``format`` tier) compiles one small fresh program of every accepted
family that has one with the repository's own driver (under ``codex sandbox`` when grading, that is
when ``$MERLIN_LOOP_DENY`` is set), within one time budget, and scans what it wrote.
A compiler with a build step is not compiled here. The scan reads:

- every stage IR for operations of a forbidden instruction: ``<dialect>.<op>`` with the machine
  dialect's op name (:func:`merlin.contracts.dialects.machine.operations`, the instruction id in lower case),
  for each dialect of the chain and the design's generated ``<target>_isa``;
- inline assembly in stage IR for ``.insn r OPCODE, FUNCT3, FUNCT7`` and ``.word`` encodings;
- supplied assembly, RISC-V objects and linked executables, at executable instruction boundaries.

A finding is an error; a program the compiler could not compile is not checked (a warning) and is
left to the ``probe`` tier. Whole-phase qualification scans the compile it already does
(:func:`fail_outcome`). The ``rtl-checks`` tier independently traces the commands ``forward()``
issues and reports forbidden ones (:func:`rtl_check`).
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from subprocess import TimeoutExpired
from typing import TYPE_CHECKING

from xdsl.dialects.builtin import ModuleOp
from xdsl.utils.exceptions import ParseError

from merlin.compiler.frontend import ir
from merlin.contracts.isa.policy import Rule, forbidden
from merlin.infra.disassembly import instruction_line
from merlin.infra.processes import ToolError, run
from merlin.infra.riscv_assembly import r_operands, statements
from merlin.infra.toolchains import ToolNotFound

if TYPE_CHECKING:
    from merlin.oot.repository.driver import CompileSandbox

CODE = "forbidden-instructions"
CUSTOM_OPCODES = {0: 0x0B, 1: 0x2B, 2: 0x5B, 3: 0x7B}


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
    """Resolve an explicit, configured or shipped design. A selected spec must match a supplied target."""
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
        if target is not None and design is not None:
            raise ValueError(f"{design}: missing design spec for compiler target {target!r}")
        return None
    loaded = load_design(spec)
    if target is not None and loaded.name != target:
        raise ValueError(f"design {loaded.name!r} does not match compiler target {target!r}")
    rules = forbidden(loaded)
    if not rules:
        return None
    ops = {name: op["mode"] for name, op in operations(loaded).items() if op["mode"] in rules}
    return Policy(loaded.name, rules, loaded.isa["instructions"], ops)


def _integer(token: str) -> int | None:
    suffix = token.lower().removeprefix("custom")
    if token.lower().startswith("custom") and suffix.removeprefix("_").removeprefix("-") in ("0", "1", "2", "3"):
        return CUSTOM_OPCODES[int(suffix[-1])]
    try:
        return int(token, 0)
    except ValueError:
        return None


def _assembly_instructions(text, policy):
    for statement in statements(text):
        if fields := r_operands(statement):
            if len(fields) < 3:
                continue
            opcode, funct3, funct7 = map(_integer, fields[:3])
            if None in (opcode, funct3, funct7) or not (0 <= opcode < 128 and 0 <= funct3 < 8 and 0 <= funct7 < 128):
                continue
            word = opcode | funct3 << 12 | funct7 << 25
        else:
            directive, *operands = statement.split(maxsplit=1)
            if directive not in (".word", ".4byte") or not operands:
                continue
            for value in operands[0].split(","):
                word = _integer(value.strip())
                if word is not None and word & 0x7f in CUSTOM_OPCODES.values():
                    if instruction := policy.instruction(word & 0xffffffff):
                        yield statement, instruction
            continue
        if instruction := policy.instruction(word):
            yield statement, instruction


def scan(text: str, policy: Policy, dialects: list[str], *, assembly: bool = False) -> list[tuple[str, str]]:
    """Decode forbidden operations and inline assembly from MLIR, or scan an assembler artifact."""
    if assembly:
        return list(_assembly_instructions(text, policy))
    return scan_module(ir.parse_stage(text), policy, dialects)


def scan_module(module: ModuleOp, policy: Policy, dialects: list[str]) -> list[tuple[str, str]]:
    """Inspect a parsed stage without reparsing it or loading candidate dialect code."""
    names = {f"{dialect}.{op}": instruction for dialect in dialects for op, instruction in policy.ops.items()}
    hits = []
    for op in module.walk():
        name = ir.op_name(op)
        if name in names:
            hits.append((name, names[name]))
        if name == "llvm.inline_asm":
            asm = op.get_attr_or_prop("asm_string")
            if asm is not None:
                hits.extend(_assembly_instructions(asm.data, policy))
        if name == "builtin.module" and (asm := op.get_attr_or_prop("llvm.module_asm")):
            for record in getattr(asm, "data", ()):
                hits.extend(_assembly_instructions(record.data, policy))
    return hits


def describe_hit(label: str, hit: tuple[str, str], policy: Policy) -> str:
    what, instruction = hit
    return f"{label} holds {what} ({instruction}), forbidden by {policy.rules[instruction].why()}"


def check_binary(path: Path, policy: Policy | None, *, timeout_s: float = 120) -> str:
    """Check executable RISC-V instruction boundaries, including mixed RVC code."""
    if policy is None:
        return ""
    from merlin.common.text import hexadecimal
    from merlin.runtime.artifact import llvm_tool

    encodings = [(mode["mask"], mode["match"]) for mode in policy.modes if mode["id"] in policy.rules]
    try:
        with path.open("rb") as stream:
            header = stream.read(20)
        if header[:4] != b"\x7fELF" or header[5:6] != b"\x01" or header[18:20] != b"\xf3\x00":
            raise ValueError("expected a little-endian RISC-V ELF")
        disassembly = run([llvm_tool("llvm-objdump"), "-d", path], timeout=timeout_s).output
        for line in disassembly.splitlines():
            if parsed := instruction_line(line):
                address, body = parsed
                raw = body.partition("\t")[0].split()
                if len(raw) == 4 and all(len(byte) == 2 and hexadecimal(byte) for byte in raw):
                    # LLVM prints undecoded/data directives as individual little-endian bytes.
                    word = "".join(reversed(raw))
                else:
                    word = raw[0]
                if len(word) == 8 and hexadecimal(word):
                    encoded = int(word, 16)
                    if any(encoded & mask == match for mask, match in encodings):
                        if name := policy.instruction(encoded):
                            return f"{path.name} at 0x{address:x} holds {name}, forbidden by {policy.rules[name].why()}"
    except (OSError, ValueError, ToolError, ToolNotFound, TimeoutExpired) as exc:
        return f"could not verify {path.name}: {exc}"
    return ""


def check_assembly(path: Path, policy: Policy, repo: Path, *, timeout_s: float,
                   jail: CompileSandbox | None = None) -> str:
    """Assemble with the target's linker driver so sections and preprocessor flags match execution."""
    from merlin.oot.repository.driver import run_command
    from merlin.runtime.toolchain import Tools, ToolsMissing

    try:
        tools = Tools.find(repo=repo)
        with tempfile.TemporaryDirectory(prefix="merlin-oot-policy-") as scratch:
            obj = Path(scratch) / path.with_suffix(".o").name
            sandbox = jail.with_scratch(Path(scratch)) if jail is not None else None
            argv = (str(tools.cc), *tools.cflags, "-c", "{assembly}", "-o", "{object}")
            error = run_command(argv, repo, {"assembly": str(path), "object": str(obj)}, timeout_s,
                                sandbox, tools.compile_env())
            if error:
                return f"could not assemble {path.name}: {error}"
            return check_binary(obj, policy, timeout_s=timeout_s)
    except (OSError, ValueError, ToolsMissing, TimeoutExpired) as exc:
        return f"could not verify {path.name}: {exc}"


def check_repository(repo: Path, design: Path | None = None, *, timeout_s: float = 60.0, budget_s: float = 90.0,
                     max_dim: int = 32) -> list[tuple[str, str, str]]:
    """``(severity, code, message)`` findings for the ``format`` tier: compile one small fresh program of
    every accepted family that has one (each within ``timeout_s``, all within ``budget_s``) and scan them.
    A warning names the families without one, or an error if no other is left. Nothing is compiled when the
    compiler has a build step.

    ``design`` is a design directory or its ``spec/``, else ``$MERLIN_OOT_DESIGN``; without one, or
    when it forbids nothing, nothing is checked."""
    from merlin.oot.grading.input import compile_case
    from merlin.oot.grading.probe import PROGRAMS, _jail, _run, draw, eval_seed, kinds_for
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
    kinds = tuple(k for k in kinds_for(None, manifest) if k in PROGRAMS or forms.is_form(k))
    undrawn = ", ".join(k for k in manifest.accepts if k not in kinds)
    findings = [("warning" if kinds else "error", CODE,
                 f"not checked against {rules}: no program can be drawn for {undrawn}")] if undrawn else []
    if not kinds:
        return findings
    if manifest.build:
        return [*findings, ("warning", CODE, f"not checked against {rules}: the compiler has a build step; "
                                             "the probe builds it")]
    programs = draw(len(kinds), eval_seed(None), kinds=kinds, max_dim=max_dim, unit=manifest.target,
                    manifest=manifest, design=design)
    try:
        plan = resolve(repo)
        jail = _jail(()) if os.environ.get("MERLIN_LOOP_DENY") else None
    except Exception as exc:  # noqa: BLE001 - a missing sandbox or chain is reported, not fatal here
        return [*findings, ("warning", CODE, f"not checked against {rules}: {exc}")]
    deadline = time.monotonic() + budget_s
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
            if error.startswith(f"{CODE}:"):
                findings.append(("error", CODE, f"{program.name}: {error}"))
            elif error:
                findings.append(("warning", CODE, f"not checked against {rules}: compiling {program.name} failed "
                                                  f"({error}); the probe reports compile failures"))
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return findings


def _violations(name: str, stages: list[tuple[str, Path]], policy: Policy, dialects: list[str]) -> list[str]:
    """One message per forbidden instruction in the scanned stages (the first three per stage)."""
    messages = []
    for label, path in stages:
        try:
            hits = scan(path.read_text(), policy, dialects, assembly=path.suffix.lower() == ".s")
        except (OSError, ValueError, ParseError, ToolNotFound, TimeoutExpired) as exc:
            messages.append(f"{name}: could not verify {label}: {exc}")
            continue
        messages += [describe_hit(f"{name}: {label}", hit, policy) for hit in hits[:3]]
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
    """``(label, path)`` of every stage IR a compile record names."""
    import json

    try:
        record = json.loads((out / "compile.json").read_text())
        rows = [(f"stage {s['level']} ({s['ir']})", out / str(s["ir"])) for s in record.get("stages") or ()]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return [(label, path) for label, path in rows if path.resolve().is_relative_to(out.resolve()) and path.is_file()]


def rtl_check(commands: list, checks: list, policy: Policy):
    """The ``forbidden_instructions`` check of ``merlin oot rtl-checks`` on one traced command stream.

    Each command word is decoded with the design's catalog. A forbidden command fails the
    check, and the store-coverage check it makes undecidable says why it was not run.
    """
    from merlin.oot.grading.rtlchecks import Check, _where

    cid = "forbidden_instructions"
    bad = [(c, policy.instruction(c.instruction)) for c in commands]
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


__all__ = ["CODE", "Policy", "check_assembly", "check_binary", "check_repository", "describe_hit", "fail_outcome", "load",
           "rtl_check", "scan", "scan_module", "spec_dir"]
