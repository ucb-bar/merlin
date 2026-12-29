"""Advisory checks on the accelerator commands a compiled program issues: ``merlin oot rtl-checks``.

``merlin oot run`` checks the numbers a compiled program computes. These checks read the accelerator command
stream that computed them and report breaks of the hardware's rules, as the design's ``spec/`` declares them
(:mod:`merlin.oot.grading.command_checks` lists the rules). They are advisory: a grade never passes or fails on
them, and a clean result means the stream is legal, not that its numbers are right; ``--gate RULE,...``
(:func:`gated`) makes the named rules fail the tier and leaves the others advisory. ``merlin oot spec-test``
compares the spec itself with the RTL.

Recovering the stream. For each program drawn (as ``merlin oot run`` draws them, with the same seeded inputs),
the repository's driver compiles it and ``forward.o`` is linked into a *trace harness*: it calls ``forward()``
once and holds no expected values. The ELF runs on Spike with an instruction and commit log
(``spike -l --log-commits``) and without an accelerator model: every RISC-V custom instruction (custom-0..3)
traps as an illegal instruction and the harness's handler skips it. The log replays every register write, so
each command's ``rs1``/``rs2`` values are known where it issues; fences, and host loads and stores that touch
an output array, stay in program order. Only ``forward()`` is traced, from its entry to its return. Without the
model a command that returns a value reads 0 and the outputs are not computed: the trace is what ``forward()``
issues, which is all the checks read. A model that executes each command at once could not see a race such as a
missing final fence; the trace can.

A check that cannot be decided is reported as not run with its reason, never as a pass.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from merlin.common import cpu_pool
from merlin.contracts.isa.host import HostMachine
from merlin.oot import designs
from merlin.oot.engines import NotMeasured, ToolsMissing, watchdog
from merlin.oot.grading import command_checks, forbidden
from merlin.oot.grading.input import compile_case
from merlin.oot.grading.probe import (
    Program,
    _jail,
    _run,
    draw,
    eval_seed,
    kinds_for,
)
from merlin.oot.grading.run import (
    Param,
    Tools,
    _array,
    _grading_artifact,
    default_out,
    jobs_for,
    ordered,
    program_inputs,
    prototype,
    signature,
)
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import load

SCHEMA = "merlin.oot.rocc_trace"
NM = "riscv64-unknown-elf-nm"
CUSTOM = {0x0B: 0, 0x2B: 1, 0x5B: 2, 0x7B: 3}  # RISC-V custom-N major opcodes
MRET = 0x30200073
NOTE = (
    "ADVISORY hardware-legality checks over the accelerator command stream forward() issued (recovered "
    "from a Spike commit log; every rule and bound comes from the design's spec). Does NOT gate "
    "pass/fail. A clean result means the command stream is hardware-legal, not that the numbers are correct, and no "
    "finding says how a kernel should be scheduled or tiled. A check reported as not run did NOT run and is not a pass."
)


class SpecMissing(ToolsMissing):
    """The target has no design spec to check against: a grader error, like a missing engine."""


# ---- recovering the command stream ------------------------------------------------------------


@dataclass
class Trace:
    """What ``forward()`` did that the checks read: commands with operands, fences, host accesses to outputs.

    ``events`` are in program order: ``{"op": "rocc", "pc", "insn", "rs1", "rs2"}``, ``{"op": "fence", "pc"}``,
    ``{"op": "store", "pc", "addr", "size"}`` and ``{"op": "load", "pc", "addr"}`` (host accesses that touch
    an output). ``params`` are ``forward``'s parameters with the address each was passed.
    """

    program: str
    params: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    returned: bool = False
    error: str = ""

    def to_json(self) -> dict:
        return {"schema": SCHEMA, **asdict(self)}

    @classmethod
    def from_json(cls, doc: dict) -> Trace:
        if doc.get("schema") != SCHEMA:
            raise ValueError(f"expected schema {SCHEMA}, found {doc.get('schema')!r}")
        return cls(doc["program"], doc["params"], doc["events"], doc["returned"], doc.get("error", ""))


TRACE_HARNESS = """/* merlin oot rtl-checks: {name}. Calls forward() once on Spike without the accelerator model:
   the handler skips every RoCC command, and the commit log records the registers it read. No expected values. */
#include <stdint.h>
#include <stdio.h>

{prototype};
void tohost_exit(uintptr_t code);

{arrays}
__attribute__((interrupt("machine"), aligned(4))) static void merlin_skip_rocc(void) {{
  uintptr_t cause, insn, epc;
  __asm__ volatile("csrr %0, mcause" : "=r"(cause));
  __asm__ volatile("csrr %0, mtval" : "=r"(insn));
  uintptr_t op = insn & 0x7f;
  if (cause == 2 && (insn & 3) == 3 && (op == 0x0b || op == 0x2b || op == 0x5b || op == 0x7b)) {{
    __asm__ volatile("csrr %0, mepc" : "=r"(epc));
    __asm__ volatile("csrw mepc, %0" :: "r"(epc + 4));
    return;
  }}
  tohost_exit(0x100 + cause);
}}

int main(void) {{
  __asm__ volatile("csrw mtvec, %0" :: "r"(merlin_skip_rocc));
  forward({call});
  printf("merlin-oot-rtl-trace returned\\n");
  return 0;
}}
"""


def trace_harness(name: str, params: list[Param], inputs: list) -> str:
    """The C source that calls ``forward`` once on ``inputs`` and skips each RoCC command."""
    ins = [p for p in params if not p.output]
    arrays = [_array(p.ctype, p.name, x) for p, x in zip(ins, inputs, strict=True)]
    for p in params:
        if p.output:
            fill = f"{{[0 ... {p.size - 1}] = ({p.ctype})0x5a5a5a5a}}"
            arrays.append(f"{p.ctype} {p.name}[{p.size}] __attribute__((aligned(64))) = {fill};\n")
    return TRACE_HARNESS.format(name=name, prototype=prototype(params), arrays="\n".join(arrays),
                                call=", ".join(p.name for p in params))  # fmt: skip


def load_size(bits: int) -> int | None:
    """Bytes a scalar RISC-V load reads; None for any other instruction."""
    if bits & 3 == 3:
        return 1 << (bits >> 12 & 3) if bits & 0x7F in (0x03, 0x07) and bits >> 12 & 7 != 7 else None
    kind = bits & 3, bits >> 13 & 7  # compressed: c.fld, c.lw, c.ld and their stack forms
    return {(0, 1): 8, (0, 2): 4, (0, 3): 8, (2, 1): 8, (2, 2): 4, (2, 3): 8}.get(kind)


def parse_log(lines: Iterable[str], entry: int, params: list[Param], program: str, *, stack_args=(),
              routines: frozenset[int] | None = None) -> Trace:
    """Replay a ``spike -l --log-commits`` log and keep what ``forward`` (entered at ``entry``) did.

    With the entry points of the compiler's own ``routines``, also keep every load and store of the host, with
    whether one of those routines made it (``"in_routine"``)."""
    trace = Trace(program)
    regs = [0] * 32
    window = trap = False
    ret, last_bits, ranges = None, 0, []
    every, leave, kept = routines is not None, None, None  # leave: where the routine being run returns to
    saved = lambda: [regs[i] for i in (2, 3, 4, 8, 9, *range(18, 28))]  # noqa: E731 - what a callee preserves
    for line in lines:
        if not line.startswith("core"):
            continue
        body = line.split(":", 1)[1].strip()
        if body.startswith(("exception", "trap")):
            if window and not trap:
                trap = True
                kind = body.split()[1].rstrip(",")
                if kind != "trap_illegal_instruction" or not (last_bits & 3 == 3 and last_bits & 0x7F in CUSTOM):
                    trace.error = f"forward() raised {kind} at {body.split('epc', 1)[-1].strip()}"
            continue
        tokens = body.split()
        if not tokens or tokens[0].startswith((">>>>", "tval")):
            continue
        if tokens[0].startswith("0x"):  # an instruction about to execute (-l)
            pc, bits = int(tokens[0], 16), int(tokens[1].strip("()"), 16)
            if not window:
                if pc != entry:
                    continue
                window, ret = True, regs[1]
                addresses = [*regs[10:18], *stack_args][:len(params)]
                if len(addresses) != len(params):
                    trace.error = "forward() is missing addresses for stack arguments"
                    break
                for p, address in zip(params, addresses, strict=True):
                    nbytes = p.size * command_checks.BYTES.get(p.element, 1)
                    trace.params.append({"name": p.name, "element": p.element, "shape": list(p.shape),
                                         "output": p.output, "address": address})  # fmt: skip
                    if p.output:
                        ranges.append((address, address + nbytes))
            elif pc == ret and not trap:
                trace.returned = True
                break
            if trap:
                continue
            last_bits, op = bits, bits & 0x7F
            if every:
                if pc == leave:
                    if saved() != kept:
                        trace.error = f"the device routine that returns to 0x{pc:x} changed a register its caller keeps"
                    leave = None
                if leave is None and pc in routines:
                    leave, kept = regs[1], saved()
                if leave is not None and op == 0x73 and bits >> 12 & 7:
                    trace.error = f"a device routine accesses a control register at 0x{pc:x}, so it may behave differently elsewhere"
            if bits & 3 == 3 and op in CUSTOM:
                trace.events.append({"op": "rocc", "pc": pc, "insn": bits, "rs1": regs[(bits >> 15) & 31],
                                     "rs2": regs[(bits >> 20) & 31]})  # fmt: skip
            elif op == 0x0F and (bits >> 12) & 7 == 0 and bits >> 24 & 15 and bits >> 20 & 15:  # one that orders something
                trace.events.append({"op": "fence", "pc": pc})
            continue
        if len(tokens) < 3 or not tokens[1].startswith("0x"):
            continue
        pc, bits = int(tokens[1], 16), int(tokens[2].strip("()"), 16)  # a committed instruction and its writes
        i = 3
        while i < len(tokens):
            token = tokens[i]
            if token == "mem" and i + 1 < len(tokens):
                addr = int(tokens[i + 1], 16)
                stored = i + 2 < len(tokens) and tokens[i + 2].startswith("0x")
                size = (len(tokens[i + 2]) - 2) // 2 if stored else 1
                if window and not trap and bits & 3 == 3 and bits & 127 in CUSTOM:
                    # An enabled Spike extension reports DMA bytes on the RoCC commit.
                    # They belong to the accelerator command, never to a scalar host store.
                    if every:
                        trace.events.append({"op": "device_store" if stored else "device_load",
                                             "pc": pc, "addr": addr, "size": size})
                elif every and window and not trap:
                    trace.events.append({"op": "store" if stored else "load", "pc": pc, "addr": addr,
                                         "size": size if stored else load_size(bits), "in_routine": leave is not None})
                elif window and not trap and any(lo < addr + size and addr < hi for lo, hi in ranges):
                    trace.events.append({"op": "store", "pc": pc, "addr": addr, "size": size} if stored else
                                        {"op": "load", "pc": pc, "addr": addr})  # fmt: skip
                i += 3 if stored else 2
            elif token[0] == "x" and token[1:].isdigit() and i + 1 < len(tokens):
                if token != "x0":
                    regs[int(token[1:])] = int(tokens[i + 1], 16)
                i += 2
            else:
                i += 2 if i + 1 < len(tokens) and tokens[i + 1].startswith("0x") else 1
        if trap and bits == MRET:
            trap = False
    if not window:
        trace.error = trace.error or "forward() was never entered"
    elif not trace.returned and not trace.error:
        trace.error = "forward() did not return"
    return trace


def _trace_symbols(tools: Tools, elf: Path, params: list[Param]) -> tuple[int, list[int]]:
    """Resolve the entry and the harness arrays passed as RV64 stack arguments."""
    out = subprocess.run([str(tools.bin / NM), str(elf)], capture_output=True, text=True, check=True).stdout
    names = {p.name for p in params[8:]}
    found = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        address, kind, name = parts
        if (name == "forward" and kind in "Tt") or (name in names and kind in "BbDdRrSsGg"):
            found[name] = int(address, 16)
    missing = {"forward", *names} - found.keys()
    if missing:
        raise ValueError(f"{elf.name} is missing trace symbols: {', '.join(sorted(missing))}")
    return found["forward"], [found[p.name] for p in params[8:]]


def functions(tools: Tools, binary: Path) -> dict[str, int]:
    """The global functions a binary defines."""
    out = subprocess.run([str(tools.bin / NM), str(binary)], capture_output=True, text=True, check=True).stdout
    return {row[2]: int(row[0], 16) for row in map(str.split, out.splitlines()) if len(row) == 3 and row[1] in "TW"}


def device_routines(tools: Tools, dest: Path, record: dict) -> frozenset[str]:
    """The routines that came from the compiler under test, when Merlin compiled the host program around them."""
    device = (record.get("host_compilation") or {}).get("device_artifact")
    return frozenset(functions(tools, dest / "compile" / device)) if device else frozenset()


def spike(tools: Tools) -> Path:
    """Spike and ``nm`` from the toolchain; raises ToolsMissing when either is absent."""
    path = tools.bin / "spike"
    for tool in (path, tools.bin / NM):
        if not tool.is_file():
            raise ToolsMissing(f"no {tool.name} in {tools.bin}")
    return path


def cpu(design) -> str:
    """Spike's name for the instruction set of the CPU that runs a design's host code."""
    return f"rv64{HostMachine.extended('imafdc', design.software)}_zicntr_zihpm"


def capture(tools: Tools, elf: Path, params: list[Param], program: str, *, timeout_s: float = 300.0,
            isa: str | None = None, routines: frozenset[str] | None = None) -> Trace:  # fmt: skip
    """Stream Spike's commit log and retain the events in ``forward``; raises NotMeasured at the time limit."""
    entry, stack_args = _trace_symbols(tools, elf, params)
    starts = None if routines is None else frozenset(at for name, at in functions(tools, elf).items() if name in routines)
    command = [str(spike(tools)), "-l", "--log-commits", *([f"--isa={isa}"] if isa else []), str(elf)]
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                          errors="replace", env=cpu_pool.child_env()) as proc, watchdog(proc, timeout_s, "spike"):
        trace = parse_log(proc.stderr, entry, params, program, stack_args=stack_args, routines=starts)
        for _ in proc.stderr:
            pass  # Spike can still log its exit path after forward returns.
        proc.wait()
    return trace


# ---- running programs -------------------------------------------------------------------------


@dataclass
class ProgramChecks:
    program: str
    family: str
    shape: dict[str, int]
    checks: list[command_checks.Check] = field(default_factory=list)
    error: str = ""  # why no trace was taken (compile, link, the trace itself)
    not_measured: bool = False  # the clock stopped the trace
    commands: int = 0
    trace: str | None = None


@dataclass
class Report:
    target: str
    seed: int
    programs: list[dict] = field(default_factory=list)
    results: list[ProgramChecks] = field(default_factory=list)
    build_error: str | None = None
    out: str = ""
    unverified: dict[str, str] = field(default_factory=dict)  # passes that no program showed right or wrong: why


def rtl_checks(
    repo: Path,
    *,
    count: int = 3,
    seed: int | None = None,
    families: tuple[str, ...] | None = None,
    sandbox: bool = False,
    out: Path | None = None,
    timeout_s: float = 300.0,
    max_dim: int = 16,
    isa: str | None = None,
    tools: Tools | None = None,
    design: Path | None = None,
    passes: bool = False,
) -> Report:
    """Compile ``count`` fresh programs, trace each one's command stream on Spike and run every check on it.

    ``passes`` also compares each program with and without every pass (:mod:`merlin.oot.grading.pass_checks`)."""
    manifest = load(repo)
    plan = resolve(repo)
    described = command_checks.load(manifest.target, design)
    if described is None:
        raise SpecMissing(f"no design spec for target {manifest.target!r}; pass --design or set {designs.ENV}")
    policy = forbidden.load(manifest.target, design)
    tools = tools or Tools.find(repo=repo)
    spike(tools)  # raises ToolsMissing before any work
    seed = eval_seed(seed)
    programs = draw(count, seed, kinds=kinds_for(families, manifest), max_dim=max_dim, unit=manifest.target,
                    manifest=manifest, design=design)
    if passes and {"matmul", "dispatch"} & set(families or manifest.accepts):
        from merlin.oot.grading.pass_checks import chosen

        programs += chosen(described)
    out = (out or default_out("rtl-checks", seed)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = Report(manifest.target, seed, [p.describe() for p in programs], out=str(out))
    jail = _jail(()) if sandbox else None
    env = tools.compile_env()
    if manifest.build:
        with cpu_pool.slot(label="build compiler"):
            report.build_error = _run(manifest.build, repo, {}, timeout_s * 4, jail, env) or None
        if report.build_error:
            return report

    def one(index):
        program = programs[index]
        with cpu_pool.slot(label=f"rtlchecks {program.name}"):
            result = ProgramChecks(program.name, program.family, program.shape)
            try:
                trace = _trace(repo, manifest.compile, plan, program, index, seed, out / program.name, described, tools=tools,
                               timeout_s=timeout_s, jail=jail, env=env, isa=isa)  # fmt: skip
            except NotMeasured as exc:
                trace, result.not_measured = f"trace: {exc}", True
            if isinstance(trace, str):
                result.error = trace
            else:
                result.trace = str(out / program.name / "trace.json")
                Path(result.trace).write_text(json.dumps(trace.to_json()) + "\n")
                if trace.error and not trace.events:
                    result.error = f"trace: {trace.error}"
                else:
                    elf = out / program.name / f"{program.name}.trace.elf"
                    result.checks = [*command_checks.screen(described, trace, policy),
                                     command_checks.transfer_limits(described, trace),
                                     command_checks.program_result(described, program.text, elf)]
                    result.commands = sum(e["op"] == "rocc" for e in trace.events)
                    if trace.error:
                        result.checks.insert(0, command_checks.Check("trace", "error", "fail", trace.error))
        return result

    report.results = ordered(one, range(len(programs)), jobs_for(len(programs)))
    if passes:
        from merlin.oot.grading.pass_checks import check_passes

        found, report.unverified = check_passes(repo, programs, described, seed, out / "passes", tools=tools,
                                                timeout_s=timeout_s, jail=jail, env=env, isa=isa)
        for result, check in zip(report.results, found, strict=True):
            result.checks.append(check)
    return report


def _trace(repo, command, plan, program: Program, index: int, seed: int, dest: Path, design, *, tools: Tools,
           timeout_s: float, jail, env, isa, every: bool = False) -> Trace | str:  # fmt: skip
    """Compile ``program``, link it into a trace harness and capture its trace; a string says what failed."""
    elf = build(repo, command, plan, program, index, seed, dest, tools=tools, timeout_s=timeout_s, jail=jail, env=env)
    if isinstance(elf, str):
        return elf
    record = json.loads((dest / "compile" / "compile.json").read_text())
    try:
        return capture(tools, elf, signature(program.text), program.name, timeout_s=timeout_s, isa=isa or cpu(design),
                       routines=device_routines(tools, dest, record) if every else None)
    except NotMeasured:
        raise
    except ValueError as exc:
        return f"trace: {exc}"


def build(repo, command, plan, program: Program, index: int, seed: int, dest: Path, *, tools: Tools, timeout_s: float,
          jail, env) -> Path | str:  # fmt: skip
    """Compile ``program`` and link it into a trace harness: the ELF, or a string that says what failed. The object file
    that the compiler produced and the linker's map stay beside it, as ``.o`` and ``.map``."""
    work = Path(tempfile.mkdtemp(prefix="merlin-oot-"))
    try:
        source, compiled = work / f"{program.name}.mlir", work / "out"
        compiled.mkdir()
        error = compile_case(_run, command, repo, plan, program, source, compiled, timeout_s, jail, env)
        if error:
            return f"compile: {error}"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(compiled, dest / "compile")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return linked(repo, plan.manifest.target, program, index, seed, dest, tools=tools, env=env)


def linked(repo, target, program: Program, index: int, seed: int, dest: Path, *, tools: Tools, env) -> Path | str:
    """Link what the compiler left of ``program`` in ``dest / "compile"`` into a trace harness, as :func:`build` says."""
    record = json.loads((dest / "compile" / "compile.json").read_text())
    params = signature(program.text)
    try:
        artifact, libraries = _grading_artifact(dest / "compile", record, len(params), tools, repo)
    except ValueError as exc:
        return f"link: {exc}"
    inputs = program_inputs(program, params, target, env, seed, index)
    (dest / "trace.c").write_text(trace_harness(program.name, params, inputs))
    elf = dest / f"{program.name}.trace.elf"
    made = elf.with_suffix(".o")
    if artifact.suffix == ".o":
        shutil.copyfile(artifact, made)
    elif (done := subprocess.run([str(tools.cc), *tools.cflags, "-c", str(artifact), "-o", str(made)], capture_output=True, text=True)).returncode:
        return f"link: {done.stderr[-2000:]}"
    error = tools.link([dest / "trace.c", made], elf, link_inputs=libraries, map_file=elf.with_suffix(".map"))
    return f"link: {error}" if error else elf


# ---- the verdict ------------------------------------------------------------------------------


def _detail(check: command_checks.Check) -> str:
    if check.status == "not_run":
        return f"not run: {check.message}"
    if check.status == "pass":
        return check.message
    parts = [check.message, f"expected {check.expected}", f"got {check.got}"]
    return "; ".join(parts + ([f"fix: {check.fix_hint}"] if check.fix_hint else []))


def redact(result: ProgramChecks) -> dict:
    """The per-program entry of the historical treatment: verdict, findings and the checks not run, answer-free."""
    findings = [{k: getattr(c, k) for k in ("id", "severity", "message", "expected", "got", "ratio", "fix_hint")}
                for c in result.checks if c.status == "fail"]  # fmt: skip
    not_run = [{"id": c.id, "reason": c.message} for c in result.checks if c.status == "not_run"]
    if result.error:
        not_run.insert(0, {"id": "trace", "reason": result.error})
    verdict = "not_measured" if result.not_measured else "error" if result.error else "fail" if findings else "pass"
    return {"program": result.program, "verdict": verdict, "commands": result.commands, "findings": findings,
            "not_run": not_run}  # fmt: skip


def _unmeasured(programs: list[str]) -> str:
    return f"; not measured: {', '.join(programs)}" if programs else ""


def verdict(report: Report) -> dict:
    """An advisory grading verdict: one check per (program, rule), named ``<program>/<rule>``."""
    checks = []
    if report.build_error:
        checks.append({"name": "build", "passed": False, "detail": f"not run: build: {report.build_error}"})
    for r in report.results:
        if r.error:
            checks.append({"name": f"{r.program}/trace", "passed": None if r.not_measured else False,
                           "detail": f"not run: {r.error}"})  # fmt: skip
        checks += [{"name": f"{r.program}/{c.id}", "passed": c.status == "pass", "detail": _detail(c)}
                   for c in r.checks]  # fmt: skip
    findings = sum(c.status == "fail" for r in report.results for c in r.checks)
    not_run = sum(c["detail"].startswith("not run:") for c in checks)
    not_measured = [r.program for r in report.results if r.not_measured]
    summary = (f"advisory RTL checks: {findings} finding(s) over {len(report.results)} program(s) on {report.target} "
               f"command streams, {not_run} check(s) not run (seed {report.seed}); never gates{_unmeasured(not_measured)}")  # fmt: skip
    return {
        "passed": bool(checks) and all(c["passed"] for c in checks), "advisory": True, "summary": summary,
        "checks": checks, "not_measured": not_measured, "seed": report.seed, "programs": report.programs,
        "rtl_checks": [redact(r) for r in report.results], "rtl_checks_note": NOTE, "unverified_passes": report.unverified,
        "metrics": {"findings": findings, "not_run": not_run,
                    "commands_by_program": {r.program: r.commands for r in report.results if not r.error}},
    }  # fmt: skip


RULES = (*command_checks.RULES, "pass_results")  # what ``--gate`` may name


def gated(result: dict, gate: tuple[str, ...], *, advisory: bool = True) -> dict:
    """``result`` (:func:`verdict`) as a gating verdict: it fails when a rule in ``gate`` reports a finding, or
    when a program could not be checked at all (no build, no trace, or nothing drawn), or when a gated rule
    applied to no program.

    The other rules stay advisory: listed (``advisory`` true) or left out (false: an agent run below the
    tier's ``--min-level``, which gets the gated rules only). A gated rule that the spec cannot decide for
    one program is counted as undecided. An explicitly required whole-program proof must succeed
    on every program. ``decided`` gives each gated
    rule's passed, failed and undecided programs, so a tier that passes without deciding shows it.
    """

    def rule(check: dict) -> str:
        return check["name"].rsplit("/", 1)[-1]

    keep = [c for c in result["checks"] if advisory or rule(c) in gate or "/" not in c["name"] or rule(c) == "trace"]
    findings = [c for c in keep if rule(c) in gate and not c["passed"] and not c["detail"].startswith("not run:")]
    missing = [c for c in keep if c["name"] == "build" or rule(c) == "trace"]
    absent = sorted(set(gate) - {rule(c) for c in keep})  # a rule no program was asked about has checked nothing
    states = {name: Counter("undecided" if c["detail"].startswith("not run:") else "passed" if c["passed"] else "failed"
                            for c in keep if rule(c) == name) for name in gate}
    undecided = sum(count["undecided"] for count in states.values())
    others = sum(not c["passed"] and not c["detail"].startswith("not run:") and rule(c) not in gate for c in keep)
    summary = (f"RTL checks: {len(findings)} gating finding(s) ({', '.join(gate)}) over {len(result['programs'])} "
               f"program(s), {len(missing)} not checked, {undecided} undecided"
               + (f", never applied: {', '.join(absent)}" if absent else "")
               + (f", passes not verified: {', '.join(result['unverified_passes'])}" if result.get("unverified_passes") else "")
               + (f", {others} advisory finding(s) in the other rules" if advisory else "")
               + f" (seed {result['seed']}){_unmeasured(result['not_measured'])}")  # fmt: skip
    complete = True
    if "program_result" in gate:
        required = {p["name"] for p in result["programs"]}
        proofs = Counter(c["name"].rsplit("/", 1)[0] for c in keep if rule(c) == "program_result"
                         and c["passed"] and not c["detail"].startswith("not run:"))
        complete = bool(required) and len(required) == len(result["programs"]) and proofs == Counter(required)
        if not complete:
            summary += ", whole-program proof incomplete"
    # The agent verdict parser treats each entry in checks as a required
    # pass. Preserve advisory and undecided findings separately, even for a
    # successful tier. Required whole-program evidence stays fail closed.
    required_checks, observations = [], []
    for check in keep:
        name = rule(check)
        if (check["name"] == "build" or name == "trace"
                or (name in gate and (name == "program_result" or not check["detail"].startswith("not run:")))):
            required_checks.append(check)
        else:
            observations.append(check)
    passed = complete and bool(required_checks) and not findings and not missing and not absent
    return {**result, "passed": passed, "advisory": False, "gate": list(gate),
            "decided": {name: {k: count[k] for k in ("passed", "failed", "undecided")} for name, count in states.items()},
            "summary": summary, "checks": required_checks,
            "observations": observations,
            "metrics": {**result.get("metrics", {}), "undecided": undecided, "advisory_findings": others}}


def granted_level() -> int | None:
    """The experiment level of the agent run grading this tier (``$MERLIN_LOOP_RUN_DIR/grant.json``), if any."""
    run_dir = os.environ.get("MERLIN_LOOP_RUN_DIR")
    try:
        level = json.loads((Path(run_dir) / "grant.json").read_text())["level"] if run_dir else None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return int(level[2:]) if isinstance(level, str) and level.startswith("EL") and level[2:].isdigit() else None


__all__ = [
    "NOTE",
    "RULES",
    "Report",
    "Trace",
    "capture",
    "gated",
    "granted_level",
    "parse_log",
    "rtl_checks",
    "spike",
    "trace_harness",
    "verdict",
]
