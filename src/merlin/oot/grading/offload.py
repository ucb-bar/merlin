"""Check that a compiled program's products run on the accelerator: ``merlin oot offload``.

``merlin oot run`` checks the numbers a compiled program computes, on a simulator of the
whole SoC. A compiler that computes every product on the host core gets the same
numbers, so ``run`` alone cannot tell a compiler for the accelerator from a C compiler.
This tier can, without RTL facts, so every experiment level is graded the same way.

For each program drawn (as ``merlin oot run`` draws them, with the same seeded inputs),
the repository's driver compiles it, and ``forward.o`` is linked into a harness that
embeds the inputs and Merlin's expected outputs. The ELF runs on Spike *without* any
accelerator model: every RoCC command (custom-0..3) traps as an illegal instruction,
and the harness's handler counts it and skips it. When ``forward()`` returns, the
harness counts the output elements that are right anyway. Outputs start as a
sentinel, so an element is right only if the host computed it.

A program passes when ``forward()`` issued at least one accelerator command and fewer
than ``max_host_fraction`` (default one half) of its output elements are right with
every command skipped. A program that keeps issuing commands (more than
:data:`SPIN_LIMIT`, for example while it waits on a command's result) depends on the
accelerator and passes. A program that does not return within the time limit fails.

The check applies to RoCC accelerators and to program families whose every output
depends on a contraction (the probe's families and dispatch forms). It says nothing
about whether the numbers are right; ``run`` does.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from merlin.oot import designs
from merlin.oot.engines import ToolsMissing
from merlin.oot.grading import forbidden
from merlin.oot.grading.input import compile_case
from merlin.oot.grading.probe import (
    Program,
    _jail,
    _run,
    draw,
    eval_seed,
)
from merlin.oot.grading.run import (
    Param,
    Tools,
    _array,
    _grading_artifact,
    default_out,
    program_inputs,
    prototype,
    signature,
)
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import load
from merlin.verification import reference

MARKER = "merlin-oot-offload"
SPIN_LIMIT = 1 << 22  # commands; past this, forward() is waiting on the accelerator
SPIN_EXIT = 93  # the harness's exit code when SPIN_LIMIT is reached
HOST_FRACTION = 0.5

HARNESS = """/* merlin oot offload: {name}. Calls forward() once on Spike with no accelerator model: the handler
   counts and skips every RoCC command. Then counts the output elements that are right anyway. */
#include <stdint.h>
#include <stdio.h>

{prototype};
void tohost_exit(uintptr_t code);

{arrays}
static volatile unsigned long merlin_commands;

__attribute__((interrupt("machine"), aligned(4))) static void merlin_skip_rocc(void) {{
  uintptr_t cause, insn, epc;
  __asm__ volatile("csrr %0, mcause" : "=r"(cause));
  __asm__ volatile("csrr %0, mtval" : "=r"(insn));
  uintptr_t op = insn & 0x7f;
  if (cause == 2 && (insn & 3) == 3 && (op == 0x0b || op == 0x2b || op == 0x5b || op == 0x7b)) {{
    if (++merlin_commands > {spin_limit}UL) tohost_exit({spin_exit});
    __asm__ volatile("csrr %0, mepc" : "=r"(epc));
    __asm__ volatile("csrw mepc, %0" :: "r"(epc + 4));
    return;
  }}
  tohost_exit(0x100 + cause);
}}

int main(void) {{
  __asm__ volatile("csrw mtvec, %0" :: "r"(merlin_skip_rocc));
  forward({call});
  long right = 0, total = 0;
{counts}  printf("{marker} commands=%lu right=%ld total=%ld\\n", merlin_commands, right, total);
  return 0;
}}
"""
COUNT = """  for (long i = 0; i < {size}; i++) right += {name}[i] == {name}_expected[i];
  total += {size};
"""


def harness(name: str, params: list[Param], inputs: list, expected: list) -> str:
    """The C source that runs ``forward`` with accelerator commands skipped and counts the outputs still right."""
    arrays = [_array(p.ctype, p.name, x) for p, x in zip([p for p in params if not p.output], inputs, strict=True)]
    counts = []
    for p, want in zip([p for p in params if p.output], expected, strict=True):
        arrays.append(_array(p.ctype, f"{p.name}_expected", want))
        fill = f"{{[0 ... {p.size - 1}] = ({p.ctype})0x5a5a5a5a}}"
        arrays.append(f"{p.ctype} {p.name}[{p.size}] __attribute__((aligned(64))) = {fill};\n")
        counts.append(COUNT.format(size=p.size, name=p.name))
    return HARNESS.format(name=name, prototype=prototype(params), arrays="\n".join(arrays),
                          call=", ".join(p.name for p in params), counts="".join(counts), marker=MARKER,
                          spin_limit=SPIN_LIMIT, spin_exit=SPIN_EXIT)  # fmt: skip


@dataclass
class Result:
    program: str
    family: str
    shape: dict[str, int]
    passed: bool = False
    detail: str = ""
    commands: int | None = None
    right: int | None = None
    total: int | None = None


@dataclass
class Report:
    target: str
    seed: int
    max_host_fraction: float
    programs: list[dict] = field(default_factory=list)
    results: list[Result] = field(default_factory=list)
    build_error: str | None = None
    out: str = ""


def judge(result: Result, stdout: str, returncode: int | None, max_host_fraction: float) -> Result:
    """Fill in ``result`` from one Spike run of the harness (``returncode`` None: it timed out)."""
    if returncode is None:
        result.detail = "forward() did not return on Spike with every accelerator command skipped"
        return result
    if returncode == SPIN_EXIT and MARKER not in stdout:
        result.passed = True
        result.detail = f"forward() issued more than {SPIN_LIMIT} accelerator commands: it waits on the accelerator"
        return result
    line = next((ln for ln in stdout.splitlines() if ln.startswith(MARKER)), None)
    if line is None:
        result.detail = f"forward() trapped or exited (code {returncode}) with accelerator commands skipped"
        return result
    fields = dict(part.split("=") for part in line.split()[1:])
    result.commands, result.right, result.total = int(fields["commands"]), int(fields["right"]), int(fields["total"])
    if result.commands == 0:
        result.detail = "forward() issued no accelerator command: every product ran on the host core"
    elif result.total and result.right / result.total >= max_host_fraction:
        result.detail = (f"{result.right} of {result.total} output elements are right with all {result.commands} "
                         "accelerator commands skipped: the host core computed them")  # fmt: skip
    else:
        result.passed = True
        result.detail = (f"{result.commands} accelerator commands; {result.right} of {result.total} output elements "
                         "right without them")  # fmt: skip
    return result


def offload(
    repo: Path,
    *,
    count: int = 3,
    seed: int | None = None,
    families: tuple[str, ...] | None = None,
    sandbox: bool = False,
    out: Path | None = None,
    timeout_s: float = 300.0,
    max_dim: int = 16,
    only: tuple[str, ...] = (),
    isa: str | None = None,
    max_host_fraction: float = HOST_FRACTION,
    tools: Tools | None = None,
) -> Report:
    """Compile ``count`` fresh programs and run each on Spike with every accelerator command skipped."""
    manifest = load(repo)
    plan = resolve(repo)
    tools = tools or Tools.find(repo=repo)
    spike = tools.bin / "spike"
    if not spike.is_file():
        raise ToolsMissing(f"no spike in {tools.bin}")
    seed = eval_seed(seed)
    programs = draw(count, seed, kinds=tuple(families or manifest.accepts), max_dim=max_dim, unit=manifest.target,
                    manifest=manifest, only=only)
    out = (out or default_out("offload", seed)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = Report(manifest.target, seed, max_host_fraction, [p.describe() for p in programs], out=str(out))
    jail = _jail(()) if sandbox else None
    env = tools.compile_env()
    if manifest.build:
        report.build_error = _run(manifest.build, repo, {}, timeout_s * 4, jail, env) or None
        if report.build_error:
            return report
    for index, program in enumerate(programs):
        result = Result(program.name, program.family, program.shape)
        elf = _link(repo, manifest.compile, plan, program, index, seed, out / program.name, tools=tools,
                    timeout_s=timeout_s, jail=jail, env=env)  # fmt: skip
        if isinstance(elf, str):
            result.detail = elf
        else:
            command = [str(spike), *([f"--isa={isa}"] if isa else []), str(elf)]
            try:
                proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s, check=False)
                judge(result, proc.stdout, proc.returncode, max_host_fraction)
            except subprocess.TimeoutExpired:
                judge(result, "", None, max_host_fraction)
        report.results.append(result)
    return report


def _link(repo, command, plan, program: Program, index: int, seed: int, dest: Path, *, tools: Tools,
          timeout_s: float, jail, env) -> Path | str:  # fmt: skip
    """Compile ``program`` and link it into the offload harness; a string says what failed."""
    work = Path(tempfile.mkdtemp(prefix="merlin-oot-offload-"))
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
    record = json.loads((dest / "compile" / "compile.json").read_text())
    params = signature(program.text)
    try:
        artifact, libraries = _grading_artifact(dest / "compile", record, len(params), tools, repo)
    except ValueError as exc:
        return f"link: {exc}"
    inputs = program_inputs(program, params, plan.manifest.target, env, seed, index)
    expected = reference.evaluate(reference.parse(program.text), inputs)
    (dest / "offload.c").write_text(harness(program.name, params, inputs, expected))
    elf = dest / f"{program.name}.offload.elf"
    error = tools.link([dest / "offload.c", artifact], elf, link_inputs=libraries)
    if error:
        return f"link: {error}"
    target = plan.manifest.target
    policy = forbidden.load(target, program.design or (env or {}).get(designs.ENV))
    if problem := forbidden.check_binary(elf, policy, timeout_s=timeout_s):
        return f"{forbidden.CODE}: {problem}"
    return elf


def verdict(report: Report) -> dict:
    """A gating verdict: one check per program, named ``<program>/offload``."""
    checks = []
    if report.build_error:
        checks.append({"name": "build", "passed": False, "detail": f"build: {report.build_error}"})
    checks += [{"name": f"{r.program}/offload", "passed": r.passed, "detail": r.detail} for r in report.results]
    passed = sum(r.passed for r in report.results)
    summary = (f"offload: {passed} of {len(report.results)} program(s) compute on the {report.target} accelerator "
               f"(seed {report.seed})")  # fmt: skip
    return {
        "passed": bool(checks) and all(c["passed"] for c in checks), "summary": summary, "checks": checks,
        "seed": report.seed, "programs": report.programs,
        "metrics": {"commands_by_program": {r.program: r.commands for r in report.results if r.commands is not None},
                    "host_right_by_program": {r.program: [r.right, r.total] for r in report.results
                                              if r.total is not None},
                    "max_host_fraction": report.max_host_fraction},
        "offload": [asdict(r) for r in report.results],
    }  # fmt: skip


__all__ = ["HOST_FRACTION", "SPIN_LIMIT", "Report", "Result", "harness", "judge", "offload", "verdict"]
