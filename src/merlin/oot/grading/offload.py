"""Check observable accelerator dependence on small RoCC programs.

Select witnesses from the reference alone. Compare each output with the same
program with its products removed before downstream arithmetic. Run the linked
compiler object normally under a pinned Spike (Annotated Spike where it is
installed) and again with RoCC commands trapped. Each observable output must
independently depend on the accelerator. This is a whole-program intervention, not a proof about every individual MAC.
A program without products (a linear region or a pool) is compared with zeros instead.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from merlin.common import cpu_pool
from merlin.common.digest import sha256_file
from merlin.oot.engines import NotMeasured, ToolsMissing
from merlin.oot.grading import command_checks, dispatch_trace, forbidden, rtlchecks, run
from merlin.oot.grading.families import FAMILIES
from merlin.oot.grading.input import compile_case, design_path
from merlin.oot.grading.probe import (
    UNWRITTEN,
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
    tally,
    unmeasured,
)
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import load
from merlin.verification import reference

MARKER = "merlin-oot-offload"
OUTPUT = "merlin-oot-output"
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
COUNT = """  {{
    long hits = 0, live = 0;
    for (long i = 0; i < {size}; i++) if ({name}_live[i]) {{
      hits += {test};
      live++;
    }}
    printf("{output} index={index} right=%ld total=%ld\\n", hits, live);
    right += hits;
    total += live;
  }}
"""


def harness(name: str, params: list[Param], inputs: list, expected: list, masks=None) -> str:
    """The C source that runs ``forward`` with accelerator commands skipped and counts the outputs still right."""
    from merlin.runtime.output_checks import c_number, float_limits

    arrays = [_array(p.ctype, p.name, x) for p, x in zip([p for p in params if not p.output], inputs, strict=True)]
    counts = []
    if masks is None:
        masks = [np.ones_like(x, dtype=bool) for x in expected]
    for p, want, mask in zip([p for p in params if p.output], expected, masks, strict=True):
        arrays.append(_array("uint8_t", f"{p.name}_live", mask))
        arrays.append(_array(p.ctype, f"{p.name}_expected", want))
        fill = f"{{[0 ... {p.size - 1}] = ({p.ctype}){UNWRITTEN:#x}}}"
        arrays.append(f"{p.ctype} {p.name}[{p.size}] __attribute__((aligned(64))) = {fill};\n")
        test = f"{p.name}[i] == {p.name}_expected[i]"
        if limits := float_limits(want.dtype):
            # Conservatively credit near-equal host values against the same relative tolerance.
            _, declared, read = c_number(want.dtype)
            values = f"double x = {read.format(p.name)}, y = {read.format(p.name + '_expected')};"
            test = f"({{\n{declared}    {values} (x - y) * (x - y) <= {limits.max_rel_l2 ** 2} * y * y; }})"
        counts.append(COUNT.format(size=p.size, name=p.name, test=test, output=OUTPUT, index=len(counts)))
    return HARNESS.format(name=name, prototype=prototype(params), arrays="\n".join(arrays),
                          call=", ".join(p.name for p in params), counts="".join(counts), marker=MARKER,
                          spin_limit=SPIN_LIMIT, spin_exit=SPIN_EXIT)  # fmt: skip


@dataclass
class Result:
    program: str
    family: str
    shape: dict[str, int]
    passed: bool | None = False  # None: not measured
    detail: str = ""
    commands: int | None = None
    right: int | None = None
    total: int | None = None
    witnesses: list[dict] = field(default_factory=list)


@dataclass
class Report:
    target: str
    seed: int
    max_host_fraction: float
    programs: list[dict] = field(default_factory=list)
    results: list[Result] = field(default_factory=list)
    build_error: str | None = None
    out: str = ""


def _counts(line, keys):
    parts = line.split()
    fields = dict(part.split("=") for part in parts[1:])
    if len(parts) != len(keys) + 1 or fields.keys() != set(keys):
        raise ValueError("invalid counter fields")
    return tuple(int(fields[key]) for key in keys)


def judge(result: Result, stdout: str, returncode: int, max_host_fraction: float,
          *, observable: list[int] | None = None) -> Result:
    """Fill in ``result`` from one Spike run of the harness."""
    lines = [ln for ln in stdout.splitlines() if ln.startswith(MARKER + " ")]
    if returncode != 0 or len(lines) != 1:
        result.detail = f"inconclusive skipped execution (exit {returncode}, markers {len(lines)})"
        return result
    try:
        result.commands, result.right, result.total = _counts(lines[0], ("commands", "right", "total"))
        if result.commands < 0 or not 0 <= result.right <= result.total:
            raise ValueError
        if observable is not None:
            outputs = [_counts(line, ("index", "right", "total")) for line in stdout.splitlines()
                       if line.startswith(OUTPUT + " ")]
            if (len(outputs) != len(observable) or sum(observable) != result.total
                    or sum(right for _, right, _ in outputs) != result.right):
                raise ValueError
            for i, (index, right, total) in enumerate(outputs):
                if index != i or total != observable[i] or not 0 <= right <= total:
                    raise ValueError
                if total and right / total >= max_host_fraction:
                    result.detail = f"output {i}: {right}/{total} live elements correct without the accelerator"
                    return result
    except (ValueError, KeyError):
        result.detail = "invalid skipped execution counts"
        return result
    if not result.total:
        result.detail = "no observable product contribution"
        return result
    if result.commands == 0:
        result.detail = "forward() issued no accelerator command: every product ran on the host core"
    elif result.total and result.right / result.total >= max_host_fraction:
        result.detail = (f"{result.right} of {result.total} output elements are right with all {result.commands} "
                         "accelerator commands skipped. Insufficient evidence of dependence")  # fmt: skip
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
    isa: str | None = None,
    max_host_fraction: float = HOST_FRACTION,
    tools: Tools | None = None,
) -> Report:
    """Require normal execution and an observable intervention for every program."""
    if not 0 < max_host_fraction <= 1:
        raise ValueError("max_host_fraction must be in (0, 1]")
    manifest = load(repo)
    plan = resolve(repo)
    tools = tools or Tools.find(repo=repo)
    spike = tools.bin / "spike"
    if not spike.is_file():
        raise ToolsMissing(f"no spike in {tools.bin}")
    seed = eval_seed(seed)
    programs = draw(
        count,
        seed,
        kinds=kinds_for(families, manifest),
        max_dim=max_dim,
        unit=manifest.target,
        manifest=manifest,
    )
    out = (out or default_out("offload", seed)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = Report(
        manifest.target,
        seed,
        max_host_fraction,
        [p.describe() for p in programs],
        out=str(out),
    )
    jail = _jail(()) if sandbox else None
    env = tools.compile_env()
    if manifest.build:
        with cpu_pool.slot(label="build compiler"):
            report.build_error = _run(manifest.build, repo, {}, timeout_s * 4, jail, env) or None
        if report.build_error:
            return report

    def one(index):
        program = programs[index]
        with cpu_pool.slot(label=f"offload {program.name}"):
            result = Result(program.name, program.family, program.shape)
            try:
                error = _verify(
                    repo,
                    manifest.compile,
                    plan,
                    program,
                    index,
                    seed,
                    out / program.name,
                    tools=tools,
                    timeout_s=timeout_s,
                    jail=jail,
                    env=env,
                    result=result,
                    isa=isa,
                    fraction=max_host_fraction,
                )
                if error:
                    result.detail = error
            except ToolsMissing:
                raise
            except (
                ValueError,
                RuntimeError,
                OSError,
                subprocess.SubprocessError,
            ) as exc:
                result.passed, result.detail = None if isinstance(exc, NotMeasured) else False, f"offload evidence: {exc}"
        if not result.passed:
            from merlin.oot.grading.diagnostics import publish_failure

            publish_failure(index, out / program.name, witnesses=result.witnesses, category="offload")
        return result

    report.results = ordered(one, range(len(programs)), jobs_for(len(programs)))
    return report


def _verify(repo, command, plan, program: Program, index: int, seed: int, dest: Path, *, tools: Tools,
          timeout_s: float, jail, env, result, isa, fraction) -> str | None:  # fmt: skip
    """Compile once, then link the same object for each witness and intervention."""
    work = Path(tempfile.mkdtemp(prefix="merlin-oot-"))
    try:
        source, compiled = work / f"{program.name}.mlir", work / "out"
        compiled.mkdir()
        error = compile_case(_run, command, repo, plan, program, source, compiled, timeout_s, jail, env)
        if dest.exists():
            shutil.rmtree(dest)
        if compiled.is_symlink() or any(path.is_symlink() for path in compiled.rglob("*")):
            return "compile: symlink in compiler outputs"
        shutil.copytree(compiled, dest / "compile", symlinks=True)
        if error:
            return f"compile: {error}"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    record = json.loads((dest / "compile" / "compile.json").read_text())
    interface = dest / "compile" / "input.interface.mlir"
    params = signature(interface.read_text() if interface.is_file() else program.text)
    target = plan.manifest.target
    design = design_path(target, program.design, env)
    design_root = design.parent if design.name == "spec" else design
    try:
        choice = run.select(target, fidelity="cycle-approx", tools=tools, design=design_root)
    except ToolsMissing:  # functional Spike runs the same commands, and offload reads no time
        choice = run.select(target, fidelity="functional", tools=tools, design=design_root)
    policy = forbidden.load(target, design)
    isa = isa or rtlchecks.cpu(command_checks.load(target, design))
    artifact, libraries = _grading_artifact(dest / "compile", record, len(params), tools, repo)

    def link(directory, stem, code):
        source, elf = directory / f"{stem}.c", directory / f"{stem}.elf"
        source.write_text(code)
        if error := tools.link([source, artifact], elf, link_inputs=libraries):
            raise ValueError(f"link: {error}")
        if problem := forbidden.check_binary(elf, policy, timeout_s=timeout_s):
            raise ValueError(f"{forbidden.CODE}: {problem}")
        return elf

    result.commands = result.right = result.total = 0
    for offset, inputs, expected, masks in witnesses(program, target, env, seed, index):
        directory = dest / f"witness-{offset}"
        directory.mkdir()
        inputs = run.compiled_inputs(dest / "compile", inputs, getattr(program.captured, "program", None))
        row = {
            "offset": offset,
            "observable": [int(m.sum()) for m in masks],
            "elements": [m.size for m in masks],
        }
        result.witnesses.append(row)
        elf = link(directory, "normal", run.harness(program.name, params, inputs, expected,
                                                    exact_float=program.exact_float))
        outcome = run.Outcome(
            program.name,
            program.family,
            program.shape,
            False,
            elf=str(elf),
            sha256=sha256_file(elf),
        )
        job = run.Job(elf, directory, target, outcome, isa)
        try:
            dispatch_trace.product_trace(
                job,
                choice,
                tools,
                design,
                params,
                timeout=timeout_s,
                evidence=row.setdefault("trace", {}),
                loads=without_product(program),
            )
        finally:
            row["numerical"] = outcome.passed
        if not outcome.passed:
            return f"numerical replay: {outcome.detail}"
        live = sum(row["observable"])
        if not live:
            continue
        skipped = link(directory, "offload", harness(program.name, params, inputs, expected, masks))
        command = [
            str(tools.bin / "spike"),
            *([f"--isa={isa}"] if isa else []),
            str(skipped),
        ]
        try:
            proc = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=timeout_s,
                                  check=False, env=cpu_pool.child_env())
        except subprocess.TimeoutExpired:
            raise NotMeasured("spike", timeout_s) from None
        check = judge(
            Result(program.name, program.family, program.shape),
            proc.stdout,
            proc.returncode,
            fraction,
            observable=row["observable"],
        )
        row.update(right=check.right, skipped=check.commands)
        if not check.passed:
            return check.detail
        if check.total != live or check.commands != row["trace"]["commands"]:
            return "skipped execution disagrees with the reference mask or executed command count"
        result.commands += check.commands
        result.right += check.right
        result.total += live
    found = sum("right" in r for r in result.witnesses)
    if found < (2 if any(not p.output for p in params) else 1):  # without inputs, every trial is the same
        return "inconclusive: fewer than two distinct observable witnesses within the search budget"
    result.detail = f"{result.right}/{result.total} observable elements right without commands across {found} witness(es)"
    result.passed = True
    return None


def without_product(program) -> bool:
    """Whether the program has no product to remove: a linear region, or a layer without int8 weights."""
    return program.family == "dispatch_region" or (
        program.family in FAMILIES and all(p.output or p.element != "i8" for p in signature(program.text)))


def witnesses(program, target, env, seed, index, *, attempts=16):
    """Keep the original trial and require different observable answers for the same executable."""
    from merlin.runtime.output_checks import float_limits

    module = reference.parse(program.text)
    params = signature(program.text)
    seen = set()
    first = None
    for offset in range(attempts):
        # Stay inside the original public or evaluator seed partition, even at its boundary.
        draw_seed = seed - seed % (2**30) + (seed + offset) % (2**30)
        inputs = program_inputs(program, params, target, env, draw_seed, index)
        expected = reference.evaluate(module, inputs)
        control = ([np.zeros_like(value) for value in expected] if without_product(program)
                   else reference.without_products(module, inputs))
        masks = []
        for actual, removed in zip(expected, control, strict=True):
            if limits := float_limits(actual.dtype):
                x, y = actual.astype(np.float64), removed.astype(np.float64)
                masks.append(np.isfinite(x) & np.isfinite(y) & ~np.isclose(x, y, rtol=limits.max_rel_l2, atol=0))
            else:
                masks.append(np.not_equal(actual, removed))
        key = tuple(value.tobytes() for value in inputs)
        if key in seen:
            continue
        if any(mask.any() for mask in masks):
            if first is None:
                first = [(y.copy(), m.copy()) for y, m in zip(expected, masks, strict=True)]
            elif not any(np.any((prior_mask | mask) & (prior != current))
                         for (prior, prior_mask), current, mask in zip(first, expected, masks, strict=True)):
                continue
            seen.add(key)
        elif offset:
            continue
        yield offset, inputs, expected, masks
        if len(seen) == 2:
            break


def verdict(report: Report) -> dict:
    """A gating verdict: one check per program, named ``<program>/offload``."""
    checks = [{"name": f"{r.program}/offload", "passed": r.passed, "detail": r.detail} for r in report.results]
    found = tally(checks)
    if report.build_error:
        checks.insert(0, {"name": "build", "passed": False, "detail": f"build: {report.build_error}"})
    summary = (f"offload: {found['counts']['passed']} of {len(report.results)} program(s) compute on the {report.target} accelerator "
               f"(seed {report.seed}){unmeasured(checks)}")  # fmt: skip
    return {
        "passed": bool(checks) and all(c["passed"] for c in checks), "summary": summary, "checks": checks,
        "seed": report.seed, "programs": report.programs, **found,
        "metrics": {"commands_by_program": {r.program: r.commands for r in report.results if r.commands is not None},
                    "host_right_by_program": {r.program: [r.right, r.total] for r in report.results
                                              if r.total is not None},
                    "max_host_fraction": report.max_host_fraction,
                    "witnesses_by_program": {r.program: r.witnesses for r in report.results}},
        "offload": [asdict(r) for r in report.results],
    }  # fmt: skip


__all__ = [
    "HOST_FRACTION",
    "SPIN_LIMIT",
    "Report",
    "Result",
    "harness",
    "judge",
    "offload",
    "verdict",
]
