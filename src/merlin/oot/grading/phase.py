"""Grade complete prepared phases on the stored inputs and independent outputs of an admitted bundle.

Phases are independent, so they are compiled, linked and run at once, and several versions of a
compiler are graded together on the same captures (:func:`grade`, as :mod:`merlin.oot.grading.versions`
grades ``run``'s programs). A baseline compiler measures speed and never fails a phase.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from xdsl.dialects.linalg.abstract_ops import LinalgStructuredOperation

from merlin.api import load_bundle, prepare
from merlin.common import cache
from merlin.compiler.frontend import ir
from merlin.contracts import load_design
from merlin.oot.engines import NotMeasured
from merlin.oot.grading import code_growth, command_rules, forbidden, host_work, measurement, versions
from merlin.oot.grading.input import design_path
from merlin.oot.grading import run as execution
from merlin.oot.grading.probe import Program, _jail
from merlin.oot.repository.composition import resolve
from merlin.runtime import rv64_stack
from merlin.runtime.output_checks import float_check, float_limits, word_check as _word_check, word_prepare as _word_prepare
from merlin.verification import reference
from merlin.verification.numerical import REWRITTEN, FloatPolicy, load_program

PREPARE = "  merlin_prepare();\n"

GUARDS = f"""static void merlin_guard(unsigned char *guard, size_t size) {{
  unsigned char *end = guard + size;
  for (; guard < end && (uintptr_t)guard % 8; ++guard) *guard = {execution.GUARD:#x};
  for (; end - guard >= 8; guard += 8) *(merlin_word *)guard = {execution.GUARD * 0x0101010101010101:#x}u;
  for (; guard < end; ++guard) *guard = {execution.GUARD:#x};
}}"""


def harness(dest, params, inputs, goldens, policy: FloatPolicy = FloatPolicy(), *, exact_float=False, warmup=False,
            word_poison=False):
    """Embed the captured bytes in the ELF. Compare integer and boolean outputs byte for byte, and
    ``f32``/``f64`` outputs under ``policy`` (:func:`float_check`), as ``merlin.verification`` does. BF16 and FP8
    outputs have the wider ``REWRITTEN``, because a device rounds them in other places.

    ``capture.bin`` holds the inputs and the expected outputs once; the ELF reads them with
    ``.incbin``. The outputs themselves are zero-initialized arrays (no bytes in the ELF) that
    ``merlin_prepare()`` sets to the complement of their expected bytes before the clock starts, so
    every output byte starts different from its golden, including zero and NaN results. Guard zones
    surround each tensor, and the inputs must be unchanged after the call.
    ``word_poison`` initializes and compares exact outputs in RV64 words. It uses the same bytes,
    mismatch counts, floating-point tolerances, and timing boundaries.
    """
    if not goldens:
        raise ValueError("whole-phase grading needs at least one stored result")
    asm, declarations, checks, call, prepare_lines = [], [GUARDS], [], [], []
    held, guarded = [], []
    output, has_word_check = 0, False
    payload = dest / "capture.bin"
    with payload.open("wb") as stream:

        def embed(name, value):
            count, offset = value.nbytes, stream.tell()
            value.tofile(stream)
            asm.extend([".section .rodata", ".balign 64", f".globl {name}", f"{name}:"])
            if count:
                asm.append(
                    f".incbin {json.dumps(str(payload.resolve()), ensure_ascii=False)}, {offset}, {count}"
                )
            else:
                asm.append(".byte 0")
            declarations.append(f"extern unsigned char {name}[];")

        for i, (param, value) in enumerate(
            zip(params, [*inputs, *goldens], strict=True)
        ):
            if param.shape != value.shape or value.dtype != reference.storage_dtype(
                param.element
            ):
                raise ValueError(
                    f"captured tensor {i} differs from the compiled phase signature"
                )
            name = f"merlin_arg{i}"
            call.append(name)
            zone, before, after = execution.guard_bytes(value), f"{name}_before", f"{name}_after"
            guarded.append((f"{'result' if param.output else 'input'} {name}", (before, after), zone))
            if param.output:
                embed(name + "_expected", value)
                asm.extend([".section .bss", ".balign 64"])
                for symbol, size in ((before, zone), (name, value.nbytes), (after, zone)):
                    asm.extend([f".globl {symbol}", f"{symbol}:", f".zero {size}"])
                    declarations.append(f"extern unsigned char {symbol}[];")
                if word_poison:
                    prepare_lines.append(_word_prepare(name, value.nbytes))
                else:
                    prepare_lines.append(
                        f"  for (size_t i = 0; i < {value.nbytes}; ++i) "
                        f"{name}[i] = (unsigned char)~{name}_expected[i];\n"
                    )
                prepare_lines.append(f"  merlin_guard({before}, {zone});\n  merlin_guard({after}, {zone});\n")
                if not exact_float and (limits := float_limits(value.dtype, policy)):
                    checks.append(float_check(name, value, limits))
                elif word_poison:
                    checks.append(_word_check(name, output, value.size, value.itemsize))
                    has_word_check = True
                else:
                    checks.append(
                        f"  for (size_t i = 0; i < {value.size}; ++i)\n"
                        f"    for (size_t j = 0; j < {value.itemsize}; ++j) {{\n"
                        f"      size_t offset = i * {value.itemsize} + j;\n"
                        f"      if ({name}[offset] != {name}_expected[offset]) {{ ++bad; break; }}\n    }}\n"
                    )
                output += 1
            else:
                filled = f".fill {zone}, 1, {execution.GUARD:#x}"
                asm.extend([".section .rodata", ".balign 64", f".globl {before}", f"{before}:", filled])
                embed(name, value)
                asm.extend([f".globl {after}", f"{after}:", filled])
                declarations.extend(f"extern const unsigned char {symbol}[];" for symbol in (before, after))
                held.append((name, value))
    if has_word_check:
        checks.insert(0, "  int reported_exact_mismatch = 0;\n")
    declarations.append("static void merlin_prepare(void) {\n" + "".join(prepare_lines) + "}")
    sources = [dest / "harness.c", dest / "capture.S"]
    sources[1].write_text("\n".join(asm) + "\n")
    # merlin.c passes one RV64 pointer per tensor. Byte arrays preserve every storage representation.
    prototype = (
        "void forward("
        + ", ".join("void *" if p.output else "const void *" for p in params)
        + ")"
    )
    prepare = PREPARE
    if warmup:
        # Keep one direct call to forward in main for Annotated Spike's PC
        # binding. Device completion is inside both invocation boundaries.
        declarations.insert(0, prototype + ";")
        arguments = ", ".join(call)
        declarations.append("__attribute__((noinline, noclone)) static void merlin_warm(void) {\n"
                            f"  forward({arguments});\n{execution.COMPLETION}" + "}")
        prepare += "  merlin_warm();\n" + PREPARE
    sources[0].write_text(
        execution.HARNESS.format(
            prepare=prepare,
            completion=execution.COMPLETION,
            name="whole phase",
            memory=execution.MEMORY,
            prototype=prototype,
            arrays="\n".join(declarations),
            call=", ".join(call),
            checks="".join(checks) + execution.memory_checks(held, guarded),
            marker=execution.MARKER,
            **rv64_stack.fields(execution.STACK_OVERRUN_EXIT),
        )
    )
    return sources


def tidy(dest: Path, passed: bool, *, keep: bool = False) -> bool:
    """Shrink a graded phase's directory; True when its ELF and objects were removed.

    ``capture.bin`` goes as soon as the phase ran: the ELF holds the same bytes, and the bundle
    regenerates it. A passing phase then keeps only its records (as ``merlin oot run`` does); a
    failing one keeps its ELF, linked into the shared cache so identical ELFs share their bytes.
    ``keep``, ``$MERLIN_OOT_KEEP=1`` and a final tier (``MERLIN_FINAL=1``) keep everything.
    """
    if keep or os.environ.get(execution.KEEP_ENV) == "1" or os.environ.get("MERLIN_FINAL") == "1":
        return False
    if not dest.is_dir():
        return False
    (dest / "capture.bin").unlink(missing_ok=True)
    if passed:
        execution._thin(dest)
        return True
    for elf in dest.glob("*.elf"):
        cache.store(elf, adopt=True)  # the ELF and the object become one inode
    return False



def _oracle(exact_float: bool) -> str:
    rule = "every type byte for byte" if exact_float else (
        f"integers byte for byte, floats under merlin.verification's float policy {FloatPolicy()}, "
        f"BF16 and FP8 under {REWRITTEN}")
    return f"stored outputs per captured phase: {rule}"


def _default_out(bundle: Path, engine, fidelity) -> Path:
    digest = hashlib.sha256((load_bundle(bundle).path / "bundle.json").read_bytes()).hexdigest()
    return execution.default_out(f"phase-{engine or fidelity or 'cycle-accurate'}", int(digest[:8], 16))


def qualify_phase(repo: Path, bundle: Path, *, program=None, engine=None, fidelity=None, sandbox=False, out=None,
                  timeout_s=600.0, isa=None, tools=None, unpinned=False, sims=None, design=None, keep=False,
                  jobs: int | None = None, priority: int | None = None, baseline=None,
                  compile_only: bool = False, placement_evidence: bool = False, paired: bool = False,
                  baseline_receipt=None, qualify_baseline=False, runtime_evidence=False, invocation=None,
                  limit_host_work=False, exact_float=False, limit_code_growth=False, max_work: int | None = None,
                  private_inputs: tuple[Path, ...] = ()) -> dict:  # fmt: skip
    """Compile every prepared phase of ``bundle`` whole, run it on its stored inputs and compare each result.

    Phases are worked on at once (:func:`grade`): up to ``jobs``, else up to the engine's
    ``run.concurrency`` (a whole phase's capture and ELF are large), and the checks keep the phases'
    order. ``baseline`` (a directory or ``PATH@REV``) runs the same phases on the same captures: the
    verdict adds ``run --baseline``'s speedup metrics and ``baseline_failed``, and a phase the baseline
    fails never fails the candidate. Phases go to ``<out>/phase-<i>``, or ``<out>/candidate/phase-<i>``
    and ``<out>/baseline/phase-<i>`` with a baseline; ``out`` must be empty or new. ``compile_only``
    compiles and links every phase (forbidden instructions included) and executes none (:class:`CompileOnly`).
    ``max_work`` leaves out the phases that take more loop steps and tensor elements or that ``bundle`` marks
    ``slow``, and the verdict names them. ``program`` names one phase, or is a set of names.
    ``limit_host_work`` applies the limits of :mod:`merlin.oot.grading.host_work` to each program that ``bundle`` does not
    mark ``host_only``, and the verdict counts the others by reason.
    ``limit_code_growth`` adds the checks of :func:`merlin.oot.grading.code_growth.check`. With ``sandbox``,
    ``private_inputs`` are hidden from compiles too.
    """
    if paired and baseline is None:
        raise ValueError("paired measurement requires a baseline")
    fixed = baseline_receipt is not None or qualify_baseline
    if invocation and (paired or compile_only or unpinned or fidelity != "cycle-approx" or engine is not None):
        raise ValueError("explicit whole-phase invocation requires cycle-approx without --paired")
    protocol = measurement.invocation_protocol(invocation, default_warm=fixed or paired)
    if fixed and (baseline is not None or paired or compile_only or unpinned or program is not None
                  or max_work or limit_code_growth or baseline_receipt is not None and qualify_baseline):
        raise ValueError("qualified phase timing measures a complete bundle on pinned Annotated Spike")
    fallback = "cycle-approx" if (paired or fixed) and fidelity is None and engine is None else fidelity
    if fixed:
        bundle = Path(bundle).resolve()
        fidelity = fallback
        if baseline_receipt:
            baseline_receipt = Path(baseline_receipt).resolve(strict=True)
            check_qualified_baseline(bundle, baseline_receipt, target=resolve(repo).manifest.target, design=design, protocol=protocol)
    out = Path(out or _default_out(Path(bundle), engine, fallback)).resolve()
    specs = [str(repo)] if baseline is None else [str(baseline), str(repo)]
    if paired:
        specs = [f"baseline={baseline}", f"candidate={repo}"]
    places = [out] if baseline is None else [out / "baseline", out / "candidate"]
    grading = grade(specs, bundle, program=program, engine=engine, fidelity=fidelity, sandbox=sandbox, out=out,
                    timeout_s=timeout_s, isa=isa, tools=tools, unpinned=unpinned, sims=sims, design=design, keep=keep,
                    jobs=jobs, priority=priority, places=places, compile_only=compile_only,
                    placement_evidence=placement_evidence, runtime_evidence=runtime_evidence, paired=paired, warm=protocol == measurement.WARM_PROTOCOL,
                    limit_host_work=limit_host_work, exact_float=exact_float, max_work=max_work,
                    private_inputs=(*private_inputs, *([Path(baseline_receipt).resolve()] if baseline_receipt else [])))  # fmt: skip
    if fixed:
        from merlin.oot.grading import panel

        candidate = grading.reports[0]
        catalog = bundle / "bundle.json"
        roster = [row["name"] for row in candidate.programs]
        if qualify_baseline:
            panel.publish_baseline(out / "baseline.json", roster_sha256=cache.sha256(catalog), family="whole-phase",
                                   roster=roster, engine=candidate.engine_build, outcomes=candidate.results,
                                   compiler_sha256=measurement.compiler_identity(repo), protocol=protocol)
            return grading.verdict_of(0)
        cases = _phase_baseline(bundle, baseline_receipt, candidate.engine_build, roster, protocol)
        reference = replace(candidate, build_error=None, results=[
            execution.Outcome(name, "whole_phase", {}, True, cycles=cases[name]["cycles"],
                              sha256=cases[name]["elf_sha256"]) for name in roster
        ])
        verdict = execution.verdict(candidate, reference, require_full_timing=True)
        verdict["metrics"]["qualified_baseline_sha256"] = cache.sha256(Path(baseline_receipt))
        return grading.decorate(0, verdict)
    result = grading.verdict_of(len(specs) - 1, None if baseline is None else 0)
    if limit_code_growth and not grading.reports[-1].build_error:
        checks = code_growth.check(Path(repo), design=design, tools=tools, timeout_s=timeout_s, jobs=jobs,
                                   jail=_jail((Path(bundle).resolve(), out, *private_inputs)) if sandbox else None)
        result["checks"] += checks
        if failed := [check["name"] for check in checks if not check["passed"]]:
            result["passed"] = False
            result["summary"] += "; over the limit: " + ", ".join(failed)
    return result


def _phase_baseline(bundle, receipt, engine, roster, protocol=measurement.WARM_PROTOCOL):
    from merlin.oot.grading.panel import qualified_baseline

    cases = qualified_baseline(Path(receipt), panel_sha256=cache.sha256(bundle / "bundle.json"),
                               family="whole-phase", engine=engine, protocol=protocol)
    if set(cases) != set(roster):
        raise ValueError("qualified phase baseline must cover every captured phase")
    return cases


def check_qualified_baseline(bundle, receipt, *, target, design=None, protocol=measurement.WARM_PROTOCOL):
    admitted = load_bundle(bundle)
    engine = execution.select(target, fidelity="cycle-approx", tools=execution.Tools.find(), design=design)
    return _phase_baseline(admitted.path, receipt, engine.engine_build, [p.name for p in admitted.programs], protocol)


def grade(specs: list[str], bundle: Path, *, program=None, engine=None, fidelity=None, sandbox=False, out=None,
          timeout_s=600.0, isa=None, tools=None, unpinned=False, sims=None, design=None, keep=False,
          jobs: int | None = None, priority: int | None = None, baseline: int = 0,
          places: list[Path] | None = None, compile_only: bool = False,
          placement_evidence: bool = False, paired: bool = False, warm=False,
          runtime_evidence: bool = False, limit_host_work: bool = False, exact_float: bool = False,
          max_work: int | None = None, private_inputs=()) -> versions.Grading:  # fmt: skip
    """Grade every version ``specs`` names (``[LABEL=]PATH[@REV]``) on the whole phases of ``bundle``, in one pool.

    Each phase's stored inputs and outputs are read once, when the first version builds it, and let
    go once every version has; versions that link a phase to the same ELF simulate it once
    (:func:`merlin.oot.grading.versions.execute`). Without ``jobs``, at most the engine's
    ``run.concurrency`` phases are in flight (built or waiting to run), which bounds the memory and
    disk the captures and ELFs take. ``grading.verdicts()`` holds each version's :func:`qualify_phase`
    verdict. Each version's phases go to ``<out>/<label>/phase-<i>`` (``places`` overrides the
    directories); with ``sandbox`` the bundle and every version's directory are hidden from compiles.
    """
    if engine is None and fidelity is None:
        fidelity = "cycle-approx" if paired else "cycle-accurate"
    out = Path(out or _default_out(Path(bundle), engine, fidelity)).resolve()
    if not paired and out.is_dir() and any(out.iterdir()):
        raise FileExistsError(f"whole-phase output must be empty: {out}")
    options = dict(program=program, engine=engine, fidelity=fidelity, sandbox=sandbox, timeout_s=timeout_s, isa=isa,
                   tools=tools, unpinned=unpinned, sims=sims, design=design, keep=keep, jobs=jobs, priority=priority,
                   places=places, compile_only=compile_only, placement_evidence=placement_evidence,
                   runtime_evidence=runtime_evidence, limit_host_work=limit_host_work,
                   exact_float=exact_float, max_work=max_work, paired=paired, warm=warm,
                   private_inputs=private_inputs)  # fmt: skip

    def run_grading():
        return versions.together(specs, out, lambda found, out: _grade(found, Path(bundle), out, **options),
                                 baseline=baseline)

    if not paired:
        return run_grading()
    with measurement.claim(out):
        result = run_grading()
        measurement.write(out / "verdict.json", result.verdict_of(1 - baseline, baseline))
        return result


def _forward(phase) -> str:
    """The phase's prepared text with its entry named ``forward``: compiler-facing names never carry the model's."""
    if phase.entry == "forward":
        return phase.prepared_text
    from xdsl.dialects.builtin import StringAttr

    module = phase.module.clone()
    ir.entry_function(module).properties["sym_name"] = StringAttr("forward")
    return ir.print_generic(module)


def _elements(values) -> list[int]:
    return [math.prod(v.get_shape()) for v in values if hasattr(v, "get_shape")]


def _cost(phase) -> float:
    """A phase's expected work, to start the largest first: the steps of its loops plus its arguments' and results'
    elements."""
    kind = ir.entry_function(phase.module).function_type
    steps = sum(math.prod(op.get_static_loop_ranges()) if isinstance(op, LinalgStructuredOperation)
                else max(_elements(op.operand_types))
                for op in phase.module.walk() if op.name.startswith("linalg.") and op.regions)
    return float(steps + sum(_elements([*kind.inputs.data, *kind.outputs.data])) + 1)


class CompileOnly:
    """In place of an engine (``compile_only``): a phase that compiled and linked passes, and nothing executes.

    It holds no engine slot and reports no cycles: the check is that the whole model compiles, as one
    invocation per phase, into an artifact that links against the harness (forbidden instructions fail it).
    """

    name, batch = "compile-only", 1

    def __init__(self, engine):
        self.limits = engine.limits

    def hold(self, **_):
        return contextlib.nullcontext()

    def execute(self, tools, jobs, timeout_s) -> None:
        for job in jobs:
            job.outcome.passed, job.outcome.detail = True, "compiled and linked; not executed (compile only)"


def _grade(found_versions: list, bundle: Path, out: Path, *, program, engine, fidelity, sandbox, timeout_s, isa, tools,
           unpinned, sims, design, keep, jobs, priority, places, compile_only=False,
           placement_evidence=False, runtime_evidence=False, limit_host_work=False, exact_float=False,
           max_work=None, paired=False, warm=False, private_inputs=()) -> versions.Grading:  # fmt: skip
    manifests, choice = versions.engine_for(found_versions, fidelity=fidelity, engine=engine, tools=tools,
                                            unpinned=unpinned, sims=sims, design=design)  # fmt: skip
    runner = CompileOnly(choice.engine) if compile_only else choice.engine
    if warm and (not choice.engine_build.get("pinned") or runner.driver != "annotated-spike" or runner.fidelity != "cycle-approx"):
        raise ValueError("qualified phase timing requires pinned Annotated Spike")
    if paired and (compile_only or len(found_versions) != 2 or unpinned or not choice.engine_build.get("pinned")
                   or runner.fidelity != "cycle-approx"
                   or runner.driver != "annotated-spike"):
        raise ValueError("paired phase measurement requires two compiler revisions and pinned Annotated Spike")
    if placement_evidence and (compile_only or runner.driver != "annotated-spike"):
        raise ValueError("phase placement evidence requires Annotated Spike execution")
    if runtime_evidence:
        check_runtime_evidence(choice, compile_only=compile_only)
    if limit_host_work and (compile_only or runner.driver != "spike"):
        raise ValueError("the host work limit requires execution on functional Spike")
    selected = load_design(design_path(choice.engine.option.target, design))
    limits = host_work.limits(selected) if limit_host_work else None
    rules = None  # only functional Spike logs the commands
    if not compile_only and runner.driver == "spike":
        rules = command_rules.declared(runner.option.target, design)
    if places is not None and len(places) != len(found_versions):
        raise ValueError(f"{len(places)} output directories for {len(found_versions)} versions")
    admitted = load_bundle(bundle)
    wanted = {program} if isinstance(program, str) else program
    chosen = admitted if wanted is None else replace(
        admitted, programs=tuple(p for p in admitted.programs if p.name in wanted))
    phases = [p for p in prepare(chosen, design=selected) if wanted is None or p.name in wanted]
    if not phases:
        raise ValueError(f"no captured phase matching {program!r}")
    large = [p.name for p in phases if max_work and (_cost(p) > max_work or p.program.record.get("slow"))]
    phases = [p for p in phases if p.name not in large]
    if not phases:
        raise ValueError(f"no phase takes at most {max_work} loop steps and elements")
    digest = hashlib.sha256((admitted.path / "bundle.json").read_bytes()).hexdigest()
    cases = [Program("forward", _forward(phase), {}, "whole_phase", design=design, bundle=admitted, captured=phase,
                     warmup=paired or warm, word_poison=not (paired or warm), exact_float=exact_float)
             for phase in phases]
    costs = [_cost(phase) for phase in phases]
    described = []
    for phase, case in zip(phases, cases, strict=True):
        kind = ir.entry_function(phase.module).function_type
        described.append({**case.describe(), "name": phase.name, "phase": phase.name,
                          "prepared_sha256": phase.prepared_sha256, "results": len(kind.outputs.data),
                          "arguments": len(kind.inputs.data)})  # fmt: skip
    policy = forbidden.load(choice.engine.option.target, design)
    lanes = []
    for n, (version, manifest) in enumerate(zip(found_versions, manifests, strict=True)):
        lane_out = Path(places[n]).resolve() if places is not None else out / version.label
        if not paired:
            lane_out.mkdir(parents=True, exist_ok=True)
        report = execution.RunReport.chosen(choice, 0, [dict(d) for d in described], str(lane_out))
        if compile_only:
            report.engine, report.fidelity, report.engine_build, report.engine_choice = runner.name, None, None, None
        lane = versions.Lane(version, manifest, resolve(version.repo), list(cases), report, lane_out, costs=costs,
                             dests=[lane_out / f"phase-{i}" for i in range(len(phases))],
                             shares=list(range(len(phases))), prunes=False)  # fmt: skip
        lane.finish = _settle(lane, phases, policy, keep or paired or warm, placement_evidence=placement_evidence,
                              runtime_evidence=runtime_evidence, limits=limits, rules=rules, choice=choice, tools=tools,
                              design=design, timeout=timeout_s, isa=isa,
                              publish=n == len(found_versions) - 1 and not compile_only, warm=paired or warm)
        lanes.append(lane)

    def materials(index: int) -> tuple[list, None, list]:  # read when the first version builds the phase
        captured = load_program(admitted.path, phases[index].name, io_only=True)
        return captured.arguments, None, captured.goldens

    def decorate(index: int, result: dict) -> dict:
        if compile_only:  # no cycles to report: say what was checked
            ok = sum(bool(c["passed"]) for c in result["checks"])
            timed = ("cycles", "cycles_by_program", "untimed", "untimed_count", "engine_build")
            result = result | {"summary": f"{ok}/{len(result['checks'])} phases compile and link (not executed)",
                               "metrics": {k: v for k, v in result["metrics"].items() if k not in timed}
                               | {"compile_only": True}}  # fmt: skip
        if large:
            result["metrics"]["larger_phases"] = large
            result["summary"] += f"; {len(large)} larger phases not run"
        if limit_host_work:
            reasons = Counter(phase.program.record["host_only"] for phase in phases if "host_only" in phase.program.record)
            result["metrics"]["host_only"] = {"programs": reasons.total(), "reasons": dict(sorted(reasons.items()))}
            result["summary"] += f"; no limit on host work for {reasons.total()} programs left to the CPU"
        if placement_evidence or paired:
            metrics = result["metrics"]
            if "speedup_by_program" in metrics:
                missing = [p.name for p in phases if p.name not in metrics["speedup_by_program"]]
                metrics["unpaired_phases"] = missing
                if missing:
                    metrics["speedup"] = None
                    if paired or measurement.final_evaluation():
                        result["passed"] = False
                        result["checks"].append({"name": "paired-timing", "passed": False,
                                                 "detail": "no comparable cycles for " + ", ".join(missing)})
                if paired:
                    metrics[measurement.PENDING_METRIC] = any(
                        measurement.retryable(row) for lane in lanes for row in lane.report.results
                    )
                    metrics["measurement"] = str(out / measurement.INDEX)
                    result["artifacts"].append({"path": str(out / measurement.INDEX)})
        result.setdefault("metrics", {})["invocation_protocol"] = measurement.invocation_protocol(None, default_warm=paired or warm)
        result["metrics"]["workload_sha256"] = digest
        return result | {"bundle_sha256": digest, "workload": admitted.workload, "programs": lanes[index].report.programs,
                         "oracle": _oracle(exact_float), "out": str(lanes[index].out)}  # fmt: skip

    # The capture and output oracle stay outside the candidate workspace.
    private = (admitted.path, *(lane.out for lane in lanes), *private_inputs)
    if paired:
        private += (out / "receipts", out / measurement.INDEX, out / "verdict.json")
    jail = None
    if sandbox:
        jail = _phase_jail(lanes, private) if placement_evidence or paired else _jail(private)
    grading = versions.Grading(found_versions, [lane.report for lane in lanes], out=str(out), decorate=decorate)
    options = dict(tools=tools, seed=0, timeout_s=timeout_s, jail=jail, isa=isa, unpinned=unpinned, keep=keep,
                   jobs=jobs, priority=priority, cap=choice.engine.limits[0], drop=True,
                   share_execution=not paired)
    if paired:
        identity = {
            "protocol": measurement.WARM_PROTOCOL, "bundle_sha256": digest,
            "cases": described, "compilers": {lane.version.label: measurement.compiler_identity(
                lane.version.repo, lane.version.commit) for lane in lanes},
            "engine": choice.engine_build, "run": runner.option.run, "isa": isa,
            "spec": measurement.compiler_identity(design_path(runner.option.target, design)),
            "toolchains": [measurement.toolchain_identity(tools or execution.Tools.find(repo=lane.version.repo))
                           for lane in lanes],
            "core": measurement.compiler_identity(Path(__file__).resolve().parents[2]),
            "placement_evidence": placement_evidence,
            "runtime_evidence": runtime_evidence,
        }
        session = measurement.open_measurement(out, identity)
        for lane in lanes:
            _track(lane, phases, session, keep)
        versions.execute(lanes, grading, runner, materials, **options)
        for lane in lanes:
            if lane.report.build_error:
                for i in lane.todo:
                    session.update(lane.version.label, i, phases[i].name, "failed")
    else:
        versions.execute(lanes, grading, runner, materials, **options)
    return grading


def _track(lane, phases, session, keep):
    side = lane.version.label
    lane.found = [session.completed(side, i, phase.name) for i, phase in enumerate(phases)]
    for i, phase in enumerate(phases):
        if lane.found[i] is None:
            session.update(side, i, phase.name, "pending")
    lane.progress = lambda i, state: session.update(side, i, phases[i].name, state)
    settle = lane.finish

    def finish(index, outcome):
        if outcome.reused:
            return
        settle(index, outcome)
        session.finish(side, index, phases[index].name, outcome)
        tidy(lane.dests[index], outcome.passed, keep=keep or bool(outcome.cycles))

    lane.finish = finish


def _phase_jail(lanes, private):
    configs = {
        lane.version.label: _jail((*private, *(other.version.repo for other in lanes
                                              if other.version.repo != lane.version.repo)))
        for lane in lanes
    }
    return lambda lane: configs[lane.version.label]


def executed_device_work(outcome) -> bool:
    """Check for accelerator compute in the measured scope of this linked ELF."""
    path = outcome.profile.get("report")
    if not path:
        return False
    try:
        timing = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(timing, dict):
        return False
    evidence = _placement_evidence({"sites": []}, timing, outcome.sha256)
    return bool(evidence["passed"] and evidence["observed_device_computes"])


def check_runtime_evidence(choice, *, compile_only=False) -> None:
    engine = choice.engine
    if (compile_only or not choice.engine_build.get("pinned")
            or engine.driver != "annotated-spike" or engine.fidelity != "cycle-approx"):
        raise ValueError("runtime evidence requires execution on pinned Annotated Spike")


def require_device_work(outcome) -> None:
    if outcome.passed and not executed_device_work(outcome):
        outcome.passed = False
        outcome.detail = "the measured invocation did not establish accelerator compute"


def _limit_host_work(outcome, phase, limits, engine, tools, timeout, isa) -> None:
    results = ir.entry_function(phase.module).function_type.outputs.data
    sizes = [math.prod(kind.get_shape()) for kind in results]
    widths = [np.dtype(reference.storage_dtype(str(kind.element_type))).itemsize for kind in results]
    try:
        problem = host_work.problem(host_work.measure(engine, tools, Path(outcome.elf), timeout=timeout, isa=isa),
                                    limits, sum(sizes), sum(map(math.prod, zip(sizes, widths, strict=True))))
    except NotMeasured as error:
        outcome.passed, outcome.detail = None, f"correct, but the host work was {error}"
        return
    except ValueError as error:
        problem = str(error)
    if problem:
        outcome.passed, outcome.detail = False, f"correct, but the host does the work: {problem}"


def _check_commands(outcome, rules, engine, tools, timeout, isa) -> None:
    try:
        problem = command_rules.measure(engine, tools, Path(outcome.elf), rules, timeout=timeout, isa=isa)
    except NotMeasured as error:
        outcome.passed, outcome.detail = None, f"correct, but its commands were {error}"
        return
    if problem:
        outcome.passed, outcome.detail = False, f"correct in the simulator, but unsafe on the hardware: {problem}"


def _placement_evidence(placement: dict, timing: dict, elf_sha256: str, *, search=None) -> dict:
    """Relate the shared lowering's legal site menu to commands from a digest-bound execution."""
    sites = placement["sites"]
    eligible = [row["site"] for row in sites if any(a["unit"] != "host" for a in row["alternatives"])]
    # An unsupported alternative doesn't imply that the whole site is blocked.
    refused = {site for row in (search or {}).get("refusals", ()) if row["code"] == "backend_capability"
               for site in row["sites"]}
    blocked = [row["site"] for row in sites if row["site"] in refused and row["site"] not in eligible]
    device_sites = [row for row in sites if row["placed"] != "host"]
    selected = [row["site"] for row in device_sites]
    omitted = sorted(set(eligible) - set(selected))
    binding = measurement.counter_scope(timing)
    pcs = ("begin_pc", "end_pc")
    bound = (timing.get("elf_sha256") == binding.get("elf_sha256") == elf_sha256
             and elf_sha256 is not None and timing.get("execution_completed") is True
             and timing.get("functional_status") == "PASS")
    features = timing.get("feature_counts") or {}
    counts = {name.removeprefix("target.class."): count for name, count in features.items()
              if name.startswith("target.class.compute") and type(count) is int and count >= 0}
    computes = sum(counts.values()) if bound and counts else None
    from merlin.compiler.semantic.work import static_contractions

    integer_sites = [row for row in device_sites if row["kind"] == "integer"]
    work = static_contractions(integer_sites)
    expected_macs = sum(work.values()) if work or not integer_sites else None
    observed_macs = features.get("target.useful_shape_macs") if bound else None
    enough_work = expected_macs == 0 or (
        expected_macs is not None and type(observed_macs) is int and observed_macs >= expected_macs
    )
    return {
        "schema": "merlin.phase_placement_evidence.v1", "elf_sha256": elf_sha256,
        "eligible_sites": eligible, "selected_sites": selected, "eligible_on_host": omitted,
        "backend_blocked_sites": blocked if search is not None else None,
        "placement_site_count": len(sites),
        "observed_compute_by_class": counts if bound else {}, "observed_device_computes": computes,
        "expected_contraction_macs": expected_macs, "observed_device_macs": observed_macs,
        **({"detail": "unknown integer contraction geometry"} if expected_macs is None else {}),
        "counter_window": {key: binding[key] for key in pcs} if bound else None,
        "runtime_scope": "whole phase",
        "passed": not omitted and computes is not None and (not selected or computes > 0) and enough_work,
    }


def _settle(lane, phases, policy, keep: bool, *, placement_evidence=False, runtime_evidence=False, limits=None,
            rules=None, choice=None, tools=None, design=None, timeout=None, isa=None, publish=False, warm=False):
    """A lane's ``finish``: the outcome takes its phase's name, fails on a forbidden instruction in its compile,
    and its directory is tidied at once (:func:`tidy`)."""

    def finish(index: int, outcome: execution.Outcome) -> None:
        outcome.program = phases[index].name
        directory = lane.dests[index]
        forbidden.fail_outcome(outcome, directory / "compile", policy, lane.plan)
        if runtime_evidence:
            require_device_work(outcome)
        if limits and outcome.passed and "host_only" not in phases[index].program.record:
            _limit_host_work(outcome, phases[index], limits, choice.engine,
                             tools or execution.Tools.find(repo=lane.version.repo), timeout, isa)
        if rules and outcome.passed:
            _check_commands(outcome, rules, choice.engine, tools or execution.Tools.find(repo=lane.version.repo),
                            timeout, isa)
        if placement_evidence and outcome.passed:
            def read(path):
                return json.loads(path.read_text()) if path.is_file() else {}

            plan = read(directory / "compile/input.placement.json")
            timing = read(Path(outcome.profile["report"])) if outcome.profile.get("report") else {}
            search = read(directory / "compile/input.dispatch-search.json")
            evidence = _placement_evidence(plan, timing, outcome.sha256, search=search or None) if plan else {
                "passed": False, "detail": "no placement receipt from the shared frontend",
            }
            if plan and not evidence["passed"] and choice is not None:
                from merlin.oot.grading.window_evidence import reconcile

                reconcile(evidence, plan, outcome, directory, choice=choice, design=design, timeout=timeout,
                          tools=tools or execution.Tools.find(repo=lane.version.repo),
                          prepared_sha256=phases[index].prepared_sha256)
            (directory / "placement-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
            outcome.profile["placement"] = evidence
            if not evidence["passed"]:
                outcome.passed = False
                outcome.detail = evidence.get("detail") or (
                    f"placement check failed: {len(evidence['eligible_on_host'])} eligible sites stayed on host, "
                    f"observed device computes: {evidence['observed_device_computes']}, "
                    f"device MACs {evidence['observed_device_macs']}/{evidence['expected_contraction_macs']} "
                    "observed/expected"
                )
        if publish:
            from merlin.oot.grading.panel import _publish_timing

            _publish_timing(choice, index, outcome, measurement.invocation_protocol(None, default_warm=warm))
        outcome.pruned = tidy(directory, outcome.passed, keep=keep)

    return finish


__all__ = ["CompileOnly", "PREPARE", "float_check", "grade", "harness", "qualify_phase", "tidy"]
