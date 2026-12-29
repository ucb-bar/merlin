"""Bind a timed linked executable to the rolling window that its backend emitted."""

import json
import subprocess
from pathlib import Path

from merlin.common.digest import sha256_file, sha256_text
from merlin.compiler.frontend import ir
from merlin.compiler.target.systolic.spatial.rolling_window import rolling_effects
from merlin.contracts import load_design
from merlin.oot.engines import Outcome, select
from merlin.oot.engines.drivers.annotated_spike import EVIDENCE, REPORT_SCHEMA, SCOPE, SCOPE_SCHEMA
from merlin.oot.grading import dispatch_trace, measurement
from merlin.oot.grading.input import design_path
from merlin.oot.repository.dispatch_checks import verify_program
from merlin.oot.repository.rolling import check_schedule, placed_dispatch, stage_file


def check_rolling_elf(elf, source, compiled, timing, *, design, tools, device_object, check_commands, timeout=120):
    """Replay a checked static program and pass its actual commands to the target verifier."""
    elf = Path(elf).resolve(strict=True)
    root = Path(compiled).resolve(strict=True)
    source = Path(source).read_bytes().decode("utf-8")
    timing = Path(timing)
    spec_directory = design_path(None, design)
    spec = load_design(spec_directory)
    target = spec_directory.parent if spec_directory.name == "spec" else spec_directory
    recipe = stage_file(root, "mixed.json")
    record = json.loads(recipe.read_text())
    if record.get("abi") != "merlin.c":
        raise ValueError("rolling trace requires the native merlin.c ABI")
    dispatch, emitted = placed_dispatch(source, record, 0, design=spec)
    rolling = emitted.get("rolling_window")
    if not isinstance(rolling, dict):
        fallback = emitted.get("schedule_fallback") or {}
        detail = f": {fallback['reason']}" if "reason" in fallback else ""
        raise ValueError(f"selected dispatch has no rolling window; emitted {emitted.get('path')}{detail}")
    text = stage_file(root, rolling["artifact"]).read_text()
    plan, proof = check_schedule(dispatch, emitted, text)
    if emitted.get("path") != ("rolling_grouped" if "output_rows_per_group" in proof else "rolling"):
        raise ValueError("rolling trace requires a consistent declared emitter route")
    schedule = json.loads(stage_file(root, record["program_schedule_lowering"]).read_text())
    entry = ir.entry_function(dispatch.function.parent_op())
    if len(record["dispatches"]) != 1 or dispatch.call.parent is not entry.body.block:
        raise ValueError("rolling trace currently requires one unconditional convolution call")
    symbol = emitted["symbol"]
    host = stage_file(root, "host.graph.mlir").read_text()
    obj = stage_file(root, device_object)
    table = subprocess.run([tools.bin / f"{tools.cc.name.removesuffix('-gcc')}-nm", "--defined-only",
                            "--format=posix", obj], capture_output=True, text=True, check=True, timeout=timeout)
    definitions = {fields[0] for line in table.stdout.splitlines()
                   if len(fields := line.split()) >= 2 and fields[1].lower() == "t"}
    checked = verify_program(source, host, {"0": symbol}, device_symbols=definitions)
    checked["device_object_sha256"] = sha256_file(obj)
    if checked != schedule:
        raise ValueError("rolling trace host schedule differs from the checked native ABI")
    if sha256_file(stage_file(root, record["artifact"])) != record["artifact_sha256"]:
        raise ValueError("rolling compile object differs from the recorded artifact")
    arity = {"symbol": symbol, "inputs": list(dispatch.call.operands), "outputs": list(dispatch.call.results)}
    outcome, runner = checked_outcome(elf, timing, spec.name, target, tools, role="rolling")
    calls = dispatch_trace.capture(outcome, [arity], tools, spec.name, target, timeout=timeout, ordered=True)
    (_, arguments, events), = calls
    effects = rolling_effects(text, plan, output_rows=proof.get("output_rows_per_group"))
    result = check_commands(spec, target, dispatch, plan, rolling, arguments, events, effects)
    return {
        "schema": "merlin.runtime.rolling_command_replay.v1",
        "elf_sha256": outcome.sha256, "timing_sha256": sha256_file(timing), "cycles": outcome.cycles,
        "timing_engine": runner.engine.name, "timing_engine_sha256": runner.engine_build["sha256"],
        "source_sha256": sha256_text(source), "compile_sha256": sha256_file(recipe), "design_sha256": spec.sha256,
        "schedule_sha256": proof["actual_ir_sha256"], "plan_sha256": proof["plan_sha256"],
        "symbol": symbol, "route": emitted["path"], **result,
    }


def checked_outcome(elf, timing, target_name, target, tools, *, role):
    """Bind replay to a complete counter scope from the registered timing model."""
    digest = sha256_file(elf)
    measured = json.loads(timing.read_text())
    runner = select(target_name, fidelity="cycle-approx", tools=tools, design=target)
    pinned = runner.engine_build.get("sha256", {})
    libraries = set(measured.get("loaded_library_sha256", ()))
    if (runner.engine.driver != "annotated-spike" or not runner.engine_build.get("pinned")
            or measured.get("schema") != REPORT_SCHEMA or measured.get("model_sha256") != pinned.get("model")
            or libraries != {pinned.get("extension"), pinned.get("provider")}):
        raise ValueError(f"{role} trace timing differs from the registered pinned Spike model or libraries")
    scope = measurement.counter_scope(measured)
    if (scope.get("schema") != SCOPE_SCHEMA or scope.get("input_sha256") != digest
            or scope.get("scope_sha256") != measured.get("scope_sha256")
            or scope != measurement.read(timing.parent / SCOPE)
            or scope.get("evidence_sha256") != sha256_file(timing.parent / EVIDENCE)
            or not measurement.genuine_cycles(measured.get("estimated_cycles"))):
        raise ValueError(f"{role} trace timing is missing checked, ELF-bound counter evidence")
    outcome = Outcome(elf.stem, role, {}, True, elf=str(elf), sha256=digest,
                      cycles=measured["estimated_cycles"], profile={"report": str(timing)})
    return outcome, runner
