"""Execute a pinned panel from prepared IR and independent captured outputs."""

import json
import math
import os
import subprocess
import time
from contextlib import nullcontext
from dataclasses import replace
from fcntl import LOCK_EX, flock
from functools import partial
from pathlib import Path

from merlin.api import load_bundle, prepare
from merlin.common import cache, cpu_pool, paths
from merlin.common.digest import canonical_sha256, is_sha256, sha256_file, sha256_text
from merlin.contracts import load_design
from merlin.oot.engines import NotMeasured
from merlin.oot.grading import execution_receipts, forbidden, measurement, phase, run
from merlin.oot.grading.input import design_path
from merlin.oot.grading.probe import Program, _jail, _run
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import ManifestError, refusal
from merlin.testgen.workload.study_timing import SCHEMA as STUDY_TIMING_SCHEMA
from merlin.verification.numerical import load_program, read_npz

PANEL_ENV = {"functional": "MERLIN_FUNCTIONAL_PANEL", "dense": "MERLIN_PERFORMANCE_PANEL",
             "historical": "MERLIN_HISTORICAL_FIXTURES", "performance": "MERLIN_STUDY_TIMING_PANEL"}
DENSE_ENV = "MERLIN_DENSE_PANEL_BUNDLE"
DENSE_SCHEMAS = {"merlin.measured_performance_gate.v1", "merlin.dense_panel.v1"}
CAPTURES_ENV = "MERLIN_HISTORICAL_CAPTURES"
RECEIPTS_ENV = "MERLIN_BASELINE_RECEIPTS"
QUALIFIED_BASELINE = "merlin.oot.performance_baseline.v1"


def _functional_costs(record, names, history):
    """Use a complete set of measured service seconds, otherwise the generated work estimates."""
    estimates = [record["full_cases"][name].get("cost", 1) for name in names]
    estimates = [v if measurement.genuine_cycles(v) else 1 for v in estimates]
    if history is None:
        return estimates, "input"
    try:
        times = [measurement.read(history / sha256_text(name))["seconds"] for name in names]
        if all(measurement.genuine_cycles(t) for t in times):
            return times, "measured"
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return estimates, "input"


def _publish_case(primary, index, result):
    """Signal one verified execution to the controller. Never award a score here."""
    tier = os.getenv("MERLIN_PROGRESS_TIER")
    digest = os.getenv("MERLIN_SNAPSHOT_DIGEST")
    directory = os.getenv("MERLIN_ROUND_DIR")
    if not (directory and tier and digest and result.passed and primary.engine_build.get("pinned")
            and primary.engine.fidelity == "cycle-approx" and not measurement.final_evaluation()):
        return
    path = Path(directory) / "passing" / f"{sha256_text(tier)}-{index:04d}.json"
    measurement.write(path, dict(tier=tier, digest=digest, program=result.program, completed_at=time.time()))


def _publish_timing(primary, index, result, protocol=None, occurrences=None):
    """A development hint. Only the complete tier verdict can admit a snapshot."""
    tier = os.getenv("MERLIN_PROGRESS_TIER")
    digest = os.getenv("MERLIN_SNAPSHOT_DIGEST")
    directory = os.getenv("MERLIN_ROUND_DIR")
    if not (tier and digest and directory and not measurement.final_evaluation()
            and primary.engine.fidelity == "cycle-approx" and primary.engine_build.get("pinned")
            and result.passed and measurement.genuine_cycles(result.cycles)
            and result.profile.get("timing_complete") is True
            and result.profile.get("estimated_cycles") == result.cycles):
        return
    path = Path(directory) / "progress" / f"{sha256_text(tier)}-{index:04d}.json"
    row = dict(digest=digest, tier=tier, program=result.program, engine=primary.engine.name,
               cycles=result.cycles, completed_at=time.time(), protocol=protocol)
    if occurrences:
        row["occurrences"] = occurrences
    if result.peak_cycles:
        row["peak_percent"] = 100 * result.peak_cycles / result.cycles
    # Never copy a raw trace, compiler path, input bytes or evaluator diagnostics to progress.
    activity = result.profile.get("activity") or {}
    if activity.get("cycles") == result.cycles:
        from merlin.oot.engines.drivers.service import reservation_summary

        row["activity"] = {key: activity[key] for key in (
            "cycles", "useful_macs", "padded_macs", "service", "streams", "roofline", "intensity_macs_per_byte"
        ) if key in activity}
        for group, fields in (
            ("issue", ("other_per_custom", "other_per_mac")),
            ("output_cost", ("instructions_per_output", "write_ratio", "interior_positions", "positions_per_image",
                             "full_window_bytes", "source_bytes")),
            ("static_device", ("clipped_store_sites", "division_sites", "mutable_global_bytes", "stack_bytes",
                               "largest_asm_buffer_bytes")),
        ):
            data = activity.get(group)
            if isinstance(data, dict):
                values = {key: value for key in fields if type(value := data.get(key)) in (int, float)
                          and 0 <= value < math.inf}
                if values:
                    row["activity"][group] = values
        if reservations := reservation_summary(activity):
            row["activity"]["reservations"] = reservations
    measurement.write(path, row)


def qualified_baseline(path, *, panel_sha256, family, engine, protocol=measurement.WARM_PROTOCOL):
    """Read a fixed oracle-side baseline, bound to the roster, engine, and invocation protocol."""
    record = json.loads(path.read_text())
    identity = (record.get("schema"), record.get("panel_sha256"), record.get("family"),
                record.get("engine"), record.get("protocol"))
    if identity != (QUALIFIED_BASELINE, panel_sha256, family, engine, protocol):
        raise ValueError("qualified baseline belongs to a different timing panel, engine, or protocol")
    cases = record.get("cases")
    if not isinstance(cases, dict) or not cases:
        raise ValueError("qualified baseline needs timed cases")
    for name, row in cases.items():
        if (not isinstance(row, dict) or not measurement.genuine_cycles(row.get("cycles"))
                or row.get("passed") is not True or not is_sha256(row.get("elf_sha256"))
                or not is_sha256(row.get("timing_sha256"))):
            raise ValueError(f"{name}: qualified baseline needs a correct ELF with a valid timing estimate")
    return cases


def publish_qualified_baseline(path, *, catalog, family, engine, outcomes, compiler_sha256=None,
                               protocol=measurement.WARM_PROTOCOL):
    """Publish a full reference family from exact numerical and complete timing receipts."""
    panel = json.loads(catalog.read_text())
    roster = panel["selected_cases"] if family == "dense" else panel["families"][family]
    publish_baseline(path, roster_sha256=sha256_file(catalog), family=family, roster=roster,
                     engine=engine, outcomes=outcomes, compiler_sha256=compiler_sha256, protocol=protocol)


def publish_baseline(path, *, roster_sha256, family, roster, engine, outcomes, compiler_sha256=None,
                     protocol=measurement.WARM_PROTOCOL):
    """Publish a comparator for one complete roster and execution protocol."""
    if protocol not in (measurement.WARM_PROTOCOL, measurement.FIRST_PROTOCOL):
        raise ValueError("unknown invocation protocol")
    if engine.get("pinned") is not True:
        raise ValueError("qualified baselines require a pinned simulator")
    if compiler_sha256 is not None and not is_sha256(compiler_sha256):
        raise ValueError("invalid qualified baseline compiler identity")
    cases = {}
    for outcome in outcomes:
        case = outcome.program
        if case in cases or not _positive_cycles(outcome) or not outcome.elf:
            raise ValueError(f"{case}: expected one correct and timed baseline run")
        elf = Path(outcome.elf)
        timing = Path(outcome.profile["report"])
        evidence = json.loads(timing.read_text())
        if (sha256_file(elf) != outcome.sha256 or not evidence.get("execution_completed")
                or not evidence.get("timing_complete") or evidence.get("estimated_cycles") != outcome.cycles
                or evidence.get("elf_sha256") != outcome.sha256):
            raise ValueError(f"{case}: timing evidence differs from the executed ELF")
        cases[case] = {"passed": True, "cycles": outcome.cycles, "elf_sha256": outcome.sha256,
                       "timing_sha256": sha256_file(timing)}
        if (loads := outcome.profile.get("command_trace", {}).get("weight_loads")) is not None:
            cases[case]["weight_loads"] = loads
    if set(cases) != set(roster):
        raise ValueError("qualified baseline must cover every case in the timing family")
    measurement.write(path, {"schema": QUALIFIED_BASELINE, "panel_sha256": roster_sha256,
                             "family": family, "engine": engine, "protocol": protocol,
                             "compiler_sha256": compiler_sha256, "cases": cases})


def check_qualified_baseline(panel, family, path, *, design=None, target=None, protocol=measurement.WARM_PROTOCOL):
    """Verify that a study can obtain a score for every case in a required timing family."""
    catalog = panel if family == "dense" else panel / "panel.json"
    record = json.loads(catalog.read_text())
    engine = run.select(target or record["target"], fidelity="cycle-approx", tools=run.Tools.find(), design=design)
    return _checked_baseline(path, catalog, record, family, engine.engine_build, protocol)


def _checked_baseline(path, catalog, record, family, engine, protocol=measurement.WARM_PROTOCOL):
    if family == "dense":
        roster = record.get("selected_cases") if record.get("schema") in DENSE_SCHEMAS else None
    else:
        roster = record.get("families", {}).get(family) if record.get("schema") == STUDY_TIMING_SCHEMA else None
    if not roster:
        raise ValueError(f"the timing panel does not declare {family!r}")
    cases = qualified_baseline(path, panel_sha256=sha256_file(catalog), family=family, engine=engine, protocol=protocol)
    if set(cases) != set(roster):
        raise ValueError("qualified baseline must cover every case in the timing family")
    return cases


def catalog_baseline(directory, family):
    validate_family(directory, family)
    path = directory / f"{family}.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular timing baseline for {family!r}")
    return path


def validate_family(directory, family):
    """Only prepared rosters can be graded. Family names also enter output paths."""
    if not family or not family.replace("-", "_").isidentifier():
        raise ValueError("expected a performance family name")
    record = json.loads((directory / "panel.json").read_text())
    families = record.get("families")
    if record.get("schema") != STUDY_TIMING_SCHEMA or not isinstance(families, dict) or family not in families:
        raise ValueError(f"no prepared timing family {family!r}")


def required_inputs(argv, cwd):
    """Resolve the catalog and any accompanying files declared in a grade-panel tier."""
    kind = argv[argv.index("--kind") + 1]
    variable = argv[argv.index("--panel-env") + 1] if "--panel-env" in argv else PANEL_ENV[kind]
    catalog = argv[argv.index("--panel") + 1] if "--panel" in argv else paths.env(variable)
    public = "--development-family" in argv or "--development-case" in argv
    catalog_file = {"historical": "cases.json", "performance": "panel.json"}.get(kind)
    if public:
        catalog_file = None
    entries = [(variable, catalog, catalog_file)]
    if kind == "dense":
        bundle = argv[argv.index("--dense-env") + 1] if "--dense-env" in argv else DENSE_ENV
        entries.append((bundle, paths.env(bundle), "bundle.json"))
    if kind == "performance" and catalog:
        entries.append((f"{variable} bundle", Path(catalog).parent if public else catalog, "bundle/bundle.json"))
    if "--catalog-baseline" in argv and catalog:
        family = argv[argv.index("--family") + 1]
        entries.append((f"{variable} baseline", catalog, f"{family}.json"))
    if "--qualified-baseline-env" in argv:
        key = argv[argv.index("--qualified-baseline-env") + 1]
        entries.append((key, paths.env(key), None))
    if kind == "historical":
        captures = argv[argv.index("--captures") + 1] if "--captures" in argv else paths.env(CAPTURES_ENV)
        entries.append((CAPTURES_ENV, captures, "summary.json"))
        if "--historical-reference-env" in argv:
            key = argv[argv.index("--historical-reference-env") + 1]
            entries.append((key, paths.env(key), None))
    return [(variable, (cwd / value / basename if basename else cwd / value) if value else None)
            for variable, value, basename in entries]


def pinned(directory, record):
    path = (directory / record["path"]).resolve(strict=True)
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"panel input changed: {path}")
    return path


def _baseline_domain(reference):
    unsupported, missing = [], []
    for row in reference:
        if _positive_cycles(row):
            continue
        reasons = row.profile.get("unresolved") or ()
        (unsupported if row.passed and reasons else missing).append(row.program)
    return unsupported, missing


def _case_floor(verdict, names, floor):
    metrics = verdict["metrics"]
    scores = metrics["speedup_by_program"]
    current = metrics["cycles_by_program"]
    baseline = metrics["baseline_cycles_by_program"]
    misses = [name for name in names if name not in scores or baseline[name] < floor * current[name]]
    if verdict["passed"] and misses and all(name in scores for name in names):
        metrics["below_floor_paired_speedup"] = metrics["speedup"]
    verdict["passed"] &= not misses
    verdict["checks"].append({"name": "per-case-speedup", "passed": not misses,
                              "detail": f"{len(names) - len(misses)}/{len(names)} cases at {floor:g}x or better"
                                        + (f". Below floor or untimed: {', '.join(misses)}" if misses else "")})


def missing_forms(compiled, manifest):
    """Give bounded guidance on a host fallback. Report form names only, never shapes or source data."""
    from merlin.oot.repository.forms import accepts_form, accepts_mapping, required_form

    search = compiled / "input.dispatch-search.json"
    try:
        if search.is_symlink() or not search.is_file() or search.stat().st_size > 4_000_000:
            return ""
        refusals = json.loads(search.read_text())["refusals"]
        missing = set()
        for row in refusals:
            if row["code"] == "backend_capability" and row["unit"] == manifest.target:
                if not row["parameters"]:
                    continue
                form = required_form(row)
                if not accepts_form(manifest.accepts, form):
                    missing.add(form)
                elif form == "dispatch_elementwise" and not accepts_mapping(manifest, form, row.get("mapping")):
                    missing.add(f"{form} ({row['mapping']})")
    except (ValueError, KeyError, TypeError, AttributeError, OSError, RecursionError):
        return ""
    if not missing:
        return ""
    return ". Check lowering and manifest accepts for rejected forms " + ", ".join(sorted(missing)[:4])


def _proof_source(program, compiled):
    """Bind the source to the same verified input ABI as execution, before any target lowering."""
    from merlin.compiler.normalize import normalize
    from merlin.compiler.normalize.weights import source_with_bound_inputs

    interface = compiled / "input.interface.mlir"
    if not interface.is_file():
        return program.text
    lowering = json.loads((compiled / "input.lowering.json").read_text())
    if lowering.get("native_binding"):
        raise ValueError("the proof does not follow native input packing")
    layouts, _ = run.input_layouts(compiled)
    if not layouts:
        return program.text
    if program.captured is None:
        raise ValueError("input permutations require the original capture")
    expected = normalize(program.captured).record()
    normalized = lowering["normalized"]
    if (normalized["prepared_sha256"] != expected["prepared_sha256"]
            or canonical_sha256(normalized["weight_layouts"]) != canonical_sha256(expected["weight_layouts"])
            or lowering["interface"]["sha256"] != sha256_file(interface)):
        raise ValueError("input layouts do not match the captured program and interface")
    source = source_with_bound_inputs(program.text, layouts)

    def ports(text):
        return [(p.element, p.shape, p.output) for p in run.signature(text)]

    if ports(source) != ports(interface.read_text()):
        raise ValueError("input layouts do not explain the compiled ABI")
    return source


def _dispatch_rows(compiled, requirement, expected_groups):
    path = compiled / "dispatch-lowering.json"
    rows = json.loads(path.read_text()) if path.is_file() else []
    predicates = {
        "direct_convolution": lambda row: row["schedule"] == "direct_convolution",
        "biased_direct_convolution": lambda row: (row["schedule"] == "direct_convolution" and row["scaled"]
                                                   and len(row["inputs"]) == 3),
        "scaled": lambda row: row["scaled"],
        "shared": lambda row: row["retained"],
        "shared_scaled": lambda row: row["scaled"] and row["retained"],
    }
    if sum(map(predicates[requirement], rows)) < expected_groups:
        raise ValueError(f"the panel requires {expected_groups} checked {requirement} lowerings")
    return rows


def _require_dispatch(outcome, compiled, rows, *, tools, spec, design, timeout, scope=None, load_io=None, choice=None):
    from merlin.compiler.frontend import ir
    from merlin.compiler.schedule import program as program_schedule
    from merlin.oot.grading import dispatch_commands, dispatch_trace
    from merlin.oot.repository.dispatch_checks import requirements

    interface = compiled / "input.interface.mlir"
    source = interface.read_text()
    contracts = {}
    placement = {}
    requirements(source, contracts=contracts, placement=placement)
    schedule_path = compiled / f"input.{program_schedule.FILENAME}"
    schedule = None
    expected = None
    if placement.get("conditional") and not schedule_path.is_file():
        raise ValueError("structured command proof requires the checked input schedule")
    if schedule_path.is_file():
        placed = ir.parse(source)
        schedule = program_schedule.read(schedule_path.read_text(), placed).record()
        dispatches = list(program_schedule.dispatch_steps(schedule))
        if any(index >= len(dispatches) for index in contracts):
            raise ValueError("command proof is outside the checked program schedule")
        if any("path" in step for step in dispatches):
            from merlin.verification.reference import evaluate

            if load_io is None:
                raise ValueError("structured command proof requires the same inputs as the linked invocation")
            bindings = {dispatches[row["index"]]["callee"]: row["symbol"] for row in rows}
            arguments, _ = load_io()
            expected = []

            def observe(call):
                if (symbol := bindings.get(call.callee.root_reference.data)) is not None:
                    expected.append(symbol)

            evaluate(placed, arguments, observe_placed=observe)
    # Permit only verified zero storage for an explicitly padded window.
    padding = [] if any(any((c.get("window") or {}).get("padding", ())) for c in contracts.values()) else None
    bound = scope is not None
    if not bound:
        calls = dispatch_trace.capture(outcome, rows, tools, spec.name, design, timeout=timeout,
                                       expected=expected, ordered=True, choice=choice, padding=padding)
    else:
        calls = dispatch_trace.replay(outcome, scope, rows, tools, spec.name, design, timeout=timeout,
                                      expected=expected, ordered=True, choice=choice, padding=padding)
    observed, streams = [], []
    by_symbol = {row["symbol"]: row for row in rows}
    for occurrence, (symbol, arguments, events) in enumerate(calls):
        row = by_symbol[symbol]
        events = tuple(events)
        try:
            summary = dispatch_commands.verify(spec, row, contracts[row["index"]], arguments, events,
                                               padding=padding or ())
        except ValueError as exc:
            raise ValueError(f"{symbol}: {exc}") from exc
        observed.append({"index": row["index"], "symbol": symbol, "occurrence": occurrence, **summary})
        # Preserve order and operands for independent ELF lifting without a second simulator run.
        streams.append({"symbol": symbol, "arguments": list(arguments),
                        "ordered_pc_word_operands_sha256": canonical_sha256(events)})
    evidence = {"schema": "merlin.oot.dispatch_commands.v1", "elf_sha256": outcome.sha256,
                "interface_sha256": sha256_file(interface),
                "lowering_sha256": sha256_file(compiled / "dispatch-lowering.json"),
                "calls": observed, "streams": streams}
    if schedule is not None:
        evidence["program_schedule_sha256"] = schedule["sha256"]
        evidence["observed_steps"] = [dispatches[row["index"]].get("path", dispatches[row["index"]]["operation"])
                                      for row in observed]
        if expected is not None:
            evidence["expected_symbols"] = expected
    if not bound:
        evidence["timing_sha256"] = sha256_file(outcome.profile["report"])
    else:
        evidence["scope"] = scope
    return evidence


def _bundle_io(directory, name):
    data = load_program(directory, name, io_only=True)
    return data.arguments, data.goldens


def _fixture_io(path, inputs, outputs):
    arrays = read_npz(path)
    return ([arrays[f"arg{i}"] for i in range(inputs)],
            [arrays[f"out{i}"] for i in range(outputs)])


def transfer_probes(record, spec):
    """Sample repeated full transfers, partial tails and long single-row products."""
    # The panel supplies shapes. The compiler's current spec supplies the limits.
    if record["target"] != spec.name or len(spec.software["transfers"]) != 1:
        raise ValueError("transfer probes require a matching target and one declared mover")
    mover, = spec.software["transfers"].values()
    groups = {}
    for name in record["selected_cases"]:
        row = record["cases"][name]
        mapping = spec.software["mappings"][row["mapping"]]
        if mapping["operation"] != "matmul":
            continue
        memory = spec.software["memories"][mapping["operand_storage"]]
        bits = spec.numerics["formats"][memory["format"]]["bits"]
        row_bits = mover["load"]["max_row_bytes"] * 8
        if row_bits < bits:
            raise ValueError("DMA row cannot hold one operand element")
        m, k, n = row["shape_mkn"]
        # A[M,K] and B[K,N] have independent contiguous dimensions. A legal
        # widening may apply only when the whole row splits into full loads.
        for axis, extent in (("lhs", k), ("rhs", n)):
            size = extent * bits
            if size <= row_bits:
                continue
            boundary = "tail" if size % row_bits else "aligned"
            for regime, distance in ((boundary, size - row_bits), ("long", -size)):
                if regime == "long" and m != 1:
                    continue
                key = row["mapping"], axis, regime
                rank = (distance, m * k * n, name)
                if key not in groups or rank < groups[key]:
                    groups[key] = rank
    if not groups:
        raise ValueError("no selected dense shape crosses a declared DMA row limit")
    return sorted({rank[-1] for rank in groups.values()})


def load_cases(panel, kind, *, design=None, dense=None, names=None, family=None, all_functional=False):
    """Yield checked programs for a loaded design and a per-job reader for their captured inputs and outputs."""
    record = json.loads(panel.read_text())
    bundles, prepared = {}, {}

    def capture(manifest, name, *, exact_float=False):
        if manifest not in bundles:
            bundles[manifest] = load_bundle(manifest.parent)
            prepared[manifest] = {item.name: item for item in prepare(bundles[manifest], design=design)}
        bundle, item = bundles[manifest], prepared[manifest][name]
        program = Program("forward", phase._forward(item), {}, kind, bundle=bundle, captured=item,
                          exact_float=exact_float)
        return program, partial(_bundle_io, bundle.path, name)

    if kind == "dense":
        manifest = dense.resolve(strict=True) / "bundle.json"
        package = json.loads((manifest.parent.parent / "package.json").read_text())
        if record["schema"] not in DENSE_SCHEMAS or sha256_file(manifest) != package["bundle_sha256"]:
            raise ValueError("dense panel does not identify the prepared bundle")
        if record["package_sha256"] != sha256_file(manifest.parent.parent / "package.json"):
            raise ValueError("dense performance selection names a different package")
        for name in record["selected_cases"]:
            if names is None or name in names:
                yield name, *capture(manifest, "perf_" + name.replace(":", "_"))
        return

    if kind == "performance":
        if record["schema"] != STUDY_TIMING_SCHEMA:
            raise ValueError("expected a prepared study timing panel")
        selected = record["families"].get(family)
        if not selected or len(set(selected)) != len(selected):
            raise ValueError(f"expected a nonempty, unique timing roster for {family!r}")
        manifest = pinned(panel.parent, {"path": "bundle/bundle.json", "sha256": record["bundle_sha256"]})
        for name in selected:
            if names is None or name in names:
                yield name, *capture(manifest, name, exact_float=True)
        return

    from merlin.testgen.workload.functional_gate import require_complete

    require_complete(record)
    for name in functional_roster(record, all_functional):
        if names is not None and name not in names:
            continue
        case = record["full_cases"][name]
        exact = case["comparison"] == "exact"
        artifacts = {key: pinned(panel.parent, value) for key, value in case["artifacts"].items()}
        if "bundle" in artifacts:
            yield name, *capture(artifacts["bundle"], case["program"], exact_float=exact)
            continue
        program = Program("forward", artifacts["mlir"].read_text(), {}, case["family"], exact_float=exact)
        yield name, program, partial(_fixture_io, artifacts["tensors"], case["inputs"], case["outputs"])


def _refusal(exc):
    return None if isinstance(exc, NotMeasured) else False


def application_counts(record, programs):
    """Only exact captured geometries have a per-program count. Omit site identities."""
    counts = {}
    for program in programs:
        count = record.get("cases", {}).get(program, {}).get("application_occurrences")
        if count is not None:
            if type(count) is not int or count < 0:
                raise ValueError("application occurrences must be a nonnegative integer")
            if count:
                counts[program] = count
    return counts


def functional_roster(record, all_functional):
    """The selected iteration gate or every checked-source case it was selected from."""
    return list(record["full_cases"]) if all_functional else record["selected"]


def _positive_cycles(outcome):
    return outcome.passed and measurement.genuine_cycles(outcome.cycles)


def _execute_baseline(job, choice, tools, timeout_s, directory, identity, *, cache_timing_domain=False,
                      runtime_evidence=False):
    """Pin execution by the linked harness (including its inputs and goldens) and engine."""
    outcome = job.outcome
    if runtime_evidence:
        identity = {**identity, "runtime_evidence": True}
    fingerprint = canonical_sha256({**identity, "elf_sha256": outcome.sha256})
    receipt = directory / f"{fingerprint}.json"
    with receipt.with_suffix(".lock").open("a") as lease:
        flock(lease, LOCK_EX)
        try:
            record = json.loads(receipt.read_text())
            cycles = record["cycles"]
            if record["sha256"] == fingerprint and measurement.genuine_cycles(cycles):
                if not runtime_evidence or _restore_baseline_timing(job, record, cycles, choice.engine):
                    outcome.passed, outcome.cycles, outcome.reused = True, cycles, True
                    outcome.detail = f"{cycles} cycles (reused identical baseline ELF)"
                    return fingerprint
            if (not runtime_evidence and cache_timing_domain and record["sha256"] == fingerprint and cycles is None
                    and record.get("unresolved")):
                outcome.passed, outcome.reused = True, True
                outcome.profile["unresolved"] = record["unresolved"]
                outcome.detail = "Correct; the pinned timing model could not time this baseline ELF."
                return fingerprint
        except (OSError, KeyError, TypeError, ValueError):
            pass
        with choice.engine.hold(label=f"baseline {outcome.program}"):
            run.execute_job(choice.engine, tools, job, timeout_s)
        if _positive_cycles(outcome) and (not runtime_evidence or phase.executed_device_work(outcome)):
            record = {"sha256": fingerprint, "cycles": outcome.cycles}
            if runtime_evidence:
                record["timing"] = json.loads(Path(outcome.profile["report"]).read_text())
            cache.write_artifact(receipt, json.dumps(record).encode())
        elif not runtime_evidence and cache_timing_domain and outcome.passed and outcome.profile.get("unresolved"):
            cache.write_artifact(receipt, json.dumps({"sha256": fingerprint, "cycles": None,
                                                     "unresolved": outcome.profile["unresolved"]}).encode())
    return fingerprint


def _restore_baseline_timing(job, record, cycles, engine=None):
    """Recheck the cached counter scope and make the timing report available to the grader."""
    from merlin.oot.engines.drivers.annotated_spike import REPORT, AnnotatedSpike, summarize

    timing = record.get("timing")
    if (not isinstance(timing, dict) or timing.get("estimated_cycles") != cycles
            or timing.get("timing_complete") is not True):
        return False
    path = job.elf.parent / REPORT
    profile = summarize(timing, path, model_path=engine.files()["model"] if isinstance(engine, AnnotatedSpike) else None)
    measurement.write(path, timing)
    if not phase.executed_device_work(replace(job.outcome, profile=profile)):
        return False
    job.outcome.profile.update(profile)
    return True


def grade(repo, panel, kind, out, *, dense=None, captures=None, main_only=False, baseline=None, names=None,
          fidelity, timeout_s, jobs, design=None, reuse_baseline=False, paired=False, strict_timing=False, family=None,
          require_reusable_plan=False, require_weight_reuse=False, baseline_timing_domain=False,
          baseline_receipt=None, qualify_baseline=False, require_dispatch=None, min_case_speedup=None,
          witness=False, development_family=False, historical_reference=None, runtime_evidence=False, precheck=False, keep_artifacts=False,
          verify_command_schedule=False, word_poison=False, all_functional=False, transfer_probes_only=False,
          invocation=None, prove=False):
    """Compile all cases through the candidate's shared plan and native backend."""
    panel = panel.resolve(strict=True)
    if development_family:
        if (kind != "performance" or not runtime_evidence or names or witness or baseline or baseline_receipt
                or qualify_baseline or require_weight_reuse or paired or panel.name != "panel.json"):
            raise ValueError("family readiness needs a complete public panel.json with runtime evidence and no baseline")
        panel = panel.parent
    out = out.resolve()
    if dense is not None:
        dense = dense.resolve(strict=True)
    if captures is not None:
        captures = captures.resolve(strict=True)
    catalog_file = {"historical": "cases.json", "performance": "panel.json"}.get(kind)
    catalog = panel / catalog_file if catalog_file else panel
    record = json.loads(catalog.read_text())
    if all_functional and kind != "functional":
        raise ValueError("the full functional roster requires a functional panel")
    try:
        chain = resolve(repo)
    except ManifestError as exc:
        return refusal(exc)
    target = chain.manifest.target
    expected_target = record.get("target")
    if kind == "historical":
        from merlin.oot.grading.archive import ARCHIVE
        expected_target = ARCHIVE["target"]
    if expected_target != target:
        raise ValueError(f"panel target {expected_target} differs from compiler target {target}")
    tools = run.Tools.find(repo=repo)
    primary = run.select(target, fidelity=fidelity, tools=tools, design=design)
    if runtime_evidence and (primary.engine.driver != "annotated-spike" or not primary.engine_build.get("pinned")):
        raise ValueError("runtime evidence requires pinned Annotated Spike")
    if transfer_probes_only:
        if kind != "dense" or baseline or baseline_receipt or qualify_baseline or not runtime_evidence:
            raise ValueError("transfer probes require a standalone dense panel with runtime evidence")
        probe_spec = load_design(design_path(target, design))
        probes = transfer_probes(record, probe_spec)
        if names is not None and (len(names) != 1 or names[0] not in probes):
            raise ValueError("select a single declared transfer probe")
        names = names or probes
        precheck = True
    if precheck and primary.engine.driver != "annotated-spike":
        raise ValueError("pre-timing checks require Annotated Spike's counter window")
    performance = kind == "performance"
    if development_family and record.get("development") is not True:
        raise ValueError("family readiness requires public development inputs")
    if witness and (not performance or not record.get("development") or not names or len(names) != 1
                    or baseline is not None or baseline_receipt is not None or qualify_baseline):
        raise ValueError("a development replay requires one public timing witness and no baseline")
    qualified = baseline_receipt is not None or qualify_baseline
    if invocation is not None and (kind not in {"dense", "performance"} or fidelity != "cycle-approx"):
        raise ValueError("explicit invocation requires a dense or performance cycle-approx panel")
    protocol = measurement.invocation_protocol(invocation, default_warm=paired or performance or qualified)
    family = "dense" if kind == "dense" and qualified else family
    if min_case_speedup is not None and (
        not math.isfinite(min_case_speedup) or min_case_speedup <= 0
        or (baseline is None and baseline_receipt is None and historical_reference is None) or baseline_timing_domain
    ):
        raise ValueError("a per-case speedup floor requires a positive finite value and complete paired timing")
    if require_dispatch and (primary.engine.driver != "annotated-spike" or fidelity != "cycle-approx"
                             or chain.manifest.host_compilation != "merlin"):
        raise ValueError("required dispatches need shared host compilation and cycle-approx command evidence")
    if verify_command_schedule and (kind != "dense" or primary.engine.driver != "annotated-spike"
                                    or not primary.engine_build.get("pinned")):
        raise ValueError("command schedule replay requires a dense panel on pinned Annotated Spike")
    spec = load_design(design_path(target, design)) if require_dispatch or verify_command_schedule else None
    proved_by = design_path(target, design) if prove else None
    minimum_groups = record.get("minimum_groups", {}) if performance else {}
    if (not isinstance(minimum_groups, dict) or any(type(count) is not int or count < 1
                                                   for count in minimum_groups.values())):
        raise ValueError("minimum_groups must give a positive dispatch count for each named case")
    if qualify_baseline and (kind not in ("dense", "performance") or names or baseline is not None or baseline_receipt is not None):
        raise ValueError("baseline qualification measures one complete performance family")
    if performance and not family:
        raise ValueError("performance grading requires a family")
    if baseline_receipt is not None and (
        kind not in ("dense", "performance") or baseline is not None or reuse_baseline or baseline_timing_domain
    ):
        raise ValueError("a qualified baseline is a standalone fully timed performance reference")
    if require_weight_reuse and (not performance or family != "shared-projection"
                                 or baseline is None and baseline_receipt is None and not (qualify_baseline or witness)):
        raise ValueError("weight-reuse evidence requires a paired shared-projection panel or a public witness")
    if baseline_timing_domain and not performance:
        raise ValueError("baseline timing domain requires a paired performance family")
    if performance and primary.engine.driver != "annotated-spike":
        raise ValueError("performance grading requires Annotated Spike")
    if performance and record["design_sha256"] != load_design(design_path(target, design)).sha256:
        raise ValueError("performance panel was generated for a different design spec")
    strict_timing = strict_timing or performance or qualified
    if strict_timing and (fidelity != "cycle-approx" or not primary.engine_build.get("pinned")):
        raise ValueError("strict timing requires a pinned cycle-approx engine")
    if historical_reference is not None and (not paired or baseline is not None or baseline_receipt is not None):
        raise ValueError("a saved historical reference requires paired historical replay and no baseline compiler")
    if paired and (kind != "historical" or (baseline is None and historical_reference is None) or fidelity != "cycle-approx"
                   or primary.engine.driver != "annotated-spike" or not primary.engine_build.get("pinned")):
        raise ValueError("paired historical replay requires a baseline and pinned Annotated Spike")
    policy = forbidden.load(target, design)
    if require_weight_reuse:
        from merlin.oot.grading.dispatch_measurement import host_load_encodings

        selected_design = load_design(design_path(target, design))
        host_load_encodings(selected_design)  # refuses a design without them before any work
    # Only the per-case input IR is copied into the compiler's scratch directory.
    private = [panel if catalog_file else panel.parent, out]
    if dense is not None:
        private.append(dense)
    if kind == "functional":
        for name in functional_roster(record, all_functional):
            if names is not None and name not in names:
                continue
            artifacts = record["full_cases"][name]["artifacts"]
            if "bundle" in artifacts:
                private.append((panel.parent / artifacts["bundle"]["path"]).resolve().parent)
            else:
                private.extend((panel.parent / item["path"]).resolve().parent for item in artifacts.values())
    if kind == "historical":
        from merlin.oot.grading.historical_cases import cases as historical_cases

        private.append(captures)
        cases = list(historical_cases(panel, captures, names=names, main_only=main_only))
    else:
        cases = list(load_cases(catalog, kind, design=load_design(design_path(target, design)), dense=dense, names=names,
                                family=family, all_functional=all_functional))
    if not cases or (names and set(names) != {row[0] for row in cases}):
        raise ValueError("no cases found or requested case is outside the fixed panel")
    counts = application_counts(record, (row[0] for row in cases)) if kind == "dense" else {}
    if word_poison:
        if baseline_receipt or qualify_baseline or historical_reference:
            raise ValueError("word poison needs a live comparator using the same harness")
        cases = [(name, replace(program, word_poison=True), load_io) for name, program, load_io in cases]
    catalog_sha256 = sha256_file(catalog)
    fixed = None
    historical_record = None
    historical_fixed = None
    if historical_reference is not None:
        from merlin.oot.grading.historical_cases import timed_reference

        historical_reference = historical_reference.resolve(strict=True)
        historical_record = timed_reference(historical_reference, catalog, primary.engine_build)
        historical_fixed = historical_record["cases"]
        private.append(historical_reference)
    if baseline_receipt is not None:
        baseline_receipt = baseline_receipt.resolve(strict=True)
        fixed = _checked_baseline(baseline_receipt, catalog, record, family, primary.engine_build, protocol)
        if require_weight_reuse and any(type(row.get("weight_loads")) is not int or row["weight_loads"] <= 0
                                        for row in fixed.values()):
            raise ValueError("the shared projection baseline requires observed weight loads")
        private.append(baseline_receipt)
    if protocol == measurement.WARM_PROTOCOL or (kind == "dense" and fidelity == "cycle-approx"):
        cases = [(name, replace(program, warmup=protocol == measurement.WARM_PROTOCOL), load_io)
                 for name, program, load_io in cases]
    if reuse_baseline and (kind not in {"dense", "performance"} or fidelity != "cycle-approx" or baseline is None):
        raise ValueError("--reuse-baseline needs a timed development panel and a baseline")
    receipts = None
    if reuse_baseline:
        receipts = Path(os.getenv(RECEIPTS_ENV) or out.parent / "baseline-receipts").resolve()
        receipts.mkdir(parents=True, exist_ok=True)
        private.append(receipts)
    can_reuse = (receipts is not None and primary.engine.driver == "annotated-spike"
                 and primary.engine_build.get("pinned") and primary.engine.batch == 1
                 and not measurement.fresh())
    executions = execution_receipts.directory(primary, kind) if not (paired or witness or qualify_baseline or
                                                                    require_weight_reuse or verify_command_schedule) else None
    if executions:
        private.append(executions)
    private = set(private)
    jail = _jail(tuple(sorted(path for path in private if not private.intersection(path.parents))))
    descriptions = [program.describe() | {"name": name} for name, program, *_ in cases]
    workload = canonical_sha256({"catalog": catalog_sha256, "programs": descriptions,
                                 "word_poison": word_poison, "target": target,
                                 "transfer_design": probe_spec.sha256 if transfer_probes_only else None})
    required_dispatch = {
        name for name, *_ in cases
        if kind != "functional" or record["full_cases"][name]["placement"] in {"device_only", "mixed"}
    }

    candidate_jail, baseline_jail = jail, jail
    baseline_tools = tools
    if baseline is not None and (reuse_baseline or paired or performance):
        if resolve(baseline).manifest.target != target:
            raise ValueError("the baseline must compile for the same target as the candidate")
        if baseline.resolve() != repo.resolve():
            candidate_jail = _jail((*private, baseline.resolve()))
            baseline_jail = _jail((*private, repo.resolve()))
        baseline_tools = run.Tools.find(repo=baseline)

    def measure(candidate, directory, compile_jail, selected_tools, *, cached=False, session=None):
        composition = resolve(candidate)
        side = directory.name
        report = run.RunReport.chosen(primary, 0, descriptions, str(directory))
        if composition.manifest.build:
            with cpu_pool.slot(label="build panel compiler"):
                report.build_error = _run(composition.manifest.build, candidate, {}, timeout_s * 4,
                                          compile_jail, selected_tools.compile_env()) or None
            if report.build_error:
                if session:
                    for index, (name, *_) in enumerate(cases):
                        if session.completed(side, index, name) is None:
                            session.update(side, index, name, "failed")
                return report

        # Hints never enter a verdict or change case identifiers, random seeds or output paths.
        history = None
        costs = [fixed[name]["cycles"] for name, *_ in cases] if fixed else None
        if kind == "functional" and candidate == repo:
            if executions:
                key = canonical_sha256([catalog_sha256, primary.engine_build, protocol, word_poison])
                history = executions / "costs" / key
            names_in_order = [name for name, *_ in cases]
            costs, source = _functional_costs(record, names_in_order, history)
            measurement.write(directory / "dispatch-order.json", {
                "estimate": source,
                "order": sorted(range(len(cases)), key=lambda i: -costs[i]),
            })

        def one(index):
            name, program, load_io = cases[index]
            if session:
                if previous := session.completed(side, index, name):
                    return previous
                session.update(side, index, name, "compiling")
            dest = directory / f"{index:03d}"
            env = selected_tools.compile_env()
            if require_reusable_plan and candidate == repo:
                env["MERLIN_REQUIRE_REUSABLE_PLAN"] = "1"
            options = dict(tools=selected_tools, engine=primary.engine, target=target, timeout_s=timeout_s,
                           jail=compile_jail, env=env, isa=None, load_io=load_io)
            compile_args = (candidate, composition.manifest.compile, composition, program, index, 0, dest)
            receipt = None
            rows = []
            proof = None
            if cached and not require_weight_reuse:
                result, job = run._build(*compile_args, **options)
                if job is not None:
                    identity = {"schema": "merlin.dense_baseline.v1", "protocol": protocol,
                                "panel": catalog_sha256, "case": name,
                                "engine": primary.engine_build, "run": primary.engine.option.run}
                    receipt = _execute_baseline(job, primary, selected_tools, timeout_s, receipts, identity,
                                                cache_timing_domain=baseline_timing_domain,
                                                runtime_evidence=runtime_evidence)
            elif session:
                result, job = run._build(*compile_args, **options)
                if job is not None:
                    session.update(side, index, name, "queued")
                    with primary.engine.hold(label=f"historical {name}"):
                        session.update(side, index, name, "simulating")
                        run.execute_job(primary.engine, selected_tools, job, timeout_s)
            elif candidate == repo and (require_dispatch or precheck or (witness and not runtime_evidence)):
                result, job = run._build(*compile_args, **options)
                if job is not None:
                    compiled = dest / "compile"
                    try:
                        if require_dispatch:
                            rows = _dispatch_rows(compiled, require_dispatch, minimum_groups.get(name, 1))
                        if require_dispatch or name in required_dispatch:
                            scope = primary.engine.bind(selected_tools, job)
                            if require_dispatch:
                                proof = _require_dispatch(result, compiled, rows, tools=selected_tools, spec=spec,
                                                          design=design, timeout=timeout_s, scope=scope, load_io=load_io,
                                                          choice=primary)
                            else:
                                from merlin.oot.grading.dispatch_trace import check_compute

                                check_compute(result, scope, selected_tools, target, design, timeout=timeout_s,
                                              choice=primary, transfers=transfer_probes_only)
                        else:
                            with primary.engine.hold(label=f"{primary.engine.name} {name}"):
                                run.execute_job(primary.engine, selected_tools, job, timeout_s)
                    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                        result.passed, result.detail = _refusal(exc), f"dispatch command evidence: {exc}"
            else:
                if candidate == repo and executions:
                    checks = {"kind": kind, "catalog": catalog_sha256, "case": name, "runtime": runtime_evidence,
                              "warmup": program.warmup, "reusable": require_reusable_plan}
                    options["reuse"] = primary, executions, checks
                result = run._one(*compile_args, **options)
            forbidden.fail_outcome(result, dest / "compile", policy, composition)
            if receipt is not None:
                result.profile["baseline_receipt"] = receipt
            if result.passed and name in required_dispatch and proof is None:
                if runtime_evidence:
                    phase.require_device_work(result)
                    if not result.passed:
                        result.detail += missing_forms(dest / "compile", composition.manifest)
                else:
                    placement = dest / "compile/input.placement.json"
                    if not placement.is_file() or not json.loads(placement.read_text())["dispatches"]:
                        result.passed, result.detail = False, "the panel requires a device dispatch"
            if result.passed and require_dispatch and candidate == repo:
                try:
                    compiled = dest / "compile"
                    if proof is None:
                        proof = _require_dispatch(result, compiled, rows, tools=selected_tools, spec=spec,
                                                  design=design, timeout=timeout_s, load_io=load_io)
                    else:
                        if not result.profile.get("report"):
                            raise ValueError("missing timing report for command trace")
                        timing = Path(result.profile["report"])
                        timing_scope = measurement.counter_scope(json.loads(timing.read_text()))
                        if timing_scope != proof.pop("scope"):
                            raise ValueError("timing and command trace used different counter windows")
                        proof["timing_sha256"] = sha256_file(timing)
                    measurement.write(compiled / "dispatch-commands.json", proof)
                    result.profile["dispatch_commands"] = proof
                except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    result.passed, result.detail = _refusal(exc), f"dispatch command evidence: {exc}"
            if result.passed and verify_command_schedule and candidate == repo:
                from merlin.oot.grading.dispatch_trace import check_matrix_commands
                from merlin.oot.repository import command_level
                from merlin.verification.command_replay import CommandMismatch

                try:
                    compiled = dest / "compile"
                    evidence = json.loads((compiled / command_level.RECEIPT).read_text())
                    path = pinned(compiled, {"path": evidence["commands"], "sha256": evidence["commands_sha256"]})
                    if (not path.is_relative_to(compiled) or evidence["schema"] != command_level.SCHEMA
                            or evidence["design_sha256"] != spec.sha256):
                        raise ValueError("commands receipt does not bind the selected stage and design")
                    proof = check_matrix_commands(result, path.read_text(), spec, selected_tools, design,
                                                  timeout=timeout_s)
                    proof["commands_sha256"] = evidence["commands_sha256"]
                    measurement.write(compiled / "executed-command-schedule.json", proof)
                    result.profile["executed_command_schedule"] = proof
                except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    result.passed, result.detail = _refusal(exc), f"command schedule evidence: {exc}"
                    if isinstance(exc, CommandMismatch):
                        result.profile["command_mismatch"] = exc.evidence
            if result.passed and prove and candidate == repo:
                from merlin.oot.grading import command_checks, rtlchecks

                try:
                    proof_source = _proof_source(program, dest / "compile")
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    elf = f"unverified input layout: {exc}"
                else:
                    elf = rtlchecks.linked(candidate, target, program, index, 0, dest, tools=selected_tools, env=env)
                with cpu_pool.slot(label=f"prove {name}"):
                    check = (command_checks.Check("program_result", "error", "not_run", elf) if isinstance(elf, str)
                             else command_checks.program_result_apart(proved_by, proof_source, elf, timeout_s))
                verdict = {"pass": "proved", "fail": "wrong", "not_run": "undecided"}[check.status]
                result.profile["program_result"] = {"status": verdict, "detail": check.message,
                                                    "reused": check.evidence.get("reused", False)}
                if verdict != "proved":  # a speed counts only for a program that is proved to compute what its source says
                    result.passed, result.detail = False, f"program_result: {verdict}: {check.message}"
            if result.passed and require_weight_reuse:
                from merlin.compiler.normalize import WeightLayout, bind_layouts
                from merlin.oot.grading.dispatch_measurement import (
                    count_weight_commands,
                    shared_weight_argument,
                )

                try:
                    compiled = dest / "compile"
                    interface = compiled / "input.interface.mlir"
                    params = run.signature(interface.read_text())
                    record = json.loads((compiled / "compile.json").read_text())
                    lowering = json.loads((compiled / "input.lowering.json").read_text())
                    if lowering.get("native_binding"):
                        raise ValueError("weight reuse requires a trace over the original argument ports")
                    layouts = [WeightLayout.from_record(row) for row in lowering["normalized"]["weight_layouts"]]
                    arguments, _ = load_io()
                    bound = bind_layouts(layouts, arguments)
                    weight = shared_weight_argument(program.text)
                    artifact, libraries = run._grading_artifact(compiled, record, len(params), selected_tools, candidate)
                    result.profile["command_trace"] = count_weight_commands(
                        selected_tools, artifact, dest, params, bound,
                        libraries=libraries, timeout=timeout_s, weight_arguments=(weight,),
                        design=selected_design)
                except NotMeasured as exc:
                    result.passed, result.detail = None, f"weight command evidence: {exc}"
                except (OSError, ValueError, RuntimeError) as exc:
                    result.profile["command_trace_error"] = str(exc)
            result.program = name
            if (candidate == repo and name in required_dispatch and (runtime_evidence or require_dispatch)
                    and (kind == "functional" or development_family or transfer_probes_only)
                    and not (baseline or qualified or paired or require_weight_reuse)):
                _publish_case(primary, index, result)
            if candidate == repo and kind in ("functional", "dense", "performance") and not qualify_baseline:
                _publish_timing(primary, index, result, protocol, counts.get(name))
            if candidate == repo and kind == "functional":
                if history and result.passed and not result.reused and measurement.genuine_cycles(result.seconds):
                    # Private, run-scoped scheduling hints are independent of execution reuse.
                    try:
                        measurement.write(history / sha256_text(name), {"seconds": result.seconds})
                    except OSError:
                        pass
                if not result.passed:
                    from merlin.oot.grading.diagnostics import publish_failure

                    publish_failure(index, dest, detail=result.detail or "")
            if session:
                session.finish(side, index, name, result)
            keep = keep_artifacts or witness or qualify_baseline or bool(session and result.cycles)
            result.pruned = phase.tidy(dest, result.passed, keep=keep)
            return result

        # Launch expensive shapes first without changing the published roster or grading order.
        report.results = run.ordered(one, range(len(cases)), run.jobs_for(len(cases), jobs),
                                     cost=costs.__getitem__ if costs else None)
        return report

    with measurement.claim(out) if paired else nullcontext():
        session = None
        if paired:
            session = measurement.open_measurement(out, {
                "protocol": measurement.WARM_PROTOCOL, "panel_sha256": catalog_sha256, "programs": descriptions,
                "baseline": (sha256_file(historical_reference) if historical_reference is not None
                             else measurement.compiler_identity(baseline)),
                "candidate": measurement.compiler_identity(repo),
                "spec": measurement.compiler_identity(design_path(target, design)),
                "engine": primary.engine_build, "run": primary.engine.option.run,
                "toolchains": [measurement.toolchain_identity(value) for value in (baseline_tools, tools)],
                "core": measurement.compiler_identity(Path(__file__).resolve().parents[2]),
            })
        candidate = measure(repo, out / "candidate", candidate_jail, tools, session=session)
        reference = (measure(baseline, out / "baseline", baseline_jail, baseline_tools,
                             cached=can_reuse, session=session) if baseline is not None else None)
        if historical_fixed is not None:
            reference = replace(candidate, build_error=None, results=[
                run.Outcome(name, program.family, program.shape, True, detail="historical pinned timing",
                            cycles=historical_fixed[name]["cycles"], sha256=historical_fixed[name]["elf_sha256"])
                for name, program, *_ in cases
            ])
        if fixed is not None:
            reference = replace(candidate, build_error=None, results=[
                run.Outcome(name, program.family, program.shape, True, cycles=fixed[name]["cycles"],
                            sha256=fixed[name]["elf_sha256"],
                            profile={"command_trace": {"weight_loads": fixed[name].get("weight_loads")}})
                for name, program, *_ in cases
            ])
        if qualify_baseline:
            if require_weight_reuse and any(
                type(row.profile.get("command_trace", {}).get("weight_loads")) is not int
                or row.profile["command_trace"]["weight_loads"] <= 0 for row in candidate.results
            ):
                raise ValueError("the shared projection baseline requires observed weight loads")
            publish_qualified_baseline(out / "baseline.json", catalog=catalog, family=family,
                                       engine=primary.engine_build, outcomes=candidate.results,
                                       compiler_sha256=measurement.compiler_identity(repo), protocol=protocol)
        if paired:
            from merlin.oot.grading.historical_cases import coverage

            replay = coverage(candidate, reference, catalog_sha256)
            if historical_fixed is not None:
                replay["historical_reference"] = historical_record.get("name")
                replay["historical_reference_sha256"] = sha256_file(historical_reference)
                for row in replay["cases"]:
                    row["historical_firesim_cycles"] = historical_fixed[row["case"]].get("firesim_cycles")
            replay["measurement"] = measurement.INDEX
            replay["measurement_sha256"] = session.fingerprint
            measurement.write(out / "historical-coverage.json", replay)
            verdict = run.verdict(candidate, reference, gate=True)
            verdict["metrics"]["invocation_protocol"] = measurement.WARM_PROTOCOL
            verdict["metrics"]["workload_sha256"] = workload
            if min_case_speedup is not None:
                _case_floor(verdict, [name for name, *_ in cases], min_case_speedup)
            verdict["metrics"]["paired_count"] = replay["paired"]
            verdict["metrics"]["paired_only_speedup"] = replay["paired_speedup"]
            verdict["metrics"][measurement.PENDING_METRIC] = any(
                measurement.retryable(row) for report in (reference, candidate) for row in report.results
            )
            if replay["paired"] != replay["selected"]:
                verdict["passed"] = False
                verdict["metrics"]["speedup"] = None
                verdict["checks"].append({"name": "paired-coverage", "passed": False,
                                          "detail": f"{replay['paired']}/{replay['selected']} historical cases timed in both arms"})
            verdict["historical_coverage"] = str(out / "historical-coverage.json")
            verdict["artifacts"].extend({"path": str(out / leaf)} for leaf in ("historical-coverage.json", measurement.INDEX))
            measurement.write(out / "verdict.json", verdict)
            return verdict
    paired_timing = runtime_evidence and reuse_baseline
    verdict = run.verdict(candidate, reference, gate=performance or paired_timing,
                          require_full_timing=(performance or qualified or paired_timing) and not baseline_timing_domain)
    verdict["metrics"]["invocation_protocol"] = protocol
    verdict["metrics"]["workload_sha256"] = workload
    if counts:
        verdict["metrics"]["application_occurrences_by_program"] = counts
    if require_weight_reuse and witness:
        row, = candidate.results
        loads = row.profile.get("command_trace", {}).get("weight_loads")
        if row.passed and (type(loads) is not int or loads <= 0):
            verdict["passed"] = False
            error = row.profile.get("command_trace_error") or "no loads from the shared weight buffer were observed"
            verdict["checks"].append({"name": "weight-command-evidence", "passed": False, "detail": error})
    if fixed is not None:
        verdict["metrics"]["qualified_baseline_sha256"] = sha256_file(baseline_receipt)
    excluded = []
    if baseline_timing_domain:
        excluded, missing = _baseline_domain(reference.results)
        scores = verdict["metrics"]["speedup_by_program"]
        evidence = bool(scores) and not missing
        verdict["checks"].append({"name": "baseline-timing-domain", "passed": evidence,
                                  "detail": f"{len(scores)} paired cases. Outside baseline timing coverage: "
                                  + (", ".join(excluded) or "none")
                                  + (f". Missing baseline measurements: {', '.join(missing)}" if missing else "")})
        verdict["passed"] = verdict["passed"] and evidence
        verdict["metrics"]["outside_baseline_timing_domain"] = excluded
    if require_weight_reuse and reference is not None:
        before = {row.program: row.profile.get("command_trace", {}).get("weight_loads") for row in reference.results}
        after = {row.program: row.profile.get("command_trace", {}).get("weight_loads") for row in candidate.results}
        reductions = {name: {"baseline": base, "candidate": after.get(name)} for name, base in before.items()}
        evidence = bool(reductions) and all(type(row["baseline"]) is int and type(row["candidate"]) is int
                                           and 0 < row["candidate"] <= row["baseline"] for row in reductions.values())
        improved = evidence and any(row["candidate"] < row["baseline"] for row in reductions.values())
        verdict["metrics"]["weight_loads_by_program"] = reductions
        if evidence:
            scores = verdict["metrics"]["speedup_by_program"]
            for name, row in reductions.items():
                if name in scores and row["candidate"] == row["baseline"]:
                    scores[name] = min(1.0, scores[name])
            verdict["metrics"]["speedup"] = run.geomean(scores.values())
        verdict["checks"].append({"name": "weight-residency", "passed": evidence,
                                  "detail": ("Traced weight loads decreased." if improved else
                                             "Weight loads held steady. No reuse speedup credited." if evidence else
                                             "Weight-load counts increased or command evidence is missing.")})
        verdict["passed"] = verdict["passed"] and evidence
    if min_case_speedup is not None:
        _case_floor(verdict, [name for name, *_ in cases], min_case_speedup)
    if strict_timing and not performance:
        timed = {row.program for row in candidate.results if row.passed and _positive_cycles(row)}
        if untimed := sorted({name for name, *_ in cases} - timed):
            verdict["passed"] = False
            verdict["checks"].append({"name": "cycle-approx", "passed": False,
                                      "detail": f"No valid estimated cycles for {', '.join(untimed)}."})
    if reference is not None:
        # A candidate cannot improve its score by dropping a case timed by the baseline.
        metrics = verdict["metrics"]
        paired = metrics["speedup_by_program"]
        lost = [r.program for r in reference.results if r.passed and r.cycles and r.program not in paired]
        metrics.update(paired_count=len(paired), lost_timing=lost)
        if lost or not verdict["passed"] or (reuse_baseline and len(paired) != len(cases) - len(excluded)):
            metrics["speedup"] = None
        if reuse_baseline:
            metrics["baseline_receipts"] = {
                row.program: {"source": "reused" if row.reused else "fresh",
                              "sha256": row.profile.get("baseline_receipt")}
                for row in reference.results
            }
        if len(cases) == 1 and metrics["speedup"] is not None:
            name = cases[0][0]
            baseline_cycles = metrics["baseline_cycles_by_program"][name]
            metrics["cycle_reduction"] = (baseline_cycles - metrics["cycles_by_program"][name]) / baseline_cycles
    if transfer_probes_only:
        verdict["metrics"]["transfer_design_sha256"] = probe_spec.sha256
        verdict["metrics"]["panel_design_sha256"] = record["design_sha256"]
    verdict["panel_sha256"] = catalog_sha256
    if qualified or witness or development_family or transfer_probes_only:
        measurement.write(out / "verdict.json", verdict)
    return verdict
