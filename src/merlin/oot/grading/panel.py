"""Execute a pinned panel from prepared IR and independent captured outputs."""

import json
import math
import os
import subprocess
from contextlib import nullcontext
from dataclasses import replace
from fcntl import LOCK_EX, flock
from functools import partial
from pathlib import Path

from merlin.api import load_bundle, prepare
from merlin.common import cache, paths
from merlin.common.digest import canonical_sha256, is_sha256, sha256_file
from merlin.contracts import load_design
from merlin.oot.grading import forbidden, measurement, phase, run
from merlin.oot.grading.input import design_path
from merlin.oot.grading.probe import Program, _jail, _run
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.manifest import ManifestError, refusal
from merlin.testgen.workload.study_timing import SCHEMA as STUDY_TIMING_SCHEMA
from merlin.verification.numerical import load_program, read_npz

PANEL_ENV = {"functional": "MERLIN_FUNCTIONAL_PANEL", "dense": "MERLIN_PERFORMANCE_PANEL",
             "paper": "MERLIN_PAPER_FIXTURES", "performance": "MERLIN_STUDY_TIMING_PANEL"}
DENSE_ENV = "MERLIN_DENSE_PANEL_BUNDLE"
CAPTURES_ENV = "MERLIN_PAPER_CAPTURES"
RECEIPTS_ENV = "MERLIN_BASELINE_RECEIPTS"
QUALIFIED_BASELINE = "merlin.oot.performance_baseline.v1"


def qualified_baseline(path, *, panel_sha256, family, engine):
    """Read a fixed oracle-side baseline, bound to the roster, engine, and warm-call protocol."""
    record = json.loads(path.read_text())
    identity = (record.get("schema"), record.get("panel_sha256"), record.get("family"),
                record.get("engine"), record.get("protocol"))
    if identity != (QUALIFIED_BASELINE, panel_sha256, family, engine, measurement.WARM_PROTOCOL):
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


def publish_qualified_baseline(path, *, catalog, family, engine, outcomes, compiler_sha256=None):
    """Publish a full reference family from exact numerical and complete timing receipts."""
    panel = json.loads(catalog.read_text())
    roster = panel["selected_cases"] if family == "dense" else panel["families"][family]
    publish_baseline(path, roster_sha256=sha256_file(catalog), family=family, roster=roster,
                     engine=engine, outcomes=outcomes, compiler_sha256=compiler_sha256)


def publish_baseline(path, *, roster_sha256, family, roster, engine, outcomes, compiler_sha256=None):
    """Publish a comparator for a complete roster measured after a warm call."""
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
                             "family": family, "engine": engine, "protocol": measurement.WARM_PROTOCOL,
                             "compiler_sha256": compiler_sha256, "cases": cases})


def check_qualified_baseline(panel, family, path, *, design=None, target=None):
    """Verify that a study can obtain a score for every case in a required timing family."""
    catalog = panel if family == "dense" else panel / "panel.json"
    record = json.loads(catalog.read_text())
    engine = run.select(target or record["target"], fidelity="cycle-approx", tools=run.Tools.find(), design=design)
    return _checked_baseline(path, catalog, record, family, engine.engine_build)


def _checked_baseline(path, catalog, record, family, engine):
    if family == "dense":
        roster = record.get("selected_cases") if record.get("schema") == "merlin.measured_performance_gate.v1" else None
    else:
        roster = record.get("families", {}).get(family) if record.get("schema") == STUDY_TIMING_SCHEMA else None
    if not roster:
        raise ValueError(f"the timing panel does not declare {family!r}")
    cases = qualified_baseline(path, panel_sha256=sha256_file(catalog), family=family, engine=engine)
    if set(cases) != set(roster):
        raise ValueError("qualified baseline must cover every case in the timing family")
    return cases


def required_inputs(argv, cwd):
    """Resolve the catalog and any accompanying files declared in a grade-panel tier."""
    kind = argv[argv.index("--kind") + 1]
    variable = argv[argv.index("--panel-env") + 1] if "--panel-env" in argv else PANEL_ENV[kind]
    catalog = argv[argv.index("--panel") + 1] if "--panel" in argv else paths.env(variable)
    catalog_file = {"paper": "cases.json", "performance": "panel.json"}.get(kind)
    entries = [(variable, catalog, catalog_file)]
    if kind == "dense":
        entries.append((DENSE_ENV, paths.env(DENSE_ENV), "bundle.json"))
    if kind == "performance" and catalog:
        entries.append((f"{variable} bundle", catalog, "bundle/bundle.json"))
    if "--qualified-baseline-env" in argv:
        key = argv[argv.index("--qualified-baseline-env") + 1]
        entries.append((key, paths.env(key), None))
    if kind == "paper":
        captures = argv[argv.index("--captures") + 1] if "--captures" in argv else paths.env(CAPTURES_ENV)
        entries.append((CAPTURES_ENV, captures, "summary.json"))
        if "--paper-reference-env" in argv:
            key = argv[argv.index("--paper-reference-env") + 1]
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


def _dispatch_rows(compiled, requirement, expected_groups):
    path = compiled / "dispatch-lowering.json"
    rows = json.loads(path.read_text()) if path.is_file() else []
    predicates = {
        "direct_convolution": lambda row: row["schedule"] == "direct_convolution",
        "scaled": lambda row: row["scaled"],
        "shared_scaled": lambda row: row["scaled"] and row["retained"],
    }
    if sum(map(predicates[requirement], rows)) < expected_groups:
        raise ValueError(f"the panel requires {expected_groups} checked {requirement} lowerings")
    return rows


def _require_dispatch(outcome, compiled, rows, *, tools, spec, design, timeout, scope=None, load_io=None):
    from merlin.compiler.frontend import ir
    from merlin.compiler.schedule import program as program_schedule
    from merlin.oot.grading import dispatch_commands, dispatch_trace, rtlchecks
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
    protocol = rtlchecks.protocol_for(spec.name, design)
    if scope is None:
        calls = dispatch_trace.capture(outcome, rows, tools, spec.name, design, timeout=timeout,
                                       expected=expected, ordered=True)
    else:
        calls = dispatch_trace.replay(outcome, scope, rows, tools, spec.name, design, timeout=timeout,
                                      expected=expected, ordered=True)
    observed = []
    by_symbol = {row["symbol"]: row for row in rows}
    for occurrence, (symbol, arguments, events) in enumerate(calls):
        row = by_symbol[symbol]
        try:
            summary = dispatch_commands.verify(spec, protocol, row, contracts[row["index"]], arguments, events)
        except ValueError as exc:
            raise ValueError(f"{symbol}: {exc}") from exc
        observed.append({"index": row["index"], "symbol": symbol, "occurrence": occurrence, **summary})
    evidence = {"schema": "merlin.oot.dispatch_commands.v1", "elf_sha256": outcome.sha256,
                "interface_sha256": sha256_file(interface),
                "lowering_sha256": sha256_file(compiled / "dispatch-lowering.json"),
                "calls": observed}
    if schedule is not None:
        evidence["program_schedule_sha256"] = schedule["sha256"]
        evidence["observed_steps"] = [dispatches[row["index"]].get("path", dispatches[row["index"]]["operation"])
                                      for row in observed]
        if expected is not None:
            evidence["expected_symbols"] = expected
    if scope is None:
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


def load_cases(panel, kind, *, dense=None, names=None, family=None):
    """Yield checked programs and a per-job reader for their captured inputs and outputs."""
    record = json.loads(panel.read_text())
    bundles, prepared = {}, {}

    def capture(manifest, name, *, exact_float=False):
        if manifest not in bundles:
            bundles[manifest] = load_bundle(manifest.parent)
            prepared[manifest] = {item.name: item for item in prepare(bundles[manifest])}
        bundle, item = bundles[manifest], prepared[manifest][name]
        program = Program("forward", phase._forward(item), {}, kind, bundle=bundle, captured=item,
                          exact_float=exact_float)
        return program, partial(_bundle_io, bundle.path, name)

    if kind == "dense":
        manifest = dense.resolve(strict=True) / "bundle.json"
        package = json.loads((manifest.parent.parent / "package.json").read_text())
        if record["schema"] != "merlin.measured_performance_gate.v1" or sha256_file(manifest) != package["bundle_sha256"]:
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

    if record["schema"] != "merlin.functional_gate.v1" or record["uncovered"] or not record["replay"]["ok"]:
        raise ValueError("expected a passing functional gate with complete modeled coverage")
    for name in record["selected"]:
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


def _positive_cycles(outcome):
    return outcome.passed and measurement.genuine_cycles(outcome.cycles)


def _execute_baseline(job, choice, tools, timeout_s, directory, identity, *, cache_timing_domain=False):
    """Pin execution by the linked harness (including its inputs and goldens) and engine."""
    outcome = job.outcome
    fingerprint = canonical_sha256({**identity, "elf_sha256": outcome.sha256})
    receipt = directory / f"{fingerprint}.json"
    with receipt.with_suffix(".lock").open("a") as lease:
        flock(lease, LOCK_EX)
        try:
            record = json.loads(receipt.read_text())
            cycles = record["cycles"]
            if record["sha256"] == fingerprint and measurement.genuine_cycles(cycles):
                outcome.passed, outcome.cycles, outcome.reused = True, cycles, True
                outcome.detail = f"{cycles} cycles (reused identical baseline ELF)"
                return fingerprint
            if (cache_timing_domain and record["sha256"] == fingerprint and cycles is None
                    and record.get("unresolved")):
                outcome.passed, outcome.reused = True, True
                outcome.profile["unresolved"] = record["unresolved"]
                outcome.detail = "Correct; the pinned timing model could not time this baseline ELF."
                return fingerprint
        except (OSError, KeyError, TypeError, ValueError):
            pass
        with choice.engine.hold(label=f"baseline {outcome.program}"):
            choice.engine.execute(tools, [job], timeout_s)
        if _positive_cycles(outcome):
            cache.write_artifact(receipt, json.dumps({"sha256": fingerprint, "cycles": outcome.cycles}).encode())
        elif cache_timing_domain and outcome.passed and outcome.profile.get("unresolved"):
            cache.write_artifact(receipt, json.dumps({"sha256": fingerprint, "cycles": None,
                                                     "unresolved": outcome.profile["unresolved"]}).encode())
    return fingerprint


def grade(repo, panel, kind, out, *, dense=None, captures=None, main_only=False, baseline=None, names=None,
          fidelity, timeout_s, jobs, design=None, reuse_baseline=False, paired=False, strict_timing=False, family=None,
          require_reusable_plan=False, require_weight_reuse=False, baseline_timing_domain=False,
          baseline_receipt=None, qualify_baseline=False, require_dispatch=None, min_case_speedup=None,
          witness=False, paper_reference=None, runtime_evidence=False, precheck=False):
    """Compile all cases through the candidate's shared plan and native backend."""
    panel = panel.resolve(strict=True)
    out = out.resolve()
    if dense is not None:
        dense = dense.resolve(strict=True)
    if captures is not None:
        captures = captures.resolve(strict=True)
    catalog_file = {"paper": "cases.json", "performance": "panel.json"}.get(kind)
    catalog = panel / catalog_file if catalog_file else panel
    record = json.loads(catalog.read_text())
    try:
        chain = resolve(repo)
    except ManifestError as exc:
        return refusal(exc)
    target = chain.manifest.target
    expected_target = "gemmini" if kind == "paper" else record["target"]
    if expected_target != target:
        raise ValueError(f"panel target {expected_target} differs from compiler target {target}")
    tools = run.Tools.find(repo=repo)
    primary = run.select(target, fidelity=fidelity, tools=tools, design=design)
    if runtime_evidence and (primary.engine.driver != "annotated-spike" or not primary.engine_build.get("pinned")):
        raise ValueError("runtime evidence requires pinned Annotated Spike")
    if precheck and primary.engine.driver != "annotated-spike":
        raise ValueError("pre-timing checks require Annotated Spike's counter window")
    performance = kind == "performance"
    if witness and (not performance or not record.get("development") or not names or len(names) != 1
                    or baseline is not None or baseline_receipt is not None or qualify_baseline):
        raise ValueError("a development replay requires one public timing witness and no baseline")
    qualified = baseline_receipt is not None or qualify_baseline
    family = "dense" if kind == "dense" and qualified else family
    if min_case_speedup is not None and (
        not math.isfinite(min_case_speedup) or min_case_speedup <= 0
        or (baseline is None and baseline_receipt is None) or baseline_timing_domain
    ):
        raise ValueError("a per-case speedup floor requires a positive finite value and complete paired timing")
    if require_dispatch and (fidelity != "cycle-approx" or chain.manifest.host_compilation != "merlin"):
        raise ValueError("required dispatches need shared host compilation and cycle-approx command evidence")
    spec = load_design(design_path(target, design)) if require_dispatch else None
    minimum_groups = record.get("minimum_groups", {}) if performance else {}
    if (not isinstance(minimum_groups, dict) or any(type(count) is not int or count < 1
                                                   for count in minimum_groups.values())):
        raise ValueError("minimum_groups must give a positive dispatch count for each named case")
    if qualify_baseline and (kind not in ("dense", "performance") or names or baseline is not None or baseline_receipt is not None):
        raise ValueError("baseline qualification measures one complete performance family")
    if performance and ((baseline is None and baseline_receipt is None and not qualify_baseline and not witness)
                        or not family):
        raise ValueError("performance grading requires a family and a baseline")
    if baseline_receipt is not None and (
        kind not in ("dense", "performance") or baseline is not None or reuse_baseline or baseline_timing_domain
    ):
        raise ValueError("a qualified baseline is a standalone fully timed performance reference")
    if require_weight_reuse and (not performance or family != "shared-projection" or target != "gemmini"
                                 or baseline is None and baseline_receipt is None and not (qualify_baseline or witness)):
        raise ValueError("weight-reuse evidence requires a paired Gemmini shared-projection panel or a public witness")
    if baseline_timing_domain and not performance:
        raise ValueError("baseline timing domain requires a paired performance family")
    if performance and primary.engine.driver != "annotated-spike":
        raise ValueError("performance grading requires Annotated Spike")
    if performance and record["design_sha256"] != load_design(design_path(target, design)).sha256:
        raise ValueError("performance panel was generated for a different design spec")
    strict_timing = strict_timing or performance or qualified
    if strict_timing and (fidelity != "cycle-approx" or not primary.engine_build.get("pinned")):
        raise ValueError("strict timing requires a pinned cycle-approx engine")
    if paper_reference is not None and (not paired or baseline is not None or baseline_receipt is not None):
        raise ValueError("a saved paper reference requires paired paper replay and no baseline compiler")
    if paired and (kind != "paper" or (baseline is None and paper_reference is None) or fidelity != "cycle-approx"
                   or primary.engine.driver != "annotated-spike" or not primary.engine_build.get("pinned")):
        raise ValueError("paired paper replay requires a baseline and pinned Annotated Spike")
    fallback = (run.select(target, fidelity="functional", tools=tools, design=design)
                if fidelity == "cycle-approx" and not paired and not strict_timing else None)
    policy = forbidden.load(target, design)
    move_instructions = ()
    if require_weight_reuse:
        selected_design = load_design(design_path(target, design))
        move_instructions = tuple(row for row in selected_design.isa["instructions"]
                                  if any(form["name"] == "move_in" for form in row["payloads"]))
        if not move_instructions:
            raise ValueError("the weight-reuse gate requires the ISA's host-to-local load encodings")
    # Only the per-case input IR is copied into the compiler's scratch directory.
    private = [panel if catalog_file else panel.parent, out]
    if dense is not None:
        private.append(dense)
    if kind == "functional":
        for name in record["selected"]:
            artifacts = record["full_cases"][name]["artifacts"]
            if "bundle" in artifacts:
                private.append((panel.parent / artifacts["bundle"]["path"]).resolve().parent)
            else:
                private.extend((panel.parent / item["path"]).resolve().parent for item in artifacts.values())
    if kind == "paper":
        from merlin.oot.grading.paper import cases as paper_cases

        private.append(captures)
        cases = list(paper_cases(panel, captures, names=names, main_only=main_only))
    else:
        cases = list(load_cases(catalog, kind, dense=dense, names=names, family=family))
    if not cases or (names and set(names) != {row[0] for row in cases}):
        raise ValueError("no cases found or requested case is outside the fixed panel")
    catalog_sha256 = sha256_file(catalog)
    fixed = None
    paper_record = None
    paper_fixed = None
    if paper_reference is not None:
        from merlin.oot.grading.paper import timed_reference

        paper_reference = paper_reference.resolve(strict=True)
        paper_record = timed_reference(paper_reference, catalog, primary.engine_build)
        paper_fixed = paper_record["cases"]
        private.append(paper_reference)
    if baseline_receipt is not None:
        baseline_receipt = baseline_receipt.resolve(strict=True)
        fixed = _checked_baseline(baseline_receipt, catalog, record, family, primary.engine_build)
        if require_weight_reuse and any(type(row.get("weight_loads")) is not int or row["weight_loads"] <= 0
                                        for row in fixed.values()):
            raise ValueError("the shared projection baseline requires observed weight loads")
        private.append(baseline_receipt)
    if paired or performance or qualified:
        cases = [(name, replace(program, warmup=True), load_io) for name, program, load_io in cases]
    if reuse_baseline and (kind not in {"dense", "performance"} or fidelity != "cycle-approx" or baseline is None):
        raise ValueError("--reuse-baseline needs a timed development panel and a baseline")
    receipts = None
    if reuse_baseline:
        receipts = Path(os.getenv(RECEIPTS_ENV) or out.parent / "baseline-receipts").resolve()
        receipts.mkdir(parents=True, exist_ok=True)
        private.append(receipts)
    can_reuse = (receipts is not None and primary.engine.driver == "annotated-spike"
                 and primary.engine_build.get("pinned") and primary.engine.batch == 1
                 and "1" not in (os.getenv("MERLIN_FINAL"), os.getenv(run.FRESH_ENV)))
    private = set(private)
    jail = _jail(tuple(sorted(path for path in private if not private.intersection(path.parents))))
    descriptions = [program.describe() | {"name": name} for name, program, *_ in cases]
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
            report.build_error = _run(composition.manifest.build, candidate, {}, timeout_s * 4,
                                      compile_jail, selected_tools.compile_env()) or None
            if report.build_error:
                if session:
                    for index, (name, *_) in enumerate(cases):
                        if session.completed(side, index, name) is None:
                            session.update(side, index, name, "failed")
                return report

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
                    identity = {"schema": "merlin.dense_baseline.v1", "panel": catalog_sha256, "case": name,
                                "engine": primary.engine_build, "run": primary.engine.option.run}
                    receipt = _execute_baseline(job, primary, selected_tools, timeout_s, receipts, identity,
                                                cache_timing_domain=baseline_timing_domain)
            elif session:
                result, job = run._build(*compile_args, **options)
                if job is not None:
                    session.update(side, index, name, "queued")
                    with primary.engine.hold(label=f"paper {name}"):
                        session.update(side, index, name, "simulating")
                        primary.engine.execute(selected_tools, [job], timeout_s)
            elif candidate == repo and (require_dispatch or witness or precheck):
                result, job = run._build(*compile_args, **options)
                if job is not None:
                    compiled = dest / "compile"
                    try:
                        if require_dispatch:
                            rows = _dispatch_rows(compiled, require_dispatch, minimum_groups.get(name, 1))
                            if witness:
                                scope = primary.engine.bind(selected_tools, job)
                                proof = _require_dispatch(result, compiled, rows, tools=selected_tools, spec=spec,
                                                          design=design, timeout=timeout_s, scope=scope, load_io=load_io)
                                measurement.write(compiled / "dispatch-functional.json", proof)
                        elif (precheck or witness) and name in required_dispatch:
                            from merlin.oot.grading.dispatch_trace import check_compute

                            scope = primary.engine.bind(selected_tools, job)
                            check_compute(result, scope, selected_tools, target, design, timeout=timeout_s)
                    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                        result.passed, result.detail = False, f"before timing: {exc}"
                    else:
                        with primary.engine.hold(label=f"{primary.engine.name} {name}"):
                            primary.engine.execute(selected_tools, [job], timeout_s)
            else:
                result = run._one(*compile_args, **options)
            if fallback and not paired and not result.passed and result.cycles is None and any(s in result.detail for s in run.NO_RESULT):
                if result.elf:
                    with fallback.engine.hold(label=f"functional panel {name}"):
                        fallback.engine.execute(selected_tools, [run.Job(Path(result.elf), dest, target, result, None)],
                                                timeout_s)
                    result.profile["fallback"] = fallback.engine.name
                    result.cycles = None
            forbidden.fail_outcome(result, dest / "compile", policy, composition)
            if receipt is not None:
                result.profile["baseline_receipt"] = receipt
            if result.passed and name in required_dispatch:
                if runtime_evidence:
                    phase.require_device_work(result)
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
                        timing = Path(result.profile["report"])
                        timing_scope = measurement.counter_scope(json.loads(timing.read_text()))
                        if timing_scope != proof.pop("scope"):
                            raise ValueError("timing and functional replay used different counter windows")
                        proof["timing_sha256"] = sha256_file(timing)
                    measurement.write(compiled / "dispatch-commands.json", proof)
                    result.profile["dispatch_commands"] = proof
                except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    result.passed, result.detail = False, f"dispatch command evidence: {exc}"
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
                    layouts = [WeightLayout.from_record(row) for row in lowering["normalized"]["weight_layouts"]]
                    arguments, _ = load_io()
                    bound = bind_layouts(layouts, arguments)
                    weight = shared_weight_argument(program.text)
                    artifact, libraries = run._grading_artifact(compiled, record, len(params), selected_tools, candidate)
                    result.profile["command_trace"] = count_weight_commands(
                        selected_tools, artifact, dest, params, bound,
                        None, libraries=libraries, timeout=timeout_s, weight_arguments=(weight,),
                        load_instructions=move_instructions)
                except (OSError, ValueError, RuntimeError) as exc:
                    result.profile["command_trace_error"] = str(exc)
            result.program = name
            if session:
                session.finish(side, index, name, result)
            result.pruned = phase.tidy(dest, result.passed, keep=witness or qualify_baseline or bool(session and result.cycles))
            return result

        report.results = run.ordered(one, range(len(cases)), run.jobs_for(len(cases), jobs))
        return report

    with measurement.claim(out) if paired else nullcontext():
        session = None
        if paired:
            session = measurement.open_measurement(out, {
                "protocol": measurement.WARM_PROTOCOL, "panel_sha256": catalog_sha256, "programs": descriptions,
                "baseline": (sha256_file(paper_reference) if paper_reference is not None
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
        if paper_fixed is not None:
            reference = replace(candidate, build_error=None, results=[
                run.Outcome(name, program.family, program.shape, True, detail="historical pinned timing",
                            cycles=paper_fixed[name]["cycles"], sha256=paper_fixed[name]["elf_sha256"])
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
                                       compiler_sha256=measurement.compiler_identity(repo))
        if paired:
            from merlin.oot.grading.paper import coverage

            replay = coverage(candidate, reference, catalog_sha256)
            if paper_fixed is not None:
                replay["paper_reference"] = paper_record.get("name")
                replay["paper_reference_sha256"] = sha256_file(paper_reference)
                for row in replay["cases"]:
                    row["paper_firesim_cycles"] = paper_fixed[row["case"]].get("firesim_cycles")
            replay["measurement"] = measurement.INDEX
            replay["measurement_sha256"] = session.fingerprint
            measurement.write(out / "paper-coverage.json", replay)
            verdict = run.verdict(candidate, reference, gate=True)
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
                                          "detail": f"{replay['paired']}/{replay['selected']} paper cases timed in both arms"})
            verdict["paper_coverage"] = str(out / "paper-coverage.json")
            verdict["artifacts"].extend({"path": str(out / leaf)} for leaf in ("paper-coverage.json", measurement.INDEX))
            measurement.write(out / "verdict.json", verdict)
            return verdict
    verdict = run.verdict(candidate, reference, gate=performance,
                          require_full_timing=(performance or qualified) and not baseline_timing_domain)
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
    verdict["panel_sha256"] = catalog_sha256
    if qualified or witness:
        measurement.write(out / "verdict.json", verdict)
    return verdict
