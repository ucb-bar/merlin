"""Grade prepared captures against their explicitly selected timed RV64 profiles."""

import json
from dataclasses import asdict
from pathlib import Path

from merlin.api import load_bundle
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.interface import verify
from merlin.contracts import load_design
from merlin.oot.engines import select
from merlin.oot.grading import forbidden, image_panel, run
from merlin.oot.grading.image_panel import RV64_PANEL, load_panel, write_panel
from merlin.oot.grading.probe import Program
from merlin.oot.repository.composition import resolve
from merlin.oot.repository.forms import forms_of
from merlin.verification.numerical import load_program


def required_inputs(argv, cwd):
    return image_panel.required_inputs(argv, cwd, defaults={"panel": "MERLIN_RV64_PANEL", "sims": "MERLIN_RV64_SIMS"},
                                       subpaths={"sims": "cycle-approx.json"})


def create_panel(design, cases, out):
    rows = [(name, interface, bundle, program, {"engine": engine})
            for name, interface, bundle, program, engine in cases]
    write_panel(RV64_PANEL, design, rows, out)


def _engines(target, record, sims, tools=None):
    engines = {}
    for row in record["cases"].values():
        engine = row["engine"]
        if engine in engines:
            continue
        choice = select(target, engine=engine, tools=tools, sims=sims)
        if choice.engine.fidelity != "cycle-approx" or not choice.engine_build.get("pinned"):
            raise ValueError(f"{engine}: the study requires pinned approximate timing")
        engines[engine] = choice
    return engines


def check_study_panels(environment):
    development, qualification = (Path(environment[name]) for name in ("MERLIN_RV64_PANEL",
                                                                       "MERLIN_RV64_QUALIFICATION_PANEL"))
    image_panel.check_split(development, qualification, schema=RV64_PANEL)
    with (Path(environment["MERLIN_RV64_SIMS"]) / "cycle-approx.json").open() as stream:
        target = json.load(stream)["target"]
    for path, variable in ((development, "MERLIN_RV64_BASELINE"), (qualification, "MERLIN_RV64_QUALIFICATION_BASELINE")):
        record, cases = load_panel(path, schema=RV64_PANEL)
        choices = _engines(target, record, Path(environment["MERLIN_RV64_SIMS"]))
        metrics = {"engine_build": {name: choice.engine_build for name, choice in choices.items()},
                   "cycles_by_program": dict.fromkeys(cases)}
        if baseline := environment.get(variable):
            _paired_speedup(baseline, {"metrics": metrics, "panel_sha256": sha256_file(path), "passed": False})


def grade(repo, panel, sims, out, *, design, baseline=None, timeout=300):
    panel, out = Path(panel).resolve(strict=True), Path(out).resolve()
    design_path = Path(design).resolve(strict=True)
    design = load_design(design_path)
    record, cases = load_panel(panel, schema=RV64_PANEL)
    chain = resolve(repo)
    target = chain.manifest.target
    if target != design.name or design.sha256 != record["design_sha256"]:
        raise ValueError("RV64 panel, compiler and spec identify different targets")
    tools = run.Tools.find(repo=repo)
    engines = _engines(target, record, sims, tools)
    private = (panel, out, *(path for interface, bundle, _ in cases.values() for path in (interface, bundle)),
               *((Path(baseline).parent,) if baseline else ()))
    policy = forbidden.load(target, design_path)
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for index, (name, (interface, bundle, program)) in enumerate(cases.items()):
        capture = load_bundle(bundle)
        phase = capture.program(program)
        data = load_program(bundle, program, io_only=True)
        text = interface.read_text()
        module = ir.parse(text)
        if chain.manifest.outlined_dispatches:
            from merlin.compiler.placement import outlined

            text = ir.print_generic(outlined.adapt_tile_panel(module, design))
        else:
            module.verify()
            verify(module, [design])
        if not forms_of(text):
            raise ValueError(f"{name}: RV64 panel requires a placed device program")
        case = Program(phase.name, text, {}, design=design_path, bundle=capture,
                       interface=True, exact_float=True)
        choice = engines[record["cases"][name]["engine"]]
        dest = out / name
        result = run._one(repo, chain.manifest.compile, chain, case, index, 0, dest,
                          tools=tools, engine=choice.engine, target=target, timeout_s=timeout,
                          jail=None, env=tools.compile_env(), isa=None, inputs=data.arguments,
                          goldens=data.goldens, private=private)
        forbidden.fail_outcome(result, dest / "compile", policy, chain)
        if result.passed:
            if not result.cycles or result.cycles <= 0:
                result.passed, result.detail = False, "the pinned engine returned no positive timing"
            elif getattr(choice.engine, "hardware_profiles", None) and not _executed_device(result.profile):
                result.passed, result.detail = False, "the timed program issued no accelerator commands"
        results[name] = asdict(result) | {"engine": choice.engine.name, "engine_build": choice.engine_build}
    checks = [{"name": name, "passed": row["passed"], "detail": row["detail"]} for name, row in results.items()]
    found = run.tally(checks)
    count = found["counts"]["passed"]
    verdict = {"passed": count == len(checks), **found,
               "summary": f"{count}/{len(checks)} RV64 cases exact and timed{run.unmeasured(checks)}",
               "checks": checks, "cases": results, "panel_sha256": sha256_file(panel),
               "metrics": {"cycles_by_program": {name: row["cycles"] if row["passed"] else None
                                                 for name, row in results.items()},
                           "engine_build": {name: choice.engine_build for name, choice in engines.items()}}}
    if baseline is not None:
        verdict["metrics"]["speedup"] = _paired_speedup(baseline, verdict)
    write_pretty_json(out / "verification.json", verdict)
    return verdict


def _paired_speedup(baseline, verdict):
    reference = json.loads(Path(baseline).read_text())
    current, previous = verdict["metrics"], reference["metrics"]
    if (reference.get("passed") is not True or reference["panel_sha256"] != verdict["panel_sha256"]
            or previous["engine_build"] != current["engine_build"]
            or previous["cycles_by_program"].keys() != current["cycles_by_program"].keys()
            or any(type(value) is not int or value <= 0 for value in previous["cycles_by_program"].values())):
        raise ValueError("RV64 baseline requires exact positive timings on the same panel and engine builds")
    if verdict["passed"]:
        return run.geomean(previous["cycles_by_program"][name] / cycles
                           for name, cycles in current["cycles_by_program"].items())
    return None


def _executed_device(profile):
    # The extension emits the exact count before its loop and fence counters.
    for line in profile.get("report", "").splitlines():
        _, separator, report = line.partition("]: ")
        count, unit, _ = report.partition(" commands,")
        if separator and unit and count.isdecimal():
            return int(count) > 0
    return False
