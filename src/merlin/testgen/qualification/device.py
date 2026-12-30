"""Execute generated interfaces or bound captures on a pinned simulator."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from merlin.common import paths
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.compiler.frontend import open_bundle
from merlin.compiler.interface.tiles import reference_recipe
from merlin.contracts import load_design
from merlin.oot.grading import image_panel
from merlin.testgen.qualification.suite import generate


def _inputs(design, directory, row):
    recipe = None
    if row["mapping"] in design.software["mappings"]:
        body = reference_recipe(design, row["mapping"])
        path = directory / "recipe.json"
        write_pretty_json(path, body)
        recipe = {"recipe": body, "sha256": sha256_file(path), "path": str(path)}
    if sha256_file(directory / "words.npz") != row["words_sha256"]:
        raise ValueError("generated operand or output bytes changed")
    with np.load(directory / "words.npz", allow_pickle=False) as words:
        def read(role):
            names = sorted((k for k in row["tensors"] if k.startswith(role + "_")),
                           key=lambda name: int(name.split("_")[1]))
            return [words[name] for name in names]

        return SimpleNamespace(arguments=read("arg"), goldens=read("out")), recipe


def _timing_facts(design):
    if design.software.get("timing", {}).get("register_holds"):
        facts = paths.env("MERLIN_RTL_FACTS")
        if not facts:
            raise ValueError("a timed image panel requires MERLIN_RTL_FACTS")
        return sha256_file(Path(facts) / "facts.json")
    return None


def run(spec, compiler, out, *, seed, runner, pin, checker):
    design = load_design(spec)
    pins = {"design_sha256": design.sha256, "runner_sha256": pin}
    if facts := _timing_facts(design):
        pins["facts_sha256"] = facts
    report = generate(design, out, seed=seed, compiler=compiler)
    cases = {}
    for row in report["cases"]:
        if row.get("compiler_form") != "accepted":
            continue
        folder = out / row["directory"]
        interface = folder / "interface.mlir"
        if sha256_file(interface) != row["interface_sha256"]:
            raise ValueError("generated interface changed")
        cases[folder.name] = interface, folder, row
    if not cases:
        raise ValueError(report["compiler_refusal"] or "no admitted interface to simulate")

    def inputs(folder, row):
        return _inputs(design, folder, row)

    verdict = image_panel.grade_cases(
        compiler, out / "suite.json", spec, checker, runner, out / "execution",
        pins, cases, inputs)
    for row in report["cases"]:
        result = verdict["cases"].get(row.get("directory"))
        if result is not None:
            row.update(device_execution="passed" if result["passed"] else "failed",
                       cycles=result["cycles"], detail=result["summary"])
    passed = sum(row.get("device_execution") == "passed" for row in report["cases"])
    mappings = {row["mapping"] for row in report["cases"]}
    covered = {row["mapping"] for row in report["cases"] if row.get("device_execution") == "passed"}
    summary = {"passed": verdict["passed"] and passed == len(report["cases"]),
               "mappings_with_device_pass": sorted(covered), "unexecuted_or_failed_mappings": sorted(mappings - covered),
               "summary": f"{passed}/{len(report['cases'])} generated programs exact and timed",
               "verification_sha256": sha256_file(out / "execution/verification.json"),
               **pins, "cases": report["cases"]}
    write_pretty_json(out / "coverage.json", summary)
    return summary


def pin_programs(spec, design, runner, folders, panel, *, exclude=()):
    """Bind complete qualified programs. Omitted probes must stay in the execution denominator."""
    cases = []
    for folder in folders:
        checked, bundle = folder / "qualification", folder / "bundle"
        report = json.loads((checked / "report.json").read_text())
        rows = json.loads((checked / "programs.json").read_text())
        if (report["inputs"]["design_sha256"] != design.sha256
                or report["inputs"]["bundle_sha256"] != sha256_file(bundle / "bundle.json")
                or set(rows) != {p.name for p in open_bundle(bundle).programs}):
            raise ValueError("qualification differs from the design or capture")
        for program, row in rows.items():
            if program in exclude:
                continue
            if program not in report["checked_programs"] or not row.get("exact") or not row.get("dispatches"):
                raise ValueError(f"{program} needs an exact dispatched interface for image grading")
            interface = checked / row["directory"] / program / "interface.mlir"
            if sha256_file(interface) != row["interface_sha256"]:
                raise ValueError(f"{program} interface changed after qualification")
            cases.append((program, interface, bundle))
    # Different product mappings can qualify the same source program in distinct bundles.
    counts = Counter(program for program, _, _ in cases)
    entries = [(program if counts[program] == 1 else f"{bundle.parent.name}.{program}", interface, bundle, program)
               for program, interface, bundle in cases]
    image_panel.create_panel(spec, runner, entries, panel, facts_sha256=_timing_facts(design), programs=True)


def grade_probes(spec, compiler, root, out):
    """Credit only original ATen requests whose complete placement executes successfully."""
    design = load_design(spec)
    requests = json.loads((root / "selection.json").read_text())["cases"]
    report = json.loads((root / "qualification/report.json").read_text())
    decisions = report["mapping_decisions"]
    if (report["inputs"]["design_sha256"] != design.sha256 or not requests
            or set(requests) != set(decisions) or len(requests) != report["programs"]):
        raise ValueError("expected a placement decision for every probe")
    excluded = set()
    for name, request in requests.items():
        expected = Counter(request["requested"] * request["calls"])
        if not expected or expected != {key: row["required"] for key, row in decisions[name].items()}:
            raise ValueError(f"{name} placement requests changed after qualification")
        if not all(row["placed"] for row in decisions[name].values()):
            excluded.add(name)
    out.mkdir(parents=True)
    results = {}
    if len(excluded) < len(requests):
        panel = out / "image-panel.json"
        runner = _runner()
        pin_programs(spec, design, runner, [root], panel, exclude=excluded)
        verdict = image_panel.grade(compiler, panel, spec, os.environ["MERLIN_IMAGE_CHECKER"], runner, out / "execution")
        results = verdict["cases"]
        if results.keys() != requests.keys() - excluded:
            raise ValueError("execution differs from the placed probes")
    passed = sorted(name for name, row in results.items() if row["passed"])
    summary = {"passed": len(passed) == len(requests), "design_sha256": design.sha256,
               "qualification_sha256": sha256_file(root / "qualification/report.json"),
               "verification_sha256": sha256_file(out / "execution/verification.json") if results else None,
               "summary": f"{len(passed)}/{len(requests)} ATen probes exact and timed",
               "unplaced": sorted(excluded), "executed_exact": passed,
               "failed_or_unmeasured": sorted(results.keys() - set(passed))}
    write_pretty_json(out / "coverage.json", summary)
    return summary


def bound_cases(design, root):
    """Reconcile every product with its original capture and checked interface before grading."""
    from merlin.oot.repository.forms import forms_of

    census = json.loads((root / "operations.json").read_text())
    rows = json.loads((root / "quantization.json").read_text())["mappings"]
    declared = design.software["mappings"]
    if design.sha256 != census["design_sha256"] or not declared or set(rows) != set(declared):
        raise ValueError("bound suite must cover the selected design and every product mapping")
    for name, row in rows.items():
        if row["status"] != "cpu_iface_checked" or row.get("bundle") != f"{name}/bundle":
            raise ValueError(f"{name} has no checked CPU capture")
        bundle = root / name / "bundle"
        programs = {p.name for p in open_bundle(bundle).programs}
        if (not programs or len(programs) != len(row["programs"])
                or programs != {p["name"] for p in row["programs"]}):
            raise ValueError(f"{name} program census differs from its capture")
        for program in row["programs"]:
            key = program["name"]
            path = root / name / "lowered" / key / "interface.mlir"
            if not program["final_check"] or sha256_file(path) != program["interface"]["sha256"]:
                raise ValueError(f"{name}/{key} missing or changed checked interface")
            if not any(f["unit"] == design.name and f.get("mapping") == name for f in forms_of(path.read_text())):
                raise ValueError(f"{name}/{key} did not place the requested mapping")
            yield f"{name}-{key}", path, bundle, key


def _runner():
    runner = Path(os.environ["MERLIN_IMAGE_RUNNER"])
    if sha256_file(runner) != os.environ["MERLIN_IMAGE_RUNNER_SHA256"]:
        raise ValueError("image runner differs from the selected build pin")
    return runner


def grade_bound(spec, compiler, root, out, engine):
    from merlin.oot.grading import rv64_panel

    design = load_design(spec)
    cases = list(bound_cases(design, root))
    out.mkdir(parents=True)
    panel = out / "panel.json"
    if engine:
        rv64_panel.create_panel(spec, [(*case, engine) for case in cases], panel)
        return rv64_panel.grade(compiler, panel, spec.parent / "sims", out / "execution", design=spec)
    runner = _runner()
    image_panel.create_panel(spec, runner, cases, panel, facts_sha256=_timing_facts(design))
    return image_panel.grade(compiler, panel, spec, os.environ["MERLIN_IMAGE_CHECKER"], runner, out / "execution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--seed", type=int, default=0)
    source.add_argument("--bound", type=Path, help="directory produced by probes --bound")
    source.add_argument("--probes", type=Path, help="directory of plain ATen probes including placement decisions")
    parser.add_argument("--engine", help="RV64 cycle-approx engine for a bound suite")
    args = parser.parse_args()
    if args.bound:
        verdict = grade_bound(args.spec, args.compiler, args.bound, args.out.resolve(), args.engine)
    elif args.engine:
        parser.error("--engine requires --bound")
    elif args.probes:
        verdict = grade_probes(args.spec, args.compiler, args.probes, args.out.resolve())
    else:
        verdict = run(args.spec, args.compiler, args.out.resolve(), seed=args.seed,
                      runner=os.environ["MERLIN_IMAGE_RUNNER"], pin=os.environ["MERLIN_IMAGE_RUNNER_SHA256"],
                      checker=os.environ["MERLIN_IMAGE_CHECKER"])
    print(verdict["summary"])
    return int(not verdict["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
