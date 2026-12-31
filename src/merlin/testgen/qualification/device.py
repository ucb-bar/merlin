"""Execute generated interfaces or bound captures on a pinned simulator."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from merlin.common.digest import sha256_file, write_pretty_json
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
            return [words[name].view((form := row["tensors"][name])["dtype"]).reshape(form["shape"]) for name in names]

        return SimpleNamespace(arguments=read("arg"), goldens=read("out")), recipe


def run(spec, compiler, out, *, seed, runner, pin, checker):
    design = load_design(spec)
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

    def inputs(_interface, folder, row):
        return _inputs(design, folder, row)

    verdict = image_panel.grade_cases(
        compiler, out / "suite.json", spec, checker, runner, out / "execution",
        {"design_sha256": design.sha256, "runner_sha256": pin}, cases, inputs)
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
               "design_sha256": design.sha256, "cases": report["cases"]}
    write_pretty_json(out / "coverage.json", summary)
    return summary


def bound_cases(design, root):
    """Reconcile every product with its original capture and checked interface before grading."""
    from merlin.compiler.frontend import open_bundle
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


def grade_bound(spec, compiler, root, out, engine):
    from merlin.oot.grading import rv64_panel

    cases = list(bound_cases(load_design(spec), root))
    out.mkdir(parents=True)
    panel = out / "panel.json"
    if engine:
        rv64_panel.create_panel(spec, [(*case, engine) for case in cases], panel)
        return rv64_panel.grade(compiler, panel, spec.parent / "sims", out / "execution", design=spec)
    runner = Path(os.environ["MERLIN_IMAGE_RUNNER"])
    if sha256_file(runner) != os.environ["MERLIN_IMAGE_RUNNER_SHA256"]:
        raise ValueError("image runner differs from the selected build pin")
    image_panel.create_panel(spec, runner, cases, panel)
    return image_panel.grade(compiler, panel, spec, os.environ["MERLIN_IMAGE_CHECKER"], runner, out / "execution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--seed", type=int, default=0)
    source.add_argument("--bound", type=Path, help="directory produced by probes --bound")
    parser.add_argument("--engine", help="RV64 cycle-approx engine for a bound suite")
    args = parser.parse_args()
    if args.bound:
        verdict = grade_bound(args.spec, args.compiler, args.bound, args.out.resolve(), args.engine)
    elif args.engine:
        parser.error("--engine requires --bound")
    else:
        verdict = run(args.spec, args.compiler, args.out.resolve(), seed=args.seed,
                      runner=os.environ["MERLIN_IMAGE_RUNNER"], pin=os.environ["MERLIN_IMAGE_RUNNER_SHA256"],
                      checker=os.environ["MERLIN_IMAGE_CHECKER"])
    print(verdict["summary"])
    return int(not verdict["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
