"""Match replayable gate inputs against the study's published sources and operands."""

import json
from pathlib import Path

from merlin.common.digest import sha256_file
from merlin.common.paths import env


def assignments(config, families):
    """Return a private broker binding. No reference outputs or paths enter the author brief."""
    if not families or not getattr(config, "public_tests", None):
        return {}
    from merlin.testgen.workload.public_tests import validate

    files = validate(config.public_tests)
    cases = {}
    for tier in config.tiers:
        argv = tier.argv
        if tier.measure or tier.advisory or tier.final or "grade-panel" not in argv:
            continue
        if "--panel-env" not in argv or "--kind" not in argv or argv[argv.index("--kind") + 1] != "functional":
            continue
        source = env(argv[argv.index("--panel-env") + 1])
        if not source:
            continue
        panel = Path(source).resolve()
        data = json.loads(panel.read_text())
        if data.get("schema") != "merlin.functional_gate.v1" or data.get("uncovered") or not data["replay"]["ok"]:
            continue
        manifests = {}
        for case in data["selected"]:
            row = data["full_cases"][case]
            bundle = row["artifacts"].get("bundle")
            if not bundle or row["family"] not in families or row["program"] != case:
                continue
            path = (panel.parent / bundle["path"]).resolve()
            key = path, bundle["sha256"]
            if key not in manifests:
                if sha256_file(path) != bundle["sha256"]:
                    raise ValueError("functional bundle changed after preparation")
                manifests[key] = {p["name"]: p["files"] for p in json.loads(path.read_text())["programs"]}
            declared = manifests[key][case]
            pairs = (("input.mlir", "model.mlir"), ("inputs.npz", "inputs.npz"))
            if not all(src in declared and files.get(f"{case}/{dst}") == declared[src]["sha256"] for dst, src in pairs):
                continue
            if case in cases:
                raise ValueError("ambiguous public functional witness")
            cases[case] = dict(family=row["family"], panel=str(panel), sha256=sha256_file(panel),
                               require_dispatch=argv[argv.index("--require-dispatch") + 1]
                               if "--require-dispatch" in argv else None)
    return cases


def selected(assignment, name):
    row = assignment.get("functional", {}).get(name)
    if row is None:
        return None
    path = Path(row["panel"])
    if sha256_file(path) != row["sha256"]:
        raise ValueError("public functional panel changed after assignment")
    return path, row["require_dispatch"]
