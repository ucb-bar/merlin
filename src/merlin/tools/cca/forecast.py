"""Freeze command-level decisions without reading the candidate's grade or executable."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

from merlin import library
from merlin.common.digest import canonical_json, is_sha256, sha256_bytes, sha256_text
from merlin.contracts import load_design
from merlin.contracts.isa.command_binding import load_command_binding
from merlin.contracts.views import Record
from merlin.tools.cca import advice, calibration, compiler

SCHEMA = "merlin.cca_forecast.v1"


def _index(pairs: list[tuple[str, str]]) -> dict[str, str]:
    entries = dict(pairs)
    if len(entries) != len(pairs) or any(not isinstance(v, str) for v in entries.values()):
        raise ValueError("expected one command IR path per case")
    return entries


def freeze(panel: Path, commands_index: Path, target: Path, facts: Path, transformations: list[str]) -> Record:
    """Each step consumes the exact checked proposal of its immediate predecessor."""
    raw = panel.read_bytes()
    inventory = json.loads(raw)
    names = inventory["selected_cases"]
    files = json.loads(commands_index.read_bytes(), object_pairs_hook=_index)
    if not isinstance(files, dict) or not names or len(names) != len(files) or set(names) != files.keys():
        raise ValueError("expected commands for every member of the panel")
    design = load_design(target)
    binding = load_command_binding(target, facts, shared_only=True)
    if (inventory["design_sha256"] != design.sha256 or not binding.spec or binding.spec["sha256"] != design.sha256
            or not binding.effect_identity):
        raise ValueError("expected the panel design and its hardware binding")
    if not transformations or len(set(transformations)) != len(transformations):
        raise ValueError("expected an ordered list of distinct transformations")
    commands = {name: compiler._read(commands_index.resolve().parent, files[name]) for name in names}
    eligible = {row["id"] for row in library.transformations(design)["catalog"]["applicable"]}
    steps = []
    for transformation in transformations:
        entry = library.catalog().get(transformation, {})
        if (transformation not in eligible or entry.get("interface") != "mlir" or entry.get("level") != "commands"
                or not entry.get("cca", {}).get("probe")):
            raise ValueError(f"{transformation} needs an applicable command rewrite with a checked effect")
        rewrite = library.resolve(entry["call"])
        cases = {}
        for name in names:
            old = commands[name]
            new = rewrite(old, design)
            library.judge(transformation, old, new, design)
            costs = calibration.sample(old, new, design, binding, transformation=transformation)
            if not advice.SCREENS.keys() <= costs.keys():
                raise ValueError(f"{name} lacks a decision for one of the static policies")
            cases[name] = {"before": sha256_text(old), "after": sha256_text(new), "static": costs}
            commands[name] = new
        steps.append({"transformation": transformation, "revision": calibration.revision(transformation),
                      "cases": cases})
    return {"schema": SCHEMA, "panel_sha256": sha256_bytes(raw), "timing": "unmeasured",
            "target": {"spec_sha256": design.sha256, **binding.effect_identity}, "steps": steps}


def reconcile(frozen: Path, expected: str, measured: Record) -> None:
    """Require an external digest, the original population, both IR identities and every decision."""
    raw = frozen.read_bytes()
    if not is_sha256(expected) or sha256_bytes(raw) != expected:
        raise ValueError("frozen forecast digest mismatch")
    plan = json.loads(raw)
    if (plan["schema"] != SCHEMA or plan["timing"] != "unmeasured"
            or plan["panel_sha256"] != measured["panel_sha256"] or plan["target"] != measured["target"]):
        raise ValueError("different panel or target from the frozen forecast")
    steps = [s for s in plan["steps"] if s["transformation"] == measured["transformation"]]
    if len(steps) != 1 or steps[0]["revision"] != measured["revision"]:
        raise ValueError("expected the frozen rewrite and checker revision")
    cases = steps[0]["cases"]
    if not cases or cases.keys() != measured["cases"].keys():
        raise ValueError("different population from the frozen forecast")
    for name, row in measured["cases"].items():
        actual = {"before": row["before"]["commands_sha256"], "after": row["after"]["commands_sha256"],
                  "static": row["static"]}
        if canonical_json(actual) != canonical_json(cases[name]):
            raise ValueError(f"{name} differs from its frozen commands, costs or forecast")


def run(args: Namespace) -> int:
    plan = freeze(args.panel, args.commands_index, args.target, args.facts, args.transformation)
    raw = json.dumps(plan, indent=2, allow_nan=False).encode() + b"\n"
    with args.out.open("xb") as stream:
        stream.write(raw)
    print(args.out, sha256_bytes(raw))
    return 0
