"""Explain a pass ablation on the final compiler output. Timing decides promotion."""

import json
from pathlib import Path

from merlin.common.digest import sha256_text
from merlin.compiler.lower.checks import check_schedules
from merlin.contracts import load_design
from merlin.oot.repository import command_level


def _commands(root, design):
    receipt = json.loads(command_level._read(root, command_level.RECEIPT))
    if receipt["schema"] != command_level.SCHEMA or receipt["design_sha256"] != design.sha256:
        raise ValueError("unbound schedule")
    text = command_level._read(root, receipt["commands"])
    if sha256_text(text) != receipt["commands_sha256"]:
        raise ValueError("stale commands")
    return text


def _changes(report):
    """Pair by routine and tensor only after the product and readout checks."""
    changes = {}
    for symbol, new in report.items():
        old = new["before"]
        before, after = old["tensor_payloads"], new["tensor_payloads"]
        if before.keys() != after.keys():
            raise ValueError("different scheduled tensors")
        tensors = {}
        for name, left in before.items():
            right = after[name]
            if left["direction"] != right["direction"]:
                raise ValueError("different tensor roles")
            if left != right:
                tensors[name] = {key: [left[key], right[key]] for key in ("transfers", "bytes")}
                tensors[name]["direction"] = left["direction"]
        changes[symbol] = {"commands": [old["commands"], new["commands"]], "changed_tensors": tensors}
    return changes


def compare_schedules(grading, design_path):
    """Compare final schedules per invocation, independently of simulation and ELF sharing."""
    design = load_design(design_path)
    reports = grading.reports[grading.baseline], grading.reports[-1]
    passed = [{r.program for r in report.results if r.passed} for report in reports]
    results = {}
    for name in grading.comparison()["programs"]:
        if not all(name in names for names in passed):
            results[name] = {"unavailable": "both versions must pass"}
            continue
        try:
            before, after = (_commands(Path(report.out) / name / "compile", design) for report in reports)
            profiles = check_schedules(before, after, design, profile=True)
            results[name] = {"routines": _changes(profiles)}
        except (OSError, KeyError, ValueError, TypeError):
            # An ablation can legitimately change placement, routine boundaries or readout.
            results[name] = {"unavailable": "missing, stale or incompatible command schedules"}
    return {"order": ["without", "with"], "scope": "logical payload per routine invocation", "programs": results}
