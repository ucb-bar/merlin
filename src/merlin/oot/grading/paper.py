"""Load the original Gemmini paper tensors and checked PyTorch-derived programs."""

import json
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from merlin.common.digest import sha256_bytes, sha256_file
from merlin.oot.grading.panel import pinned
from merlin.oot.grading.probe import Program

CATALOG_SHA256 = "3b75c1bed23621764cbe5e7196f4c90d91da34ab0b46f8b67de1b39f15f8336e"
DTYPES = {"i8": "i1", "i32": "<i4", "f32": "<f4"}


def _fixture_io(fixture, tensors, operands, outputs):
    def tensor(key):
        field = tensors[key]
        raw = (fixture / f"{key}.bin").read_bytes()
        if sha256_bytes(raw) != field["sha256"]:
            raise ValueError(f"{fixture.name}/{key}: tensor differs from the frozen paper fixture")
        return np.frombuffer(raw, dtype=DTYPES[field["dtype"]]).reshape(field["shape"])

    return [tensor(key) for key in operands], [tensor(key) for key in outputs]


def cases(root: Path, captures: Path, *, names=None, main_only=False):
    catalog = pinned(root, {"path": "cases.json", "sha256": CATALOG_SHA256})
    for case in json.loads(catalog.read_text())["cases"]:
        name = case["case_id"]
        if (main_only and case["family"] != "main16") or (names and name not in names):
            continue
        source = captures / name
        receipt = json.loads((source / "result.json").read_text())
        if (receipt["case_id"] != name or receipt["interface_sha256"] != case["interface_sha256"]
                or not receipt["mlir_verified"] or not receipt["exported_exact"]):
            raise ValueError(f"{name}: expected a checked PyTorch replay of the frozen interface")
        if case["kind"] == "conv":
            operands, outputs = ["IFM", "W", "B"], ["Y0"]
        else:
            operands = list(dict.fromkeys(term[key] for term in case["products"] for key in ("lhs", "rhs")))
            outputs = [term["output"] for term in case["products"]]
        input_hashes = {key: case["tensors"][key]["sha256"] for key in operands}
        output_hashes = {key: case["tensors"][key]["sha256"] for key in outputs}
        if (receipt["inputs"] != input_hashes or receipt["outputs"] != outputs
                or receipt["eager_exact"] != output_hashes or receipt["exported_exact"] != output_hashes):
            raise ValueError(f"{name}: the replay changed the paper ABI or tensors")
        fixture = root / "fixtures" / name
        pinned(fixture, {"path": "input.mlir", "sha256": case["interface_sha256"]})
        for key, digest in (*input_hashes.items(), *output_hashes.items()):
            if sha256_file(fixture / f"{key}.bin") != digest:
                raise ValueError(f"{name}/{key}: tensor differs from the frozen paper fixture")

        ir = pinned(source, {"path": "forward.mlir", "sha256": receipt["mlir_sha256"]})
        yield (name, Program("forward", ir.read_text(), {}, case["family"], exact_float=True),
               partial(_fixture_io, fixture, case["tensors"], operands, outputs))


def coverage(candidate, baseline, catalog):
    """Account for every selected paper case, including build failures and untimed results."""
    outcomes = [{row.program: row for row in report.results} for report in (baseline, candidate)]
    rows = []
    for program in candidate.programs:
        name = program["name"]
        entry = {"case": name, "family": program["family"]}
        for side, found, report in zip(("baseline", "candidate"), outcomes, (baseline, candidate), strict=True):
            row = found.get(name)
            passed = bool(row and row.passed)
            cycles = row.cycles if passed else None
            status = ("not_run" if row is None else "failed" if not passed else "timed" if cycles else "untimed")
            entry[side] = {"passed": passed, "status": status, "cycles": cycles,
                           "detail": row.detail if row else report.build_error or "case not run",
                           "elf_sha256": row.sha256 if row else None}
        base, trial = (entry[side]["cycles"] for side in ("baseline", "candidate"))
        entry["speedup"] = base / trial if base and trial else None
        rows.append(entry)
    return {"schema": "merlin.paper_replay.v1", "catalog_sha256": catalog,
            "selected": len(rows), "paired": sum(row["speedup"] is not None for row in rows),
            "status_counts": {side: dict(Counter(row[side]["status"] for row in rows))
                              for side in ("baseline", "candidate")},
            "cases": rows}
