"""Load the original historical tensors and checked PyTorch-derived programs."""

import json
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from merlin.oot.grading.archive import ARCHIVE
from merlin.common.digest import is_sha256, sha256_bytes, sha256_file
from merlin.oot.grading import measurement
from merlin.oot.grading.panel import pinned
from merlin.oot.grading.probe import Program
from merlin.oot.grading.run import geomean

CATALOG_SHA256 = ARCHIVE["CATALOG_SHA256"]
DTYPES = {"i8": "i1", "i32": "<i4", "f32": "<f4"}
REFERENCE_SCHEMA = "merlin.historical_reference"


def timed_reference(path, catalog, engine):
    """Read a complete historical replay on the same pinned timing engine."""
    from merlin.oot.grading import measurement

    record = json.loads(path.read_text())
    if (record.get("schema") != REFERENCE_SCHEMA or record.get("catalog_sha256") != sha256_file(catalog)
            or record.get("engine") != engine or not engine.get("pinned")
            or record.get("protocol") not in (measurement.WARM_PROTOCOL, ARCHIVE["warm_protocol"])):
        raise ValueError("historical reference uses a different case catalog, timing protocol or engine")
    roster = {case["case_id"]: case["family"] for case in json.loads(catalog.read_text())["cases"]}
    cases = record["cases"]
    if cases.keys() != roster.keys():
        raise ValueError("historical reference must account for the entire frozen case roster")
    if any(row.get("passed") is not True or row.get("family") != roster[name]
           or not measurement.genuine_cycles(row.get("cycles"))
           or not is_sha256(row.get("elf_sha256")) for name, row in cases.items()):
        raise ValueError("historical reference contains an invalid case measurement")
    return record


def _fixture_io(fixture, tensors, operands, outputs):
    def tensor(key):
        field = tensors[key]
        raw = (fixture / f"{key}.bin").read_bytes()
        if sha256_bytes(raw) != field["sha256"]:
            raise ValueError(f"{fixture.name}/{key}: tensor differs from the frozen historical fixture")
        return np.frombuffer(raw, dtype=DTYPES[field["dtype"]]).reshape(field["shape"])

    return [tensor(key) for key in operands], [tensor(key) for key in outputs]


def tensor_order(case):
    """The PyTorch replay and bare-pointer compiler order for the frozen case."""
    if case["kind"] == "conv":
        return ["IFM", "W", "B"], ["Y0"]
    operands = list(dict.fromkeys(term[key] for term in case["products"] for key in ("lhs", "rhs")))
    return operands, [term["output"] for term in case["products"]]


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
        operands, outputs = tensor_order(case)
        input_hashes = {key: case["tensors"][key]["sha256"] for key in operands}
        output_hashes = {key: case["tensors"][key]["sha256"] for key in outputs}
        if (receipt["inputs"] != input_hashes or receipt["outputs"] != outputs
                or receipt["eager_exact"] != output_hashes or receipt["exported_exact"] != output_hashes):
            raise ValueError(f"{name}: the replay changed the historical ABI or tensors")
        fixture = root / "fixtures" / name
        pinned(fixture, {"path": "input.mlir", "sha256": case["interface_sha256"]})
        for key, digest in (*input_hashes.items(), *output_hashes.items()):
            if sha256_file(fixture / f"{key}.bin") != digest:
                raise ValueError(f"{name}/{key}: tensor differs from the frozen historical fixture")

        ir = pinned(source, {"path": "forward.mlir", "sha256": receipt["mlir_sha256"]})
        yield (name, Program("forward", ir.read_text(), {}, case["family"], exact_float=True),
               partial(_fixture_io, fixture, case["tensors"], operands, outputs))


def coverage(candidate, baseline, catalog):
    """Account for every selected historical case, including build failures and untimed results."""
    outcomes = [{row.program: row for row in report.results} for report in (baseline, candidate)]
    rows = []
    for program in candidate.programs:
        name = program["name"]
        entry = {"case": name, "family": program["family"]}
        for side, found, report in zip(("baseline", "candidate"), outcomes, (baseline, candidate), strict=True):
            row = found.get(name)
            passed = bool(row and row.passed)
            cycles = row.cycles if passed else None
            status = ("not_run" if row is None else measurement.status(row.passed, cycles))
            entry[side] = {"passed": passed, "status": status, "cycles": cycles,
                           "detail": row.detail if row else report.build_error or "case not run",
                           "elf_sha256": row.sha256 if row else None}
        base, trial = (entry[side]["cycles"] for side in ("baseline", "candidate"))
        entry["speedup"] = base / trial if base and trial else None
        rows.append(entry)
    families = {}
    for row in rows:
        families.setdefault(row["family"], []).append(row)
    return {"schema": "merlin.historical_replay", "catalog_sha256": catalog, **_coverage_summary(rows),
            "by_family": {name: _coverage_summary(group) for name, group in families.items()}, "cases": rows}


def _coverage_summary(rows):
    speedups = [row["speedup"] for row in rows if row["speedup"] is not None]
    return {"selected": len(rows), "paired": len(speedups), "paired_speedup": geomean(speedups),
            "status_counts": {side: dict(Counter(row[side]["status"] for row in rows))
                              for side in ("baseline", "candidate")}}
