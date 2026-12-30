"""Grade a model by its unique sections: ``merlin oot sections``.

    found = survey(bundle)                         # sections, signatures, multiplicity, coverage (no tensors)
    capture(found)                                 # every chosen occurrence's real operands, checked end to end
    write(found, dest)                             # dest/bundle, dest/stitched, dest/programs, dest/sections.json
    result = grade(repo, bundle, fidelity="cycle-approx")   # the unique sections through whole-phase grading

:mod:`merlin.compiler.frontend.sections` cuts each prepared phase into sections (a ResNet
bottleneck with its downsample path and residual add, a decoder layer) and signs each by its
structure, weights and scales excluded. Sections with one signature are one program for a
compiler; grading one occurrence of each covers every distinct program in the model.

Operands, without recapturing: the reference interpreter (:mod:`merlin.verification.reference`)
runs each whole phase once on the bundle's stored arguments, keeping only the values chosen
sections read and write. Every recorded int8 conversion is anchored to its captured value, as
``merlin verify`` does, so a one-code tie flip early in the model does not compound; the run's
outputs are checked against the stored goldens under the float policy, and each conversion
against its capture (``capture.end_to_end``). A section's inputs are the values that run
feeds it; its expected outputs are the reference's evaluation of the section program alone on
those inputs (which must agree with the run's, ``capture.sections``). ``occurrences`` takes
the first k occurrences of each signature (default 1, enough for cycles; 2 checks
correctness on a second set of weights).

Products, under ``write``'s ``dest``:

* ``bundle/``: an ``m2m.bundle`` with one program per unique section (``<program>.<section>``,
  and ``<name>@<j>`` for occurrence j > 1), with its inputs, weights, expected outputs and
  int8 conversions. ``merlin oot qualify --whole-phase --bundle dest/bundle`` grades it as is.
* ``stitched/``: one program per phase running each unique section once, in model order.
  A section whose input is the previous chosen section's output is wired to it; any other
  input (the output of an occurrence that was skipped) is an argument holding the captured
  activation.
* ``programs/``: each unique section and stitched phase as a prepared program on its own
  (``merlin oot compile``, ``merlin oot run``).
* ``sections.json``: the survey, the capture checks and the products.

The composed estimate (:func:`compose`) is the sum over signatures of cycles x multiplicity.
What it leaves out is stated in its ``glue``: ops in no section (none: sections cover every op
but cheap constants, which each section rematerializes); the values handed between sections
(their count and bytes: the whole model keeps them in memory, a section run is handed them
before the clock starts, so their placement is not timed); fusion across section boundaries
(a compiler cannot fuse one block's epilogue into the next block's prologue across two
programs, so for one that would, the estimate is high); and sections whose values nothing
reads (dead code, graded as nothing). It is reported with the fraction of the model's MACs,
ops and work (MACs plus elements written) that measured signatures represent.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from merlin.api import load_bundle
from merlin.common import cache
from merlin.compiler.frontend import prepare
from merlin.compiler.frontend import sections as cut
from merlin.compiler.frontend.bundle import numpy_element_type
from merlin.infra.artifacts import file_sha256
from merlin.verification import reference
from merlin.verification.numerical import FloatPolicy, compare, conversion_index, load_program

SCHEMA = "merlin.sections"
DEFAULT_FIDELITY = "cycle-approx"  # Annotated Spike: grade sections on the timing model, not on RTL
MODES = ("separate", "stitched")


@dataclass
class Occurrence:
    """One section chosen for the products, with its tensors once :func:`capture` ran."""

    section: cut.Section
    name: str  # its program name in the products
    group: cut.Group
    occurrence: int = 1  # which occurrence of its group, from 1: the first one's cycles stand for the group
    inputs: list[np.ndarray] = field(default_factory=list, repr=False)
    goldens: list[np.ndarray] = field(default_factory=list, repr=False)
    conversions: list[np.ndarray] = field(default_factory=list, repr=False)
    text: str = ""
    marks: list[int] = field(default_factory=list)  # the phase's conversion marks, renumbered 0..n-1 in text
    refinement: list[float] = field(default_factory=list)  # each conversion's recorded grid refinement
    check: dict[str, Any] = field(default_factory=dict)


@dataclass
class Survey:
    bundle: Path
    granularity: str
    partitions: list[cut.Partition]
    groups: list[cut.Group]
    occurrences: int = 1
    chosen: list[Occurrence] = field(default_factory=list)
    stitched: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)  # program -> text, tensors
    capture: dict[str, Any] = field(default_factory=dict)
    workload: str = ""
    format: str = ""

    @property
    def totals(self) -> dict[str, int]:
        return {k: sum(p.totals[k] for p in self.partitions) for k in ("ops", "contractions", "macs", "work")}

    def partition(self, program: str) -> cut.Partition:
        return next(p for p in self.partitions if p.program == program)

    def describe(self) -> dict[str, Any]:
        sections = [s for p in self.partitions for s in p.sections]
        names = {g.signature: g.name for g in self.groups}
        return {
            "schema": SCHEMA, "bundle": str(self.bundle), "workload": self.workload, "format": self.format,
            "granularity": {p.program: p.granularity for p in self.partitions}, "occurrences": self.occurrences,
            "totals": self.totals, "sections": len(sections), "unique": len(self.groups),
            "coverage": cut.coverage(self.groups, self.totals),
            "groups": [g.describe() | {"graded": bool(g.sections[0].outputs)} for g in self.groups],
            "dead": [s.label for s in sections if not s.outputs],
            "by_section": [s.describe() | {"group": names[s.signature]} for s in sections],
            "glue": glue(self),
        }  # fmt: skip


def survey(bundle: str | Path, *, granularity: str = "auto", program: str | None = None,
           occurrences: int = 1, elements: frozenset[str] = frozenset()) -> Survey:  # fmt: skip
    """Partition every prepared phase of ``bundle`` (or ``program`` only) and group its sections by signature."""
    admitted = load_bundle(bundle)
    phases = [p for p in prepare(admitted, elements=elements) if program in (None, p.name)]
    if not phases:
        raise ValueError(f"{bundle}: no program {program!r}")
    partitions = [cut.partition(p, granularity) for p in phases]
    groups = cut.unique(s for p in partitions for s in p.sections)
    found = Survey(admitted.path, granularity, partitions, groups, max(1, occurrences),
                   workload=admitted.workload, format=admitted.format)  # fmt: skip
    for group in groups:
        if not group.sections[0].outputs:  # dead code: nothing to check, nothing a compiler must keep
            continue
        for j, section in enumerate(group.sections[: found.occurrences]):
            found.chosen.append(Occurrence(section, group.name if j == 0 else f"{group.name}@{j + 1}", group, j + 1))
    return found


def glue(found: Survey) -> dict[str, Any]:
    """What the sections leave out of the model (module docstring)."""
    outside = 0
    edges, size = 0, 0
    for p in found.partitions:
        outside += p.totals["ops"] - sum(len(s.ops) for s in p.sections)
        for s in p.sections:
            for ref in s.inputs:
                if ref[0] != cut.ARGUMENT:
                    edges += 1
                    t = p.value_type(ref)
                    size += math.prod(t.get_shape()) * np.dtype(reference.storage_dtype(str(t.element_type))).itemsize
    dead = [s.label for p in found.partitions for s in p.sections if not s.outputs]
    return {"ops_outside_sections": outside, "boundary_values": edges, "boundary_bytes": size, "dead_sections": dead,
            "cycles": 0,
            "not_counted": ["placing the values handed between sections (in memory in the whole model, set up "
                            "before the clock in a section run)",
                            "fusion across section boundaries (no compiler can fuse across two programs: an upper "
                            "bound for one that would)",
                            "state a section leaves for the next (caches, accelerator configuration): each section "
                            "starts cold"]}  # fmt: skip


# ---- capture --------------------------------------------------------------------------------------


def capture(found: Survey, *, policy: FloatPolicy = FloatPolicy(), stitch: bool = True) -> dict[str, Any]:
    """Fill every chosen occurrence's inputs and expected outputs, and each phase's stitched program
    (``stitch``), from one anchored reference run per phase (module docstring)."""
    report: dict[str, Any] = {"end_to_end": {}, "sections": {}, "seconds": {}}
    for part in found.partitions:
        mine = [o for o in found.chosen if o.section.program == part.program]
        if not mine:
            continue
        start = time.monotonic()
        data = load_program(found.bundle, part.program)
        stitched = None
        if stitch:
            firsts = [o.section.index for o in mine if o.occurrence == 1]
            text, ins, outs, marks = part.stitched(firsts)
            stitched = {"text": text, "inputs": ins, "outputs": outs, "marks": marks,
                        "sections": [part.sections[i].name for i in sorted(firsts)]}  # fmt: skip
        wanted = {ref for o in mine for ref in (*o.section.inputs, *o.section.outputs) if ref[0] != cut.ARGUMENT}
        if stitched:
            wanted |= {ref for ref in stitched["inputs"] if ref[0] != cut.ARGUMENT}
        values, codes, end_to_end = _run(part, data, wanted, policy)
        report["end_to_end"][part.program] = end_to_end
        for o in mine:
            o.text, o.marks = part.section_program(o.section)
            o.inputs = [_operand(ref, data, values, part) for ref in o.section.inputs]
            o.conversions = [codes[k] for k in o.marks] if all(k in codes for k in o.marks) else []
            o.refinement = _refinement(data, o.marks)
            o.goldens = reference.evaluate(reference.parse(o.text), o.inputs)
            observed = [values[ref] for ref in o.section.outputs]
            rows = [compare(a, e, policy) for a, e in zip(o.goldens, observed, strict=True)]
            o.check = {"agrees_with_phase_run": all(r["ok"] for r in rows),
                       "bit_exact": all(r.get("exact") for r in rows), "outputs": len(rows)}  # fmt: skip
            report["sections"][o.name] = o.check
        if stitched:
            arrays = [_operand(ref, data, values, part) for ref in stitched["inputs"]]
            stitched["arrays"] = arrays
            stitched["goldens"] = reference.evaluate(reference.parse(stitched["text"]), arrays)
            stitched["conversions"] = [codes[k] for k in stitched["marks"]] if all(
                k in codes for k in stitched["marks"]) else []
            stitched["refinement"] = _refinement(data, stitched["marks"])
            found.stitched[part.program] = stitched
        report["seconds"][part.program] = round(time.monotonic() - start, 1)
    report["ok"] = all(r["ok"] for r in report["end_to_end"].values()) and all(
        r["agrees_with_phase_run"] for r in report["sections"].values())
    found.capture = report
    return report


def _refinement(data, marks: list[int]) -> list[float]:
    return [data.refinement[k] for k in marks] if data.refinement else []


def _operand(ref: cut.Ref, data, values: dict, part: cut.Partition) -> np.ndarray:
    """A stored argument in its declared shape (a memory-mapped rank-0 tensor reads as one element), or a
    value the phase run kept."""
    if ref[0] != cut.ARGUMENT:
        return values[ref]
    return np.asarray(data.arguments[ref[1]]).reshape(tuple(part.value_type(ref).get_shape()))


def _run(part: cut.Partition, data, wanted: set, policy: FloatPolicy) -> tuple[dict, dict, dict]:
    """One reference run of the whole phase with every recorded conversion anchored to its capture:
    the ``wanted`` values, every conversion's captured codes, and the end-to-end check."""
    module = reference.parse(part.text)
    recorded = list(data.int8_conversions or [])
    values: dict[cut.Ref, np.ndarray] = {}
    codes: dict[int, np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    def substitute(op, index, results, env):
        k = conversion_index(op)
        if k is None or k >= len(recorded):
            return None
        computed, golden = np.asarray(results[0]), recorded[k]
        if golden.shape != computed.shape or golden.dtype != computed.dtype:
            rows.append({"index": k, "error": f"captured {golden.dtype}{list(golden.shape)}, "
                         f"computed {computed.dtype}{list(computed.shape)}"})  # fmt: skip
            return None
        differs = computed != golden
        rows.append({"index": k, "mismatches": int(np.count_nonzero(differs)),
                     "max_code_difference": int(np.max(np.abs(computed[differs].astype(np.int64)
                                                              - golden[differs].astype(np.int64)), initial=0))})  # fmt: skip
        codes[k] = golden
        return [golden]

    def observe(op, index, results):
        for r, value in enumerate(results):
            if (index, r) in wanted:
                values[(index, r)] = np.array(value, copy=True)

    outputs = reference.evaluate(module, data.arguments, observe=observe, substitute=substitute)
    checked = [compare(a, e, policy) for a, e in zip(outputs, data.goldens, strict=True)]
    flipped = [r for r in rows if r.get("mismatches")]
    complete = sorted(r["index"] for r in rows) == list(range(len(recorded))) and not any("error" in r for r in rows)
    return values, codes, {
        "ok": all(r["ok"] for r in checked) and complete and all(r["max_code_difference"] <= 1 for r in flipped),
        "anchored": len(rows), "recorded": len(recorded), "conversions_flipped": len(flipped),
        "mismatched_codes": sum(r["mismatches"] for r in flipped), "outputs": checked,
    }  # fmt: skip


# ---- products -------------------------------------------------------------------------------------


def write(found: Survey, dest: str | Path) -> dict[str, Any]:
    """Write the products (module docstring); every bundle is admitted and prepared again before it is used."""
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"sections output must be empty: {dest}")
    if not found.chosen or not found.chosen[0].goldens:
        capture(found)
    source = json.loads((found.bundle / "bundle.json").read_text())
    rows = []
    for o in found.chosen:
        part = found.partition(o.section.program)
        rows.append(_program_row(o.name, o.text, part, o.section.inputs, o.inputs, o.goldens, o.marks,
                                 o.conversions, o.refinement, {
                                     "section": o.section.label, "signature": o.group.signature,
                                     "multiplicity": o.group.multiplicity,
                                     "occurrence": o.occurrence,
                                     "occurrences": [s.label for s in o.group.sections],
                                     "macs": o.section.macs, "work": o.section.work, "ops": len(o.section.ops)}))  # fmt: skip
    products = {"bundle": str(_bundle(dest / "bundle", source, found, rows, "sections"))}
    if found.stitched:
        stitched = []
        for program, s in found.stitched.items():
            part = found.partition(program)
            stitched.append(_program_row(f"{program}.stitched", s["text"], part, s["inputs"], s["arrays"],
                                         s["goldens"], s["marks"], s["conversions"], s["refinement"],
                                         {"sections": s["sections"], "phase": program}))  # fmt: skip
        products["stitched"] = str(_bundle(dest / "stitched", source, found, stitched, "stitched"))
    programs = dest / "programs"
    programs.mkdir(parents=True)
    for kind in ("bundle", "stitched"):
        if kind in products:
            for p in prepare(load_bundle(products[kind])):  # admits each one: C01-C19, as grading will
                (programs / f"{p.name}.mlir").write_text(p.prepared_text)
    products["programs"] = str(programs)
    record = found.describe() | {"capture": _plain(found.capture), "products": products}
    (dest / "sections.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def _program_row(name, text, part, refs, arrays, goldens, marks, conversions, refinement, section) -> dict[str, Any]:
    arguments = []
    for i, (ref, array) in enumerate(zip(refs, arrays, strict=True)):
        argument = ref[0] == cut.ARGUMENT  # a phase argument keeps its name and kind; an activation is an input
        arguments.append({"name": part.names[ref[1]] if argument else f"x{i}",
                          "kind": part.kinds[ref[1]] if argument else "input",
                          "array": np.asarray(array, order="C"), "from": part.describe_ref(ref)})  # fmt: skip
    return {"name": name, "text": text, "arguments": arguments, "goldens": goldens, "marks": len(marks),
            "conversions": conversions, "refinement": refinement, "section": section,
            "contractions": sum(1 for _ in _contractions(text))}  # fmt: skip


def _contractions(text: str):
    from merlin.compiler.frontend import ir

    for op in ir.parse(text).walk():
        if ir.integer_contraction(op):
            yield op


def _bundle(dest: Path, source: dict, found: Survey, rows: list[dict], kind: str) -> Path:
    """An ``m2m.bundle`` with ``rows``' programs; the source's recipe travels with it."""
    dest.mkdir(parents=True)
    records = []
    for row in rows:
        directory = dest / "programs" / row["name"]
        directory.mkdir(parents=True)
        (directory / "model.mlir").write_text(row["text"])
        state = {f"a{i}": a["array"] for i, a in enumerate(row["arguments"]) if a["kind"] != "input"}
        activations = {f"a{i}": a["array"] for i, a in enumerate(row["arguments"]) if a["kind"] == "input"}
        files = {"model.mlir": None}
        if activations:
            np.savez(directory / "inputs.npz", **activations)
            files["inputs.npz"] = None
        if state:
            np.savez(directory / "weights.npz", **state)
            files["weights.npz"] = None
        np.savez(directory / "outputs.npz", **{f"out{i}": g for i, g in enumerate(row["goldens"])})
        files["outputs.npz"] = None
        if row["conversions"]:
            np.savez(directory / "int8_conversions.npz", **{f"c{i}": c for i, c in enumerate(row["conversions"])})
            files["int8_conversions.npz"] = None
        arguments = [{"index": i, "name": a["name"], "kind": a["kind"], "dtype": _element(a["array"]),
                      "shape": list(a["array"].shape), "source": "inputs.npz" if a["kind"] == "input" else "weights.npz",
                      "key": f"a{i}", "target": None, "from": a["from"]} for i, a in enumerate(row["arguments"])]  # fmt: skip
        results = [{"index": i, "dtype": _element(g), "shape": list(g.shape), "golden": "outputs.npz", "key": f"out{i}"}
                   for i, g in enumerate(row["goldens"])]  # fmt: skip
        quantization = {"integer_contractions": row["contractions"], "integerized": row["contractions"],
                        "int8_conversions": row["marks"]}  # fmt: skip
        if row["conversions"]:
            quantization["int8_conversion_refinement"] = list(row["refinement"]) or [1.0] * row["marks"]
        records.append({
            "name": row["name"], "dir": f"programs/{row['name']}", "entry": "forward",
            "files": {f: {"bytes": (directory / f).stat().st_size, "sha256": file_sha256(directory / f)} for f in files},
            "arguments": arguments, "results": results, "quantization": quantization,
            "census": {"integer_contractions": row["contractions"]}, "section": row["section"],
        })  # fmt: skip
    manifest = {key: source[key] for key in ("format", "ir", "m2m", "environment", "quantization") if key in source}
    manifest |= {"schema": "m2m.bundle", "bindings": [], "programs": records,
                 "workload": {**source.get("workload", {}), "name": f"{found.workload}.{kind}"},
                 "sections": {"schema": SCHEMA, "kind": kind, "source_bundle": str(found.bundle),
                              "source_sha256": file_sha256(found.bundle / "bundle.json"),
                              "granularity": {p.program: p.granularity for p in found.partitions},
                              "occurrences": found.occurrences}}  # fmt: skip
    recipe = (source.get("quantization") or {}).get("recipe") or {}
    if recipe.get("path") and (found.bundle / recipe["path"]).is_file():
        shutil.copyfile(found.bundle / recipe["path"], dest / recipe["path"])
    (dest / "bundle.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return dest


def _element(array: np.ndarray) -> str:
    # Section archives store NumPy tensors. Several interpreter types share
    # each carrier, so reversing that table would use an arbitrary logical type.
    return numpy_element_type(np.asarray(array).dtype)

def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


# ---- the composed estimate and grading ----------------------------------------------------------------


def compose(found: Survey, cycles: dict[str, float | None]) -> dict[str, Any]:
    """Sum over signatures of ``cycles[group name]`` x multiplicity, with what it covers and leaves out."""
    graded = [g for g in found.groups if g.sections[0].outputs]
    measured = [g for g in graded if cycles.get(g.name)]
    rows = [{"group": g.name, "multiplicity": g.multiplicity, "cycles": cycles.get(g.name),
             "total": cycles[g.name] * g.multiplicity if cycles.get(g.name) else None} for g in graded]  # fmt: skip
    total = sum(r["total"] for r in rows if r["total"])
    return {"cycles": total if measured else None, "complete": len(measured) == len(graded),
            "missing": [g.name for g in graded if g not in measured], "by_group": rows,
            "coverage": cut.coverage(found.groups, found.totals, [g.signature for g in measured]),
            "glue": glue(found)}  # fmt: skip


def grade(repo: Path, bundle: Path, *, granularity: str = "auto", program: str | None = None, mode: str = "separate",
          occurrences: int = 1, fidelity: str | None = DEFAULT_FIDELITY, engine: str | None = None,
          out: Path | None = None, jobs: int | None = None, keep: bool = False, **options: Any) -> dict[str, Any]:  # fmt: skip
    """Write the products under ``out``, grade them with :func:`merlin.oot.grading.phase.qualify_phase`
    (each unique section on its own, or each phase's stitched program), and compose the estimate."""
    from merlin.oot.grading import run as execution
    from merlin.oot.grading.phase import qualify_phase

    if mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {MODES}")
    out = (out or execution.default_out(f"sections-{engine or fidelity}", 0)).resolve()
    found = survey(bundle, granularity=granularity, program=program, occurrences=occurrences)
    capture(found, stitch=mode == "stitched")
    record = write(found, out / "products")
    target = Path(record["products"]["bundle" if mode == "separate" else "stitched"])
    names = [o.name for o in found.chosen] if mode == "separate" else [f"{p}.stitched" for p in found.stitched]
    options = {**options, "fidelity": None if engine else fidelity, "engine": engine}

    def one(name: str) -> tuple[str, dict, float]:
        start = time.monotonic()
        view = _view(target, name, out / "views" / name)
        verdict = qualify_phase(repo, view, program=name, out=out / "grade" / name, keep=keep, **options)
        return name, verdict, round(time.monotonic() - start, 2)

    graded = execution.ordered(one, names, execution.jobs_for(len(names), jobs))
    checks, cycles, seconds, artifacts, metrics = [], {}, {}, [], {}
    for name, verdict, wall in graded:
        seconds[name] = wall
        artifacts += verdict.get("artifacts", [])
        metrics = verdict.get("metrics", metrics)
        for check in verdict["checks"]:
            checks.append({**check, "name": name if check["name"] == name else f"{name}/{check['name']}"})
        cycles[name] = (verdict.get("metrics") or {}).get("cycles_by_program", {}).get(name)
    by_group = {}
    for o in found.chosen:  # the first occurrence's cycles stand for its group; more occurrences check correctness
        if o.occurrence == 1:
            by_group[o.group.name] = cycles.get(o.name)
    estimate = compose(found, by_group) if mode == "separate" else _apportion(found, cycles)
    counted = execution.tally(checks)
    passed = bool(checks) and all(c["passed"] for c in checks) and found.capture.get("ok", False)
    if not found.capture.get("ok", False):
        checks.insert(0, {"name": "capture", "passed": False, "detail": json.dumps(_plain(found.capture))[:2000]})
    # The engine time the measured signatures would take at their multiplicity: the whole model's when complete,
    # else the share ``estimate.coverage.represented.work`` of it.
    extrapolated = sum(seconds.get(o.name, 0) * o.group.multiplicity for o in found.chosen
                       if o.occurrence == 1 and cycles.get(o.name))  # fmt: skip
    correct = sum(bool(c["passed"]) for c in checks)
    model = f"{found.workload}/{found.format}"
    summary = (f"{model}: {correct}/{len(checks)} {'unique sections' if mode == 'separate' else 'stitched phases'} "
               f"correct on {metrics.get('engine')}; composed estimate {estimate['cycles']} cycles "
               f"over {estimate['coverage']['represented']['macs']} of the model's MACs{execution.unmeasured(checks)}")  # fmt: skip
    return {
        "passed": passed, "summary": summary, "checks": checks, **counted, "artifacts": artifacts,
        "metrics": {"cycles": estimate["cycles"], "estimate": estimate, "cycles_by_program": cycles,
                    "seconds_by_program": seconds, "seconds": round(sum(seconds.values()), 2),
                    "extrapolated_whole_model_seconds": round(extrapolated, 1) if mode == "separate" else None,
                    "engine": metrics.get("engine"), "fidelity": metrics.get("fidelity"),
                    "engine_build": metrics.get("engine_build")},
        "mode": mode, "sections": record, "out": str(out),
    }  # fmt: skip


def _view(bundle: Path, name: str, dest: Path) -> Path:
    """A one-program bundle with local hard links where possible, so grading hashes and prepares only that program."""
    manifest = json.loads((bundle / "bundle.json").read_text())
    (record,) = [p for p in manifest["programs"] if p["name"] == name]
    directory = dest / record["dir"]
    directory.mkdir(parents=True)
    for file in record["files"]:
        cache.link((bundle / record["dir"] / file).resolve(), directory / file)
    recipe = (manifest.get("quantization") or {}).get("recipe") or {}
    if recipe.get("path") and (bundle / recipe["path"]).is_file():
        cache.link((bundle / recipe["path"]).resolve(), dest / recipe["path"])
    (dest / "bundle.json").write_text(json.dumps({**manifest, "programs": [record]}, indent=1) + "\n")
    return dest


def _apportion(found: Survey, cycles: dict[str, float | None]) -> dict[str, Any]:
    """A stitched run times every unique section of a phase together: the model's cycles are its cycles
    scaled by the phase's work over the work of the sections it ran (an apportionment, not a measurement)."""
    total, measured = 0.0, []
    for program, value in cycles.items():
        part = found.partition(program.removesuffix(".stitched"))
        ran = sum(s.work for s in part.sections if s.name in found.stitched[part.program]["sections"])
        if value and ran:
            total += value * part.totals["work"] / ran
            measured.append(part.program)
    signatures = [s.signature for p in found.partitions if p.program in measured for s in p.sections]
    return {"cycles": round(total) if measured else None, "method": "stitched cycles x phase work / stitched work",
            "complete": len(measured) == len(found.stitched), "by_phase": cycles,
            "coverage": cut.coverage(found.groups, found.totals, signatures), "glue": glue(found)}  # fmt: skip


# ---- merlin oot sections ------------------------------------------------------------------------------


def _list(args) -> int:
    found = survey(args.bundle, granularity=args.granularity, program=args.program, occurrences=args.occurrences)
    record = found.describe()
    if args.write:
        capture(found)
        record = write(found, args.write)
    if args.json:
        print(json.dumps(record, indent=1))
        return 0
    names = {g.signature: g.name for g in found.groups}
    multiplicity = {g.signature: g.multiplicity for g in found.groups}
    print(f"{'program':<14} {'#':>3} {'section':<44} {'ops':>5} {'macs':>13} {'x':>3}  group")
    for part in found.partitions:
        for s in part.sections:
            print(f"{part.program[:14]:<14} {s.index:>3} {s.name[:44]:<44} {len(s.ops):>5} {s.macs:>13} "
                  f"{multiplicity[s.signature]:>3}  {names[s.signature]}{'' if s.outputs else '  (dead)'}")  # fmt: skip
    cover = record["coverage"]
    print(f"\n{record['sections']} sections, {record['unique']} unique signatures; one of each executes "
          f"{cover['executed']['macs']:.1%} of the MACs, {cover['executed']['ops']:.1%} of the ops "
          f"(projected grading-time saving {cover['projected_saving']:.1%})")  # fmt: skip
    if args.write:
        print(f"capture {'ok' if record['capture']['ok'] else 'FAILED'}; wrote {args.write}")
    return 0 if not args.write or record["capture"]["ok"] else 1


def _grade(args) -> int:
    from merlin.oot import cli
    from merlin.oot.grading import run as execution

    try:
        result = grade(args.repo.resolve(), args.bundle.resolve(), granularity=args.granularity,
                       program=args.program, mode="stitched" if args.stitched else "separate",
                       occurrences=args.occurrences, out=args.out, jobs=args.jobs, keep=args.keep,
                       timeout_s=args.timeout, isa=args.isa, sandbox=args.sandbox,
                       **{k: v for k, v in cli._simulator(args).items()})  # fmt: skip
    except (execution.ToolsMissing, OSError, ValueError) as exc:
        if args.verdict:
            print(f"error: {exc}", flush=True)
            return 2
        raise
    if args.verdict or args.json:
        print(json.dumps(_plain(result)) if args.verdict else json.dumps(_plain(result), indent=1))
        return 0 if args.verdict or result["passed"] else 1
    for check in result["checks"]:
        print(f"{'ok  ' if check['passed'] else 'none' if check['passed'] is None else 'FAIL'} {check['name']}: {check.get('detail', '')[:160]}")
    estimate = result["metrics"]["estimate"]
    print(f"\n{result['summary']}")
    print(f"glue: {json.dumps(estimate['glue'])}")
    print(f"wall {result['metrics']['seconds']} s; whole model extrapolated "
          f"{result['metrics']['extrapolated_whole_model_seconds']} s; out {result['out']}")  # fmt: skip
    return 0 if result["passed"] else 1


def _sections(args) -> int:
    from merlin.oot import cli

    words = list(args.words)
    if words and words[0] == "grade":
        if len(words) > 3:
            raise SystemExit("usage: merlin oot sections grade [REPO [BUNDLE]] [options]")
        # As a grader tier: REPO defaults to $MERLIN_LOOP_WORKSPACE, BUNDLE to --bundle-env's variable.
        args.repo = cli._repo(argparse.Namespace(repo=Path(words[1]) if len(words) > 1 else None))
        args.bundle = Path(words[2]) if len(words) > 2 else None
        found = cli.model_bundle(args)
        if not found:
            print(f"error: no model bundle: pass BUNDLE or set {args.bundle_env or cli.QUALIFY_BUNDLE}", flush=True)
            return 2
        args.bundle = Path(found)
        return _grade(args)
    if len(words) != 1:
        raise SystemExit("usage: merlin oot sections BUNDLE [options] | merlin oot sections grade REPO BUNDLE")
    args.bundle = Path(words[0])
    return _list(args)


def register(commands) -> None:
    """``merlin oot sections``: list a model's sections and write their products, or grade them."""
    from merlin.oot import cli

    se = commands.add_parser("sections", help="a model's sections, signatures and multiplicity; grade the unique ones",
                             description="merlin oot sections BUNDLE [--write DIR]  |  "
                                         "merlin oot sections grade REPO BUNDLE [--stitched]")  # fmt: skip
    se.add_argument("words", nargs="+", metavar="BUNDLE | grade [REPO [BUNDLE]]")
    se.add_argument("--bundle-env", metavar="NAME", help="grade without BUNDLE: the variable naming the bundle "
                    f"(environment or .env; default {cli.QUALIFY_BUNDLE}); without REPO, $MERLIN_LOOP_WORKSPACE")  # fmt: skip
    se.add_argument("--granularity", choices=cut.GRANULARITIES, default="auto",
                    help="block: model2MLIR's module provenance; op: one section per contraction; cut: dataflow "
                    "cuts where the fewest values are live; auto: block, else cut (default)")  # fmt: skip
    se.add_argument("--program", help="one program (phase) of the bundle (default: all)")
    se.add_argument("--occurrences", type=int, default=1,
                    help="occurrences of each signature to capture and grade (default 1; 2 checks a second set "
                    "of weights)")  # fmt: skip
    se.add_argument("--json", action="store_true", help="print the record as JSON")
    se.add_argument("--write", type=Path, metavar="DIR", help="capture operands and write the products to DIR")
    cli._simulator_options(se, DEFAULT_FIDELITY)
    se.add_argument("--stitched", action="store_true", help="grade: one stitched program per phase instead of "
                    "each unique section on its own")  # fmt: skip
    se.add_argument("--out", type=Path, help="grade: where products and ELFs go (default: a run directory)")
    se.add_argument("--jobs", type=int, help=cli.JOBS_HELP)
    se.add_argument("--timeout", type=float, default=1800.0, help="grade: seconds per compile and per engine run")
    se.add_argument("--isa", help="spike --isa (e.g. rv64gcv for vector code)")
    se.add_argument("--sandbox", action="store_true", help="compile under bubblewrap ($MERLIN_LOOP_DENY hidden)")
    se.add_argument("--keep", action="store_true", help="grade: keep every section's ELF and captured bytes")
    se.add_argument("--verdict", action="store_true", help="grade: print a grading verdict (JSON)")
    se.set_defaults(func=_sections)


__all__ = ["DEFAULT_FIDELITY", "MODES", "Occurrence", "SCHEMA", "Survey", "capture", "compose", "glue", "grade",
           "register", "survey", "write"]

