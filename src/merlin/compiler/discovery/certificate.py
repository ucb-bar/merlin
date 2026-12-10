"""Instantiate pinned lean-mlir SSA rewrites on the guarded e-graph alternatives."""

import hashlib
import os
import shutil
import subprocess
from importlib.resources import files
from pathlib import Path

LEAN_MLIR_REVISION = "b8c4a771319a044854a4bbb49b8821381ef86ff8"
PROOFS = files("merlin.compiler.discovery") / "proofs"
# Biased E4M3 operand exponents assumed by FiniteOperand.lean (admissible), Quantization.lean
# (finiteE4m3) and FiniteStep.smt2 (IEEE (_ FloatingPoint 4 4) operands). Another declared
# operand domain needs those artifacts generalized first. Until then the Lean emitters refuse
# it, and capsule generation stops at quantization_certificate before emitting FiniteStep.smt2.
PROVED_E4M3_EXPONENTS = (1, 14)


def _order(stages):
    names = {"lower": ".lower", "upper": ".upper", "round_even": ".roundEven"}
    return "[" + ", ".join(names[s] for s in stages) + "]"


def _readout_terms(report):
    for i, region in enumerate(report["regions"]):
        lo, hi = region["bounds"]
        source = _order(region["source_order"])
        for j, order in enumerate(region["orders"]):
            name = f"region{i}_member{j}"
            yield (f"def {name} := Merlin.EqSat.SSA.readoutRewrite ({lo}) ({hi}) "
                   f"{source} {_order(order)} (by decide) (by decide)\n#print axioms {name}")


def _row_terms(report):
    rows, cols, depth = report["tile_mnk"]
    operand, result = report["operand_bits"], report["result_bits"]
    for i, ((left, nleft), (right, nright)) in enumerate(report["row_ranges"]):
        name = f"packedRows{i}"
        yield (f"def {name} (step : BitVec {result} → BitVec {operand} → BitVec {operand} → BitVec {result}) "
               f"(zero : BitVec {result}) :=\n"
               f"  TileRows.rowsRewrite (a := {rows}) (b := {rows}) "
               f"⟨{depth}, {cols}, {operand}, {result}, step, zero⟩ "
               f"{left} {nleft} {right} {nright} (by decide) (by decide)\n#print axioms {name}")


def _patch_terms(report):
    for i, region in enumerate(report["regions"]):
        _, channels, height, width = region["input_nchw"]
        _, _, kh, kw = region["filter_oihw"]
        oh, ow = region["output_hw"]
        top, left = region["padding_offset"]
        name = f"paddedWindow{i}"
        yield (f"def {name} {{Acc A B : Type}} (step : Acc → A → B → Acc) (init : Acc) "
               f"(zero : A) (image : Nat → Nat → Nat → A) (weight : Nat × Nat × Nat → B) "
               f"(y : Fin {oh}) (x : Fin {ow}) :=\n"
               f"  paddedNCHW {kh} {kw} {channels} (by decide) step init zero image weight "
               f"{height} {width} {oh} {ow} 1 1 1 1 {top} {left} y x\n#print axioms {name}")


def certificate(report):
    profile = report["kind"]
    extra, terms = {"readout": (["Readout.lean"], _readout_terms), "row_pack": (["TileRows.lean"], _row_terms),
                    "padded-dot": ([], _patch_terms)}[profile]
    return projected_certificate(["MerlinEqSat.lean", *extra], terms(report))


def projected_certificate(sources, terms, *, open_namespace="Merlin.EqSat"):
    # Emit a single portable certificate whose only external import is the pinned library.
    imports = []
    body = []
    modules = {Path(file).name for file in sources}
    for file in sources:
        source = file if isinstance(file, Path) else PROOFS / file
        for line in source.read_text().splitlines():
            if line.startswith("import "):
                if line.removeprefix("import ") + ".lean" not in modules and line not in imports:
                    imports.append(line)
            else:
                body.append(line)
    body.extend(["namespace Merlin.Replay", f"open {open_namespace}"])
    body.extend(terms)
    body.append("end Merlin.Replay")
    return "\n".join([*imports, "", *body, ""])


def check_certificate(path, project, lake):
    project = project.resolve()
    proc = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"], capture_output=True, text=True)
    if proc.returncode or proc.stdout.strip() != LEAN_MLIR_REVISION:
        raise ValueError(f"expected lean-mlir revision {LEAN_MLIR_REVISION}")
    executable = shutil.which(lake)
    if executable is None:
        raise ValueError(f"Lake executable unavailable: {lake}")
    executable = os.path.abspath(executable)
    env = {**os.environ, "PATH": os.path.dirname(executable) + os.pathsep + os.environ["PATH"]}
    run = subprocess.run([executable, "env", "lean", "-DwarningAsError=true", str(path.resolve())],
                         cwd=project / "LeanMLIR", env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    printed = set()
    for line in run.stdout.splitlines():
        _, marker, details = line.partition("'Merlin.Replay.")
        name, quote, report = details.partition("' ")
        if not marker or not quote or not name.isidentifier():
            continue
        if report == "does not depend on any axioms":
            printed.add(name)
        elif report.startswith("depends on axioms: [") and report.endswith("]"):
            axioms = report.removeprefix("depends on axioms: [").removesuffix("]")
            if set(axioms.split(", ")) - allowed:
                raise ValueError(f"unexpected Lean axioms for {name}: {axioms}")
            printed.add(name)
    prefix = "#print axioms "
    expected = {line.removeprefix(prefix) for line in path.read_text().splitlines() if line.startswith(prefix)}
    if run.returncode or not printed or printed != expected:
        raise ValueError("Lean certificate failed:\n" + run.stdout[-3500:])
    path.with_suffix(".log").write_text(run.stdout)
    return {"status": "kernel_checked", "lean_mlir_revision": LEAN_MLIR_REVISION,
            "certificate_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "scope": "projected region equations", "checked_definitions": sorted(printed)}


def write_certificate(report, directory, lean_project=None, lake="lake"):
    proof = directory / "Certificate.lean"
    proof.write_text(certificate(report))
    if lean_project is None:
        return {"status": "emitted", "certificate_sha256": hashlib.sha256(proof.read_bytes()).hexdigest()}
    return check_certificate(proof, Path(lean_project), lake)
