"""Headless Atlas variant of notebooks 02 (experiment prep) and 04 (fusion and dispatches).

Run from the Merlin checkout with the model2MLIR/TorchAO interpreter, for example:

    PYTHONPATH=src:$M2M ATEN_CPU_CAPABILITY=default $F \
        examples/designs/atlas/experiments/first_case_flow.py out/scratch/atlas-first-case/flow

Each step records its command, exit status and a short result in OUT/summary.json. A step
that Merlin refuses for Atlas (for example the integer-only `design generate`) is recorded
with its message rather than stopping the run. RTL facts are not extracted here.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SPEC = ROOT / "examples/designs/atlas/spec"


def _cli(summary, out, name, *args, env=None):
    command = [sys.executable, "-m", "merlin.cli", *map(str, args)]
    done = subprocess.run(command, cwd=ROOT, env={**os.environ, **(env or {})}, text=True, capture_output=True)
    (out / f"{name}.log").write_text(done.stdout + done.stderr)
    lines = [line for line in (done.stdout + done.stderr).splitlines() if "Warning" not in line and line.strip()]
    summary[name] = {"command": " ".join(command[1:]), "exit": done.returncode, "tail": lines[-3:]}
    return done


def _pytest(summary, out, name, *paths, env=None):
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--disable-warnings", *map(str, paths)]
    done = subprocess.run(command, cwd=ROOT, env={**os.environ, **(env or {})}, text=True, capture_output=True)
    (out / f"{name}.log").write_text(done.stdout + done.stderr)
    summary[name] = {"command": " ".join(command[1:]), "exit": done.returncode, "tail": done.stdout.strip().splitlines()[-1:]}


def prepare(out, summary):
    spec = out / "exported-spec"
    _cli(summary, out, "export", "design", "export", SPEC, "--out", spec)
    oot = out / "atlas-oot"
    _cli(summary, out, "oot-new", "oot", "new", oot, "--target", "atlas", "--flavor", "xdsl", "--levels", "tile,isa",
         "--design", spec, "--input", "merlin.prepared")
    _cli(summary, out, "oot-check", "oot", "check", oot, "--design", spec)
    _cli(summary, out, "generate-golden", "design", "generate", spec, "--case", "declared_workload", "--out", out / "reference")
    _pytest(summary, out, "dialect-tests", oot / "tests/machine", oot / "tests/tile")
    capsule_env = {"MERLIN_DESIGN_SPEC": str(spec)}
    _cli(summary, out, "capsules", "design", "capsules", spec, "--oot", oot, env=capsule_env)
    index = oot / "tests/capsules/index.json"
    if index.is_file():
        record = json.loads(index.read_text())
        summary["capsules"]["programs"] = [p["directory"] for p in record["programs"]]
        summary["capsules"]["certificates"] = len(record["proofs"])
        summary["capsules"]["finite_step"] = record["finite_step"]["status"] if record["finite_step"] else None
        _pytest(summary, out, "capsule-tests", oot / "tests/capsules", env=capsule_env)


def fusion_and_dispatch(out, summary):
    import numpy as np

    from merlin.compiler.discovery import discover
    from merlin.compiler.pipeline import lower, write
    from merlin.contracts import load_design
    from merlin.testgen.quantization.floating import capture
    from merlin.verification import reference

    design = load_design(SPEC)
    per_step = next(m for m in design.software["mappings"]
                    if design.reduction_policy(m).get("reduction_cadence") == "per_step")
    capture(design, per_step, out / "float-capture")
    source = (out / "float-capture/program.mlir").read_text()
    found = discover(design, source)
    (out / "float-candidates.json").write_text(json.dumps(found, indent=1) + "\n")
    tags = [f"static_offsets = array<i64: 0, {i}>" for i in (1, 2)]
    mutated = source.replace(tags[0], "@SWAP@").replace(tags[1], tags[0]).replace("@SWAP@", tags[1])
    (out / "float-reordered.mlir").write_text(mutated)
    refused = discover(design, mutated)
    m, n, k = design.software["mappings"][per_step]["tile"]
    lhs, rhs = np.zeros((m, k), np.float32), np.zeros((n, k), np.float32)
    lhs[0, :3], rhs[0, :3] = (16, 1, 16), (16, 1, -16)
    words = [int(np.asarray(reference.evaluate(reference.parse(text), [lhs, rhs])[2]).view(np.uint16)[0, 0])
             for text in (source, mutated)]
    summary["fusion"] = {
        "mapping": per_step,
        "regions": len(found["regions"]),
        "conditional_candidates": [{key: c[key] for key in ("rule", "mapping", "k", "status")}
                                   for c in found.get("conditional_candidates", ())],
        "reordered_conditional_candidates": len(refused.get("conditional_candidates", ())),
        "products_256_1_minus256": {"source_bf16": hex(words[0]), "reordered_bf16": hex(words[1])},
    }
    summary["dispatch"] = {}
    for bundle in ("int8", "fp32"):
        plan = {"schema": "merlin.plan", "placement": {"units": [design.name], "automatic": {}}}
        lowered = lower(ROOT / "tests/fixtures/frontend" / bundle, [design], plan, check_level="each")
        write(lowered, out / f"lower-{bundle}", plan)
        (program,) = lowered
        summary["dispatch"][bundle] = {
            "check": program.record["check"]["final"]["ok"],
            "search": program.dispatch_search["status"] if program.dispatch_search else None,
            "sites": {s["site"]: [a["unit"] for a in s["alternatives"]] for s in program.placement["sites"]},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    prepare(out, summary)
    fusion_and_dispatch(out, summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
