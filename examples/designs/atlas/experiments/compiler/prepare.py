"""Prepare a private Atlas experiment directory without starting an agent."""

import argparse
import json
import secrets
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from grader.grade import MAPPING, PUBLIC_SEED, operands

from merlin.contracts import load_design
from merlin.oot import designs
from merlin.oot.engines import build, declarations
from merlin.oot.engines.setup import write_env
from merlin.testgen.support.generate import _probe

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parents[1]


def staged_config(functional):
    """Add Gemmini's optimization stages to the same functional task and regression gates."""
    gates = [tier["name"] for tier in functional["grader"]["tiers"]]
    command = {"cwd": "grader", "timeout_s": 1800, "argv": ["{python}", "speed.py"]}
    tiers = [
        *functional["grader"]["tiers"],
        dict(command, name="rtl-admit", final=True, argv=[*command["argv"], "--admit"]),
        dict(command, name="rtl-speed", measure=True),
        dict(command, name="rtl-confirm", final=True, argv=[*command["argv"], "--confirm"]),
    ]
    return {**functional, "name": "atlas-mxu0-staged", "grader": {**functional["grader"], "tiers": tiers},
            "stages": [
                {"name": "functional", "tiers": gates, "confirm": ["rtl-admit"], "budget": {"max_rounds": 4}},
                {"name": "performance", "tiers": [*gates, "rtl-speed"], "confirm": ["rtl-confirm"],
                 "objective": {"tier": "rtl-speed", "metric": "speedup", "min_gain": 0.02},
                 "arms": 3, "generations": 3, "integration": True, "repair": {"max_rounds": 2},
                 "focus": ["Data movement and tiling: reduce DMA traffic and reuse operands within the admitted product.",
                           "Scheduling and synchronization: overlap independent work and remove redundant waits.",
                           "Fusion and residency: keep operands and accumulators resident within legal boundaries."],
                 "experiment": {"feedback_level": "profile"},
                 "budget": {"max_rounds": 8, "plateau_rounds": 3}},
            ]}


def prepare(out, facts):
    """Use the tutorial snapshot, starter and support probe with a single physical product."""
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    for name in ("instructions.md", "task.md", "run.json"):
        shutil.copyfile(HERE / name, out / name)
    for name in ("grader", "sims", "facts"):
        (out / name).mkdir()
    for name in ("grade.py", "speed.py", "mxu0_host.c"):
        shutil.copyfile(HERE / "grader" / name, out / "grader" / name)
    seeds = {tier: secrets.randbits(63) + 1 for tier in ("admit", "confirm")}
    (out / "grader/held-out.json").write_text(json.dumps(seeds) + "\n")
    for name in ("functional.json", "cycle-accurate.json"):
        shutil.copyfile(ATLAS / "sims" / name, out / "sims" / name)
    functional = json.loads((out / "run.json").read_text())
    (out / "staged.json").write_text(json.dumps(staged_config(functional), indent=2) + "\n")
    shutil.copyfile(ATLAS / "cca.json", out / "cca.json")
    shutil.copyfile(facts / "facts.json", out / "facts/facts.json")
    # The public-check broker can start without the operator's simulator environment.
    penguin = declarations.option(out / "sims", "penguin-functional")
    write_env(out / ".env", {key: str(Path(value).resolve()) for key in penguin.variables()
                             if (value := designs.env(key, ATLAS))})
    declarations.check(build(penguin), None)
    spec, starter = out / "spec", out / "starter"
    cli = [sys.executable, "-m", "merlin.cli"]
    subprocess.run([*cli, "design", "export", ATLAS / "spec", "--out", spec], check=True)
    with (out / "inspection.json").open("w") as report:
        subprocess.run([*cli, "design", "inspect", spec, "--facts", out / "facts"], stdout=report, check=True)
    subprocess.run([*cli, "oot", "new", starter, "--target", "atlas", "--flavor", "xdsl",
                    "--levels", "tile,isa", "--output", "encoded_isa", "--design", spec], check=True)
    subprocess.run([*cli, "oot", "check", starter, "--design", spec], check=True)
    design = load_design(spec)
    mapping = design.software["mappings"][MAPPING]
    m, n, k = mapping["tile"]
    a, b = operands(design, PUBLIC_SEED)
    public = out / "public"
    public.mkdir()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        row = _probe(root, design, MAPPING, "ordered-fp8", False, (m, k, n), False,
                     "ordered", mapping["result"]["application"]["dtype"], 0, seed=PUBLIC_SEED)
        if row["status"] != "checked" or not any(p["mapping"] == MAPPING for p in row["matrices"]):
            raise ValueError(f"ordered product did not pass capture and discovery: {row['status']} {row.get('reason', '')}")
        case = root / row["directory"]
        with np.load(case / "tensors.npz", allow_pickle=False) as tensors:
            np.testing.assert_array_equal(tensors["arg0"], a, strict=True)
            np.testing.assert_array_equal(tensors["arg1"], b, strict=True)
        for name in ("program.mlir", "program.pt2", "candidates.json", "dispatch-search.json", row["virtual_plan"]):
            shutil.copyfile(case / name, public / name)
    (public / "a.bin").write_bytes(a.tobytes())
    (public / "w.bin").write_bytes(b.T.tobytes())
    print(json.dumps({"design_sha256": design.sha256, "program_sha256": row["mlir_sha256"],
                      "run": str(out / "run.json"), "staged": str(out / "staged.json")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--facts", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.out.resolve(), args.facts.resolve())
