"""Prepare a private Atlas experiment directory without starting an agent."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from grader.grade import MAPPING, PUBLIC_SEED, operands

from merlin.contracts import load_design
from merlin.oot.engines import build, declarations
from merlin.testgen.support.generate import _probe

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parents[1]


def prepare(out, facts):
    """Use the tutorial snapshot, starter and support probe with a single physical product."""
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    for name in ("instructions.md", "task.md", "run.json"):
        shutil.copyfile(HERE / name, out / name)
    for name in ("grader", "sims", "facts"):
        (out / name).mkdir()
    shutil.copyfile(HERE / "grader/grade.py", out / "grader/grade.py")
    shutil.copyfile(ATLAS / "sims/functional.json", out / "sims/functional.json")
    shutil.copyfile(ATLAS / "cca.json", out / "cca.json")
    shutil.copyfile(facts / "facts.json", out / "facts/facts.json")
    engine = build(declarations.option(out / "sims", "penguin-functional"))
    declarations.check(engine, None)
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
                      "run": str(out / "run.json")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--facts", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.out.resolve(), args.facts.resolve())
