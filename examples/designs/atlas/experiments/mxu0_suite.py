"""Generate five PyTorch MXU0 workloads for an Atlas OOT compiler's functional tier."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from penguin_capsules import DESIGN, MAPPING, cases, check_boundary

from merlin.common.digest import write_pretty_json
from merlin.contracts import load_design
from merlin.oot.grading.atlas_capsule import suite_hashes
from merlin.testgen.quantization.floating import capture
from merlin.testgen.quantization.row_pair import capture_rows
from merlin.testgen.quantization.tail import capture_tail


def prepare(out: Path, *, seed: int = 11, split: int = 16) -> dict:
    """Freeze five input programs and independent goldens without invoking a backend."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    design = load_design(DESIGN / "spec")
    rows = design.software["mappings"][MAPPING]["tile"][0]
    if seed < 0 or not 0 < split < rows:
        raise ValueError(
            f"expected a nonnegative seed and a split between 1 and {rows - 1}"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        root = Path(scratch) / "suite"
        for name, logical in cases(seed, pad_tail=False):
            folder = root / name
            if name == "tail":
                capture_tail(design, MAPPING, folder, *logical)
            else:
                capture(design, MAPPING, folder, logical_inputs=logical, seed=seed)
            with np.load(folder / "tensors.npz", allow_pickle=False) as data:
                check_boundary(name, logical, data["result_bf16"])
        for name, shared in (("shared", True), ("distinct", False)):
            capture_rows(
                design,
                MAPPING,
                root / name,
                shared_weights=shared,
                seed=seed,
                split=split,
            )
        manifest = {
            "schema": "merlin.atlas.mxu0_suite.v2",
            "design_sha256": design.sha256,
            "seed": seed,
            "split": split,
            "cases": suite_hashes(root),
        }
        write_pretty_json(root / "suite.json", manifest)
        root.rename(out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--split", type=int, default=16)
    args = parser.parse_args()
    prepare(args.out, seed=args.seed, split=args.split)
