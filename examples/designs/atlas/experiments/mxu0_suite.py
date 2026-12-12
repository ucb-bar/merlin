"""Select generated PyTorch MXU0 workloads for an Atlas OOT compiler's functional tier."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from penguin_capsules import DESIGN, MAPPING

from merlin.common.digest import write_pretty_json
from merlin.contracts import load_design
from merlin.oot.grading.atlas_capsule import suite_hashes
from merlin.testgen.capsules.floating import capture_finite_cases


def prepare(
    out: Path, *, seed: int = 11, split: int | None = None, tail_mnk=None
) -> dict:
    """Freeze applicable cases and independent goldens without invoking a backend."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    design = load_design(DESIGN / "spec")
    if seed < 0:
        raise ValueError("expected a nonnegative seed")
    if split is None:
        split = design.software["mappings"][MAPPING]["tile"][0] // 2
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        root = Path(scratch) / "suite"
        folders = {
            name: root / name
            for name in ("basic", "tail", "rounding", "shared", "distinct")
        }
        origins = capture_finite_cases(
            design, MAPPING, folders, seed=seed, split=split, tail_mnk=tail_mnk
        )
        manifest = {
            "schema": "merlin.atlas.mxu0_suite.v3",
            "design_sha256": design.sha256,
            "seed": seed,
            "split": split,
            "origins": origins,
            "cases": suite_hashes(root, origins),
        }
        write_pretty_json(root / "suite.json", manifest)
        root.rename(out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--split", type=int)
    args = parser.parse_args()
    prepare(args.out, seed=args.seed, split=args.split)
