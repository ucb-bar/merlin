"""Draw fresh compiler inputs and independent ISA state probes against a frozen compiler tree."""

import argparse
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from merlin.common.cache import tree_digest
from merlin.common.digest import write_pretty_json
from merlin.contracts import load_design
from merlin.oot.grading.probe import eval_seed, probe
from merlin.oot.repository.manifest import load
from merlin.testgen.qualification.state import generate


def check(spec, repository, digest, out, *, count, seed=None):
    """Refuse drift before drawing and after compilation. Never execute a driver outside the jail."""
    if count < 1 or not repository.is_dir() or tree_digest(repository) != digest:
        raise ValueError("expected a positive draw count and the frozen compiler tree digest")
    design = load_design(spec)
    if load(repository).target != design.name:
        raise ValueError("compiler targets a different design")
    out.mkdir(parents=True)
    seed = eval_seed(seed)
    state = generate(design, seed=seed, count=count)
    write_pretty_json(out / "settings.json", state)
    with TemporaryDirectory(prefix="frozen-compiler-") as directory:
        snapshot = copytree(repository, Path(directory) / "compiler", symlinks=True)
        if tree_digest(snapshot) != digest:
            raise ValueError("compiler snapshot differs from the frozen tree")
        result = probe(snapshot, count=count, seed=seed, design=spec.resolve(), sandbox=True, deny=(out,))
    if tree_digest(repository) != digest or load_design(spec).sha256 != design.sha256:
        raise ValueError("compiler or design changed during the probe")
    receipt = {"compiler_tree_sha256": digest, "design_sha256": design.sha256, "compilation": result.to_dict(),
               "compiled": result.passed, "device_execution": "unmeasured"}
    write_pretty_json(out / "compiler.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    result = check(args.spec, args.compiler, args.digest, args.out, count=args.count, seed=args.seed)
    print(f"compiled={result['compiled']} seed={result['compilation']['seed']}")
    return int(not result["compiled"])


if __name__ == "__main__":
    raise SystemExit(main())
