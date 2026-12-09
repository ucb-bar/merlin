"""Load saved deployed PyTorch exports or explicitly reconstruct an older capture."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from shutil import ignore_patterns

from merlin.common import cache
from merlin.common.digest import sha256_file, write_pretty_json


def exports_from_capture(bundle):
    """Use only exports declared and verified by the admitted bundle."""
    return {program.name: program.directory / "source.pt2" for program in bundle.programs
            if "source.pt2" in program.record["files"]}


def saved_export(program):
    """Find the PyTorch export pinned by a captured phase or a packaged case."""
    for name in ("source.pt2", "program.pt2"):
        if name in program.record["files"]:
            return program.directory / name
    raise ValueError(f"{program.name}: no saved PyTorch export in the bundle. Capture with m2m --keep-exports.")


def recover_source_exports(bundle, destination, *, source_workload, revision_files=()):
    """Re-export an earlier capture's declared recipe and parameters using pinned local assets."""
    import m2m
    import torch
    from m2m.capture import quantize_program
    from m2m.export import export_module
    from m2m.quantize import load_recipe
    from m2m.workload import load_workload

    destination = Path(destination)
    workload = load_workload(source_workload)
    source = bundle.manifest["workload"]
    if workload.name != bundle.workload:
        raise ValueError("reconstruction source workload differs from the captured application")
    if torch.backends.cpu.get_cpu_capability().lower() != bundle.manifest["environment"]["cpu_capability"]:
        raise ValueError("set ATEN_CPU_CAPABILITY to the captured CPU profile")
    if bundle.bindings:
        raise ValueError("reconstruct bound phases with m2m capture --keep-exports")
    workload = replace(workload, params=source["params"], seed=source["seed"])
    built = workload.build()
    if [stage.name for stage in built] != [stage.name for stage in bundle.programs]:
        raise ValueError("reconstructed workload phase names differ from the capture")
    destination.mkdir(parents=True)
    outputs = {}
    recipe = bundle.path / "recipe.json"
    for stage in built:
        module = stage.module
        if bundle.format == "int8":
            deployed, _, _, _ = quantize_program(stage, load_recipe(recipe))
            if deployed is not None:
                module = deployed
        path = destination / f"{stage.name}.pt2"
        torch.export.save(export_module(module, stage.inputs), path)
        outputs[stage.name] = path
    files = [workload.root / "workload.toml", workload.root / (workload.entry.split(":")[0] + ".py")]
    files += [Path(value) for value in source["params"].values()
              if isinstance(value, str) and Path(value).is_absolute() and Path(value).is_file()]
    files += [Path(path) for path in revision_files]
    if recipe.is_file():
        files.append(recipe)
    write_pretty_json(destination / "source.json", {
        "bundle_sha256": sha256_file(bundle.path / "bundle.json"),
        "model2mlir_sha256": cache.tree_digest(Path(m2m.__file__).resolve().parent,
                                              ignore=ignore_patterns("__pycache__")),
        "torch": str(torch.__version__),
        "files": [{"name": path.name, "sha256": sha256_file(path)} for path in files],
        "exports": {name: {"file": path.name, "sha256": sha256_file(path)} for name, path in outputs.items()},
    })
    return outputs


def main():
    import argparse
    import torch
    from merlin.api import load_bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workload", required=True, help="local model2MLIR workload path or declared identifier")
    parser.add_argument("--asset", action="append", default=[], type=Path,
                        help="pin an external checkpoint used by the workload")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    recover_source_exports(load_bundle(args.bundle), args.destination,
                           source_workload=args.workload, revision_files=args.asset)


if __name__ == "__main__":
    main()
