"""Export the source and operands of a development test bundle for all study arms."""

import argparse
import json
import shutil
from pathlib import Path

from merlin.api import load_bundle, prepare
from merlin.common.digest import sha256_file, write_pretty_json

INDEX = "public-tests.json"
SCHEMA = "merlin.public_tests.v1"
CAPTURE_FILES = ("program.py", "program.pt2", "inputs.npz")


def _publish_export(source: Path, destination: Path) -> None:
    """Remove build-machine paths from a trusted capture before sharing it."""
    import torch

    program = torch.export.load(source)
    for module in program.graph_module.modules():
        if isinstance(module, torch.fx.GraphModule):
            for node in module.graph.nodes:
                node.meta.pop("stack_trace", None)
    torch.export.save(program, destination)


def _write_bundle(bundle: Path, destination: Path) -> None:
    loaded = load_bundle(bundle)
    records = {row["name"]: row for row in json.loads((bundle / "bundle.json").read_text())["programs"]}
    for program in prepare(loaded):
        if program.name in {"", ".", ".."} or Path(program.name).name != program.name:
            raise ValueError(f"invalid public test name {program.name!r}")
        directory = destination / program.name
        if directory.exists():
            raise ValueError(f"duplicate public test name {program.name!r}")
        directory.mkdir()
        (directory / "input.mlir").write_text(program.prepared_text)
        row = records[program.name]
        source = bundle / row["dir"]
        for name in CAPTURE_FILES:
            if name not in row["files"]:
                continue
            if name == "program.pt2":
                _publish_export(source / name, directory / name)
            else:
                shutil.copyfile(source / name, directory / name)


def publish(bundle: Path, destination: Path, design: Path | None = None, *, extra_bundles=()) -> None:
    """Publish disjoint public programs together, with optional design-derived layers."""
    destination.mkdir(parents=True)
    files = {}
    for source in (bundle, *extra_bundles):
        _write_bundle(source, destination)
    for layer in _layers(design) if design is not None else ():
        (destination / layer.name).mkdir()
        (destination / layer.name / "input.mlir").write_text(layer.text)
    for file in sorted(destination.glob("*/*")):
        files[file.relative_to(destination).as_posix()] = sha256_file(file)
    write_pretty_json(destination / INDEX, {"schema": SCHEMA, "files": files})


def _layers(design: Path):
    from merlin.contracts import load_design
    from merlin.oot.grading.families import layer_forms
    from merlin.oot.grading.probe import draw

    loaded = load_design(design)
    count = len(layer_forms(loaded))
    if not count:
        return []
    return draw(count, 0, kinds=("layer",), max_dim=40, unit=loaded.name, design=design)


def validate(source: Path) -> dict[str, str]:
    record = json.loads((source / INDEX).read_text())
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise ValueError("expected a public test index")
    files = record.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("public test index has no files")
    for name, digest in files.items():
        relative = Path(name)
        path = (source / relative).resolve(strict=True)
        if (len(relative.parts) != 2 or relative.parts[0] == ".." or relative.is_absolute()
                or relative.name not in {"input.mlir", *CAPTURE_FILES}
                or not path.is_relative_to(source.resolve()) or sha256_file(path) != digest):
            raise ValueError(f"invalid public test file {name!r}")
    return files


def install(source: Path, destination: Path) -> None:
    files = validate(source)
    destination.mkdir(parents=True)
    for name in files:
        file = destination / name
        file.parent.mkdir(exist_ok=True)
        shutil.copyfile(source / name, file)
    shutil.copyfile(source / INDEX, destination / INDEX)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--design", type=Path, help="also publish one layer for every form this design's readouts allow")
    parser.add_argument("--extra-bundle", type=Path, action="append", default=[],
                        help="include another public capture with distinct program names")
    args = parser.parse_args()
    publish(args.bundle, args.out, args.design, extra_bundles=args.extra_bundle)


if __name__ == "__main__":
    main()
