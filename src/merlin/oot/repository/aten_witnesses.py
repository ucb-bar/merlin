"""Publish replayable PyTorch witnesses for the screened ATen overloads."""

import json
from os.path import relpath
from pathlib import Path
from urllib.parse import quote

from merlin.common.digest import sha256_bytes, write_pretty_json


def registry_paths(target):
    """Registry bundles are identified after the lowering has been matched to a target."""
    return {
        Path("numerical/registry/bundle/bundle.json"): Path("numerical/registry/operators/registry.json"),
        Path("numerical", target, "source-registry/bundle/bundle.json"):
            Path("numerical", target, "source-registry/registry.json"),
    }


def publish_aten(root, repository, target, rows):
    directory = repository / "tests/aten"
    directory.mkdir(parents=True, exist_ok=True)
    registries = registry_paths(target)
    bundles = {Path(row["bundle"]) for row in rows}
    if bundles - registries.keys():
        raise ValueError("cannot publish ATen examples without a declared registry")
    programs = {bundle: {p["name"]: p for p in json.loads((root / bundle).read_text())["programs"]}
                for bundle in bundles}
    cases = []
    for row in rows:
        program = programs[Path(row["bundle"])][row["program"]]
        operators = sorted({site["overload"] for site in program.get("original_aten_sites", ())})
        if not operators:
            continue
        keys = ("bundle", "pytorch", "interface", "golden", "model", "lowering")
        paths = {key: relpath(root / row[key], directory) for key in keys if key in row}
        digests = dict(row["sha256"])
        if "pytorch_source" in row:
            paths["pytorch_source"] = publish_source(root, directory / "cases" / row["program"], row, directory)
        cases.append({"program": row["program"], "group": row["group"], "overloads": operators,
                      "sha256": digests, **paths})
    index = directory / "index.json"
    write_pretty_json(index, {"target": target, "cases": cases})
    (directory / "test_operators.py").write_text(_TEST)
    lines = ["# ATen operator witnesses", "",
             "The PyTorch declarations in `cases/` show the computation checked by this suite. "
             "The saved exports, CPU goldens and cached Merlin interfaces live in the preparation run.",
             "", "[Runnable cases](test_operators.py)", "",
             "| ATen overloads | PyTorch source | Export | Cached interface | Golden |",
             "| --- | --- | --- | --- | --- |"]
    for case in cases:
        operators = ", ".join(f"`{op}`" for op in case["overloads"])
        links = [f"[{label}]({quote(case[key])})" if key in case else "—"
                 for key, label in (("pytorch_source", "Python"), ("pytorch", "Export"),
                                    ("interface", "IR"), ("golden", "Expected"))]
        lines.append("| " + " | ".join([operators, *links]) + " |")
    if not cases:
        lines.extend(["", "This run contains no ATen witnesses."])
    for bundle in sorted(bundles):
        registry = root / registries[bundle]
        if registry.is_file():
            lines.extend(["", f"[Registry screen]({quote(relpath(registry, directory))})"])
    (directory / "README.md").write_text("\n".join(lines) + "\n")


def publish_source(root, case_directory, row, index_directory, *, name="program.py"):
    """Copy the editable source into tests and return its path relative to the index."""
    source = root / row["pytorch_source"]
    payload = source.read_bytes()
    if sha256_bytes(payload) != row["sha256"]["pytorch_source"]:
        raise ValueError(f"{source} differs from its captured PyTorch declaration")
    declaration = case_directory / name
    declaration.parent.mkdir(parents=True, exist_ok=True)
    declaration.write_bytes(payload)
    return relpath(declaration, index_directory)


_TEST = '''"""Run the screened ATen overloads and their lowered interfaces against CPU goldens."""

import json
from pathlib import Path

import numpy as np
import pytest

from merlin.common.digest import sha256_file
from merlin.compiler.normalize.weights import WeightLayout, bind_layouts
from merlin.testgen.workload.aten_source import load_declaration
from merlin.verification import reference
from merlin.verification.numerical import load_program
from merlin.verification.tile import exact_words

ROOT = Path(__file__).resolve().parent
CASES = json.loads((ROOT / "index.json").read_text())["cases"]


@pytest.mark.parametrize("case", CASES, ids=[case["program"] for case in CASES])
def test_aten_witness(case):
    torch = pytest.importorskip("torch")
    for key, digest in case["sha256"].items():
        assert sha256_file(ROOT / case[key]) == digest

    witness = load_program((ROOT / case["bundle"]).parent, case["program"], io_only=True)
    export = torch.export.load(ROOT / case["pytorch"])
    arguments = [torch.from_numpy(np.array(value, copy=True)) for value in witness.arguments]
    with torch.no_grad():
        actual = torch.utils._pytree.tree_leaves(export.module()(*arguments))
        if "pytorch_source" in case:
            source = load_declaration(ROOT / case["pytorch_source"])
            expected = torch.utils._pytree.tree_leaves(source(*arguments))
            for pytorch, golden in zip(expected, witness.goldens, strict=True):
                assert exact_words(pytorch.numpy(), golden), case["overloads"]
    bound = witness.arguments
    if "lowering" in case:
        receipt = json.loads((ROOT / case["lowering"]).read_text())
        layouts = [WeightLayout(**{**row, "stored_shape": tuple(row["stored_shape"])})
                   for row in receipt["normalized"]["weight_layouts"]]
        bound = bind_layouts(layouts, bound)
    compiled = reference.evaluate(reference.parse((ROOT / case["interface"]).read_text()), bound)

    for pytorch, lowered, golden in zip(actual, compiled, witness.goldens, strict=True):
        assert exact_words(pytorch.numpy(), golden), case["overloads"]
        assert exact_words(lowered, golden), case["overloads"]
'''
