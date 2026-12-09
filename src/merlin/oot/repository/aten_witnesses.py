"""Publish replayable PyTorch witnesses for the screened ATen overloads."""

import json
from os.path import relpath
from urllib.parse import quote

from merlin.common.digest import write_pretty_json


def publish_aten(root, repository, target, rows):
    directory = repository / "tests/aten"
    directory.mkdir(parents=True, exist_ok=True)
    registry = root / ("numerical/registry/operators/registry.json" if target == "gemmini"
                       else f"numerical/{target}/source-registry/registry.json")
    capture = registry.parent.parent if target == "gemmini" else registry.parent
    bundle = capture / "bundle/bundle.json"
    if not bundle.is_file():
        return
    programs = {program["name"]: program for program in json.loads(bundle.read_text())["programs"]}
    cases = []
    for row in rows:
        if root / row["bundle"] != bundle:
            continue
        program = programs[row["program"]]
        operators = sorted({site["overload"] for site in program.get("original_aten_sites", ())})
        if not operators:
            continue
        paths = {key: relpath(root / row[key], directory) for key in ("bundle", "pytorch", "interface", "golden")}
        cases.append({"program": row["program"], "overloads": operators, "sha256": row["sha256"], **paths})
    index = directory / "index.json"
    write_pretty_json(index, {"target": target, "cases": cases})
    (directory / "test_operators.py").write_text(_TEST)
    lines = ["# ATen operator witnesses", "",
             "Each row is a concrete CPU witness. The application admission index records device coverage separately.",
             "", f"[Registry screen]({quote(relpath(registry, directory))}) · [Runnable cases](test_operators.py)", "",
             "| ATen overloads | PyTorch export | Interface | Golden |", "| --- | --- | --- | --- |"]
    for case in cases:
        operators = ", ".join(f"`{op}`" for op in case["overloads"])
        links = [f"[{label}]({quote(case[key])})"
                 for key, label in (("pytorch", "Export"), ("interface", "IR"), ("golden", "Expected"))]
        lines.append("| " + " | ".join([operators, *links]) + " |")
    (directory / "README.md").write_text("\n".join(lines) + "\n")


_TEST = '''"""Run the screened ATen overloads and their lowered interfaces against CPU goldens."""

import json
from pathlib import Path

import numpy as np
import pytest

from merlin.common.digest import sha256_file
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
    compiled = reference.evaluate(reference.parse((ROOT / case["interface"]).read_text()), witness.arguments)

    for pytorch, lowered, golden in zip(actual, compiled, witness.goldens, strict=True):
        assert exact_words(pytorch.numpy(), golden), case["overloads"]
        assert exact_words(lowered, golden), case["overloads"]
'''
