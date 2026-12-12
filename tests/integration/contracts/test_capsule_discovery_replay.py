import json
import subprocess
import sys
from pathlib import Path

from merlin.contracts import load_design, write_design
from merlin.oot.repository import scaffold
from merlin.testgen.capsules import write_capsules


def test_relocated_suite_rejects_a_false_dispatch_choice(tmp_path, monkeypatch):
    designs = Path(__file__).resolve().parents[3] / "examples/designs"
    design = load_design(designs / "mx_gemmini/spec")
    spec = write_design(design, tmp_path / "spec")
    oot = tmp_path / "oot"
    scaffold.create(
        oot, target=design.name, flavor="xdsl", levels=["tile", "isa"], design=spec
    )
    source = tmp_path / "input.mlir"
    source.write_text(
        "builtin.module { func.func @identity(%a: tensor<2x3xf32>) -> tensor<2x3xf32> "
        "{ func.return %a : tensor<2x3xf32> } }"
    )
    index = write_capsules(design, oot, programs=[source])
    suite = (oot / "tests/capsules").rename(tmp_path / "replay")
    spec.rename(tmp_path / "original-spec")
    monkeypatch.delenv("MERLIN_DESIGN_SPEC", raising=False)
    monkeypatch.delenv("MERLIN_DESIGN_SPECIR_SOURCE", raising=False)
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "test_capsules.py",
        "-k",
        "fusion_and_dispatch_choices",
    ]
    subprocess.run(command, cwd=suite, check=True)

    (case,) = index["programs"]
    candidates = suite / case["directory"] / "candidates.json"
    report = json.loads(candidates.read_text())
    report["partitions"].append({"groups": []})
    candidates.write_text(json.dumps(report))
    replay = subprocess.run(
        command, cwd=suite, capture_output=True, text=True, check=False
    )
    assert replay.returncode == 1
    assert (
        "AssertionError" in replay.stdout
        and "test_fusion_and_dispatch_choices" in replay.stdout
    )
