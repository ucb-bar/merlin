"""Historical OOT suite imports and generated files survive package reorganization."""

import json
from importlib import import_module
from pathlib import Path

import pytest

from merlin.cli import main
from merlin.contracts import load_design
from merlin.testgen import generate_matmul

SPEC = Path(__file__).resolve().parents[2] / "examples/designs/gemmini/spec"


@pytest.mark.parametrize(
    ("original", "current", "name"),
    [
        ("merlin.testgen", "matmul.generate", "generate_matmul"),
        ("merlin.testgen.capsules", "capsules.generate", "write_capsules"),
        ("merlin.testgen.capsule_proofs", "capsules.proofs", "write_program_evidence"),
        ("merlin.testgen.dispatch", "support.dispatch", "placement_space"),
        ("merlin.testgen.eqsat", "eqsat.experiment", "generate"),
        ("merlin.testgen.family_profile", "workload.families", "grading_profile"),
        ("merlin.testgen.float_quant", "quantization.floating", "replay"),
        ("merlin.testgen.calibrated_thresholds", "quantization.thresholds", "replay_thresholds"),
        ("merlin.testgen.quant_search", "quantization.search", "compare_profiles"),
        ("merlin.testgen.study", "workload.capture", "capture_workload"),
        ("merlin.testgen.support", "support.generate", "satisfies"),
        ("merlin.testgen.workload", "workload.materialize", "write_workload"),
        ("merlin.testgen.workload", "workload.materialize", "MODEL"),
        ("merlin.testgen.workload", "workload.materialize", "LINEAR"),
        ("merlin.testgen.workload_panel", "workload.panel", "workload_panel"),
    ],
)
def test_oot_imports(original, current, name):
    assert getattr(import_module(original), name) is getattr(import_module(f"merlin.testgen.{current}"), name)


def test_cli_generates_declared_case(tmp_path):
    case = "three_panels"
    folder = tmp_path / "case"
    assert main(["design", "generate", str(SPEC), "--case", case, "--out", str(folder)]) == 0
    expected = generate_matmul(load_design(SPEC), case)
    report = json.loads((folder / "test.json").read_text())
    assert (folder / "program.mlir").read_text() == expected.pop("program")
    assert report == expected


def test_public_bundles_share_one_index_but_never_overwrite_a_program(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from merlin.testgen.workload import public_tests

    def bundle(name):
        root = tmp_path / name
        root.mkdir()
        (root / "bundle.json").write_text(json.dumps({"programs": [{"name": name, "dir": name, "files": {}}]}))
        return root

    first, second = bundle("first"), bundle("second")
    monkeypatch.setattr(public_tests, "load_bundle", lambda root: root.name)
    monkeypatch.setattr(public_tests, "prepare", lambda name: [SimpleNamespace(name=name, prepared_text="module {}")])
    public_tests.publish(first, tmp_path / "both", extra_bundles=[second])
    assert set(public_tests.validate(tmp_path / "both")) == {"first/input.mlir", "second/input.mlir"}
    with pytest.raises(ValueError, match="duplicate public test"):
        public_tests.publish(first, tmp_path / "duplicate", extra_bundles=[first])
