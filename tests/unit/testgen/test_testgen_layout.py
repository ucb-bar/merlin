"""Package-level testgen imports and generated files."""

import json
from importlib import import_module
from pathlib import Path

import pytest

from merlin.cli import main
from merlin.contracts import load_design
from merlin.testgen import generate_matmul

SPEC = Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec"


@pytest.mark.parametrize(
    ("package", "current", "name"),
    [
        ("merlin.testgen", "matmul.generate", "generate_matmul"),
        ("merlin.testgen.capsules", "capsules.generate", "write_capsules"),
        ("merlin.testgen.eqsat", "eqsat.experiment", "generate"),
        ("merlin.testgen.support", "support.generate", "satisfies"),
        ("merlin.testgen.workload", "workload.materialize", "write_workload"),
        ("merlin.testgen.workload", "workload.materialize", "MODEL"),
        ("merlin.testgen.workload", "workload.materialize", "LINEAR"),
    ],
)
def test_packages_export_their_entry_points(package, current, name):
    assert getattr(import_module(package), name) is getattr(import_module(f"merlin.testgen.{current}"), name)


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


def test_public_export_preserves_execution_without_local_capture_paths(tmp_path):
    torch = pytest.importorskip("torch")
    from merlin.testgen.workload.public_tests import _publish_export

    model = torch.nn.Linear(2, 3).eval()
    inputs = torch.tensor([[0.5, -1.0]])
    exported = torch.export.export(model, (inputs,))
    public = []
    for version in ("first", "second"):
        source = tmp_path / version / "program.pt2"
        source.parent.mkdir()
        for node in exported.graph.nodes:
            if node.op == "call_function":
                node.meta["stack_trace"] = f'File "{source.parent}/capture.py", line 4'
        torch.export.save(exported, source)
        dest = source.with_name("public.pt2")
        _publish_export(source, dest)
        private = torch.export.load(source)
        assert any(str(source.parent) in n.meta.get("stack_trace", "") for n in private.graph.nodes)
        shared = torch.export.load(dest)
        assert not any(n.meta.get("stack_trace") for n in shared.graph.nodes)
        torch.testing.assert_close(shared.module()(inputs), model(inputs), rtol=0, atol=0)
        public.append(dest.read_bytes())
    assert public[0] == public[1]
