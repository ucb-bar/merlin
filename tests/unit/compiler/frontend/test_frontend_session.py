"""Multi-program bundles: binding admission, value consistency and the session report."""

import json

import numpy as np
from tests.assertions import raises
from tests.unit.compiler.frontend.conftest import FIXTURES

from merlin.compiler.frontend import BundleError, open_bundle, prepare
from merlin.compiler.frontend.inspect import inspect_bundle
from merlin.infra.artifacts import file_sha256
from merlin.verification.numerical import binding_consistency, verify_program

SESSION = FIXTURES / "session-int8"


def test_session_bundle_is_admitted_and_prepared():
    bundle = open_bundle(SESSION)
    assert [p.name for p in bundle.programs] == ["encode", "step", "head"]
    assert len(bundle.bindings) == 3
    programs = prepare(bundle)
    assert [p.census["prepared"]["integer_contractions"] for p in programs] == [1, 1, 0]
    for program in programs:
        assert verify_program(bundle.path, program.name, program.received_text, program.prepared_text)["ok"]
    assert all(row["ok"] for row in binding_consistency(SESSION))


def test_mistyped_binding_is_refused(tmp_path):
    import shutil

    shutil.copytree(SESSION, tmp_path / "s")
    manifest = json.loads((tmp_path / "s" / "bundle.json").read_text())
    manifest["bindings"].append({"from": {"program": "step", "result": 0}, "to": {"program": "encode", "input": 0}})
    (tmp_path / "s" / "bundle.json").write_text(json.dumps(manifest))
    with raises(BundleError, contains="reads a later program"):
        open_bundle(tmp_path / "s")
    manifest["bindings"][-1] = {"from": {"program": "encode", "result": 3}, "to": {"program": "head", "input": 0}}
    (tmp_path / "s" / "bundle.json").write_text(json.dumps(manifest))
    with raises(BundleError, contains="missing result or input"):
        open_bundle(tmp_path / "s")


def test_bound_input_that_differs_from_its_producer_is_reported(tmp_path):
    import shutil

    shutil.copytree(SESSION, tmp_path / "s")
    manifest = json.loads((tmp_path / "s" / "bundle.json").read_text())
    head = next(p for p in manifest["programs"] if p["name"] == "head")
    key = next(a["key"] for a in head["arguments"] if a["kind"] == "input")
    path = tmp_path / "s" / head["dir"] / "inputs.npz"
    with np.load(path) as data:
        value = data[key] + 1
    np.savez(path, **{key: value})
    head["files"]["inputs.npz"]["sha256"] = file_sha256(path)
    (tmp_path / "s" / "bundle.json").write_text(json.dumps(manifest))
    rows = binding_consistency(tmp_path / "s")
    assert [row["ok"] for row in rows if row["to"]["program"] == "head"] == [False]


def test_session_report_lists_bindings(tmp_path):
    root = inspect_bundle(SESSION, out=tmp_path / "x", verify=True)
    report = (root / "REPORT.md").read_text()
    assert "## Session" in report and "| step result 0 | head input 0 | True |" in report
    assert json.loads((root / "inspect.json").read_text())["programs"]["head"]["capture"]["integer_contractions"] == 0



def test_feedback_can_share_a_sink_with_an_initial_edge(tmp_path):
    from shutil import copytree

    path = tmp_path / "session"
    copytree(SESSION, path)
    file = path / "bundle.json"
    manifest = json.loads(file.read_text())
    manifest["feedback_bindings"] = [
        {"from": {"program": "step", "result": 0}, "to": {"program": "step", "input": 0}},
    ]
    file.write_text(json.dumps(manifest))
    assert open_bundle(path).feedback_bindings == manifest["feedback_bindings"]
    manifest["feedback_bindings"].append(manifest["bindings"][1])
    file.write_text(json.dumps(manifest))
    with raises(BundleError, contains="duplicates a feedback source"):
        open_bundle(path)
    manifest["feedback_bindings"] = [manifest["bindings"][0]]
    file.write_text(json.dumps(manifest))
    with raises(BundleError, contains="must stay in one phase"):
        open_bundle(path)
