import json

import pytest

from tests.assertions import raises

from merlin.agent.handoff import write_handoff
from merlin.common.digest import sha256_file


def test_handoff_pins_relative_paths_once(tmp_path):
    corpus = tmp_path / "functional-corpus.json"
    corpus.write_text("{}")
    facts = tmp_path / "facts.json"
    facts.write_text('{"derived": true}')

    receipt = write_handoff(tmp_path, corpus, targets={"atlas": {"rtl": [facts, facts]}}, evidence={})

    record = json.loads(receipt.read_text())
    assert record["functional_corpus"] == {"path": corpus.name, "sha256": sha256_file(corpus)}
    assert record["targets"]["atlas"]["rtl"] == [{"path": facts.name, "sha256": sha256_file(facts)}]


def test_handoff_rejects_files_outside_the_artifact_root(tmp_path):
    corpus = tmp_path / "corpus.json"
    corpus.write_text("{}")
    root = tmp_path / "run"
    root.mkdir()
    with pytest.raises(ValueError):
        write_handoff(root, corpus, targets={}, evidence={})
    assert not (root / "experiment-inputs.json").exists()


def test_preparation_requires_declared_evidence_and_lists_absent_optional_files(tmp_path):
    from merlin.agent.handoff import prepare_handoff

    def write(name, contents):
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(contents))
        return file

    config = write("preparation.json", {
        "schema": "merlin.study_preparation.v1",
        "handoff": {
            "targets": {"chip": {"rtl": {"required": ["rtl/facts.json"], "optional": ["native.json"]}}},
            "corpus": {"required": ["case/lowered/lowering.json"]},
            "evidence": {},
        },
    })
    with raises(FileNotFoundError, contains="required artifact rtl/facts.json"):
        prepare_handoff(tmp_path, config)

    write("rtl/facts.json", {})
    write("oot/device/experiment/dispatch/example/catalog.json", {"design": "chip", "programs": {}})
    export = write("case/bundle/programs/forward/source.pt2", [])
    golden = write("case/bundle/programs/forward/outputs.npz", [])
    write("case/bundle/bundle.json", {"programs": [{
        "name": "forward", "dir": "programs/forward",
        "files": {p.name: {"sha256": sha256_file(p)} for p in (export, golden)},
    }]})
    interface = write("case/lowered/forward/interface.mlir", [])
    write("case/lowered/lowering.json", {"programs": {"forward": {
        "check": True, "interface": {"sha256": sha256_file(interface)},
    }}})

    receipt, corpus, count = prepare_handoff(tmp_path, config)

    record = json.loads(receipt.read_text())
    assert record["missing_optional"] == {"chip.rtl": ["native.json"]}
    assert record["preparation_sha256"] == sha256_file(config)
    assert count == len(json.loads(corpus.read_text())["programs"]) == 1


def test_preflight_requires_passing_same_capture_and_same_cohort(tmp_path):
    from merlin.agent.preflight import select_study_inputs

    def saved(path, data):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data))
        return path

    facts = tmp_path / "facts"
    facts.mkdir()
    selected = tmp_path / "selected"
    base = tmp_path / "base"
    saved(base / "bundle.json", {})
    requested, source = select_study_inputs(facts, development=base, selected=selected)
    assert requested["MERLIN_DEVELOPMENT_BUNDLE"] == str(base)
    assert "MERLIN_QUALIFY_BUNDLE" not in requested
    assert source is None

    manifest = {"quantization": {"recipe": {"sha256": "same recipe"}}}
    capture = saved(selected / "capture/bundle.json", manifest)
    saved(selected / "qualification/bundle.json", manifest)
    hashes = {"capture": sha256_file(capture), "cohort": "same samples", "pt2e": "same export"}
    report = {"passed": True, "sample_count": 8, "sha256": hashes}
    saved(selected / "held-out-host.json", report)
    interface = selected / "held-out-interface.json"
    with pytest.raises(FileNotFoundError):
        select_study_inputs(facts, development=base, selected=selected)

    saved(interface, report)
    requested, source = select_study_inputs(facts, development=base, selected=selected)
    assert requested["MERLIN_DEVELOPMENT_BUNDLE"] == str(capture.parent)
    assert requested["MERLIN_QUALIFY_BUNDLE"] == str(selected / "qualification")
    assert source == "selected_recipe_second_seed"

    saved(interface, report | {"sha256": hashes | {"cohort": "different samples"}})
    with raises(ValueError, contains="holdout receipts"):
        select_study_inputs(facts, development=base, selected=selected)


def test_cpu_reference_quality_applies_absolute_thresholds():
    from merlin.verification.design_quality import score_reference_metrics

    values = [{"cosine": 0.9}, {"cosine": 1.0}]
    rules = {"admission": [{"metric": "cosine", "aggregate": "mean", "min": 0.99}]}
    assert score_reference_metrics(rules, values) == [
        {"metric": "cosine", "aggregate": "mean", "min": 0.99, "value": 0.95, "pass": False}
    ]
    with raises(ValueError, contains="absolute"):
        score_reference_metrics({"admission": [{"metric": "cosine", "max_regression": 0.01}]}, values)
