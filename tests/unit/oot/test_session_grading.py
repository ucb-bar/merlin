"""The ordered evaluator consumes external tensors and live results through different ports."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.oot.grading import session


@pytest.fixture
def case(tmp_path):
    fixture = Path(__file__).parents[2] / "fixtures/frontend/session-int8"
    shutil.copytree(fixture, tmp_path / "bundle")
    np.savez(tmp_path / "oracle.npz", seed=np.ones((2, 8), np.float32), final=np.ones((2, 4), np.float32))
    spec = dict(schema=session.SCHEMA, name="linked", bundle_sha256=sha256_file(fixture / "bundle.json"),
                oracle_sha256=sha256_file(tmp_path / "oracle.npz"), repeats=dict(encode=1, step=2, head=1),
                inputs=[dict(phase="step", port=1, array="seed", sequence=False)], results=["final"])
    write_pretty_json(tmp_path / "session.json", spec)
    return tmp_path


def test_session_rejects_unpinned_or_development_execution(case, monkeypatch):
    _, bundle, call = session.read_case(case)
    _, feedback = session.session_bindings(bundle)
    assert feedback == {("step", 1): ("step", 0)}
    assert set(call["inputs"]) == {("step", 1)}
    assert call["goldens"][0].shape == (2, 4)
    monkeypatch.setenv("MERLIN_FINAL", "1")
    monkeypatch.delenv("MERLIN_FROZEN_EVALUATION", raising=False)
    with pytest.raises(ValueError, match="frozen evaluator"):
        session.grade(None, case)
    (case / "oracle.npz").write_bytes(b"other")
    with pytest.raises(ValueError, match="digest"):
        session.read_case(case)


@pytest.mark.parametrize(("changes", "message"), [
    (dict(port=0), "producer-bound"), (dict(sequence=True), "bypass session feedback"),
    (dict(phase="unknown"), "unknown"), (dict(array="final"), "shape or dtype"),
])
def test_evaluation_does_not_replace_live_results(case, changes, message):
    manifest = case / "session.json"
    data = json.loads(manifest.read_text())
    data["inputs"][0].update(changes)
    write_pretty_json(manifest, data)
    with pytest.raises(ValueError, match=message):
        session.read_case(case)
