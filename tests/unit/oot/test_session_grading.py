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


@pytest.fixture
def linked(case, monkeypatch, tmp_path):
    """Grade the case with a session that is already compiled and an engine that reports a pass."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    for name in ("MERLIN_FINAL", "MERLIN_FROZEN_EVALUATION"):
        monkeypatch.setenv(name, "1")
    out = tmp_path / "out"
    qualified = {"passed": True, "bundle_sha256": sha256_file(case / "bundle/bundle.json"), "metrics": {"compile_only": True}}

    def link(*args, **kwargs):
        for name in ("session.elf", "session.c", "arguments.bin"):
            (out / name).write_bytes(b"x")
        return SimpleNamespace(elf=out / "session.elf", harness=SimpleNamespace(source=out / "session.c"), link_input_sha256=())

    def execute(tools, jobs, timeout_s):
        jobs[0].outcome.passed, jobs[0].outcome.cycles = True, 5

    engine = SimpleNamespace(name="timed", fidelity="cycle-approx", hold=lambda **_: nullcontext(), execute=execute)
    choice = SimpleNamespace(engine=engine, engine_build={}, name="timed", fidelity="cycle-approx", notes=())
    monkeypatch.setattr(session.phase, "check_runtime_evidence", lambda choice: None)
    monkeypatch.setattr(session.phase, "grade", lambda *a, **k: SimpleNamespace(verdict_of=lambda _: qualified))
    monkeypatch.setattr(session.measurement, "compiler_identity", lambda repo: "same")
    monkeypatch.setattr(session.run.RunReport, "chosen", classmethod(lambda cls, *a, **k: cls("timed", 0)))
    for name, value in dict(load=lambda repo: SimpleNamespace(target="toy"),
                            Tools=SimpleNamespace(find=lambda repo: SimpleNamespace(profile=None)),
                            forbidden=SimpleNamespace(load=lambda *a: None, check_binary=lambda *a, **k: None),
                            design_path=lambda target: tmp_path, select=lambda *a, **k: choice, _objects=lambda *a: [],
                            host_link_inputs=lambda *a, **k: (), link_compiled_session=link).items():
        monkeypatch.setattr(session, name, value)
    private = tmp_path / "private"
    private.mkdir()
    for name in ("bundle", "session.json", "oracle.npz"):
        (case / name).rename(private / name)
    return lambda **options: session.grade(tmp_path, private, out=out, **options)


def test_a_linked_session_awaiting_the_fpga_is_a_verdict_and_not_a_grader_error(linked):
    from merlin.agent.nodes.steps.grade import parse_verdict

    result = parse_verdict(json.dumps(linked(link_only=True)))
    assert result.passed and not result.checks and result.metrics["evaluation"] == "pending_fpga"


def test_a_session_that_never_uses_the_device_does_not_pass(linked):
    result = linked()
    assert not result["passed"] and "did not establish accelerator compute" in result["checks"][0]["detail"]
