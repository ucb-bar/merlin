"""Archived measurements have independent workload, binary and counter bindings."""

import json
from types import SimpleNamespace

import pytest

from merlin.common.digest import canonical_sha256, sha256_file
from merlin.oot.grading import dispatch_replay as replay
from merlin.oot.grading import measurement


def _write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return path


def _archive(root):
    program = {"name": "block", "family": "pointwise", "shape": {}, "sha256": "1" * 64}
    model = "2" * 64
    identity = {"protocol": measurement.FIRST_PROTOCOL, "programs": [program],
                "engine": {"pinned": True, "state": "match", "sha256": {"model": model}},
                "run": {"scope": {"callee": "compute"}}, "toolchains": [{}, {}],
                "baseline": "3" * 64, "candidate": "4" * 64}
    manifest = {"schema": measurement.SCHEMA, "identity": identity}
    key = canonical_sha256(manifest)
    _write(root / measurement.INDEX, {**manifest, "sha256": key})
    for side, cycles in (("baseline", 50), ("candidate", 40)):
        unit = root / side / "000"
        unit.mkdir(parents=True)
        for name in ("capture.bin", "harness.c"):
            (unit / name).write_bytes(b"same")
        elf = unit / "program.elf"
        elf.write_text(side)
        digest = sha256_file(elf)
        window = {"begin_pc": 64, "end_pc": 128}
        evidence = _write(unit / "timing-scope-evidence.json", {**window, "elf_sha256": digest, "callee": "compute"})
        scope = {**window, "elf_sha256": digest, "evidence_sha256": sha256_file(evidence), "scope_sha256": "5" * 64}
        profile = {"model_sha256": model, "estimated_cycles": cycles, "timing_complete": True}
        report = _write(unit / "timing.json", {
            **profile, "counter_windows": [{**window, "estimated_cycles": cycles}], "scope_binding": scope,
            "elf_sha256": digest, "scope_sha256": scope["scope_sha256"], "execution_completed": True,
            "functional_status": "PASS",
        })
        outcome = {"passed": True, "family": program["family"], "shape": {}, "program": "block",
                   "cycles": cycles, "reused": False, "pruned": False, "elf": str(elf), "sha256": digest,
                   "profile": {**profile, "report": str(report)}}
        _write(root / "receipts" / side / "0000.json",
               {"side": side, "measurement_sha256": key, "case": "block", "status": "finished",
                "outcome": outcome, "scope": scope})


@pytest.fixture
def archive(tmp_path, monkeypatch):
    _archive(tmp_path)
    # Isolate measurement integrity from the compiler IR and ELF readers.
    monkeypatch.setattr(replay, "verify_bindings", lambda *args: {"bindings": {"0": "entry"}})
    monkeypatch.setattr(replay, "_addresses", lambda *args: {"entry": 8})
    return tmp_path


def _check(root):
    return replay.replay(root, SimpleNamespace(sha256="fixture"))


def test_observation_does_not_recommend_a_schedule(archive):
    result = _check(archive)
    assert result["counts"] == {"paired": 1}
    assert result["cases"][0]["speedup"] == 1.25 and result["recommendation"] is None
    (archive / "candidate/000/program.elf").write_bytes(b"changed")
    assert "changed executable" in _check(archive)["cases"][0]["reason"]


@pytest.mark.parametrize(("name", "key", "value"), [
    ("candidate/000/timing.json", "estimated_cycles", 8),
    ("candidate/000/timing.json", "functional_status", "FAIL"),
    ("candidate/000/timing.json", "model_sha256", "a" * 64),
    ("candidate/000/timing.json", "counter_windows", []),
    ("receipts/baseline/0000.json", "case", "other"),
    ("receipts/baseline/0000.json", "side", "candidate"),
    ("receipts/candidate/0000.json", "status", "pending"),
])
def test_inconsistent_pair_is_refused(archive, name, key, value):
    path = archive / name
    _write(path, {**measurement.read(path), key: value})
    report = _check(archive)
    assert report["counts"] == {"refused": 1} and "speedup" not in report["cases"][0]


def test_input_and_identity_pins(archive):
    (archive / "candidate/000/capture.bin").write_bytes(b"wrong")
    assert "different harness or inputs" in _check(archive)["cases"][0]["reason"]
    index = archive / measurement.INDEX
    _write(index, {**measurement.read(index), "sha256": "0" * 64})
    with pytest.raises(ValueError, match="identity"):
        _check(archive)
