"""Reject unsuccessful simulator runs even when the process exits zero."""

import json
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest

from merlin.oot import engines
from merlin.oot.engines.declarations import Option
from merlin.oot.engines.drivers import penguin


@pytest.fixture
def case(tmp_path, monkeypatch):
    binary = tmp_path / "simulator"
    binary.touch()
    image = tmp_path / "program.bin"
    image.write_bytes(b"\x73\x00\x10\x00")
    (tmp_path / "expected.bin").write_bytes(b"\x80\x3f")
    option = Option("penguin-test", "penguin", "functional", "test", tmp_path / "functional.json",
                    binaries={"simulator": {"path": str(binary)}},
                    run={"args": ["{elf}", "--json", "simulator.json"],
                         "expected_report": {"hardware": "test", "numerics": "rtl", "tile": 32},
                         "outputs": [{"actual": "output.bin", "expected": "expected.bin"}]})
    job = engines.Job(image, tmp_path, "test", engines.Outcome("tile", "matmul", {}, True))
    result = {"program": str(image), "stop": "halt", "halt": "ebreak", "error": None,
              "hardware": "test", "numerics": "rtl", "tile": 32, "cycles": 10, "instructions": 3}
    config = {"report": result, "output": b"\x80\x3f", "exit": 0}

    def run(command, **kwargs):
        assert command == [str(binary), str(image), "--json", "simulator.json"]
        assert kwargs["cwd"] == tmp_path and kwargs["timeout"] == 1
        if config.get("timeout"):
            raise subprocess.TimeoutExpired(command, 1)
        if config["report"] is not None:
            (tmp_path / "simulator.json").write_text(json.dumps(config["report"]))
        if config["output"] is not None:
            (tmp_path / "output.bin").write_bytes(config["output"])
        if config.get("overwrite_oracle"):
            (tmp_path / "expected.bin").write_bytes(config["output"])
        return SimpleNamespace(returncode=config["exit"], stdout="model log\n", stderr="")

    monkeypatch.setattr(penguin.subprocess, "run", run)
    return engines.build(option), job, config


def test_success_requires_matching_memory(case):
    engine, job, _ = case
    engine.execute(None, [job], 1)
    assert job.outcome.passed and job.outcome.cycles == 10
    assert job.outcome.profile["fidelity"] == "functional"
    assert "2 bytes match" in job.outcome.detail


@pytest.mark.parametrize("field,value,reason", [
    ("stop", "max_cycles", "abnormal stop"),
    ("halt", "illegal", "abnormal stop"),
    ("error", "schedule hazard", "abnormal stop"),
    ("program", "other.bin", "another program"),
    ("numerics", "pytorch", "report numerics"),
    ("hardware", "atlas16", "report hardware"),
    ("tile", 16, "report tile"),
    ("cycles", True, "invalid cycles"),
    ("instructions", 0, "invalid instructions"),
])
def test_report_failure(case, field, value, reason):
    engine, job, config = case
    config["report"][field] = value
    engine.execute(None, [job], 1)
    assert not job.outcome.passed and reason in job.outcome.detail


@pytest.mark.parametrize("key,value,reason", [
    ("report", None, "simulator.json"),
    ("report", [], "JSON object"),
    ("output", None, "output.bin"),
    ("output", b"\x00\x00", "2 bytes differ"),
    ("output", b"\x80", "1 bytes differ"),
    ("exit", 1, "exit 1"),
    ("timeout", True, "timed out"),
])
def test_process_and_output_failure(case, key, value, reason):
    engine, job, config = case
    config[key] = value
    engine.execute(None, [job], 1)
    assert not job.outcome.passed and reason in job.outcome.detail
    assert job.outcome.profile.get("timeout_s") == (1 if key == "timeout" else None)


@pytest.mark.parametrize("filename", ["simulator.json", "output.bin"])
def test_stale_output_is_not_evidence(case, filename):
    engine, job, _ = case
    (job.dest / filename).write_bytes(b"stale")
    engine.execute(None, [job], 1)
    assert not job.outcome.passed and "stale output" in job.outcome.detail


def test_simulator_cannot_rewrite_its_oracle(case):
    engine, job, config = case
    config.update(output=b"\x00\x00", overwrite_oracle=True)
    engine.execute(None, [job], 1)
    assert not job.outcome.passed and "2 bytes differ" in job.outcome.detail


def test_no_golden_is_not_a_pass(case):
    engine, job, _ = case
    engine.option = replace(engine.option, run=engine.option.run | {"outputs": []})
    engine.execute(None, [job], 1)
    assert not job.outcome.passed and "independently generated" in job.outcome.detail


def test_elf_requires_a_separate_loader(case):
    engine, job, _ = case
    job.elf.write_bytes(b"\x7fELF")
    engine.execute(None, [job], 1)
    assert not job.outcome.passed and "not an ELF" in job.outcome.detail
