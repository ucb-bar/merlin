"""Development exploration must stay bounded, isolated and separate from promotion."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from merlin.agent import recovery, telemetry
from merlin.agent.nodes.steps.grade import Check, Verdict
from merlin.agent.nodes.tools import TOOLS, checkpoint
from merlin.agent.nodes.tools.broker import Broker
from merlin.agent.nodes.tools.jobs import Jobs
from merlin.agent.team import lost_cases
from merlin.common import cpu_pool
from merlin.common.digest import sha256_file
from merlin.infra import phase_usage
from merlin.oot.grading import panel
from merlin.oot.repository import hooks, scaffold


def test_independent_family_admission_and_clobber():
    roles = {"vpu": ("activation", "dma"), "attention": ("softmax", "dma")}
    grade = Verdict(
        False,
        (Check("dma/1", True), Check("activation/1", True), Check("softmax/2", False)),
    )
    assert recovery.readiness(roles, grade) == {"vpu": [], "attention": ["softmax"]}
    assert recovery.readiness(roles, Verdict(False, grade.checks, error="interrupted"))[
        "vpu"
    ] == ["activation", "dma"]

    def measured(cycles):
        return Verdict(
            True,
            measured={
                "activation": {"metrics": {"cycles_by_program": {"small": cycles}}}
            },
        )

    assert lost_cases(measured(100), measured(90)) is None
    assert "small" in lost_cases(measured(100), measured(103))
    assert "small" in lost_cases(measured(100), Verdict(True))


def test_new_family_is_driven_by_roster(tmp_path):
    data = {
        "schema": panel.STUDY_TIMING_SCHEMA,
        "families": {"attention-decode": ["kv", "kv-tail"]},
    }
    (tmp_path / "panel.json").write_text(json.dumps(data))
    panel.validate_family(tmp_path, "attention-decode")
    for family in ("unknown", "../escape", None):
        with pytest.raises(ValueError):
            panel.validate_family(tmp_path, family)
    assignment = {
        "cases": ["a", "b"],
        "timing": {
            "kv": {"family": "attention-decode"},
            "kv-tail": {"family": "attention-decode"},
            "relu": {"family": "vector"},
        },
    }
    assert checkpoint.witnesses(assignment) == ["a", "kv", "relu", "b", "kv-tail"]
    assert checkpoint.witnesses(assignment, "vector") == ["relu"]
    with pytest.raises(ValueError):
        checkpoint.witnesses(assignment, "held-out")


def test_checkpoint_comparisons_are_isolated_and_deduplicated(tmp_path):
    repo = tmp_path / "workspace"
    scaffold.create(repo, target="gemmini", flavor="xdsl", levels=["tile", "isa"])
    path = repo / hooks.KNOBS
    path.write_text(
        json.dumps(
            {
                "schema": hooks.KNOBS_SCHEMA,
                "knobs": [
                    {
                        "name": "slots",
                        "type": "int",
                        "values": [1, 2, 3],
                        "default": 1,
                        "facts": ["measured storage"],
                    }
                ],
                "values": {"slots": 2},
            }
        )
    )
    public = tmp_path / "public"
    public.write_text("{}")
    assignment = tmp_path / "assignment"
    assignment.write_text(
        json.dumps({"cases": ["a", "b"], "panel_sha256": sha256_file(public)})
    )
    bindings = {
        "development": {"assignment": assignment, "panel": public, "bundle": tmp_path}
    }
    broker = Broker([TOOLS["development"]], repo, [], None, bindings)

    # Inspect what each child actually sees on disk, independently of the changing author workspace.
    def command(tool, argv):
        return [
            sys.executable,
            "-c",
            "import sys;print(open(sys.argv[1]).read())",
            str(Path(argv[1]) / hooks.KNOBS),
        ]

    broker._jobs = Jobs(tmp_path / "jobs", 3, command=command)

    def submit(**kwargs):
        text, error = broker.call("development_checkpoint", kwargs)
        assert not error, text
        return json.loads(text)

    try:
        for args in (
            {"limit": 0},
            {"limit": 13},
            {"repo": "elsewhere"},
            {"knob": "missing"},
            {"knob": "slots", "limit": 2},
        ):
            assert broker.call("development_checkpoint", args)[1]
        assert not submit(explore=True, limit=2)["jobs"]
        assert broker.call("development_checkpoint", {"explore": True, "knob": "slots"})[1]
        first = submit(explore=True, limit=3)
        assert first["knob"] == "slots"
        second = submit(knob="slots", limit=3)
        assert {r["case"] for r in first["jobs"]} == {"a"}
        assert {r["case"] for r in second["jobs"]} == {"b"}
        assert not submit(knob="slots")["jobs"]
        assert json.loads(path.read_text())["values"] == {"slots": 2}
        assert len({row["value"] for row in first["jobs"]}) == 3
        (repo / "edit").write_text("another version")
        assert submit(limit=1)["snapshot"] != first["snapshot"]
        for row in first["jobs"] + second["jobs"]:
            text, error = broker.jobs.result(row["job"], wait_s=10)
            assert not error
            assert json.loads(text.split("\n", 1)[1])["values"]["slots"] == row["value"]
    finally:
        broker.close()


def test_interactive_checks_can_bypass_speculative_backlog(tmp_path, monkeypatch):
    repo = tmp_path / "ws"
    repo.mkdir()
    monkeypatch.setattr(
        cpu_pool, "status", lambda: dict(queued=2, held_cpus=1, capacity=1)
    )
    jobs = Jobs(
        tmp_path / "jobs", 1, command=lambda *args: [sys.executable, "-c", "print(42)"]
    )
    try:
        speculative = jobs.submit("development", repo, lambda p: [], speculative=True)
        interactive = jobs.submit("development", repo, lambda p: [])
        assert "42" in jobs.result(interactive.id, wait_s=5)[0]
        assert speculative.started is None
        monkeypatch.setattr(
            cpu_pool, "status", lambda: dict(queued=0, held_cpus=0, capacity=1)
        )
        assert "42" in jobs.result(speculative.id, wait_s=5)[0]
    finally:
        jobs.close()


def test_per_child_accounting_with_concurrent_jobs(tmp_path, monkeypatch):
    log = tmp_path / "phase-usage.jsonl"
    monkeypatch.setenv(phase_usage.LOG_ENV, str(log))
    if not phase_usage.enabled():
        pytest.skip("per-child wait4 is unavailable")

    def run(phase):
        return phase_usage.run(
            phase,
            [sys.executable, "-c", "print(sum(range(100000)))"],
            text=True,
            check=True,
        )

    with ThreadPoolExecutor(3) as pool:
        assert all(r.stdout for r in pool.map(run, ["compile", "link", "simulate"] * 2))
    with pytest.raises(subprocess.TimeoutExpired):
        phase_usage.run(
            "simulate",
            [sys.executable, "-c", "import time;time.sleep(5)"],
            timeout=0.05,
        )
    samples = [json.loads(line) for line in log.read_text().splitlines()]
    assert len({row["pid"] for row in samples}) == 7
    totals = telemetry.phase_totals(tmp_path)
    assert totals["simulate"]["failed"] == 1
    assert totals["compile"]["count"] == 2 and totals["link"]["cpu_s"] > 0


def test_author_limit_caps_current_workers_without_dropping_future_roles():
    from types import SimpleNamespace

    from merlin.agent.team import author_width

    stage = SimpleNamespace(max_concurrent_authors=4)
    driver = SimpleNamespace(parallel=None)
    assert author_width(driver, stage, 2) == 2
    assert author_width(driver, stage, 9) == 4
    driver.parallel = 3
    assert author_width(driver, stage, 9) == 3


def test_order_uses_observed_costs_only_for_complete_valid_history(tmp_path):
    from merlin.common.digest import sha256_text

    names = ["a", "b"]
    record = {"full_cases": {"a": {"cost": 10}, "b": {"cost": False}}}
    assert panel._functional_costs(record, names, None) == ([10, 1], "input")
    (tmp_path / sha256_text("a")).write_text('{"seconds": 0.1}')
    for invalid in (None, "bad", '{"seconds": 0}', '{"seconds": true}'):
        if invalid:
            (tmp_path / sha256_text("b")).write_text(invalid)
        assert panel._functional_costs(record, names, tmp_path) == ([10, 1], "input")
    (tmp_path / sha256_text("b")).write_text('{"seconds": 2}')
    assert panel._functional_costs(record, names, tmp_path) == ([0.1, 2], "measured")
