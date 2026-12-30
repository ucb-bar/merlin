"""Background jobs: submit, queue in order, report, collect, and leave nothing behind when the session ends."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.assertions import raises

from merlin.agent.nodes import cpu
from merlin.agent.nodes.tools import TOOLS
from merlin.agent.nodes.tools.broker import Broker
from merlin.agent.nodes.tools.jobs import SCRATCH_ENV, Jobs, session_scratch, sweep
from merlin.common import cpu_pool

REPO = Path(__file__).resolve().parents[4]

# Stands in for one job's command: waits for a go file (if named), then prints what it saw.
JOB = """
import json, os, pathlib, sys, time
repo, go = pathlib.Path(sys.argv[1]), sys.argv[2]
while go != "-" and not pathlib.Path(go).exists():
    time.sleep(0.02)
print(json.dumps({"text": (repo / "a.txt").read_text(), "priority": os.environ.get("MERLIN_CPU_PRIORITY"),
                  "scratch": os.environ.get("MERLIN_AGENT_SCRATCH")}))
sys.exit(1 if "fail" in sys.argv else 0)
"""


def _command(tool, argv):
    return [sys.executable, "-c", JOB, *argv]


def _workspace(tmp_path, text="first"):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    (ws / "a.txt").write_text(text)
    return ws


def _until(predicate, timeout=20.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_jobs_queue_in_order_run_on_a_snapshot_and_return_results(tmp_path):
    ws = _workspace(tmp_path)
    jobs = Jobs(tmp_path / "scratch", limit=1, command=_command)
    try:
        go = [tmp_path / f"go-{i}" for i in range(3)]
        submitted = [jobs.submit("oot", ws, lambda snap, g=g: [str(snap), str(g)], "oot_run") for g in go]
        (ws / "a.txt").write_text("edited after submission")  # the jobs must not see this
        _until(lambda: jobs.status(submitted[0].id)["state"] == "running")
        states = [jobs.status(j.id) for j in submitted]
        assert [s["state"] for s in states] == ["running", "queued", "queued"]
        assert [s.get("position") for s in states[1:]] == [1, 2] and states[1]["limit"] == 1
        everything = jobs.status()
        assert (everything["running"], everything["queued"], everything["limit"]) == (1, 2, 1)
        text, error = jobs.result(submitted[0].id, wait_s=0)  # not done: its status, not an error
        assert not error and json.loads(text)["state"] == "running" and "call again" in text
        for g in go:
            g.touch()
        for job in submitted:
            text, error = jobs.result(job.id, wait_s=20)
            head, body = text.split("\n", 1)
            seen = json.loads(body)
            assert not error and head.startswith(f"job {job.id}: done") and seen["text"] == "first"
            assert seen["priority"] == "CHECK" and seen["scratch"] == str(job.dir)
            assert not (job.dir / "repo").exists()  # the snapshot goes when the job finishes
        assert all(s["collected"] for s in jobs.status()["jobs"])
        with raises(KeyError, contains="no job 'oot-9'"):
            jobs.status("oot-9")
    finally:
        jobs.close()
    assert not (tmp_path / "scratch").exists()


def test_a_failing_job_is_an_error_result_and_close_kills_running_jobs(tmp_path):
    ws = _workspace(tmp_path)
    jobs = Jobs(tmp_path / "scratch", limit=2, command=_command)
    failing = jobs.submit("oot", ws, lambda snap: [str(snap), "-", "fail"])
    text, error = jobs.result(failing.id, wait_s=20)
    assert error and "exit 1" in text
    stuck = jobs.submit("oot", ws, lambda snap: [str(snap), str(tmp_path / "never")])
    _until(lambda: jobs.status(stuck.id)["state"] == "running")
    pid = stuck.proc.pid
    jobs.close()
    assert stuck.proc.poll() is not None
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert not (tmp_path / "scratch").exists()
    with raises(RuntimeError, contains="session is ending"):
        jobs.submit("oot", ws, lambda snap: [str(snap), "-"])


def test_a_job_past_its_time_is_killed(tmp_path):
    ws = _workspace(tmp_path)
    jobs = Jobs(tmp_path / "scratch", limit=1, command=_command, timeout_s=0.5)
    try:
        job = jobs.submit("oot", ws, lambda snap: [str(snap), str(tmp_path / "never")])
        text, error = jobs.result(job.id, wait_s=20)
        assert error and "killed after 0 s" in text
    finally:
        jobs.close()


def test_background_reply_does_not_point_to_denied_scratch(tmp_path):
    denied = tmp_path / "scratch"
    job_files = denied / "jobs" / "oot-1"
    broker = Broker([TOOLS["oot"]], _workspace(tmp_path), [denied], None, scratch=denied)

    def command(_tool, _arguments):
        return [sys.executable, "-c", f"print({str(job_files / 'compile')!r})"]

    broker.jobs.command = command
    try:
        submitted, error = broker.call("oot_run", {"wait": False})
        assert not error
        text, error = broker.call("oot_result", {"job": json.loads(submitted)["job"], "wait_s": 20})
        assert not error and str(denied) not in text
        assert "<private>/jobs/oot-1/compile" in text
    finally:
        broker.close()


def test_scratch_of_sessions_that_are_gone_is_swept(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", None)
    dead = tmp_path / "merlin-agent-999999999-abc"
    live = tmp_path / f"merlin-agent-{os.getpid()}-abc"
    dead.mkdir()
    live.mkdir()
    assert sweep(tmp_path) == [dead] and live.is_dir()
    mine = session_scratch()
    assert mine.parent == tmp_path and mine.name.startswith(f"merlin-agent-{os.getpid()}-")


# ---- through the broker -----------------------------------------------------------------------


def _broker(tmp_path, command=_command, limit=1):
    ws = _workspace(tmp_path)
    broker = Broker([TOOLS["oot"]], ws, [tmp_path / "hidden"], tmp_path / "broker.jsonl", job_limit=limit,
                    scratch=tmp_path / "scratch")  # fmt: skip
    broker._jobs = Jobs(tmp_path / "scratch" / "jobs", limit, command=command)
    return broker


def test_the_broker_offers_wait_status_and_result(tmp_path):
    broker = _broker(tmp_path)
    try:
        listed = {t["name"]: t for t in broker.handle({"id": 1, "method": "tools/list"})["result"]["tools"]}
        assert {"oot_run", "oot_status", "oot_result"} <= set(listed)
        assert "wait" in listed["oot_run"]["inputSchema"]["properties"]
        assert "wait" not in listed["oot_probe"]["inputSchema"]["properties"]
        assert listed["oot_result"]["inputSchema"]["required"] == ["job"]
        assert "wait=false" in listed["oot_run"]["description"] and "oot_result" in listed["oot_run"]["description"]
        text, error = broker.call("oot_result", {})
        assert error and "missing required argument 'job'" in text
        text, error = broker.call("oot_status", {"job": "oot-1"})
        assert error and "no job 'oot-1'" in text
        text, error = broker.call("oot_status", {"bogus": 1})
        assert error and text.startswith("refused: unknown arguments")
    finally:
        broker.close()


def test_a_background_run_gets_the_agents_bounds_on_a_snapshot(tmp_path):
    seen = []
    broker = _broker(tmp_path, command=lambda tool, argv: seen.append((tool, argv)) or _command(tool, [argv[1], "-"]))
    try:
        text, error = broker.call("oot_run", {"fidelity": "cycle-accurate", "count": 2, "wait": False})
        reply = json.loads(text)
        assert not error and reply["job"] == "oot-1" and reply["state"] in ("queued", "running")
        assert "keep working" in reply["note"]
        text, error = broker.call("oot_result", {"job": "oot-1", "wait_s": 20})
        assert not error and text.startswith("job oot-1: done") and json.loads(text.split("\n", 1)[1])["text"] == "first"
        ((tool, argv),) = seen
        snapshot = tmp_path / "scratch" / "jobs" / "oot-1" / "repo"
        assert tool == "oot" and argv == ["run", str(snapshot), "--fidelity", "cycle-accurate", "--count", "2"]
        # Path checks still apply before anything is queued.
        text, error = broker.call("oot_run", {"repo": str(tmp_path / "hidden"), "wait": False})
        assert error and "not readable" in text and len(seen) == 1
        records = [json.loads(line) for line in (tmp_path / "broker.jsonl").read_text().splitlines()]
        assert records[0]["job"] == "oot-1" and records[0]["action"] == "oot_run"
    finally:
        broker.close()
    assert not (tmp_path / "scratch").exists()


def test_a_background_run_still_cannot_reach_the_fpga(tmp_path, monkeypatch):
    """The real job command: the bounded ``run`` refuses fpga-sim inside the job too."""
    broker = _broker(tmp_path, command=None)
    broker._jobs.close()
    broker._jobs = None  # the broker's own Jobs, running ``python -m merlin.agent.nodes.tools.jobs``
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(REPO / "src"), os.environ.get("PYTHONPATH")])))
    try:
        text, error = broker.call("oot_run", {"fidelity": "fpga-sim", "wait": False})
        assert not error, text
        text, error = broker.call("oot_result", {"job": json.loads(text)["job"], "wait_s": 120})
        assert error and "final grader tiers only" in text and "exit 2" in text
    finally:
        broker.close()


def test_the_broker_removes_its_scratch_when_the_session_ends(tmp_path):
    env = {"PYTHONPATH": str(REPO / "src"), "TMPDIR": str(tmp_path), "PATH": os.environ.get("PATH", "")}
    argv = [sys.executable, "-m", "merlin.agent.nodes.tools.broker", "--tools", "oot", "--workspace",
            str(_workspace(tmp_path)), "--jobs", "3"]  # fmt: skip
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n"
    # stdin closes
    proc = subprocess.run(argv, input=request, capture_output=True, text=True, env=env, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert not list(tmp_path.glob("merlin-agent-*"))
    # SIGTERM mid-session
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    proc.stdin.write(request)
    proc.stdin.flush()
    assert "oot_result" in proc.stdout.readline()
    assert len(list(tmp_path.glob("merlin-agent-*"))) == 1
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=60) == 143
    assert not list(tmp_path.glob("merlin-agent-*"))


# ---- CPU classes ------------------------------------------------------------------------------


def test_priority_is_read_by_name_or_number_and_passed_or_held(tmp_path, monkeypatch):
    monkeypatch.setenv(cpu_pool.POOL_ENV, str(tmp_path / "pool"))
    assert cpu.priority(environ={"MERLIN_CPU_PRIORITY": "check"}) == cpu_pool.CHECK
    assert cpu.priority(environ={"MERLIN_CPU_PRIORITY": "0"}) == cpu_pool.AGENT
    assert cpu.priority(cpu_pool.PREPARE, environ={"MERLIN_CPU_PRIORITY": "nonsense"}) == cpu_pool.PREPARE
    assert cpu.priority(environ={}) == cpu_pool.GRADE
    assert cpu.env(cpu_pool.GRADE) == {"MERLIN_CPU_PRIORITY": "GRADE"} and cpu.name(7) == "7"

    def takes(x, *, priority):
        return x, priority, cpu_pool.status()["held"]

    def holds(x):
        return x, cpu_pool.status()["held"]

    assert cpu.run_at(cpu_pool.CHECK, takes, 1, label="mine") == (1, cpu_pool.CHECK, [])  # the callee takes slots
    assert cpu.run_at(cpu_pool.CHECK, holds, 2, label="mine") == (2, ["mine"])  # else one is held around it


def test_the_agents_blocking_run_takes_a_check_slot_in_the_session_scratch(tmp_path, monkeypatch):
    from merlin.agent.nodes.tools import oot
    from merlin.oot.grading import run as execution

    seen = {}

    def fake_run(repo, **options):
        seen.update(held=cpu_pool.status()["held"], out=options["out"], jobs=options["jobs"])
        assert options["fidelity"] == "cycle-approx"
        return execution.RunReport("spike-timing", options["seed"], [], [])

    monkeypatch.setattr(execution, "run", fake_run)
    monkeypatch.setenv(cpu_pool.POOL_ENV, str(tmp_path / "pool"))
    monkeypatch.setenv(SCRATCH_ENV, str(tmp_path))
    monkeypatch.setenv("MERLIN_CPU_PRIORITY", "CHECK")
    broker = Broker([TOOLS["oot"]], _workspace(tmp_path), [], None)
    broker.call("oot_run", {"count": 1})
    assert seen["out"].parent == tmp_path and seen["jobs"] == 1
    assert seen["held"] == [f"oot_run {seen['out'].name}"]
    assert oot.MAX_COUNT >= 1


def test_the_broker_launch_carries_the_job_limit_and_the_agents_class(tmp_path):
    from merlin.agent.codex.settings import CodexSettings, ConfigError
    from merlin.agent.nodes.tools import BrokerLaunch, toolset

    (server,) = toolset([TOOLS["oot"]], BrokerLaunch(tmp_path, (), tmp_path / "b.jsonl", jobs=4)).mcp
    assert server.command[server.command.index("--jobs") + 1] == "4"
    assert server.env["MERLIN_CPU_PRIORITY"] == "CHECK"  # helpers share the session's broker settings
    assert "oot_status" in server.tools and "oot_result" in server.tools
    assert CodexSettings().jobs == 2 and CodexSettings.from_dict({"jobs": 5}, {}, Path).jobs == 5
    for bad in (0, True, "2"):
        with raises(ConfigError, contains="codex.jobs"):
            CodexSettings(jobs=bad).validate()


def test_grader_tiers_run_in_the_grade_class(tmp_path):
    from merlin.agent.config import GradeTier
    from merlin.agent.nodes.steps.grade import CommandGrader

    script = tmp_path / "tier.py"
    script.write_text(
        "import json, os\n"
        "print(json.dumps({'passed': True, 'summary': os.environ.get('MERLIN_CPU_PRIORITY'),\n"
        "                  'checks': [{'name': 'ok', 'passed': True}]}))\n"
    )
    tier = GradeTier("t", (sys.executable, str(script)), tmp_path, timeout_s=30)
    assert CommandGrader(tier).grade(tmp_path, 0, tmp_path).summary == "GRADE"
    override = CommandGrader(tier, env={"MERLIN_CPU_PRIORITY": "PREPARE"})
    assert override.grade(tmp_path, 0, tmp_path).summary == "PREPARE"


def test_pass_comparison_advertises_the_available_result_action(tmp_path):
    broker = Broker([TOOLS["oot"], TOOLS["ablation"]], _workspace(tmp_path), [], tmp_path / "calls.jsonl")
    verdict = {"decision": "mixed", "pass": "join", "cycles": {}}
    broker._jobs = Jobs(tmp_path / "jobs", 1, command=lambda *_: [sys.executable, "-c", f"print({json.dumps(verdict)!r})"])
    try:
        text, error = broker.call("oot_compare", {"without": "join", "wait": False})
        assert not error
        submitted = json.loads(text)
        assert all(name in submitted["note"] and name in broker.actions for name in ("oot_status", "oot_result"))
        text, error = broker.call("oot_result", {"job": submitted["job"]})
        assert not error and json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[-1])["comparison"] == verdict
    finally:
        broker.close()
