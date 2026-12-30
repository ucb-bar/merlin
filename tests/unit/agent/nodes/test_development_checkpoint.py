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
    assignment["functional"] = {x: {"family": "attention-decode"} for x in ("s", "m", "l")}
    assert checkpoint.witnesses(assignment, "attention-decode") == ["s", "kv", "m", "kv-tail", "l"]
    with pytest.raises(ValueError):
        checkpoint.witnesses(assignment, "held-out")


def test_checkpoint_comparisons_are_isolated_and_deduplicated(tmp_path, monkeypatch):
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
        (repo / "edit").write_text("new interactive snapshot")
        monkeypatch.setattr(broker.jobs, "available_exploration", lambda: 3)
        monkeypatch.setattr(cpu_pool, "status", lambda: dict(queued=0, held_cpus=0, capacity=3))
        auto = checkpoint.submit(broker, TOOLS["development"], {}, requested="a")
        assert [job["value"] for job in auto["jobs"]] == [2, 1, 3]
        for row in auto["jobs"]:
            text, error = broker.jobs.result(row["job"], wait_s=10)
            assert not error
            assert json.loads(text.split("\n", 1)[1])["values"]["slots"] == row["value"]
        assert json.loads(path.read_text())["values"] == {"slots": 2}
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


def test_author_limit_caps_current_workers_without_dropping_future_roles(monkeypatch):
    from types import SimpleNamespace

    from merlin.agent.team import author_width

    monkeypatch.setenv("MERLIN_CPUS", "15")
    stage = SimpleNamespace(max_concurrent_authors=None)
    driver = SimpleNamespace(parallel=None)
    assert author_width(driver, stage, 6) == 6
    assert author_width(driver, stage, 25) == 15
    stage.max_concurrent_authors = 4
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


def test_checkpoint_counts_live_cpu_leases_once(monkeypatch):
    pool = dict(capacity=15, held_cpus=10, queued=0)
    monkeypatch.setattr(cpu_pool, "status", lambda: pool)
    jobs = object.__new__(Jobs)
    jobs.limit = 13
    jobs._running = lambda: 7
    assert jobs._spare_capacity() == 5
    pool["held_cpus"] = 7
    assert jobs._spare_capacity() == 5  # Leave one local lane for interactive checks.
    pool["queued"] = 1
    assert jobs._spare_capacity() == 0


def test_family_needs_all_receipts_on_one_audited_snapshot(tmp_path):
    from merlin.agent.early import ready_rounds
    from merlin.agent.state import RoundRecord, RunState

    state = RunState(name="lead")
    requirements = {"family": ("math", "offload")}
    for i, tier in enumerate(requirements["family"]):
        row = RoundRecord(i, "ok", None, {}, {"clean": True}, None, None, 0, digest=str(i), pending=True)
        state.rounds.append(row)
        folder = tmp_path / "rounds" / f"{i:03d}" / "readiness"
        folder.mkdir(parents=True)
        receipt = dict(digest=row.digest, tier=tier, checks=1, completed_at=i)
        (folder / "0.json").write_text(json.dumps(receipt))
    state.save(tmp_path)
    assert not list(ready_rounds(tmp_path, requirements))
    for digest, checks in [("0", 1), ("1", 0), ("1", 1)]:
        data = dict(digest=digest, tier="math", checks=checks, completed_at=3)
        (folder / "1.json").write_text(json.dumps(data))
        assert bool(list(ready_rounds(tmp_path, requirements))) == (digest == "1" and checks > 0)
    row.audit["clean"] = False
    state.save(tmp_path)
    assert not list(ready_rounds(tmp_path, requirements))


def test_first_pass_starts_only_its_owner_before_the_rest_of_the_panel(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from merlin.agent.early import _triggers
    from merlin.agent.state import RoundRecord, RunState

    row = RoundRecord(0, "ok", None, {}, {"clean": True}, None, None, 0, digest="abc", pending=True)
    state = RunState(name="lead", rounds=[row])
    state.save(tmp_path)
    folder = tmp_path / "rounds" / "000"
    monkeypatch.setenv("MERLIN_ROUND_DIR", str(folder))
    monkeypatch.setenv("MERLIN_PROGRESS_TIER", "panel")
    requirements = {"owner": ("shared", "panel", "sibling"), "peer": ("shared", "other")}
    families = {"owner": {"evidence_tiers": ["panel", "sibling"]}, "peer": {"evidence_tiers": ["other"]}}
    engine = SimpleNamespace(engine=SimpleNamespace(fidelity="cycle-approx"), engine_build=dict(pinned=True))
    result = SimpleNamespace(passed=True, program="good")
    monkeypatch.setenv("MERLIN_SNAPSHOT_DIGEST", "old")
    panel._publish_case(engine, 0, result)
    monkeypatch.setenv("MERLIN_SNAPSHOT_DIGEST", "abc")
    monkeypatch.setenv("MERLIN_FINAL", "1")
    panel._publish_case(engine, 1, result)
    monkeypatch.delenv("MERLIN_FINAL")
    panel._publish_case(engine, 2, SimpleNamespace(passed=False, program="bad"))
    panel._publish_case(engine, 3, result)
    assert not list(_triggers(tmp_path, requirements, families))
    ready = folder / "readiness"
    ready.mkdir()
    (ready / "0.json").write_text(json.dumps(dict(digest="abc", tier="shared", checks=1, completed_at=0)))
    (name, snapshot, _, trigger), = _triggers(tmp_path, requirements, families)
    assert name == "owner" and snapshot.pending and trigger["program"] == "good"
    assert len(list((folder / "passing").glob("*.json"))) == 2
    row.audit["clean"] = False
    state.save(tmp_path)
    assert not list(_triggers(tmp_path, requirements, families))


def test_worker_scores_one_execution_without_running_the_siblings(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from merlin.agent.nodes.steps.grade import Ladder

    ladder = Ladder([], measure=[SimpleNamespace(tier=SimpleNamespace(name="perf"))],
                    tuning_witness=("gate", "case"))
    metrics = dict(fidelity="cycle-approx", engine_build={"pinned": True}, cycles_by_program={"case": 500},
                   profile_by_program={"case": {"timing_complete": True, "estimated_cycles": 500}})
    result = Verdict(True, (Check("gate/case", True),), metrics_by_tier={"gate": metrics})
    monkeypatch.setattr(ladder, "_ladder", lambda *_: result)
    measured = ladder.grade(tmp_path, 0, tmp_path).measured["perf"]
    assert measured["metrics"]["cases_per_million_cycles"] == 2000
    assert measured["metrics"]["provisional"] and "speedup" not in measured["metrics"]
    for invalid in ({}, {"case": 0}, {"case": 100}, {"other": 500}, {"case": 500, "other": 600}):
        metrics["cycles_by_program"] = invalid
        assert not ladder.grade(tmp_path, 0, tmp_path).measured["perf"]["passed"]
    metrics["cycles_by_program"] = {"case": 500}
    metrics["engine_build"]["pinned"] = False
    assert not ladder.grade(tmp_path, 0, tmp_path).measured["perf"]["passed"]


def test_broker_matches_both_published_operands_and_source(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from merlin.agent.public_cases import assignments, selected
    from merlin.testgen.workload import public_tests

    (tmp_path / "sample").mkdir()
    declared = {}
    for name in ("input.mlir", "inputs.npz"):
        path = tmp_path / "sample" / name
        path.write_bytes(name.encode())
        declared[f"sample/{name}"] = sha256_file(path)
    (tmp_path / public_tests.INDEX).write_text(json.dumps(dict(schema=public_tests.SCHEMA, files=declared)))
    bundle, gate = tmp_path / "bundle.json", tmp_path / "gate.json"
    argv = ("grade-panel", "--kind", "functional", "--panel-env", "TEST_PANEL", "--require-dispatch", "exact")
    tier = SimpleNamespace(argv=argv, measure=False, final=False, advisory=False)
    config = SimpleNamespace(tiers=[tier], public_tests=tmp_path)
    monkeypatch.setenv("TEST_PANEL", str(gate))
    for changed in ("model.mlir", "inputs.npz", None):
        files = {src: dict(sha256="0" * 64 if src == changed else declared[f"sample/{dst}"])
                 for src, dst in [("model.mlir", "input.mlir"), ("inputs.npz", "inputs.npz")]}
        bundle.write_text(json.dumps(dict(programs=[dict(name="sample", files=files)])))
        binding = dict(path=bundle.name, sha256=sha256_file(bundle))
        row = dict(family="group", program="sample", artifacts={"bundle": binding})
        gate.write_text(json.dumps(dict(schema="merlin.functional_gate.v1", replay={"ok": True},
                                        selected=["sample"], full_cases={"sample": row})))
        cases = assignments(config, {"group"})
        assert bool(cases) == (changed is None)
    assert not assignments(config, {"other"})
    assert selected({"functional": cases}, "sample") == (gate, "exact")
    gate.write_text("{}")
    with pytest.raises(ValueError, match="changed after assignment"):
        selected({"functional": cases}, "sample")


def test_batch_collect_preserves_job_details_and_turn_deadline(tmp_path, monkeypatch):
    repo = tmp_path / "workspace"
    repo.mkdir()
    public = tmp_path / "panel"
    public.write_text("{}")
    bindings = {"development": {"assignment": public, "panel": public, "bundle": tmp_path}}
    broker = Broker([TOOLS["development"]], repo, [], None, bindings)
    result = {"case": "public", "passed": True, "estimated_cycles": 123, "activity": {"loads": 5}}
    jobs = Jobs(tmp_path / "jobs", 2, command=lambda tool, argv: [sys.executable, "-c", argv[0]])
    broker._jobs = jobs
    try:
        good = jobs.submit("development", repo, lambda p: [f"print({json.dumps(result)!r})"])
        failed = jobs.submit("development", repo, lambda p: ["print('invalid report')"])
        ids = [good.id, failed.id]
        text, error = broker.call("development_results", {"jobs": ids, "wait_s": 5})
        assert not error
        a, b = json.loads(text)
        assert a["estimated_cycles"] == 123 and "activity" not in a
        assert "error" in b and "passed" not in b
        assert "activity" in broker.call("development_result", {"job": good.id})[0]
        assert broker.call("development_results", {"jobs": [good.id] * 2})[1]
        assert broker.call("development_results", {"jobs": ["unknown-1"]})[1]
        waiting = jobs.submit("development", repo, lambda p: ["import time; time.sleep(30)"])
        broker.deadline = 1
        reply = broker.handle({"id": 1, "method": "tools/call", "params": {
            "name": "development_results", "arguments": {"jobs": [waiting.id]}}})
        payload, note = reply["result"]["content"]
        assert json.loads(payload["text"])[0]["state"] in {"running", "queued"}
        assert "Finish and report" in note["text"]
    finally:
        jobs.close()


def test_tied_provisional_score_retains_one_audited_alternative():
    from merlin.agent.state import RoundRecord, RunState

    run = RunState("experiment", best_round=0, decided=5)
    for i, (program, cycles) in enumerate([("a", 40), ("a", 40), ("b", 40), ("a", 50), ("a", 40)]):
        measured = {"speed": {"passed": True, "metrics": {
            "provisional": True, "cycles_by_program": {program: cycles}}}}
        verdict = Verdict(True, (), measured=measured)
        run.rounds.append(RoundRecord(i, "completed", None, verdict.to_dict(), {"clean": i != 4}, None,
                                      None, 1, commit=f"commit{i}", digest=f"digest{i}"))
    assert [x.index for x in recovery._proposals(run, ["speed"])] == [0, 1]
    run.rounds[1].digest = run.rounds[0].digest
    assert [x.index for x in recovery._proposals(run, ["speed"])] == [0]


def test_speculative_processes_share_one_admission_limit(tmp_path, monkeypatch):
    import time

    monkeypatch.setenv("MERLIN_CPUS", "2")
    monkeypatch.setenv("MERLIN_CPU_POOL", str(tmp_path / "pool"))
    repo = tmp_path / "ws"
    repo.mkdir()
    release = tmp_path / "finish"
    script = f"import time, pathlib\nwhile not pathlib.Path({str(release)!r}).exists(): time.sleep(0.01)"
    workers = [Jobs(tmp_path / str(i), 3, command=lambda *_: [sys.executable, "-c", script]) for i in range(2)]
    try:
        tasks = [(worker, worker.submit("probe", repo, lambda _: [], speculative=True))
                 for _ in range(2) for worker in workers]
        until = time.monotonic() + 5
        while sum(t.started is not None for _, t in tasks) < 2 and time.monotonic() < until:
            time.sleep(0.01)
        time.sleep(0.3)
        assert sum(t.state == "running" for _, t in tasks) == 2
        release.touch()
        for worker, task in tasks:
            assert not worker.result(task.id, wait_s=5)[1]
            assert task.state == "done"
    finally:
        for worker in workers:
            worker.close()


def test_worker_intent_and_promotions_are_pull_based_and_scoped(tmp_path):
    from merlin.agent import coordination

    repo = tmp_path / "compiler"
    repo.mkdir()
    first, second = coordination.assign(tmp_path, ["general", "specialist"])
    binding = {"development": {"assignment": tmp_path / "public"}}
    tools = [TOOLS["development"]]
    for slot, inputs in ((None, binding), (first, {})):
        assert "development_team" not in Broker(tools, repo, [], None, inputs, team_slot=slot).actions
    a, b = [Broker(tools, repo, [], None, binding, team_slot=slot) for slot in (first, second)]
    assert a.call("development_team", {"worker": 1})[1]
    assert a.call("development_team", {"topic": "private/path", "phase": "testing"})[1]
    assert not a.call("development_team", {"topic": "movement", "phase": "editing"})[1]
    assert not second.exists()
    coordination.integrated(tmp_path, "a" * 40, [
        {"arm": 0, "status": state, "commit": key * 40, "score": 9}
        for key, state in [("b", "accepted"), ("c", "discarded")]
    ])
    message = {"method": "tools/call", "id": 1, "params": {"name": "development_status"}}
    try:
        content = b.handle(message)["result"]["content"]
        change = json.loads(content[1]["text"].removeprefix("Team update "))
        assert change["worker"] == 1
        peer, = change["peers"]
        assert (peer["worker"], peer["topic"], peer["phase"]) == (0, "movement", "editing")
        assert change["integration"] == {"incumbent": "a" * 12, "changes": [
            {"worker": 0, "status": "accepted", "proposal": "b" * 12}]}
        assert len(b.handle(message)["result"]["content"]) == 1
        other, = coordination.assign(tmp_path / "other", ["general"])
        assert coordination.exchange(other)["peers"] == []
    finally:
        a.close()
        b.close()


def test_automatic_replays_respect_priority_idle_capacity_and_snapshot(tmp_path, monkeypatch):
    from merlin.agent import coordination

    repo = tmp_path / "compiler"
    repo.mkdir()
    source = repo / "lower.py"
    source.write_text("# original")
    panel_file = tmp_path / "panel"
    panel_file.write_text("{}")
    assignment = tmp_path / "assigned"
    assignment.write_text(json.dumps({"cases": list("abcde"), "panel_sha256": sha256_file(panel_file)}))
    binding = {"development": {"assignment": assignment, "panel": panel_file, "bundle": tmp_path}}
    slot, = coordination.assign(tmp_path, ["general"])
    log = tmp_path / "stages/opt/gen-1/arm-2/broker/author.jsonl"
    broker = Broker([TOOLS["development"]], repo, [], log, binding, job_limit=5, team_slot=slot)
    broker._jobs = jobs = Jobs(tmp_path / "jobs", 5, command=lambda *_: [sys.executable, "-c", "pass"])
    pool = {"capacity": 4, "held_cpus": 0, "queued": 0}
    monkeypatch.setattr(cpu_pool, "status", lambda: pool)

    def replay(case):
        text, error = broker.call("development_replay", {"case": case, "wait": False})
        assert not error, text
        return json.loads(text)

    try:
        assert broker.call("development_replay", {"case": "hidden", "wait": False})[1]
        assert not jobs.jobs
        # Hold the launcher while checking exact job ordering.
        with jobs._cond:
            batch = replay("e")
            a, b, c = batch["also_submitted"]
            assert [a["case"], b["case"], c["case"]] == list("abc")
            assert replay("c")["job"] == c["job"]
            assert jobs.queue == [batch["job"], c["job"], a["job"], b["job"]]
            assert not jobs.jobs[c["job"]].speculative
            assert replay("d")["also_submitted"] == []
            assert len(jobs.jobs) == 5
        for job in list(jobs.jobs):
            assert jobs.collect(job, 10)[0]["exit_code"] == 0
        source.write_text("# revised")
        pool["queued"] = 1
        revised = replay("e")
        assert revised["snapshot"] != batch["snapshot"] and not revised["also_submitted"]
        assert jobs.collect(revised["job"], 10)[0]["exit_code"] == 0
        source.write_text("# final")
        pool["queued"] = 0
        broker.deadline = 1
        assert not replay("a")["also_submitted"]
    finally:
        broker.close()
    stats = telemetry.development_work(tmp_path)
    assert stats["submitted"] == 7 and stats["collected"] == 6
    assert stats["speculative"] == 2 and stats["sessions"] == 1
    assert sum(stats.get(k, 0) for k in ("finished", "cancelled", "never_started")) == 7
    from merlin.common.disk import compress

    compress(log.with_suffix(".development.jsonl"))
    assert telemetry.development_work(tmp_path) == stats
