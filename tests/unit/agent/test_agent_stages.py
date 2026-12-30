"""Stages: functional, performance and full-model stages, each generations of arms seeded from the incumbent.

Every agent run is the real architect with a scripted author (:class:`Scripted`, module-level so arms can
run in spawned processes); its steps come from ``scripts.json``, keyed by the run's place under
``stages/``. Every grade is a real command tier: the requantize example's ``public`` tier, the ``perf``
measure tier of ``scripted.py`` (the speedup the author writes on the kernel's first line), and marker
tiers (:data:`MARK`) that fail when the kernel holds ``# <tier>-fail``.
"""

import json
import os
from dataclasses import replace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from time import time

import pytest

from tests.assertions import raises
from scripted import EXAMPLE, RIGHT, WRONG, ScriptedRunner, measure_tier, report, scored

from merlin.agent import Architect, ConfigError, load_config, stages
from merlin.agent.architect import RunError
from merlin.agent.config import Budget
from merlin.agent.codex import TurnStatus
from merlin.agent.nodes.steps.grade import Check, CommandGrader, Verdict
from merlin.agent.state import RunState
from merlin.common import cpu_pool
from merlin.oot.repository import versions

SCRIPTS = "MERLIN_TEST_STAGE_SCRIPTS"
TIER_LOG = "MERLIN_TEST_STAGE_TIER_LOG"

MARK = """import json, os, sys
name = sys.argv[1]
text = open(os.path.join(os.environ["MERLIN_LOOP_WORKSPACE"], "kernel.py")).read()
bad = f"# {name}-fail" in text
if os.environ.get("MERLIN_TEST_STAGE_TIER_LOG"):
    with open(os.environ["MERLIN_TEST_STAGE_TIER_LOG"], "a") as log:
        log.write(json.dumps({"tier": name, "seed": os.environ.get("MERLIN_EVAL_SEED"),
                              "baseline": os.environ.get("MERLIN_BASELINE"), "final": os.environ.get("MERLIN_FINAL"),
                              "priority": os.environ.get("MERLIN_CPU_PRIORITY")}) + "\\n")
metrics = {"estimate_s": 12.5, "layers": 7} if name == "estimate" else {}
print(json.dumps({"passed": not bad, "summary": name, "metrics": metrics,
                  "checks": [{"name": "ok", "passed": not bad, "detail": f"{name} marker found" if bad else ""}]}))
"""


class Scripted:
    """The architect with a scripted author: steps from ``$MERLIN_TEST_STAGE_SCRIPTS`` by the run's key.

    A step is a kernel source (or None: no change), or ``{"source": ..., "status": "did_not_run"}``.
    Every start is appended to ``calls.jsonl`` beside the scripts.
    """

    def __init__(self, config, extra_deny=()):
        self.config, self.extra_deny = config, list(extra_deny)

    def run(self, resume=False):
        path = Path(os.environ[SCRIPTS])
        parts = self.config.run_dir.parts
        key = "/".join(parts[len(parts) - parts[::-1].index("stages") :])
        with (path.parent / "calls.jsonl").open("a") as calls:
            calls.write(json.dumps({"key": key, "resume": resume, "deny": [str(p) for p in self.extra_deny]}) + "\n")
        steps = []
        for step in json.loads(path.read_text())[key]:
            if isinstance(step, dict):
                steps.append((step.get("source"), TurnStatus(step["status"]), report()))
            else:
                steps.append((step, TurnStatus.COMPLETED, report()))
        runner = ScriptedRunner(self.config.workspace, steps)
        architect = Architect(self.config, runners={"author": runner}, sleep=lambda s: None,
                              extra_deny=self.extra_deny)  # fmt: skip
        return architect.run(resume=resume)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setenv(SCRIPTS, str(tmp_path / "scripts.json"))
    monkeypatch.setenv(TIER_LOG, str(tmp_path / "tiers.jsonl"))


def script(tmp_path, steps):
    (tmp_path / "scripts.json").write_text(json.dumps(steps))


def calls(tmp_path):
    path = tmp_path / "calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def tier_log(tmp_path):
    path = tmp_path / "tiers.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def test_assignments_are_disjoint_and_prioritize_missing_and_regressed_cases():
    metrics = {"cycles_by_program": {"large": 100, "regression": 20, "small": 10},
               "speedup_by_program": {"regression": 0.9}, "lost_timing": ["untimed"],
               "profile_by_program": {"large": {"busy_cycles": {"mesh": 90, "dma": 43}},
                                      "small": {"engine_utilization": {"Matrix0": 0.15, "DMA0": 0.75}}}}
    verdict = Verdict(True, measured={"perf": {"metrics": metrics}})
    assignments = stages.assign_performance_cases(verdict, stages.Objective("perf"), 2)
    assert [[row["case"] for row in arm] for arm in assignments] == [["untimed", "large"], ["regression", "small"]]
    assert assignments[0][1]["busy_resource"] == "mesh"
    assert assignments[1][1]["busy_resource"] == "DMA0"


class TeamAuthor:
    """Write small compiler changes, then let the real architect grade and checkpoint them."""

    def __init__(self, config, extra_deny=()):
        self.config, self.extra_deny = config, extra_deny

    def run(self, resume=False):
        config = self.config

        class Author(ScriptedRunner):
            def run_turn(self, request):
                index = len(self.requests)
                if config.run_dir.parts[-3] == "functional":
                    (self.workspace / "kernel.py").write_text(RIGHT)
                elif config.run_dir.name == "reconcile":
                    (self.workspace / "kernel.py").write_text(scored(1.2))
                    (self.workspace / "residency.txt").write_text("1.3\n")
                    (self.workspace / "common.py").write_text("# combined\n")
                elif config.run_dir.name == "arm-0":
                    (self.workspace / "kernel.py").write_text(scored(1.2))
                else:
                    (self.workspace / "residency.txt").write_text("1.3\n" if not index else "1.4\n")
                    if index:
                        (self.workspace / "kernel.py").write_text(WRONG)
                if (config.run_dir.parts[-3] == "performance" and config.run_dir.name.startswith("arm-")
                        and os.getenv("MERLIN_TEST_CONFLICT")):
                    (self.workspace / "common.py").write_text(f"# {config.run_dir.name}\n")
                return super().run_turn(request)

        completed = (None, TurnStatus.COMPLETED, report())
        runner = Author(config.workspace, [completed, completed])
        return Architect(config, runners={"author": runner}, extra_deny=self.extra_deny).run(resume=resume)


@pytest.mark.parametrize("lanes, conflict, adaptive", [
    (1, False, False), (2, False, False), (2, True, False), (2, True, True), (2, False, True),
])
def test_team_integrates_complementary_graded_snapshots(tmp_path, monkeypatch, lanes, conflict, adaptive):
    if conflict:
        monkeypatch.setenv("MERLIN_TEST_CONFLICT", "1")
    team_stage = PERFORMANCE | {
        "tiers": [*PERFORMANCE["tiers"], "estimate"], "arms": 2, "assign_cases": True,
        "case_tiers": [["perf"], ["estimate"]], "focus": ["dense", "residency"],
        "objective": PERF | {"minimums": {"estimate": 1.0}},
        "repair": False, "team": True, "integration_lanes": lanes, "reconcile_rounds": int(conflict),
    }
    path = write_config(tmp_path, [FUNCTIONAL, team_stage])
    (tmp_path / "graders" / "mark.py").write_text(MARK.replace(
        'metrics = {"estimate_s": 12.5, "layers": 7} if name == "estimate" else {}',
        'from pathlib import Path\n'
        'candidate = Path(os.environ["MERLIN_LOOP_WORKSPACE"]) / "residency.txt"\n'
        'metrics = {"speedup": float(candidate.read_text()) if candidate.exists() else 1.0} '
        'if name == "estimate" else {}',
    ))
    p = stages.load(path, load_config(path, run_dir=tmp_path / "run"))
    if adaptive:
        p = replace(p, workflow={"allocation": "adaptive", "families": {None: {"evidence_tiers": []}}})
        monkeypatch.setattr(cpu_pool, "capacity", lambda: 15)
    d = stages.StageDriver(p, architect=TeamAuthor)
    assert d.run() == "done"
    team = record(p)["stages"][1]["generations"][0]["team"]
    assert team["integration_lanes"] == lanes
    feedback = p.run_dir / "stages/performance/gen-0/arm-1/team-feedback.md"
    assert team["incumbent"]["commit"][:12] in feedback.read_text()
    if conflict:
        assert team["reconciliation"]["outcome"] == "accepted"
        assert tree(p, "performance", "common.py") == "# combined\n"
    assert team["accepted"] == 2
    assert sorted(team["best_speedups"].values()) == [1.2, 1.3]
    assert tree(p, "performance") == scored(1.2)
    assert tree(p, "performance", "residency.txt") == "1.3\n"
    specialist = RunState.load(p.run_dir / "stages/performance/gen-0/arm-1")
    assert not specialist.rounds[1].verdict_obj.passed
    assert all(p["round"] == 0 for p in team["proposals"].values() if p["status"] == "accepted")


@pytest.mark.parametrize("allocation", ["adaptive", "fixed"])
def test_missing_measurement_gets_one_early_recheck_per_incumbent(allocation):
    from collections import deque
    from types import SimpleNamespace

    from merlin.agent.team import Team

    def proposal(tier, value):
        return {"focused_scores": {tier: value}, "arm": 0, "round": 0}

    first = proposal("measured", 1.2)
    later = proposal("measured", 1.3)
    repair = proposal("untimed", 1.1)
    second = proposal("untimed", 1.2)
    team = SimpleNamespace(
        driver=SimpleNamespace(plan=SimpleNamespace(workflow={"allocation": allocation})),
        team={"seed_grade": {"error": None}}, incumbent=SimpleNamespace(commit="seed"),
        stage=SimpleNamespace(objective=stages.Objective("perf")), reference={}, proposals={},
        peak={"measured": 1.0}, pending=deque([first, later, repair, second]),
    )
    if allocation == "fixed":
        assert Team.next_proposal(team) is first
        return
    assert Team.next_proposal(team) is repair
    assert repair["priority_recheck"] == ["untimed"]
    assert Team.next_proposal(team) is later
    team.incumbent.commit = "changed"
    assert Team.next_proposal(team) is second
    assert Team.next_proposal(team) is first
    assert team.peak == {"measured": 1.0}


def test_team_preserves_a_verified_improvement_without_complete_timing(tmp_path):
    team_stage = PERFORMANCE | {
        "tiers": [*PERFORMANCE["tiers"], "estimate"], "arms": 2, "assign_cases": True,
        "case_tiers": [["perf"], ["estimate"]], "focus": ["dense", "convolution"],
        "objective": PERF | {"minimums": {"estimate": 1.0}},
        "repair": False, "team": True, "keep_verified_improvements": True,
    }
    path = write_config(tmp_path, [FUNCTIONAL, team_stage])
    marker = tmp_path / "graders" / "mark.py"
    marker.write_text(marker.read_text().replace('{"estimate_s": 12.5, "layers": 7}', '{"speedup": None}'))
    p = stages.load(path, load_config(path, run_dir=tmp_path / "run"))
    assert stages.StageDriver(p, architect=TeamAuthor).run() == "done"
    performance = record(p)["stages"][1]
    assert tree(p, "performance") == scored(1.2)
    assert performance["performance_qualified"] is False
    assert performance["generations"][0]["team"]["accepted"] == 1


def test_continuation_pins_the_functional_commit_and_runs_only_performance(tmp_path):
    from dataclasses import replace

    from merlin.agent.study import _stage_driver

    p = plan(tmp_path, [FUNCTIONAL, PERFORMANCE])
    script(tmp_path, {"functional/gen-0/arm-0": [RIGHT, RIGHT],
                      "performance/gen-0/arm-0": [scored(1.2), scored(1.4)]})
    assert driver(p).run(only="functional") == "done"
    commit = record(p)["stages"][0]["commit"]
    run_dir = tmp_path / "continuation"
    config = replace(p.base, run_dir=run_dir, workspace=run_dir / "workspace", eval_seed=11)
    d = _stage_driver(config, (), architect=Scripted, continuation=stages.Seed(p.run_dir, commit))
    assert d.run(defer_final=True, authoring_seconds=30, grading_drain_seconds=5) == "done"
    saved = json.loads((run_dir / "stages.json").read_text())
    assert saved["continuation"] and saved["requested_seed"]["ref"] == commit
    assert [stage["name"] for stage in saved["stages"]] == ["performance"]


def test_stage_brief_reports_authoring_wall_clock_separately_from_agent_cap():
    budget = Budget(max_wall_s=14_400, round_timeout_s=2_700)
    lines = stages._budget_lines(budget, remaining_authoring=600)
    assert "About 600 seconds remained on the stage authoring wall clock" in lines
    assert "The agent-active time cap is 14,400 seconds." in lines
    assert "A turn is cut after 2,700 seconds." in lines


def test_continuation_rejects_unpromoted_and_mixed_seeds(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from merlin.agent import study

    p = plan(tmp_path, [FUNCTIONAL])
    script(tmp_path, {"functional/gen-0/arm-0": [scored(1.0), scored(1.0)]})
    assert driver(p).run() == "done"
    seed = stages.Seed(p.run_dir, record(p)["incumbent"]["commit"])
    target = SimpleNamespace(path=tmp_path / "config", out=tmp_path / "comparison")
    monkeypatch.setattr(study, "read_settings", lambda _: {"start": "frozen"})
    with pytest.raises(RunError, match="promoted tag"):
        study._check_continuation(target, stages.Seed(p.run_dir, "0" * 40))
    study._check_continuation(target, seed)
    assert not target.out.exists()
    study._check_continuation(target, seed, reserve=True)
    pin = target.out / "continuation.json"
    assert json.loads(pin.read_text())["commit"] == seed.ref
    pin.write_text("{}")
    with pytest.raises(RunError, match="different promoted seed"):
        study._check_continuation(target, seed, reserve=True)


def test_continuation_clock_starts_after_successful_seed_grading(tmp_path, monkeypatch):
    from dataclasses import replace

    from merlin.agent.study import _stage_driver

    p = plan(tmp_path, [FUNCTIONAL, PERFORMANCE])
    script(tmp_path, {"functional/gen-0/arm-0": [scored(1.0), scored(1.0)],
                      "performance/gen-0/arm-0": [scored(1.2), scored(1.4)]})
    assert driver(p).run(only="functional") == "done"
    commit = record(p)["stages"][0]["commit"]
    run_dir = tmp_path / "continuation"
    config = replace(p.base, run_dir=run_dir, workspace=run_dir / "workspace", eval_seed=11)
    d = _stage_driver(config, (), architect=Scripted, continuation=stages.Seed(p.run_dir, commit))
    options = {"defer_final": True, "authoring_seconds": 30, "grading_drain_seconds": 5,
               "qualify_seed_before_authoring": True}
    grade = d._grades

    check_dir = tmp_path / "qualify"
    check_config = replace(config, run_dir=check_dir, workspace=check_dir / "workspace")
    check = _stage_driver(check_config, (), continuation=stages.Seed(p.run_dir, commit))
    report = check.qualify_seed()
    assert report["passed"] and report["commit"] == commit
    assert report["objectives"] == ["perf"] and (check_dir / "qualification.json").is_file()
    assert not (check_dir / "stages.json").exists() and not (check_dir / "oot.git").exists()

    def unavailable(stage, record, candidates):
        assert "authoring_deadline" not in d.record
        return {"seed": Verdict(False, summary="simulator unavailable")}

    monkeypatch.setattr(d, "_grades", unavailable)
    assert d.run(**options) == "interrupted"
    assert "authoring_deadline" not in d.record
    assert d.record["stages"][0]["seed_qualification_error"] == "simulator unavailable"
    grades = run_dir / "stages/performance/grades"
    assert not (grades / f"{commit}.json").exists()
    assert json.loads((grades / f"{commit}.seed-refusal.json").read_text())["summary"] == "simulator unavailable"
    def failed_measurement(stage, record, candidates):
        return {"seed": Verdict(True, measured={"perf": {
            "passed": False, "summary": "comparison failed", "metrics": {"speedup": 1.0},
        }})}

    monkeypatch.setattr(d, "_grades", failed_measurement)
    assert d.run(resume=True, **options) == "interrupted"
    assert "authoring_deadline" not in d.record
    assert "comparison failed" in d.record["stages"][0]["seed_qualification_error"]
    monkeypatch.setattr(d, "_grades", grade)
    assert d.run(resume=True, **options) == "done"
    stage = d.record["stages"][0]
    assert "seed_qualification_error" not in stage
    assert stage["seed_qualification_started_at"] < stage["authoring_started_at"]
    assert d.record["authoring_deadline"] == pytest.approx(stage["authoring_started_at"] + 30, abs=0.1)
    assert d.record["grading_deadline"] == d.record["authoring_deadline"] + 5


def test_integration_merges_disjoint_edits_and_reports_conflicts(tmp_path):
    path = tmp_path / "history.git"
    tree = tmp_path / "tree"
    tree.mkdir()
    versions.init(path)
    source = tree / "pipeline.py"
    lines = [f"operation_{n}()\n" for n in range(12)]
    source.write_text("".join(lines))
    base = versions.commit(path, tree, "seed")
    source.write_text("".join(["new_lead()\n", *lines[1:]]))
    lead = versions.commit(path, tree, "lead")
    source.write_text("".join([*lines[:-1], "new_specialist()\n"]))
    specialist = versions.commit(path, tree, "specialist")
    combined, reason = versions.combine(path, base, lead, specialist)
    assert not reason
    assert versions.git(path, "show", f"{combined}:pipeline.py").splitlines() == [
        "new_lead()", *(line.strip() for line in lines[1:-1]), "new_specialist()",
    ]
    source.write_text("".join(["different_lead()\n", *lines[1:]]))
    conflict = versions.commit(path, tree, "alternative")
    assert versions.combine(path, base, lead, conflict) == (None, "overlapping edits in pipeline.py")


def test_overlay_pins_base_and_preserves_tier_order(tmp_path):
    from merlin.agent.config import read_settings, settings_digest

    base = tmp_path / "run.json"
    base.write_text(json.dumps({"stages": [{"name": "performance", "arms": 2, "objective": {"tier": "dense"}}],
                                "grader": {"tiers": [{"name": "public"}, {"name": "dense", "measure": True}]}}))
    overlay = tmp_path / "exploration.json"
    overlay.write_text(json.dumps({"extends": base.name, "stages": {"performance": {"assign_cases": True}},
                                   "grader": {"tiers": {"public": {"gate_group": "coverage"}}}}))
    settings = read_settings(overlay)
    assert settings["stages"][0] == {"name": "performance", "arms": 2, "objective": {"tier": "dense"},
                                    "assign_cases": True}
    assert settings["grader"]["tiers"] == [{"name": "public", "gate_group": "coverage"},
                                          {"name": "dense", "measure": True}]
    pinned = settings_digest(overlay)
    qualified = tmp_path / "qualified.json"
    qualified.write_text(json.dumps({"extends": overlay.name, "grader": {"tiers": {"dense": {"timeout_s": 90}}}}))
    assert read_settings(qualified)["grader"]["tiers"][-1] == {"name": "dense", "measure": True, "timeout_s": 90}
    qualified_pin = settings_digest(qualified)
    base.write_text(base.read_text() + "\n")
    assert settings_digest(overlay) != pinned
    assert settings_digest(qualified) != qualified_pin


def write_config(tmp_path, stage_list, **changes):
    """The requantize example as a compiler run with extra tiers, and ``stages``."""
    raw = json.loads(EXAMPLE.read_text())
    base = EXAMPLE.parent
    raw["task"] = {**raw["task"], "prompt_file": str(base / "task.md"),
                   "instructions_file": str(base / "instructions.md"),
                   "skills": [str(base / s) for s in raw["task"]["skills"]]}  # fmt: skip
    raw["workspace_template"] = str(base / raw["workspace_template"])
    raw["codex"]["deny_read"] = [str(base / "grader")]
    raw["loop"] = "compiler"
    tiers = [{**t, "cwd": str(base / t["cwd"])} for t in raw["grader"]["tiers"]]
    graders = tmp_path / "graders"
    graders.mkdir(exist_ok=True)
    (graders / "mark.py").write_text(MARK)
    perf = measure_tier(graders)
    tiers.append({"name": "perf", "argv": list(perf.argv), "cwd": str(perf.cwd), "measure": True})
    for name, extra in (("strict", {}), ("whole", {}), ("confirm", {}), ("estimate", {"measure": True}),
                        ("fpga", {"exclusive": "fpga"})):  # fmt: skip
        tiers.append({"name": name, "argv": ["{python}", "mark.py", name], "cwd": str(graders), **extra})
    raw["grader"]["tiers"] = tiers
    raw["budget"] = {**raw["budget"], "max_rounds": 2, "plateau_rounds": 0}
    raw["stages"] = stage_list
    raw.update(changes)
    path = tmp_path / "run.json"
    path.write_text(json.dumps(raw))
    return path


def plan(tmp_path, stage_list, **changes):
    path = write_config(tmp_path, stage_list, **changes)
    return stages.load(path, load_config(path, run_dir=tmp_path / "run"))


def driver(p, **kw):
    return stages.StageDriver(p, architect=Scripted, **kw)


def record(p):
    return json.loads((p.run_dir / "stages.json").read_text())


def tree(p, ref, path="kernel.py"):
    return versions.git(p.run_dir / "oot.git", "show", f"{ref}:{path}") + "\n"


PERF = {"tier": "perf", "metric": "speedup", "min_gain": 0.02}
FUNCTIONAL = {"name": "functional", "tiers": ["public"]}
PERFORMANCE = {"name": "performance", "tiers": ["public", "strict", "perf"], "objective": PERF,
               "experiment": {"feedback_level": "performance"}}  # fmt: skip
FULL_MODEL = {"name": "full-model", "tiers": ["public", "strict", "whole", "perf", "estimate"], "objective": PERF,
              "confirm": ["fpga"]}  # fmt: skip


# ---- advancing through the stages ---------------------------------------------------------------------


def test_only_paired_grader_can_read_the_designated_baseline(tmp_path, monkeypatch):
    p = plan(tmp_path, [FUNCTIONAL, PERFORMANCE])
    d = driver(p)
    baseline, private = tmp_path / "baseline", tmp_path / "private"
    monkeypatch.setattr(stages, "hidden_paths", lambda *_: (baseline, private))
    monkeypatch.setattr(d, "_baseline", lambda *args, **kwargs: baseline)
    seed = stages.Candidate("seed", str(tmp_path), "abc")
    state = {"select_seed": 0, "seed": seed.to_dict()}
    perf = p.tier("perf")
    paired = replace(perf, argv=(*perf.argv, "--baseline-from-env"))
    ladder = d._ladder(p.stages[1], state, [p.tier("public"), paired], tmp_path)

    denied = ladder.graders[0].env["MERLIN_LOOP_DENY"].split(os.pathsep)
    assert set(denied) == {str(baseline), str(private)}
    assert ladder.measure[0].env["MERLIN_LOOP_DENY"] == str(private)


def test_the_stages_advance_from_functional_to_performance_to_full_model(tmp_path, monkeypatch):
    held = []
    real = cpu_pool.limit

    def limit(name, concurrency, **kw):
        held.append((name, concurrency))
        return real(name, concurrency, **kw)

    monkeypatch.setattr(cpu_pool, "limit", limit)
    p = plan(tmp_path, [FUNCTIONAL, PERFORMANCE, FULL_MODEL])
    script(tmp_path, {
        "functional/gen-0/arm-0": [WRONG, RIGHT],
        "performance/gen-0/arm-0": [scored(1.2), scored(1.4)],
        "full-model/gen-0/arm-0": [scored(1.5), scored(1.3)],
    })  # fmt: skip
    assert driver(p).run() == "done"
    rec = record(p)
    assert rec["status"] == "done" and [s["status"] for s in rec["stages"]] == ["done"] * 3
    functional, performance, full = rec["stages"]
    # Each stage starts from the one before: its arm is seeded from the incumbent's commit.
    assert functional["seed"] is None and performance["seed"]["commit"] == functional["commit"]
    assert full["seed"]["commit"] == performance["commit"]
    arm = RunState.load(Path(performance["generations"][0]["arms"][0]["run_dir"]))
    assert arm.seed["commit"] == functional["commit"]
    # Each stage's result is tagged with its name in the run's history.
    history = p.run_dir / "oot.git"
    for st in rec["stages"]:
        assert versions.head(history, f"{st['name']}^{{commit}}") == st["commit"] and st["outcome"] == "winner"
    assert tree(p, "functional") == RIGHT and tree(p, "performance") == scored(1.4)
    assert tree(p, "full-model") == scored(1.5)  # the best round, not the last
    assert performance["score"] == 1.4 and full["score"] == 1.5
    # The full-model stage records what its measure tiers reported on the result.
    assert full["measured"]["estimate"] == {"estimate_s": 12.5, "layers": 7}
    # Earlier gates are regression gates; the exclusive FPGA tier ran once, as a confirm, serialized host-wide.
    assert performance["regression_gates"] == ["public"] and full["regression_gates"] == ["public", "strict"]
    assert full["confirm"][full["commit"]]["passed"] and ("fpga", 1) in held
    assert [t["tier"] for t in tier_log(tmp_path)].count("fpga") == 1
    # Selection grades share one seed per stage, the stage's seed as baseline, and the GRADE class.
    selected = [t for t in tier_log(tmp_path) if t["tier"] == "estimate" and t["seed"]]  # in-loop grades draw anew
    assert len(selected) == 2 and all(t["seed"] == str(full["select_seed"]) and t["baseline"] for t in selected)
    assert all(t["priority"] == "GRADE" for t in tier_log(tmp_path))
    # Every round's brief carries the stage section.
    brief = (Path(performance["generations"][0]["arms"][0]["run_dir"]) / "rounds" / "000" / "brief.md").read_text()
    assert "# Stage: performance" in brief and "optimizes `speedup` as measured by tier `perf`" in brief
    assert "Regression gates (earlier stages' gates, which the incumbent passes): `public`" in brief
    assert "New in this stage: `strict`." in brief and "At most 2 rounds." in brief
    assert f"starts from, commit {functional['commit'][:12]}." in brief and "Gating checks: 4/4 pass" in brief
    first = (Path(functional["generations"][0]["arms"][0]["run_dir"]) / "rounds" / "000" / "brief.md").read_text()
    assert "This is the first stage: there are no regression gates yet." in first and "None yet" in first
    full_brief = (Path(full["generations"][0]["arms"][0]["run_dir"]) / "rounds" / "000" / "brief.md").read_text()
    assert "confirmed once by `fpga`" in full_brief and "speedup: 1.4." in full_brief


def test_stage_brief_distinguishes_scored_tiers_and_minimums(tmp_path):
    p = plan(tmp_path, [dict(PERFORMANCE, tiers=["public", "perf", "estimate"])])
    stage = p.stages[0]
    run = driver(p)

    def brief(**kw):
        configured = replace(stage, objective=replace(stage.objective, **kw))
        return run._brief(configured, {"gates": ["public"], "regression_gates": []}, None, generation=0, arm=0)

    combined = brief(also=("estimate",))
    assert "geometric mean of tiers `perf`, `estimate`" in combined
    assert "Required for a score: `perf`, `estimate`" in combined
    assert "never gating" not in combined
    constrained = brief(minimums={"estimate": 0.95})
    assert "as measured by tier `perf`" in constrained
    assert "geometric mean" not in constrained
    assert "`estimate` ≥ 0.95" in constrained


def test_stages_json_records_every_step(tmp_path):
    p = plan(tmp_path, [FUNCTIONAL])
    script(tmp_path, {"functional/gen-0/arm-0": [RIGHT]})
    driver(p).run()
    st = record(p)["stages"][0]
    assert st["plan"] == {"tiers": ["public"], "confirm": [], "arms": 1, "generations": 1, "objective": None,
                          "repair": {"max_rounds": 2}, "integration": None}  # fmt: skip
    assert st["gates"] == ["public"] and st["regression_gates"] == [] and st["outcome"] == "winner"
    gen = st["generations"][0]
    arm = gen["arms"][0]
    assert arm["status"] == "done" and arm["stop_reason"] == "solved" and arm["version"]["label"] == "arm-0"
    assert gen["selection"]["winner"] == "arm-0" and gen["selection"]["passed"] == {"arm-0": True}
    assert gen["result"] == arm["version"] == st["winner"] == st["incumbent"]
    assert st["confirm"][st["commit"]]["summary"] == "no confirm tiers"
    assert record(p)["incumbent"] == st["incumbent"] and st["tag"] == "functional"


# ---- configuration ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stage_list", "message"),
    [
        ([{**FUNCTIONAL, "tiers": ["public", "strict"]}, PERFORMANCE | {"tiers": ["public", "perf"]}],
         "stage 'performance' drops gating tiers ['strict'] of the earlier stage 'functional'"),
        ([FUNCTIONAL, FULL_MODEL | {"tiers": ["public", "whole", "fpga"]}], "exclusive tiers"),
        ([FUNCTIONAL | {"arms": 2, "focus": ["one"]}], "focus must be a list of 2 lines"),
        ([FUNCTIONAL | {"integration": True}], "it needs arms > 1"),
        ([FUNCTIONAL | {"tier": ["public"]}], "unknown fields tier"),
        ([FUNCTIONAL | {"tiers": ["public", "nope"]}], "['nope'] name no grader tier"),
        ([FUNCTIONAL, FUNCTIONAL], "named twice"),
        ([FUNCTIONAL | {"name": "version-2"}], "plain tag name"),
        ([FUNCTIONAL | {"objective": {"tier": "public"}}], "stage 'functional': objective.tier 'public' must be a measure"),
        ([FUNCTIONAL | {"objective": PERF}], "objective.tier 'perf' names no grader tier"),
        ([FUNCTIONAL | {"tiers": ["perf"]}], "needs a tier that is not final"),
        ([FUNCTIONAL | {"experiment": {"feedback_level": "loud"}}], "unknown experiment.feedback_level"),
        ([FUNCTIONAL | {"budget": {"rounds": 2}}], "budget must be an object with fields among"),
        ([], "stages must be a list of at least one stage"),
    ],
)
def test_config_errors(tmp_path, stage_list, message):
    with raises(ConfigError, contains=message):
        plan(tmp_path, stage_list)


def test_archive_cannot_influence_stage_confirmation(tmp_path):
    path = write_config(tmp_path, [dict(FUNCTIONAL, confirm=["confirm"])])
    raw = json.loads(path.read_text())
    tier = next(t for t in raw["grader"]["tiers"] if t["name"] == "confirm")
    tier.update(argv=["grade-panel", "--kind=historical"], final=True)
    path.write_text(json.dumps(raw))
    with pytest.raises(ConfigError, match="cannot select or confirm"):
        stages.load(path, load_config(path))


def test_a_top_level_objective_is_refused_with_stages(tmp_path):
    with raises(ConfigError, contains="sets objective per stage"):
        plan(tmp_path, [FUNCTIONAL], objective=PERF)


def test_a_stage_config_overrides_the_base(tmp_path):
    p = plan(tmp_path, [FUNCTIONAL, PERFORMANCE | {"arms": 2, "focus": ["a", "b"], "budget": {"max_rounds": 5},
                                                 "grader": {"background": True, "lanes": 3}}])  # fmt: skip
    config = stages.stage_config(p, p.stages[1], tmp_path / "x", seed=None, brief="hello")
    assert [t.name for t in config.tiers] == ["public", "perf", "strict"]  # the grader's order: cheapest first
    assert config.objective.tier == "perf" and config.experiment.feedback_level == "performance"
    assert config.budget.max_rounds == 5 and config.budget.plateau_rounds == 0
    assert config.grading.background and config.grading.lanes == 3 and config.stage_brief == "hello"
    assert config.workspace == tmp_path / "x" / "workspace" and p.stages[1].integration == {"max_rounds": 2}
    repair = stages.stage_config(p, p.stages[1], tmp_path / "x", seed=None, budget={"max_rounds": 1}, objective=False)
    assert repair.objective is None and repair.budget.max_rounds == 1


# ---- selection, in parallel processes -----------------------------------------------------------------


def test_parallel_arms_are_graded_together_and_the_best_passing_one_wins(tmp_path):
    p = plan(tmp_path, [PERFORMANCE | {"arms": 3, "integration": False, "focus": ["tiling", "fusion", "dma"]}])
    script(tmp_path, {
        "performance/gen-0/arm-0": [scored(2.0) + "# strict-fail\n"] * 2,  # the fastest, but fails a gate
        "performance/gen-0/arm-1": [scored(1.1), scored(1.3)],
        "performance/gen-0/arm-2": [scored(1.25), scored(1.0)],
    })  # fmt: skip
    assert driver(p, parallel=3).run() == "done"
    st = record(p)["stages"][0]
    selection = st["generations"][0]["selection"]
    assert selection["winner"] == "arm-1" and selection["ranked"] == ["arm-1", "arm-2", "arm-0"]
    assert selection["scores"] == {"arm-1": 1.3, "arm-2": 1.25, "arm-0": None}
    assert selection["passed"] == {"arm-1": True, "arm-2": True, "arm-0": False}
    assert selection["reasons"]["arm-0"] == "fails gate strict"
    assert selection["reasons"]["arm-1"] == "passes every gate; best speedup 1.3"
    assert selection["reasons"]["arm-2"] == "passes every gate; speedup 1.25, below arm-1"
    assert tree(p, "performance") == scored(1.3) and st["outcome"] == "winner"
    # Each arm ran in its own process, with its console, its focus in the brief, and the others hidden from it.
    for k, focus in enumerate(["tiling", "fusion", "dma"]):
        run_dir = p.run_dir / "stages" / "performance" / "gen-0" / f"arm-{k}"
        assert (run_dir / "console.txt").is_file() or (run_dir / "console.txt.zst").is_file()
        assert "## Your focus" in (run_dir / "rounds" / "000" / "brief.md").read_text()
        assert focus in (run_dir / "rounds" / "000" / "brief.md").read_text()
    for call in calls(tmp_path):
        own = call["key"].rsplit("/", 1)[1]
        others = {f"arm-{k}" for k in range(3)} - {own}
        assert {Path(d).name for d in call["deny"]} >= others | {"oot.git", "stages.json"}


def test_select_ranks_passing_versions_by_the_metric_then_failing_ones():
    def v(passed, speedup=None, n=1, error=None):
        measured = {"perf": {"passed": True, "metrics": {"speedup": speedup}}} if speedup is not None else {}
        checks = (Check("public/a", passed),) * n
        return Verdict(passed, checks, tier="public" if passed else None, error=error, measured=measured)

    grades = {"a": v(True, 1.1), "b": v(False, 9.0), "c": v(True, 1.3), "d": v(True), "e": v(False, error="boom")}
    chosen = stages.select(grades, ["public"], stages.Objective("perf"))
    assert chosen["winner"] == "c" and chosen["ranked"][:3] == ["c", "a", "d"]
    assert chosen["reasons"]["b"] == "fails gate public" and chosen["reasons"]["e"].startswith("grader error")
    assert chosen["reasons"]["d"] == "passes every gate; no speedup, below c"
    assert stages.select({"b": v(False)}, ["public"], None)["winner"] is None
    # A measure tier that could not run says nothing about the version: the decision waits for a resume.
    crashed = Verdict(True, measured={"perf": {"error": "simulator crashed"}})
    assert stages.grade_error(crashed, stages.Objective("perf")) == "simulator crashed"
    assert stages.grade_error(crashed, None) is None and stages.grade_error(v(True, 1.0), stages.Objective("perf")) is None


def test_invalid_measurements_cannot_win_a_single_tier_or_a_specialist_trial():
    for objective in (stages.Objective("speed"), stages.Objective("all", also=("speed",)).for_tier("speed")):
        for result in ({"passed": False}, {}, {"passed": True, "error": "grader failed"},
                       {"passed": True, "metrics": {"speedup": 9, "incorrect": ["bad"]}}):
            row = {"metrics": {"speedup": 9}, **result}
            candidate = Verdict(True, (Check("public/a", True),), measured={"speed": row})
            selection = stages.select({"candidate": candidate}, ["public"], objective)
            assert selection["scores"]["candidate"] is None
            assert selection["winner"] is None
            assert not stages.beats(candidate, None, ["public"], objective)


def test_select_rejects_a_dense_winner_that_regresses_on_a_required_phase():
    def graded(dense, phase):
        return Verdict(True, (Check("public/a", True),), tier="public", measured={
            "dense": {"passed": True, "metrics": {"speedup": dense}},
            "phase": {"passed": True, "metrics": {"speedup": phase}},
        })

    objective = stages.Objective("dense", minimums={"phase": 0.99})
    fast, steady = graded(2.0, 0.95), graded(1.2, 1.0)
    result = stages.select({"fast": fast, "steady": steady}, ["public"], objective)
    assert result["winner"] == "steady"
    assert result["passed"] == {"fast": True, "steady": True}
    assert result["eligible"] == {"fast": False, "steady": True}
    assert not stages.beats(fast, steady, ["public"], objective)


def test_select_keeps_a_correct_version_that_only_misses_a_required_speed():
    def graded(dense, phase):
        return Verdict(True, (Check("public/a", True),), tier="public", measured={"dense": dense, "phase": phase})

    fast = {"passed": True, "metrics": {"speedup": 2.0}}
    late = {"passed": False, "metrics": {"speedup": None, "incorrect": []}}
    wrong = {"passed": False, "metrics": {"speedup": 1.5, "incorrect": ["block"]}}
    objective = stages.Objective("dense", minimums={"phase": 0.99})
    grades = {"wrong": graded(fast, wrong), "unexplained": graded(fast, {"passed": False}),
              "untimed": graded(late, late), "slow": graded(fast, late)}
    result = stages.select(grades, ["public"], objective)
    assert result["winner"] == "slow" and not any(result["eligible"].values())
    assert result["reasons"]["slow"].endswith("misses the required timing of phase")
    assert result["reasons"]["wrong"].endswith("fails a measured program")
    assert stages.select({"wrong": grades["wrong"]}, ["public"], objective)["winner"] is None


def test_each_generation_starts_from_the_last_ones_result_and_the_incumbent_can_stay(tmp_path):
    p = plan(tmp_path, [PERFORMANCE | {"generations": 2}])
    script(tmp_path, {
        "performance/gen-0/arm-0": [scored(1.2), None],
        "performance/gen-1/arm-0": [scored(1.1), None],  # worse than the incumbent it started from
    })  # fmt: skip
    assert driver(p).run() == "done"
    st = record(p)["stages"][0]
    first, second = st["generations"]
    assert first["result"]["label"] == "arm-0" and second["seed"] == first["result"]
    assert RunState.load(Path(second["arms"][0]["run_dir"])).seed["commit"] == first["result"]["commit"]
    assert second["selection"]["ranked"] == ["incumbent", "arm-0"] and second["result"]["label"] == "incumbent"
    assert st["incumbent"]["commit"] == first["result"]["commit"] and tree(p, "performance") == scored(1.2)
    brief = (Path(second["arms"][0]["run_dir"]) / "rounds" / "000" / "brief.md").read_text()
    assert "This is generation 2 of 2, arm 1 of 1." in brief and "speedup: 1.2." in brief


# ---- integration --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("integrated", "kept"), [(1.5, True), (1.31, False)])
def test_an_integration_round_is_kept_only_when_it_beats_the_winner(tmp_path, integrated, kept):
    p = plan(tmp_path, [PERFORMANCE | {"arms": 2}])
    script(tmp_path, {
        "performance/gen-0/arm-0": [scored(1.1), scored(1.2)],
        "performance/gen-0/arm-1": [scored(1.3), scored(1.0)],
        "performance/gen-0/integration": [scored(integrated), scored(1.0)],
    })  # fmt: skip
    assert driver(p, parallel=1).run() == "done"
    st = record(p)["stages"][0]
    gen = st["generations"][0]
    integration = gen["integration"]
    assert gen["selection"]["winner"] == "arm-1" and integration["seed"]["label"] == "arm-1"
    assert integration["kept"] is kept and integration["score"] == integrated
    assert tree(p, "performance") == scored(integrated if kept else 1.3)
    assert gen["result"]["label"] == ("integration" if kept else "arm-1")
    assert integration["reason"] == ("passes every gate and beats the winner" if kept else
                                     "kept the winner: the integration result's speedup 1.31 is not 2% above the "
                                     "winner's 1.3")  # fmt: skip
    # Its brief points at the losing arm's report and notes, copied where the integration run may read them.
    losers = integration["losers"]["arm-0"]
    assert [Path(x).name for x in losers] == ["REPORT.md"] and Path(losers[0]).is_file()
    brief = (p.run_dir / "stages" / "performance" / "gen-0" / "integration" / "rounds" / "000" / "brief.md").read_text()
    assert "## Combine the arms" in brief and losers[0] in brief
    deny = next(c["deny"] for c in calls(tmp_path) if c["key"].endswith("integration"))
    assert not any(Path(d).name == "losers" for d in deny) and any(Path(d).name == "arm-0" for d in deny)


# ---- confirm, repair and fallback ---------------------------------------------------------------------


CONFIRMED = PERFORMANCE | {"confirm": ["confirm"]}
REGRESSED = scored(1.4) + "# confirm-fail\n"


def test_a_winner_that_fails_confirm_is_repaired(tmp_path):
    p = plan(tmp_path, [CONFIRMED])
    script(tmp_path, {
        "performance/gen-0/arm-0": [scored(1.2), REGRESSED],
        "performance/repair": [scored(1.35)],
    })  # fmt: skip
    assert driver(p).run() == "done"
    st = record(p)["stages"][0]
    winner, repair = st["winner"], st["repair"]
    assert st["confirm"][winner["commit"]]["passed"] is False
    assert repair["kept"] and repair["regressed"][0]["name"] == "confirm/ok" and st["outcome"] == "repair"
    assert st["status"] == "done" and tree(p, "performance") == scored(1.35)
    assert st["confirm"][repair["result"]["commit"]]["passed"]
    # The repair run decides as a functional stage (it stops once the gates pass) and shows the objective.
    state = RunState.load(Path(repair["run_dir"]))
    assert state.stop_reason == "solved" and len(state.rounds) == 1 and state.seed["commit"] == winner["commit"]
    brief = (Path(repair["run_dir"]) / "rounds" / "000" / "brief.md").read_text()
    assert "## What regressed" in brief and "`confirm/ok`: confirm marker found" in brief
    assert "still optimizes `speedup`" in brief and "This is the stage's repair run" in brief


def test_a_failed_repair_falls_back_to_the_next_best_version_then_to_the_seed(tmp_path):
    p = plan(tmp_path, [CONFIRMED | {"arms": 2, "integration": False}])
    script(tmp_path, {
        "performance/gen-0/arm-0": [REGRESSED, None],
        "performance/gen-0/arm-1": [scored(1.2), None],
        "performance/repair": [REGRESSED],
    })  # fmt: skip
    assert driver(p, parallel=1).run() == "done"
    st = record(p)["stages"][0]
    assert st["repair"]["kept"] is False and st["repair"]["reason"] == "fails confirm"
    assert st["outcome"] == "fallback" and st["status"] == "fallback" and st["incumbent"]["label"] == "arm-1"
    assert st["fallbacks"] == [{"label": "arm-1", "spec": st["incumbent"]["spec"], "confirmed": True}]
    assert tree(p, "performance") == scored(1.2)


def test_with_nothing_confirmed_the_stage_keeps_its_seed(tmp_path):
    p = plan(tmp_path, [FUNCTIONAL, CONFIRMED | {"arms": 2, "integration": False}])
    script(tmp_path, {
        "functional/gen-0/arm-0": [RIGHT],
        "performance/gen-0/arm-0": [REGRESSED, None],
        "performance/gen-0/arm-1": [scored(1.2) + "# confirm-fail\n", None],
        "performance/repair": [REGRESSED],
    })  # fmt: skip
    assert driver(p, parallel=1).run() == "done"
    functional, performance = record(p)["stages"]
    assert performance["outcome"] == "seed" and performance["status"] == "fallback"
    assert performance["fallbacks"][-1]["label"] == "seed" and [f["label"] for f in performance["fallbacks"]] == [
        "arm-1", "seed"]  # fmt: skip
    assert performance["incumbent"]["commit"] == functional["commit"]
    assert versions.head(p.run_dir / "oot.git", "performance^{commit}") == functional["commit"]


def test_a_first_stage_with_no_passing_version_fails_the_run(tmp_path):
    p = plan(tmp_path, [FUNCTIONAL, PERFORMANCE])
    script(tmp_path, {"functional/gen-0/arm-0": [WRONG, WRONG]})
    assert driver(p).run() == "failed"
    rec = record(p)
    assert [s["status"] for s in rec["stages"]] == ["failed", "pending"] and rec["status"] == "failed"
    assert rec["stages"][0]["generations"][0]["selection"]["reasons"]["arm-0"] == "fails gate public"


def test_a_stage_cannot_promote_a_seed_that_fails_a_new_gate(tmp_path):
    p = plan(tmp_path, [FUNCTIONAL, PERFORMANCE | {"tiers": ["public", "whole", "perf"]}])
    source = scored(1.2) + "# whole-fail\n"
    script(tmp_path, {"functional/gen-0/arm-0": [source], "performance/gen-0/arm-0": [source, None]})
    assert driver(p).run() == "failed"
    rec = record(p)
    assert rec["incumbent"]["commit"] == rec["stages"][0]["commit"]
    assert rec["stages"][1]["fallbacks"][-1]["failed_gates"] == ["whole"]
    assert "commit" not in rec["stages"][1] and "final" not in rec


def test_an_exclusive_confirm_tier_runs_once_per_stage(tmp_path):
    p = plan(tmp_path, [PERFORMANCE | {"confirm": ["fpga", "confirm"]}])
    script(tmp_path, {
        "performance/gen-0/arm-0": [scored(1.2) + "# fpga-fail\n", None],
        "performance/repair": [scored(1.1)],
    })  # fmt: skip
    assert driver(p).run() == "done"
    st = record(p)["stages"][0]
    assert [t["tier"] for t in tier_log(tmp_path)].count("fpga") == 1 and st["exclusive_used"] == ["fpga"]
    assert st["outcome"] == "repair" and st["confirm"][st["commit"]]["skipped"] == ["fpga"]


def _with_held_out(tmp_path, stage_list):
    """The config with a held-out final tier ``held`` and a final ``fpga-final`` that confirms the last stage."""
    path = write_config(tmp_path, stage_list)
    raw = json.loads(path.read_text())
    graders = str(tmp_path / "graders")
    raw["grader"]["tiers"] += [{"name": name, "argv": ["{python}", "mark.py", name], "cwd": graders, "final": True}
                               for name in ("held", "fpga-final")]  # fmt: skip
    path.write_text(json.dumps(raw))
    return stages.load(path, load_config(path, run_dir=tmp_path / "run"))


def test_only_frozen_measurements_share_the_replay_queue(tmp_path):
    path = write_config(tmp_path, [PERFORMANCE])
    raw = json.loads(path.read_text())
    raw["grader"].update(replay_objective=True, parallel_measures=2, parallel_gates=4)
    path.write_text(json.dumps(raw))
    p = stages.load(path, load_config(path, run_dir=tmp_path / "run"))
    drv = driver(p)
    drv._open(False, None)
    assert record(p)["evaluation"]["tiers"] == ["final", "replay-perf"]
    checks = drv._ladder(p.stages[-1], {"seed": None, "select_seed": 0}, p.held_out(),
                         tmp_path / "final", complete=True, held_out=True)
    assert checks.parallel_gates == 2
    assert [g.tier.gate_group for g in checks.graders] == [None, "replay"]
    assert all(g.env["MERLIN_FROZEN_EVALUATION"] == "1" for g in checks.graders)
    assert all(t.gate_group is None for t in p.held_out())


def test_session_is_pinned_before_the_first_agent_turn(tmp_path, monkeypatch):
    p = _with_held_out(tmp_path, [FUNCTIONAL, PERFORMANCE])
    private = tmp_path / "capture"
    private.mkdir()
    monkeypatch.setenv("MERLIN_EVALUATION_SESSION", str(private))
    tiers = tuple(replace(t, name="session-link") if t.name == "held" else t for t in p.base.tiers)
    p = replace(p, base=replace(p.base, tiers=tiers))
    with pytest.raises(RunError, match="private evaluator"):
        driver(p)._open(False, None)
    p = replace(p, base=replace(p.base, private_inputs=(private,)))
    driver(p)._open(False, None)
    assert record(p)["evaluation"]["session_mode"] == "fpga"
    (private / "oracle.npz").write_bytes(b"changed")
    with pytest.raises(RunError, match="session changed"):
        driver(p)._open(True, None)


def test_held_out_tiers_grade_the_result_once_after_the_last_stage_and_decide_nothing(tmp_path):
    p = _with_held_out(tmp_path, [FUNCTIONAL, PERFORMANCE | {"confirm": ["fpga-final"]}])
    script(tmp_path, {"functional/gen-0/arm-0": [RIGHT],
                      "performance/gen-0/arm-0": [scored(1.2) + "# held-fail\n", None]})  # fmt: skip
    assert driver(p).run() == "done"
    rec = record(p)
    assert rec["status"] == "done" and [s["outcome"] for s in rec["stages"]] == ["winner", "winner"]
    final = rec["final"]
    assert rec["evaluation"]["tiers"] == final["tiers"]
    assert final["tiers"] == ["final", "held"] and final["passed"] is False and final["commit"] == rec["stages"][1]["commit"]
    assert [f["name"] for f in final["failing"]] == ["held/ok"]  # the example's own final tier passes
    held = [t for t in tier_log(tmp_path) if t["tier"] == "held"]
    assert len(held) == 1 and held[0]["final"] == "1"  # once, as a final tier, never during the stages
    assert [t["tier"] for t in tier_log(tmp_path)].count("fpga-final") == 1  # a confirm tier is not graded again
    assert driver(p).run(resume=True) == "done"
    assert [t["tier"] for t in tier_log(tmp_path)].count("held") == 1  # resuming a finished run grades nothing again
    assert any("held-out tiers (final, held): FAIL" in line for line in stages.describe(record(p)))
    assert not driver(p).evaluate_frozen()
    assert [t["tier"] for t in tier_log(tmp_path)].count("held") == 1


def test_held_out_tiers_wait_for_the_last_stage(tmp_path):
    p = _with_held_out(tmp_path, [FUNCTIONAL, PERFORMANCE])
    script(tmp_path, {"functional/gen-0/arm-0": [RIGHT]})
    assert driver(p).run(only="functional") == "done"
    assert "final" not in record(p) and not any(t["tier"] == "held" for t in tier_log(tmp_path))


def test_resume_rejects_a_changed_stage_config(tmp_path):
    p = plan(tmp_path, [FUNCTIONAL, PERFORMANCE])
    script(tmp_path, {"functional/gen-0/arm-0": [RIGHT]})
    assert driver(p).run(only="functional") == "done"
    source = p.base.source
    raw = json.loads(source.read_text())
    raw["stages"][1]["goal"] = "changed after the first stage"
    source.write_text(json.dumps(raw))
    updated = stages.load(source, load_config(source, run_dir=p.run_dir))
    with raises(RunError, contains="configuration changed"):
        driver(updated).run(resume=True)


# ---- resuming -----------------------------------------------------------------------------------------


def test_an_interrupted_stage_resumes_its_unfinished_arm_only(tmp_path):
    p = plan(tmp_path, [FUNCTIONAL, PERFORMANCE | {"arms": 2, "integration": False}])
    script(tmp_path, {
        "functional/gen-0/arm-0": [RIGHT],
        "performance/gen-0/arm-0": [scored(1.2), scored(1.25)],
        "performance/gen-0/arm-1": [scored(1.1), {"source": None, "status": "did_not_run"}],
    })  # fmt: skip
    assert driver(p, parallel=1).run() == "interrupted"
    rec = record(p)
    assert rec["status"] == "interrupted" and [s["status"] for s in rec["stages"]] == ["done", "interrupted"]
    arms = rec["stages"][1]["generations"][0]["arms"]
    assert [a["status"] for a in arms] == ["done", "interrupted"] and arms[1]["stop_reason"] == "agent_did_not_run"
    with raises(stages.RunError, contains="already holds a staged run"):
        driver(p).run()
    script(tmp_path, {"performance/gen-0/arm-1": [scored(1.4)]})
    before = len(calls(tmp_path))
    assert driver(p, parallel=1).run(resume=True) == "done"
    again = calls(tmp_path)[before:]
    assert [(c["key"], c["resume"]) for c in again] == [("performance/gen-0/arm-1", True)]
    st = record(p)["stages"][1]
    assert st["generations"][0]["selection"]["winner"] == "arm-1" and tree(p, "performance") == scored(1.4)
    assert len(RunState.load(Path(arms[1]["run_dir"])).rounds) == 2  # round 1 continued the interrupted run


def test_performance_assignments_are_saved_before_launch_and_survive_resume(tmp_path):
    stage = PERFORMANCE | {"arms": 2, "focus": ["tiling", "scheduling"], "assign_cases": True,
                           "integration": False, "experiment": {"feedback_level": "performance"}}
    p = plan(tmp_path, [FUNCTIONAL, stage])
    grader = tmp_path / "graders/perf.py"
    grader.write_text(grader.read_text().replace(
        'print(json.dumps(', 'metrics["cycles_by_program"] = {"blocked": 90, "short": 25}\nprint(json.dumps(',
    ))
    script(tmp_path, {
        "functional/gen-0/arm-0": [RIGHT],
        "performance/gen-0/arm-0": [scored(1.2), scored(1.25)],
        "performance/gen-0/arm-1": [{"source": None, "status": "did_not_run"}],
    })
    assert driver(p, parallel=1).run() == "interrupted"
    generation = record(p)["stages"][1]["generations"][0]
    assignments = generation["assignments"]
    assert [[row["case"] for row in arm] for arm in assignments] == [["blocked"], ["short"]]
    first_arm = Path(generation["arms"][0]["run_dir"])
    assert "`blocked`" in (first_arm / "rounds/000/brief.md").read_text()

    script(tmp_path, {"performance/gen-0/arm-1": [scored(1.1), scored(1.3)]})
    assert driver(p, parallel=1).run(resume=True) == "done"
    assert record(p)["stages"][1]["generations"][0]["assignments"] == assignments


def test_one_stage_at_a_time(tmp_path):
    p = plan(tmp_path, [FUNCTIONAL, PERFORMANCE])
    script(tmp_path, {"functional/gen-0/arm-0": [RIGHT], "performance/gen-0/arm-0": [scored(1.2), None]})
    with raises(stages.RunError, contains="starts from stage 'functional'"):
        driver(p).run(only="performance")
    assert driver(p).run(only="functional") == "done"
    assert [s["status"] for s in record(p)["stages"]] == ["done", "pending"]
    assert driver(p).run(only="performance") == "done"
    assert [s["status"] for s in record(p)["stages"]] == ["done", "done"]
    assert driver(p).run(only="functional") == "done"  # finished: nothing runs again
    with raises(stages.RunError, contains="no stage 'nope'"):
        driver(p).run(only="nope")


def test_full_stage_study_qualifies_only_the_frozen_result(tmp_path):
    from merlin.agent.study import load_study, run_study

    _with_held_out(tmp_path, [FUNCTIONAL, PERFORMANCE, FULL_MODEL | {"confirm": ["fpga-final"]}])
    path = tmp_path / "study.json"
    path.write_text(json.dumps({"run": "run.json", "full_stages": True, "eval_seed": 7,
                                "arms": [{"level": 1}, {"level": 2}]}))
    study = load_study(path, out=tmp_path / "batch")
    script(tmp_path, {"functional/gen-0/arm-0": [RIGHT],
                      "performance/gen-0/arm-0": [scored(1.2), None],
                      "full-model/gen-0/arm-0": [scored(1.4), None]})

    reports = run_study(study, architect=Scripted)
    for arm in reports:
        result, = arm["runs"]
        assert [stage["name"] for stage in result["stages"]] == ["functional", "performance", "full-model"]
        assert result["selected_commit"] == result["stages"][-1]["commit"]
        assert result["final_passed"] and result["settings"]["eval_seed"] == 7
    assert str(study.out / "EL2/rep-0") in calls(tmp_path)[0]["deny"]
    assert len([tier for tier in tier_log(tmp_path) if tier["tier"] == "held" and tier["final"] == "1"]) == 2
    run_study(study, architect=Scripted)
    assert len(calls(tmp_path)) == 6


def test_frozen_evaluation_holds_run_lock(tmp_path, monkeypatch):
    p = plan(tmp_path, [FUNCTIONAL])
    script(tmp_path, {"functional/gen-0/arm-0": [RIGHT]})
    run = driver(p)
    assert run.run(defer_final=True) == "done"

    def evaluate():
        with (p.run_dir / ".frozen-evaluation.lock").open() as contender:
            with pytest.raises(BlockingIOError):
                flock(contender, LOCK_EX | LOCK_NB)
        return True

    monkeypatch.setattr(run, "_evaluate_locked", evaluate)
    assert run.evaluate_frozen()


def test_grading_cutoff_keeps_the_last_promoted_stage(tmp_path, monkeypatch):
    p = plan(tmp_path, [FUNCTIONAL, PERFORMANCE])
    script(tmp_path, {"functional/gen-0/arm-0": [RIGHT]})
    run = driver(p)
    assert run.run(only="functional", defer_final=True) == "done"

    def interrupted(stage, entry, seed):
        assert stage.name == "performance" and seed is not None
        run.record["grading_deadline"] = time() - 1
        return "interrupted"

    monkeypatch.setattr(run, "_stage", interrupted)
    assert run.run(resume=True, defer_final=True, authoring_seconds=60, grading_drain_seconds=1) == "done"
    receipt = record(p)
    assert receipt["cutoff"] == "grading-deadline"
    assert receipt["stages"][1]["status"] == "cutoff"
    assert receipt["incumbent"]["commit"] == receipt["stages"][0]["commit"]


def test_command_tier_honors_study_grading_deadline(tmp_path):
    from merlin.agent.config import GradeTier

    tier = GradeTier("slow", ("{python}", "-c", "import time; time.sleep(30)"), tmp_path, timeout_s=30)
    grader = CommandGrader(tier, deadline=time() + 0.2)
    assert grader.grade(tmp_path, 0, tmp_path).error == "tier slow: study grading deadline reached"


def test_resume_after_authoring_deadline_keeps_published_stage(tmp_path, monkeypatch):
    p = plan(tmp_path, [FUNCTIONAL, PERFORMANCE])
    script(tmp_path, {"functional/gen-0/arm-0": [RIGHT]})
    run = driver(p)
    assert run.run(only="functional", defer_final=True, authoring_seconds=60, grading_drain_seconds=10) == "done"
    saved = record(p)
    saved["stages"][1]["status"] = "interrupted"
    saved["authoring_deadline"] = time() - 1
    saved["grading_deadline"] = time() + 10
    run.path.write_text(json.dumps(saved))
    monkeypatch.setattr(run, "_stage", lambda *_: pytest.fail("must not reopen the author clock"))
    assert run.run(resume=True, defer_final=True, authoring_seconds=60, grading_drain_seconds=10) == "done"
    receipt = record(p)
    assert receipt["cutoff"] == "authoring-deadline"
    assert receipt["stages"][1]["status"] == "cutoff"
    assert receipt["incumbent"]["commit"] == receipt["stages"][0]["commit"]


# ---- the command line, and configs without stages -----------------------------------------------------


def test_the_cli_runs_stages_and_status_shows_them(tmp_path, monkeypatch, capsys):
    from merlin.agent.cli import main

    monkeypatch.setattr(stages, "Architect", Scripted)
    path = write_config(tmp_path, [FUNCTIONAL, PERFORMANCE])
    script(tmp_path, {"functional/gen-0/arm-0": [RIGHT], "performance/gen-0/arm-0": [scored(1.2), None]})
    assert main(["run", str(path), "--run-dir", str(tmp_path / "run")]) == 0
    out = capsys.readouterr().out
    assert "functional" in out and "tag performance at" in out
    assert main(["status", str(tmp_path / "run")]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("2 stages, done") and "result winner" in lines[2] and "score 1.2" in lines[2]
    assert main(["run", str(path), "--run-dir", str(tmp_path / "run")]) == 2  # already holds a staged run


def test_the_cli_limits_the_authoring_time(tmp_path, monkeypatch, capsys):
    from merlin.agent.cli import main

    monkeypatch.setattr(stages, "Architect", Scripted)
    path = write_config(tmp_path, [FUNCTIONAL])
    script(tmp_path, {"functional/gen-0/arm-0": [RIGHT]})
    before = time()
    assert main(["run", str(path), "--run-dir", str(tmp_path / "run"), "--authoring-seconds", "60"]) == 0
    saved = json.loads((tmp_path / "run" / stages.STAGES_FILE).read_text())
    assert before + 60 <= saved["authoring_deadline"] <= time() + 60
    assert main(["run", str(EXAMPLE), "--authoring-seconds", "60", "--run-dir", str(tmp_path / "x")]) == 2
    assert "need a config with stages" in capsys.readouterr().err


def test_a_config_without_stages_runs_as_before(tmp_path, capsys):
    from merlin.agent.cli import main

    assert not stages.declared(EXAMPLE) and stages.declared(write_config(tmp_path, [FUNCTIONAL]))
    assert main(["run", str(EXAMPLE), "--stage", "functional", "--run-dir", str(tmp_path / "x")]) == 2
    assert "need a config with stages" in capsys.readouterr().err
    config = load_config(EXAMPLE, run_dir=tmp_path / "plain")
    assert config.stage_brief is None
    runner = ScriptedRunner(config.workspace, [(RIGHT, TurnStatus.COMPLETED, report())])
    result = Architect(config, runners={"author": runner}, sleep=lambda s: None).run()
    assert result.reason.value == "solved" and "# Stage" not in runner.requests[0].prompt
    assert not (tmp_path / "plain" / "stages.json").exists()


@pytest.mark.parametrize("gain, repair_ok", [(1.2, True), (0.9, True), (1.2, False)])
def test_repair_and_specialist_use_one_partial_seed_and_regrade_before_promotion(tmp_path, gain, repair_ok, monkeypatch):
    """A specialist's best edit still fails the strict gate until combined with the repair."""
    import dataclasses

    functional = FUNCTIONAL | {"tiers": ["public", "strict"], "budget": {"max_rounds": 1}}
    performance = PERFORMANCE | {
        "specialists": {"dense": {"measures": ["perf"], "goal": "Improve compute."}},
        "team": True, "integration": False, "repair": False, "budget": {"max_rounds": 1},
    }
    p = plan(tmp_path, [functional, performance])
    # The toy compiler has no development panel. Exercise the same driver with its public gate.
    first = dataclasses.replace(p.stages[0], early_specialists={"dense": ("public",)},
                                 early_budget={"max_rounds": 1, "round_timeout_s": 60})
    p = dataclasses.replace(p, stages=(first, dataclasses.replace(p.stages[1], integration_lanes=2)))
    base = scored(1.0) + "\n# strict-fail\n"
    script(tmp_path, {
        "functional/gen-0/arm-0": [base],
        "functional/gen-0/recovery/repair": [scored(1.0) if repair_ok else base],
        "functional/gen-0/recovery/dense": [scored(gain) + "\n# strict-fail\n"],
    })
    d = driver(p)
    d._open(False, None)
    st = d.record["stages"][0]
    grade = d._grade
    comparisons = []

    def record_grade(ladder, tree, out, **kwargs):
        if "comparisons" in out.parts:
            comparisons.append([g.tier.name for g in ladder.graders])
        return grade(ladder, tree, out, **kwargs)

    monkeypatch.setattr(d, "_grade", record_grade)
    assert d._stage(first, st, None) == ("done" if repair_ok else "failed")
    recovery = st["generations"][0]["recovery"]
    assert recovery["workers"] == ["repair", "dense"]
    if not repair_ok:
        assert not st.get("commit") and not recovery["proposals"]
        return
    assert comparisons == [[], []]  # Both already passed the full, stored functional grade.
    assert recovery["winner"] == st["commit"]
    assert recovery["proposals"]["dense"]["trials"][0]["release_passed"]
    assert recovery["proposals"]["dense"].get("accepted", False) == (gain > 1)
    assert tree(p, "functional") == scored(max(gain, 1.0))


def test_failing_stage_keeps_one_distinct_graded_snapshot(tmp_path):
    from merlin.agent.recovery import alternate

    p = plan(tmp_path, [FUNCTIONAL])
    script(tmp_path, {"functional/gen-0/arm-0": [WRONG, WRONG + "\n# second candidate\n"]})
    assert driver(p).run() == "failed"
    directory = p.run_dir / "stages/functional/gen-0/arm-0"
    run = RunState.load(directory)
    assert alternate(directory, "candidate").commit == run.rounds[1].commit
    run.rounds[1].digest = run.rounds[0].digest
    run.save(directory)
    assert alternate(directory, "candidate") is None


@pytest.mark.parametrize("helpers", [0, 2])
def test_single_owner_qualifies_before_clock_and_can_delegate(tmp_path, helpers):
    from dataclasses import replace

    from merlin.agent.study import _stage_driver

    stage = PERFORMANCE | {
        "team": True, "assign_cases": True, "case_tiers": [["perf"]],
        "focus": ["Improve compute."], "repair": False, "integration": False,
        "grader": {"background": True},
    }
    p = plan(tmp_path, [FUNCTIONAL, stage])
    script(tmp_path, {"functional/gen-0/arm-0": [scored(1.0), scored(1.0)],
                      "performance/gen-0/arm-0": [scored(1.2), scored(1.2)]})
    assert driver(p).run(only="functional") == "done"
    commit = record(p)["stages"][0]["commit"]
    root = tmp_path / "continued"
    config = replace(p.base, run_dir=root, workspace=root / "workspace", codex=replace(p.base.codex, helpers=helpers))
    d = _stage_driver(config, (), architect=Scripted, continuation=stages.Seed(p.run_dir, commit))
    assert d.run(defer_final=True, authoring_seconds=30, grading_drain_seconds=5,
                 qualify_seed_before_authoring=True) == "done"
    result = d.record["stages"][0]
    assert result["seed_qualification_started_at"] < result["authoring_started_at"]
    seed_grade = result["generations"][0]["team"]["seed_grade"]
    assert seed_grade["reused"] and seed_grade["seconds"] is not None
    assert result["generations"][0]["team"]["accepted"] == 1
    owner = root / "stages/performance/gen-0/arm-0"
    assert RunState.load(owner).round(1).same_as == 0
    assert len(result["generations"][0]["team"]["proposals"]) == 1
    brief = (owner / "rounds/000/brief.md").read_text()
    assert "Other arms" not in brief
    assert ("delegate independent" in brief) == bool(helpers)
    assert "You own the entire compiler" in brief


def test_coordination_refuses_missing_secondary_seed_metric(tmp_path):
    from dataclasses import replace

    from merlin.agent.study import _stage_driver

    stage = PERFORMANCE | {
        "tiers": [*PERFORMANCE["tiers"], "estimate"], "arms": 2, "team": True,
        "assign_cases": True, "case_tiers": [["perf"], ["estimate"]],
        "focus": ["compute", "storage"], "repair": False, "integration": False,
        "objective": PERF | {"minimums": {"estimate": 0.0}},
    }
    p = plan(tmp_path, [FUNCTIONAL, stage])
    script(tmp_path, {"functional/gen-0/arm-0": [scored(1.0), scored(1.0)]})
    assert driver(p).run(only="functional") == "done"
    commit = record(p)["stages"][0]["commit"]
    root = tmp_path / "continued"
    config = replace(p.base, run_dir=root, workspace=root / "workspace")
    d = _stage_driver(config, (), architect=Scripted, continuation=stages.Seed(p.run_dir, commit))
    # The estimate tier reports seconds, but the shared objective requires speedup.
    assert d.run(defer_final=True, authoring_seconds=30, grading_drain_seconds=5,
                 qualify_seed_before_authoring=True) == "interrupted"
    assert "authoring_deadline" not in d.record
    assert "estimate lacks a valid seed measurement" in d.record["stages"][0]["seed_qualification_error"]
    assert not (root / "stages/performance/gen-0").exists()


def test_application_reservation_is_absolute_and_survives_resume(tmp_path, monkeypatch):
    p = plan(tmp_path, [FUNCTIONAL, PERFORMANCE, FULL_MODEL | {"reserve_fraction": 0.25}])
    run = driver(p)
    run.top.mkdir(parents=True)
    monkeypatch.setattr(stages.time, "time", lambda: 1000.0)
    run._start_clock(14400, 900)
    _, tune, model = p.stages
    assert run._limits(tune) == (11080, 11800)
    assert run._limits(model) is None
    monkeypatch.setattr(stages.time, "time", lambda: 11500.0)
    run._start_clock(14400, 900)
    run._stage_limits = run._limits(tune)
    assert run._remaining_authoring() == 0
    assert not run._grading_expired()
    assert run._with_deadlines(p.base).grading_deadline == 11800
    run._stage_limits = None
    assert run._remaining_authoring() == 3900
    assert run._with_deadlines(p.base).grading_deadline == 16300


@pytest.mark.parametrize("fraction", [-1, True, 1, "0.3", float("nan")])
def test_invalid_application_reservation(tmp_path, fraction):
    with pytest.raises(ConfigError, match="reserve_fraction"):
        plan(tmp_path, [FUNCTIONAL, PERFORMANCE | {"reserve_fraction": fraction}])


def test_reserved_model_window_carries_only_a_verified_compiler(tmp_path):
    tune = PERFORMANCE | {
        "team": True, "assign_cases": True, "case_tiers": [["perf"]],
        "focus": ["Improve compute."], "repair": False, "integration": False,
        "grade_seed": False, "keep_verified_improvements": True,
    }
    p = plan(tmp_path, [FUNCTIONAL | {"tiers": ["public", "strict"]}, tune,
                        FULL_MODEL | {"reserve_fraction": 0.25}])
    script(tmp_path, {"functional/gen-0/arm-0": [scored(1.0)]})
    run = driver(p)
    assert run.run(only="functional", defer_final=True) == "done"
    # The verified functional stage used three quarters of the budget.
    now = time()
    run.record.update(authoring_seconds=400, authoring_deadline=now + 95, grading_deadline=now + 115)
    run._save()
    assert run.run(resume=True, only="performance", defer_final=True) == "done"
    first, second, _ = record(p)["stages"]
    assert second["carried_verified_seed"]
    assert second["commit"] == first["commit"]
    assert second["score"] is None and not second["performance_qualified"]
    assert run._remaining_authoring() > 0


@pytest.mark.parametrize("individual", [False, True])
def test_specialist_can_finish_before_an_unrelated_gate_and_merge_on_a_later_tree(tmp_path, monkeypatch, individual):
    """The slow gate requires evidence from a separate author before it will finish."""
    from dataclasses import replace

    monkeypatch.setenv("MERLIN_CPUS", "2")
    monkeypatch.setenv("MERLIN_CPU_POOL", str(tmp_path / "pool"))
    functional = FUNCTIONAL | {"tiers": ["public", "strict"], "budget": {"max_rounds": 2}}
    performance = PERFORMANCE | {
        "specialists": {"dense": {"measures": ["perf"], "goal": "Improve compute."}},
        "team": True, "integration": False, "repair": False, "budget": {"max_rounds": 1},
    }
    p = plan(tmp_path, [functional, performance])
    first = replace(p.stages[0], early_tuning=True, early_specialists={"dense": ("public",)},
                    early_budget={"max_rounds": 1, "round_timeout_s": 60})
    tiers = tuple(replace(t, gate_group="checks") if t.name in first.tiers else t for t in p.base.tiers)
    base = replace(p.base, tiers=tiers, snapshot=True, grading=replace(p.base.grading, background=True, parallel_gates=2))
    p = replace(p, base=base, stages=(first, p.stages[1]))
    if individual:
        # Hold the rest of this panel open until a specialist starts. The slow
        # sibling then fails. The repair author alone fixes it on the next tree.
        panel = tmp_path / "graders" / "panel.py"
        panel.write_text("""
import json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
from merlin.oot.grading.panel import _publish_case

worker = "--case" in sys.argv
text = (Path(os.environ["MERLIN_LOOP_WORKSPACE"]) / "kernel.py").read_text()
checks = [dict(name="one", passed=True)]
if not worker:
    _publish_case(SimpleNamespace(engine=SimpleNamespace(fidelity="cycle-approx"),
                                  engine_build=dict(pinned=True)), 0, SimpleNamespace(passed=True, program="one"))
    if "# strict-fail" in text:
        calls = Path(os.environ["MERLIN_TEST_STAGE_SCRIPTS"]).with_name("calls.jsonl")
        end = time.monotonic() + 12
        while "recovery/dense" not in calls.read_text():
            assert time.monotonic() < end, "worker waited for the rest of its own panel"
            time.sleep(.05)
    checks.append(dict(name="two", passed="# strict-fail" not in text))
metrics = dict(fidelity="cycle-approx", engine_build=dict(pinned=True), cycles_by_program={"one": 500},
               profile_by_program={"one": dict(estimated_cycles=500, timing_complete=True)})
print(json.dumps(dict(passed=all(c["passed"] for c in checks), checks=checks, metrics=metrics)))
""")
        tiers = tuple(replace(t, argv=("{python}", str(panel), "grade-panel")) if t.name == "public" else t
                      for t in base.tiers)
        p = replace(p, base=replace(base, tiers=tiers), workflow={"allocation": "fixed",
                    "families": {"dense": {"evidence_tiers": ["public"]}}})
    marker = tmp_path / "graders" / "mark.py"
    marker.write_text(MARK.replace("bad = ", """
import time
from pathlib import Path
if "# strict-fail" in text:
    calls = Path(os.environ["MERLIN_TEST_STAGE_SCRIPTS"]).with_name("calls.jsonl")
    end = time.monotonic() + 12
    while "recovery/dense" not in calls.read_text():
        assert time.monotonic() < end, "specialist blocked by a different gate"
        time.sleep(.05)
bad = """))
    partial = scored(1.0) + "\n# strict-fail\n"
    script(tmp_path, {
        "functional/gen-0/arm-0": [partial, scored(1.0)],
        "functional/gen-0/recovery/dense": [scored(1.2) + "\n# strict-fail\n"],
    })
    d = driver(p)
    d._open(False, None)
    st = d.record["stages"][0]
    assert d._stage(first, st, None) == "done"
    gen = st["generations"][0]
    worker = gen["concurrent"]["workers"]["dense"]
    if individual:
        assert worker["trigger"]["program"] == "one"
        score = RunState.load(p.run_dir / "stages/functional/gen-0/recovery/dense").rounds[0].verdict_obj
        assert score.measured["perf"]["metrics"]["provisional"]
    assert worker["round"] == 0
    assert worker["base"] == gen["recovery"]["proposals"]["dense"]["base"]
    assert gen["recovery"]["proposals"]["dense"]["accepted"]
    assert tree(p, "functional") == scored(1.2)

def test_worker_handoff_only_exposes_own_conflict_on_promoted_seed(tmp_path):
    from types import SimpleNamespace
    from merlin.agent.team import Team

    def conflict(commit):
        return {"base": "old", "trials": [{"reason": "overlapping edits in shared.py", "commit": commit},
                                          {"reason": "failed full stage recheck", "commit": "other"}]}

    recovery = {"winner": "current", "proposals": {"a": conflict("mine"), "b": conflict("theirs")}}
    stage = {"commit": "current", "generations": [{"recovery": recovery}]}
    team = SimpleNamespace(root=tmp_path, generation={"index": 0}, seed=SimpleNamespace(commit="current"),
                           stage=SimpleNamespace(specialists=["a", "b"]),
                           driver=SimpleNamespace(record={"stages": [stage]}), diff=lambda base, rev: base + rev)
    assert [p.read_text() for p in Team.previous_edits(team, 0)] == ["oldmine"]
    recovery["proposals"]["b"]["accepted"] = True
    assert Team.previous_edits(team, 1) == []
    recovery["winner"] = "stale"
    assert Team.previous_edits(team, 0) == []


def test_finished_grader_restarts_without_reordering_promotions():
    from concurrent.futures import Future
    from multiprocessing.connection import wait

    from merlin.agent.team import IntegrationQueue, _grade_notifications

    submitted, decided = [], []

    def schedule(slot):
        if len(submitted) < 12:
            job = Future()
            submitted.append((job, slot))
            return job

    with _grade_notifications() as (reader, notify):
        queue = IntegrationQueue(["left", "right"], notify)
        queue.advance(schedule, decided.append)
        for i in range(1, 12):
            assert len(queue.running) == 2 and submitted[i][1] == "right"
            submitted[i][0].set_result((i,))
            assert wait([reader], timeout=1) and reader.recv(1)
            queue.advance(schedule, decided.append)
            assert decided == []
        submitted[0][0].set_result((0,))
        queue.advance(schedule, decided.append)
        assert decided == list(range(12)) and not queue.running and not queue.ordered


def test_stale_integrations_preserve_recheck_order():
    from collections import deque
    from types import SimpleNamespace

    from merlin.agent.team import Team

    team = SimpleNamespace(incumbent=SimpleNamespace(commit="new"), rechecks=deque(),
                           driver=SimpleNamespace(_save=lambda: None))
    for name in ("first", "second"):
        Team.complete(team, {"against": "old"}, SimpleNamespace(commit=name), 0, None, 1)
    assert [p["attempts"][0]["combined"] for p in team.rechecks] == ["first", "second"]
    assert all(p["attempts"][0]["superseded"] for p in team.rechecks)


def test_rejected_prefix_invalidates_child_and_unblocks_deferred_work():
    from collections import deque
    from types import SimpleNamespace

    from merlin.agent.team import Team, available_lanes

    assert available_lanes(3, 1, {"capacity": 15, "held_cpus": 14, "queued": 0}) == 1
    assert available_lanes(3, 1, {"capacity": 15, "held_cpus": 3, "queued": 0}) == 3
    assert available_lanes(3, 1, {"capacity": 15, "held_cpus": 6, "queued": 1}) == 1
    trial = {"against": "failed-parent", "speculative": True}
    team = SimpleNamespace(
        adaptive=True, trials=deque([trial]), pending=deque(), deferred=deque(["conflict"]),
        incumbent=SimpleNamespace(commit="seed"), rechecks=deque(), driver=SimpleNamespace(_save=lambda: None),
    )
    Team.complete(team, trial, SimpleNamespace(commit="child"), 0, Verdict(True), 1)
    assert list(team.rechecks) == [trial] and list(team.pending) == ["conflict"]
    assert trial["attempts"][0]["superseded"] and not team.trials


def test_stacked_grades_skip_overlapping_source_and_reproduce_the_independent_tree(tmp_path):
    from collections import deque
    from types import SimpleNamespace

    from merlin.agent.team import Team

    # Three independent authors, two competing for the same function.
    root = tmp_path / "sources"
    root.mkdir()
    history = tmp_path / "history.git"
    versions.init(history)
    (root / "shared.py").write_text("value = 1\n")
    base = versions.commit(history, root, "seed")
    team = Team.__new__(Team)
    team.seed_attempted = team.adaptive = True
    team.graded_trees = {}
    team.seed = team.incumbent = SimpleNamespace(commit=base)
    team.rechecks, team.pending, team.deferred, team.trials = (deque() for _ in range(4))
    team.driver = SimpleNamespace(top=tmp_path, history=history, plan=SimpleNamespace(workflow={"allocation": "adaptive"}))
    team.team, team.stage = {"ownership": {}}, SimpleNamespace(name="tune")
    team.bases, team.peak, team.proposals, team.directories = {}, {}, {}, []
    team.submit = lambda grader, proposal, candidate, slot: candidate
    for index in range(3):
        worker = tmp_path / str(index)
        worker.mkdir()
        worker_history = worker / "oot.git"
        versions.init(worker_history)
        (root / "shared.py").write_text("value = 1\n")
        versions.commit(worker_history, root, "initial")
        target = "shared.py" if index < 2 else "independent.py"
        (root / target).write_text(f"value = {index + 2}\n")
        commit = versions.commit(worker_history, root, "proposal")
        team.directories.append(worker)
        team.pending.append({"commit": commit, "arm": index, "round": 0, "focused_scores": {str(index): 2}})
    first = team.schedule(None, None)
    combined = team.schedule(None, None)
    assert [row["arm"] for row in team.trials] == [0, 2]
    assert team.trials[-1]["speculative"]
    assert [row["arm"] for row in team.deferred] == [1]
    assert "shared.py" in team.deferred[0]["preflight"][0]["reason"]
    assert versions.head(history, combined.commit + "^1") == first.commit
    assert versions.git(history, "show", combined.commit + ":shared.py") == "value = 2"
    assert versions.git(history, "show", combined.commit + ":independent.py") == "value = 4"

    # A different revision ID with the same resulting tree must not consume a second grade.
    decided = team.trials[0]
    team.trials.clear()
    team.graded_trees[team.comparison_key(decided)] = "earlier-revision"
    team.pending.append(decided)
    decisions = []
    team.finish = lambda p, status, reason: decisions.append((p["duplicate_of"], status))
    assert team.schedule(None, None) is None
    assert decisions == [("earlier-revision", "duplicate")]
    assert team.comparison_key(dict(decided, against="new-parent")) not in team.graded_trees
