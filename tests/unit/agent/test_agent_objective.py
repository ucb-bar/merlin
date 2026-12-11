"""Objectives: a run that optimizes a measure tier's score past "passes", and keeps its best round.

The gating tier is the requantize example's public tier; the ``perf`` measure tier reads the score the
scripted author writes on the kernel's first line (``scored``). The final tier is the example's.
"""

import dataclasses
import json
import math

import pytest
from scripted import EXAMPLE, RIGHT, TRUNCATES, WRONG, ScriptedRunner, measure_tier, report, scored

from merlin.agent import Architect, ConfigError, Objective, RunError, StopReason, load_config
from merlin.agent.codex import TurnStatus
from merlin.agent.config import Seed
from merlin.agent.nodes.steps.decide import after_round
from merlin.agent.nodes.steps.grade import Ladder, Verdict, ladder_from_tiers
from merlin.agent.state import RoundRecord, RunState
from merlin.oot.repository import versions

OK = TurnStatus.COMPLETED
C = (OK, report())


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))


def make(tmp_path, steps, *, name="run", objective=Objective("perf"), loop="improve", stage=None, seed=None,
         **budget):  # fmt: skip
    config = load_config(EXAMPLE, run_dir=tmp_path / name)
    tiers = (*config.tiers, measure_tier(tmp_path / "perf"))
    config = dataclasses.replace(config, loop=loop, tiers=tiers, objective=objective, stage=stage)
    if seed is not None:
        config = dataclasses.replace(config, seed=Seed(seed), workspace_template=None)
    config = dataclasses.replace(config, budget=dataclasses.replace(config.budget, **{"plateau_rounds": 0, **budget}))
    config.validate()
    runner = ScriptedRunner(config.workspace, [(source, *C) for source in steps])
    return Architect(config, runners={"author": runner}, sleep=lambda s: None), runner


def scores(result):
    return [r.verdict_obj.measured.get("perf", {}).get("metrics", {}).get("speedup") for r in result.state.rounds]


# ---- stopping --------------------------------------------------------------------------------------


def test_passing_does_not_stop_the_run_and_a_plateau_does(tmp_path):
    # 1.0, then +10% (an improvement), +0.9% (best, but no improvement), then lower: two stalled rounds.
    arch, _ = make(tmp_path, [scored(s) for s in (1.0, 1.1, 1.11, 1.105, 1.5)], max_rounds=5, plateau_rounds=2)
    result = arch.run()
    assert result.reason is StopReason.PLATEAU and not result.converged and result.exit_code == 1
    assert [r.verdict_obj.passed for r in result.state.rounds] == [True] * 4
    assert result.state.best_round == 2 and result.state.best_objective == {"round": 2, "score": 1.11}
    summary = json.loads((arch.run_dir / "summary.json").read_text())
    assert summary["best_objective"] == {"round": 2, "score": 1.11} and summary["best_round"] == 2


def test_reaching_the_target_stops_the_run_as_converged(tmp_path):
    arch, _ = make(tmp_path, [scored(s) for s in (1.1, 1.3, 1.6, 2.0)], objective=Objective("perf", target=1.5),
                   max_rounds=4)  # fmt: skip
    result = arch.run()
    assert result.reason is StopReason.TARGET_REACHED and result.converged and result.exit_code == 0
    assert len(result.state.rounds) == 3 and result.state.best_round == 2
    assert json.loads((arch.run_dir / "summary.json").read_text())["converged"] is True


def test_the_max_rounds_budget_still_stops_a_run_that_keeps_improving(tmp_path):
    arch, _ = make(tmp_path, [scored(s) for s in (1.1, 1.3, 1.6)], max_rounds=3, plateau_rounds=2)
    result = arch.run()
    assert result.reason is StopReason.MAX_ROUNDS and result.state.best_round == 2


# ---- what counts -----------------------------------------------------------------------------------


def test_a_failing_round_never_counts_whatever_it_measures(tmp_path):
    arch, runner = make(tmp_path, [scored(1.1), scored(9.0, WRONG), scored(1.2), scored(1.0)], max_rounds=4)
    result = arch.run()
    # The measure tier never ran on the failing round, so it has no score; and it never gates.
    assert scores(result) == [1.1, None, 1.2, 1.0] and not result.state.rounds[1].verdict_obj.measured
    assert result.state.best_round == 2 and result.state.best_objective["score"] == 1.2
    brief = runner.requests[2].prompt
    assert "| 1 | regression |" in brief and "| 0 | 1.1 |" in brief
    assert "Incumbent: round 0, speedup 1.1." in brief
    last = runner.requests[3].prompt
    assert "Incumbent: round 2, speedup 1.2" in last and "at least 1.224 (2% over the best)" in last
    assert "Budget left: 1 round, this one included." in last


def test_a_failing_round_counts_as_stalled(tmp_path):
    arch, _ = make(tmp_path, [scored(1.1), scored(9.0, WRONG), scored(9.0, WRONG), RIGHT], max_rounds=4,
                   plateau_rounds=2)  # fmt: skip
    result = arch.run()
    assert result.reason is StopReason.PLATEAU and len(result.state.rounds) == 3 and result.state.best_round == 0


def test_a_tie_keeps_the_earlier_round(tmp_path):
    result = make(tmp_path, [scored(s) for s in (1.2, 1.2, 1.1)], max_rounds=3)[0].run()
    assert result.state.best_round == 0 and result.state.best_objective == {"round": 0, "score": 1.2}


def test_a_passing_round_without_the_metric_does_not_count_and_a_measure_error_is_a_grader_error(tmp_path):
    result = make(tmp_path, [scored(1.1), scored("none"), scored(1.2)], max_rounds=3)[0].run()
    assert result.state.best_round == 2 and result.state.rounds[1].verdict_obj.passed
    result = make(tmp_path, [scored(1.1), scored("crash")], name="crash", max_rounds=3)[0].run()
    assert result.reason is StopReason.GRADER_ERROR and result.reason.resumable
    assert result.state.best_round == 0 and "crashed" in result.state.rounds[1].verdict_obj.measured["perf"]["error"]


def test_a_measure_tier_runs_only_on_a_passing_ladder_and_never_gates(tmp_path):
    def tier(name, verdict, **kw):
        (tmp_path / f"{name}.py").write_text(f"import json\nprint(json.dumps({verdict!r}))\n")
        from merlin.agent.config import GradeTier

        return GradeTier(name, ("{python}", f"{name}.py"), tmp_path, **kw)

    failing_measure = tier("perf", {"passed": False, "metrics": {"speedup": 0.5}}, measure=True)
    for gate, expected in ((True, {"speedup": 0.5}), (False, None)):
        ladder = ladder_from_tiers([tier("public", {"passed": gate}), failing_measure])
        assert [g.tier.name for g in ladder.graders] == ["public"] and [g.tier.name for g in ladder.measure] == ["perf"]
        v = ladder.grade(tmp_path, 0, tmp_path)
        assert v.passed is gate and v.score == float(gate) and v.metrics == {}
        assert (v.measured["perf"]["metrics"] if v.measured else None) == expected
    # A verdict without measure tiers records exactly what it did before.
    plain = Ladder(ladder.graders).grade(tmp_path, 0, tmp_path)
    assert "measured" not in plain.to_dict() and Verdict.from_dict(plain.to_dict()) == plain


def test_without_an_objective_the_decisions_are_unchanged():
    def record(i, passed, speedup):
        measured = {"perf": {"passed": True, "metrics": {"speedup": speedup}}} if passed else {}
        verdict = Verdict(passed, measured=measured).to_dict()
        return RoundRecord(i, "completed", "T", verdict, {"clean": True}, None, None, 1.0)

    from merlin.agent.config import Budget

    assert after_round(RunState("x"), Budget(), record(0, True, 1.0)) is StopReason.SOLVED
    state = RunState("x")
    assert after_round(state, Budget(), record(0, True, 1.0), Objective("perf")) is None
    assert state.best_objective == {"round": 0, "score": 1.0} and state.best_round == 0


def _timed(i, by_program, untimed=()):
    """A passing round whose perf tier timed ``by_program`` (speedups) and left ``untimed`` without an estimate."""
    speedup = round(math.exp(sum(math.log(x) for x in by_program.values()) / len(by_program)), 3)
    metrics = {"speedup": speedup, "speedup_by_program": by_program} | ({"untimed": list(untimed)} if untimed else {})
    verdict = Verdict(True, measured={"perf": {"passed": True, "metrics": metrics}}).to_dict()
    return RoundRecord(i, "completed", "T", verdict, {"clean": True}, None, None, 1.0)


def test_an_untimed_program_counts_for_correctness_only_when_rounds_are_compared():
    from merlin.agent.config import Budget
    from merlin.agent.nodes.steps.brief import objective_brief
    from merlin.agent.nodes.steps.decide import on_shared_programs

    # Round 0 left its slowest program untimed: 2.0 on the 3 it timed. Round 1 timed all 4 and is faster on
    # those 3 (2.1), but the fourth (1.2) pulls its own geomean down to 1.82.
    first = _timed(0, {"p0": 2.0, "p1": 2.0, "p2": 2.0}, untimed=["p3"])
    second = _timed(1, {"p0": 2.1, "p1": 2.1, "p2": 2.1, "p3": 1.2})
    assert second.verdict_obj.measured["perf"]["metrics"]["speedup"] < 2.0
    state, budget = RunState("x"), Budget(plateau_rounds=2)
    for record in (first, second):
        state.rounds.append(record)
        assert after_round(state, budget, record, Objective("perf")) is None
    # Compared on the 3 programs both timed, round 1 is 5% faster: it becomes the incumbent, not a stalled round.
    assert state.best_objective == {"round": 1, "score": second.verdict_obj.measured["perf"]["metrics"]["speedup"]}
    assert state.stalled_rounds == 0
    assert on_shared_programs([2.0, 1.82], [first.verdict_obj, second.verdict_obj], Objective("perf")) == ([2.0, 2.1], 3)
    # The same programs, another metric, or one side without per-program speedups: the values stand.
    assert on_shared_programs([2.0, 2.0], [first.verdict_obj, first.verdict_obj], Objective("perf")) == ([2.0, 2.0], None)
    assert on_shared_programs([2.0, 1.8], [first.verdict_obj, second.verdict_obj],
                              Objective("perf", metric="cycles")) == ([2.0, 1.8], None)  # fmt: skip
    assert on_shared_programs([2.0, 1.8], [first.verdict_obj, Verdict(True)], Objective("perf")) == ([2.0, 1.8], None)

    # The brief says which round leads, that untimed programs count for correctness only, and how rounds compare.
    config = dataclasses.replace(load_config(EXAMPLE), objective=Objective("perf"))
    state = RunState("x", rounds=[first])
    brief = objective_brief(state, config, 1)
    assert "| 0 | 2 (1 untimed) |" in brief and "Incumbent: round 0" in brief
    assert "1 correct program had no cycle estimate in the incumbent and count for correctness only" in brief
    # Round 2's own geomean (2.2) is higher only because it timed a fast fourth program; on the 3 both timed it
    # is slower, so round 0 stays the incumbent.
    state.rounds.append(_timed(2, {"p0": 1.98, "p1": 1.98, "p2": 1.98, "p3": 3.0}))
    assert state.rounds[-1].verdict_obj.measured["perf"]["metrics"]["speedup"] > 2.0
    brief = objective_brief(state, config, 3)
    assert "Incumbent: round 0" in brief
    assert "on the 3 programs both timed: 1.98 against 2)" in brief


# ---- restore_after ---------------------------------------------------------------------------------


def test_restore_after_puts_the_best_round_back_after_failing_rounds(tmp_path):
    # Rounds 1 and 2 fail; round 3's author changes nothing, so it grades exactly what was restored.
    steps = [scored(1.3), scored(1.0, WRONG), scored(2.0, WRONG), None, scored(1.4)]
    arch, runner = make(tmp_path, steps, max_rounds=5, restore_after=2)
    result = arch.run()
    assert result.state.restores == [{"after": 2, "to": 0}]
    rounds = arch.run_dir / "rounds"
    assert (rounds / "003" / "snapshot" / "kernel.py").read_text() == scored(1.3)
    assert scores(result) == [1.3, None, None, 1.3, 1.4] and result.state.best_round == 4
    assert "After round 2 the workspace was put back to round 0's files" in runner.requests[3].prompt
    assert "After 2 rounds in a row that do not count" in runner.requests[0].prompt


def test_restore_after_needs_a_best_round(tmp_path):
    result = make(tmp_path, [WRONG, WRONG, WRONG], max_rounds=3, restore_after=1)[0].run()
    assert result.state.restores == [] and result.state.best_round is None


# ---- the result: final tiers, the version, the stage tag ----------------------------------------------


def _tree(arch, ref, path="kernel.py"):
    """A file of ``ref`` in the run's history (git output loses the final newline; put it back)."""
    return versions.git(arch.run_dir / "oot.git", "show", f"{ref}:{path}") + "\n"


def test_the_final_tiers_and_the_version_take_the_best_round(tmp_path):
    # Round 1 is the last and passes the gating tier, but it is slower and truncates (fails the final tier).
    arch, _ = make(tmp_path, [scored(1.3), scored(1.1, TRUNCATES)], loop="compiler", max_rounds=2)
    result = arch.run()
    assert result.reason is StopReason.MAX_ROUNDS and result.state.best_round == 0
    final = result.state.final
    assert final["round"] == 0 and final["passed"] and final["commit"] == result.state.rounds[0].commit
    assert _tree(arch, "version-1") == scored(1.3) and result.state.versions[0]["round"] == 0
    record = json.loads(_tree(arch, "version-1", "experiment/reproduce.json"))
    assert record["outcome"]["best_objective"] == {"round": 0, "score": 1.3}
    assert record["objective"] == {"tier": "perf", "metric": "speedup", "min_gain": 0.02, "target": None}
    # The author's workspace is left as the last round left it.
    assert (arch.config.workspace / "kernel.py").read_text() == scored(1.1, TRUNCATES)


def test_without_an_objective_the_final_tiers_and_the_version_take_the_best_round_too(tmp_path):
    broken = "def requantize(acc, scale, zero_point):\n    return [max(-128, min(127, int(a))) for a in acc]\n"
    arch, _ = make(tmp_path, [WRONG, broken], objective=None, loop="compiler", max_rounds=2)
    result = arch.run()
    assert result.reason is StopReason.MAX_ROUNDS and result.state.best_round == 0  # 2/3 checks, then 1/3
    assert result.state.final["round"] == 0 and _tree(arch, "version-1") == WRONG


def test_a_stage_tags_the_best_round_and_a_later_run_moves_the_tag(tmp_path):
    first, _ = make(tmp_path, [scored(1.3), scored(1.1)], name="first", loop="compiler", stage="performance",
                    max_rounds=2)  # fmt: skip
    result = first.run()
    history = first.run_dir / "oot.git"
    assert versions.head(history, "performance^{commit}") == result.state.rounds[0].commit
    assert versions.versions(history) == ["version-1"]  # the stage tag is not a version
    # A run seeded from the first continues its history, tag included; its own best round takes the tag.
    second, _ = make(tmp_path, [scored(1.2), scored(1.5)], name="second", loop="compiler", stage="performance",
                     seed=first.run_dir, max_rounds=2)  # fmt: skip
    again = second.run()
    history = second.run_dir / "oot.git"
    assert again.state.best_round == 1
    assert versions.head(history, "performance^{commit}") == again.state.rounds[1].commit
    assert _tree(second, "performance") == scored(1.5) and _tree(second, "version-2") == scored(1.5)


# ---- configuration ---------------------------------------------------------------------------------


def _write(tmp_path, **changes):
    raw = json.loads(EXAMPLE.read_text())
    base = EXAMPLE.parent
    raw["task"] = {**raw["task"], "prompt_file": str(base / "task.md"),
                   "instructions_file": str(base / "instructions.md"),
                   "skills": [str(base / s) for s in raw["task"]["skills"]]}  # fmt: skip
    raw["workspace_template"] = str(base / raw["workspace_template"])
    for tier in raw["grader"]["tiers"]:
        tier["cwd"] = str(base / tier["cwd"])
    raw["grader"]["tiers"].append({"name": "perf", "argv": ["true"], "cwd": str(tmp_path), "measure": True})
    tiers = changes.pop("tiers", None)
    if tiers is not None:
        raw["grader"]["tiers"] = tiers(raw["grader"]["tiers"])
    budget = changes.pop("budget", {})
    raw["budget"] = {**raw["budget"], **budget}
    raw.update(changes)
    path = tmp_path / "run.json"
    path.write_text(json.dumps(raw))
    return path


def test_the_objective_is_read_from_the_config(tmp_path):
    objective = {"tier": "perf", "min_gain": 0.05, "target": 2}
    config = load_config(_write(tmp_path, objective=objective, stage="performance", budget={"restore_after": 3}),
                         run_dir=tmp_path / "run")  # fmt: skip
    assert config.objective == Objective("perf", "speedup", 0.05, 2.0) and config.stage == "performance"
    assert config.budget.restore_after == 3 and [t.measure for t in config.tiers] == [False, False, True]
    plain = load_config(_write(tmp_path), run_dir=tmp_path / "run")
    assert plain.objective is None and plain.stage is None and plain.budget.restore_after is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"objective": {"tier": "fpga"}}, "objective.tier 'fpga' names no grader tier"),
        ({"objective": {"tier": "public"}}, "objective.tier 'public' must be a measure tier"),
        ({"objective": {"tier": "perf", "goal": 2}}, "unknown objective fields: goal"),
        ({"objective": {"metric": "speedup"}}, "objective.tier must name the measure tier"),
        ({"objective": {"tier": "perf", "min_gain": -0.1}}, "objective.min_gain must be at least 0"),
        ({"budget": {"restore_after": 2}}, "budget.restore_after needs an objective"),
        ({"objective": {"tier": "perf"}, "budget": {"restore_after": 0}}, "restore_after must be at least 1"),
        ({"stage": "version-3"}, "must be a plain tag name"),
        ({"stage": "perf stage"}, "must be a plain tag name"),
        ({"tiers": lambda t: [*t[:2], {**t[2], "advisory": True}]}, "measure and also final or advisory"),
        ({"tiers": lambda t: [{**t[0], "measure": True}, *t[1:]]}, "not final and not advisory and not measure"),
    ],
)
def test_config_errors(tmp_path, changes, message):
    with pytest.raises(ConfigError, match=message):
        load_config(_write(tmp_path, **changes), run_dir=tmp_path / "run")


def test_a_stage_needs_a_compiler_run(tmp_path):
    with pytest.raises(RunError, match="only a compiler run keeps"):
        make(tmp_path, [], stage="performance")
