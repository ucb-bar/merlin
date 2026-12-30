"""Background grading: the agent keeps working while rounds are graded, and the run's results do not change.

The fake grader is the requantize example's real public tier (so its verdict depends only on the
snapshot) behind a delay the test controls per round. The fake agent is a scripted runner.
"""

import dataclasses
import json
import os
import random
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from tests.assertions import raises
from scripted import EXAMPLE, KERNEL, RIGHT, TRUNCATES, WRONG, ScriptedRunner, measure_tier, report, review, scored

from merlin.agent import Architect, ConfigError, GradeSchedule, Objective, StopReason, load_config
from merlin.agent.codex import TurnStatus
from merlin.agent.nodes.steps import snapshot as snapshots
from merlin.agent.nodes.steps.background import Grades
from merlin.agent.nodes.steps.grade import Verdict
from merlin.agent.nodes.tools import jobs
from merlin.agent.state import RunState
from merlin.common import cpu_pool
from merlin.oot.repository import versions

OK = TurnStatus.COMPLETED


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", None)  # re-read TMPDIR
    monkeypatch.setenv("MERLIN_CPU_POOL", "off")


class Slow(ScriptedRunner):
    """The scripted agent, taking ``turn_s`` per turn; ``crash_at`` raises in that turn (a dying architect)."""

    def __init__(self, *args, turn_s=0.0, crash_at=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.turn_s, self.crash_at, self.turns = turn_s, crash_at, 0

    def run_turn(self, request):
        if self.turns == self.crash_at:
            raise KeyboardInterrupt("the architect dies mid-turn")
        self.turns += 1
        time.sleep(self.turn_s)
        return super().run_turn(request)


class Delayed:
    """A grader whose verdict is the inner ladder's (a function of the snapshot) and whose speed the test sets.

    ``delay(index)`` gives each round's delay; ``gates[index]`` holds that round's grade until set.
    """

    def __init__(self, ladder, delay=lambda index: 0.0, gates=None):
        self.ladder, self.delay, self.gates = ladder, delay, gates or {}
        self.calls, self._lock = [], threading.Lock()

    @property
    def graders(self):
        return self.ladder.graders

    @property
    def advisory(self):
        return self.ladder.advisory

    def grade(self, workspace, index, run_dir):
        started = time.monotonic()
        if index in self.gates:
            assert self.gates[index].wait(30)
        time.sleep(self.delay(index))
        verdict = self.ladder.grade(workspace, index, run_dir)
        with self._lock:
            self.calls.append((index, started, time.monotonic(), threading.current_thread().name))
        return verdict


def make(tmp_path, name, steps, *, background, lanes=2, ahead=1, delay=lambda i: 0.0, gates=None, loop="improve",
         reviewer=None, turn_s=0.0, crash_at=None, objective=None, stage=None, **budget):  # fmt: skip
    config = load_config(EXAMPLE, run_dir=tmp_path / name)
    config = dataclasses.replace(config, loop=loop, grading=GradeSchedule(background, lanes, ahead))
    if objective is not None:  # the perf measure tier scores what the scripted author writes (scripted.scored)
        tiers = (*config.tiers, measure_tier(tmp_path / "perf"))
        config = dataclasses.replace(config, tiers=tiers, objective=objective, stage=stage)
    if budget:
        config = dataclasses.replace(config, budget=dataclasses.replace(config.budget, **budget))
    runners = {"author": Slow(config.workspace, list(steps), turn_s=turn_s, crash_at=crash_at)}
    if reviewer is not None:
        runners["reviewer"] = Slow(config.workspace, list(reviewer), thread="R")
    arch = Architect(config, runners=runners, sleep=lambda s: None)
    arch.grader = Delayed(arch.grader, delay, gates)
    return arch, runners


def outcome(result):
    """What must not depend on timing: the decided rounds' snapshots and verdicts, the stop, the best and final."""
    state = result.state
    rounds = json.loads(json.dumps([(r.index, r.digest, r.verdict, r.audit, r.report) for r in state.rounds]))
    final = json.loads(json.dumps((state.final or {}).get("verdict")))
    # Compare the decision separately from the observed gate completion time.
    for verdict in [*(row[2] for row in rounds), final]:
        if verdict and "gates_finished_at" in verdict:
            assert 0 < verdict.pop("gates_finished_at") <= time.time()
    plateau = (state.best_progress, state.stalled_rounds)
    return result.reason, rounds, state.best_round, final, plateau, state.next_round


C = (OK, report())
# Public checks passed: BROKEN 1/3 (only saturation), WRONG 2/3 (no zero point), RIGHT and TRUNCATES 3/3.
BROKEN = KERNEL.format("int(a)")
MINUS = KERNEL.format("round(a * scale) - zero_point")  # 2/3, like WRONG, with other sources
SCRIPTS = {
    # solved in round 2; with background grading the author also runs past it, which decides nothing
    "solved": {"steps": [(BROKEN, *C), (WRONG, *C), (RIGHT, *C), (TRUNCATES, *C)], "max_rounds": 5},
    # stuck: the plateau stops it after round 2
    "plateau": {"steps": [(WRONG, *C)] * 5, "max_rounds": 6, "plateau_rounds": 2},
    # progress, then a regression; the round budget stops it; round 1 is the best
    "budget": {"steps": [(BROKEN, *C), (WRONG, *C), (BROKEN, *C), (RIGHT, *C)], "max_rounds": 3, "plateau_rounds": 0},
    # the author changes nothing for a round: identical snapshots share one grade
    "unchanged": {
        "steps": [(BROKEN, *C), (None, *C), (WRONG, *C), (None, *C), (RIGHT, *C), (WRONG, *C)],
        "max_rounds": 6,
        "plateau_rounds": 0,
    },
    # an early surrender is declined, a later one stops the run
    "surrender": {
        "steps": [(WRONG, OK, report("done")), (WRONG, OK, report("done")), (WRONG, *C)],
        "min_rounds": 2,
        "max_rounds": 4,
    },
}
DELAYS = {
    "instant": lambda i: 0.0,
    "slow": lambda i: 0.15,
    "older-slower": lambda i: max(0.0, 0.3 - 0.06 * i),
    "random": lambda i: random.Random(i * 7919).uniform(0, 0.2),
}


SCHEDULES = [(delay, lanes, ahead) for delay in DELAYS for lanes, ahead in ((2, 1), (1, 2))] + [("random", 2, 3)]


@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_background_grading_decides_exactly_as_blocking_grading(tmp_path, script):
    spec = dict(SCRIPTS[script])
    steps = spec.pop("steps")
    steps += [steps[-1]] * (spec["max_rounds"] - len(steps))  # enough turns for rounds past the stop
    blocking = make(tmp_path, "blocking", steps, background=False, **spec)[0].run()
    expected = outcome(blocking)
    assert blocking.state.overrun == [] and blocking.state.decided == len(blocking.state.rounds)
    workspace = (tmp_path / "blocking" / "workspace" / "kernel.py").read_text()
    for name, lanes, ahead in SCHEDULES:
        arch, _ = make(tmp_path, f"bg-{name}-{lanes}-{ahead}", steps, background=True, lanes=lanes, ahead=ahead,
                       delay=DELAYS[name], turn_s=0.02, **spec)  # fmt: skip
        result = arch.run()
        assert outcome(result) == expected, (name, lanes, ahead)
        for record in result.state.rounds:
            if record.same_as is None:
                assert 0 < record.grader_finished_at <= record.graded_at
            else:
                assert record.grader_finished_at is None
        # The workspace is left as blocking mode leaves it (rounds past the stop are undone).
        assert (arch.config.workspace / "kernel.py").read_text() == workspace
        summary = json.loads((arch.run_dir / "summary.json").read_text())
        assert summary["grading"] == "background" and summary["best_round"] == expected[2]
        # Rounds past a stopping decision are graded and kept apart: exactly the ``ahead`` rounds (within the
        # round budget) that started before the decision was due, whatever the timing.
        stop = result.state.rounds[-1].index
        decision = result.reason not in (StopReason.MAX_ROUNDS,)
        expected_overrun = list(range(stop + 1, min(stop + ahead, spec["max_rounds"] - 1) + 1)) if decision else []
        assert [r.index for r in result.state.overrun] == expected_overrun, (name, lanes, ahead)
        if script == "unchanged":  # the rounds that changed nothing shared the grade of the round before
            assert {r.index: r.same_as for r in result.state.rounds if r.same_as is not None} == {1: 0, 3: 2}
        for r in result.state.overrun:
            assert not r.pending and r.verdict and (arch.run_dir / "rounds" / f"{r.index:03d}.overrun").is_dir()
        for r in result.state.rounds:
            on_disk = json.loads((arch.run_dir / "rounds" / f"{r.index:03d}" / "verdict.json").read_text())
            assert on_disk == json.loads(json.dumps(r.verdict))


FAILS = WRONG  # fails the gating tier, whatever speedup it claims
OBJECTIVES = {
    # a failing start, a restore after two failing rounds, a best that no later round beats by 2%: a plateau
    "plateau-restore": {
        "steps": [scored(9.0, FAILS), scored(1.10), scored(9.0, FAILS), scored(8.0, FAILS), scored(1.25),
                  scored(1.26), scored(1.26), scored(1.20)],
        "objective": Objective("perf"),
        "max_rounds": 10, "plateau_rounds": 3, "restore_after": 2,
        "expected": (StopReason.PLATEAU, 5, [{"after": 3, "to": 1}]),
    },
    # a failing round with the highest score counts for nothing; the target stops the run
    "target": {
        "steps": [scored(1.1), scored(3.0, FAILS), scored(1.4), scored(1.6)],
        "objective": Objective("perf", target=1.5),
        "max_rounds": 6, "plateau_rounds": 2,
        "expected": (StopReason.TARGET_REACHED, 3, []),
    },
}  # fmt: skip


@pytest.mark.parametrize("script", sorted(OBJECTIVES))
def test_background_grading_decides_an_objective_exactly_as_blocking_grading(tmp_path, script):
    spec = dict(OBJECTIVES[script])
    steps = [(source, *C) for source in spec.pop("steps")]
    reason, best, restores = spec.pop("expected")
    steps += [steps[-1]] * (spec["max_rounds"] - len(steps))
    runs = []
    for name, background, lanes, ahead, delay in (("blocking", False, 2, 1, "instant"), ("bg-a", True, 2, 1, "instant"),
                                                  ("bg-b", True, 1, 2, "random"), ("bg-c", True, 2, 1, "older-slower")):
        arch, _ = make(tmp_path, name, steps, background=background, lanes=lanes, ahead=ahead, delay=DELAYS[delay],
                       turn_s=0.02 if background else 0.0, loop="compiler", stage="performance", **spec)  # fmt: skip
        result = arch.run()
        state = result.state
        history = arch.run_dir / "oot.git"
        released = {ref: versions.git(history, "show", f"{ref}:kernel.py") for ref in ("version-1", "performance")}
        runs.append((outcome(result), state.best_objective, state.restores, state.versions[0]["round"], released))
        assert (result.reason, state.best_round, state.restores) == (reason, best, restores), name
        assert versions.head(history, "performance^{commit}") == state.round(best).commit
        assert released["version-1"] + "\n" == (arch.run_dir / "rounds" / f"{best:03d}" / "snapshot" / "kernel.py").read_text()
    assert all(run == runs[0] for run in runs[1:])


def test_status_shows_pending_shared_and_overrun_rounds(tmp_path, capsys):
    from merlin.agent import cli

    steps = [(BROKEN, *C), (None, *C), (RIGHT, *C), (WRONG, *C)]
    arch, _ = make(tmp_path, "bg", steps, background=True, delay=lambda i: 0.05, max_rounds=5)
    arch.run()
    assert cli.main(["status", str(arch.run_dir)]) == 0
    out = capsys.readouterr().out
    assert "same-as-round=0" in out and "round 3: overrun" in out and "best round: 2" in out


def test_the_review_loop_and_its_reviewer_see_a_pending_grade(tmp_path):
    steps = [(BROKEN, *C), (WRONG, *C), (RIGHT, *C), (RIGHT, *C)]
    reviews = [(None, OK, review("revise", "check the zero point"))] * 4
    blocking = make(tmp_path, "blocking", steps, background=False, loop="review", reviewer=reviews)[0].run()
    arch, runners = make(tmp_path, "bg", steps, background=True, loop="review", reviewer=reviews,
                         delay=lambda i: 0.2)  # fmt: skip
    result = arch.run()
    assert outcome(result) == outcome(blocking) and result.reason is StopReason.SOLVED
    assert "still grading this round" in runners["reviewer"].requests[0].prompt


def test_the_next_brief_shows_finished_grades_and_pending_ones(tmp_path):
    gates = {0: threading.Event(), 1: threading.Event()}
    steps = [(WRONG, *C), (MINUS, *C), (WRONG, *C), (RIGHT, *C)]
    arch, runners = make(tmp_path, "bg", steps, background=True, ahead=2, gates=gates, max_rounds=4,
                         plateau_rounds=0)  # fmt: skip
    original = runners["author"].run_turn

    def turn(request):
        done = len(runners["author"].requests)
        if done == 1:  # round 1's turn: round 0's grade finishes before round 2's brief is built
            gates[0].set()
            _until(lambda: any(c[0] == 0 for c in arch.grader.calls))
            time.sleep(0.2)
        if done == 2:
            gates[1].set()
        return original(request)

    runners["author"].run_turn = turn
    result = arch.run()
    prompts = [r.prompt for r in runners["author"].requests]
    assert "| 0 | pending |" in prompts[1] and "No round has been graded yet" in prompts[1]
    # Round 2's brief: round 0 graded and shown with its failing checks, round 1 still pending.
    assert "| 0 | no | 2/3 |" in prompts[2] and "| 1 | pending |" in prompts[2]
    assert "public/zero_point" in prompts[2] and "round 0's" in prompts[2]
    assert result.reason is StopReason.SOLVED and result.state.rounds[-1].index == 3


def test_turnaround_background_overlaps_grading_with_the_next_turn(tmp_path):
    steps = [(BROKEN, *C), (WRONG, *C), (BROKEN, *C), (WRONG, *C), (RIGHT, *C), (RIGHT, *C)]
    times = {}
    for background in (False, True):
        arch, _ = make(tmp_path, f"t{background}", steps, background=background, delay=lambda i: 0.4, turn_s=0.4,
                       plateau_rounds=0, max_rounds=6)  # fmt: skip
        started = time.monotonic()
        result = arch.run()
        times[background] = time.monotonic() - started
        assert result.reason is StopReason.SOLVED
    # Five rounds of (0.4 s turn + 0.4 s grade) take about 4 s blocking. In the background the grades
    # overlap the next turns: six turns (one past the stop) and the last grade, about 2.8 s.
    assert times[True] < 0.85 * times[False], times


def test_a_crashed_background_run_resumes_and_regrades_what_it_lost(tmp_path):
    steps = [(BROKEN, *C), (WRONG, *C), (BROKEN, *C), (RIGHT, *C), (RIGHT, *C)]
    blocking = make(tmp_path, "blocking", steps, background=False, max_rounds=5, plateau_rounds=0)[0].run()
    arch, _ = make(tmp_path, "bg", steps, background=True, delay=lambda i: 0.3, crash_at=2, max_rounds=5,
                   plateau_rounds=0)  # fmt: skip
    with pytest.raises(KeyboardInterrupt):
        arch.run()
    saved = RunState.load(arch.run_dir)
    # Round 0 was decided before round 2 started; round 1's grade was running when the run died.
    assert [r.index for r in saved.rounds] == [0, 1] and saved.decided == 1 and not saved.rounds[0].pending
    assert not list((tmp_path / "tmp").glob("merlin-agent-*")), "the grading session's scratch is removed"
    again = Architect(arch.config, runners={"author": Slow(arch.config.workspace, steps[2:])}, sleep=lambda s: None)
    again.grader = Delayed(again.grader, lambda i: 0.1)
    result = again.run(resume=True)
    assert outcome(result) == outcome(blocking)


def test_finished_snapshots_keep_build_output_only_when_best_or_last(tmp_path):
    class Builds(Delayed):
        def grade(self, workspace, index, run_dir):
            (workspace / "build").mkdir(exist_ok=True)
            (workspace / "build" / "big.o").write_bytes(b"x" * 1000)
            (run_dir / "oot-run" / f"round-{index:03d}-spike-seed0").mkdir(parents=True, exist_ok=True)
            return super().grade(workspace, index, run_dir)

    steps = [(BROKEN, *C), (WRONG, *C), (BROKEN, *C), (MINUS, *C), (RIGHT, *C)]
    arch, _ = make(tmp_path, "bg", steps, background=True, max_rounds=6, plateau_rounds=2)
    arch.grader = Builds(arch.grader.ladder)
    result = arch.run()
    assert result.reason is StopReason.PLATEAU and result.state.best_round == 1
    kept = {
        r.index
        for r in result.state.rounds
        if (arch.run_dir / "rounds" / f"{r.index:03d}" / "snapshot" / "build").exists()
    }
    assert kept == {1, 3}  # the best (which the final tiers grade), and the last decided
    runs = {p.name[:9] for p in (arch.run_dir / "oot-run").iterdir()}
    assert runs == {"round-001", "round-003"}
    overrun = result.state.overrun
    assert [r.index for r in overrun] == [4]
    assert not (arch.run_dir / "rounds" / "004.overrun" / "snapshot" / "build").exists()
    # Sources stay: the snapshot is the record of what was graded.
    assert (arch.run_dir / "rounds" / "000" / "snapshot" / "kernel.py").read_text() == BROKEN


# ---- the grading session ---------------------------------------------------------------------


class Gated:
    """Verdicts on demand: each round's grade waits for its gate and reports the CPU class it would take."""

    def __init__(self):
        self.gates, self.started, self.classes = {}, [], {}
        self._lock = threading.Lock()

    def gate(self, index):
        return self.gates.setdefault(index, threading.Event())

    def grade(self, workspace, index, run_dir):
        from merlin.agent.nodes.steps.grade import LAUNCH

        with self._lock:
            self.started.append(index)
        env = {**os.environ, **LAUNCH.get().env}
        self.classes[index] = [cpu_pool.priority(environ=env)]
        assert self.gate(index).wait(30)
        self.classes[index].append(cpu_pool.priority(environ=env))
        return Verdict(index % 2 == 0, summary=f"round {index}")


def _until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_a_newer_snapshot_demotes_older_grades_and_a_waited_grade_is_promoted(tmp_path):
    grader = Gated()
    with Grades(grader, tmp_path, background=True, lanes=2) as grades:
        grades.submit(0, tmp_path / "s0", "d0")
        _until(lambda: grader.started == [0])
        assert grades.priority(0) == "GRADE"
        grades.submit(1, tmp_path / "s1", "d1")
        grades.submit(2, tmp_path / "s2", "d2")  # both lanes busy: queued
        _until(lambda: grader.started == [0, 1])
        assert (grades.priority(0), grades.priority(1), grades.priority(2)) == ("CHECK", "CHECK", "GRADE")
        assert grader.classes[0] == [cpu_pool.GRADE]  # what it took before the newer snapshots came
        grader.gate(1).set()
        _until(lambda: grader.started == [0, 1, 2])  # the freed lane goes to the newest
        grader.gate(2).set()
        assert grades.result(2, wait=True).verdict.passed
        assert grades.result(0) is None
        waiter = threading.Thread(target=grades.result, args=(0,), kwargs={"wait": True})
        waiter.start()
        _until(lambda: grades.priority(0) == "GRADE")  # a decision waits on it
        grader.gate(0).set()
        waiter.join(10)
        assert grader.classes[0] == [cpu_pool.GRADE, cpu_pool.GRADE] and grader.classes[1][-1] == cpu_pool.CHECK
        assert grades.result(0).verdict.summary == "round 0"


def test_an_identical_snapshot_shares_a_grade_unless_that_grade_failed(tmp_path):
    grader = Gated()
    with Grades(grader, tmp_path, background=True) as grades:
        grades.submit(0, tmp_path / "s0", "same")
        grades.submit(1, tmp_path / "s1", "same")
        grader.gate(0).set()
        assert grades.result(1, wait=True).same_as == 0 and grader.started == [0]

    class Failing(Gated):
        def grade(self, workspace, index, run_dir):
            verdict = super().grade(workspace, index, run_dir)
            return Verdict(False, error="tier crashed") if index == 0 else verdict

    grader = Failing()
    with Grades(grader, tmp_path, background=True) as grades:
        grades.submit(0, tmp_path / "s0", "same")
        grades.submit(1, tmp_path / "s1", "same")
        grader.gate(0).set()
        grader.gate(1).set()
        result = grades.result(1, wait=True)
        assert result.same_as is None and not result.verdict.error and sorted(grader.started) == [0, 1]


def test_a_grader_that_raises_is_a_grader_error(tmp_path):
    class Raises:
        def grade(self, workspace, index, run_dir):
            raise OSError("disk gone")

    with Grades(Raises(), tmp_path, background=True) as grades:
        grades.submit(0, tmp_path, None)
        assert "disk gone" in grades.result(0, wait=True).verdict.error


def test_snapshot_digest_restore_and_prune(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for tree in (a, b):
        (tree / "src").mkdir(parents=True)
        (tree / "src" / "k.py").write_text("x = 1\n")
    assert snapshots.digest(a) == snapshots.digest(b)
    (b / "src" / "k.py").chmod(0o755)
    assert snapshots.digest(a) != snapshots.digest(b)
    workspace = tmp_path / "ws"
    (workspace / ".git").mkdir(parents=True)
    (workspace / "build").mkdir()
    (workspace / "new.py").write_text("later edit")
    (a / "build").mkdir()
    (a / "build" / "grader.o").write_text("built by grading")
    snapshots.restore(a, workspace)
    assert sorted(p.name for p in workspace.iterdir()) == [".git", "build", "src"]
    assert not (workspace / "build" / "grader.o").exists()
    round_dir, run_dir = tmp_path / "rounds" / "003", tmp_path
    (round_dir / "snapshot" / "build").mkdir(parents=True)
    (round_dir / "snapshot" / "build" / "x").write_bytes(b"12345")
    (run_dir / "oot-run" / "round-003-spike-seed0").mkdir(parents=True)
    (run_dir / "oot-run" / "round-013-spike-seed0").mkdir(parents=True)
    assert snapshots.prune(round_dir, run_dir, 3) == 5
    assert [p.name for p in (run_dir / "oot-run").iterdir()] == ["round-013-spike-seed0"]


def test_the_schedule_is_configured_under_grader(tmp_path):
    assert load_config(EXAMPLE).grading == GradeSchedule(background=False, lanes=2, ahead=1)
    raw = json.loads(EXAMPLE.read_text())
    raw["grader"].update(background=True, lanes=3, ahead=2)
    copy = tmp_path / "run.json"
    for name in ("task.md", "instructions.md"):
        (tmp_path / name).write_text((EXAMPLE.parent / name).read_text())
    raw["workspace_template"] = str(EXAMPLE.parent / "starter")
    raw["task"]["skills"] = [str(EXAMPLE.parent / s) for s in raw["task"]["skills"]]
    for tier in raw["grader"]["tiers"]:
        tier["cwd"] = str(EXAMPLE.parent / tier["cwd"])
    copy.write_text(json.dumps(raw))
    assert load_config(copy).grading == GradeSchedule(True, 3, 2)
    raw["grader"]["snapshot"] = False
    copy.write_text(json.dumps(raw))
    with raises(ConfigError, contains="needs grader.snapshot"):
        load_config(copy)
    raw["grader"].update(snapshot=True, lanes=0)
    copy.write_text(json.dumps(raw))
    with raises(ConfigError, contains="at least 1"):
        load_config(copy)


# ---- no orphans: SIGTERM and SIGKILL of the architect -------------------------------------------

PARENT = textwrap.dedent(
    """
    import dataclasses, json, sys, time
    from pathlib import Path
    sys.path.insert(0, {tests!r})
    from scripted import EXAMPLE, WRONG, ScriptedRunner, report
    from merlin.agent import Architect, GradeSchedule, load_config
    from merlin.agent.codex import TurnStatus
    from merlin.agent.config import GradeTier

    class Waits(ScriptedRunner):
        def run_turn(self, request):
            if self.requests:  # round 1: the agent works while round 0 is graded, until killed
                Path({ready!r}).write_text("ready")
                time.sleep(120)
            return super().run_turn(request)

    config = load_config(EXAMPLE, run_dir=Path({run!r}))
    # A tier that starts a grandchild and sleeps: both must die with the run.
    tier = GradeTier("slow", ("{{python}}", "-c", "import subprocess, time; subprocess.Popen(['sleep', '300']); "
                     "time.sleep(300)"), EXAMPLE.parent / "grader", timeout_s=600)
    config = dataclasses.replace(config, tiers=(tier,), grading=GradeSchedule(True))
    steps = [(WRONG, TurnStatus.COMPLETED, report())] * 3
    Architect(config, runners={{"author": Waits(config.workspace, steps)}}, sleep=lambda s: None).run()
    """
)


def _ours(scratch_glob):
    """Processes whose environment names a grading session under the test's temporary directory."""
    found = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if scratch_glob.encode() in (proc / "environ").read_bytes():
                found.append(int(proc.name))
        except OSError:
            continue
    return found


@pytest.mark.parametrize("how", [signal.SIGTERM, signal.SIGKILL])
def test_no_tier_or_scratch_outlives_a_killed_run(tmp_path, how):
    if not Path("/proc/self/environ").exists():
        pytest.skip("needs /proc")
    tmp = tmp_path / "tmp"
    script = tmp_path / "parent.py"
    ready = tmp_path / "ready"
    script.write_text(PARENT.format(tests=str(Path(__file__).parent), ready=str(ready), run=str(tmp_path / "run")))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(__file__).parents[3] / "src"),
                                                        os.environ.get("PYTHONPATH", "")])}  # fmt: skip
    parent = subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE)  # fmt: skip
    try:
        _until(lambda: ready.exists() and len(_ours(str(tmp / "merlin-agent-"))) >= 2, timeout=60)
        sessions = list(tmp.glob("merlin-agent-*"))
        assert len(sessions) == 1 and list((sessions[0] / "groups").iterdir())
        parent.send_signal(how)
        parent.wait(30)
        if how == signal.SIGTERM:
            assert parent.returncode == 143, parent.stderr.read().decode()[-2000:]
        else:  # nothing ran in the parent: the tier and its grandchild live on until the next session sweeps
            assert _ours(str(tmp / "merlin-agent-")) and sessions[0].is_dir()
            fresh = jobs.session_scratch()
            fresh.rmdir()
        _until(lambda: not _ours(str(tmp / "merlin-agent-")))
        assert not list(tmp.glob("merlin-agent-*"))
    finally:
        if parent.poll() is None:
            parent.kill()
        for pid in _ours(str(tmp / "merlin-agent-")):
            os.kill(pid, signal.SIGKILL)
