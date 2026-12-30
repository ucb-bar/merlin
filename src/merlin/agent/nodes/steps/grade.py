"""Independent grading: a ladder of commands that run outside the agent's sandbox.

Each tier is a command that prints one JSON verdict::

    {"passed": true, "score": 0.75, "summary": "...",
     "checks": [{"name": "rounding", "passed": false, "detail": "..."}]}

Tiers run in order, cheapest first. The ladder stops at the first failed gate
or at the end of its named group. Peer gates in a group produce independent
diagnostics. A tier that times out, prints no verdict, prints a pass without a
passing check, or prints a pass and then exits nonzero is a *grader error*, which is
reported separately from a failing grade: it says nothing about the agent's work.
A check whose ``passed`` is null was not measured: it does not pass, and feedback
does not call it a failure.

The command sees these environment variables:

``MERLIN_LOOP_WORKSPACE``  directory to grade (a snapshot of the workspace by default)
``MERLIN_LOOP_ROUND``      round index
``MERLIN_LOOP_RUN_DIR``    the run directory
``MERLIN_LOOP_DENY``       paths the code under test must not read (for sandboxed graders)
``MERLIN_CPU_PRIORITY``    ``GRADE``: the class of the shared CPU allowance its work takes
                           (:mod:`merlin.agent.nodes.cpu`; a tier's own ``env`` may override it)

Final tiers (``"final": true``) also see ``MERLIN_FINAL=1`` and, when the run sets
``eval.seed``, ``MERLIN_EVAL_SEED``. A verdict may add ``metrics`` (a dict) and
``artifacts`` (``[{"path", "sha256", "run"}]``, a path relative to the tier's
directory or absolute).

Measurements stay with the tier that made them: the combined verdict keeps each
tier's ``metrics`` in ``metrics_by_tier``, so a cycle-approx engine's cycles and an
cycle-accurate cycles never overwrite each other. ``metrics`` is the flat view older
readers use: the tiers' metrics merged in order, except that a tier reporting
``cycles`` replaces everything an earlier cycle-reporting tier put there, so one
tier's measurement is never mixed with another's.

Advisory tiers (``"advisory": true``) run every round after the ladder, even when
it stopped at a failing tier. Their verdicts go to ``Verdict.advisory`` by tier name
and never change ``passed``, ``checks``, ``score`` or ``tier``, so they decide no stop
and no plateau; a grader error in one is recorded there, not as the round's error.

Measure tiers (``"measure": true``) run after the ladder only when it passed, and are recorded
the same way in ``Verdict.measured``. A measured regression affects the objective. A broken
measurement invalidates the round and stops concurrent measurements.

A tier that uses a host-wide resource only one user may hold at a time (``"exclusive": "fpga"``)
holds :func:`merlin.common.cpu_pool.limit` of that name, with concurrency 1, while it runs: tiers of
parallel runs and pipelines queue for it instead of failing.

An argument written ``{python}`` is replaced by the interpreter running the
architect, and Merlin's source directory is put first on ``PYTHONPATH``, so a
grader can use Merlin (``{python} -m merlin.oot check``) from any directory.

Each tier runs in its own process group, which is killed when the tier ends, times out or
is interrupted, so nothing it started outlives it. Inside an agent run (:data:`LAUNCH`, set
by :mod:`merlin.agent.nodes.steps.background`) a tier also gets that grade's environment
and its process group is noted in the run's scratch directory, for the next session to
kill should the run itself be killed.

The ``Grade`` step grades the round at once (blocking), or, when the run grades in the
background (``grader.background``), submits the snapshot and lets the round go on; the
verdict is filled in later (:mod:`merlin.agent.nodes.steps.background`).
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any

from merlin.agent.codex.transcript import clip
from merlin.agent.config import GradeTier
from merlin.agent.nodes import cpu
from merlin.common import cache, cpu_pool
from merlin.infra.phase_usage import LOG_ENV

if TYPE_CHECKING:
    from merlin.agent.nodes.steps.base import RoundContext


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool | None  # None: not measured
    detail: str = ""


@dataclass(frozen=True)
class Verdict:
    passed: bool
    checks: tuple[Check, ...] = ()
    score: float | None = None
    tier: str | None = None
    summary: str = ""
    error: str | None = None
    # Measurements a tier reports (e.g. {"cycles": 1234}) and files it produced
    # ([{"path": ..., "sha256": ..., "run": "fpga-run-elf ..."}]).
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: tuple[dict[str, Any], ...] = ()
    # Each tier's own metrics, by tier name (a combined verdict; see the module docstring).
    metrics_by_tier: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Advisory tiers' verdicts (as dicts), by tier name: recorded and shown, never deciding.
    advisory: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Measure tiers' verdicts (as dicts), by tier name: run only on a passing ladder; an objective scores them.
    measured: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Evaluator clock, before waiting for performance jobs or collecting feedback.
    gates_finished_at: float | None = None

    @property
    def n_passed(self) -> int:
        return sum(bool(c.passed) for c in self.checks)

    @property
    def tally(self) -> str:
        """``3/5``, and how many of the others nobody measured."""
        missing = sum(c.passed is None for c in self.checks)
        return f"{self.n_passed}/{len(self.checks)}" + (f" ({missing} not measured)" if missing else "")

    def progress_key(self) -> tuple[int, float]:
        """Higher is better. Used to detect a plateau, never to decide success."""
        return (self.n_passed, self.score or 0.0)

    def failing(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not self.measured:  # only runs with measure tiers record them, so other records read as before
            del data["measured"]
        if self.gates_finished_at is None:
            del data["gates_finished_at"]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Verdict:
        return cls(
            passed=bool(data.get("passed")),
            checks=tuple(Check(**c) for c in data.get("checks", ())),
            score=data.get("score"),
            tier=data.get("tier"),
            summary=str(data.get("summary", "")),
            error=data.get("error"),
            metrics=dict(data.get("metrics") or {}),
            artifacts=tuple(data.get("artifacts") or ()),
            metrics_by_tier={str(k): dict(v) for k, v in (data.get("metrics_by_tier") or {}).items()},
            advisory={str(k): dict(v) for k, v in (data.get("advisory") or {}).items()},
            measured={str(k): dict(v) for k, v in (data.get("measured") or {}).items()},
            gates_finished_at=data.get("gates_finished_at"),
        )


def parse_verdict(stdout: str, *, advisory: bool = False) -> Verdict:
    """Read the verdict from stdout: the whole text, or else its last JSON line.

    A pass that decides something needs its checks. An ``advisory`` tier, or a verdict that says it is, decides nothing."""
    candidates = [stdout] + [line for line in reversed(stdout.splitlines()) if line.strip().startswith("{")]
    for text in candidates:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("passed"), bool):
            if data.get("error"):
                return Verdict(False, error=clip(str(data["error"]), 2000))
            rows = data.get("checks", [])
            if not isinstance(rows, list) or any(
                not isinstance(c, dict) or type(c.get("passed", "")) not in (bool, type(None)) for c in rows
            ):
                raise ValueError("each verdict check needs a boolean or null 'passed' field")
            checks = tuple(Check(str(c.get("name", f"check{i}")), c["passed"], str(c.get("detail", "")))
                           for i, c in enumerate(rows))
            if data["passed"] and (failed := [c.name for c in checks if not c.passed]):
                raise ValueError("a passing verdict contains checks that did not pass: " + ", ".join(failed))
            if data["passed"] and not checks and not (advisory or data.get("advisory")):
                raise ValueError("the tier printed a pass without a check that passed")
            score = data.get("score")
            if score is None:
                score = (sum(bool(c.passed) for c in checks) / len(checks)) if checks else float(data["passed"])
            elif type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError("verdict score must be finite")
            metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
            artifacts = tuple(a for a in data.get("artifacts") or () if isinstance(a, dict))
            return Verdict(
                data["passed"], checks, float(score), summary=str(data.get("summary", "")),
                metrics=metrics, artifacts=artifacts,
            )  # fmt: skip
    raise ValueError("no JSON verdict with a boolean 'passed' field on stdout")


@dataclass(frozen=True)
class Launch:
    """How tiers start inside an agent run: extra environment, and who hears of each process group."""

    env: Mapping[str, str] = field(default_factory=dict)
    started: Callable[[int], None] = lambda pgid: None
    finished: Callable[[int], None] = lambda pgid: None


#: The launch of the grade running in this thread (unset: a tier runs with no extras).
LAUNCH: contextvars.ContextVar[Launch | None] = contextvars.ContextVar("merlin_grade_launch", default=None)


@dataclass
class CommandGrader:
    tier: GradeTier
    env: dict[str, str] = field(default_factory=dict)
    deadline: float | None = None
    phase_log: Path | None = None

    def grade(self, workspace: Path, round_index: int, run_dir: Path) -> Verdict:
        if self.tier.exclusive is None:
            return self._grade(workspace, round_index, run_dir)
        left = None if self.deadline is None else max(0, self.deadline - time.time())
        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(cpu_pool.limit(self.tier.exclusive, 1, priority=cpu_pool.GRADE,
                                                   label=f"tier {self.tier.name}", timeout=left))
            except TimeoutError:
                return self._cutoff()
            return self._grade(workspace, round_index, run_dir)

    def _cutoff(self) -> Verdict:
        return Verdict(False, error=f"tier {self.tier.name}: study grading deadline reached")

    def _grade(self, workspace: Path, round_index: int, run_dir: Path) -> Verdict:
        timeout = self.tier.timeout_s
        left = None if self.deadline is None else self.deadline - time.time()
        if left is not None and left <= 0:
            return self._cutoff()
        if left is not None:
            timeout = min(timeout, left)
        launch = LAUNCH.get() or Launch()
        extra = dict(launch.env)
        if cpu.ENV in self.env:  # a tier that chose its own class keeps it: nothing lowers it
            extra.pop(cpu_pool.PRIORITY_FILE_ENV, None)
        env = {
            **os.environ,
            **cache.env(),
            **_merlin_path(),
            **cpu.env(cpu_pool.GRADE),
            **self.env,
            **extra,
            "MERLIN_LOOP_WORKSPACE": str(workspace),
            "MERLIN_LOOP_ROUND": str(round_index),
            "MERLIN_LOOP_RUN_DIR": str(run_dir),
        }
        # Grading inherits the caller's environment. A shell or an author turn
        # cannot upgrade a development measurement to a frozen evaluation.
        env.pop("MERLIN_ALLOW_FPGA", None)
        env.pop("MERLIN_FROZEN_EVALUATION", None)
        if self.tier.final and self.env.get("MERLIN_FROZEN_EVALUATION") == "1":
            env["MERLIN_FROZEN_EVALUATION"] = "1"
        if not self.tier.final:
            env.pop("MERLIN_FINAL", None)
            env[LOG_ENV] = str(self.phase_log or run_dir.resolve() / "phase-usage.jsonl")
        try:
            proc = subprocess.Popen(
                [sys.executable if a == "{python}" else a for a in self.tier.argv],
                cwd=self.tier.cwd,
                env=cpu_pool.child_env(env),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
        except OSError as exc:
            return Verdict(False, error=f"tier {self.tier.name} could not start: {exc}")
        launch.started(proc.pid)
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _end(proc)
            if timeout < self.tier.timeout_s:
                return self._cutoff()
            return Verdict(False, error=f"tier {self.tier.name} timed out after {timeout:.0f}s")
        except BaseException:  # interrupted (Ctrl-C, or SIGTERM turned into SystemExit): take the tier down too
            _end(proc)
            raise
        finally:
            _kill_group(proc.pid)  # whatever the tier left running in its group
            launch.finished(proc.pid)
        try:
            verdict = parse_verdict(stdout, advisory=self.tier.advisory)
            # A CLI may signal a valid negative verdict with exit 1.
            if proc.returncode and (proc.returncode != 1 or verdict.passed or "Traceback (most recent call last)" in stderr):
                raise ValueError("grader exited unsuccessfully")
        except ValueError as exc:
            detail = clip(stderr.strip() or stdout.strip(), 2000)
            return Verdict(
                False,
                error=f"tier {self.tier.name} (exit {proc.returncode}): {exc}\n{detail}",
            )
        # An artifact path may be relative to the tier's directory; make it absolute so it can be copied later.
        artifacts = tuple(
            {**a, "path": str(self.tier.cwd / a["path"])} if isinstance(a.get("path"), str) else a
            for a in verdict.artifacts
        )
        return replace(verdict, artifacts=artifacts)


def _kill_group(pgid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)


def _end(proc: subprocess.Popen) -> None:
    """Kill a tier's whole process group and reap it."""
    _kill_group(proc.pid)
    with contextlib.suppress(subprocess.TimeoutExpired, OSError, ValueError):
        proc.communicate(timeout=5)


def _merlin_path() -> dict[str, str]:
    """PYTHONPATH with Merlin's source first and every entry absolute (graders run in their own directory)."""
    import merlin

    src = str(Path(merlin.__file__).resolve().parents[1])
    entries = [str(Path(e).resolve()) for e in os.environ.get("PYTHONPATH", "").split(os.pathsep) if e]
    return {"PYTHONPATH": os.pathsep.join(dict.fromkeys([src, *entries]))}


@dataclass
class Ladder:
    graders: Sequence[CommandGrader]
    # Run every tier even after one fails, so the verdict covers every check (final grading).
    complete: bool = False
    # Advisory tiers: run after the ladder whatever it decided, recorded in Verdict.advisory.
    advisory: Sequence[CommandGrader] = ()
    # Measure tiers: run after the ladder only when it passed, recorded in Verdict.measured.
    measure: Sequence[CommandGrader] = ()
    parallel_measures: int = 1
    parallel_gates: int = 1
    # Only trusted development graders can publish readiness, never candidate code.
    ready_gates: frozenset[str] = frozenset()
    tuning_witness: tuple[str, str] | None = None

    def _witness_score(self, verdict):
        """Use one checked execution for both correctness and local search."""
        from merlin.oot.grading.measurement import genuine_cycles

        if self.complete or len(self.measure) != 1:
            raise ValueError("a provisional worker needs exactly one local objective")
        gate, program = self.tuning_witness
        metrics = verdict.metrics_by_tier.get(gate, {})
        timings = metrics.get("cycles_by_program", {})
        checks = [c for c in verdict.checks if c.name.startswith(gate + "/")]
        profile = metrics.get("profile_by_program", {}).get(program, {})
        valid = (
            len(checks) == 1 and checks[0].name == f"{gate}/{program}" and checks[0].passed
            and metrics.get("fidelity") == "cycle-approx" and metrics.get("engine_build", {}).get("pinned")
            and set(timings) == {program} and genuine_cycles(timings[program])
            and profile.get("timing_complete") is True and profile.get("estimated_cycles") == timings[program]
        )
        if valid:
            local = Verdict(True, (Check(program, True),), summary="Provisional single-case measurement",
                            metrics=dict(metrics, cases_per_million_cycles=1e6 / timings[program], provisional=True))
        else:
            local = Verdict(False, summary="No verified single-case timing for this edit")
        return {self.measure[0].tier.name: local.to_dict()}

    def _publish(self, grader, verdict, run_dir, index):
        name = grader.tier.name
        if name not in self.ready_gates or index < 0:
            return
        launch = LAUNCH.get()
        digest = launch.env.get("MERLIN_SNAPSHOT_DIGEST") if launch else None
        if not digest or not verdict.passed or verdict.error or not verdict.checks or verdict.failing():
            return
        from merlin.agent.codex.transcript import write_json

        folder = run_dir / "rounds" / f"{index:03d}" / "readiness"
        write_json(folder / f"{self.graders.index(grader)}.json",
                   dict(tier=name, digest=digest, checks=len(verdict.checks), completed_at=time.time()))

    def grade(self, workspace: Path, round_index: int, run_dir: Path) -> Verdict:
        """Run tiers in order and stop after the first failed gate or group (unless ``complete``), then the measure
        tiers (only when the ladder passed), then the advisory tiers.

        The combined score is the number of tiers passed plus the partial score of
        each failing tier, so climbing a rung always counts as progress. ``tier`` is
        the last tier of the unbroken run of passes. Each tier's metrics are kept in
        ``metrics_by_tier`` and merged into ``metrics`` (see the module docstring);
        artifacts are concatenated.
        """
        verdict = self._ladder(workspace, round_index, run_dir)
        if verdict.error:
            return verdict
        if verdict.passed and self.measure:
            verdict = replace(verdict, gates_finished_at=time.time())
            measured = (self._witness_score(verdict) if self.tuning_witness
                        else self._measure(workspace, round_index, run_dir))
            verdict = replace(verdict, measured=measured)
            for name, row in measured.items():
                if row.get("error"):
                    return replace(verdict, passed=False, error=f"measurement {name}: {row['error']}")
        advisory = {g.tier.name: _advisory(g, workspace, round_index, run_dir) for g in self.advisory}
        return replace(verdict, advisory=advisory) if advisory else verdict

    def _measure(self, workspace: Path, round_index: int, run_dir: Path) -> dict[str, dict]:
        parallel = self.parallel_measures > 1 and len(self.measure) > 1
        if parallel:
            from merlin.oot.repository.manifest import ManifestError, load

            baselines = {g.env["MERLIN_BASELINE"] for g in self.measure if g.env.get("MERLIN_BASELINE")}
            # The incumbent is shared. A build hook can mutate it so those measurements run in order.
            try:
                parallel = not any(load(Path(tree)).build for tree in baselines)
            except (OSError, ManifestError):
                parallel = False

        results = {}
        if parallel:
            for grader, verdict, elapsed in self._parallel_group(workspace, round_index, run_dir, self.measure,
                                                                  "measure", self.parallel_measures):
                row = replace(verdict, tier=grader.tier.name).to_dict()
                results[grader.tier.name] = dict(row, wall_seconds=elapsed)
        else:
            for grader in self.measure:
                row = _advisory(grader, workspace, round_index, run_dir)
                results[grader.tier.name] = row
                if row.get("error"):
                    break
        return results

    def _isolated(self, grader, workspace, round_index, run_dir, kind, peers):
        from merlin.oot.repository.versions import SNAPSHOT_IGNORE

        if run_dir.resolve().is_relative_to(workspace.resolve()):
            raise ValueError("isolated grading requires a run directory outside the candidate")
        directory = run_dir / kind / f"round-{round_index:03d}" / grader.tier.name
        directory.mkdir(parents=True, exist_ok=True)
        siblings = [str(directory.with_name(other.tier.name)) for other in peers if other is not grader]
        env = dict(grader.env)
        # All isolated tiers of one grade share a queue identity, including across processes.
        env[cpu_pool.CANDIDATE_ENV] = str(directory.parent.resolve())
        env["MERLIN_LOOP_DENY"] = os.pathsep.join(filter(None, [env.get("MERLIN_LOOP_DENY"), *siblings]))
        # Isolated build directories disappear after selection. Keep the small
        # counters beside the worker's other records for the lifetime of the run.
        log = run_dir.resolve() / "telemetry" / directory.relative_to(run_dir) / "phase-usage.jsonl"
        if not grader.tier.final:
            with contextlib.suppress(OSError):
                log.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory, prefix="tree-") as tmp:
            candidate = shutil.copytree(workspace, Path(tmp) / "candidate", ignore=SNAPSHOT_IGNORE, symlinks=True)
            isolated = replace(grader, env=env, phase_log=log)
            return isolated.grade(candidate, round_index, directory)

    def _gate_results(self, workspace, round_index, run_dir):
        """Only explicitly grouped peers can overlap. Consume results in declaration order."""
        for group, peers in groupby(self.graders, key=lambda g: g.tier.gate_group):
            gates = list(peers)
            if not group or len(gates) == 1 or self.parallel_gates == 1:
                for grader in gates:
                    verdict = grader.grade(workspace, round_index, run_dir)
                    self._publish(grader, verdict, run_dir, round_index)
                    yield grader, verdict, not group or grader is gates[-1]
                continue

            for grader, verdict, _ in self._parallel_group(workspace, round_index, run_dir, gates,
                                                            "gates", self.parallel_gates):
                yield grader, verdict, grader is gates[-1]

    def _parallel_group(self, workspace, round_index, run_dir, peers, kind, width):
        """Collect all compiler failures in order, but stop peers on a broken grader."""
        parent = LAUNCH.get() or Launch()
        live: set[int] = set()
        lock = threading.Lock()
        aborted = threading.Event()

        def started(pid):
            parent.started(pid)
            with lock:
                if aborted.is_set():
                    _kill_group(pid)
                else:
                    live.add(pid)

        def finished(pid):
            with lock:
                live.discard(pid)
            parent.finished(pid)

        def execute(grader):
            token = LAUNCH.set(replace(parent, started=started, finished=finished))
            start = time.monotonic()
            try:
                if aborted.is_set():
                    return None
                verdict = self._isolated(grader, workspace, round_index, run_dir, kind, peers)
            except Exception as exc:
                verdict = Verdict(False, error=f"tier {grader.tier.name}: {type(exc).__name__}: {exc}")
            finally:
                LAUNCH.reset(token)
            return grader, verdict, round(time.monotonic() - start, 3)

        with ThreadPoolExecutor(max_workers=min(width, len(peers))) as pool:
            # Start the checks that unblock authors first. Report the combined grade in declaration order.
            order = list(range(len(peers)))
            if kind == "gates":
                order.sort(key=lambda i: peers[i].tier.name not in self.ready_gates)
            tasks = {i: pool.submit(contextvars.copy_context().run, execute, peers[i]) for i in order}
            futures = [tasks[i] for i in range(len(peers))]
            for future in as_completed(futures):
                result = future.result()
                if result[1].error:
                    aborted.set()
                    for peer in futures:
                        peer.cancel()
                    with lock:
                        for pid in live:
                            _kill_group(pid)
                    yield result
                    return
                if kind == "gates":
                    self._publish(result[0], result[1], run_dir, round_index)
            for future in futures:
                yield future.result()

    def _ladder(self, workspace: Path, round_index: int, run_dir: Path) -> Verdict:
        checks: list[Check] = []
        reached: str | None = None
        summaries: list[str] = []
        metrics: dict[str, Any] = {}
        by_tier: dict[str, dict[str, Any]] = {}
        measured: set[str] = set()  # keys of ``metrics`` that a cycle-reporting tier put there
        artifacts: list[dict[str, Any]] = []
        score, passed = 0.0, True

        def verdict(error: str | None = None) -> Verdict:
            summary = "\n".join(summaries)
            return Verdict(
                passed and not error, tuple(checks), score, reached, summary, error, metrics, tuple(artifacts),
                by_tier,
            )  # fmt: skip

        for grader, v, group_end in self._gate_results(workspace, round_index, run_dir):
            name = grader.tier.name
            checks += [Check(f"{name}/{c.name}", c.passed, c.detail) for c in v.checks]
            if v.summary:
                summaries.append(f"{name}: {v.summary}")
            if v.metrics:
                by_tier[name] = dict(v.metrics)
                if "cycles" in v.metrics:  # a new measurement replaces the last one whole
                    for key in measured:
                        metrics.pop(key, None)
                    measured = set(v.metrics)
                else:
                    measured -= set(v.metrics)
                metrics.update(v.metrics)
            artifacts += v.artifacts
            if v.error:
                return verdict(v.error)
            if not v.passed:
                if not v.failing():
                    checks.append(Check(f"{name}/passed", False, v.summary))
                score += v.score or 0.0
                passed = False
            else:
                score += 1.0
                if passed:
                    reached = name
            if not self.complete and not passed and group_end:
                return verdict()
        return verdict()


def _advisory(grader: CommandGrader, workspace: Path, round_index: int, run_dir: Path) -> dict[str, Any]:
    """One advisory (or measure) tier's verdict as a dict; whatever goes wrong is recorded as its error."""
    try:
        v = grader.grade(workspace, round_index, run_dir)
    except Exception as exc:  # an advisory tier must never break the round
        v = Verdict(False, error=f"tier {grader.tier.name}: {type(exc).__name__}: {exc}")
    return replace(v, tier=grader.tier.name).to_dict()


def ladder_from_tiers(tiers: Sequence[GradeTier], *, complete: bool = False, parallel_measures: int = 1,
                      parallel_gates: int = 1) -> Ladder:
    """A ladder of the gating tiers, with the measure and advisory ones run after it."""
    gating = [CommandGrader(t) for t in tiers if not t.advisory and not t.measure]
    advisory = [CommandGrader(t) for t in tiers if t.advisory]
    return Ladder(gating, complete, advisory, [CommandGrader(t) for t in tiers if t.measure], parallel_measures, parallel_gates)


@dataclass(frozen=True)
class Grade:
    """Grade what the turn left behind (the snapshot, or the workspace itself), and time it.

    When the run grades in the background, submit the snapshot instead and leave ``ctx.verdict``
    unset: the round is recorded with its grade pending.
    """

    name: str = "grade"

    def run(self, ctx: RoundContext) -> None:
        target = ctx.graded_path or ctx.config.workspace
        if refusal := check_kernel_fixtures(target, ctx.state.kernels_sha256):
            ctx.verdict = refusal
            return
        grades = ctx.grades
        if grades is not None and grades.background:
            grades.submit(ctx.index, target, ctx.digest, ctx.state)
            return
        started = time.monotonic()
        if grades is None:
            ctx.verdict = ctx.grader.grade(target, ctx.index, ctx.run_dir)
        else:
            ctx.verdict = grades.now(ctx.grader, target, ctx.index)
        ctx.grade_s = round(time.monotonic() - started, 3)
        ctx.state.grade_wait_s += ctx.grade_s


def check_kernel_fixtures(repository: Path, prepared_digest: str | None) -> Verdict | None:
    if prepared_digest is None:
        return None
    from merlin.oot.repository.prepared_kernels import fingerprint

    try:
        if fingerprint(repository) != prepared_digest:
            raise ValueError("kernels/ was changed after preparation")
    except (OSError, ValueError) as exc:
        return Verdict(False, checks=(Check("lifted-kernel-fixtures", False, str(exc)),))
    return None
