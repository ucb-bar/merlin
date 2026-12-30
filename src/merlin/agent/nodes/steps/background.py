"""Background grading: grade a round's snapshot while the author's next round runs.

``grader.background`` turns it on (off by default; see :class:`merlin.agent.config.GradeSchedule`).

- The ``Grade`` step submits the snapshot (:meth:`Grades.submit`) and the round goes on with its
  grade pending. The next brief shows every grade finished by then (:func:`collect`), and the
  others as pending.
- At most ``lanes`` grades run at once, each on its own thread. Queued grades start newest
  snapshot first, except that a grade the run is waiting for goes before any other.
- A newer snapshot supersedes older ones without cancelling them: every older grade still queued
  or running drops to ``CHECK`` in the shared CPU allowance. Its tiers find the class in the file
  ``$MERLIN_CPU_PRIORITY_FILE`` names, read at every request (:func:`merlin.common.cpu_pool.priority`),
  so their next compiles and simulations wait behind the newest snapshot's; slots already held are
  kept. The newest grade runs at ``GRADE``, and so does any grade the run is waiting for.
- Only a strictly redundant grade is skipped: a snapshot with the same digest as one already
  graded, or being graded, shares that grade (``RoundRecord.same_as``). A grader error is never
  shared; that snapshot is graded again.
- The architect decides rounds in order and waits for exactly the grades a decision needs
  (:meth:`Grades.result` with ``wait``), so the decisions are those of blocking mode.

Blocking mode uses the same session (:meth:`Grades.now`). In both modes each tier's process group
is recorded in the session's scratch directory (``merlin-agent-<pid>-*`` in the temporary directory,
like the broker's jobs, :mod:`merlin.agent.nodes.tools.jobs`). :meth:`Grades.close` kills every
running tier group and removes the directory: on a normal end, on an exception, and on SIGTERM
(which the architect turns into an exception). After a SIGKILL, the next session's sweep kills the
recorded groups and removes the directory.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from merlin.agent.codex.transcript import write_json
from merlin.agent.nodes import cpu
from merlin.agent.nodes.steps.grade import LAUNCH, Launch, Verdict
from merlin.agent.nodes.tools import jobs
from merlin.common import cpu_pool

if TYPE_CHECKING:
    from merlin.agent.state import RoundRecord, RunState

#: The tiers' environment variable that names the session (the sweep's proof that a process is ours).
SESSION_ENV = "MERLIN_GRADE_SESSION"
DEFAULT_LANES = 2


@dataclass(frozen=True)
class Result:
    """A finished grade: its verdict, how long it ran, and how long it waited for a lane."""

    verdict: Verdict
    grade_s: float | None
    queued_s: float | None = None
    # The round whose grade this is, when the snapshot was identical to that round's.
    same_as: int | None = None
    finished_at: float | None = None


@dataclass
class _Grade:
    index: int
    snapshot: Path
    digest: str | None
    submitted: float
    priority_file: Path
    level: int = cpu_pool.GRADE
    started: float | None = None
    result: Result | None = None
    waited: bool = False
    groups: set[int] = field(default_factory=set)


class Grades:
    """One run's grading session: blocking grades (:meth:`now`) or background ones (:meth:`submit`)."""

    def __init__(self, grader: Any, run_dir: Path, *, background: bool = False, lanes: int = DEFAULT_LANES,
                 demoted: int = cpu_pool.CHECK, scratch: Path | None = None):  # fmt: skip
        self.grader, self.run_dir, self.background = grader, run_dir, background
        self.lanes, self.demoted = max(1, lanes), demoted
        self.scratch = scratch or jobs.session_scratch()
        self._grades: dict[int, _Grade] = {}
        # round -> (the round whose grade it shares, its own snapshot and digest, to grade should that one fail)
        self._aliases: dict[int, tuple[int, Path, str | None]] = {}
        self._known: dict[int, Verdict] = {}  # rounds graded before this session (a resumed run), for twins
        self._threads: list[threading.Thread] = []
        self._cond = threading.Condition()
        self._closed = False

    def __enter__(self) -> Grades:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- blocking --------------------------------------------------------------------------

    def now(self, grader: Any, workspace: Path, index: int) -> Verdict:
        """Grade at once on this thread (blocking mode, the seed, the final tiers), tiers recorded for cleanup."""
        groups: set[int] = set()
        token = LAUNCH.set(self._launch(groups))
        try:
            return grader.grade(workspace, index, self.run_dir)
        finally:
            LAUNCH.reset(token)

    # ---- background ------------------------------------------------------------------------

    def submit(self, index: int, snapshot: Path, digest: str | None = None, state: RunState | None = None) -> None:
        """Queue the grade of round ``index``'s snapshot; older grades drop to the demoted class."""
        with self._cond:
            if self._closed:
                raise RuntimeError("the grading session has ended")
            twin = self._twin(index, digest, state)
            if twin is not None:
                self._aliases[index] = (twin, snapshot, digest)
                return
            self._queue(index, snapshot, digest)

    def result(self, index: int, *, wait: bool = False) -> Result | None:
        """Round ``index``'s result; None while it is not done, unless ``wait`` (which also promotes it)."""
        with self._cond:
            while True:
                if index in self._aliases:
                    source, snapshot, digest = self._aliases[index]
                    if source in self._known:
                        return Result(self._known[source], None, None, source)
                    shared = self._grades[source].result
                    if shared is not None and shared.verdict.error:  # never share a grader error: grade it anew
                        del self._aliases[index]
                        self._queue(index, snapshot, digest)
                        continue
                else:
                    source = index
                grade = self._grades.get(source)
                if grade is None:
                    raise KeyError(f"round {index} was never submitted for grading")
                if grade.result is None and wait and not self._closed:
                    grade.waited = True
                    self._reprioritise()
                    self._dispatch()
                    while grade.result is None and not self._closed:
                        self._cond.wait(1.0)
                    if index in self._aliases:  # the shared grade may have failed: look again
                        continue
                if grade.result is None:
                    if wait:
                        raise RuntimeError(f"the grading session ended before round {index} was graded")
                    return None
                return replace(grade.result, same_as=source) if source != index else grade.result

    def priority(self, index: int) -> str | None:
        """The CPU class round ``index``'s grade currently takes (None once done or never queued)."""
        with self._cond:
            grade = self._grades.get(index)
            return cpu.name(grade.level) if grade is not None and grade.result is None else None

    def close(self) -> None:
        """Kill every running tier with its process group, wait for the lanes, remove the scratch directory."""
        with self._cond:
            self._closed = True
            groups = [pgid for g in self._grades.values() for pgid in g.groups]
            threads = list(self._threads)
            self._cond.notify_all()
        for pgid in groups:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pgid, signal.SIGKILL)
        for thread in threads:
            thread.join(timeout=10)
        jobs.kill_groups(self.scratch)  # anything a tier group left behind that still names this session
        shutil.rmtree(self.scratch, ignore_errors=True)

    # ---- inside -----------------------------------------------------------------------------

    def _queue(self, index: int, snapshot: Path, digest: str | None) -> None:
        directory = self.scratch / f"grade-{index:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        grade = _Grade(index, snapshot, digest, time.monotonic(), directory / "priority")
        self._grades[index] = grade
        _write_level(grade.priority_file, grade.level)
        self._reprioritise()
        self._dispatch()

    def _twin(self, index: int, digest: str | None, state: RunState | None) -> int | None:
        """The round with the same snapshot whose grade this one can share: graded, or being graded."""
        if digest is None:
            return None
        for g in sorted(self._grades.values(), key=lambda g: g.index):
            if g.digest == digest and g.index != index and not (g.result and g.result.verdict.error):
                return g.index
        for record in state.rounds if state else ():
            if record.index == index or record.digest != digest or record.pending or record.same_as is not None:
                continue
            verdict = record.verdict_obj
            if not verdict.error:
                self._known[record.index] = verdict
                return record.index
        return None

    def _reprioritise(self) -> None:
        """The newest unfinished grade, and any grade being waited for, at GRADE; the rest demoted."""
        unfinished = [g for g in self._grades.values() if g.result is None]
        if not unfinished:
            return
        newest = max(g.index for g in unfinished)
        for g in unfinished:
            level = cpu_pool.GRADE if g.index == newest or g.waited else max(g.level, self.demoted)
            if level != g.level:
                g.level = level
                _write_level(g.priority_file, level)

    def _dispatch(self) -> None:
        while not self._closed and sum(g.started is not None and g.result is None for g in self._grades.values()) \
                < self.lanes:  # fmt: skip
            queued = [g for g in self._grades.values() if g.started is None]
            if not queued:
                return
            grade = max(queued, key=lambda g: (g.waited, g.index))
            grade.started = time.monotonic()
            thread = threading.Thread(target=self._lane, args=(grade,), name=f"merlin-grade-{grade.index}",
                                      daemon=True)  # fmt: skip
            self._threads.append(thread)
            thread.start()

    def _lane(self, grade: _Grade) -> None:
        env = {cpu_pool.PRIORITY_FILE_ENV: str(grade.priority_file)}
        marker = self.run_dir / "rounds" / f"{grade.index:03d}" / "progress" / "pending"
        if grade.digest:
            env["MERLIN_SNAPSHOT_DIGEST"] = grade.digest
            env["MERLIN_ROUND_DIR"] = str(self.run_dir / "rounds" / f"{grade.index:03d}")
        token = LAUNCH.set(self._launch(grade.groups, env))
        started = time.monotonic()
        try:
            if grade.digest and any(g.env.get("MERLIN_PROGRESS_TIER") for g in getattr(self.grader, "graders", ())):
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(grade.digest)
            verdict = self.grader.grade(grade.snapshot, grade.index, self.run_dir)
        except Exception as exc:  # a grader that raises is a grader error, never a lost round
            verdict = Verdict(False, error=f"grading round {grade.index} raised {type(exc).__name__}: {exc}")
        finally:
            LAUNCH.reset(token)
            with contextlib.suppress(OSError):
                marker.unlink(missing_ok=True)
        done = time.monotonic()
        finished_at = time.time()
        with self._cond:
            grade.result = Result(
                verdict, round(done - started, 3), round(started - grade.submitted, 3), finished_at=finished_at
            )
            self._dispatch()
            self._cond.notify_all()

    def _launch(self, groups: set[int], env: dict[str, str] | None = None) -> Launch:
        scratch = self.scratch

        def started(pgid: int) -> None:
            with self._cond:
                groups.add(pgid)
            jobs.record_group(scratch, pgid)

        def finished(pgid: int) -> None:
            with self._cond:
                groups.discard(pgid)
            jobs.forget_group(scratch, pgid)

        return Launch({SESSION_ENV: str(scratch), **(env or {})}, started, finished)


def _write_level(path: Path, level: int) -> None:
    staging = path.with_name(f".{path.name}.new")
    staging.write_text(cpu.name(level) + "\n")
    staging.replace(path)


# ---- the run state -------------------------------------------------------------------------------


def fill(record: RoundRecord, result: Result, round_dir: Path) -> None:
    """Put a finished grade into its round's record and write the round's ``verdict.json``."""
    record.verdict = result.verdict.to_dict()
    record.grade_s = result.grade_s
    # A reused verdict belongs to its original snapshot. Do not charge
    # the later round for time since that original evaluation.
    record.grader_finished_at = result.finished_at if result.same_as is None else None
    record.graded_at = time.time()
    record.queued_s = result.queued_s
    record.same_as = result.same_as
    record.pending = False
    write_json(round_dir / "verdict.json", record.verdict)
    diagnostics = round_dir / "diagnostics"
    if record.digest and diagnostics.is_dir() and not result.verdict.error:
        (diagnostics / "completed").write_text(record.digest)


def collect(state: RunState, grades: Grades | None, run_dir: Path) -> list[int]:
    """Fill in every pending round whose grade has finished, without waiting; returns those rounds."""
    filled = []
    if grades is None:
        return filled
    for record in state.rounds:
        if record.pending:
            result = grades.result(record.index)
            if result is not None:
                fill(record, result, run_dir / "rounds" / f"{record.index:03d}")
                filled.append(record.index)
    return filled
