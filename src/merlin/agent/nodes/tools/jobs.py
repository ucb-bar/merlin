"""Background jobs: the broker runs a slow action while the agent keeps working, then hands back its result.

An action marked ``background`` (``oot_run``) takes ``wait``: ``false`` submits it and returns a job
id at once. The job runs on a copy of the repository taken at submission (the round snapshot's
rules, :mod:`merlin.agent.nodes.steps.snapshot`), so edits the agent makes meanwhile do not leak
into it. ``<tool>_status`` reports a job's state (``queued`` with its place in the queue,
``running``, ``done``) and ``<tool>_result`` returns its output once done, waiting up to a bound.

At most ``limit`` jobs of a session run at once (``codex.jobs``, default 2); later ones queue in
order and start as others finish, so a submission is never refused. Each job is one child process
(``python -m merlin.agent.nodes.tools.jobs TOOL ARGV...``, the action exactly as the broker would
run it in-process) in its own process group, at the session's CPU class (``$MERLIN_CPU_PRIORITY``,
``CHECK`` for the broker), so its grading takes slots of the shared allowance behind graders.

Everything a session writes lives under one scratch directory (``merlin-agent-<pid>-*`` in the
temporary directory, also ``$MERLIN_AGENT_SCRATCH`` for in-process runs): a job's snapshot goes
when the job finishes; its outputs, which the result points at, stay until the session ends. At
session end (:meth:`Jobs.close`) running jobs are killed with their whole process group and the
directory is removed. A job outlives a killed broker by at most a moment (the kernel sends it
SIGTERM when its launcher dies, and it kills its group), and the next session removes the
scratch directories of sessions whose process is gone.

A session may also note the process groups it starts in its scratch directory
(:func:`record_group`, ``<scratch>/groups/<pgid>``; the architect's grader tiers do). Before the
sweep removes a dead session's directory it kills those groups, if their processes' environment
still names that directory (so a reused process id is never mistaken for one of them).
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from merlin.agent.nodes import cpu
from merlin.common import cache, cpu_pool

SCRATCH_ENV = "MERLIN_AGENT_SCRATCH"
DEFAULT_LIMIT = 2
JOB_TIMEOUT_S = 3600.0
MAX_WAIT_S = 300  # below the broker's MCP call timeout (600 s)
_PREFIX = "merlin-agent-"


def session_scratch() -> Path:
    """A fresh scratch directory for this process, after removing those of sessions that are gone."""
    sweep()
    return Path(tempfile.mkdtemp(prefix=f"{_PREFIX}{os.getpid()}-"))


def sweep(where: Path | None = None) -> list[Path]:
    """Remove the scratch directories whose owning process no longer exists, after killing what they recorded."""
    removed = []
    for path in Path(where or tempfile.gettempdir()).glob(f"{_PREFIX}*-*"):
        owner, dash, _ = path.name.removeprefix(_PREFIX).partition("-")
        if not dash or not owner.isdecimal() or not path.is_dir() or _alive(int(owner)):
            continue
        kill_groups(path)
        shutil.rmtree(path, ignore_errors=True)
        removed.append(path)
    return removed


def record_group(scratch: Path, pgid: int) -> None:
    """Note a process group this session started, so a sweep can kill it should the session die first."""
    groups = scratch / "groups"
    groups.mkdir(parents=True, exist_ok=True)
    (groups / str(pgid)).touch()


def forget_group(scratch: Path, pgid: int) -> None:
    (scratch / "groups" / str(pgid)).unlink(missing_ok=True)


def kill_groups(scratch: Path) -> list[int]:
    """Kill the recorded process groups of ``scratch`` that still have a process whose environment names it."""
    groups = scratch / "groups"
    recorded = {int(p.name) for p in groups.glob("*") if p.name.isdigit()} if groups.is_dir() else set()
    if not recorded:
        return []
    marker, killed = str(scratch).encode(), []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            stat = (proc / "stat").read_text()
            pgrp = int(stat.rsplit(")", 1)[1].split()[2])  # after "pid (comm) state ppid"
            if pgrp not in recorded or pgrp in killed or marker not in (proc / "environ").read_bytes():
                continue
        except (OSError, ValueError, IndexError):  # gone meanwhile, or not ours to read
            continue
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgrp, signal.SIGKILL)
            killed.append(pgrp)
    return killed


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass
class Job:
    id: str
    tool: str
    what: str
    dir: Path
    argv: list[str]
    submitted: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    exit_code: int | None = None
    output: str = ""
    speculative: bool = False
    collected: bool = False
    proc: subprocess.Popen | None = None
    admission: contextlib.ExitStack = field(default_factory=contextlib.ExitStack, repr=False)

    @property
    def state(self) -> str:
        return "done" if self.finished is not None else "running" if self.started is not None else "queued"


class Jobs:
    """One session's background jobs: at most ``limit`` running, interactive work goes first."""

    def __init__(self, root: Path, limit: int = DEFAULT_LIMIT, *, priority: int = cpu_pool.CHECK,
                 timeout_s: float = JOB_TIMEOUT_S, command: Callable[[str, list[str]], list[str]] | None = None):  # fmt: skip
        self.root, self.limit, self.priority, self.timeout_s = root, max(1, limit), priority, timeout_s
        self.command = command or (lambda tool, argv: [
            sys.executable, "-c", "from merlin.agent.nodes.tools.jobs import main; raise SystemExit(main())",
            tool, *argv,
        ])
        self.jobs: dict[str, Job] = {}
        self.queue: list[str] = []
        self.checkpoints: dict[tuple, str] = {}
        self._ids = itertools.count(1)
        self._cond = threading.Condition()
        self._closed = False
        # One thread launches and reaps every job: the kernel's parent-death signal follows the launching thread.
        self._thread = threading.Thread(target=self._schedule, name="merlin-jobs", daemon=True)
        self._thread.start()

    # ---- the agent's calls ----------------------------------------------------------------

    def submit(self, tool: str, repo: Path, argv_for: Callable[[Path], list[str]], what: str = "", *,
               speculative: bool = False) -> Job:
        """Snapshot ``repo`` and queue ``argv_for(snapshot)``; returns the job at once."""
        from merlin.agent.nodes.steps.snapshot import IGNORE

        with self._cond:
            if self._closed:
                raise RuntimeError("the session is ending; no new jobs")
            job_id = f"{tool}-{next(self._ids)}"
        job_dir = self.root / job_id
        job_dir.mkdir(parents=True)
        snapshot = cache.copy_tree(repo, job_dir / "repo", ignore=IGNORE)
        job = Job(job_id, tool, what, job_dir, argv_for(snapshot), speculative=speculative)
        with self._cond:
            self.jobs[job_id] = job
            if speculative:
                self.queue.append(job_id)
            else:
                pos = next((i for i, k in enumerate(self.queue) if self.jobs[k].speculative), len(self.queue))
                self.queue.insert(pos, job_id)
            self._cond.notify_all()
        return job

    def available_exploration(self) -> int:
        """Budget for an interactive replay and its followers. Never grow a backlog."""
        with self._cond:
            return 0 if self.queue else self._spare_capacity()

    def request_existing(self, job_id: str) -> bool:
        """Raise the priority of a queued witness, or reuse its uncollected result."""
        with self._cond:
            job = self._get(job_id)
            if job.collected or (job.finished is not None and job.exit_code):
                return False
            if job.state == "queued" and job.speculative:
                self.queue.remove(job_id)
                pos = next((i for i, k in enumerate(self.queue) if self.jobs[k].speculative), len(self.queue))
                self.queue.insert(pos, job_id)
                job.speculative = False
                self._cond.notify_all()
            return True

    def status(self, job_id: str | None = None) -> dict[str, Any]:
        """One job's state (with its queue position), or every job's, with the session's and machine's load."""
        with self._cond:
            if job_id is not None:
                return self._describe(self._get(job_id))
            return {"jobs": [self._describe(j) for j in self.jobs.values()], **self._load()}

    def collect(self, job_id: str, wait_s: float) -> tuple[dict, str | None]:
        """Wait for one job and return structured status and its unformatted output."""
        deadline = time.monotonic() + max(0.0, min(float(wait_s), MAX_WAIT_S))
        with self._cond:
            job = self._get(job_id)
            while job.finished is None and not self._closed and time.monotonic() < deadline:
                self._cond.wait(min(1.0, max(0.01, deadline - time.monotonic())))
            if job.finished is None:
                return self._describe(job), None
            job.collected = True
            status = self._describe(job)
            status["seconds"] = job.finished - (job.started or job.finished)
            return status, job.output

    def result(self, job_id: str, wait_s: float = 60.0) -> tuple[str, bool]:
        status, output = self.collect(job_id, wait_s)
        if output is None:
            status["note"] = "not done yet; keep working and call again (or wait longer with wait_s)"
            return json.dumps(status, indent=1), False
        head = (f"job {job_id}: done in {status['seconds']:.0f} s, exit {status['exit_code']}; it ran on the repository as it was "
                f"when submitted ({status['what']})")
        return f"{head}\n{output}".strip(), status["exit_code"] != 0

    def close(self) -> None:
        """Kill every running job with its process group, drop the queue and remove the session's scratch."""
        with self._cond:
            self._closed = True
            self.queue.clear()
            running = [j for j in self.jobs.values() if j.proc is not None and j.finished is None]
            self._cond.notify_all()
        for job in running:
            _kill(job.proc)
        self._thread.join(timeout=5)
        for job in running:
            job.admission.close()
        shutil.rmtree(self.root, ignore_errors=True)

    # ---- bookkeeping ----------------------------------------------------------------------

    def _get(self, job_id: str) -> Job:
        if job_id not in self.jobs:
            known = ", ".join(self.jobs) or "none"
            raise KeyError(f"no job {job_id!r} in this session (jobs: {known}); jobs end with the session")
        return self.jobs[job_id]

    def _describe(self, job: Job) -> dict[str, Any]:
        now = time.time()
        out: dict[str, Any] = {"job": job.id, "state": job.state, "what": job.what or job.tool}
        if job.state == "queued":
            position = self.queue.index(job.id) + 1 if job.id in self.queue else None
            out |= {"position": position, "running": self._running(), "limit": self.limit,
                    "waited_s": round(now - job.submitted)}  # fmt: skip
        elif job.state == "running":
            out["running_s"] = round(now - job.started)
        else:
            out |= {"exit_code": job.exit_code, "collected": job.collected}
            if not job.collected:
                out["note"] = f"done: call {job.tool}_result to read it"
        return out

    def _running(self) -> int:
        return sum(j.state == "running" for j in self.jobs.values())

    def _load(self) -> dict[str, Any]:
        out = {"running": self._running(), "queued": len(self.queue), "limit": self.limit}
        with contextlib.suppress(Exception):  # the machine-wide view is a courtesy, never a failure
            pool = cpu_pool.status()
            out["machine"] = {"cpus": pool["capacity"], "busy": pool["held_cpus"], "waiting": pool["queued"]}
        return out

    # ---- the launcher thread --------------------------------------------------------------

    def _schedule(self) -> None:
        while True:
            with self._cond:
                if self._closed:
                    return
                spare = None
                while self.queue and self._running() < self.limit:
                    job = self.jobs[self.queue[0]]
                    if job.speculative:
                        if spare is None:
                            spare = self._spare_capacity()
                        if spare <= 0:
                            break
                        # Brokers can all see idle CPUs before any child has
                        # started. Bound speculative processes across brokers,
                        # independent of the CPU leases taken by their children.
                        try:
                            job.admission.enter_context(cpu_pool.limit(
                                "development-workers", cpu_pool.capacity(), priority=cpu_pool.CHECK, timeout=0
                            ))
                        except TimeoutError:
                            break
                        spare -= 1
                    self._start(self.jobs[self.queue.pop(0)])
                live = [j for j in self.jobs.values() if j.state == "running"]
            for job in live:
                self._reap(job)
            with self._cond:
                if self.queue and any(job.finished is not None for job in live):
                    continue
                if not self._closed:
                    self._cond.wait(0.2)

    def _spare_capacity(self) -> int:
        """Bound new starts by both local lanes and unleased CPUs, without counting live jobs twice."""
        active = self._running()
        local = max(1, self.limit - 1) - active
        if local <= 0:
            return 0
        try:
            pool = cpu_pool.status()
        except OSError:
            return int(active == 0)
        if pool["queued"]:
            return 0
        return min(local, max(0, pool["capacity"] - pool["held_cpus"]))

    def _start(self, job: Job) -> None:
        env = {**os.environ, SCRATCH_ENV: str(job.dir), **cpu.env(cpu_pool.CHECK if job.speculative else self.priority)}
        log = (job.dir / "output.txt").open("w")
        try:
            job.proc = subprocess.Popen(self.command(job.tool, job.argv), stdout=log, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, env=cpu_pool.child_env(env), cwd=job.dir,
                                        start_new_session=True)  # fmt: skip
        except OSError as exc:
            job.admission.close()
            job.started = job.finished = time.time()
            job.exit_code, job.output = 1, f"error: could not start the job: {exc}"
            return
        finally:
            log.close()
        job.started = time.time()

    def _reap(self, job: Job) -> None:
        code = job.proc.poll()
        late = code is None and time.time() - job.started > self.timeout_s
        if late:
            _kill(job.proc)
            code = job.proc.wait()
        if code is None:
            return
        job.admission.close()
        output = (job.dir / "output.txt").read_text(errors="replace").strip()
        if late:
            output += f"\nerror: the job was killed after {self.timeout_s:.0f} s"
        shutil.rmtree(job.dir / "repo", ignore_errors=True)  # the snapshot: outputs it pointed at stay
        with self._cond:
            job.output, job.exit_code, job.finished = output, code, time.time()
            self._cond.notify_all()


def _kill(proc: subprocess.Popen) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5)


def _die_with_launcher() -> None:
    """Ask the kernel for SIGTERM when the launching thread dies, and answer it by killing this process group."""
    signal.signal(signal.SIGTERM, lambda *_: os.killpg(0, signal.SIGKILL))
    with contextlib.suppress(Exception):  # Linux only; elsewhere a killed broker leaves the job to finish
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def main(argv: list[str] | None = None) -> int:
    """Run one job: ``TOOL ARGV...``, the action as the broker runs it, its output on stdout."""
    from merlin.agent.nodes.tools import TOOLS
    from merlin.agent.nodes.tools.broker import _run

    _die_with_launcher()
    tool, *rest = sys.argv[1:] if argv is None else argv
    code, output = _run(TOOLS[tool], rest)
    print(output)
    return code


if __name__ == "__main__":
    sys.exit(main())
