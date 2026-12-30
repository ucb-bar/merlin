"""Studies: many runs of one task that differ only in what the agent is granted.

A study file names one run config and a list of *arms* (a level plus an ablation),
each repeated ``repeats`` times::

    {"name": "raw-matmul",
     "run": "run.json",
     "repeats": 2,
     "arms": [{"level": 1}, {"level": 2}, {"level": 2, "without": ["design"]}, {"level": 3}, {"level": 4}]}

Every arm uses the same task, grader, budget, model and effort, so the grant is
the only thing that varies; the architect records it as the grant id. An arm may
also set ``"feedback"`` (treatments) and ``"feedback_level"`` (how much the brief
tells the author, default ``checks`` whatever the run config says); both are part
of the grant id (``EL3@performance~unused-tools``). A study with an inline
``run`` may define named overlays under ``runs`` and select one with an arm's
``run`` field. Each run
goes to ``<out>/<grant id>/rep-<k>``, where ``<out>`` is one run of the study's experiment,
``out/experiments/<design>/<name>/runs/<id>`` (:func:`default_study_dir`). Running a study again skips finished runs
and resumes interrupted ones, so a study can be stopped and restarted at will.

``"parallel": N`` (or ``--parallel N``) runs up to N runs at once, each in its own process
(spawned, so no run shares another's working directory, environment, logging or CPU-pool state),
with its console going to ``<run dir>/console.txt`` while the study prints one line per start and
finish. A run that fails is reported and the others carry on; it resumes on the next start. Runs
start in plan order. Set ``"balance_arms": true`` to start one repeat across every arm before the next.
Results are aggregated in plan order, so the results, and what a restart
resumes, do not depend on N. The heavy work inside each run (grading) takes slots of the shared
CPU allowance (:mod:`merlin.common.cpu_pool`), so N mainly bounds how many agent sessions run.
The default, 1, runs one after another in this process, with the console on the terminal.

A run config with ``"stages"`` (:mod:`merlin.agent.stages`) is studied on its first stage by default: each arm
grades rounds with that stage's tiers and budget, and the config's final tiers grade it once at the
end. Set ``"full_stages": true`` to compare complete pipelines.

``"eval_seed": N`` grades every arm's final tiers on the same programs, and
``"price"`` (see :mod:`merlin.agent.prices`) turns tokens into cost. The finished
runs are reported per grant id in ``results.json`` and ``results.md`` (pass rates
with Wilson intervals, medians and quartiles, never p-values), one row per round
in ``results.csv``, and checks passed per round in ``progress.svg`` for single-stage studies.

Cycles that verdicts report are summarised per grade (final or last round), tier,
fidelity and engine, never pooled across them, and the report warns when a tier's
fidelity or engine build (``metrics.engine_build``) differs between runs, and when
arms differ in feedback level as well as in tools.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import logging
import multiprocessing
import multiprocessing.connection
import os
import socket
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from merlin.agent.architect import Architect, RunError, resolve_grant, tool_input_problems
from merlin.agent.codex.events import Usage
from merlin.agent.config import (
    DEFAULT_FEEDBACK_LEVEL, SETTINGS_SUFFIXES, ConfigError, Experiment, RunConfig, Seed, load_config, read_settings,
    run_variants,
)
from merlin.agent.nodes.steps.decide import StopReason
from merlin.agent.nodes.steps.grade import Verdict
from merlin.agent.nodes.tools import TOOLS, unavailable
from merlin.agent.prices import Price, cost
from merlin.agent.state import STATE_FILE, RunState
from merlin.agent.stats import quartiles, wilson
from merlin.common import disk, paths
from merlin.common import experiment as experiment_record

log = logging.getLogger("merlin.agent")
# A parallel run's stdout, stderr and log, inside its own run directory; a .txt, so the run's own
# end-of-run compression (disk.finish_run) leaves it alone while it is still being written.
CONSOLE = "console.txt"
# Problems that make a study weak rather than invalid: it still runs.
ADVISORY = ("is not pinned", "no eval_seed", "runs per configuration")
# Settings every run of a study should share; the report flags any that differ.
CONSTANT = ("model", "effort", "codex_cli", "eval_seed")


@dataclass(frozen=True)
class RunSource:
    path: Path
    variant: str | None = None

    @property
    def name(self) -> str:
        return self.path.name if self.variant is None else f"{self.path.name}#{self.variant}"


@dataclass(frozen=True)
class Study:
    name: str
    path: Path
    run_config: Path
    out: Path
    repeats: int
    arms: tuple[Experiment, ...]
    eval_seed: int | None = None
    price: Price | None = None
    # Runs at once (``"parallel"``, ``--parallel``); 1 runs them one after another in this process.
    parallel: int = 1
    full_stages: bool = False
    defer_final: bool = False
    balance_arms: bool = False
    authoring_seconds: int | None = None
    grading_drain_seconds: int | None = None
    qualify_seed_before_authoring: bool = False
    sample_seconds: int = 0
    cpu_budget: int | None = None
    # The arms that name a run overlay or a sibling configuration.
    arm_configs: dict[Experiment, RunSource] = dataclasses.field(default_factory=dict)

    def config_for(self, experiment: Experiment) -> RunSource:
        return self.arm_configs.get(experiment, RunSource(self.run_config))

    @property
    def run_configs(self) -> tuple[RunSource, ...]:
        return tuple(dict.fromkeys(self.config_for(experiment) for experiment in self.arms))


@dataclass(frozen=True)
class PlannedRun:
    grant: str
    repeat: int
    experiment: Experiment
    run_dir: Path
    tools: tuple[str, ...] = ()
    full_stages: bool = False

    @property
    def succeeded(self) -> bool:
        """A terminal failure should neither restart automatically nor exit successfully."""
        if self.status != "done":
            return False
        if not self.full_stages:
            return True
        record = _read(self.run_dir / "stages.json")
        candidate = record.get("incumbent") or {}
        final = record.get("final")
        stages = record.get("stages", [])
        return bool(record["status"] == "done" and candidate.get("commit")
                    and stages and all(s.get("status") in ("done", "fallback") for s in stages)
                    and (final is None or (final.get("passed") is True and final.get("commit") == candidate["commit"])))

    @property
    def status(self) -> str:
        """``new``, ``resume`` (interrupted, resumable) or ``done``."""
        if self.full_stages:
            path = self.run_dir / "stages.json"
            if not path.is_file():
                return "new"
            record = _read(path)
            complete = record.get("status") in {"done", "failed"} and not record.get("final_error")
            return "done" if complete else "resume"
        if not (self.run_dir / STATE_FILE).is_file():
            return "new"
        reason = RunState.load(self.run_dir).stop_reason
        if reason and not StopReason(reason).resumable:
            return "done"
        return "resume"


def default_study_dir(path: Path, name: str, *, design: str | None = None, latest: bool = False) -> Path:
    """Where a study goes when neither ``--out`` nor the file's ``"out"`` says (docs/12-output-directories-and-cache/README.md).

    A study is one run of its experiment, ``<out>/experiments/<design>/<name>/runs/<UTC time>-<file stem>``
    (the design and name from the study file's folder, else ``misc/<study name>``). Starting it again
    resumes the newest such run that is not ``done``; once it is, the next start is a new run. With
    ``latest`` (``--plan``, ``--report``) it is the newest run whatever its status.
    """
    exp_design, exp_name = experiment_record.identify(path, name, design=design)
    found = experiment_record.latest(exp_design, exp_name, path.stem, unfinished=not latest)
    if found is not None:
        return found
    return paths.run_dir(exp_design, exp_name, path.stem, create=False)


def launch_output(path: Path, raw: dict, *, reserve=False) -> Path:
    """Select a UTC launch directory. Only prepare reserves it, using atomic mkdir."""
    output = raw.get("output")
    if not isinstance(output, dict) or output.keys() - {"root", "version"} or "out" in raw:
        raise ConfigError("output accepts root and version only, and cannot be combined with out")
    version = output.get("version", 1)
    if type(version) is not int or version < 1:
        raise ConfigError("output.version must be a positive integer")
    root = output.get("root")
    if root is None:
        design = raw.get("design")
        root = paths.experiment_dir(design, path.stem) if design else paths.experiment_dir(
            *experiment_record.identify(path, path.stem)
        )
    elif not isinstance(root, str) or not root.strip():
        raise ConfigError("output.root must be a directory")
    else:
        root = paths.repo_root() / root
    runs = root / "runs"
    stamp = paths.run_id()
    for index in range(1, 1001):
        suffix = "" if index == 1 else f"-{index}"
        folder = runs / f"{stamp}-{path.stem}-v{version}{suffix}"
        if not reserve:
            if not folder.exists():
                return folder
            continue
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        return folder
    raise ConfigError(f"too many simultaneous launches in {runs}")


def load_study(path: Path, *, out: Path | None = None, latest: bool = False) -> Study:
    """Read a study file. ``out`` overrides the file's ``"out"``; without either, :func:`default_study_dir`."""
    path = path.resolve()
    raw = read_settings(path)
    name = str(raw.get("name") or path.stem)
    arms = tuple(
        Experiment(
            level=int(arm["level"]),
            add=tuple(str(t) for t in arm.get("with", ())),
            drop=tuple(str(t) for t in arm.get("without", ())),
            feedback=tuple(str(f) for f in arm.get("feedback", ())),
            feedback_level=str(arm.get("feedback_level", DEFAULT_FEEDBACK_LEVEL)),
        )
        for arm in raw.get("arms", ())
    )
    if not arms:
        raise ConfigError(f"{path}: a study needs at least one configuration")
    run = raw.get("run", "run.json")
    if not isinstance(run, (dict, str)) or not run:
        raise ConfigError(f"{path}: run must be a settings mapping or a path")
    variants = run_variants(raw)
    arm_configs = {}
    for experiment, arm in zip(arms, raw["arms"], strict=True):
        if "run" not in arm:
            continue
        filename = arm["run"]
        if not isinstance(filename, str) or experiment in arm_configs:
            raise ConfigError(f"{path}: a configuration's run needs one settings filename or a named inline overlay")
        if variants:
            if filename not in variants:
                raise ConfigError(f"{path}: unknown inline run {filename!r}")
            arm_configs[experiment] = RunSource(path, filename)
            continue
        if Path(filename).name != filename or Path(filename).suffix not in SETTINGS_SUFFIXES:
            raise ConfigError(f"{path}: a configuration can override its run with one sibling settings file")
        source = (path.parent / filename).resolve()
        if source.parent != path.parent or source == path:
            raise ConfigError(f"{path}: a configuration's run must be a different sibling settings file")
        arm_configs[experiment] = RunSource(source)
    repeats = int(raw.get("repeats", 1))
    if repeats < 1:
        raise ConfigError(f"{path}: repeats must be at least 1")
    if "output" in raw:
        proposal = launch_output(path, raw)
        out = out or proposal
    resolved_out = out or (
        path.parent / raw["out"] if raw.get("out") else
        default_study_dir(path, name, design=raw.get("design"), latest=latest)
    )  # fmt: skip
    seed = raw.get("eval_seed")
    parallel = raw.get("parallel", 1)
    if isinstance(parallel, bool) or not isinstance(parallel, int) or parallel < 1:
        raise ConfigError(f"{path}: parallel must be a whole number of at least 1")
    full_stages = raw.get("full_stages", False)
    if not isinstance(full_stages, bool):
        raise ConfigError("study.full_stages must be a boolean")
    defer_final = raw.get("defer_final", False)
    if type(defer_final) is not bool or (defer_final and not full_stages):
        raise ConfigError("study.defer_final must be a boolean and needs full_stages")
    balance_arms = raw.get("balance_arms", False)
    if type(balance_arms) is not bool:
        raise ConfigError("study.balance_arms must be a boolean")
    seconds = raw.get("authoring_seconds")
    if seconds is not None and (type(seconds) is not int or seconds < 1 or not full_stages):
        raise ConfigError("study.authoring_seconds needs a positive integer and full_stages")
    drain = raw.get("grading_drain_seconds")
    if drain is not None and (type(drain) is not int or drain < 1 or seconds is None or not defer_final):
        raise ConfigError("study.grading_drain_seconds needs a positive integer, authoring_seconds and defer_final")
    qualify_seed = raw.get("qualify_seed_before_authoring", False)
    if type(qualify_seed) is not bool or (qualify_seed and seconds is None):
        raise ConfigError("study.qualify_seed_before_authoring needs a boolean and authoring_seconds")
    sample = raw.get("sample_seconds", 0)
    cpus = raw.get("cpu_budget")
    if type(sample) is not int or sample < 0 or (sample and not full_stages):
        raise ConfigError("sample_seconds requires a staged study and nonnegative integer")
    if cpus is not None and (type(cpus) is not int or cpus <= 0 or parallel != 1 or not full_stages):
        raise ConfigError("cpu_budget requires a positive integer and one staged configuration at a time")
    return Study(
        name,
        path,
        path if isinstance(run, dict) else (path.parent / run).resolve(),
        resolved_out.resolve(),
        repeats,
        arms,
        eval_seed=None if seed is None else int(seed),
        price=Price.from_dict(raw.get("price")),
        parallel=parallel,
        full_stages=full_stages,
        defer_final=defer_final,
        balance_arms=balance_arms,
        authoring_seconds=seconds,
        grading_drain_seconds=drain,
        qualify_seed_before_authoring=qualify_seed, sample_seconds=sample, cpu_budget=cpus,
        arm_configs=arm_configs,
    )


def arm_config(study: Study, experiment: Experiment, run_dir: Path) -> RunConfig:
    source = study.config_for(experiment)
    config = load_config(source.path, run_dir=run_dir, variant=source.variant)
    from merlin.agent import stages  # stages runs its arms with this module's processes

    staged = stages.declared(source.path, variant=source.variant)
    if study.full_stages and not staged:
        raise ConfigError("study.full_stages requires a staged run configuration")
    if staged and not study.full_stages:
        plan = stages.load(source.path, config)
        first = stages.stage_config(plan, plan.stages[0], run_dir, seed=None)
        config = dataclasses.replace(first, tiers=tuple(t for t in config.tiers if t in first.tiers or t.final))
    config = dataclasses.replace(config, experiment=experiment, workspace=run_dir / "workspace")
    if study.eval_seed is not None:
        config = dataclasses.replace(config, eval_seed=study.eval_seed)
    config.validate()  # the arm's experiment too: an unknown feedback level or treatment is an error
    return config


def blocking(problems: list[str]) -> list[str]:
    """The problems that make a study invalid, as opposed to merely weak."""
    return [p for p in problems if not any(a in p for a in ADVISORY)]


def plan(study: Study) -> tuple[list[PlannedRun], list[str]]:
    """Every run of the study, and the problems that would make it invalid or incomparable."""
    runs, problems, seen = [], [], {}
    configurations = [arm_config(study, experiment, study.out / "_plan") for experiment in study.arms]
    base = configurations[0]
    for experiment, config in zip(study.arms, configurations, strict=True):
        if study.arm_configs and (config.codex.model, config.codex.effort, config.codex.cli_version, config.tiers) != (
            base.codex.model, base.codex.effort, base.codex.cli_version, base.tiers
        ):
            problems.append(f"EL{experiment.level} differs in the model, reasoning, CLI version or evaluation tiers")
        try:
            grant = resolve_grant(config)
        except RunError as exc:
            problems.append(f"configuration {experiment}: {exc}")
            continue
        if grant.id in seen:
            problems.append(f"configurations {seen[grant.id]} and {experiment} grant the same tools ({grant.id})")
            continue
        seen[grant.id] = experiment
        problems += [p for p in map(unavailable, grant.tools) if p]
        problems += [f"configuration {grant.id}: {p}" for p in tool_input_problems(config, grant)]
        for k in range(study.repeats):
            tools = tuple(t.name for t in grant.tools)
            runs.append(PlannedRun(grant.id, k, experiment, study.out / grant.id / f"rep-{k}", tools,
                                   full_stages=study.full_stages))
    if study.full_stages:
        from merlin.agent import stages
        from merlin.oot.grading.panel import required_inputs

        for run in runs[::study.repeats]:
            config = arm_config(study, run.experiment, study.out / "_plan")
            expanded = stages.load(config.source, config)
            for tier in expanded.base.tiers:
                if "grade-panel" in tier.argv:
                    for variable, path in required_inputs(tier.argv, tier.cwd):
                        if not path or not path.is_file():
                            problems.append(f"{tier.name}: missing {path or variable}, expected a prepared panel input")
    if base.codex.model is None:
        problems.append("codex.model is not pinned: runs use Codex's default model, which can change mid-study")
    if base.codex.effort is None:
        problems.append("codex.effort is not pinned: runs use Codex's default reasoning effort")
    if any(t.final for t in base.tiers) and base.eval_seed is None:
        problems.append("final tiers draw programs but no eval_seed is set: configurations are graded on different programs")
    if study.repeats < 3:
        problems.append(f"{study.repeats} runs per configuration: exploratory results only")
    return runs, sorted(set(problems))


def _check_continuation(study, seed, *, reserve=False):
    """All grants in one frozen study must start from the same promotion."""
    from merlin.oot.repository import versions

    start = read_settings(study.path).get("start")
    if start != "frozen":
        if start and seed:
            raise RunError(f"start: {start} cannot inherit a compiler")
        return
    if seed is None:
        raise RunError("a frozen study requires a promoted continuation seed")
    record = _read(seed.source / "stages.json")
    promoted = [s for s in record.get("stages", ()) if s.get("commit") and s.get("status") in ("done", "fallback")]
    if (record.get("status") != "done" or not promoted or not seed.ref
            or (record.get("incumbent") or {}).get("commit") != seed.ref
            or promoted[-1]["commit"] != seed.ref
            or versions.head(seed.source / "oot.git", f"refs/tags/{promoted[-1]['name']}^{{commit}}") != seed.ref):
        raise RunError("use the last promoted tag of a completed compiler study")
    if reserve:
        from merlin.oot.grading.measurement import claim, write

        pin = study.out / "continuation.json"
        identity = {"commit": seed.ref, "stage": promoted[-1]["name"]}
        with claim(study.out):
            if pin.exists() and _read(pin) != identity:
                raise RunError("this comparison already uses a different promoted seed")
            if not pin.exists():
                write(pin, identity)


def run_study(
    study: Study, *, only: str | None = None, repeat: int | None = None, architect=Architect,
    parallel: int | None = None, continuation: Seed | None = None,
) -> list[dict[str, Any]]:
    """Run what is new, resume what was interrupted, up to ``parallel`` (default ``study.parallel``) at once.

    A run that raises is logged and left resumable; the others still run. ``architect`` must be
    picklable (a module-level class or function) when runs go to processes.
    """
    runs, problems = plan(study)
    if blocking(problems):
        raise RunError("; ".join(blocking(problems)))
    _check_continuation(study, continuation, reserve=True)
    try:
        disk.guard(study.out, what=f"study {study.out.name}", suggest_archives=False)
    except disk.DiskFull as exc:
        raise RunError(str(exc)) from None
    todo = [(r, r.status) for r in runs if (not only or r.grant == only) and (repeat is None or r.repeat == repeat)]
    todo = [(r, status) for r, status in todo if status != "done"]
    if study.balance_arms:
        todo.sort(key=lambda item: item[0].repeat)
    width = parallel or study.parallel
    run = _in_processes if width > 1 and len(todo) > 1 else _in_turn
    # A study in out/experiments/<design>/<name>/runs/ records itself there. Its arms compress their own
    # logs; the study never does, since another process may be running other arms of it (--only).
    with experiment_record.recording(study.out, study.path) as outcome:
        failed = run(study, runs, todo, architect, width, continuation)
        for planned, why in failed:
            log.error("run %s rep %d failed: %s", planned.grant, planned.repeat, why)
        if failed:
            log.error("%d of %d runs failed; starting the study again resumes them", len(failed), len(todo))
        rows = write_results(study, runs)
        done = sum(r.status == "done" for r in runs)
        outcome.update(status="done" if done == len(runs) else "partial", compress=False,
                       detail=f"{done}/{len(runs)} runs done")  # fmt: skip
    return rows


def _others(runs: list[PlannedRun], planned: PlannedRun) -> list[Path]:
    """Every other run directory: no arm may read another's work."""
    return [r.run_dir for r in runs if r.run_dir != planned.run_dir]


def _in_turn(study, runs, todo, architect, width, continuation=None) -> list[tuple[PlannedRun, str]]:
    failed = []
    for planned, status in todo:
        try:
            _arm(study, planned, status == "resume", _others(runs, planned), architect, continuation)
        except Exception as exc:  # noqa: BLE001 - one run's failure must not stop the others
            failed.append((planned, f"{type(exc).__name__}: {exc}"))
    return failed


def _in_processes(study, runs, todo, architect, width, continuation=None) -> list[tuple[PlannedRun, str]]:
    """Up to ``width`` runs at once, each in a spawned process, started in plan order."""
    jobs = [
        Job(f"{planned.grant} rep {planned.repeat}", planned.run_dir, status,
            _arm, (study, planned, status == "resume", _others(runs, planned), architect, continuation))
        for planned, status in todo
    ]  # fmt: skip
    by_dir = {planned.run_dir: planned for planned, _ in todo}
    return [(by_dir[job.run_dir], why) for job, why in in_processes(jobs, width)]


@dataclass(frozen=True)
class Job:
    """One agent run for :func:`in_processes`: ``target(*args)`` in a process of its own, in ``run_dir``.

    ``target`` and ``args`` must be picklable (a module-level function, plain data). ``status`` is what
    the log says it starts as (``new`` or ``resume``).
    """

    name: str
    run_dir: Path
    status: str
    target: Any
    args: tuple = ()


def in_processes(jobs: list[Job], width: int, *, select: Callable[[list[Job]], Job] | None = None,
                 progress: Callable[[], None] | None = None,
                 wakeup: socket.socket | None = None,
                 discover: Callable[[], list[Job]] | None = None, stop_on_error: bool = False) -> list[tuple[Job, str]]:
    """Up to ``width`` jobs at once, each in a spawned process, started in order; returns the failed ones.

    Each process's stdout, stderr and log go to ``<run dir>/console.txt``. A job that fails is reported
    and the others carry on; an interruption stops every running process (each resumes next time).
    Shared by studies (one job per run) and the stage driver (one job per arm of a generation).
    """
    context = multiprocessing.get_context("spawn")
    pending, live, failed = list(jobs), {}, []
    try:
        while True:
            # Poll once after the last exit too, in case a short job published work just before exit.
            if discover is not None:
                pending.extend(discover())
            if not pending and not live:
                break
            while pending and len(live) < width:
                job = select(pending) if select else pending[0]
                pending.remove(job)
                proc = context.Process(target=_in_console, args=(job.run_dir, job.target, job.args), name=job.name)
                proc.start()
                live[proc.sentinel] = (proc, job, time.monotonic())
                log.info("started %s (%s); console: %s", job.name, job.status, job.run_dir / CONSOLE)
            if progress is not None:
                progress()
            # A completed grade can release a lane long before an author exits.
            # Keep the periodic check for new snapshots that arrive through files.
            wait_for = list(live)
            if wakeup is not None:
                wait_for.append(wakeup)
            for sentinel in multiprocessing.connection.wait(wait_for, timeout=1 if progress or discover else None):
                if sentinel is wakeup:
                    wakeup.recv(4096)
                    continue
                proc, job, started = live.pop(sentinel)
                proc.join()
                took = f"{(time.monotonic() - started) / 60:.1f} min"
                if proc.exitcode == 0:
                    reason = _stopped(job.run_dir)
                    log.info("finished %s in %s: %s", job.name, took, reason)
                    if stop_on_error and reason in ("grader_error", "audit_failed"):
                        failed.append((job, reason))
                else:
                    failed.append((job, f"exit {proc.exitcode} after {took}: {_last_line(job.run_dir)}"))
                    log.info("failed %s in %s; see %s", job.name, took, job.run_dir / CONSOLE)
                _compress_console(job.run_dir)
                if failed and stop_on_error:
                    return failed
    finally:
        for proc, _, _ in live.values():  # interrupted: stop what is still running; it resumes next time
            proc.terminate()
        for proc, _, _ in live.values():
            proc.join(30)
            if proc.is_alive():
                proc.kill()
                proc.join()
    return failed


def _in_console(run_dir: Path, target, args: tuple) -> None:
    """``target(*args)`` with this process's stdout, stderr and log appended to ``<run dir>/console.txt``."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / CONSOLE).open("a") as console:
        os.dup2(console.fileno(), 1)  # the file descriptors, so tools the run starts write there too
        os.dup2(console.fileno(), 2)
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", force=True)
    target(*args)


def _arm(study: Study, planned: PlannedRun, resume: bool, others: list[Path], architect,
         continuation: Seed | None = None) -> None:
    """One run of a study, in its own process (:func:`in_processes`)."""
    config = arm_config(study, planned.experiment, planned.run_dir)
    if planned.full_stages:
        driver = _stage_driver(config, others, architect=architect, continuation=continuation)
        from merlin.agent.telemetry import monitor
        from merlin.common import cpu_pool

        if study.cpu_budget and (cpu_pool.capacity() != study.cpu_budget
                                 or len(os.sched_getaffinity(0)) != study.cpu_budget):
            raise RunError(f"study requires a shared pool and affinity of {study.cpu_budget} CPUs")
        with monitor(planned.run_dir, study.sample_seconds):
            status = driver.run(
                resume=resume, defer_final=study.defer_final,
                authoring_seconds=study.authoring_seconds,
                grading_drain_seconds=study.grading_drain_seconds,
                qualify_seed_before_authoring=study.qualify_seed_before_authoring,
            )
        if status == "interrupted" or driver.record.get("final_error"):
            raise RunError("staged run interrupted or its final grader failed")
        return
    architect(config, extra_deny=others).run(resume=resume)


def evaluate_frozen(study: Study, runs: list[PlannedRun], *, only=None, repeat=None,
                    parallel=None) -> list[tuple[Job, str]]:
    """Run the final graders on promoted tags, without opening author sessions."""
    jobs = []
    for run in runs:
        if (only and run.grant != only) or (repeat is not None and run.repeat != repeat):
            continue
        record = _read(run.run_dir / "stages.json")
        if record.get("status") in {"done", "failed"} and any(
            stage.get("commit") for stage in record.get("stages", ())
        ):
            jobs.append(Job(f"frozen {run.grant} rep {run.repeat}", run.run_dir / "final", "evaluate", _frozen_arm,
                            (study, run, _others(runs, run))))
    if not jobs:
        raise RunError("no promoted stage is available for frozen evaluation")
    return in_processes(jobs, min(parallel or study.parallel, len(jobs)))


def _frozen_arm(study: Study, planned: PlannedRun, others: list[Path]) -> None:
    config = arm_config(study, planned.experiment, planned.run_dir)
    record = _read(planned.run_dir / "stages.json")
    seed = record.get("requested_seed") if record.get("continuation") else None
    continuation = Seed(Path(seed["source"]), seed["ref"]) if seed else None
    _check_continuation(study, continuation, reserve=True)
    driver = _stage_driver(config, others, continuation=continuation)
    if not driver.evaluate_frozen():
        if (driver.record.get("final") or {}).get("passed") is False:
            raise RunError("frozen compiler failed independent checks")
        raise RunError(driver.record.get("final_error") or "frozen evaluation is incomplete")


def qualify_seed(study: Study, runs: list[PlannedRun], selected: PlannedRun, continuation: Seed | None) -> dict:
    """Keep diagnostic receipts separate from authoring, selection and held-out results."""
    from merlin.common import cpu_pool

    if not study.qualify_seed_before_authoring or not selected.full_stages:
        raise RunError("the study must declare pre-authoring seed qualification")
    _check_continuation(study, continuation)
    if study.cpu_budget and (cpu_pool.capacity() != study.cpu_budget
                             or len(os.sched_getaffinity(0)) != study.cpu_budget):
        raise RunError(f"seed qualification requires the study's {study.cpu_budget} CPUs")
    directory = study.out / "qualification" / selected.grant / f"rep-{selected.repeat}" / str(time.time_ns())
    disk.guard(directory.parent if directory.parent.exists() else study.out, what="qualifying the compiler seed",
               suggest_archives=False)
    config = arm_config(study, selected.experiment, directory)
    driver = _stage_driver(config, [p.run_dir for p in runs], continuation=continuation)
    report = driver.qualify_seed()
    return {"configuration": selected.grant, "path": str(directory / "qualification.json"),
            **{k: v for k, v in report.items() if k != "verdict"}}


def _stage_driver(config, others, *, architect=Architect, continuation=None):
    from merlin.agent import stages

    plan = stages.load(config.source, config)
    if continuation is not None:
        performance = next((stage for stage in plan.stages if stage.name == "performance"), None)
        if performance is None:
            raise RunError("a continuation requires a performance stage")
        plan = dataclasses.replace(plan, base=dataclasses.replace(plan.base, seed=continuation), stages=(performance,))
        others = [*others, continuation.source]
    return stages.StageDriver(plan, architect=architect, extra_deny=others, continuation=continuation is not None)


def _stopped(run_dir: Path) -> str:
    if run_dir.name == "final":
        final = _read(run_dir.parent / "stages.json").get("final") or {}
        if final.get("commit"):
            result = "passed" if final.get("passed") else "failed"
            return f"frozen {final['commit'][:12]} {result} ({final.get('checks', 'unknown')})"
    if staged := _read(run_dir / "stages.json"):
        return staged.get("status") or "no stop reason"
    try:
        return RunState.load(run_dir).stop_reason or "no stop reason"
    except (OSError, ValueError, KeyError):
        return "no state"


def _last_line(run_dir: Path) -> str:
    """The console's last line: for a run that raised, the exception."""
    try:
        lines = (run_dir / CONSOLE).read_text(errors="replace").strip().splitlines()
    except OSError:
        return "no console"
    return lines[-1] if lines else "no output"


def _compress_console(run_dir: Path) -> None:
    path = run_dir / CONSOLE
    try:
        if path.stat().st_size >= disk.EVIDENCE_MIN:
            disk.compress(path)
    except OSError as exc:
        log.warning("could not compress %s: %s", path, exc)


# ---- results ------------------------------------------------------------------------------


def _staged_state(run: PlannedRun, record: dict) -> RunState:
    stop = (StopReason.WALL_BUDGET.value if record.get("cutoff") else
            StopReason.SOLVED.value if record["status"] == "done" else "stage_failed")
    state = RunState(record["name"], stop_reason=stop, final=record.get("final"))
    # Account for every author branch, including candidates discarded at selection.
    for path in sorted((run.run_dir / "stages").rglob(STATE_FILE)):
        child = RunState.load(path.parent.parent)
        state.usage = (Usage(**state.usage) + Usage(**child.usage)).to_dict()
        state.usage_complete &= child.usage_complete
        for round_record in (*child.rounds, *child.overrun):
            state.rounds.append(dataclasses.replace(round_record, index=len(state.rounds)))
    return state


def _coordination(record: dict, state: RunState, run_dir: Path) -> dict | None:
    stage = next((item for item in record["stages"] if item["name"] == "performance"), None)
    if stage is None:
        return None
    cohorts = [gen["team"] for gen in stage.get("generations", ()) if "team" in gen]
    first = next((team["first_verified_improvement_seconds"] for team in cohorts
                  if "first_verified_improvement_seconds" in team), None)
    started = stage.get("authoring_started_at", stage.get("started_at"))
    if not cohorts and stage.get("outcome") == "winner" and stage.get("seed") and stage.get("incumbent"):
        if stage["seed"]["commit"] != stage["incumbent"]["commit"] and stage.get("promoted_at") and started:
            first = stage["promoted_at"] - started
    queues = [r.queued_s for r in state.rounds if r.queued_s is not None]
    discarded = {candidate["commit"] for gen in stage.get("generations", ())
                 for label, candidate in gen.get("candidates", {}).items()
                 if label != "incumbent" and candidate["commit"] != stage.get("commit")}
    grade_dir = run_dir / "stages" / "performance" / "grades"
    return {
        "time_to_first_verified_improvement_s": first,
        "seed_qualification_seconds": (started - stage["seed_qualification_started_at"]
                                       if started and "seed_qualification_started_at" in stage else None),
        "median_round_grade_queue_s": statistics.median(queues) if queues else None,
        "integrations_accepted": sum(team.get("accepted", 0) for team in cohorts),
        "speculative_grades": sum(team.get("speculative_grades", 0) for team in cohorts),
        "deferred_conflicts": sum(team.get("deferred_conflicts", 0) for team in cohorts),
        "superseded_grade_seconds": sum(team.get("superseded_grade_seconds", 0) for team in cohorts),
        "unretained_integration_grade_seconds": sum(team.get("unretained_grade_seconds", 0) for team in cohorts),
        "unretained_fork_grade_seconds": sum(_read(grade_dir / f"{commit}.timing.json").get("wall_seconds", 0)
                                             for commit in discarded),
        "performance_snapshot": stage.get("commit"),
    }

def write_results(study: Study, runs: list[PlannedRun]) -> list[dict[str, Any]]:
    """Aggregate the finished runs into results.json, results.md, results.csv and progress.svg."""
    finished, staged = [], {}
    for run in runs:
        if run.full_stages:
            record = _read(run.run_dir / "stages.json")
            if record.get("status") not in {"done", "failed"}:
                continue
            state = _staged_state(run, record)
            staged[run.run_dir] = record
        else:
            if run.status != "done":
                continue
            state = RunState.load(run.run_dir)
        finished.append((run, state))
    rows, progress = [], {}
    for grant in dict.fromkeys(r.grant for r in runs):
        mine = [(r, s) for r, s in finished if r.grant == grant]
        tools = next(r.tools for r in runs if r.grant == grant)
        planned = sum(r.grant == grant for r in runs)
        reports = []
        for run, state in mine:
            record = staged.get(run.run_dir)
            report = _run(run, state, study.price, stages=record["stages"] if record else None)
            if run.full_stages:
                report["stages"] = [{k: stage[k] for k in ("name", "status", "commit", "score", "measured") if k in stage}
                                    for stage in record["stages"]]
                report["selected_commit"] = (record.get("incumbent") or {}).get("commit")
                if final_error := record.get("final_error"):
                    report["final_error"] = final_error
                if coordination := _coordination(record, state, run.run_dir):
                    report["coordination"] = coordination
                if objective := _timed_objective(record, run.run_dir):
                    report["timed_objective"] = objective
                if cutoff := record.get("cutoff"):
                    report["cutoff"] = cutoff
                settings = arm_config(study, run.experiment, run.run_dir).codex
                report["settings"].update(model=settings.model, effort=settings.effort, codex_cli=settings.cli_version)
            reports.append(report)
        rows.append(_row(grant, planned, tools, reports))
        if not study.full_stages:
            progress[grant] = [[rd.verdict_obj.n_passed for rd in s.rounds] for _, s in mine]
    differs = {}
    for key in CONSTANT:
        seen = {row["grant"]: sorted({str(r["settings"][key]) for r in row["runs"]} - {"None"}) for row in rows}
        if len(set().union(*seen.values())) > 1:
            differs[key] = {g: v for g, v in seen.items() if v}
    differs |= _measurement_differs(rows)
    feedback = {r.grant: r.experiment.feedback_level for r in runs}
    price = dataclasses.asdict(study.price) if study.price else None
    results = {"study": study.name, "eval_seed": study.eval_seed, "price": price, "differs": differs,
               "feedback_levels": feedback, "arms": rows}  # fmt: skip
    pairs = _objective_pairs(rows) if not differs else {}
    if pairs:
        results["paired_objective"] = pairs
    study.out.mkdir(parents=True, exist_ok=True)
    (study.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    notes = "\n\n".join(filter(None, (_feedback_note(runs), _start_note(rows))))
    (study.out / "results.md").write_text(_table(study, rows, differs, notes, pairs=pairs))
    if not study.full_stages:
        (study.out / "progress.svg").write_text(progress_svg(progress))
    with (study.out / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(row for r, s in finished for row in csv_rows(r.grant, r.repeat, s))
    return rows


def _timed_objective(record, run_dir):
    """Measure a single-author performance run from admission to its first qualifying verdict."""
    from merlin.agent.config import _objective
    from merlin.agent.nodes.steps.decide import score

    stage = next((item for item in record["stages"] if item["name"] == "performance"), None)
    if not stage or not (start := stage.get("authoring_started_at")) or stage.get("confirm_tiers"):
        return None
    plan = stage.get("plan", {})
    objective = _objective(plan.get("objective"))
    if not objective or objective.target is None or plan.get("arms") != 1 or record.get("grading_deadline") is None:
        return None
    cutoff = record["grading_deadline"]
    endings, hits = [], []
    root = run_dir / "stages" / stage["name"]
    for path in sorted(root.glob(f"gen-*/arm-0/{STATE_FILE}")):
        state = RunState.load(path.parent.parent)
        for rd in state.rounds:
            if rd.graded_at is None or rd.graded_at < start:
                continue
            endings.append(rd.graded_at)
            if rd.graded_at <= cutoff and (value := score(rd, objective)) is not None and value >= objective.target:
                hits.append(rd.graded_at)
    if not endings:
        return None
    end = min(hits) if hits else min(cutoff, max(endings))
    return {"metric": objective.metric, "target": objective.target, "reached": bool(hits),
            "seconds": round(end - start, 3)}


def _objective_pairs(rows):
    """Pair the time-to-target results by repeat and compare shared successes."""
    if len(rows) != 2:
        return {}
    left, right = ({run["repeat"]: run["timed_objective"] for run in row["runs"] if "timed_objective" in run}
                   for row in rows)
    pairs = []
    for repeat in sorted(left.keys() & right.keys()):
        first, second = left[repeat], right[repeat]
        if (first["metric"], first["target"]) != (second["metric"], second["target"]):
            continue
        both_reached = first["reached"] and second["reached"]
        pairs.append({"repeat": repeat, "first": first, "second": second,
                      "second_minus_first_seconds": (
                          round(second["seconds"] - first["seconds"], 3) if both_reached else None
                      )})
    return {"first_grant": rows[0]["grant"], "second_grant": rows[1]["grant"], "pairs": pairs} if pairs else {}


def _feedback_note(runs: list[PlannedRun]) -> str | None:
    """A note when arms differ in feedback level, and a warning when they also differ in tools."""
    levels = {r.grant: r.experiment.feedback_level for r in runs}
    if len(set(levels.values())) < 2:
        return None
    listed = "; ".join(f"{g}: {level}" for g, level in levels.items())
    note = f"Feedback levels differ between configurations ({listed})."
    tools = {(r.experiment.level, r.experiment.add, r.experiment.drop) for r in runs}
    if len(tools) > 1:
        note = (
            f"**Warning:** {note} The configurations also differ in the tools granted, so a difference between two configurations "
            "that differ in both cannot be attributed to either."
        )
    return note


def _start_note(rows: list[dict[str, Any]]) -> str | None:
    """A warning when an arm's compiler already compiled programs before its author's first turn."""
    given = {row["grant"]: {r["settings"]["starts_from"] for r in row["runs"]} - {None, "empty", "scaffold"} for row in rows}
    listed = "; ".join(f"{grant}: {', '.join(sorted(kinds))}" for grant, kinds in given.items() if kinds)
    if not listed:
        return None
    return (f"**Reference configurations:** these started from a compiler that already compiled programs ({listed}). Their results "
            "are not their authors' work alone: do not report them beside configurations that started from nothing.")


def _build_id(build: Any) -> str | None:
    """A short name for the engine binary a verdict reports (``metrics.engine_build``)."""
    if not isinstance(build, dict):
        return None
    declared = build.get("sha256")
    if isinstance(declared, str) and declared:
        sha = declared
    else:
        binary_hashes = declared if isinstance(declared, dict) and declared else build
        sha = hashlib.sha256(json.dumps(binary_hashes, sort_keys=True).encode()).hexdigest()
    return sha[:12] + ("" if build.get("pinned", True) else " (unpinned)")


def _measurements(state: RunState, stages=None) -> list[dict[str, Any]]:
    """Cycles from final grading and the selected stages or the single run's last round."""
    sources = [("final", (state.final or {}).get("verdict"))]
    if stages is None:
        sources.append(("last round", state.last and state.last.verdict))
    else:
        sources.extend((stage["name"], {"metrics_by_tier": stage.get("measured", {})}) for stage in stages)
    found = []
    for source, data in sources:
        if not data:
            continue
        v = Verdict.from_dict(data)
        by_tier = v.metrics_by_tier or ({"all tiers": v.metrics} if v.metrics else {})
        for tier, m in by_tier.items():
            if "cycles" in m:
                build = _build_id(m.get("engine_build"))
                basis = {"engine": m.get("engine"), "fidelity": m.get("fidelity"), "engine_build": build}
                found.append({"source": source, "tier": tier, "cycles": m.get("cycles"), **basis})
    return found


def _cycles(runs: list[dict[str, Any]]) -> dict[str, dict[str, float] | None]:
    """Cycles per grade, tier, fidelity and engine: numbers measured on different bases are never pooled."""
    groups: dict[str, list[float | None]] = {}
    for r in runs:
        for m in r["measurements"]:
            key = f"{m['source']} {m['tier']} ({m['fidelity'] or 'fidelity?'}, {m['engine'] or 'engine?'})"
            groups.setdefault(key, []).append(m["cycles"] if isinstance(m["cycles"], (int, float)) else None)
    return {key: quartiles(values) for key, values in groups.items()}


def _measurement_differs(rows: list[dict[str, Any]]) -> dict[str, dict[str, list[str]]]:
    """Tiers whose fidelity or engine build differs between runs: their cycles are not comparable."""
    seen: dict[tuple[str, str, str], dict[str, set[str]]] = {}
    for row in rows:
        for r in row["runs"]:
            for m in r["measurements"]:
                for name in ("fidelity", "engine_build"):
                    if m[name] is not None:
                        key = (name.replace("_", " "), m["source"], m["tier"])
                        seen.setdefault(key, {}).setdefault(row["grant"], set()).add(str(m[name]))
    return {
        f"{name} of the {source} tier {tier}": {g: sorted(v) for g, v in by_grant.items()}
        for (name, source, tier), by_grant in seen.items()
        if len(set().union(*by_grant.values())) > 1
    }


def _read(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _run(planned: PlannedRun, state: RunState, price: Price | None, *, stages=None) -> dict[str, Any]:
    """One finished run, from checkpoint/state.json; summary.json and reproduce.json only fill gaps."""
    summary = _read(planned.run_dir / "summary.json")
    final = state.final or {}
    reproduce = _read(planned.run_dir / "workspace" / "experiment" / "reproduce.json")
    agent = reproduce.get("agent") or {}
    thread = next(iter(state.sessions.values()), {}).get("fingerprint") or {}  # the loop's first role
    calls, grade = Counter(), [r.grade_s for r in state.rounds if r.grade_s is not None]
    for r in state.rounds:
        calls.update(r.tool_calls)
    return {
        "repeat": planned.repeat,
        "stop_reason": state.stop_reason,
        "solved": state.stop_reason == StopReason.SOLVED.value,
        "final_passed": final.get("passed", summary.get("final_passed")),
        "final_fraction": final.get("fraction", summary.get("final_fraction")),
        "rounds": len(state.rounds),
        "usage": state.usage,
        "usage_complete": state.usage_complete,
        "agent_s": round(sum(r.duration_s for r in state.rounds), 1),
        "grade_s": round(sum(grade), 1) if grade else None,
        "cost_usd": cost(state.usage, price),
        "tool_calls": dict(calls),
        "settings": {
            "model": agent.get("model") or thread.get("model"),
            "effort": agent.get("effort") or thread.get("effort"),
            "codex_cli": (reproduce.get("agent") or {}).get("cli")
            or (reproduce.get("environment") or {}).get("codex_cli"),
            "eval_seed": final.get("seed"),
            "feedback_level": planned.experiment.feedback_level,
            "starts_from": summary.get("starts_from"),
        },
        "measurements": _measurements(state, stages),
    }


def _rate(k: int, n: int) -> dict[str, Any]:
    interval = wilson(k, n)
    return {"k": k, "n": n, "wilson95": [round(x, 3) for x in interval] if interval else None}


def _names(tool: str) -> tuple[str, ...]:
    """What a call of ``tool`` is recorded under: its own name or an action's (``ablation``: ``oot_compare``)."""
    return (tool, *(action.name for action in TOOLS[tool].actions)) if tool in TOOLS else (tool,)


def _row(grant: str, planned: int, tools: tuple[str, ...], runs: list[dict[str, Any]]) -> dict[str, Any]:
    finals = [r for r in runs if r["final_passed"] is not None]
    fractions = [r["final_fraction"] for r in finals if r["final_fraction"] is not None]
    usage = sum((Usage.from_mapping(r["usage"]) or Usage() for r in runs), Usage())
    costs = [r["cost_usd"] for r in runs]
    grade = [r["grade_s"] for r in runs if r["grade_s"] is not None]
    calls = Counter()
    for r in runs:
        calls.update(r["tool_calls"])
    return {
        "grant": grant,
        "planned": planned,
        "finished": len(runs),
        "final": {
            **_rate(sum(bool(r["final_passed"]) for r in finals), len(finals)),
            "mean_fraction": round(statistics.fmean(fractions), 3) if fractions else None,
        },
        "solved": _rate(sum(r["solved"] for r in runs), len(runs)),
        "rounds": quartiles(r["rounds"] for r in runs),
        "tokens_per_run": quartiles(Usage(**r["usage"]).total_tokens for r in runs),
        "tokens": {
            "total": usage.total_tokens,
            "uncached_input": usage.fresh_input_tokens,
            "cached_input": usage.cached_input_tokens,
            "output": usage.output_tokens,
            "reasoning": usage.reasoning_output_tokens,
        },
        "usage_complete": all(r["usage_complete"] for r in runs),
        "agent_s": round(sum(r["agent_s"] for r in runs), 1),
        "grade_s": round(sum(grade), 1) if grade else None,
        "cost_usd": round(sum(costs), 4) if runs and None not in costs else None,
        "tool_calls": dict(sorted(calls.items())),
        "unused_tools": [t for t in tools if not any(called in name for called in _names(t) for name in calls)],
        "stop_reasons": dict(Counter(r["stop_reason"] for r in runs)),
        "cycles": _cycles(runs),
        "runs": runs,
    }


def _few(n: int) -> str:
    return " †" if n < 3 else ""


def _rate_cell(rate: dict[str, Any]) -> str:
    if not rate["n"]:
        return "-"
    lo, hi = rate["wilson95"]
    return f"{rate['k']}/{rate['n']} [{lo:.2f}, {hi:.2f}]{_few(rate['n'])}"


def _spread_cell(q: dict[str, float] | None, fmt: str = "{:g}") -> str:
    if q is None:
        return "-"
    return f"{fmt.format(q['median'])} [{fmt.format(q['q1'])}–{fmt.format(q['q3'])}]{_few(q['n'])}"


def _table(
    study: Study, rows: list[dict[str, Any]], differs: dict[str, dict[str, list[str]]], feedback: str | None = None,
    *, pairs: dict | None = None,
) -> str:
    seed = "not set" if study.eval_seed is None else study.eval_seed
    lines = [
        f"# {study.name}",
        "",
        f"Evaluation seed: {seed}. Rates are k/n with a Wilson 95% interval; spreads are median [IQR]. "
        "† marks a cell from fewer than 3 runs, too few to compare. No significance tests are made.",
        "",
        "| grant | finished | final passed | mean final fraction | solved | rounds | stop reasons |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        fraction = "-" if r["final"]["mean_fraction"] is None else f"{r['final']['mean_fraction']:.2f}"
        reasons = ", ".join(f"{k} {v}" for k, v in r["stop_reasons"].items()) or "-"
        lines.append(
            f"| {r['grant']} | {r['finished']}/{r['planned']} | {_rate_cell(r['final'])} | {fraction} | "
            f"{_rate_cell(r['solved'])} | {_spread_cell(r['rounds'])} | {reasons} |"
        )
    lines += [
        "",
        "| grant | tokens/run | total tokens | uncached input | cached input | output | reasoning "
        "| agent s | grade s | cost USD |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        bound, t = "" if r["usage_complete"] else "+", r["tokens"]
        spend = " | ".join(
            f"{t[k]:,}{bound}" for k in ("total", "uncached_input", "cached_input", "output", "reasoning")
        )
        usd = "unknown" if r["cost_usd"] is None else f"{r['cost_usd']:.2f}{bound}"
        grade = "-" if r["grade_s"] is None else f"{r['grade_s']:g}"
        lines.append(
            f"| {r['grant']} | {_spread_cell(r['tokens_per_run'], '{:,.0f}')} | {spend} | {r['agent_s']:g} | "
            f"{grade} | {usd} |"
        )
    lines += ["", "| grant | tool calls | granted, never called |", "|---|---|---|"]
    for r in rows:
        calls = ", ".join(f"{k} {v}" for k, v in r["tool_calls"].items()) or "-"
        lines.append(f"| {r['grant']} | {calls} | {', '.join(r['unused_tools']) or '-'} |")
    if study.full_stages:
        lines += ["", "| grant | repeat | stage | status | commit | objective |", "|---|---:|---|---|---|---:|"]
        for row in rows:
            for run in row["runs"]:
                for stage in run["stages"]:
                    lines.append(f'| {row["grant"]} | {run["repeat"]} | {stage["name"]} | {stage["status"]} | '
                                 f'{stage.get("commit", "")[:12]} | {stage.get("score") or "—"} |')
        pending = [(row["grant"], run) for row in rows for run in row["runs"] if "final_error" in run]
        if pending:
            lines += ["", "### Incomplete held-out evaluation", ""]
            for grant, run in pending:
                error = " ".join(run["final_error"].split())
                lines.append(f"- {grant} repeat {run['repeat']} — {error}")
        timed = [(row["grant"], run["repeat"], run["timed_objective"])
                 for row in rows for run in row["runs"] if "timed_objective" in run]
        if timed:
            lines += ["", "| grant | repeat | metric | target | reached | elapsed seconds |",
                      "|---|---:|---|---:|---|---:|"]
            for grant, repeat, item in timed:
                reached = "yes" if item["reached"] else "censored"
                lines.append(f"| {grant} | {repeat} | {item['metric']} | {item['target']:.6g} | {reached} | {item['seconds']:g} |")
        if pairs:
            lines += ["", f"| repeat | {pairs['first_grant']} | {pairs['second_grant']} | second − first (seconds) |",
                      "|---:|---|---|---:|"]
            for pair in pairs["pairs"]:
                first, second = ("reached" if pair[key]["reached"] else "censored" for key in ("first", "second"))
                delta = pair["second_minus_first_seconds"]
                lines.append(f"| {pair['repeat']} | {first} | {second} | {'—' if delta is None else f'{delta:+g}'} |")
    if any(r["cycles"] for r in rows):
        lines += ["", "| grant | cycles: median [IQR] per grade, tier, fidelity and engine |", "|---|---|"]
        for r in rows:
            cells = "; ".join(f"{k}: {_spread_cell(q, '{:,.0f}')}" for k, q in r["cycles"].items()) or "-"
            lines.append(f"| {r['grant']} | {cells} |")
    lines += ["", "Totals marked + are lower bounds: a turn in that run ended without reporting usage."]
    if feedback:
        lines.append(f"\n{feedback}")
    for key, by_grant in differs.items():
        values = "; ".join(f"{g}: {', '.join(v)}" for g, v in by_grant.items())
        lines.append(f"\n**Warning: {key} differs between runs** ({values}); the configurations are not comparable.")
    if not study.full_stages:
        lines += ["", "![checks passed per round, median across repeats](progress.svg)", ""]
    return "\n".join(lines)


CSV_COLUMNS = (
    "grant", "repeat", "round", "passed", "n_passed", "n_checks", "tier", "input_tokens", "cached_input_tokens",
    "output_tokens", "reasoning_output_tokens", "duration_s", "grade_s", "tool_calls",
)  # fmt: skip


def csv_rows(grant: str, repeat: int, state: RunState) -> list[list[Any]]:
    """One row per round; token cells are empty when the turn reported no usage."""
    rows = []
    for r in state.rounds:
        v, usage = r.verdict_obj, r.usage or {}
        tokens = [usage.get(k, "") for k in CSV_COLUMNS[7:11]]
        calls = json.dumps(r.tool_calls, separators=(",", ":"), sort_keys=True)
        grade = "" if r.grade_s is None else r.grade_s
        rows.append([grant, repeat, r.index, v.passed, v.n_passed, len(v.checks), v.tier or "", *tokens,
                     r.duration_s, grade, calls])  # fmt: skip
    return rows


def progress_svg(progress: dict[str, list[list[int]]], width: int = 560, height: int = 240) -> str:
    """Checks passed per round, one line per arm (median across repeats), drawn in currentColor."""
    medians = {}
    for grant, reps in progress.items():
        depth = max((len(p) for p in reps), default=0)
        medians[grant] = [statistics.median(p[i] for p in reps if len(p) > i) for i in range(depth)]
    left, right, top, bottom = 40, 150, 12, 32
    xmax = max(max((len(m) for m in medians.values()), default=1) - 1, 1)
    ymax = max([1, *(v for m in medians.values() for v in m)])

    def x(i):
        return left + i * (width - left - right) / xmax

    def y(v):
        return height - bottom - v * (height - top - bottom) / ymax

    dashes = ("", "6 3", "2 3", "8 3 2 3", "1 4")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'font-family="sans-serif" font-size="11">',
        # currentColor follows the page when inlined; as an <img> it follows the reader's theme.
        "<style>svg{color:#222}@media (prefers-color-scheme:dark){svg{color:#ddd}}</style>",
        f'<path d="M{left} {top}V{y(0)}H{x(xmax)}" stroke="currentColor" fill="none"/>',
        '<g fill="currentColor">',
        f'<text x="{left - 6}" y="{y(ymax) + 4}" text-anchor="end">{ymax:g}</text>',
        f'<text x="{left - 6}" y="{y(0) + 4}" text-anchor="end">0</text>',
        f'<text x="{left}" y="{height - 16}">round 0</text>',
        f'<text x="{x(xmax)}" y="{height - 16}" text-anchor="end">round {xmax}</text>',
        f'<text x="{(left + x(xmax)) / 2}" y="{height - 3}" text-anchor="middle">checks passed (median)</text>',
        "</g>",
    ]
    for k, (grant, points) in enumerate(medians.items()):
        dash = f' stroke-dasharray="{dashes[k % len(dashes)]}"' if k % len(dashes) else ""
        opacity = 1 if k < len(dashes) else 0.5
        line = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(points))
        ly = top + 6 + 16 * k
        parts += [
            f'<g stroke="currentColor" fill="none" stroke-width="1.6" opacity="{opacity}"{dash}>',
            f'<polyline points="{line}"/>' if points else "",
            *(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="2" fill="currentColor"/>' for i, v in enumerate(points)),
            f'<line x1="{width - right + 12}" y1="{ly}" x2="{width - right + 36}" y2="{ly}"/>',
            "</g>",
            f'<text x="{width - right + 42}" y="{ly + 4}" fill="currentColor">{escape(grant)}</text>',
        ]
    return "\n".join([*parts, "</svg>", ""])
