"""Stages: one run as a sequence of stages, each a few generations of parallel arms seeded from the incumbent.

A run config with ``"stages"`` runs them in order (``merlin agent run run.json``). Everything outside
``stages`` is the base every stage starts from; a stage chooses its tiers from ``grader.tiers`` and
overrides the rest::

    "stages": [
      {"name": "functional", "tiers": ["format", "probe"], "budget": {"max_rounds": 6}},
      {"name": "performance", "tiers": ["format", "probe", "perf"],
       "objective": {"tier": "perf", "metric": "speedup", "min_gain": 0.02},
       "arms": 3, "generations": 2, "focus": ["tiling", "fusion", "scheduling"],
       "experiment": {"feedback_level": "performance"}, "confirm": ["rtl"], "repair": {"max_rounds": 2}},
      {"name": "full-model", "tiers": ["format", "probe", "perf", "whole-model", "sections", "estimate"],
       "objective": {"tier": "perf"}, "confirm": ["fpga"]}
    ]

Stage fields: ``name`` (a plain tag name), ``tiers`` (grader tier names; the gating ones gate, measure
tiers score), ``objective`` (as the top-level one; none: the stage stops passing), ``confirm`` (tier
names run once on the stage winner), ``arms`` and ``generations`` (default 1), ``focus`` (one line per
arm, added to its brief), ``grader`` (``background``, ``lanes``, ``ahead``, ``snapshot``),
``experiment`` (``level``, ``with``, ``without``, ``feedback``, ``feedback_level``), ``budget``
(fields of :class:`merlin.agent.config.Budget`), ``repair`` (the repair run's budget overrides,
default ``{"max_rounds": 2}``; ``false``: no repair), ``integration`` (default true when ``arms > 1``: a short run of at most 2 rounds;
an object instead overrides the integration run's budget) and ``goal`` (a sentence for the brief).

A stage's gating tiers must include every earlier stage's gating tiers: what an earlier stage
achieved becomes a regression gate. A tier marked ``"exclusive"`` (an FPGA) may only be a
``confirm`` tier, never graded in the loop, and runs at most once per stage.

How a stage runs:

1. **Generations.** Each generation runs ``arms`` agent runs in parallel processes (the study's
   fan-out, :func:`merlin.agent.study.in_processes`), each seeded from the incumbent, with the stage
   brief (``prompts/turns/stage.md``) in every round's brief.
2. **Selection.** Every arm's best version (its released version) and the incumbent are graded
   together on the stage's gating and measure tiers: the same programs (``MERLIN_EVAL_SEED``, one
   seed per stage), the same baseline (``MERLIN_BASELINE``, the stage's seed) and one CPU pool at
   ``GRADE``. :func:`select` picks the winner among those that pass every gate.
3. **Integration.** With several arms, ONE more run, seeded from the winner, whose brief points at
   the losing arms' ``REPORT.md`` and ``NOTES.md``; its result replaces the winner only if it passes
   every gate and beats it (by ``objective.min_gain``).
4. **Confirm.** After the last generation, the ``confirm`` tiers grade the stage winner once.
5. **Repair or fallback.** A winner that fails confirm gets a short repair run seeded from it (no
   objective in its decisions, the objective in its brief, the regressions listed). Its result is kept
   if it passes the gates and confirm; otherwise the next-best passing version that passes confirm,
   otherwise the stage's seed.
6. **Tag.** The stage's result is tagged with the stage name in ``<run_dir>/oot.git`` and becomes
   the next stage's seed.

Everything lands under ``<run_dir>``: ``stages.json`` (the driver's state and report),
``oot.git`` (the incumbents, with one tag per stage), and ``stages/<stage>/gen-<g>/arm-<k>``,
``.../integration``, ``stages/<stage>/repair`` (agent run directories), ``stages/<stage>/grades``
(selection verdicts by commit) and ``stages/<stage>/confirm``. Starting again with ``--resume``
skips finished stages, steps and arms, and resumes interrupted arms with the architect's own resume.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import shutil
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from merlin.agent import prompts
from merlin.agent.architect import Architect, RunError, hidden_paths
from merlin.agent.codex.transcript import clip, write_json
from merlin.agent.config import (
    _STAGE,
    FEEDBACK_LEVELS,
    Budget,
    ConfigError,
    GradeTier,
    Objective,
    RunConfig,
    Seed,
    _objective,
)
from merlin.agent.nodes import cpu
from merlin.agent.nodes.steps.decide import StopReason, improves, on_shared_programs
from merlin.agent.nodes.steps.grade import Ladder, Verdict, ladder_from_tiers
from merlin.agent.state import STATE_FILE, RunState
from merlin.agent.study import Job, in_processes
from merlin.common import cpu_pool, disk
from merlin.common import experiment as experiment_record
from merlin.oot.repository import versions

log = logging.getLogger("merlin.agent")

STAGES_FILE = "stages.json"
# A stage that reached one of these is not run again.
FINISHED = ("done", "fallback", "failed")
FIELDS = ("name", "tiers", "objective", "confirm", "arms", "generations", "focus", "grader", "experiment", "budget",
          "repair", "integration", "goal")  # fmt: skip
GRADER_FIELDS = ("background", "lanes", "ahead", "snapshot")
EXPERIMENT_FIELDS = ("level", "with", "without", "feedback", "feedback_level")
DEFAULT_REPAIR = {"max_rounds": 2}
MAX_REGRESSED = 12
MAX_PROGRAMS = 12


@dataclass(frozen=True)
class Stage:
    name: str
    tiers: tuple[str, ...]
    objective: Objective | None = None
    confirm: tuple[str, ...] = ()
    arms: int = 1
    generations: int = 1
    focus: tuple[str, ...] = ()
    grader: Mapping[str, Any] = field(default_factory=dict)
    experiment: Mapping[str, Any] = field(default_factory=dict)
    budget: Mapping[str, Any] = field(default_factory=dict)
    # Budget overrides of the repair run; None: no repair.
    repair: Mapping[str, Any] | None = field(default_factory=lambda: dict(DEFAULT_REPAIR))
    # Budget overrides of the integration run; None: no integration round.
    integration: Mapping[str, Any] | None = None
    goal: str | None = None


@dataclass(frozen=True)
class Plan:
    """The base config every stage starts from, and the stages."""

    base: RunConfig
    stages: tuple[Stage, ...]

    @property
    def run_dir(self) -> Path:
        return self.base.run_dir

    def tier(self, name: str) -> GradeTier:
        return next(t for t in self.base.tiers if t.name == name)

    def gates(self, stage: Stage) -> list[str]:
        """The stage's gating tiers, in the grader's order: those of its tiers that are not final, advisory or measure."""
        return [t.name for t in self.base.tiers if t.name in stage.tiers and not _role(t)]

    def regression_gates(self, stage: Stage) -> list[str]:
        """The gates an earlier stage already had: what the incumbent achieved and must keep."""
        earlier = self.stages[: self.stages.index(stage)]
        return list(dict.fromkeys(g for s in earlier for g in self.gates(s)))


def _role(tier: GradeTier) -> str | None:
    return "final" if tier.final else "advisory" if tier.advisory else "measure" if tier.measure else None


# ---- the config ---------------------------------------------------------------------------------------


def declared(path: Path) -> bool:
    """Whether the run config at ``path`` has a ``stages`` section."""
    try:
        return "stages" in json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return False


def load(path: Path, base: RunConfig) -> Plan:
    """The stages of the run config at ``path``, on ``base`` (that config, as loaded and overridden)."""
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    if base.objective is not None or base.stage is not None:
        raise ConfigError("a config with stages sets objective per stage, and tags each stage by its name: "
                          "remove the top-level objective and stage")  # fmt: skip
    items = raw.get("stages")
    if not isinstance(items, list) or not items:
        raise ConfigError("stages must be a list of at least one stage")
    stages = tuple(_stage(item, i, base) for i, item in enumerate(items))
    plan = Plan(base, stages)
    validate(plan)
    return plan


def _stage(data: Any, index: int, base: RunConfig) -> Stage:
    if not isinstance(data, dict):
        raise ConfigError(f"stages[{index}] must be an object")
    name = str(data.get("name", ""))
    where = f"stage {name!r}" if name else f"stages[{index}]"
    unknown = set(data) - set(FIELDS)
    if unknown:
        raise ConfigError(f"{where}: unknown fields {', '.join(sorted(unknown))}; known: {', '.join(FIELDS)}")
    if not _STAGE.fullmatch(name) or name.startswith("version-"):
        raise ConfigError(f"{where}: name must be a plain tag name (letters, digits, '.', '_', '-') not starting "
                          "with version-")  # fmt: skip
    tiers = _names(data.get("tiers"), f"{where}: tiers")
    if not tiers:
        raise ConfigError(f"{where}: tiers must name the grader tiers the stage grades with")
    confirm = _names(data.get("confirm", []), f"{where}: confirm")
    known = {t.name for t in base.tiers}
    missing = [n for n in (*tiers, *confirm) if n not in known]
    if missing:
        raise ConfigError(f"{where}: {missing} name no grader tier; known: {', '.join(sorted(known))}")
    arms, generations = _count(data.get("arms", 1), f"{where}: arms"), _count(data.get("generations", 1),
                                                                               f"{where}: generations")  # fmt: skip
    focus = data.get("focus", [])
    if not isinstance(focus, list) or not all(isinstance(f, str) for f in focus) or len(focus) not in (0, arms):
        raise ConfigError(f"{where}: focus must be a list of {arms} line{'s' if arms > 1 else ''}, one per arm")
    overrides = {}
    for key, allowed in (("grader", GRADER_FIELDS), ("experiment", EXPERIMENT_FIELDS),
                         ("budget", Budget.__dataclass_fields__)):  # fmt: skip
        value = data.get(key, {})
        if not isinstance(value, dict) or set(value) - set(allowed):
            raise ConfigError(f"{where}: {key} must be an object with fields among {', '.join(allowed)}")
        overrides[key] = dict(value)
    repair = data.get("repair", DEFAULT_REPAIR)
    integration = data.get("integration", arms > 1)
    for key, value in (("repair", repair), ("integration", integration)):
        if not isinstance(value, (bool, dict)) or (isinstance(value, dict) and set(value) - set(Budget.__dataclass_fields__)):
            raise ConfigError(f"{where}: {key} must be true, false or an object of budget fields")
    if integration is not False and arms == 1:
        raise ConfigError(f"{where}: integration combines the arms of a generation; it needs arms > 1")
    try:
        objective = _objective(data.get("objective"))
    except ConfigError as exc:
        raise ConfigError(f"{where}: {exc}") from None
    return Stage(
        name=name, tiers=tiers, objective=objective, confirm=confirm, arms=arms, generations=generations,
        focus=tuple(focus), grader=overrides["grader"], experiment=overrides["experiment"],
        budget=overrides["budget"],
        repair=None if repair is False else dict(DEFAULT_REPAIR if repair is True else repair),
        integration=None if integration is False else ({"max_rounds": 2} if integration is True else dict(integration)),
        goal=None if data.get("goal") is None else str(data["goal"]),
    )  # fmt: skip


def _names(value: Any, what: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{what} must be a list of tier names")
    if len(set(value)) != len(value):
        raise ConfigError(f"{what} names a tier twice")
    return tuple(value)


def _count(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{what} must be a whole number of at least 1")
    return value


def validate(plan: Plan) -> None:
    """Names unique; exclusive tiers only in confirm; gates only grow; every stage's run config valid."""
    names = [s.name for s in plan.stages]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ConfigError(f"stages {twice} are named twice")
    for stage in plan.stages:
        exclusive = [n for n in stage.tiers if plan.tier(n).exclusive]
        if exclusive:
            raise ConfigError(
                f"stage {stage.name!r}: {exclusive} are exclusive tiers (e.g. an FPGA): they may only confirm a "
                "stage's winner, never grade rounds; move them to confirm"
            )
        gates = set(plan.gates(stage))
        for earlier in plan.stages[: plan.stages.index(stage)]:
            lost = [g for g in plan.gates(earlier) if g not in gates]
            if lost:
                raise ConfigError(
                    f"stage {stage.name!r} drops gating tiers {lost} of the earlier stage {earlier.name!r}: a later "
                    "stage's gates must include every earlier stage's gates, which become its regression gates; "
                    f"add them to {stage.name!r}'s tiers"
                )
        try:
            stage_config(plan, stage, plan.run_dir / "_plan", seed=None).validate()
        except ConfigError as exc:
            raise ConfigError(f"stage {stage.name!r}: {exc}") from None


def stage_config(
    plan: Plan,
    stage: Stage,
    run_dir: Path,
    *,
    seed: Seed | None,
    brief: str | None = None,
    budget: Mapping[str, Any] | None = None,
    objective: bool = True,
) -> RunConfig:
    """One run of ``stage`` in ``run_dir``, built from the base as :func:`merlin.agent.study.arm_config` does.

    ``seed``: the incumbent it continues (None: the base's template or scaffold). ``budget`` overrides the
    stage's budget (repair, integration); ``objective=False`` drops the stage's objective from decisions.
    """
    base = plan.base
    e, o = base.experiment, stage.experiment
    experiment = dataclasses.replace(
        e,
        level=int(o.get("level", e.level)),
        add=tuple(str(t) for t in o.get("with", e.add)),
        drop=tuple(str(t) for t in o.get("without", e.drop)),
        feedback=tuple(str(f) for f in o.get("feedback", e.feedback)),
        feedback_level=str(o.get("feedback_level", e.feedback_level)),
    )
    g = stage.grader
    grading = dataclasses.replace(base.grading, **{k: (bool(v) if k == "background" else int(v))
                                                   for k, v in g.items() if k != "snapshot"})  # fmt: skip
    config = dataclasses.replace(
        base,
        run_dir=run_dir,
        workspace=run_dir / "workspace",
        tiers=tuple(t for t in base.tiers if t.name in stage.tiers),
        experiment=experiment,
        grading=grading,
        snapshot=bool(g.get("snapshot", base.snapshot)),
        budget=dataclasses.replace(base.budget, **{**stage.budget, **(budget or {})}),
        objective=stage.objective if objective else None,
        stage=None,
        stage_brief=brief,
    )
    if seed is not None:
        config = dataclasses.replace(config, seed=seed, workspace_template=None)
    return config


# ---- selection ----------------------------------------------------------------------------------------


def metric(verdict: Verdict, objective: Objective | None) -> float | None:
    """``objective.metric`` as ``objective.tier`` measured it, when it is a finite number."""
    if objective is None:
        return None
    value = ((verdict.measured.get(objective.tier) or {}).get("metrics") or {}).get(objective.metric)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def grade_error(verdict: Verdict, objective: Objective | None) -> str | None:
    """Why a grade says nothing about the version: a grader error, or the objective's measure tier failing to run."""
    if verdict.error:
        return verdict.error
    if objective is not None and verdict.passed:
        return (verdict.measured.get(objective.tier) or {}).get("error")
    return None


def failed_gates(verdict: Verdict, gates: Sequence[str]) -> list[str]:
    """The gates ``verdict`` fails: the tiers with failing checks, else the one after the last it passed."""
    if verdict.error:
        return list(gates)
    if verdict.passed:
        return []
    failing = {c.name.split("/", 1)[0] for c in verdict.failing()}
    named = [g for g in gates if g in failing]
    if named:
        return named
    reached = list(gates).index(verdict.tier) + 1 if verdict.tier in gates else 0
    return list(gates[reached : reached + 1]) or list(gates)


def select(grades: Mapping[str, Verdict], gates: Sequence[str], objective: Objective | None) -> dict[str, Any]:
    """The winner among the versions that pass every gate, every version ranked, and why.

    The contract of ``merlin.oot.grading.versions.select`` (graded versions, gates, metric): versions that
    pass every gate rank first, by the objective's metric (higher is better; one without it after those
    with it), then by checks passed; failing versions follow, by checks passed. Ties keep the given order.
    ``winner`` is the first passing version, or None when none passes. When the passing versions timed
    different programs, their speedups are compared on the programs all of them timed
    (:func:`~merlin.agent.nodes.steps.decide.on_shared_programs`), and ``shared_programs`` says how many.
    """
    rows = []
    for order, (label, v) in enumerate(grades.items()):
        lost = failed_gates(v, gates)
        value = metric(v, objective)
        rows.append((label, not lost and not v.error, value, v, lost, order))
    shared = None
    if objective is not None:
        values, shared = on_shared_programs([r[2] if r[1] else None for r in rows], [r[3] for r in rows], objective)
        rows = [(r[0], r[1], values[i] if r[1] else r[2], *r[3:]) for i, r in enumerate(rows)]

    def key(row):
        _, passed, value, v, _, order = row
        return (not passed, value is None, -(value or 0.0), -v.n_passed, -(v.score or 0.0), order)

    rows.sort(key=key)
    passing = [r for r in rows if r[1]]
    winner = passing[0] if passing else None
    reasons = {}
    name = objective.metric if objective else None
    for label, passed, value, v, lost, _ in rows:
        if v.error:
            reasons[label] = f"grader error: {clip(v.error, 200)}"
        elif not passed:
            reasons[label] = f"fails gate{'s' if len(lost) > 1 else ''} {', '.join(lost)}"
        elif label == winner[0]:
            reasons[label] = "passes every gate" + (f"; best {name} {value:.4g}" if value is not None else "")
            if shared is not None:
                reasons[label] += f" on the {shared} programs every passing version timed"
        elif objective is None:
            reasons[label] = f"passes every gate; ranked after {winner[0]} ({v.n_passed} checks pass)"
        else:
            said = f"{name} {value:.4g}" if value is not None else f"no {name}"
            reasons[label] = f"passes every gate; {said}, below {winner[0]}"
    return {
        "winner": winner[0] if winner else None,
        "ranked": [r[0] for r in rows],
        "passed": {r[0]: r[1] for r in rows},
        "scores": {r[0]: r[2] for r in rows},
        "checks": {r[0]: f"{r[3].n_passed}/{len(r[3].checks)}" for r in rows},
        "reasons": reasons,
        **({"shared_programs": shared} if shared is not None else {}),
    }


def beats(new: Verdict, old: Verdict | None, gates: Sequence[str], objective: Objective | None) -> bool:
    """Whether ``new`` passes every gate and is better than ``old`` (by ``min_gain`` with an objective)."""
    if new.error or failed_gates(new, gates):
        return False
    if old is None or old.error or failed_gates(old, gates):
        return True
    if objective is None:
        return new.progress_key() > old.progress_key()
    (value, best), _ = on_shared_programs([metric(new, objective), metric(old, objective)], [new, old], objective)
    return value is not None and (best is None or (value > best and improves(value, best, objective.min_gain)))


# ---- the driver ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """A version of the compiler: ``commit`` in the history of ``source`` (a run directory with ``oot.git``)."""

    label: str
    source: str
    commit: str

    @property
    def spec(self) -> str:
        return f"{self.source}@{self.commit}"

    def to_dict(self) -> dict[str, str]:
        return {"label": self.label, "source": self.source, "commit": self.commit, "spec": self.spec}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> Candidate | None:
        return None if not data else cls(str(data["label"]), str(data["source"]), str(data["commit"]))

    def relabel(self, label: str) -> Candidate:
        return dataclasses.replace(self, label=label)


def run_status(run_dir: Path) -> str:
    """``new``, ``resume`` (interrupted, resumable) or ``done``, as a study plans its runs."""
    if not (run_dir / STATE_FILE).is_file():
        return "new"
    reason = RunState.load(run_dir).stop_reason
    return "done" if reason and not StopReason(reason).resumable else "resume"


def released(run_dir: Path, label: str) -> Candidate | None:
    """The version a finished run released (its best round), or None."""
    if not (run_dir / STATE_FILE).is_file():
        return None
    state = RunState.load(run_dir)
    return Candidate(label, str(run_dir), state.versions[-1]["commit"]) if state.versions else None


def _run_arm(config: RunConfig, resume: bool, extra_deny: list[Path], architect) -> None:
    """One agent run of a stage (in this process or a spawned one)."""
    architect(config, extra_deny=extra_deny).run(resume=resume)


class StageDriver:
    """Run a :class:`Plan`'s stages in ``plan.run_dir``, recording every step in ``stages.json``.

    ``architect`` builds each agent run (``architect(config, extra_deny=...)``), as in a study; it must be
    picklable when arms run in processes. ``parallel`` bounds the arms running at once (default: all of a
    generation's arms).
    """

    def __init__(self, plan: Plan, *, architect=None, parallel: int | None = None):
        self.plan, self.architect, self.parallel = plan, architect or Architect, parallel
        self.top = plan.run_dir
        self.history = self.top / "oot.git"
        self.path = self.top / STAGES_FILE
        self.record: dict[str, Any] = {}

    # ---- the run ----------------------------------------------------------------------------------

    def run(self, *, resume: bool = False, only: str | None = None) -> str:
        """Run (or resume) every stage, or only stage ``only``; return ``done``, ``failed`` or ``interrupted``."""
        names = [s.name for s in self.plan.stages]
        if only is not None and only not in names:
            raise RunError(f"no stage {only!r}; the config's stages are {', '.join(names)}")
        self._open(resume, only)
        base = self.plan.base
        with experiment_record.recording(self.top, base.source) as outcome:
            status = self._stages(only)
            if status == "done" and all(st["status"] in FINISHED for st in self.record["stages"]):
                self._held_out()
            self.record["status"] = status
            self._save()
            outcome.update(status="interrupted" if status == "interrupted" else "done", compress=False,
                           detail=f"stages {status}")  # fmt: skip
        log.info("stages %s; see %s", status, self.path)
        return status

    def _open(self, resume: bool, only: str | None) -> None:
        try:
            disk.guard(self.top, what=f"staged run {self.plan.base.name}")
        except disk.DiskFull as exc:
            raise RunError(str(exc)) from None
        if (self.top / STATE_FILE).is_file():
            raise RunError(f"{self.top} holds a run without stages; choose another run directory")
        names = [s.name for s in self.plan.stages]
        if self.path.is_file():
            if not resume and only is None:
                raise RunError(f"{self.top} already holds a staged run; pass --resume or choose another run directory")
            self.record = json.loads(self.path.read_text())
            recorded = [s["name"] for s in self.record["stages"]]
            if recorded != names:
                raise RunError(f"the config's stages ({', '.join(names)}) differ from the run's ({', '.join(recorded)})")
            return
        if resume and only is None:
            raise RunError(f"nothing to resume in {self.top}")
        self.top.mkdir(parents=True, exist_ok=True)
        base = self.plan.base
        self.record = {"name": base.name, "config": str(base.source) if base.source else None,
                       "run_dir": str(self.top), "status": "running",
                       "stages": [{"name": s.name, "status": "pending", "plan": self._described(s)}
                                  for s in self.plan.stages]}  # fmt: skip
        self._save()

    def _save(self) -> None:
        write_json(self.path, self.record)

    def _described(self, stage: Stage) -> dict[str, Any]:
        """What the config asked of a stage, for the record."""
        o = stage.objective
        return {"tiers": list(stage.tiers), "confirm": list(stage.confirm), "arms": stage.arms,
                "generations": stage.generations, "objective": dataclasses.asdict(o) if o else None,
                "repair": stage.repair, "integration": stage.integration}  # fmt: skip

    def _stages(self, only: str | None) -> str:
        incumbent = self._start()
        for stage, st in zip(self.plan.stages, self.record["stages"], strict=True):
            if st["status"] in FINISHED:
                if st["status"] == "failed":
                    return "failed"
                incumbent = Candidate.from_dict(st["incumbent"])
                if only == stage.name:
                    log.info("stage %s already finished (%s)", stage.name, st["status"])
                    return "done"
                continue
            if only is not None and only != stage.name:
                raise RunError(f"stage {only!r} starts from stage {stage.name!r}'s result; run {stage.name!r} first")
            log.info("stage %s: from %s", stage.name, incumbent.spec if incumbent else "an empty compiler")
            status = self._stage(stage, st, incumbent)
            self._save()
            if status in ("interrupted", "failed"):
                return status
            incumbent = Candidate.from_dict(st["incumbent"])
            if only is not None:
                return "done"
        return "done"

    def _held_out(self) -> None:
        """The base config's final tiers that no stage confirms, once, on the run's result (``final`` in stages.json).

        They are the held-out checks: graded as a final tier is in a run without stages (``MERLIN_FINAL=1``,
        the evaluation seed), every one of them, and they decide nothing: no stage, tag or fallback reads them.
        A grader error is recorded and graded again on ``--resume``.
        """
        confirmed = {n for s in self.plan.stages for n in s.confirm}
        tiers = [t for t in self.plan.base.tiers if t.final and t.name not in confirmed]
        result = Candidate.from_dict(self.record.get("incumbent"))
        if not tiers or result is None or (self.record.get("final") or {}).get("commit") == result.commit:
            return
        last, st = self.plan.stages[-1], self.record["stages"][-1]
        verdict = self._grade(self._ladder(last, st, tiers, complete=True), result, self.top / "final")
        write_json(self.top / "final" / f"{result.commit}.json", verdict.to_dict())
        if verdict.error:
            self.record["final_error"] = clip(verdict.error, 2000)
            log.error("held-out tiers could not be graded: %s", clip(verdict.error, 300))
            return
        self.record.pop("final_error", None)
        self.record["final"] = {
            "commit": result.commit, "tiers": [t.name for t in tiers], "passed": verdict.passed,
            "checks": f"{verdict.n_passed}/{len(verdict.checks)}", "summary": clip(verdict.summary, 2000),
            "failing": [{"name": c.name, "detail": clip(c.detail, 600)} for c in verdict.failing()][:MAX_REGRESSED],
            "seed": self.plan.base.eval_seed}  # fmt: skip
        log.info("held-out tiers on the result %s: %s", result.commit[:12], "passed" if verdict.passed else "FAILED")

    def _start(self) -> Candidate | None:
        """The first stage's seed: the base config's seed, written into the run's history; else None."""
        if "start" in self.record:
            return Candidate.from_dict(self.record["start"])
        seed = self.plan.base.seed
        start = None
        if seed is not None:
            versions.init(self.history, seed=seed.source)
            ref = seed.ref or (versions.versions(self.history) or ["HEAD"])[-1]
            commit = versions.head(self.history, f"{ref}^{{commit}}")
            versions.git(self.history, "update-ref", "refs/heads/main", commit)
            start = Candidate("seed", str(self.top), commit)
        self.record["start"] = start.to_dict() if start else None
        self._save()
        return start

    # ---- one stage --------------------------------------------------------------------------------

    def _dir(self, stage: Stage) -> Path:
        return self.top / "stages" / stage.name

    def _stage(self, stage: Stage, st: dict, seed: Candidate | None) -> str:
        st.update(status="running")
        st.setdefault("seed", seed.to_dict() if seed else None)
        st.setdefault("gates", self.plan.gates(stage))
        st.setdefault("regression_gates", self.plan.regression_gates(stage))
        st.setdefault("confirm_tiers", list(stage.confirm))
        st.setdefault("select_seed", _select_seed(self.plan.base.name, stage.name))
        if seed is not None:
            self._grades(stage, st, [seed.relabel("seed")])  # the brief's incumbent scores; selection reuses it
        current = seed
        generations = st.setdefault("generations", [])
        for g in range(stage.generations):
            if g == len(generations):
                generations.append({"index": g, "seed": current.to_dict() if current else None})
            gen = generations[g]
            if "result" not in gen:
                status = self._generation(stage, st, gen, current)
                self._save()
                if status == "interrupted":
                    st["status"] = "interrupted"
                    return status
            current = Candidate.from_dict(gen["result"]) or current
        winner = next((Candidate.from_dict(gen["result"]) for gen in reversed(generations) if gen["result"]), None)
        status = self._finish(stage, st, seed, winner)
        if status == "interrupted":
            st["status"] = "interrupted"
        else:
            shutil.rmtree(self._dir(stage) / "baseline", ignore_errors=True)
        return status

    def _generation(self, stage: Stage, st: dict, gen: dict, seed: Candidate | None) -> str:
        g = gen["index"]
        gen_dir = self._dir(stage) / f"gen-{g}"
        arm_dirs = [gen_dir / f"arm-{k}" for k in range(stage.arms)]
        gen.setdefault("arms", [{"arm": k, "run_dir": str(d), "focus": stage.focus[k] if stage.focus else None}
                                for k, d in enumerate(arm_dirs)])  # fmt: skip
        jobs = []
        for k, run_dir in enumerate(arm_dirs):
            status = run_status(run_dir)
            if status == "done":
                continue
            brief = self._brief(stage, st, seed, generation=g, arm=k)
            config = stage_config(self.plan, stage, run_dir, seed=self._seed(seed), brief=brief)
            deny = self._others(run_dir, planned=arm_dirs)
            jobs.append(Job(f"{stage.name} gen {g} arm {k}", run_dir, status, _run_arm,
                            (config, status == "resume", deny, self.architect)))  # fmt: skip
        failed = self._launch(jobs, min(self.parallel or stage.arms, stage.arms))
        for arm, run_dir in zip(gen["arms"], arm_dirs, strict=True):
            arm.update(self._outcome(run_dir, f"arm-{arm['arm']}"))
        for job, why in failed:
            log.error("%s failed: %s", job.name, why)
            next(a for a in gen["arms"] if a["run_dir"] == str(job.run_dir))["error"] = why
        if any(a["status"] != "done" for a in gen["arms"]):
            log.error("stage %s gen %d: an arm did not finish; starting again with --resume resumes it", stage.name, g)
            return "interrupted"
        # Selection: every arm's released version and the incumbent, graded together.
        if "selection" not in gen:
            candidates = [Candidate.from_dict(a["version"]) for a in gen["arms"] if a.get("version")]
            if seed is not None:
                candidates.append(seed.relabel("incumbent"))
            grades = self._grades(stage, st, candidates)
            if self._grader_error(stage, grades):
                return "interrupted"
            gen["candidates"] = {c.label: c.to_dict() for c in candidates}
            gen["selection"] = select(grades, st["gates"], stage.objective)
            log.info("stage %s gen %d: winner %s", stage.name, g, gen["selection"]["winner"] or "none (no version "
                     "passes every gate)")  # fmt: skip
            self._save()
        label = gen["selection"]["winner"]
        winner = Candidate.from_dict(gen["candidates"][label]) if label else None
        if winner is not None:
            self._adopt(winner)
            if stage.integration is not None and stage.arms > 1:
                integrated = self._integration(stage, st, gen, gen_dir, winner)
                if integrated == "interrupted":
                    return "interrupted"
                winner = integrated or winner
        gen["result"] = winner.to_dict() if winner else None
        return "done"

    def _integration(self, stage: Stage, st: dict, gen: dict, gen_dir: Path, winner: Candidate):
        """ONE run seeded from the winner, told to combine the losing arms' ideas; its result if it beats the winner."""
        record = gen.setdefault("integration", {})
        if "kept" in record:
            return Candidate.from_dict(record["result"]) if record["kept"] else None
        losers = [Candidate.from_dict(a["version"]) for a in gen["arms"] if a.get("version")]
        losers = [c for c in losers if c.label != winner.label]
        if not losers:
            record.update(kept=False, reason="no losing arm released a version", result=None)
            return None
        run_dir = gen_dir / "integration"
        notes = self._loser_notes(gen_dir / "losers", losers)
        record.update(run_dir=str(run_dir), seed=winner.to_dict(), losers={k: [str(p) for p in v]
                                                                           for k, v in notes.items()})  # fmt: skip
        status = run_status(run_dir)
        if status != "done":
            brief = self._brief(stage, st, winner, generation=gen["index"], integration=notes, budget=stage.integration)
            config = stage_config(self.plan, stage, run_dir, seed=self._seed(winner), brief=brief,
                                  budget=stage.integration)  # fmt: skip
            deny = self._others(run_dir, keep=[gen_dir / "losers"])
            failed = self._launch([Job(f"{stage.name} gen {gen['index']} integration", run_dir, status, _run_arm,
                                       (config, status == "resume", deny, self.architect))], 1)  # fmt: skip
            record.update(self._outcome(run_dir, "integration"))
            if failed or record["status"] != "done":
                record["error"] = failed[0][1] if failed else None
                return "interrupted"
        record.update(self._outcome(run_dir, "integration"))
        result = Candidate.from_dict(record.get("version"))
        if result is None:
            record.update(kept=False, reason="the integration run released no version", result=None)
            return None
        grades = self._grades(stage, st, [result, winner])
        if self._grader_error(stage, grades):
            return "interrupted"
        kept = beats(grades[result.label], grades[winner.label], st["gates"], stage.objective)
        score = metric(grades[result.label], stage.objective)
        record.update(
            kept=kept, result=result.to_dict() if kept else None, score=score,
            passed=not failed_gates(grades[result.label], st["gates"]),
            reason="passes every gate and beats the winner" if kept else
            "kept the winner: " + _short_of(grades[result.label], grades[winner.label], st["gates"], stage.objective),
        )  # fmt: skip
        log.info("stage %s gen %d: integration %s", stage.name, gen["index"], "kept" if kept else "discarded")
        if kept:
            self._adopt(result)
            return result
        return None

    def _finish(self, stage: Stage, st: dict, seed: Candidate | None, winner: Candidate | None) -> str:
        """Confirm the stage winner; repair or fall back when it fails; tag the result with the stage name."""
        st["winner"] = winner.to_dict() if winner else None
        final, outcome = None, None
        if winner is None:
            st["fallbacks"] = [{"label": "seed", "reason": "no version passed every gate"}] if seed else []
            final, outcome = seed, "seed" if seed else None
        else:
            confirm = self._confirm(stage, st, winner, "winner")
            if confirm is None:
                return "interrupted"
            if confirm["passed"]:
                final, outcome = winner, "winner"
            else:
                final, outcome = self._repair(stage, st, winner, confirm)
                if final == "interrupted":
                    return "interrupted"
                if final is None:
                    final, outcome = self._fallback(stage, st, winner, seed)
                    if final == "interrupted":
                        return "interrupted"
        st["outcome"] = outcome
        if final is None:
            st.update(status="failed", incumbent=None)
            log.error("stage %s failed: no version passes its gates and there is no seed to keep", stage.name)
            return "failed"
        commit = self._adopt(final)
        message = f"{self.plan.base.name} stage {stage.name}: {outcome} {final.label}"
        versions.tag(self.history, stage.name, message, ref=commit)
        grade = self._stored(stage, final.commit)
        measured = {t: (v.get("metrics") or {}) for t, v in grade.measured.items()} if grade else {}
        st.update(status="done" if outcome in ("winner", "repair") else "fallback", incumbent=final.to_dict(),
                  tag=stage.name, commit=commit, score=metric(grade, stage.objective) if grade else None,
                  measured=measured)  # fmt: skip
        self.record["incumbent"] = final.to_dict()
        log.info("stage %s: %s (%s), tagged %s at %s", stage.name, st["status"], outcome, stage.name, commit[:12])
        return st["status"]

    def _repair(self, stage: Stage, st: dict, winner: Candidate, confirm: dict):
        """A short functional-style run from the regressed winner; its result if it passes the gates and confirm."""
        if stage.repair is None:
            st["repair"] = {"skipped": "repair is off for this stage"}
            return None, None
        record = st.setdefault("repair", {})
        if "kept" in record:
            return (Candidate.from_dict(record["result"]), "repair") if record["kept"] else (None, None)
        run_dir = self._dir(stage) / "repair"
        record.update(run_dir=str(run_dir), seed=winner.to_dict(), regressed=confirm["failing"])
        status = run_status(run_dir)
        if status != "done":
            self._adopt(winner)
            brief = self._brief(stage, st, winner, repair=confirm, budget=stage.repair)
            config = stage_config(self.plan, stage, run_dir, seed=self._seed(winner), brief=brief,
                                  budget=stage.repair, objective=False)  # fmt: skip
            failed = self._launch([Job(f"{stage.name} repair", run_dir, status, _run_arm,
                                       (config, status == "resume", self._others(run_dir), self.architect))], 1)  # fmt: skip
            record.update(self._outcome(run_dir, "repair"))
            if failed or record["status"] != "done":
                record["error"] = failed[0][1] if failed else None
                return "interrupted", None
        record.update(self._outcome(run_dir, "repair"))
        result = Candidate.from_dict(record.get("version"))
        if result is None:
            record.update(kept=False, reason="the repair run released no version", result=None)
            return None, None
        grades = self._grades(stage, st, [result])
        if self._grader_error(stage, grades):
            return "interrupted", None
        lost = failed_gates(grades[result.label], st["gates"])
        if lost:
            record.update(kept=False, reason=f"fails gates {', '.join(lost)}", result=None)
            return None, None
        again = self._confirm(stage, st, result, "repair")
        if again is None:
            return "interrupted", None
        record.update(kept=again["passed"], result=result.to_dict() if again["passed"] else None,
                      reason="passes the gates and confirm" if again["passed"] else "fails confirm")  # fmt: skip
        return (result, "repair") if again["passed"] else (None, None)

    def _fallback(self, stage: Stage, st: dict, winner: Candidate, seed: Candidate | None):
        """The next-best version that passes every gate and confirm, else the stage's seed."""
        tried = st.setdefault("fallbacks", [])
        last = next(gen for gen in reversed(st["generations"]) if gen.get("selection"))
        for label in last["selection"]["ranked"]:
            candidate = Candidate.from_dict(last["candidates"][label])
            if not last["selection"]["passed"][label] or candidate.commit == winner.commit:
                continue
            if seed is not None and candidate.commit == seed.commit:
                continue  # the seed is the last resort, confirmed or not
            confirm = self._confirm(stage, st, candidate, label)
            if confirm is None:
                return "interrupted", None
            if not any(f["label"] == label for f in tried):
                tried.append({"label": label, "spec": candidate.spec, "confirmed": confirm["passed"]})
                self._save()
            if confirm["passed"]:
                return candidate, "fallback"
        if seed is not None:
            if not any(f["label"] == "seed" for f in tried):
                tried.append({"label": "seed", "spec": seed.spec,
                              "reason": "no other version passes the gates and confirm"})  # fmt: skip
            return seed, "seed"
        return None, None

    # ---- grading ----------------------------------------------------------------------------------

    def _grades(self, stage: Stage, st: dict, candidates: Sequence[Candidate]) -> dict[str, Verdict]:
        """Each candidate's verdict on the stage's gating and measure tiers, graded together; stored by commit.

        Every candidate is graded on the same programs (``MERLIN_EVAL_SEED``: the stage's selection seed)
        against the same baseline (the stage's seed), at ``GRADE``; a commit graded before is not graded again.
        """
        found = {c.label: self._stored(stage, c.commit) for c in candidates}
        todo = list({c.commit: c for c in candidates if found[c.label] is None}.values())
        if todo:
            tiers = [t for t in self.plan.base.tiers if t.name in stage.tiers and not t.final and not t.advisory]
            ladder = self._ladder(stage, st, tiers)
            out = self._dir(stage) / "grades"
            with ThreadPoolExecutor(max_workers=len(todo)) as pool:
                graded = list(pool.map(lambda c: self._grade(ladder, c, out), todo))
            for c, verdict in zip(todo, graded, strict=True):
                if not grade_error(verdict, stage.objective):  # it says nothing about the version: grade it again
                    write_json(out / f"{c.commit}.json", verdict.to_dict())
                for label in [d.label for d in candidates if d.commit == c.commit]:
                    found[label] = verdict
        return found

    @staticmethod
    def _grader_error(stage: Stage, grades: Mapping[str, Verdict]) -> bool:
        """Whether a grade failed to run: it says nothing about the version, so the decision waits for a resume."""
        errors = {label: grade_error(v, stage.objective) for label, v in grades.items()}
        errors = {label: error for label, error in errors.items() if error}
        for label, error in errors.items():
            log.error("stage %s: %s could not be graded: %s", stage.name, label, clip(error, 300))
        return bool(errors)

    def _stored(self, stage: Stage, commit: str) -> Verdict | None:
        path = self._dir(stage) / "grades" / f"{commit}.json"
        return Verdict.from_dict(json.loads(path.read_text())) if path.is_file() else None

    def _grade(self, ladder: Ladder, candidate: Candidate, out: Path) -> Verdict:
        tree = out / "trees" / candidate.commit[:12]
        shutil.rmtree(tree, ignore_errors=True)
        try:
            versions.extract(Path(candidate.source) / "oot.git", candidate.commit, tree)
            log.info("grading %s (%s)", candidate.label, candidate.commit[:12])
            (out / candidate.commit[:12]).mkdir(parents=True, exist_ok=True)
            return ladder.grade(tree, 0, out / candidate.commit[:12])
        finally:
            shutil.rmtree(tree, ignore_errors=True)

    def _confirm(self, stage: Stage, st: dict, candidate: Candidate, label: str) -> dict | None:
        """The confirm tiers on ``candidate``, once (None on a grader error: resume grades again).

        An exclusive tier (an FPGA) runs at most once per stage: later confirms skip it and say so.
        """
        results = st.setdefault("confirm", {})
        if candidate.commit in results:
            return results[candidate.commit]
        used = st.setdefault("exclusive_used", [])
        tiers = [self.plan.tier(n) for n in stage.confirm]
        skipped = [t.name for t in tiers if t.exclusive and t.name in used]
        tiers = [t for t in tiers if t.name not in skipped]
        if not tiers:
            result = {"label": label, "passed": True, "summary": "no confirm tiers" if not skipped else
                      f"skipped {', '.join(skipped)}: an exclusive tier runs once per stage", "failing": [],
                      "skipped": skipped}  # fmt: skip
            results[candidate.commit] = result
            return result
        out = self._dir(stage) / "confirm"
        ladder = self._ladder(stage, st, tiers, complete=True)
        verdict = self._grade(ladder, candidate, out)
        write_json(out / f"{candidate.commit}.json", verdict.to_dict())
        if verdict.error:
            st["confirm_error"] = {"label": label, "error": clip(verdict.error, 2000)}
            self._save()
            log.error("stage %s: confirm of %s could not be graded: %s", stage.name, label, clip(verdict.error, 300))
            return None
        st.pop("confirm_error", None)
        used += [t.name for t in tiers if t.exclusive]
        failing = [{"name": c.name, "detail": clip(c.detail, 600)} for c in verdict.failing()]
        result = {"label": label, "passed": verdict.passed, "summary": clip(verdict.summary, 2000),
                  "checks": f"{verdict.n_passed}/{len(verdict.checks)}", "failing": failing, "skipped": skipped,
                  "measured": {t: (v.get("metrics") or {}) for t, v in verdict.measured.items()}}  # fmt: skip
        results[candidate.commit] = result
        self._save()
        log.info("stage %s: confirm of %s %s", stage.name, label, "passed" if verdict.passed else "FAILED")
        return result

    def _ladder(self, stage: Stage, st: dict, tiers: Sequence[GradeTier], *, complete: bool = False) -> Ladder:
        """A ladder of ``tiers`` with the environment the architect gives tiers, for versions outside any run."""
        base = self.plan.base
        ladder = ladder_from_tiers(tiers, complete=complete)
        grades = self._dir(stage) / "grades"
        deny = hidden_paths(dataclasses.replace(base, run_dir=self.top, workspace=grades / "trees"))
        env = {**cpu.env(cpu_pool.GRADE), "MERLIN_LOOP_DENY": os.pathsep.join(str(p) for p in deny),
               "MERLIN_EVAL_SEED": str(st["select_seed"])}  # fmt: skip
        seed = Candidate.from_dict(st["seed"])
        if seed is not None:
            baseline = self._dir(stage) / "baseline"
            if not baseline.is_dir():
                versions.extract(Path(seed.source) / "oot.git", seed.commit, baseline)
            env["MERLIN_BASELINE"] = str(baseline)
        if base.oot and base.oot.design_input:
            env["MERLIN_OOT_DESIGN"] = str(base.inputs[base.oot.design_input])
        for grader in (*ladder.graders, *ladder.measure, *ladder.advisory):
            grader.env.update(env)
            if grader.tier.final:  # a held-out tier: the run's evaluation seed, as the architect's final grade
                grader.env["MERLIN_FINAL"] = "1"
                if base.eval_seed is not None:
                    grader.env["MERLIN_EVAL_SEED"] = str(base.eval_seed)
        return ladder

    # ---- runs and history -------------------------------------------------------------------------

    def _launch(self, jobs: list[Job], width: int) -> list[tuple[Job, str]]:
        """The jobs, up to ``width`` at once in processes; one at a time in this process when width is 1."""
        if width > 1 and len(jobs) > 1:
            return in_processes(jobs, width)
        failed = []
        for job in jobs:
            try:
                job.target(*job.args)
            except Exception as exc:  # recorded; the stage stops as interrupted and resumes
                log.exception("%s failed", job.name)
                failed.append((job, f"{type(exc).__name__}: {exc}"))
        return failed

    @staticmethod
    def _outcome(run_dir: Path, label: str) -> dict[str, Any]:
        status = run_status(run_dir)
        record: dict[str, Any] = {"status": "done" if status == "done" else "interrupted" if status == "resume"
                                  else "not started"}  # fmt: skip
        if status != "new":
            state = RunState.load(run_dir)
            version = released(run_dir, label) if status == "done" else None
            record.update(stop_reason=state.stop_reason, rounds=len(state.rounds), best_round=state.best_round,
                          best_objective=state.best_objective, version=version.to_dict() if version else None)  # fmt: skip
        return record

    def _seed(self, incumbent: Candidate | None) -> Seed | None:
        """Where a run starts: the incumbent's commit in the run's history (None: an empty compiler)."""
        return None if incumbent is None else Seed(self.top, incumbent.commit)

    def _adopt(self, candidate: Candidate) -> str:
        """Bring ``candidate`` into ``<run_dir>/oot.git`` with its version tags; ``main`` points at it."""
        versions.init(self.history)
        source = Path(candidate.source)
        if source.resolve() != self.top.resolve():
            versions.git(self.history, "fetch", "--quiet", "--no-tags", str(source / "oot.git"),
                         "+refs/tags/version-*:refs/tags/version-*")  # fmt: skip
        versions.git(self.history, "update-ref", "refs/heads/main", candidate.commit)
        return candidate.commit

    def _others(self, own: Path, *, planned: Sequence[Path] = (), keep: Sequence[Path] = ()) -> list[Path]:
        """What a run may not read: the run's history and records, and every other run of every stage.

        ``planned`` runs need not exist yet (they start alongside); ``keep`` stays readable (the losing
        arms' notes, for an integration run).
        """
        deny = [self.history, self.path, *(p for p in planned if p != own)]
        root, path = self.top / "stages", own
        while root in path.parents:
            parent = path.parent
            if parent.is_dir():
                deny += [p for p in parent.iterdir() if p != path and p not in keep]
            path = parent
        return list(dict.fromkeys(deny))

    @staticmethod
    def _loser_notes(dest: Path, losers: Sequence[Candidate]) -> dict[str, list[Path]]:
        """Copy each losing arm's ``experiment/REPORT.md`` and ``NOTES.md`` where the integration run can read them."""
        found = {}
        for c in losers:
            folder = dest / c.label
            folder.mkdir(parents=True, exist_ok=True)
            found[c.label] = []
            for name in ("experiment/REPORT.md", "NOTES.md"):
                text = versions.git(Path(c.source) / "oot.git", "show", f"{c.commit}:{name}", check=False)
                if text:
                    (folder / Path(name).name).write_text(text + "\n")
                    found[c.label].append(folder / Path(name).name)
        return found

    # ---- the brief --------------------------------------------------------------------------------

    def _brief(self, stage: Stage, st: dict, incumbent: Candidate | None, *, generation: int | None = None,
               arm: int | None = None, integration: Mapping[str, Sequence[Path]] | None = None,
               repair: Mapping[str, Any] | None = None, budget: Mapping[str, Any] | None = None) -> str:  # fmt: skip
        """The stage section of every round's brief (``prompts/turns/stage.md``)."""
        level = stage_config(self.plan, stage, self.top, seed=None).experiment.feedback_level
        o = stage.objective
        if stage.goal:
            goal = stage.goal
        elif o is not None:
            goal = prompts.render("turns/stage/goal-objective", metric=o.metric, tier=o.tier)
        else:
            goal = prompts.render("turns/stage/goal-pass")
        if repair is not None:  # a functional-style run: the stage's objective stays visible, not deciding
            kept = (prompts.render("turns/stage/keep-objective", metric=o.metric, tier=o.tier) if o else "")
            goal = prompts.render("turns/stage/goal-repair", objective=kept).rstrip()
            position = prompts.render("turns/stage/repair", regressed=self._regressed(repair, level))
        elif integration is not None:
            listed = "\n".join(f"- `{label}`: " + ", ".join(f"`{p}`" for p in paths) if paths else
                               f"- `{label}`: no report or notes" for label, paths in integration.items())  # fmt: skip
            position = prompts.render("turns/stage/integration", generation=generation + 1,
                                      generations=stage.generations, losers=listed)  # fmt: skip
        else:
            position = prompts.render("turns/stage/arm", generation=generation + 1, generations=stage.generations,
                                      arm=arm + 1, arms=stage.arms)  # fmt: skip
            if stage.focus:
                position += "\n\n" + prompts.render("turns/stage/focus", focus=stage.focus[arm])
        budget = dataclasses.replace(self.plan.base.budget, **{**stage.budget, **(budget or {})})
        return prompts.render(
            "turns/stage",
            stage=stage.name,
            goal=goal,
            position=position,
            gates=self._gate_lines(stage, st),
            incumbent=self._incumbent_lines(stage, incumbent, level),
            budget=_budget_lines(budget),
        ).rstrip() + "\n"

    def _gate_lines(self, stage: Stage, st: dict) -> str:
        gates, regression = st["gates"], st["regression_gates"]
        new = [g for g in gates if g not in regression]
        lines = [f"- Gating tiers: {_ticks(gates)}. A version that fails one does not count, whatever it measures."]
        if regression:
            lines.append(f"- Regression gates (earlier stages' gates, which the incumbent passes): {_ticks(regression)}. "
                         "Losing one is a regression.")  # fmt: skip
            if new:
                lines.append(f"- New in this stage: {_ticks(new)}.")
        else:
            lines.append("- This is the first stage: there are no regression gates yet.")
        measures = [n for n in stage.tiers if self.plan.tier(n).measure]
        if measures:
            lines.append(f"- Measured, never gating: {_ticks(measures)}.")
        if stage.confirm:
            lines.append(f"- After the stage, its winner is confirmed once by {_ticks(stage.confirm)}; you never see "
                         "those results during the run.")  # fmt: skip
        return "\n".join(lines)

    def _incumbent_lines(self, stage: Stage, incumbent: Candidate | None, level: str) -> str:
        if incumbent is None:
            return "None yet: this run starts from an empty compiler."
        grade = self._stored(stage, incumbent.commit)
        head = f"The version this run starts from, commit {incumbent.commit[:12]}."
        if grade is None:
            return head + " It has not been graded on this stage's tiers yet."
        lines = [head, "", f"- Gating checks: {grade.n_passed}/{len(grade.checks)} pass"
                 + ("" if grade.passed else f"; it fails {', '.join(failed_gates(grade, self.plan.gates(stage)))}")
                 + "."]  # fmt: skip
        o = stage.objective
        value = metric(grade, o)
        if o is not None:
            lines.append(f"- {o.metric}: {value:.4g}." if value is not None else f"- {o.metric}: not measured.")
        if _at_least(level, "performance"):
            for tier, data in grade.measured.items():
                metrics = data.get("metrics") or {}
                per = next((metrics[k] for k in (f"{o.metric}_by_program" if o else "", "speedup_by_program",
                                                 "cycles_by_program") if isinstance(metrics.get(k), dict)), None)  # fmt: skip
                if per:
                    shown = "; ".join(f"`{p}` {_number(v)}" for p, v in list(per.items())[:MAX_PROGRAMS])
                    more = f"; ... and {len(per) - MAX_PROGRAMS} more" if len(per) > MAX_PROGRAMS else ""
                    lines.append(f"- `{tier}` per program: {shown}{more}.")
                untimed = metrics.get("untimed")
                if isinstance(untimed, list) and untimed:
                    lines.append(f"- `{tier}` has no cycle estimate for: " + ", ".join(f"`{p}`" for p in untimed[:MAX_PROGRAMS])
                                 + (f" and {len(untimed) - MAX_PROGRAMS} more" if len(untimed) > MAX_PROGRAMS else "")
                                 + " (correct; they count for correctness only).")  # fmt: skip
                numbers = {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
                if numbers:
                    lines.append(f"- `{tier}`: " + ", ".join(f"{k} {_number(v)}" for k, v in list(numbers.items())[:8])
                                 + ".")  # fmt: skip
        return "\n".join(lines)

    @staticmethod
    def _regressed(confirm: Mapping[str, Any], level: str) -> str:
        failing = confirm.get("failing") or []
        if not _at_least(level, "checks"):
            n = len(failing)
            return f"{n} confirm check{'s' if n != 1 else ''} failed."
        lines = [f"- `{f['name']}`" + (f": {f['detail']}" if f.get("detail") else "") for f in failing[:MAX_REGRESSED]]
        if len(failing) > MAX_REGRESSED:
            lines.append(f"- ... and {len(failing) - MAX_REGRESSED} more")
        return "\n".join(lines) or f"- {confirm.get('summary') or 'the confirm tiers failed'}"


def _short_of(new: Verdict, old: Verdict, gates: Sequence[str], objective: Objective | None) -> str:
    """Why ``new`` does not beat ``old`` (:func:`beats`)."""
    lost = failed_gates(new, gates)
    if lost:
        return f"the integration result fails {', '.join(lost)}"
    if objective is None:
        return "the integration result passes no more checks than the winner"
    (value, best), shared = on_shared_programs([metric(new, objective), metric(old, objective)], [new, old], objective)
    if value is None:
        return f"the integration result has no {objective.metric}"
    on = f" on the {shared} programs both timed" if shared is not None else ""
    return (f"the integration result's {objective.metric} {value:.4g} is not {objective.min_gain:.0%} above the "
            f"winner's {best:.4g}{on}")


def _select_seed(name: str, stage: str) -> int:
    """The seed every selection grade of a stage draws its programs with, in [0, 2^30) like eval seeds."""
    return int(hashlib.sha256(f"{name}/{stage}".encode()).hexdigest(), 16) % 2**30


def _at_least(level: str, floor: str) -> bool:
    order = list(FEEDBACK_LEVELS)
    return order.index(level) >= order.index(floor)


def _ticks(names: Sequence[str]) -> str:
    return ", ".join(f"`{n}`" for n in names)


def _number(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"
    return f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else str(value)


def _budget_lines(b: Budget) -> str:
    lines = [f"- At most {b.max_rounds} round{'' if b.max_rounds == 1 else 's'}."]
    if b.plateau_rounds:
        lines.append(f"- The run stops after {b.plateau_rounds} rounds in a row without an improvement.")
    if b.max_wall_s is not None:
        lines.append(f"- At most {b.max_wall_s / 60:.0f} minutes of agent time.")
    if b.max_total_tokens is not None:
        lines.append(f"- At most {b.max_total_tokens:,} tokens.")
    if b.max_cost_usd is not None:
        lines.append(f"- At most {b.max_cost_usd:.2f} USD.")
    return "\n".join(lines)


# ---- status -------------------------------------------------------------------------------------------


def describe(record: Mapping[str, Any]) -> list[str]:
    """Per-stage progress lines for ``merlin agent status``."""
    lines = [f"{record.get('name')}: {len(record['stages'])} stages, {record.get('status', 'running')}"]
    for st in record["stages"]:
        parts = [f"  {st['name']:<14} {st['status']:<11}"]
        gens = st.get("generations") or []
        if gens:
            gen = gens[-1]
            done = sum(a.get("status") == "done" for a in gen.get("arms", ()))
            parts.append(f"gen {gen['index'] + 1}/{(st.get('plan') or {}).get('generations', '?')} "
                         f"arms {done}/{len(gen.get('arms', ()))} done")  # fmt: skip
            winner = (gen.get("selection") or {}).get("winner")
            if winner:
                parts.append(f"winner {winner}")
            integration = gen.get("integration") or {}
            if "kept" in integration:
                parts.append(f"integration {'kept' if integration['kept'] else 'discarded'}")
        confirm = st.get("confirm") or {}
        if confirm:
            last = list(confirm.values())[-1]
            parts.append(f"confirm {'pass' if last['passed'] else 'FAIL'} ({last['label']})")
        if "kept" in (st.get("repair") or {}):
            parts.append(f"repair {'kept' if st['repair']['kept'] else 'failed'}")
        if st.get("outcome"):
            parts.append(f"result {st['outcome']}")
        if st.get("score") is not None:
            parts.append(f"score {st['score']:.4g}")
        if st.get("commit"):
            parts.append(f"tag {st['name']} at {st['commit'][:12]}")
        lines.append("  ".join(parts))
        for arm in (gens[-1].get("arms", ()) if gens else ()):
            if arm.get("status") != "done":
                lines.append(f"    arm {arm['arm']}: {arm.get('status', 'not started')}"
                             + (f" ({arm['stop_reason']})" if arm.get("stop_reason") else ""))  # fmt: skip
    final = record.get("final")
    if final:
        lines.append(f"  held-out tiers ({', '.join(final['tiers'])}): {'pass' if final['passed'] else 'FAIL'} "
                     f"{final['checks']} on {final['commit'][:12]}; they decide nothing")  # fmt: skip
    elif record.get("final_error"):
        lines.append(f"  held-out tiers: grader error ({clip(record['final_error'], 200)}); --resume grades again")
    return lines


__all__ = ["Candidate", "Plan", "Stage", "StageDriver", "beats", "declared", "describe", "failed_gates", "grade_error",
           "load", "metric", "select", "stage_config", "validate"]  # fmt: skip
