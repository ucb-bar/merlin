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
``assign_cases`` partitions incumbent timing cases across workers with distinct focus.
``team`` gives those workers separate measures and checks integrations during authoring.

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
   otherwise the stage's seed if it passes the stage's gates.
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
import os
import shutil
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fcntl import LOCK_EX, flock
from pathlib import Path
from typing import Any

from merlin.agent import priorities, prompts
from merlin.agent.architect import Architect, RunError, hidden_paths, resolve_grant
from merlin.agent.codex.transcript import clip, write_json
from merlin.agent.config import (
    FEEDBACK_LEVELS,
    BoundInput,
    Budget,
    ConfigError,
    GradeTier,
    Objective,
    RunConfig,
    Seed,
    _objective,
    _stage_name,
    read_run_settings,
    settings_digest,
)
from merlin.agent.nodes import cpu
from merlin.agent.nodes.steps.brief import objective_measurement, timing_gaps
from merlin.agent.nodes.steps.decide import StopReason, improves, incorrect, missed, objective_value, shortfall_key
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
FIELDS = ("name", "reserve_fraction", "specialists", "tiers", "objective", "confirm", "arms", "generations", "focus", "grader", "experiment", "budget",
          "repair", "integration", "goal", "assign_cases", "case_tiers", "guides", "team", "grade_seed",
          "keep_verified_improvements", "early_tuning", "early_specialists", "early_budget", "max_concurrent_authors", "integration_lanes", "reuse_executions", "reconcile_rounds")  # fmt: skip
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
    assign_cases: bool = False
    case_tiers: tuple[tuple[str, ...], ...] = ()
    guides: tuple[tuple[str, ...], ...] = ()
    # Arm zero leads, the remaining arms own distinct performance measures. Integrate during authoring.
    team: bool = False
    specialists: tuple[str, ...] = ()
    max_concurrent_authors: int | None = None
    integration_lanes: int = 1
    reconcile_rounds: int = 0
    reuse_executions: bool = False
    grade_seed: bool = True
    keep_verified_improvements: bool = False
    reserve_fraction: float = 0.0
    early_tuning: bool = False
    early_budget: Mapping[str, Any] = field(default_factory=dict)
    early_specialists: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class Plan:
    """The base config every stage starts from, and the stages."""

    base: RunConfig
    stages: tuple[Stage, ...]
    workflow: dict | None = None
    replay_objective: bool = False

    @property
    def run_dir(self) -> Path:
        return self.base.run_dir

    def tier(self, name: str) -> GradeTier:
        return next(t for t in self.base.tiers if t.name == name)

    def held_out(self) -> list[GradeTier]:
        """Ordered, independent checks that cannot affect promotion."""
        confirmed = {name for stage in self.stages for name in stage.confirm}
        return [tier for tier in self.base.tiers if tier.final and tier.name not in confirmed]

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


def declared(path: Path, *, variant: str | None = None) -> bool:
    """Whether the run config at ``path`` has a ``stages`` section."""
    try:
        return "stages" in read_run_settings(Path(path), variant=variant)
    except ConfigError:
        return False


def load(path: Path, base: RunConfig) -> Plan:
    """The stages of the run config at ``path``, on ``base`` (that config, as loaded and overridden)."""
    raw = read_run_settings(Path(path), variant=base.source_variant)
    if base.objective is not None or base.stage is not None:
        raise ConfigError("a config with stages sets objective per stage, and tags each stage by its name: "
                          "remove the top-level objective and stage")  # fmt: skip
    items = raw.get("stages")
    if not isinstance(items, list) or not items:
        raise ConfigError("stages must be a list of at least one stage")
    workflow = None
    from merlin.agent.workflow import automatic

    prepared = any(isinstance(item, dict) and "timing_families" in item for item in items)
    if prepared or any(isinstance(item, dict) and automatic(item.get("specialists")) for item in items):
        from merlin.agent.workflow import derive, prepared_scores

        try:
            expand = prepared_scores if prepared else derive
            base, items, workflow = expand(base, items)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"cannot derive compiler workflow: {exc}") from exc
    stages = tuple(_stage(item, i, base) for i, item in enumerate(items))
    replay = raw.get("grader", {}).get("replay_objective", False)
    if type(replay) is not bool:
        raise ConfigError("grader.replay_objective must be a boolean")
    if replay:
        base = _with_frozen_replay(base, stages)
    plan = Plan(base, stages, workflow, replay_objective=replay)
    validate(plan)
    return plan


def _with_frozen_replay(base: RunConfig, stages: tuple[Stage, ...]) -> RunConfig:
    """Recompile scored workloads from the promoted tree, separately from unseen tests."""
    scores = {name for stage in stages if stage.objective for name in stage.objective.tiers}
    if not stages or not stages[-1].objective or scores != set(stages[-1].objective.tiers):
        raise ConfigError("the final stage must score all objectives requested for frozen replay")
    measurements = [t for t in base.tiers if t.name in scores and t.measure]
    if not scores or len(measurements) != len(scores):
        raise ConfigError("frozen replay needs explicit measurement tiers for every objective")
    if any(t.name.startswith("replay-") for t in base.tiers):
        raise ConfigError("replay- is reserved for frozen objective measurements")
    replay = tuple(dataclasses.replace(t, name=f"replay-{t.name}", measure=False, final=True)
                   for t in measurements)
    expanded = dataclasses.replace(base, tiers=(*base.tiers, *replay))
    expanded.validate()
    return expanded


def _stage(data: Any, index: int, base: RunConfig) -> Stage:
    if not isinstance(data, dict):
        raise ConfigError(f"stages[{index}] must be an object")
    name = str(data.get("name", ""))
    where = f"stage {name!r}" if name else f"stages[{index}]"
    unknown = set(data) - set(FIELDS)
    if unknown:
        raise ConfigError(f"{where}: unknown fields {', '.join(sorted(unknown))}; known: {', '.join(FIELDS)}")
    if not _stage_name(name) or name.startswith("version-"):
        raise ConfigError(f"{where}: name must be a plain tag name (letters, digits, '.', '_', '-') not starting "
                          "with version-")  # fmt: skip
    reserve = data.get("reserve_fraction", 0)
    if type(reserve) not in (int, float) or not 0 <= reserve < 1:
        raise ConfigError(f"{where}: reserve_fraction must be in [0, 1)")
    if reserve and not index:
        raise ConfigError(f"{where}: only later stages can reserve time")
    tiers = _names(data.get("tiers"), f"{where}: tiers")
    if not tiers:
        raise ConfigError(f"{where}: tiers must name the grader tiers the stage grades with")
    confirm = _names(data.get("confirm", []), f"{where}: confirm")
    known = {t.name for t in base.tiers}
    missing = [n for n in (*tiers, *confirm) if n not in known]
    if missing:
        raise ConfigError(f"{where}: {missing} name no grader tier; known: {', '.join(sorted(known))}")
    specialists = ()
    if "specialists" in data:
        from merlin.agent.specialists import resolve

        if not data.get("team") or data.get("case_tiers") or data.get("focus"):
            raise ConfigError(f"{where}: named specialists replace focus and case_tiers on a team")
        design = base.inputs.get(base.oot.design_input) if base.oot else None
        specialists, goals, tiers_by_role = resolve(data["specialists"], design)
        data = dict(data, arms=len(specialists), focus=goals, case_tiers=tiers_by_role, assign_cases=True)
    arms, generations = _count(data.get("arms", 1), f"{where}: arms"), _count(data.get("generations", 1),
                                                                               f"{where}: generations")  # fmt: skip
    focus = data.get("focus", [])
    if not isinstance(focus, list) or not all(isinstance(f, str) for f in focus) or len(focus) not in (0, arms):
        raise ConfigError(f"{where}: focus must be a list of {arms} line{'s' if arms > 1 else ''}, one per arm")
    early_tuning = data.get("early_tuning", False)
    if type(early_tuning) is not bool:
        raise ConfigError(f"{where}: early_tuning must be a boolean")
    early = data.get("early_specialists", {})
    if not isinstance(early, dict) or (early and (not early_tuning or arms != 1 or "repair" in early)):
        raise ConfigError(f"{where}: early_specialists needs one early_tuning arm and reserves repair")
    early = {role: _names(required, f"{where}: {role} readiness gates") for role, required in early.items()}
    assign_cases = data.get("assign_cases", False)
    if type(assign_cases) is not bool or (assign_cases and not focus):
        raise ConfigError(f"{where}: assign_cases needs a focus for each arm")
    if assign_cases and len(set(focus)) != arms:
        raise ConfigError(f"{where}: assign_cases needs distinct focus")
    case_tiers = data.get("case_tiers", [])
    if not isinstance(case_tiers, list) or (case_tiers and (not assign_cases or len(case_tiers) != arms)):
        raise ConfigError(f"{where}: case_tiers needs one list of measure tiers per assigned arm")
    case_tiers = tuple(_names(row, f"{where}: case_tiers") for row in case_tiers)
    named = [name for row in case_tiers for name in row]
    if len(set(named)) != len(named) or set(named) - {t.name for t in base.tiers if t.measure and t.name in tiers}:
        raise ConfigError(f"{where}: case_tiers must name distinct measure tiers in this stage")
    team = data.get("team", False)
    grade_seed = data.get("grade_seed", True)
    if type(grade_seed) is not bool or (not grade_seed and assign_cases and not team):
        raise ConfigError(f"{where}: grade_seed must be a boolean and incumbent case ranking needs a seed grade")
    if type(team) is not bool or (team and (not case_tiers or any(not row for row in case_tiers))):
        raise ConfigError(f"{where}: team needs a nonempty measure assignment for the lead and each specialist")
    author_limit = None
    if "max_concurrent_authors" in data:
        if not team:
            raise ConfigError(f"{where}: max_concurrent_authors requires a team")
        author_limit = _count(data["max_concurrent_authors"], f"{where}: max_concurrent_authors")
    lanes = _count(data.get("integration_lanes", 1), f"{where}: integration_lanes")
    rounds = data.get("reconcile_rounds", 0)
    if type(rounds) is not int or rounds < 0:
        raise ConfigError(f"{where}: reconcile_rounds must be a nonnegative integer")
    if (lanes > 1 or rounds) and not team:
        raise ConfigError(f"{where}: integration_lanes and reconcile_rounds require a team")
    reuse = data.get("reuse_executions", False)
    if type(reuse) is not bool:
        raise ConfigError(f"{where}: reuse_executions must be a boolean")
    keep_verified = data.get("keep_verified_improvements", False)
    if type(keep_verified) is not bool or (keep_verified and not team):
        raise ConfigError(f"{where}: keep_verified_improvements requires team integration")
    guides = data.get("guides", [])
    if not isinstance(guides, list) or (guides and len(guides) != arms):
        raise ConfigError(f"{where}: guides needs one list of IDs per arm")
    guide_ids = tuple(_names(row, f"{where}: guides") for row in guides)
    if any(guide_ids):
        from merlin.agent.nodes.tools.development import guides_for

        if not base.oot or not base.oot.design_input:
            raise ConfigError(f"{where}: guides need an OOT design input")
        available = guides_for(base.inputs[base.oot.design_input])
        if unknown_guides := sorted(set().union(*guide_ids) - available.keys()):
            raise ConfigError(f"{where}: guides unavailable for this design: {', '.join(unknown_guides)}")
    overrides = {}
    for key, allowed in (("grader", GRADER_FIELDS), ("experiment", EXPERIMENT_FIELDS),
                         ("early_budget", ("max_rounds", "round_timeout_s", "max_wall_s")),
                         ("budget", Budget.__dataclass_fields__)):  # fmt: skip
        value = data.get(key, {})
        if not isinstance(value, dict) or set(value) - set(allowed):
            raise ConfigError(f"{where}: {key} must be an object with fields among {', '.join(allowed)}")
        overrides[key] = dict(value)
    if limits := overrides["early_budget"]:
        if not early or any(type(n) is not int or n < 1 for n in limits.values()):
            raise ConfigError(f"{where}: early_budget needs early_specialists and positive integer limits")
    repair = data.get("repair", DEFAULT_REPAIR)
    integration = data.get("integration", arms > 1 and not team)
    for key, value in (("repair", repair), ("integration", integration)):
        if not isinstance(value, (bool, dict)) or (isinstance(value, dict) and set(value) - set(Budget.__dataclass_fields__)):
            raise ConfigError(f"{where}: {key} must be true, false or an object of budget fields")
    if integration is not False and arms == 1:
        raise ConfigError(f"{where}: integration combines the arms of a generation; it needs arms > 1")
    if team and (integration is not False or confirm or repair is not False):
        raise ConfigError(f"{where}: team integrates through its own grading gates; disable integration and repair, and omit confirm")
    try:
        objective = _objective(data.get("objective"))
    except ConfigError as exc:
        raise ConfigError(f"{where}: {exc}") from None
    if assign_cases and objective is None:
        raise ConfigError(f"{where}: assign_cases needs a performance objective")
    if team and objective is not None and set(named) != set(objective.tiers):
        raise ConfigError(f"{where}: team assignments must cover the objective and all required measures")
    return Stage(
        name=name, tiers=tiers, objective=objective, confirm=confirm, arms=arms, generations=generations,
        reserve_fraction=reserve,
        focus=tuple(focus), grader=overrides["grader"], experiment=overrides["experiment"],
        budget=overrides["budget"],
        repair=None if repair is False else dict(DEFAULT_REPAIR if repair is True else repair),
        integration=None if integration is False else ({"max_rounds": 2} if integration is True else dict(integration)),
        goal=None if data.get("goal") is None else str(data["goal"]),
        assign_cases=assign_cases,
        case_tiers=case_tiers,
        guides=guide_ids,
        team=team, specialists=specialists, max_concurrent_authors=author_limit, integration_lanes=lanes, reconcile_rounds=rounds, reuse_executions=reuse,
        grade_seed=grade_seed,
        keep_verified_improvements=keep_verified,
        early_tuning=early_tuning, early_specialists=early, early_budget=overrides["early_budget"],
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
    if sum(s.reserve_fraction for s in plan.stages) >= 1:
        raise ConfigError("stage reservations must leave time for initial authoring")
    names = [s.name for s in plan.stages]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ConfigError(f"stages {twice} are named twice")
    for stage in plan.stages:
        for name in (*stage.tiers, *stage.confirm):
            tier = plan.tier(name)
            if tier.historical:
                raise ConfigError(f"stage {stage.name!r}: historical comparisons cannot select or confirm a compiler")
            argv = tier.argv
            if any(a.split("=")[-1] in {"fpga-sim", "firesim"} for a in argv):
                raise ConfigError(f"stage {stage.name!r}: FPGA evaluation requires a frozen compiler and a held-out final tier")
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
            config = stage_config(plan, stage, plan.run_dir / "_plan", seed=None)
            config.validate()
            if stage.early_tuning:
                if ("development" not in resolve_grant(config).names
                        or "timing" not in config.bound("development")
                        or ("panel" in config.bound("development")) != ("bundle" in config.bound("development"))
                        or not _at_least(config.experiment.feedback_level, "performance")):
                    raise ConfigError("early_tuning requires development panels and performance feedback")
                if not any(s.team for s in plan.stages[plan.stages.index(stage) + 1:]):
                    raise ConfigError("early_tuning requires a subsequent team with assigned measures")
                team = next(s for s in plan.stages[plan.stages.index(stage) + 1:] if s.team)
                if stage.early_budget:
                    stage_config(plan, team, plan.run_dir / "_plan", seed=None, budget=stage.early_budget).validate()
                for name, required in stage.early_specialists.items():
                    if name not in team.specialists or not required or set(required) - gates or stage.objective:
                        raise ConfigError(f"invalid early specialist or readiness gates for {name}")
            if any(stage.guides) and "development" not in resolve_grant(config).names:
                raise ConfigError("guides require the development tool")
        except (ConfigError, RunError) as exc:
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
    receipts = _baseline_receipts(plan, stage)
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
        prioritize_checks=stage.early_tuning,
        early_tuning=stage.early_tuning,
        early_gates=tuple(stage.early_specialists.values()),
        grade_seed=stage.grade_seed,
        baseline_receipts=receipts,
        execution_receipts=plan.run_dir / "execution-receipts" if stage.reuse_executions else None,
        comparison_baseline=receipts.with_name("baseline") if receipts is not None and seed is not None else None,
    )
    if seed is not None:
        config = dataclasses.replace(config, seed=seed, workspace_template=None)
    return config


def _baseline_receipts(plan: Plan, stage: Stage) -> Path | None:
    if any("--reuse-baseline" in plan.tier(name).argv for name in stage.tiers):
        return plan.run_dir / "stages" / stage.name / "baseline-receipts"
    return None


# ---- selection ----------------------------------------------------------------------------------------


def metric(verdict: Verdict, objective: Objective | None) -> float | None:
    """``objective.metric`` as ``objective.tier`` measured it, when it is a finite number."""
    return objective_value(verdict, objective) if objective else None


def grade_error(verdict: Verdict, objective: Objective | None) -> str | None:
    """Why a grade says nothing about the version: a grader error, or the objective's measure tier failing to run."""
    if verdict.error:
        return verdict.error
    if objective is not None and verdict.passed:
        return next((error for tier in objective.tiers
                     if (error := (verdict.measured.get(tier) or {}).get("error"))), None)
    return None


def assign_performance_cases(verdict: Verdict | None, objective: Objective, arms: int, *,
                             case_tiers=()) -> list[list[dict]]:
    """Split measured development cases into disjoint assignments for a generation's workers."""
    assigned = [[] for _ in range(arms)]
    if verdict is None:
        return assigned
    if case_tiers:
        return [[row | {"tier": tier} for tier in tiers for row in _rank_cases(verdict, tier)[:4]]
                for tiers in case_tiers]
    for index, row in enumerate(_rank_cases(verdict, objective.tier)[:4 * arms]):
        assigned[index % arms].append(row)
    return assigned


def _rank_cases(verdict, tier):
    measurement = verdict.measured.get(tier) or {}
    metrics = measurement.get("metrics") or {}
    cycles = metrics.get("cycles_by_program") or {}
    speedups = metrics.get("speedup_by_program") or {}
    missing = set(metrics.get("lost_timing") or ()) | set(metrics.get("untimed") or ())
    known_cases = cycles.keys() | (metrics.get("baseline_cycles_by_program") or {}).keys()
    missing.update(check["name"] for check in measurement.get("checks", ())
                   if not check["passed"] and check["name"] in known_cases)
    profiles = metrics.get("profile_by_program") or {}
    ranked = []
    for name in priorities.ranked_programs(metrics, missing=missing):
        profile = profiles.get(name) or {}
        busy = profile.get("busy_cycles") or profile.get("engine_utilization") or {}
        resource = max(sorted(busy), key=busy.get, default=None)
        ranked.append({
            "case": name, "cycles": cycles.get(name), "speedup": speedups.get(name),
            "busy_resource": resource,
        })
    return ranked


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
    A scored winner needs a valid measurement. When required timing floors leave no
    passing version, it is the best one that only misses timings (:func:`shortfall_key`).
    """
    rows = []
    for order, (label, v) in enumerate(grades.items()):
        lost = failed_gates(v, gates)
        value = metric(v, objective)
        rows.append((label, not lost and not v.error, value, v, lost, order))

    def key(row):
        _, passed, value, v, _, order = row
        return (not passed, value is None, -(value or 0.0), -v.n_passed, -(v.score or 0.0), order)

    rows.sort(key=key)
    timed = bool(objective and objective.minimums)
    passing = [r for r in rows if r[1] and (objective is None or r[2] is not None)]
    slow = [r for r in rows if timed and r[1] and not incorrect(r[3])
            and all(r[3].measured.get(tier) for tier in objective.tiers)]
    winner = passing[0] if passing else max(slow, key=lambda r: shortfall_key(r[3], objective), default=None)
    reasons = {}
    name = objective.metric if objective else None
    for label, passed, value, v, lost, _ in rows:
        if v.error:
            reasons[label] = f"grader error: {clip(v.error, 200)}"
        elif not passed:
            reasons[label] = f"fails gate{'s' if len(lost) > 1 else ''} {', '.join(lost)}"
        elif timed and value is None:
            reasons[label] = "passes every correctness gate; " + (
                "fails a measured program" if incorrect(v)
                else f"misses the required timing of {', '.join(missed(v, objective))}")
        elif winner is None:
            reasons[label] = f"passes every gate; no verified {name}"
        elif label == winner[0]:
            reasons[label] = "passes every gate" + (f"; best {name} {value:.4g}" if value is not None else "")
        elif objective is None:
            reasons[label] = f"passes every gate; ranked after {winner[0]} ({v.n_passed} checks pass)"
        else:
            said = f"{name} {value:.4g}" if value is not None else f"no {name}"
            reasons[label] = f"passes every gate; {said}, below {winner[0]}"
    result = {
        "winner": winner[0] if winner else None,
        "ranked": [r[0] for r in rows],
        "passed": {r[0]: r[1] for r in rows},
        "scores": {r[0]: r[2] for r in rows},
        "checks": {r[0]: f"{r[3].n_passed}/{len(r[3].checks)}" for r in rows},
        "reasons": reasons,
    }
    if timed:
        eligible = {r[0] for r in passing}
        result["eligible"] = {label: label in eligible for label in grades}
    return result


def beats(new: Verdict, old: Verdict | None, gates: Sequence[str], objective: Objective | None) -> bool:
    """Whether ``new`` passes every gate and is better than ``old`` (by ``min_gain`` with an objective)."""
    if new.error or failed_gates(new, gates):
        return False
    if objective and metric(new, objective) is None:
        return False
    if old is None or old.error or failed_gates(old, gates):
        return True
    if objective is None:
        return new.progress_key() > old.progress_key()
    value, best = metric(new, objective), metric(old, objective)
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

    def __init__(self, plan: Plan, *, architect=None, parallel: int | None = None, extra_deny=(),
                 continuation=False):
        self.plan, self.architect, self.parallel = plan, architect or Architect, parallel
        self.top = plan.run_dir
        self.extra_deny = tuple(extra_deny)
        self.continuation = continuation
        self.history = self.top / "oot.git"
        self.path = self.top / STAGES_FILE
        self.record: dict[str, Any] = {}
        self._stage_limits: tuple[float, float] | None = None
        self._budget_after_seed: tuple[int, int | None] | None = None

    # ---- the run ----------------------------------------------------------------------------------

    def run(self, *, resume: bool = False, only: str | None = None, defer_final: bool = False,
            authoring_seconds: int | None = None, grading_drain_seconds: int | None = None,
            qualify_seed_before_authoring: bool = False) -> str:
        """Run (or resume) every stage, or only stage ``only``; return ``done``, ``failed`` or ``interrupted``."""
        names = [s.name for s in self.plan.stages]
        if only is not None and only not in names:
            raise RunError(f"no stage {only!r}; the config's stages are {', '.join(names)}")
        if qualify_seed_before_authoring and (authoring_seconds is None or self.plan.base.seed is None
                                              or not self.plan.stages[0].grade_seed):
            raise RunError("seed qualification before authoring requires a graded compiler seed")
        self._open(resume, only)
        self._budget_after_seed = None
        if authoring_seconds is not None:
            if qualify_seed_before_authoring and "authoring_deadline" not in self.record:
                self._budget_after_seed = (authoring_seconds, grading_drain_seconds)
            else:
                self._start_clock(authoring_seconds, grading_drain_seconds)
        base = self.plan.base
        with experiment_record.recording(self.top, base.source) as outcome:
            status = self._stages(only)
            if self._grading_expired():
                self.record["cutoff"] = "grading-deadline"
            elif self._remaining_authoring() == 0:
                self.record["cutoff"] = "authoring-deadline"
            if not defer_final and status == "done" and all(st["status"] in FINISHED for st in self.record["stages"]):
                self._held_out()
            self.record["status"] = status
            self._save()
            outcome.update(status="interrupted" if status == "interrupted" else "done", compress=False,
                           detail=f"stages {status}")  # fmt: skip
        log.info("stages %s; see %s", status, self.path)
        return status

    def _start_clock(self, authoring_seconds: int, grading_drain_seconds: int | None) -> None:
        self.record.setdefault("authoring_seconds", authoring_seconds)
        deadline = self.record.setdefault("authoring_deadline", time.time() + authoring_seconds)
        if grading_drain_seconds is not None:
            self.record.setdefault("grading_deadline", deadline + grading_drain_seconds)
        self._save()

    def _open(self, resume: bool, only: str | None) -> None:
        try:
            disk.guard(self.top, what=f"staged run {self.plan.base.name}", suggest_archives=False)
        except disk.DiskFull as exc:
            raise RunError(str(exc)) from None
        if (self.top / STATE_FILE).is_file():
            raise RunError(f"{self.top} holds a run without stages; choose another run directory")
        names = [s.name for s in self.plan.stages]
        source = self.plan.base.source
        digest = settings_digest(source, variant=self.plan.base.source_variant) if source else None
        from merlin.oot.grading.measurement import design_identity

        spec = self.plan.base.inputs.get("DESIGN")
        identity = design_identity(spec) if spec else None
        base = self.plan.base
        evaluation = {"tiers": [t.name for t in self.plan.held_out()]}
        if base.native_target:
            evaluation["native_target"] = base.native_target
        if any(t.name in ("session-link", "model-session") for t in base.tiers):
            from merlin.common import cache, paths
            from merlin.oot.grading.session import ENV

            private = paths.env(ENV)
            if not private or Path(private).resolve() not in base.private_inputs:
                raise RunError("the session must be a private evaluator input")
            evaluation["session_input_sha256"] = cache.tree_digest(Path(private))
            evaluation["session_mode"] = "fpga" if any(t.name == "session-link" for t in base.tiers) else "simulation"
        if self.path.is_file():
            if not resume and only is None:
                raise RunError(f"{self.top} already holds a staged run; pass --resume or choose another run directory")
            self.record = json.loads(self.path.read_text())
            if self.record.get("evaluation", {}) != evaluation:
                raise RunError("the evaluator tier list, target or session changed since this experiment started")
            if self.record.get("design_identity", identity) != identity:
                raise RunError("the design or final FPGA declaration changed since this experiment started")
            if self.record.get("workflow") != self.plan.workflow:
                raise RunError("the derived workload assignments changed since this experiment started")
            recorded = [s["name"] for s in self.record["stages"]]
            if recorded != names:
                raise RunError(f"the config's stages ({', '.join(names)}) differ from the run's ({', '.join(recorded)})")
            if self.record.get("config_sha256") not in (None, digest):
                raise RunError("the staged run configuration changed; resume with the original config")
            seed = self.plan.base.seed
            requested = {"source": str(seed.source), "ref": seed.ref} if seed else None
            if "requested_seed" in self.record and self.record["requested_seed"] != requested:
                raise RunError("the continuation seed changed; use the original commit")
            return
        if resume and only is None:
            raise RunError(f"nothing to resume in {self.top}")
        self.top.mkdir(parents=True, exist_ok=True)
        self.record = {"name": base.name, "config": str(base.source) if base.source else None,
                       "config_sha256": digest,
                       "continuation": self.continuation,
                       "requested_seed": {"source": str(base.seed.source), "ref": base.seed.ref} if base.seed else None,
                       "run_dir": str(self.top), "status": "running",
                       "stages": [{"name": s.name, "status": "pending", "plan": self._described(s)}
                                  for s in self.plan.stages]}  # fmt: skip
        if self.plan.workflow:
            self.record["workflow"] = self.plan.workflow
        if identity:
            self.record["design_identity"] = identity
        if evaluation:
            self.record["evaluation"] = evaluation
        if base.source_variant is not None:
            self.record["config_variant"] = base.source_variant
        self._save()

    def _save(self) -> None:
        write_json(self.path, self.record)

    def _described(self, stage: Stage) -> dict[str, Any]:
        """What the config asked of a stage, for the record."""
        o = stage.objective
        details = {"tiers": list(stage.tiers), "confirm": list(stage.confirm), "arms": stage.arms,
                "generations": stage.generations, "objective": o.to_dict() if o else None,
                "repair": stage.repair, "integration": stage.integration}  # fmt: skip
        if stage.early_tuning:
            details["early_tuning"] = True
            details["early_specialists"] = stage.early_specialists
            details["early_budget"] = stage.early_budget
        if stage.reserve_fraction:
            details["reserve_fraction"] = stage.reserve_fraction
        if stage.assign_cases:
            details["assign_cases"] = True
        if stage.case_tiers:
            details["case_tiers"] = stage.case_tiers
        if stage.guides:
            details["guides"] = stage.guides
        if stage.team:
            details["max_concurrent_authors"] = stage.max_concurrent_authors
            details.update(team=True, specialists=stage.specialists, integration_lanes=stage.integration_lanes, reconcile_rounds=stage.reconcile_rounds)
        if stage.reuse_executions:
            details["reuse_executions"] = True
        if stage.keep_verified_improvements:
            details["keep_verified_improvements"] = True
        if not stage.grade_seed:
            details["grade_seed"] = False
        return details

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
            if self._remaining_authoring() == 0:
                # Preserve the incumbent when an expired study resumes before
                # it has resolved the generation in this stage.
                self.record["cutoff"] = "grading-deadline" if self._grading_expired() else "authoring-deadline"
                st.update(status="cutoff", incumbent=incumbent.to_dict() if incumbent else None)
                if incumbent is not None:
                    self.record["incumbent"] = incumbent.to_dict()
                return "done" if incumbent is not None else "failed"
            if only is not None and only != stage.name:
                raise RunError(f"stage {only!r} starts from stage {stage.name!r}'s result; run {stage.name!r} first")
            log.info("stage %s: from %s", stage.name, incumbent.spec if incumbent else "an empty compiler")
            # A reservation may shorten tuning only after a compiler has cleared
            # correctness. Never let the clock promote an unverified first seed.
            self._stage_limits = self._limits(stage) if incumbent and stage.team else None
            if self._stage_limits:
                st["authoring_deadline"], st["grading_deadline"] = self._stage_limits
            try:
                status = self._stage(stage, st, incumbent)
            finally:
                self._stage_limits = None
            if status == "interrupted" and self._grading_expired():
                self.record["cutoff"] = "grading-deadline"
                st["status"] = "cutoff"
                return "done" if incumbent is not None else "failed"
            self._save()
            if status in ("interrupted", "failed"):
                return status
            incumbent = Candidate.from_dict(st["incumbent"])
            if only is not None:
                return "done"
        return "done"

    def evaluate_frozen(self) -> bool:
        """Evaluate the most recent promoted stage after author work has stopped."""
        if not self.top.is_dir():
            return False
        with (self.top / ".frozen-evaluation.lock").open("a") as lock:
            flock(lock, LOCK_EX)
            return self._evaluate_locked()

    def _evaluate_locked(self) -> bool:
        self._open(resume=True, only=None)
        finished = [st for st in self.record["stages"] if st["status"] in FINISHED and st.get("commit")]
        if not finished:
            return False
        frozen = finished[-1]
        stage = next(item for item in self.plan.stages if item.name == frozen["name"])
        if versions.head(self.history, f"{stage.name}^{{commit}}") != frozen["commit"]:
            raise RunError(f"frozen tag {stage.name} disagrees with stages.json")
        result = Candidate(stage.name, str(self.top), frozen["commit"])
        self._held_out(stage=stage, stage_record=frozen, result=result)
        self._save()
        final = self.record.get("final") or {}
        return final.get("passed") is True and final.get("commit") == result.commit and not self.record.get("final_error")

    def _held_out(self, *, stage=None, stage_record=None, result=None) -> None:
        """Run unseen checks and any declared development replays once on the promoted compiler.

        They are graded as a final tier is in a run without stages (``MERLIN_FINAL=1``,
        the evaluation seed), every one of them, and they decide nothing: no stage, tag or fallback reads them.
        A grader error is recorded and graded again on ``--resume``.
        """
        tiers = self.plan.held_out()
        result = result or Candidate.from_dict(self.record.get("incumbent"))
        if not tiers or result is None or (self.record.get("final") or {}).get("commit") == result.commit:
            return
        last, st = stage or self.plan.stages[-1], stage_record or self.record["stages"][-1]
        out = self.top / "final"
        verdict = self._grade(self._ladder(last, st, tiers, out, complete=True, held_out=True), result, out)
        write_json(self.top / "final" / f"{result.commit}.json", verdict.to_dict())
        from merlin.oot.grading.measurement import PENDING_METRIC

        pending = [name for name, values in verdict.metrics_by_tier.items() if values.get(PENDING_METRIC)]
        identity = self.record.get("evaluation", {})
        if identity.get("session_mode") and verdict.passed:
            tier = "session-link" if identity["session_mode"] == "fpga" else "model-session"
            evidence = verdict.metrics_by_tier.get(tier, {}).get("session", {})
            if evidence.get("input_sha256") != identity["session_input_sha256"]:
                pending.append(tier)
        drift = None
        if self.plan.replay_objective and verdict.passed and not pending and not verdict.error:
            from merlin.oot.grading.measurement import verify_replays

            try:
                drift = verify_replays(st, verdict.to_dict(), required=True)
            except (ValueError, KeyError, TypeError) as exc:
                pending.append(f"objective replay ({exc})")
        if verdict.error or pending:
            error = verdict.error or "incomplete measurement in " + ", ".join(pending)
            self.record["final_error"] = clip(error, 2000)
            log.error("held-out tiers could not be graded: %s", clip(error, 300))
            return
        self.record.pop("final_error", None)
        self.record["final"] = {
            "commit": result.commit, "stage": last.name, "tiers": [t.name for t in tiers], "passed": verdict.passed,
            "checks": f"{verdict.n_passed}/{len(verdict.checks)}", "summary": clip(verdict.summary, 2000),
            "failing": [{"name": c.name, "detail": clip(c.detail, 600)} for c in verdict.failing()][:MAX_REGRESSED],
            "seed": self.plan.base.eval_seed, "verdict": verdict.to_dict(),
            "fraction": verdict.n_passed / len(verdict.checks) if verdict.checks else float(verdict.passed)}  # fmt: skip
        if drift is not None:
            self.record["final"]["replay_cycle_deltas"] = drift
        if verdict.passed and identity.get("session_mode") == "fpga":
            self.record["final"]["pending_fpga"] = ["model-session"]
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

    def _seed_error(self, stage: Stage, grade: Verdict) -> str | None:
        """Require every objective to have a usable score before starting a continuation."""
        error = grade_error(grade, stage.objective)
        if error:
            return error
        if not grade.passed:
            failed = [check for check in grade.checks if not check.passed]
            if failed:
                first = failed[0]
                return f"{len(failed)}/{len(grade.checks)} checks failed. {first.name}: {first.detail}"
            return grade.summary or "the seed failed a correctness gate"
        if stage.objective:
            for name in stage.objective.tiers:
                result = grade.measured.get(name) or {}
                if not result.get("passed") or result.get("error") or metric(grade, stage.objective.for_tier(name)) is None:
                    reason = result.get("error") or result.get("summary") or grade.summary
                    return f"{name} lacks a valid seed measurement. {reason}"
        return None

    def qualify_seed(self) -> dict:
        """Exercise the continuation grader in an isolated directory. Never open an author run."""
        base = self.plan.base
        if (len(self.plan.stages) != 1 or not self.plan.stages[0].grade_seed
                or not base.seed or not base.seed.ref):
            raise RunError("seed qualification needs a pinned compiler and one graded stage")
        stage, = self.plan.stages
        commit = versions.head(base.seed.source / "oot.git", f"{base.seed.ref}^{{commit}}")
        if not self.continuation:
            receipt = base.seed.source / "seed.json"
            if not receipt.is_file() or json.loads(receipt.read_text()).get("commit") != commit:
                raise RunError("the generated compiler differs from its seed receipt")
        self.top.mkdir(parents=True, exist_ok=False)
        seed = Candidate("seed", str(base.seed.source), commit)
        selection = base.eval_seed if base.compiler_profile else _select_seed(base.name, stage.name)
        st = {"seed": seed.to_dict(), "select_seed": selection}
        started = time.time()
        if _baseline_receipts(self.plan, stage) is not None:
            self._baseline(stage, seed)
        grade = self._grades(stage, st, [seed])["seed"]
        reason = self._seed_error(stage, grade)
        report = {
            "commit": seed.commit, "select_seed": selection,
            "passed": reason is None, "reason": reason, "elapsed_seconds": time.time() - started,
            "gates": self.plan.gates(stage), "objectives": list(stage.objective.tiers) if stage.objective else [],
            "verdict": grade.to_dict(),
        }
        write_json(self.top / "qualification.json", report)
        return report

    def _stage(self, stage: Stage, st: dict, seed: Candidate | None) -> str:
        st.update(status="running")
        st.setdefault("started_at", time.time())
        st.setdefault("seed", seed.to_dict() if seed else None)
        st.setdefault("gates", self.plan.gates(stage))
        st.setdefault("regression_gates", self.plan.regression_gates(stage))
        st.setdefault("confirm_tiers", list(stage.confirm))
        base = self.plan.base
        seed_number = base.eval_seed if base.compiler_profile else None
        st.setdefault("select_seed", seed_number if seed_number is not None else _select_seed(base.name, stage.name))
        # Expose the stage clock and required gates to the live telemetry reader.
        self._save()
        if stage.team and seed is None:
            raise RunError(f"stage {stage.name!r} needs a functional compiler from an earlier stage or a pinned seed")
        qualifying = self._budget_after_seed is not None
        if qualifying:
            st.setdefault("seed_qualification_started_at", time.time())
            self._save()
        if seed is not None and (qualifying or not stage.team):
            if _baseline_receipts(self.plan, stage) is not None:
                self._baseline(stage, seed)
            if stage.grade_seed:
                grades = self._grades(stage, st, [seed.relabel("seed")])
                seed_grade = grades["seed"]
                if qualifying and (detail := self._seed_error(stage, seed_grade)):
                    st["seed_qualification_error"] = clip(detail, 1000)
                    log.error("stage %s: the shared seed did not pass admission: %s", stage.name, clip(detail, 250))
                    st["status"] = "interrupted"
                    # A host or engine failure can surface as an ordinary gating check.
                    grades_dir = self._dir(stage) / "grades"
                    write_json(grades_dir / f"{seed.commit}.seed-refusal.json", seed_grade.to_dict())
                    (grades_dir / f"{seed.commit}.json").unlink(missing_ok=True)
                    return "interrupted"
        if self._budget_after_seed is not None:
            st.pop("seed_qualification_error", None)
            st["authoring_started_at"] = time.time()
            self._start_clock(*self._budget_after_seed)
            self._budget_after_seed = None
        current = seed
        generations = st.setdefault("generations", [])
        for g in range(stage.generations):
            if self._remaining_authoring() == 0:
                break
            if g == len(generations):
                generations.append({"index": g, "seed": current.to_dict() if current else None})
            gen = generations[g]
            if "result" not in gen:
                if stage.team:
                    from merlin.agent.team import run_generation

                    status = run_generation(self, stage, st, gen, current)
                else:
                    status = self._generation(stage, st, gen, current)
                self._save()
                if status == "interrupted":
                    st["status"] = "interrupted"
                    return status
            current = Candidate.from_dict((gen.get("team") or {}).get("incumbent") or gen["result"]) or current
        winner = next((Candidate.from_dict(gen["result"]) for gen in reversed(generations) if gen.get("result")), None)
        status = self._finish(stage, st, seed, winner)
        if status == "interrupted":
            st["status"] = "interrupted"
        else:
            shutil.rmtree(self._dir(stage) / "baseline", ignore_errors=True)
        return status

    def _limits(self, stage: Stage) -> tuple[float, float] | None:
        """Protect later stages, including time to drain pending integration grades."""
        remaining = self.plan.stages[self.plan.stages.index(stage) + 1:]
        reserve = sum(s.reserve_fraction for s in remaining)
        end = self.record.get("authoring_deadline")
        if not reserve or end is None:
            return None
        duration = self.record["authoring_seconds"]
        handoff = end - duration * reserve
        drain = min(duration * 0.05, self.record.get("grading_deadline", end) - end)
        return handoff - drain, handoff

    def _deadlines(self):
        return self._stage_limits or (self.record.get("authoring_deadline"), self.record.get("grading_deadline"))

    def _remaining_authoring(self) -> float | None:
        deadline, _ = self._deadlines()
        return None if deadline is None else max(0, deadline - time.time())

    def _grading_expired(self) -> bool:
        _, deadline = self._deadlines()
        return deadline is not None and time.time() >= deadline

    def _generation(self, stage: Stage, st: dict, gen: dict, seed: Candidate | None) -> str:
        g = gen["index"]
        gen_dir = self._dir(stage) / f"gen-{g}"
        arm_dirs = [gen_dir / f"arm-{k}" for k in range(stage.arms)]
        gen.setdefault("arms", [{"arm": k, "run_dir": str(d), "focus": stage.focus[k] if stage.focus else None}
                                for k, d in enumerate(arm_dirs)])  # fmt: skip
        if stage.assign_cases and "assignments" not in gen:
            grade = self._stored(stage, seed.commit) if seed else None
            gen["assignments"] = assign_performance_cases(grade, stage.objective, stage.arms, case_tiers=stage.case_tiers)
            self._save()
        jobs = []
        for k, run_dir in enumerate(arm_dirs):
            status = run_status(run_dir)
            if status == "done":
                continue
            assignment = gen["assignments"][k] if "assignments" in gen else ()
            config = stage_config(self.plan, stage, run_dir, seed=self._seed(seed))
            config = self._with_deadlines(config)
            config = self._worker_config(config, stage, k, assignment)
            bound = config.bound("development")
            public = json.loads(bound["assignment"].read_text()) if "assignment" in bound else {}
            brief = self._brief(stage, st, seed, generation=g, arm=k, assignment=assignment,
                                replay="assignment" in bound, witnesses=(*public.get("functional", ()), *public.get("timing", ())),
                                dense_cases=public.get("cases", ()))
            config = dataclasses.replace(config, stage_brief=brief, seed_grade=self._seed_grade(stage, st, seed))
            deny = self._others(run_dir, planned=arm_dirs)
            jobs.append(Job(f"{stage.name} gen {g} arm {k}", run_dir, status, _run_arm,
                            (config, status == "resume", deny, self.architect)))  # fmt: skip
        if stage.early_tuning and stage.early_specialists:
            from merlin.agent.early import launch

            failed = launch(self, stage, gen, jobs, arm_dirs[0])
        else:
            failed = self._launch(jobs, min(self.parallel or stage.arms, stage.arms))
        for arm, run_dir in zip(gen["arms"], arm_dirs, strict=True):
            arm.update(self._outcome(run_dir, f"arm-{arm['arm']}"))
        for job, why in failed:
            log.error("%s failed: %s", job.name, why)
            if job.run_dir not in arm_dirs:
                gen["concurrent"]["workers"][job.name]["error"] = why
                return "interrupted"
            next(a for a in gen["arms"] if a["run_dir"] == str(job.run_dir))["error"] = why
        if failed and gen.get("concurrent"):
            return "interrupted"
        if any(a["status"] != "done" for a in gen["arms"]) and not self._grading_expired():
            log.error("stage %s gen %d: an arm did not finish; starting again with --resume resumes it", stage.name, g)
            return "interrupted"
        # Selection: every arm's released version and the incumbent, graded together.
        if "selection" not in gen:
            candidates = [Candidate.from_dict(a["version"]) for a in gen["arms"] if a.get("version")]
            if stage.early_tuning:
                from merlin.agent.recovery import alternate

                for released_version in tuple(candidates):
                    if other := alternate(Path(released_version.source), released_version.label):
                        candidates.append(other)
            if seed is not None:
                candidates.append(seed.relabel("incumbent"))
            grades = self._grades(stage, st, candidates)
            if self._grading_expired():
                candidates = [candidate for candidate in candidates if not grade_error(grades[candidate.label], stage.objective)]
                grades = {candidate.label: grades[candidate.label] for candidate in candidates}
            elif self._grader_error(stage, grades):
                return "interrupted"
            gen["candidates"] = {c.label: c.to_dict() for c in candidates}
            gen["selection"] = select(grades, st["gates"], stage.objective)
            log.info("stage %s gen %d: winner %s", stage.name, g, gen["selection"]["winner"] or "none eligible")
            self._save()
        label = gen["selection"]["winner"]
        winner = Candidate.from_dict(gen["candidates"][label]) if label else None
        if stage.early_specialists and (winner is None or gen.get("concurrent", {}).get("workers")) and not self._grading_expired():
            from merlin.agent.recovery import recover

            winner = recover(self, stage, st, gen, winner)
            if winner == "interrupted":
                return "interrupted"
        if winner is not None:
            self._adopt(winner)
            if stage.integration is not None and stage.arms > 1:
                integrated = self._integration(stage, st, gen, gen_dir, winner)
                if integrated == "interrupted":
                    return "interrupted"
                winner = integrated or winner
        gen["result"] = winner.to_dict() if winner else None
        return "done"

    def _worker_config(self, config, stage, arm, assignment):
        """Bind only this worker's cases and select its declared reading."""
        inputs = config.bound("development")
        guides = stage.guides[arm] if stage.guides else ()
        if not (inputs or guides) or "development" not in resolve_grant(config).names:
            return config
        bound = config.tool_inputs
        if "timing" in inputs or {"panel", "bundle"} <= inputs.keys():
            from merlin.common.digest import sha256_file

            dense = json.loads(inputs["panel"].read_text())["selected_cases"] if "panel" in inputs else []
            cases = [row["case"] for row in assignment if row["case"] in dense]
            measures = stage.case_tiers[arm] if stage.case_tiers else ()
            if stage.early_tuning:
                team = next(s for s in self.plan.stages[self.plan.stages.index(stage) + 1:] if s.team)
                measures = tuple(name for group in team.case_tiers for name in group)
            if (stage.team or stage.early_tuning) and any("dense" in self.plan.tier(name).argv for name in measures):
                cases = cases or list(dense)
            timing = {}
            if measures and "timing" in inputs:
                record = json.loads(inputs["timing"].read_text())
                if not record.get("development"):
                    raise ConfigError("development replay needs a public timing panel")
                for name in measures:
                    argv = self.plan.tier(name).argv
                    if "--family" in argv:
                        family = argv[argv.index("--family") + 1]
                        requirement = argv[argv.index("--require-dispatch") + 1] if "--require-dispatch" in argv else None
                        if family not in record["families"] or not record["families"][family]:
                            raise ConfigError(f"no public witnesses for performance family {family!r}")
                        if set(timing).intersection(record["families"][family]):
                            raise ConfigError(f"ambiguous public timing assignment for {family!r}")
                        timing.update({case: {"family": family, "require_dispatch": requirement,
                                              "require_weight_reuse": "--require-weight-reuse" in argv}
                                       for case in record["families"][family]})
            if set(cases).intersection(timing):
                raise ConfigError("dense and timing assignments need distinct case identifiers")
            from merlin.agent.public_cases import assignments

            functional = assignments(self.plan.base, {row["family"] for row in timing.values()})
            if functional.keys() & (set(cases) | set(timing)):
                raise ConfigError("public functional and timing cases need distinct identifiers")
            if cases or timing or functional:
                path = config.run_dir / "development-assignment.json"
                write_json(path, {"panel_sha256": sha256_file(inputs["panel"]) if dense else None, "cases": cases, "timing": timing,
                                  "functional": functional,
                                  "timing_sha256": sha256_file(inputs["timing"]) if timing else None})
                bound += (BoundInput("development", "assignment", "stage assignment", path),)
        return dataclasses.replace(config, optimization_guides=guides, tool_inputs=bound)

    def _seed_grade(self, stage, st, seed):
        start = Candidate.from_dict(st["seed"])
        if seed is None or start is None or seed.commit != start.commit:
            return None
        if any(self.plan.tier(name).advisory for name in stage.tiers):
            return None
        path = self._dir(stage) / "grades" / f"{seed.commit}.json"
        if path.is_file():
            return seed.commit, st["select_seed"], path
        return None

    def _integration(self, stage: Stage, st: dict, gen: dict, gen_dir: Path, winner: Candidate):
        """ONE run seeded from the winner, told to combine the losing arms' ideas; its result if it beats the winner."""
        record = gen.setdefault("integration", {})
        if "kept" in record:
            return Candidate.from_dict(record["result"]) if record["kept"] else None
        if self._remaining_authoring() == 0:
            return None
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
            config = self._with_deadlines(stage_config(self.plan, stage, run_dir, seed=self._seed(winner),
                                                       brief=brief, budget=stage.integration))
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
            reason = ("no version cleared both correctness and timing requirements" if stage.objective
                      and stage.objective.minimums else "no version passed every gate")
            st["fallbacks"] = [{"label": "seed", "reason": reason}] if seed else []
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
        if (final is not None and outcome == "seed" and self._stage_limits
                and self._remaining_authoring() == 0 and self._stored(stage, final.commit) is None
                and set(st["gates"]) == set(st["regression_gates"])):
            # No new gate was introduced. Carry the already verified incumbent
            # forward without giving it a timing score or consuming model time.
            st["carried_verified_seed"] = True
        elif final is not None and outcome == "seed":
            grades = self._grades(stage, st, [final])
            if self._grader_error(stage, grades):
                return "interrupted"
            lost = failed_gates(grades[final.label], st["gates"])
            if lost:
                st["fallbacks"][-1]["failed_gates"] = lost
                final = None
        if final is None:
            st.update(status="failed", incumbent=None, outcome=None)
            log.error("stage %s failed: no eligible version to promote", stage.name)
            return "failed"
        commit = self._adopt(final)
        message = f"{self.plan.base.name} stage {stage.name}: {outcome} {final.label}"
        versions.tag(self.history, stage.name, message, ref=commit)
        grade = self._stored(stage, final.commit)
        measured = {t: (v.get("metrics") or {}) for t, v in grade.measured.items()} if grade else {}
        if stage.keep_verified_improvements:
            st["performance_qualified"] = bool(grade and metric(grade, stage.objective) is not None)
        st.update(status="done" if outcome in ("winner", "repair") else "fallback", incumbent=final.to_dict(),
                  tag=stage.name, commit=commit, score=metric(grade, stage.objective) if grade else None,
                  measured=measured)  # fmt: skip
        if grade and stage.objective and stage.objective.minimums and (lacking := missed(grade, stage.objective)):
            st["missed_tiers"] = lacking
            log.warning("stage %s: %s misses the required timing of %s", stage.name, final.label, ", ".join(lacking))
        st.setdefault("promoted_at", time.time())
        self.record["incumbent"] = final.to_dict()
        log.info("stage %s: %s (%s), tagged %s at %s", stage.name, st["status"], outcome, stage.name, commit[:12])
        return st["status"]

    def _repair(self, stage: Stage, st: dict, winner: Candidate, confirm: dict):
        """A short functional-style run from the regressed winner; its result if it passes the gates and confirm."""
        if self._remaining_authoring() == 0:
            return None, None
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
            config = self._with_deadlines(stage_config(self.plan, stage, run_dir, seed=self._seed(winner),
                                                       brief=brief, budget=stage.repair, objective=False))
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
        if stage.objective and stage.objective.minimums and metric(grades[result.label], stage.objective) is None:
            record.update(kept=False, reason="does not meet the timing requirements", result=None)
            return None, None
        again = self._confirm(stage, st, result, "repair")
        if again is None:
            return "interrupted", None
        record.update(kept=again["passed"], result=result.to_dict() if again["passed"] else None,
                      reason="passes the gates and confirm" if again["passed"] else "fails confirm")  # fmt: skip
        return (result, "repair") if again["passed"] else (None, None)

    def _fallback(self, stage: Stage, st: dict, winner: Candidate, seed: Candidate | None):
        """The next-best confirmed version, with the seed offered as a last resort."""
        tried = st.setdefault("fallbacks", [])
        last = next(gen for gen in reversed(st["generations"]) if gen.get("selection"))
        selection = last["selection"]
        eligible = selection.get("eligible", selection["passed"])
        for label in selection["ranked"]:
            candidate = Candidate.from_dict(last["candidates"][label])
            if not eligible[label] or candidate.commit == winner.commit:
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

    def _grades(self, stage: Stage, st: dict, candidates: Sequence[Candidate], *,
                slot: Path | None = None, slots: Sequence[Path] = ()) -> dict[str, Verdict]:
        """Each candidate's verdict on the stage's gating and measure tiers, graded together; stored by commit.

        Every candidate is graded on the same programs (``MERLIN_EVAL_SEED``: the stage's selection seed)
        against the same baseline (the stage's seed), at ``GRADE``; a commit graded before is not graded again.
        """
        found = {c.label: self._stored(stage, c.commit) for c in candidates}
        todo = list({c.commit: c for c in candidates if found[c.label] is None}.values())
        if todo:
            tiers = [t for t in self.plan.base.tiers if t.name in stage.tiers and not t.final and not t.advisory]
            out = self._dir(stage) / "grades"
            ladder = self._ladder(stage, st, tiers, slot or out)

            def grade(candidate):
                peers = tuple(out / "trees" / peer.commit[:12] for peer in todo if peer != candidate)
                started = time.monotonic()
                peers += tuple(path for path in slots if path != slot)
                verdict = self._grade(ladder, candidate, slot or out, deny=peers)
                write_json(out / f"{candidate.commit}.timing.json", {
                    "wall_seconds": round(time.monotonic() - started, 3),
                    "completed_at": time.time(),
                })
                return verdict

            with ThreadPoolExecutor(max_workers=len(todo)) as pool:
                graded = list(pool.map(grade, todo))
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

    def _grade(self, ladder: Ladder, candidate: Candidate, out: Path, *, deny: Sequence[Path] = ()) -> Verdict:
        tree = out / "trees" / candidate.commit[:12]
        if deny:
            def concealed(grader):
                paths = [grader.env.get("MERLIN_LOOP_DENY", ""), *map(str, deny)]
                return dataclasses.replace(grader, env=grader.env | {
                    "MERLIN_LOOP_DENY": os.pathsep.join(filter(None, paths)),
                })

            ladder = dataclasses.replace(ladder, graders=[concealed(g) for g in ladder.graders],
                                         measure=[concealed(g) for g in ladder.measure],
                                         advisory=[concealed(g) for g in ladder.advisory])
        shutil.rmtree(tree, ignore_errors=True)
        try:
            versions.extract(Path(candidate.source) / "oot.git", candidate.commit, tree)
            log.info("grading %s (%s)", candidate.label, candidate.commit[:12])
            (out / candidate.commit[:12]).mkdir(parents=True, exist_ok=True)
            from merlin.agent.nodes.steps.background import Grades

            run_dir = out / candidate.commit[:12]
            with Grades(ladder, run_dir) as grades:
                return grades.now(ladder, tree, 0)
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
        ladder = self._ladder(stage, st, tiers, out, complete=True)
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

    def _ladder(self, stage: Stage, st: dict, tiers: Sequence[GradeTier], directory: Path, *,
                complete: bool = False, held_out: bool = False, baseline_root: Path | None = None) -> Ladder:
        """A ladder of ``tiers`` with the environment the architect gives tiers, for versions outside any run."""
        base = self.plan.base
        ladder = ladder_from_tiers(tiers, complete=complete,
                                   parallel_measures=base.grading.parallel_measures,
                                   parallel_gates=base.grading.parallel_gates)
        if held_out and self.plan.replay_objective:
            # Only the cloned measurement commands already support isolated
            # concurrent execution. Leave user-defined final checks in order.
            ladder.parallel_gates = min(ladder.parallel_gates, ladder.parallel_measures)
            for grader in ladder.graders:
                tier = grader.tier
                if tier.final and tier.name.startswith("replay-") and not tier.exclusive:
                    grader.tier = dataclasses.replace(tier, gate_group="replay")
        executions = self.top / "execution-receipts" if stage.reuse_executions and not complete and not held_out else None
        config = dataclasses.replace(base, run_dir=self.top, workspace=directory / "trees", execution_receipts=executions)
        deny = hidden_paths(config, self.extra_deny)
        env = {**cpu.env(cpu_pool.GRADE), "MERLIN_LOOP_DENY": os.pathsep.join(str(p) for p in deny),
               "MERLIN_EVAL_SEED": str(st["select_seed"])}  # fmt: skip
        seed = Candidate.from_dict(st["seed"])
        if seed is not None:
            baseline = self._baseline(stage, seed, root=baseline_root)
            env["MERLIN_BASELINE"] = str(baseline)
            receipts = _baseline_receipts(self.plan, stage)
            if receipts is not None:
                env["MERLIN_BASELINE_RECEIPTS"] = str(baseline.with_name(receipts.name))
        from merlin.contracts.isa.policy import EXCLUDE_HW_CTRL

        env[EXCLUDE_HW_CTRL] = str(int(base.exclude_hw_ctrl))
        if base.oot and base.oot.design_input:
            env["MERLIN_OOT_DESIGN"] = str(base.inputs[base.oot.design_input])
        if base.oot and base.oot.author_lowering:
            env["MERLIN_AGENT_AUTHORS_LOWERING"] = "1"
        if base.compiler_profile:
            env["MERLIN_COMPILER_PROFILE"] = base.compiler_profile
        if base.native_target:
            env["MERLIN_NATIVE_TARGET"] = base.native_target
        if (stage.team and not complete and not held_out
                and (self.plan.workflow or {}).get("allocation") == "adaptive"):
            env[cpu_pool.INTEGRATION_ENV] = "1"
        if executions is not None:
            env["MERLIN_EXECUTION_RECEIPTS"] = str(executions)
        for grader in (*ladder.graders, *ladder.measure, *ladder.advisory):
            grader.env.update(env)
            if seed is not None and "--baseline-from-env" in grader.tier.argv:
                # The controller compiles both trees. The paired evaluator hides each
                # tree from the other when it builds their separate sandboxes.
                grader.env["MERLIN_LOOP_DENY"] = os.pathsep.join(str(p) for p in deny if p != baseline.resolve())
            if grader.tier.final:  # a held-out tier: the run's evaluation seed, as the architect's final grade
                grader.env["MERLIN_FINAL"] = "1"
                if held_out:
                    grader.env["MERLIN_FROZEN_EVALUATION"] = "1"
                if base.eval_seed is not None:
                    grader.env["MERLIN_EVAL_SEED"] = str(base.eval_seed)
            if not held_out:
                grader.deadline = self._deadlines()[1]
        return ladder

    def _with_deadlines(self, config: RunConfig) -> RunConfig:
        authoring, grading = self._deadlines()
        return dataclasses.replace(config, authoring_deadline=authoring, grading_deadline=grading)

    def _baseline(self, stage: Stage, seed: Candidate, *, root: Path | None = None) -> Path:
        path = (root or self._dir(stage)) / "baseline"
        if not path.is_dir():
            versions.extract(Path(seed.source) / "oot.git", seed.commit, path)
        return path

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
            version = released(run_dir, label) if status == "done" and state.stop_reason != StopReason.AUDIT_FAILED else None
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
        deny = [self.history, self.path, self.top / "utilization.jsonl", *self.extra_deny, *(p for p in planned if p != own)]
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
               repair: Mapping[str, Any] | None = None, budget: Mapping[str, Any] | None = None,
               assignment: Sequence[dict] = (), replay: bool = False, witnesses=(), dense_cases=()) -> str:  # fmt: skip
        """The stage section of every round's brief (``prompts/turns/stage.md``)."""
        level = stage_config(self.plan, stage, self.top, seed=None).experiment.feedback_level
        o = stage.objective
        if stage.goal:
            goal = stage.goal
        elif o is not None:
            goal = prompts.render("turns/stage/goal-objective", metric=o.metric, measurement=objective_measurement(o))
        else:
            goal = prompts.render("turns/stage/goal-pass")
        if repair is not None:  # a functional-style run: the stage's objective stays visible, not deciding
            kept = prompts.render("turns/stage/keep-objective", metric=o.metric, measurement=objective_measurement(o)) if o else ""
            goal = prompts.render("turns/stage/goal-repair", objective=kept).rstrip()
            position = prompts.render("turns/stage/repair", regressed=self._regressed(repair, level))
        elif integration is not None:
            listed = "\n".join(f"- `{label}`: " + ", ".join(f"`{p}`" for p in paths) if paths else
                               f"- `{label}`: no report or notes" for label, paths in integration.items())  # fmt: skip
            position = prompts.render("turns/stage/integration", generation=generation + 1,
                                      generations=stage.generations, losers=listed)  # fmt: skip
        else:
            if stage.team and stage.arms == 1:
                position = "You own the entire compiler. Choose which optimizations to investigate and in what order."
                if self.plan.base.codex.helpers:
                    position += (" You may delegate independent analysis, tests or profiling to subagents. "
                                 "Choose when this helps. Keep shared interface changes under your control.")
            elif stage.team:
                position = prompts.text("turns/stage/team-lead" if arm == 0 else "turns/stage/team-specialist")
            else:
                position = prompts.render("turns/stage/arm", generation=generation + 1, generations=stage.generations,
                                          arm=arm + 1, arms=stage.arms)  # fmt: skip
            if stage.focus:
                if stage.arms == 1:
                    position += "\n\n" + stage.focus[arm]
                else:
                    position += "\n\n" + prompts.render("turns/stage/focus", focus=stage.focus[arm])
                if stage.specialists:
                    from merlin.agent.specialists import ownership

                    passes, tests, notes = ownership(stage.specialists)[stage.specialists[arm]]
                    position += (f"\n\nOwn {passes} and {tests}. Keep a change record in {notes}. "
                                 "Keep shared interfaces stable. Let the lead coordinate module moves.")
                    if stage.team and self.plan.base.oot and self.plan.base.oot.flavor == "xdsl":
                        position += (f" For a target dialect rewrite, define run(text) or run_with_context(text, context) "
                                     f"in {passes}__init__.py and register it in {passes}pass.json with name, after "
                                     "and integer order. Use an existing output level. For an alternative conversion, "
                                     f"own conversion/<step>/rules/{stage.specialists[arm].replace('-', '_')}.py. "
                                     "Define try_convert(text, context) returning complete next-level IR or None to "
                                     "decline. Rules run alphabetically before the shared fallback. Delegate shared "
                                     "wiring or rule priority conflicts to the lead.")
            if assignment and _at_least(level, "performance"):
                position += "\n\nPrioritize missing timings and regressions, then low attainment and large cycle gaps."
                families = sorted({row["tier"] for row in assignment if row.get("tier") != stage.objective.tier
                                   and "tier" in row and row["cycles"] is None})
                if families:
                    position += "\n- Missing timing in " + ", ".join(f"`{family}`" for family in families)
                for row in assignment:
                    if stage.case_tiers and row["case"] not in dense_cases:
                        continue
                    detail = f"estimated {row['cycles']} cycles" if row["cycles"] is not None else "timing missing"
                    if row.get("speedup") is not None:
                        detail += f", {row['speedup']:.3g}× relative to baseline"
                    if row.get("busy_resource") is not None:
                        detail += f", most modeled busy cycles on `{row['busy_resource']}`"
                    position += f"\n- `{row['case']}` · {detail}"
            if stage.early_tuning:
                position += ("\n\nUse development_status() for sanitized failures and provisional timings. Tune passing cases now. "
                             "Provisional timings never count towards promotion.")
            if replay:
                position += ("\n\nCheckpoint working changes with `development_checkpoint()` and continue working. "
                             "Use `development_checkpoint(explore=true)` to compare an untested declared knob on spare CPUs. "
                             "Collect comparisons together with `development_results(jobs=[...])`. "
                             "Run `development_replay(case=..., wait=false)` around a focused change. "
                             "Collect it with `development_result(job=...)`.")
                if witnesses:
                    position += " Inspect the actual placed input and its ABI with `development_witness(case=...)`."
                if dense_cases:
                    position += "\nDense replay IDs: " + ", ".join(f"`{case}`" for case in dense_cases)
                for case in witnesses:
                    position += f"\n- `{case}`"
        budget = dataclasses.replace(self.plan.base.budget, **{**stage.budget, **(budget or {})})
        return prompts.render(
            "turns/stage",
            stage=stage.name,
            goal=goal,
            position=position,
            gates=self._gate_lines(stage, st),
            incumbent=self._incumbent_lines(stage, incumbent, level),
            budget=_budget_lines(budget, remaining_authoring=self._remaining_authoring()),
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
        required = stage.objective.tiers if stage.objective else ()
        if required:
            lines.append(f"- Required for a score: {_ticks(required)}.")
        measures = [n for n in stage.tiers if self.plan.tier(n).measure and n not in required]
        if measures:
            lines.append(f"- Measured, never gating: {_ticks(measures)}.")
        if stage.objective and stage.objective.minimums:
            o = stage.objective
            floors = ", ".join(f"`{tier}` ≥ {minimum:g}" for tier, minimum in o.minimums.items())
            lines.append(f"- A candidate needs {o.metric} at these thresholds to qualify for timed selection: {floors}.")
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
        lines = [head, "", f"- Gating checks: {grade.tally} pass"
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
                lines.extend(timing_gaps(metrics, tier))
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
    value, best = metric(new, objective), metric(old, objective)
    if value is None:
        return f"the integration result has no {objective.metric}"
    return (f"the integration result's {objective.metric} {value:.4g} is not {objective.min_gain:.0%} above the "
            f"winner's {best:.4g}")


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


def _budget_lines(b: Budget, *, remaining_authoring: float | None = None) -> str:
    cut = f"A turn is cut after {b.round_timeout_s:,.0f} seconds."
    lines = [f"- {cut}" if b.max_rounds is None else f"- At most {b.max_rounds} round{'' if b.max_rounds == 1 else 's'}. {cut}"]
    if b.stagnation_rounds:
        lines.append(f"- Change strategy after two repeated or blocked turns. Checkpoint after {b.stagnation_rounds} "
                     "identical snapshots or blocked turns without progress.")
    if b.plateau_rounds:
        lines.append(f"- The run stops after {b.plateau_rounds} rounds in a row without an improvement.")
    if remaining_authoring is not None:
        lines.append(f"- About {int(remaining_authoring):,} seconds remained on the stage authoring wall clock "
                     "when this arm brief was prepared. The clock runs on while a round is graded.")
    if b.max_wall_s is not None:
        lines.append(f"- The agent-active time cap is {b.max_wall_s:,.0f} seconds.")
    if b.max_total_tokens is not None:
        lines.append(f"- At most {b.max_total_tokens:,} tokens.")
    if b.max_cost_usd is not None:
        lines.append(f"- At most {b.max_cost_usd:.2f} USD.")
    return "\n".join(lines)


# ---- status -------------------------------------------------------------------------------------------


def describe(record: Mapping[str, Any]) -> list[str]:
    """Per-stage progress lines for ``merlin agent status``."""
    lines = [f"{record.get('name')}: {len(record['stages'])} stages, {record.get('status', 'running')}"]
    if cutoff := record.get("cutoff"):
        lines.append(f"  stopped at {cutoff.replace('-', ' ')}")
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
            if team := gen.get("team"):
                proposals = team.get("proposals", {}).values()
                queued = sum(row["status"] == "queued" for row in proposals)
                parts.append(f"team {team.get('accepted', 0)} accepted, {queued} pending")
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
