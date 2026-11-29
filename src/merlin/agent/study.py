"""Studies: many runs of one task that differ only in what the agent is granted.

A study file names one run config and a list of *arms* (a level plus an ablation),
each repeated ``repeats`` times::

    {"name": "gemmini-raw-matmul",
     "run": "run.json",
     "repeats": 2,
     "arms": [{"level": 1}, {"level": 2}, {"level": 2, "without": ["design"]}, {"level": 3}, {"level": 4}]}

Every arm uses the same task, grader, budget, model and effort, so the grant is
the only thing that varies; the architect records it as the grant id. Each run
goes to ``<out>/<grant id>/rep-<k>``. Running a study again skips finished runs
and resumes interrupted ones, so a study can be stopped and restarted at will.
``results.json`` and ``results.md`` aggregate the finished runs per grant id.
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from merlin.agent.architect import Architect, RunError, resolve_grant
from merlin.agent.config import ConfigError, Experiment, RunConfig, load_config
from merlin.agent.nodes.steps.decide import StopReason
from merlin.agent.nodes.tools import unavailable
from merlin.agent.state import STATE_FILE, RunState


@dataclass(frozen=True)
class Study:
    name: str
    path: Path
    run_config: Path
    out: Path
    repeats: int
    arms: tuple[Experiment, ...]


@dataclass(frozen=True)
class PlannedRun:
    grant: str
    repeat: int
    experiment: Experiment
    run_dir: Path

    @property
    def status(self) -> str:
        """``new``, ``resume`` (interrupted, resumable) or ``done``."""
        if not (self.run_dir / STATE_FILE).is_file():
            return "new"
        reason = RunState.load(self.run_dir).stop_reason
        if reason and not StopReason(reason).resumable:
            return "done"
        return "resume"


def load_study(path: Path, *, out: Path | None = None) -> Study:
    path = path.resolve()
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    name = str(raw.get("name") or path.stem)
    arms = tuple(
        Experiment(
            level=int(arm["level"]),
            add=tuple(str(t) for t in arm.get("with", ())),
            drop=tuple(str(t) for t in arm.get("without", ())),
        )
        for arm in raw.get("arms", ())
    )
    if not arms:
        raise ConfigError(f"{path}: a study needs at least one arm")
    repeats = int(raw.get("repeats", 1))
    if repeats < 1:
        raise ConfigError(f"{path}: repeats must be at least 1")
    resolved_out = out or (
        path.parent / raw["out"] if raw.get("out") else Path.cwd() / "out" / "agent" / "studies" / name
    )
    return Study(
        name, path, (path.parent / raw.get("run", "run.json")).resolve(), resolved_out.resolve(), repeats, arms
    )


def arm_config(study: Study, experiment: Experiment, run_dir: Path) -> RunConfig:
    config = load_config(study.run_config, run_dir=run_dir)
    return dataclasses.replace(config, experiment=experiment, workspace=run_dir / "workspace")


def plan(study: Study) -> tuple[list[PlannedRun], list[str]]:
    """Every run of the study, and the problems that would make it invalid or incomparable."""
    runs, problems, seen = [], [], {}
    for experiment in study.arms:
        config = arm_config(study, experiment, study.out / "_plan")
        try:
            grant = resolve_grant(config)
        except RunError as exc:
            problems.append(f"arm {experiment}: {exc}")
            continue
        if grant.id in seen:
            problems.append(f"arms {seen[grant.id]} and {experiment} grant the same tools ({grant.id})")
            continue
        seen[grant.id] = experiment
        problems += [p for p in map(unavailable, grant.tools) if p]
        for k in range(study.repeats):
            runs.append(PlannedRun(grant.id, k, experiment, study.out / grant.id / f"rep-{k}"))
    base = load_config(study.run_config, run_dir=study.out / "_plan")
    if base.codex.model is None:
        problems.append("codex.model is not pinned: runs use Codex's default model, which can change mid-study")
    if base.codex.effort is None:
        problems.append("codex.effort is not pinned: runs use Codex's default reasoning effort")
    return runs, sorted(set(problems))


def run_study(study: Study, *, only: str | None = None, architect=Architect) -> list[dict[str, Any]]:
    runs, problems = plan(study)
    blocking = [p for p in problems if "not pinned" not in p]
    if blocking:
        raise RunError("; ".join(blocking))
    for planned in runs:
        if only and planned.grant != only:
            continue
        status = planned.status
        if status == "done":
            continue
        config = arm_config(study, planned.experiment, planned.run_dir)
        others = [r.run_dir for r in runs if r.run_dir != planned.run_dir]  # no arm may read another's work
        architect(config, extra_deny=others).run(resume=status == "resume")
    return write_results(study, runs)


def write_results(study: Study, runs: list[PlannedRun]) -> list[dict[str, Any]]:
    rows = []
    for grant in dict.fromkeys(r.grant for r in runs):
        summaries = [
            json.loads((r.run_dir / "summary.json").read_text())
            for r in runs
            if r.grant == grant and (r.run_dir / "summary.json").is_file()
        ]
        planned = sum(r.grant == grant for r in runs)
        rows.append(_row(grant, planned, summaries))
    study.out.mkdir(parents=True, exist_ok=True)
    (study.out / "results.json").write_text(json.dumps({"study": study.name, "arms": rows}, indent=2) + "\n")
    (study.out / "results.md").write_text(_table(study, rows))
    return rows


def _row(grant: str, planned: int, summaries: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(values):
        values = [v for v in values if v is not None]
        return round(sum(values) / len(values), 1) if values else None

    return {
        "grant": grant,
        "planned": planned,
        "finished": len(summaries),
        "solved": sum(s["converged"] for s in summaries),
        "mean_rounds": mean(s["rounds"] for s in summaries),
        "mean_tokens": mean(s["usage"]["input_tokens"] + s["usage"]["output_tokens"] for s in summaries),
        "mean_active_wall_s": mean(s["active_wall_s"] for s in summaries),
        "usage_complete": all(s["usage_complete"] for s in summaries),
        "stop_reasons": dict(Counter(s["stop_reason"] for s in summaries)),
    }


def _table(study: Study, rows: list[dict[str, Any]]) -> str:
    lines = [
        f"# {study.name}",
        "",
        "| grant | finished | solved | mean rounds | mean tokens | mean active s | stop reasons |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        tokens = "-" if r["mean_tokens"] is None else f"{r['mean_tokens']:,.0f}" + ("" if r["usage_complete"] else "+")
        reasons = ", ".join(f"{k} {v}" for k, v in r["stop_reasons"].items()) or "-"
        lines.append(
            f"| {r['grant']} | {r['finished']}/{r['planned']} | {r['solved']} | {r['mean_rounds'] or '-'} | "
            f"{tokens} | {r['mean_active_wall_s'] or '-'} | {reasons} |"
        )
    lines += ["", "Tokens marked + are lower bounds: a turn in that arm ended without reporting usage.", ""]
    return "\n".join(lines)
