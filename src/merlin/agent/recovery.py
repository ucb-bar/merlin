"""Isolate partial development work. Only the full stage can promote a compiler."""

from __future__ import annotations

import dataclasses
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from merlin.agent import stages
from merlin.agent.config import Seed
from merlin.agent.state import RunState
from merlin.agent.study import Job
from merlin.agent.team import author_width, integration_width, lost_cases
from merlin.oot.repository import versions


def passed_gates(verdict):
    """Require positive evidence. A missing tier cannot admit a worker."""
    if verdict.error:
        return set()
    seen = {check.name.partition("/")[0] for check in verdict.checks if check.passed}
    failed = {check.name.partition("/")[0] for check in verdict.failing()}
    return seen - failed


def readiness(requirements, verdict):
    """Record exactly which declared gates keep each family out of the worker pool."""
    verified = passed_gates(verdict)
    return {role: sorted(set(required) - verified) for role, required in requirements.items()}


def alternate(run_dir, label):
    """One distinct, audited runner-up for independent selection on a failed release."""
    run = RunState.load(run_dir)
    if run.best_round is None or run.stop_reason == "audit_failed":
        return None
    best = run.round(run.best_round)
    if best.verdict_obj.passed or not best.digest:
        return None
    eligible = [
        r
        for r in run.rounds[: run.decided]
        if r.digest
        and r.digest != best.digest
        and r.commit
        and not r.pending
        and r.audit.get("clean", True)
        and not r.verdict_obj.error
        and r.verdict_obj.n_passed
    ]
    if not eligible:
        return None
    row = max(eligible, key=lambda r: (r.verdict_obj.progress_key(), r.index))
    return stages.Candidate(f"{label}-round-{row.index}", str(run_dir), row.commit)


def _worker(driver, stage, team, seed, path, name):
    source = Seed(Path(seed.source), seed.commit)
    if name == "repair":
        config = stages.stage_config(driver.plan, stage, path, seed=source)
        config = driver._worker_config(config, stage, 0, ())
        brief = (
            "Repair the remaining correctness failures. Check the independent seed grade. "
            "Keep working paths stable. Other workers are exploring isolated improvements."
        )
        config = dataclasses.replace(config, grade_seed=True, early_gates=())
    else:
        index = team.specialists.index(name)
        assigned = team.case_tiers[index]
        config = stages.stage_config(driver.plan, team, path, seed=source, budget=stage.early_budget)
        config = driver._worker_config(config, team, index, ())
        tiers = (*stage.early_specialists[name], *assigned)
        owner = name.replace("-", "_")
        brief = (
            f"Provisional tuning only. {team.focus[index]} Own dialect/transforms/passes/{owner}/ "
            f"and tests/{owner}/. Keep shared interfaces stable. Verify {', '.join(assigned)}. "
            "Only independent integration can qualify the complete compiler."
        )
        config = dataclasses.replace(
            config,
            tiers=tuple(t for t in config.tiers if t.name in tiers),
            objective=dataclasses.replace(team.objective, tier=assigned[0], minimums={}),
            grade_seed=False,
            baseline_receipts=None,
            comparison_baseline=None,
        )
    assignment = config.bound("development").get("assignment")
    if assignment:
        public = json.loads(assignment.read_text())
        cases = [*public.get("cases", ()), *public.get("timing", ())]
        brief += " Checkpoint working changes with development_checkpoint(). Use development_replay on these public witnesses: " + ", ".join(cases)
    config = dataclasses.replace(
        config,
        stage_brief=brief,
        prioritize_checks=True,
        grading=dataclasses.replace(config.grading, lanes=1),
        codex=dataclasses.replace(config.codex, helpers=0),
    )
    config.validate()
    return driver._with_deadlines(config)


def recover(driver, stage, st, gen):
    """Start one repair owner and independently eligible specialists on the same frozen tree."""
    root = driver._dir(stage) / f"gen-{gen['index']}" / "recovery"
    ranked = gen["selection"]["ranked"]
    if not ranked or driver._remaining_authoring() == 0:
        return None
    seed = stages.Candidate.from_dict(gen["candidates"][ranked[0]])
    grade = driver._stored(stage, seed.commit)
    if grade is None or grade.error:
        return None
    team = next(s for s in driver.plan.stages[driver.plan.stages.index(stage) + 1 :] if s.team)
    verified = passed_gates(grade)
    missing = readiness(stage.early_specialists, grade)
    eligible = [name for name, blocked in missing.items() if not blocked]
    scores = {}
    if driver.plan.workflow and driver.plan.workflow.get("allocation") != "fixed":
        from merlin.agent.workflow import order, priority

        scores = priority(driver.plan.workflow, grade.metrics_by_tier)
        eligible = order(eligible, scores)
    names = ["repair", *eligible]
    log = gen.setdefault(
        "recovery",
        {
            "started_at": time.time(),
            "base": seed.commit,
            "verified_gates": sorted(verified),
            "workers": names,
            "public_priority": scores,
            "author_lanes": author_width(driver, team, len(names)),
            "missing_gates": missing,
            "proposals": {},
        },
    )
    names = log["workers"]
    paths = [root / name for name in names]
    jobs = []
    for name, path in zip(names, paths, strict=True):
        status = stages.run_status(path)
        if status == "done":
            continue
        config = _worker(driver, stage, team, seed, path, name)
        if config.budget.max_wall_s:
            end = log["started_at"] + config.budget.max_wall_s
            config = dataclasses.replace(config, authoring_deadline=min(config.authoring_deadline or end, end))
        args = (config, status == "resume", driver._others(path, planned=paths), driver.architect)
        jobs.append(Job(name, path, status, stages._run_arm, args))
    driver._save()
    errors = driver._launch(jobs, log["author_lanes"])
    incomplete = {name for name, path in zip(names, paths, strict=True) if stages.run_status(path) != "done"}
    incomplete.update(job.name for job, _ in errors)
    log["incomplete"] = sorted(incomplete)
    driver._save()
    if "repair" in incomplete:
        return None if driver._grading_expired() else "interrupted"

    # First qualify the repair. A local speedup cannot replace an unresolved correctness gate.
    repair = stages.Candidate.from_dict(driver._outcome(paths[0], "repair").get("version"))
    if not repair or driver._grading_expired():
        return None
    full = driver._grades(stage, st, [repair])["repair"]
    log["repair"] = repair.to_dict()
    if full.error:
        return "interrupted"
    if not full.passed:
        return None
    winner = repair
    history = driver.history
    versions.init(history)
    versions.git(
        history,
        "fetch",
        "--quiet",
        "--no-tags",
        str(paths[0] / "oot.git"),
        repair.commit,
    )
    protected = []
    for name, path in zip(names[1:], paths[1:], strict=True):
        if driver._grading_expired() or name in incomplete:
            continue
        run = RunState.load(path)
        if run.best_round is None or run.stop_reason == "audit_failed":
            continue
        row = run.round(run.best_round)
        assigned = team.case_tiers[team.specialists.index(name)]
        if not row.commit or not row.audit.get("clean", True) or not row.verdict_obj.passed:
            continue
        if not all(row.verdict_obj.measured.get(t, {}).get("passed") for t in assigned):
            continue
        proposal = log["proposals"].setdefault(name, {"commit": row.commit})
        versions.git(history, "fetch", "--quiet", "--no-tags", str(path / "oot.git"), row.commit)
        combined, reason = versions.combine(history, seed.commit, winner.commit, row.commit)
        if not combined:
            proposal["reason"] = reason
            continue
        versions.git(history, "update-ref", f"refs/merlin/recovery/{combined}", combined)
        candidate = stages.Candidate(name, str(driver.top), combined)
        # Isolate the grades from the subsequent team's baseline and the functional cache.
        measures = [*assigned, *protected]
        trial = dataclasses.replace(team, tiers=(*stage.tiers, *measures))
        tiers = [t for t in driver.plan.base.tiers if t.name in trial.tiers and not (t.final or t.advisory)]
        folder = root / "comparisons" / name
        ladder = driver._ladder(trial, dict(st, seed=repair.to_dict()), tiers, folder, baseline_root=root)
        objective = dataclasses.replace(team.objective, tier=assigned[0], minimums={})
        scores = []
        if winner.commit == candidate.commit:
            proposal["reason"] = "no compiler change"
            continue
        pair = (winner, candidate)

        def compare(tree):
            peers = (folder / "trees" / other.commit[:12] for other in pair if other != tree)
            return driver._grade(ladder, tree, folder, deny=tuple(peers))

        lanes = integration_width(team, root / "baseline")
        with ThreadPoolExecutor(max_workers=min(2, lanes)) as pool:
            grades = list(pool.map(compare, pair))
        for tree, verdict in zip(pair, grades, strict=True):
            stages.write_json(folder / f"{tree.commit}.json", verdict.to_dict())
            scores.append(
                [
                    stages.metric(verdict, dataclasses.replace(objective, tier=t))
                    if verdict.passed and not verdict.error and verdict.measured.get(t, {}).get("passed")
                    else None
                    for t in measures
                ]
            )
        before, after = scores
        proposal.update(combined=combined, measures=measures, before=before, after=after)
        if reason := lost_cases(*grades):
            proposal["reason"] = reason
            continue
        if (
            any(x is None for x in before + after)
            or any(y < x for x, y in zip(before, after, strict=True))
            or not any(stages.improves(after[i], before[i], objective.min_gain) for i in range(len(assigned)))
        ):
            proposal["reason"] = "no independently verified gain without regression"
            continue
        proof = driver._grades(stage, st, [candidate])[name]
        if proof.passed and not proof.error:
            proposal["accepted"] = True
            protected.extend(assigned)
            winner = candidate
    return winner
