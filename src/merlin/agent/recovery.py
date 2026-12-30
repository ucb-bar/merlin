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


def _proposals(run, assigned):
    """An exact tie on a provisional witness can hide a repair on other inputs.

    Keep at most one distinct challenger. Both must pass the same independent
    family comparison and the full promotion gates before replacing the winner.
    """
    if run.best_round is None or run.stop_reason == "audit_failed":
        return []

    def eligible(row):
        verdict = row.verdict_obj
        return (row.commit and not row.pending and row.audit.get("clean", True)
                and verdict.passed and not verdict.error
                and all(verdict.measured.get(t, {}).get("passed") for t in assigned))

    def witness(row):
        metrics = row.verdict_obj.measured[assigned[0]].get("metrics", {})
        cycles = metrics.get("cycles_by_program")
        if metrics.get("provisional") is True and isinstance(cycles, dict) and len(cycles) == 1:
            value = next(iter(cycles.values()))
            if type(value) in (float, int) and value > 0:
                return cycles

    best = run.round(run.best_round)
    if not eligible(best):
        return []
    if len(assigned) == 1 and best.digest and (trigger := witness(best)):
        for row in reversed(run.rounds[:run.decided]):
            if (row.digest and row.digest != best.digest and row.commit != best.commit
                    and eligible(row) and witness(row) == trigger):
                return [best, row]
    return [best]


def _smoke_gate(tier, program):
    """Check the triggering witness after each edit, retaining its original evidence contract."""
    argv = tier.argv
    if "grade-panel" not in argv or "--case" in argv or tier.measure or tier.advisory or tier.final:
        raise stages.RunError("a tuning trigger must come from a dedicated development panel")
    if "--development-family" in argv:
        # A public family panel is a directory for a full run and a file for its binding.
        # Keep that binding and use the selected case for this worker only.
        argv = tuple("--development-case" if x == "--development-family" else x for x in argv)
    return dataclasses.replace(tier, argv=(*argv, "--case", program))


def _worker(driver, stage, team, seed, path, name, *, trigger=None):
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
        objective = team.objective.for_tier(assigned[0])
        if trigger:
            dedicated = driver.plan.workflow["families"][name]["evidence_tiers"]
            if trigger["tier"] not in dedicated or trigger["tier"] not in stage.early_specialists[name]:
                raise stages.RunError("unassigned tuning witness")
            tiers = tuple(t for t in tiers if t not in dedicated or t == trigger["tier"])
            if len(assigned) == 1:
                config = dataclasses.replace(config, tuning_witness=(trigger["tier"], trigger["program"]))
                objective = dataclasses.replace(objective, metric="cases_per_million_cycles", target=None)
            config = dataclasses.replace(config, tiers=tuple(
                _smoke_gate(t, trigger["program"]) if t.name == trigger["tier"] else t for t in config.tiers
            ))
        owner = name.replace("-", "_")
        brief = (
            f"Provisional tuning only. {team.focus[index]} Own dialect/transforms/passes/{owner}/ "
            f"and tests/{owner}/. Keep shared interfaces stable. Verify {', '.join(assigned)}. "
            "Put new implementation in the owned module and keep any shared entry-point edit minimal. "
            "Only independent integration can qualify the complete compiler."
            + (f" Start from {trigger['program']}. This one execution passed. Other checks are still independent. "
               "Each edit rechecks the same case and ranks complete timings by inverse cycles. Try adjacent shapes too." if trigger else "")
        )
        config = dataclasses.replace(
            config,
            tiers=tuple(t for t in config.tiers if t.name in tiers),
            objective=objective,
            grade_seed=False,
            baseline_receipts=None,
            comparison_baseline=None,
        )
    assignment = config.bound("development").get("assignment")
    if assignment:
        public = json.loads(assignment.read_text())
        cases = [*public.get("functional", ()), *public.get("cases", ()), *public.get("timing", ())]
        brief += (" Checkpoint with development_checkpoint() and collect with development_results(jobs=[...]). "
                  "Use development_replay on these public witnesses: " + ", ".join(cases))
    config = dataclasses.replace(
        config,
        stage_brief=brief,
        prioritize_checks=True,
        grading=dataclasses.replace(config.grading, lanes=1),
        codex=dataclasses.replace(config.codex, helpers=0),
    )
    config.validate()
    return driver._with_deadlines(config)


def recover(driver, stage, st, gen, winner=None):
    """Finish provisional workers and validate their changes against a qualified compiler."""
    root = driver._dir(stage) / f"gen-{gen['index']}" / "recovery"
    ranked = gen["selection"]["ranked"]
    if not ranked or (winner is None and driver._remaining_authoring() == 0):
        return winner
    seed = winner or stages.Candidate.from_dict(gen["candidates"][ranked[0]])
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
    early = gen.get("concurrent", {}).get("workers", {})
    names = (["repair"] if winner is None else []) + list(dict.fromkeys([*early, *(eligible if winner is None else [])]))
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
        if status == "done" or name in early:
            continue
        config = _worker(driver, stage, team, seed, path, name)
        if name == "repair" and not any(t.advisory or t.measure for t in config.tiers):
            receipt = driver._dir(stage) / "grades" / f"{seed.commit}.json"
            if receipt.is_file() and config.eval_seed == st["select_seed"]:
                config = dataclasses.replace(config, seed_grade=(seed.commit, st["select_seed"], receipt))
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
    if any(name in early and stages.run_status(root / name) == "resume" for name in incomplete):
        return winner if driver._grading_expired() else "interrupted"
    if "repair" in incomplete:
        return None if driver._grading_expired() else "interrupted"

    # First qualify the repair. A local speedup cannot replace an unresolved correctness gate.
    repair = winner or stages.Candidate.from_dict(driver._outcome(root / "repair", "repair").get("version"))
    if not repair or driver._grading_expired():
        return winner
    full = driver._grades(stage, st, [repair])[repair.label]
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
        str(Path(repair.source) / "oot.git"),
        repair.commit,
    )
    protected = []
    for name, path in zip(names, paths, strict=True):
        if name == "repair" or driver._grading_expired() or name in incomplete:
            continue
        run = RunState.load(path)
        assigned = team.case_tiers[team.specialists.index(name)]
        rows = _proposals(run, assigned)
        if not rows:
            continue
        base = early[name]["base"] if name in early else seed.commit
        if not run.seed or run.seed["commit"] != base:
            raise stages.RunError(f"{name} proposal does not match the recorded development base")
        proposal = log["proposals"][name] = {"commit": rows[0].commit, "base": base, "trials": []}
        comparisons = []
        for row in rows:
            attempt = {"commit": row.commit, "round": row.index}
            proposal["trials"].append(attempt)
            versions.git(history, "fetch", "--quiet", "--no-tags", str(path / "oot.git"), row.commit)
            combined, reason = versions.combine(history, base, winner.commit, row.commit)
            if not combined:
                attempt["reason"] = reason
                continue
            versions.git(history, "update-ref", f"refs/merlin/recovery/{combined}", combined)
            attempt["combined"] = combined
            comparisons.append((stages.Candidate(name, str(driver.top), combined), attempt))
        if not comparisons:
            proposal["reason"] = proposal["trials"][0]["reason"]
            continue
        # Qualify each exact integrated commit once on the complete release
        # ladder. Only compare timings for commits that passed that ladder.
        measures = [*assigned, *protected]
        measurements = [t for t in driver.plan.base.tiers if t.name in measures]
        split = (not stage.objective
                 and not any(t.measure for t in driver.plan.base.tiers if t.name in stage.tiers)
                 and {t.name for t in measurements if t.measure and not (t.final or t.advisory)} == set(measures))
        if split:
            trees = [tree.relabel(f"{name}-{i}") for i, (tree, _) in enumerate(comparisons)]
            proofs = driver._grades(stage, st, trees)
            if driver._grader_error(stage, proofs):
                return winner if driver._grading_expired() else "interrupted"
            ready = []
            for tree, comparison in zip(trees, comparisons, strict=True):
                _, attempt = comparison
                proof = proofs[tree.label]
                attempt["release_passed"] = proof.passed
                if proof.passed:
                    ready.append(comparison)
                else:
                    attempt["reason"] = "failed full stage recheck"
            if not ready:
                proposal["reason"] = proposal["trials"][0]["reason"]
                driver._save()
                continue
            comparisons = ready
        # Both sides share the same baseline and selection seed. Never reuse
        # provisional timings or populate the next team's baseline cache.
        trial = dataclasses.replace(team, tiers=tuple(measures) if split else (*stage.tiers, *measures))
        tiers = [t for t in driver.plan.base.tiers if t.name in trial.tiers and not (t.final or t.advisory)]
        folder = root / "comparisons" / name
        ladder = driver._ladder(trial, dict(st, seed=repair.to_dict()), tiers, folder, baseline_root=root)
        objective = team.objective.for_tier(assigned[0])
        scores = []
        pair = (winner, *(candidate for candidate, _ in comparisons))

        def compare(tree):
            peers = (folder / "trees" / other.commit[:12] for other in pair if other != tree)
            return driver._grade(ladder, tree, folder, deny=tuple(peers))

        lanes = integration_width(team, root / "baseline")
        with ThreadPoolExecutor(max_workers=min(len(pair), lanes)) as pool:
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
        if driver._grader_error(trial, {tree.commit: v for tree, v in zip(pair, grades, strict=True)}):
            return winner if driver._grading_expired() else "interrupted"
        before = scores[0]
        proposal.update(measures=measures, before=before)
        qualified = []
        for (candidate, attempt), grade, after in zip(comparisons, grades[1:], scores[1:], strict=True):
            attempt["after"] = after
            if reason := lost_cases(grades[0], grade):
                attempt["reason"] = reason
            elif (
                any(x is None for x in before + after)
                or any(y < x for x, y in zip(before, after, strict=True))
                or not any(stages.improves(after[i], before[i], objective.min_gain) for i in range(len(assigned)))
            ):
                attempt["reason"] = "no independently verified gain without regression"
            else:
                qualified.append((candidate, attempt))
        for candidate, attempt in sorted(qualified, key=lambda item: item[1]["after"][0], reverse=True):
            # On split ladders the proof is already bound to this exact commit.
            proof = driver._stored(stage, candidate.commit) if split else driver._grades(stage, st, [candidate])[name]
            if proof.error:
                return winner if driver._grading_expired() else "interrupted"
            if proof.passed:
                proposal.update(attempt, accepted=True)
                protected.extend(assigned)
                winner = candidate
                break
            attempt["reason"] = "failed full stage recheck"
        else:
            proposal["reason"] = proposal["trials"][0]["reason"]
    log["winner"] = winner.commit
    driver._save()
    return winner
