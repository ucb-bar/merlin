"""Integrate independently graded compiler changes while staged authors keep working."""

from __future__ import annotations

import dataclasses
import json
import logging
import statistics
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from merlin.agent import specialists, stages
from merlin.agent.codex.transcript import write_json
from merlin.agent.nodes.steps.brief import TEAM_FEEDBACK
from merlin.agent.nodes.steps.grade import Verdict
from merlin.agent.state import STATE_FILE, RunState
from merlin.agent.study import Job, in_processes
from merlin.common import cpu_pool
from merlin.oot.repository import versions

log = logging.getLogger("merlin.agent")


def run_generation(driver, stage, state, generation, seed) -> str:
    team = Team(driver, stage, state, generation, seed)
    return team.run()


def author_width(driver, stage, workers):
    """Allow one writer per disjoint assignment, including the repair lead.

    The CPU allowance is an upper bound on authors. Simulator jobs share
    the whole pool and can borrow otherwise unused slots between turns.
    """
    return min(driver.parallel or workers, stage.max_concurrent_authors or workers, workers, cpu_pool.capacity())


def integration_width(stage, baseline):
    """A baseline with a mutable build directory cannot be shared across grades."""
    if stage.integration_lanes > 1 and (baseline / "merlin-oot.json").exists():
        from merlin.oot.repository.manifest import load

        if load(baseline).build:
            return 1
    return stage.integration_lanes


class Team:
    def __init__(self, driver, stage, state, generation, seed):
        self.driver, self.stage, self.state = driver, stage, state
        self.generation, self.seed = generation, seed
        self.root = driver._dir(stage) / f"gen-{generation['index']}"
        self.team = generation.setdefault("team", {"incumbent": seed.to_dict(), "proposals": {}})
        self.incumbent = stages.Candidate.from_dict(self.team["incumbent"])
        self.team["ownership"] = specialists.ownership(stage.specialists)
        self.bases = self.team.setdefault("accepted_worker_bases", {})
        self.pending = deque()
        self.known = set()
        self.peak = self.team.setdefault("best_speedups", {})
        self.seed_attempted = False
        self.arms = generation.setdefault("arms", [
            {"arm": index, "specialty": stage.specialists[index] if stage.specialists else None, "role": "lead" if index == 0 else "specialist", "focus": focus,
             "base": seed.commit, "measures": stage.case_tiers[index], "run_dir": str(self.root / f"arm-{index}")}
            for index, focus in enumerate(stage.focus)
        ])
        self.directories = [Path(arm["run_dir"]) for arm in self.arms]
        self.proposals = self.team["proposals"]
        for proposal in self.proposals.values():
            if proposal["status"] == "incomplete":
                proposal["status"] = "queued"
        self.started_at = self.team.setdefault("started_at", time.time())

    def author_order(self):
        """Queue scarce author slots by public evidence, keeping the lead and ownership stable."""
        from merlin.agent.workflow import order, priority

        plan = self.driver.plan
        if not plan.workflow or plan.workflow.get("allocation") == "fixed":
            return list(range(len(self.arms)))
        if "author_order" not in self.team:
            gates = plan.stages[0]
            verdict = self.driver._stored(gates, self.seed.commit)
            scores = priority(plan.workflow, verdict.metrics_by_tier if verdict else {})
            workers = {arm["specialty"]: arm["arm"] for arm in self.arms[1:]}
            self.team["public_priority"] = scores
            self.team["author_order"] = [0, *(workers[name] for name in order(workers, scores))]
        return self.team["author_order"]

    def select_author(self, pending):
        """Refresh the queue at slot release using public gates of the accepted tree."""
        from merlin.agent.workflow import order, priority

        if not self.driver.plan.workflow:
            return pending[0]
        queued = {self.directories.index(job.run_dir): job for job in pending}
        scores = self.team["public_priority"]
        if self.incumbent.commit != self.seed.commit:
            grade = self.driver._stored(self.stage, self.incumbent.commit)
            if grade and not grade.error:
                measured = {name: result["metrics"] for name, result in grade.measured.items()
                            if result.get("passed") and result.get("metrics")}
                updated = priority(self.driver.plan.workflow, grade.metrics_by_tier | measured)
                scores = {k: v if v["witnesses"] else scores[k] for k, v in updated.items()}
        owners = {self.arms[i]["specialty"]: i for i in queued}
        ranking = order(owners, scores)
        index = 0 if 0 in queued else owners[ranking[0]]
        self.team.setdefault("allocation", []).append({
            "commit": self.incumbent.commit, "arm": index, "time": time.time(),
            "priority": {name: scores[name] for name in ranking},
        })
        self.driver._save()
        return queued[index]

    def run(self) -> str:
        if self.stage.reuse_executions:
            (self.driver.top / "execution-receipts").mkdir(exist_ok=True)
        self.feedback()
        self.driver._save()
        # Keep promotions ordered. Speculation is bounded by the configured CPU pool.
        baseline = self.driver._baseline(self.stage, self.seed)
        lanes = integration_width(self.stage, baseline)
        width = author_width(self.driver, self.stage, len(self.arms))
        self.team["author_lanes"] = width
        self.team["integration_lanes"] = lanes
        self.slots = [self.driver._dir(self.stage) / "grades" / "lanes" / str(i) for i in range(lanes)]
        for slot in self.slots:
            slot.mkdir(parents=True, exist_ok=True)
        indices = self.author_order()
        jobs = [self.job(i, self.directories[i]) for i in indices if stages.run_status(self.directories[i]) != "done"]
        with ThreadPoolExecutor(max_workers=lanes, thread_name_prefix="merlin-integration") as grader:
            active = deque()
            free = deque(self.slots)

            def advance():
                self.collect()
                while active and active[0][1].done():
                    slot, future = active.popleft()
                    free.append(slot)
                    self.complete(*future.result())
                while free and not self.driver._grading_expired():
                    task = self.schedule(grader, free[0])
                    if task is None:
                        break
                    active.append((free.popleft(), task))
                    self.team["peak_pending"] = max(len(active), self.team.get("peak_pending", 0))

            selection = {"select": self.select_author} if self.driver.plan.workflow and self.driver.plan.workflow.get("allocation") != "fixed" else {}
            errors = in_processes(jobs, width, progress=advance, **selection)
            advance()
            while active:
                active[0][1].result()
                advance()
        for arm, path in zip(self.arms, self.directories, strict=True):
            arm.update(self.driver._outcome(path, f"arm-{arm['arm']}"))
        for job, error in errors:
            next(arm for arm in self.arms if arm["run_dir"] == str(job.run_dir))["error"] = error
        grade = self.driver._stored(self.stage, self.incumbent.commit)
        active_authoring = self.driver._remaining_authoring() != 0
        interrupted = any(arm["status"] != "done" for arm in self.arms)
        if not self.driver._grading_expired() and active_authoring and (grade is None or interrupted):
            self.driver._save()
            return "interrupted"
        if grade and not interrupted and self.stage.reconcile_rounds:
            self.reconcile()
        self.generation["result"] = self.team.get("qualified")
        if self.stage.keep_verified_improvements and self.team.get("accepted"):
            self.generation["result"] = self.incumbent.to_dict()
        write_json(self.root / "team.json", self.team)
        return "done"

    def job(self, index, path) -> Job:
        driver, stage = self.driver, self.stage
        status = stages.run_status(path)
        config = stages.stage_config(driver.plan, stage, path, seed=driver._seed(self.seed))
        config = driver._worker_config(config, stage, index, ())
        bound = config.bound("development")
        public = json.loads(bound["assignment"].read_text()) if "assignment" in bound else {}
        brief = driver._brief(stage, self.state, self.seed, generation=self.generation["index"], arm=index,
                              replay=bool(public), witnesses=public.get("timing", ()), dense_cases=public.get("cases", ()))
        assigned = stage.case_tiers[index]
        objective = stage.objective.for_tier(assigned[0])
        tiers = tuple(tier for tier in config.tiers if not tier.measure or tier.name in assigned)
        config = dataclasses.replace(config, stage_brief=brief, tiers=tiers, objective=objective,
                                     grade_seed=False, prioritize_checks=True,
                                     codex=config.codex if stage.arms == 1 else dataclasses.replace(config.codex, helpers=0),
                                     grading=dataclasses.replace(config.grading, lanes=1))
        deadline = driver._with_deadlines(config)
        if config.budget.max_wall_s is not None:
            production_deadline = self.started_at + config.budget.max_wall_s
            # Both allocation treatments have the same maximum slice. Reserve time
            # for the last wave even when the first wave uses every available turn.
            width = self.team.get("author_lanes", stage.arms)
            if driver.plan.workflow and width < stage.arms:
                waves = (stage.arms + width - 1) // width
                available = config.budget.max_wall_s
                if deadline.authoring_deadline is not None:
                    available = min(available, deadline.authoring_deadline - self.started_at)
                config = dataclasses.replace(config, budget=dataclasses.replace(
                    config.budget, max_wall_s=max(1, int(available // waves))))
                deadline = driver._with_deadlines(config)
            cutoff = min(production_deadline, deadline.authoring_deadline or production_deadline)
            deadline = dataclasses.replace(deadline, authoring_deadline=cutoff)
        job = Job(f"{stage.name} {self.arms[index]['role']} {index}", path, status, stages._run_arm,
                  (deadline, status == "resume", driver._others(path, planned=self.directories), driver.architect))
        return job

    def collect(self) -> None:
        changed = False
        for index, directory in enumerate(self.directories):
            if not (directory / STATE_FILE).is_file():
                continue
            run = RunState.load(directory)
            ready = [row for row in run.rounds[:run.decided] if row.commit and row.commit not in self.known]
            for row in ready:
                self.known.add(row.commit)
                # Background grading may have reused a byte-identical snapshot.
                # Never submit its patch twice, even after the incumbent advances.
                if row.same_as is not None and run.round(row.same_as).commit in self.proposals:
                    continue
                grade = row.verdict_obj
                objective = self.stage.objective
                if not row.audit.get("clean", True) or not grade.passed or grade.error:
                    continue
                scores = {name: stages.metric(grade, objective.for_tier(name))
                          for name in self.stage.case_tiers[index]}
                if self.stage.keep_verified_improvements:
                    scores = {name: value for name, value in scores.items()
                              if value is not None and grade.measured[name].get("passed")}
                if not scores or any(value is None or not grade.measured[name].get("passed") for name, value in scores.items()):
                    continue
                proposal = self.proposals.setdefault(row.commit, {
                    "arm": index, "round": row.index, "base": self.seed.commit,
                    "commit": row.commit, "focus": self.arms[index]["focus"],
                    "witnesses": {name: sorted(grade.measured[name]["metrics"].get("cycles_by_program", {}))
                                  for name in scores},
                    "focused_scores": scores, "ready_at": time.time(), "status": "queued",
                })
                if proposal["status"] == "queued":
                    self.pending.append(proposal)
                    changed = True
        if changed:
            self.driver._save()

    def schedule(self, grader: ThreadPoolExecutor, slot: Path) -> Future | None:
        driver, stage = self.driver, self.stage
        if driver._stored(stage, self.seed.commit) is None and not self.seed_attempted:
            self.seed_attempted = True
            return self.submit(grader, None, self.seed, slot)
        if not self.seed_attempted and "seed_grade" not in self.team and (grade := driver._stored(stage, self.seed.commit)) is not None:
            self.decide(None, self.seed, None, grade)
        while self.pending:
            proposal = self.pending.popleft()
            commit = proposal["commit"]
            history = driver.history
            incumbent = self.incumbent.commit
            focused = proposal["focused_scores"]
            resolving_overlap = proposal["arm"] == 0 and any(p["status"] == "overlap" for p in self.proposals.values())
            if not resolving_overlap and all(name in self.peak and value <= self.peak[name]
                                              for name, value in focused.items()):
                self.finish(proposal, "discarded", "assigned measures do not improve")
                continue
            versions.git(history, "fetch", "--quiet", "--no-tags",
                         str(self.directories[proposal["arm"]] / "oot.git"), commit)
            versions.git(history, "update-ref", f"refs/merlin/proposals/{commit}", commit)
            if proposal.get("against") == incumbent and proposal.get("combined"):
                combined, reason = proposal["combined"], ""
            else:
                base = self.bases.get(str(proposal["arm"]), self.seed.commit)
                proposal["base"] = base
                if proposal["arm"] != 0 and self.team["ownership"]:
                    owner = self.arms[proposal["arm"]]["specialty"]

                    def paths(*options):
                        names = versions.git(history, "diff", "--name-only", "-z", "--no-renames",
                                             *options, base, commit, preserve_whitespace=True)
                        return names.split("\0")[:-1]

                    conflict = specialists.conflicts(self.team["ownership"], owner, paths(), paths("--diff-filter=D"))
                    if conflict:
                        self.finish(proposal, "overlap", f"lead review required: {conflict}")
                        continue
                combined, reason = versions.combine(history, base, incumbent, commit)
            if combined is None:
                status = "overlap" if reason.startswith("overlapping") else "discarded"
                self.finish(proposal, status, reason)
                continue
            versions.git(history, "update-ref", f"refs/merlin/candidates/{commit}", combined)
            proposal.update(against=incumbent, combined=combined, resolves_overlap=resolving_overlap)
            candidate = stages.Candidate(f"{self.stage.name}-arm-{proposal['arm']}-round-{proposal['round']}",
                                         str(driver.top), combined)
            return self.submit(grader, proposal, candidate, slot)
        return None

    def submit(self, grader, proposal, candidate, slot):
        submitted = time.time()
        self.driver._save()

        def grade():
            grades = self.driver._grades(self.stage, self.state, [candidate], slot=slot, slots=self.slots)
            return proposal, candidate, submitted, grades[candidate.label], time.time()

        return grader.submit(grade)

    def complete(self, proposal, candidate, submitted, grade, finished):
        """A score always belongs to one tree. Rebuild on top of any intervening promotion."""
        if proposal is not None:
            proposal.setdefault("attempts", []).append({
                "against": proposal["against"], "combined": candidate.commit, "submitted": submitted,
                "finished": finished, "seconds": round(finished - submitted, 3),
            })
            if proposal["against"] != self.incumbent.commit:
                proposal["attempts"][-1]["superseded"] = True
                proposal["rebases"] = proposal.get("rebases", 0) + 1
                self.pending.appendleft(proposal)
                self.driver._save()
                return
            if self.team.get("seed_grade", {}).get("error"):
                self.finish(proposal, "incomplete", "no independent seed grade")
                return
        self.decide(proposal, candidate, submitted, grade)

    def reconcile(self):
        """Give an author the unresolved source diffs against the promoted compiler, once."""
        driver, stage = self.driver, self.stage
        if driver._remaining_authoring() == 0 or driver._grading_expired():
            return
        best = {}
        for proposal in self.proposals.values():
            if proposal["status"] != "overlap":
                continue
            for name, score in proposal["focused_scores"].items():
                if score > self.peak.get(name, 0) and score > best.get(name, (0,))[0]:
                    best[name] = (score, proposal)
        if not best:
            return
        record = self.team.setdefault("reconciliation", {"seed": self.incumbent.commit})
        if "outcome" in record or record["seed"] != self.incumbent.commit:
            return
        evidence, path = self.root / "conflicts", self.root / "reconcile"
        evidence.mkdir(exist_ok=True)
        prompts = [("Reconcile conflicting compiler improvements into this accepted tree. Inspect the diffs as "
                   "source only. Preserve unrelated passes and all verifier obligations. Recheck every family.")]
        for name, (_, proposal) in best.items():
            patch = evidence / (proposal["commit"] + ".patch")
            patch.write_text(self.diff(proposal["base"], proposal["commit"]))
            prompts.append(f"{name} · {proposal['reason']} · review ../conflicts/{patch.name}")
        record["sources"] = {name: p["commit"] for name, (_, p) in best.items()}
        driver._save()
        status = stages.run_status(path)
        if status != "done":
            cfg = stages.stage_config(driver.plan, stage, path, seed=driver._seed(self.incumbent),
                                      brief="\n".join(prompts), budget={"max_rounds": stage.reconcile_rounds,
                                      "min_rounds": 1})
            objective = stage.objective.for_tier(next(iter(best)))
            cfg = driver._with_deadlines(dataclasses.replace(cfg, objective=objective, grade_seed=False))
            job = Job("reconcile", path, status, stages._run_arm,
                      (cfg, status == "resume", driver._others(path, keep=[evidence]), driver.architect))
            errors = driver._launch([job], 1)
            if errors:
                record["error"] = errors[0][1]
                return
        result = driver._outcome(path, "reconcile")
        version = stages.Candidate.from_dict(result.get("version"))
        if version is None or driver._grading_expired():
            record["outcome"] = "no graded revision"
            return
        versions.git(driver.history, "fetch", "--quiet", "--no-tags", str(path / "oot.git"), version.commit)
        versions.git(driver.history, "update-ref", "refs/merlin/reconciliation/" + version.commit, version.commit)
        candidate = dataclasses.replace(version, source=str(driver.top))
        proposal = {"arm": "reconcile", "round": result["best_round"], "commit": version.commit, "base": record["seed"],
                    "against": record["seed"], "combined": version.commit, "focus": "conflict resolution", "ready_at": time.time(),
                    "focused_scores": {name: score for name, (score, _) in best.items()}, "status": "queued"}
        grades = driver._grades(stage, self.state, [candidate])
        self.proposals[version.commit] = proposal
        self.decide(proposal, candidate, proposal["ready_at"], grades[candidate.label])
        record.update(outcome=proposal["status"], commit=candidate.commit)

    def decide(self, proposal, candidate, submitted, grade: Verdict) -> None:
        stage = self.stage
        objective = stage.objective
        error = stages.grade_error(grade, objective)
        scores = {name: stages.metric(grade, objective.for_tier(name))
                  if grade.measured.get(name, {}).get("passed") else None
                  for name in dict.fromkeys((*objective.tiers, *sum(stage.case_tiers, ())))}
        if proposal is None:
            # A technical seed-grade failure is retried after a resume rather than in a tight loop.
            timing = self.driver._dir(stage) / "grades" / f"{candidate.commit}.timing.json"
            seconds = time.time() - submitted if submitted is not None else None
            if timing.is_file():
                seconds = json.loads(timing.read_text())["wall_seconds"]
            self.team["seed_grade"] = {"error": error, "seconds": seconds, "reused": submitted is None}
            if error:
                self.driver._save()
                return
            self.peak.update({name: value for name, value in scores.items() if value is not None})
            if stages.metric(grade, objective) is not None and not stages.failed_gates(grade, self.state["gates"]):
                self.team["qualified"] = candidate.to_dict()
            self.driver._save()
            return
        proposal.update(grade_seconds=round(time.time() - submitted, 3), scores=scores,
                        queued_seconds=round(submitted - proposal["ready_at"], 3))
        if error:
            self.finish(proposal, "incomplete", error)
        elif stages.failed_gates(grade, self.state["gates"]):
            self.finish(proposal, "rejected", "failed an independent correctness gate")
        elif self.team.get("qualified") and stages.metric(grade, objective) is None:
            self.finish(proposal, "rejected", "fell below a required performance floor")
        elif any(scores[name] is None or scores[name] < best * 0.99 for name, best in self.peak.items()):
            self.finish(proposal, "rejected", "regressed a previously verified performance measure by over 1%")
        elif stage.keep_verified_improvements and (regression := self.case_regression(grade)):
            self.finish(proposal, "rejected", regression)
        elif not any(value is not None and stages.improves(value, self.peak.get(name), objective.min_gain)
                     for name, value in scores.items()
                     if proposal.get("resolves_overlap") or name in proposal["focused_scores"]):
            self.finish(proposal, "discarded", "combined compiler did not improve an assigned measure")
        else:
            self.driver._adopt(candidate)
            self.incumbent = candidate
            self.team["incumbent"] = candidate.to_dict()
            self.bases[str(proposal["arm"])] = proposal["commit"]
            if stages.metric(grade, objective) is not None:
                self.team["qualified"] = candidate.to_dict()
            self.peak.update({name: max(value, self.peak.get(name, value))
                              for name, value in scores.items() if value is not None})
            self.finish(proposal, "accepted", "combined compiler passed independent grading")

    def case_regression(self, grade):
        """Protect already measured cases even if their family has no aggregate score."""
        previous = self.driver._stored(self.stage, self.incumbent.commit)
        if previous is None:
            return "incumbent has no independent grade"
        return lost_cases(previous, grade)

    def finish(self, proposal, status, reason) -> None:
        proposal.update(status=status, reason=reason, decided_at=time.time())
        self.team["accepted"] = sum(p["status"] == "accepted" for p in self.proposals.values())
        if status == "accepted":
            self.team.setdefault("first_verified_improvement_seconds", proposal["decided_at"] - self.started_at)
        waits = [p["queued_seconds"] for p in self.proposals.values() if "queued_seconds" in p]
        self.team["median_grade_queue_seconds"] = statistics.median(waits) if waits else None
        self.team.update(integration_costs(self.proposals.values()))
        self.feedback()
        write_json(self.root / "team.json", self.team)
        self.driver._save()
        log.info("stage %s: %s %s (%s)", self.stage.name, status, proposal["commit"][:12], reason)

    def feedback(self) -> None:
        """Publish the lead's evidence from completed integrations in one atomic write."""
        from merlin.common.cache import write_artifact

        recent = sorted((p for p in self.proposals.values() if p["status"] in ("accepted", "overlap")),
                        key=lambda p: p["decided_at"])[-5:]
        lines = [f"Current integrated compiler commit is `{self.incumbent.commit[:12]}`."]
        lead_dir = self.directories[0]
        for proposal in recent:
            commit = proposal["commit"]
            detail = f"- {proposal['focus']} (`{commit[:12]}`) · {proposal['reason']}"
            if proposal["status"] == "overlap":
                filename = f"overlap-{commit[:12]}.patch"
                patch = self.diff(proposal["base"], commit)
                write_artifact(lead_dir / filename, patch.encode())
                detail += f". See `../{filename}` to reconcile the conflicting changes."
            lines.append(detail)
        patch = self.diff(self.bases.get("0", self.seed.commit), self.incumbent.commit)
        if patch:
            filename = f"team-{self.incumbent.commit[:12]}.patch"
            write_artifact(lead_dir / filename, patch.encode())
            lines.append(f"- Review accepted changes from the other authors in `../{filename}`. "
                         "Check the patch before applying it to your current workspace.")
        write_artifact(lead_dir / TEAM_FEEDBACK, ("\n".join(lines) + "\n").encode())

    def diff(self, base, commit) -> str:
        return versions.git(self.driver.history, "diff", "--binary", "--no-ext-diff", "--no-textconv",
                            base, commit, preserve_whitespace=True)


def integration_costs(proposals):
    """Elapsed service time, including grades superseded by an intervening promotion."""
    totals = {"retained_grade_seconds": 0., "unretained_grade_seconds": 0., "superseded_grade_seconds": 0.}
    for row in proposals:
        for attempt in row.get("attempts") or [{"seconds": row.get("grade_seconds", 0)}]:
            if attempt.get("superseded"):
                totals["superseded_grade_seconds"] += attempt["seconds"]
            elif row["status"] == "accepted":
                totals["retained_grade_seconds"] += attempt["seconds"]
                continue
            totals["unretained_grade_seconds"] += attempt["seconds"]
    return totals


def lost_cases(previous: Verdict, grade: Verdict) -> str | None:
    """Reject lost measurements or checks even when the aggregate improves."""
    for name, measured in previous.measured.items():
        previous_metrics = measured.get("metrics", {})
        new_metrics = grade.measured.get(name, {}).get("metrics", {})
        lost = set(previous_metrics.get("lost_timing", ()))
        after = new_metrics.get("cycles_by_program", {})
        checks = {check["name"]: check["passed"] for check in measured.get("checks", ())}
        new_checks = {check["name"]: check["passed"] for check in grade.measured.get(name, {}).get("checks", ())}
        for case, cycles in previous_metrics.get("cycles_by_program", {}).items():
            if case in lost or checks.get(case) is False:
                continue
            current = after.get(case)
            if (current is None or case in new_metrics.get("lost_timing", ())
                    or new_checks.get(case) is False or current > cycles / 0.99):
                return f"{name}/{case}: lost timing or regressed by over 1%"
        for case, passed in checks.items():
            if passed and new_checks.get(case) is not True:
                return f"{name}/{case}: lost a passing check"
    return None
