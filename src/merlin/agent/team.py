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

from merlin.agent import stages
from merlin.agent.codex.transcript import write_json
from merlin.agent.nodes.steps.brief import TEAM_FEEDBACK
from merlin.agent.nodes.steps.grade import Verdict
from merlin.agent.state import STATE_FILE, RunState
from merlin.agent.study import Job, in_processes
from merlin.oot.repository import versions

log = logging.getLogger("merlin.agent")


def run_generation(driver, stage, state, generation, seed) -> str:
    team = Team(driver, stage, state, generation, seed)
    if stages._baseline_receipts(driver.plan, stage) is not None:
        driver._baseline(stage, seed)
    return team.run()


class Team:
    def __init__(self, driver, stage, state, generation, seed):
        self.driver, self.stage, self.state = driver, stage, state
        self.generation, self.seed = generation, seed
        self.root = driver._dir(stage) / f"gen-{generation['index']}"
        self.team = generation.setdefault("team", {"incumbent": seed.to_dict(), "proposals": {}})
        self.incumbent = stages.Candidate.from_dict(self.team["incumbent"])
        self.bases = self.team.setdefault("accepted_worker_bases", {})
        self.pending = deque()
        self.known = set()
        self.peak = self.team.setdefault("best_speedups", {})
        self.seed_attempted = False
        self.arms = generation.setdefault("arms", [
            {"arm": index, "role": "lead" if index == 0 else "specialist", "focus": focus,
             "base": seed.commit, "measures": stage.case_tiers[index], "run_dir": str(self.root / f"arm-{index}")}
            for index, focus in enumerate(stage.focus)
        ])
        self.directories = [Path(arm["run_dir"]) for arm in self.arms]
        self.proposals = self.team["proposals"]
        for proposal in self.proposals.values():
            if proposal["status"] == "incomplete":
                proposal["status"] = "queued"
        self.started_at = self.team.setdefault("started_at", time.time())

    def run(self) -> str:
        self.feedback()
        self.driver._save()
        jobs = [self.job(index, path) for index, path in enumerate(self.directories) if stages.run_status(path) != "done"]
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="merlin-integration") as grader:
            active = None

            def advance():
                nonlocal active
                self.collect()
                if active is not None and active.done():
                    proposal, candidate, submitted, grade = active.result()
                    active = None
                    self.decide(proposal, candidate, submitted, grade)
                if active is None and not self.driver._grading_expired():
                    active = self.schedule(grader)

            errors = in_processes(jobs, min(self.driver.parallel or len(self.arms), len(self.arms)), progress=advance)
            advance()
            while active is not None:
                # Command graders enforce the absolute grading deadline, including across a resume.
                active.result()
                advance()
        for arm, path in zip(self.arms, self.directories, strict=True):
            arm.update(self.driver._outcome(path, f"arm-{arm['arm']}"))
        for job, error in errors:
            next(arm for arm in self.arms if arm["run_dir"] == str(job.run_dir))["error"] = error
        grade = self.driver._stored(self.stage, self.incumbent.commit)
        active_authoring = self.driver._remaining_authoring() != 0
        interrupted = any(arm["status"] != "done" for arm in self.arms)
        if not self.driver._grading_expired() and (grade is None or (active_authoring and interrupted)):
            self.driver._save()
            return "interrupted"
        self.generation["result"] = self.team.get("qualified")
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
        objective = dataclasses.replace(stage.objective, tier=assigned[0], minimums={})
        tiers = tuple(tier for tier in config.tiers if not tier.measure or tier.name in assigned)
        config = dataclasses.replace(config, stage_brief=brief, tiers=tiers, objective=objective,
                                     grade_seed=False, prioritize_checks=True, grading_cpu_reserve=stages.TEAM_CPU_RESERVE,
                                     codex=dataclasses.replace(config.codex, helpers=0, jobs=1),
                                     grading=dataclasses.replace(config.grading, lanes=1, parallel_measures=1))
        deadline = driver._with_deadlines(config)
        if config.budget.max_wall_s is not None:
            production_deadline = self.started_at + config.budget.max_wall_s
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
                grade = row.verdict_obj
                objective = dataclasses.replace(self.stage.objective, minimums={})
                if not row.audit.get("clean", True) or not grade.passed or grade.error:
                    continue
                scores = {name: stages.metric(grade, dataclasses.replace(objective, tier=name))
                          for name in self.stage.case_tiers[index]}
                if any(value is None or not grade.measured[name].get("passed") for name, value in scores.items()):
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

    def schedule(self, grader: ThreadPoolExecutor) -> Future | None:
        driver, stage = self.driver, self.stage
        if driver._stored(stage, self.seed.commit) is None and not self.seed_attempted:
            self.seed_attempted = True
            return self.submit(grader, None, self.seed)
        if "seed_grade" not in self.team and (grade := driver._stored(stage, self.seed.commit)) is not None:
            self.decide(None, self.seed, time.time(), grade)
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
                combined, reason = versions.combine(history, base, incumbent, commit)
            if combined is None:
                status = "overlap" if reason.startswith("overlapping") else "discarded"
                self.finish(proposal, status, reason)
                continue
            versions.git(history, "update-ref", f"refs/merlin/candidates/{commit}", combined)
            proposal.update(against=incumbent, combined=combined, resolves_overlap=resolving_overlap)
            candidate = stages.Candidate(f"{self.stage.name}-arm-{proposal['arm']}-round-{proposal['round']}",
                                         str(driver.top), combined)
            return self.submit(grader, proposal, candidate)
        return None

    def submit(self, grader, proposal, candidate):
        submitted = time.time()
        self.driver._save()

        def grade():
            return proposal, candidate, submitted, self.driver._grades(self.stage, self.state, [candidate])[candidate.label]

        return grader.submit(grade)

    def decide(self, proposal, candidate, submitted, grade: Verdict) -> None:
        stage = self.stage
        objective = stage.objective
        error = stages.grade_error(grade, objective)
        scores = {name: stages.metric(grade, dataclasses.replace(objective, tier=name, minimums={}))
                  if grade.measured.get(name, {}).get("passed") else None
                  for name in dict.fromkeys((objective.tier, *objective.minimums, *sum(stage.case_tiers, ())))}
        if proposal is None:
            # A technical seed-grade failure is retried after a resume rather than in a tight loop.
            self.team["seed_grade"] = {"error": error, "seconds": time.time() - submitted}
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

    def finish(self, proposal, status, reason) -> None:
        proposal.update(status=status, reason=reason, decided_at=time.time())
        self.team["accepted"] = sum(p["status"] == "accepted" for p in self.proposals.values())
        if status == "accepted":
            self.team.setdefault("first_verified_improvement_seconds", proposal["decided_at"] - self.started_at)
        waits = [p["queued_seconds"] for p in self.proposals.values() if "queued_seconds" in p]
        self.team["median_grade_queue_seconds"] = statistics.median(waits) if waits else None
        self.team["unretained_grade_seconds"] = sum(p.get("grade_seconds", 0) for p in self.proposals.values()
                                                    if p["status"] != "accepted")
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
