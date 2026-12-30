"""Start provisional specialists as audited snapshots clear their own development gates."""

from __future__ import annotations

import dataclasses
import json
import time

from merlin.agent import coordination, stages
from merlin.agent.nodes.steps.snapshot import digest
from merlin.agent.recovery import _worker
from merlin.agent.state import RunState, STATE_FILE
from merlin.agent.study import Job, in_processes
from merlin.agent.team import author_width
from merlin.common.digest import sha256_text
from merlin.oot.repository import versions


def ready_rounds(lead, requirements, *, families=None):
    for name, row, ready, _ in _triggers(lead, requirements, families or {}):
        yield name, row, ready


def _triggers(lead, requirements, families):
    """Never pool successes across snapshots, including after a restart."""
    if not (lead / STATE_FILE).exists():
        return
    state = RunState.load(lead)
    if any(row.audit.get("clean") is not True or row.verdict.get("error") for row in state.rounds):
        return
    panels = {tier for family in families.values() for tier in family.get("evidence_tiers", ())}
    prefixes = {sha256_text(tier) for tier in panels}
    for row in state.rounds:
        if not row.digest:
            continue
        folder = lead / "rounds" / f"{row.index:03d}"
        passed = {}
        for path in (folder / "readiness").glob("*.json"):
            gate = json.loads(path.read_text())
            if gate["digest"] == row.digest and gate["checks"] > 0:
                passed[gate["tier"]] = gate["completed_at"]
        # Only dedicated, derived public panels allow an individual execution to
        # start work. Shared prerequisites still need complete positive receipts.
        first = {}
        for path in (folder / "passing").glob("*.json"):
            if path.stem.partition("-")[0] not in prefixes:
                continue
            case = json.loads(path.read_text())
            if case["digest"] != row.digest or not case["program"]:
                continue
            tier = case["tier"]
            if tier not in first or case["completed_at"] < first[tier]["completed_at"]:
                first[tier] = case
        for name, gates in requirements.items():
            dedicated = set(families.get(name, {}).get("evidence_tiers", ())) & set(gates)
            common = set(gates) - dedicated
            if not gates or not common <= passed.keys():
                continue
            hits = [first[g] for g in dedicated if g in first]
            if hits:
                trigger = min(hits, key=lambda c: c["completed_at"])
                ready = max([trigger["completed_at"], *(passed[g] for g in common)])
                yield name, row, ready, trigger
            elif set(gates) <= passed.keys():
                yield name, row, max(passed[g] for g in gates), None


def team_for(driver, stage):
    plan = driver.plan.stages
    return next(s for s in plan[plan.index(stage) + 1:] if s.team)


def launch(driver, stage, gen, jobs, lead):
    """One owner for correctness. Each eligible family gets one independent work budget."""
    team = team_for(driver, stage)
    width = author_width(driver, team, 1 + len(stage.early_specialists))
    if width < 2 or any(not job.args[0].snapshot or not job.args[0].grading.background for job in jobs):
        return driver._launch(jobs, 1)
    root = lead.parent / "recovery"
    root.mkdir(parents=True, exist_ok=True)
    paths = [lead, *(root / name for name in stage.early_specialists)]
    slots = dict(zip(("repair", *stage.early_specialists),
                     coordination.assign(root, ("repair", *stage.early_specialists)), strict=True))
    log = gen.setdefault("concurrent", {"workers": {}, "author_lanes": width})
    workers = log["workers"]
    submitted = set()
    initial = []
    for job in jobs:
        config, resume, deny, architect = job.args
        config = dataclasses.replace(config, concurrent_tuning=True, team_slot=slots["repair"])
        initial.append(dataclasses.replace(job, args=(config, resume, [*deny, root], architect)))

    def discover():
        if driver._remaining_authoring() == 0 or len(submitted) == len(stage.early_specialists):
            return []
        available = {}
        families = (driver.plan.workflow or {}).get("families", {})
        for name, row, ready_at, trigger in _triggers(lead, stage.early_specialists, families):
            if name not in submitted:
                available.setdefault(name, (row, ready_at, trigger))
        new = []
        for name, (row, ready_at, trigger) in sorted(available.items(), key=lambda item: item[1][1]):
            path = root / name
            status = stages.run_status(path)
            if status == "done":
                submitted.add(name)
                continue
            if name not in workers:
                tree = lead / "rounds" / f"{row.index:03d}" / "snapshot"
                if not tree.is_dir() or digest(tree) != row.digest:
                    continue
                # The lead commits rounds only after grading. Keep a separate, immutable
                # base for the three-way merge even when the lead moves on immediately.
                source = root / ".bases" / row.digest
                history = source / "oot.git"
                versions.init(history)
                commit = versions.git(history, "rev-parse", "--verify", "HEAD", check=False)
                if not commit:
                    commit = versions.commit(history, tree, f"Development snapshot {row.index}")
                workers[name] = dict(round=row.index, digest=row.digest, base=commit,
                                     ready_at=ready_at, submitted_at=time.time(), trigger=trigger)
                driver._save()
            entry = workers[name]
            source = root / ".bases" / entry["digest"]
            seed = stages.Candidate(name, str(source), entry["base"])
            config = _worker(driver, stage, team, seed, path, name, trigger=entry.get("trigger"))
            config = dataclasses.replace(config, team_slot=slots[name])
            args = (config, status == "resume", driver._others(path, planned=paths), driver.architect)
            new.append(Job(name, path, status, stages._run_arm, args))
            submitted.add(name)
        return new

    driver._save()
    failed = in_processes(initial, width, discover=discover, stop_on_error=True)
    for name, entry in workers.items():
        path = root / name
        if (path / STATE_FILE).is_file():
            state = RunState.load(path)
            entry.update(
                stop_reason=state.stop_reason, rounds=len(state.rounds), started_at=state.started_at,
                start_delay_s=round(state.started_at - entry["ready_at"], 3),
            )
    driver._save()
    return failed
