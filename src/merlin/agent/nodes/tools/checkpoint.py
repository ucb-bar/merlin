"""Bounded public exploration on a frozen compiler. A checkpoint never promotes a tree."""

import json
import tempfile
import time
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from merlin.agent import priorities
from merlin.agent.nodes.steps.snapshot import IGNORE, digest
from merlin.common import cache
from merlin.common.digest import sha256_file
from merlin.oot.repository import hooks, manifest

MAX_REPLAYS = 12


def collect(jobs, arguments):
    """Summarize one concurrent batch. Detailed job outputs remain available."""
    from merlin.agent.nodes.tools.jobs import MAX_WAIT_S

    ids = arguments.get("jobs")
    wait = arguments.get("wait_s", 60)
    if (not isinstance(ids, list) or not 1 <= len(ids) <= MAX_REPLAYS
            or any(not isinstance(j, str) or not j.startswith("development-") for j in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("expected 1 to 12 distinct development job IDs")
    if type(wait) is not int or not 0 <= wait <= MAX_WAIT_S:
        raise ValueError(f"wait_s must be between zero and {MAX_WAIT_S}")
    for job in ids:
        jobs.status(job)  # Reject unknown IDs before collecting any results.
    deadline = time.monotonic() + wait
    summaries = []
    for job in ids:
        status, output = jobs.collect(job, wait_s=max(0, deadline - time.monotonic()))
        if output is None:
            summaries.append(status)
            continue
        try:
            row = json.loads(output)
            if not isinstance(row, dict) or type(row.get("passed")) is not bool:
                raise ValueError
        except ValueError:
            summaries.append({"job": job, "state": "done", "error": "Inspect development_result for this job."})
            continue
        summary = {k: row[k] for k in ("case", "passed", "estimated_cycles", "guest_instructions",
                                        "target_commands") if k in row}
        activity = row.get("activity")
        if isinstance(activity, dict):
            summary.update(priorities.locality(activity))
            for group, keys in (("issue", ("instructions_per_mac",)),
                                ("movement", ("loads", "bytes_per_load", "device_read_per_requested_byte",
                                              "read_admission_wait_cycles", "fences", "fence_wait_cycles")),
                                ("service", ("fraction", "limit"))):
                if isinstance(data := activity.get(group), dict):
                    summary.update({group + "_" + k: data[k] for k in keys if k in data})
            for key in ("shape_efficiency", "unused_mac_slots"):
                if key in activity:
                    summary[key] = activity[key]
        if status["exit_code"] or not row["passed"]:
            summary["passed"] = False
            summary["failure"] = next((str(c.get("detail", c.get("name")))[:300]
                                       for c in row.get("checks") or () if isinstance(c, dict) and not c.get("passed")),
                                      "Inspect development_result for this job.")
        summaries.append({"job": job, "state": "done", **summary})
    return summaries


def witnesses(assignment, family=None):
    """Rotate across families and interleave correctness and timing within each."""
    groups = defaultdict(list)
    for case in assignment["cases"]:
        groups["dense"].append(case)
    panels = defaultdict(lambda: ([], []))
    for index, panel in enumerate(("functional", "timing")):
        for case, row in assignment.get(panel, {}).items():
            panels[row["family"]][index].append(case)
    for name, pair in panels.items():
        groups[name].extend(c for batch in zip_longest(*pair) for c in batch if c is not None)
    if family is not None:
        if family not in groups:
            raise ValueError("choose a family assigned to this worker")
        return groups[family]
    return [
        c for batch in zip_longest(*groups.values()) for c in batch if c is not None
    ]


def alternatives(compiler, name):
    """One dimension at a time. Compare every alternative against the selected setting."""
    current = compiler.knob_values()
    if name not in current:
        raise ValueError("choose a knob declared in global-opt/heuristics/knobs.json")
    knob = next(k for k in compiler.knobs if k.name == name)
    domain = knob.values
    if not domain:
        if knob.type == "bool":
            domain = (True, False)
        elif knob.type in ("int", "float"):
            domain = (knob.minimum, knob.maximum)
    values = [current[name]]
    for value in domain:
        if value is not None and knob.admits(value) and value not in values:
            values.append(value)
    if len(values) < 2:
        raise ValueError("declare at least one alternative in the knob domain")
    return values


def _idle_comparison(tree, room):
    """Select one complete, declared axis on a copy of an interactive replay."""
    if room < 1:
        return None
    path = tree / hooks.KNOBS
    metadata = tree / manifest.MANIFEST
    if (not path.is_file() or path.resolve() != path.absolute()
            or metadata.is_symlink() or not metadata.is_file()):
        return None
    try:
        compiler = hooks.load_knobs(tree, manifest.load(tree))
        if compiler.problems:
            return None
        for knob in compiler.knobs:
            try:
                values = alternatives(compiler, knob.name)
            except ValueError:
                continue
            if len(values) - 1 <= room:
                return knob.name, values, json.loads(path.read_text())
    except (OSError, ValueError, KeyError, TypeError):
        # An unfinished declaration must not prevent checking the original tree.
        return None
    return None


def submit(broker, tool, arguments, *, requested=None):
    """Snapshot once, then let the existing job pool replay isolated copies."""
    if set(arguments) - {"family", "knob", "limit", "explore"}:
        raise ValueError("checkpoint accepts only family, knob, explore and limit")
    family, knob = arguments.get("family"), arguments.get("knob")
    explore = arguments.get("explore", False)
    if type(explore) is not bool or (explore and knob is not None):
        raise ValueError("choose either explore=true or one explicit knob")
    limit = arguments.get("limit", min(MAX_REPLAYS, max(4, broker.jobs.limit - 1)))
    if type(limit) is not int or not 1 <= limit <= MAX_REPLAYS:
        raise ValueError(f"choose a replay limit between 1 and {MAX_REPLAYS}")
    if any(x is not None and not isinstance(x, str) for x in (family, knob)):
        raise ValueError("family and knob must be strings")
    replay = broker.actions["development_replay"][1]
    bound = broker.bound(tool, replay)
    assignment = json.loads(bound["assignment"].read_text())
    if assignment["cases"] and (
        not {"panel", "bundle"} <= bound.keys() or sha256_file(bound["panel"]) != assignment["panel_sha256"]
    ):
        raise ValueError("the assigned development panel changed")
    if (
        assignment.get("timing")
        and sha256_file(bound["timing"]) != assignment["timing_sha256"]
    ):
        raise ValueError("the assigned timing panel changed")
    cases = witnesses(assignment, family)
    if requested is not None and requested not in cases:
        raise ValueError("choose a case assigned to this worker")
    if not cases:
        raise ValueError("no public witnesses assigned")
    jobs = broker.jobs
    jobs.root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=jobs.root) as tmp:
        tree = cache.copy_tree(broker.workspace, Path(tmp) / "base", ignore=IGNORE)
        fingerprint = digest(tree)
        values = [None]
        if knob is not None or explore:
            path = tree / hooks.KNOBS
            if not path.is_file() or path.resolve() != path.absolute():
                raise ValueError(
                    "knob declarations must be regular files inside the snapshot"
                )
            metadata = tree / manifest.MANIFEST
            if metadata.is_symlink() or not metadata.is_file():
                raise ValueError("missing regular compiler manifest")
            compiler = hooks.load_knobs(tree, manifest.load(tree))
            if compiler.problems:
                raise ValueError(
                    "resolve compiler hook errors before exploring knob variants"
                )
            if explore:
                # Cover one independent axis at a time. Prefer the least sampled axis.
                options = []
                for declaration in compiler.knobs:
                    try:
                        domain = alternatives(compiler, declaration.name)
                    except ValueError:
                        continue
                    if len(domain) > limit:
                        continue
                    done = sum(all((fingerprint, case, declaration.name, value) in jobs.checkpoints
                                   for value in domain) for case in cases)
                    if done < len(cases):
                        options.append((done, declaration.name))
                if not options:
                    return {"snapshot": fingerprint, "jobs": [],
                            "note": "No unseen complete knob comparison fits this budget."}
                _, knob = min(options)
            values = alternatives(compiler, knob)
            if len(values) > limit:
                raise ValueError("the full knob comparison exceeds the replay limit")
            document = json.loads(path.read_text())
        previous = jobs.checkpoints

        def key(case, value):
            return fingerprint, case, knob, value

        # Prefer untested witnesses of this exact compiler. Keep a comparison complete.
        unseen = [c for c in cases if not all(key(c, v) in previous for v in values)]
        idle = None
        if requested is None:
            cases = unseen[: limit // len(values)]
        else:
            # One opportunistic batch per tree. A later explicit request for one of
            # its witnesses takes priority, even if the pool is busy by then.
            identity = key(requested, None)
            if identity in previous and not jobs.request_existing(previous[identity]):
                del previous[identity]
            room = 0
            if len(unseen) == len(cases) and (not broker.deadline or broker.deadline - time.time() > 60):
                room = max(0, min(MAX_REPLAYS, jobs.available_exploration()) - 1)
            idle = _idle_comparison(tree, room)
            if idle:
                room -= len(idle[1]) - 1
            cases = [requested] + [c for c in unseen if c != requested][:room]
        if not cases:
            return {
                "snapshot": fingerprint,
                "jobs": [],
                "note": "all assigned comparisons already submitted",
            }
        rows = []
        for i, value in enumerate(values):
            if i:
                document.setdefault("values", {})[knob] = value
                # Replace, never edit an inode shared with the cache.
                path.unlink()
                path.write_text(json.dumps(document, indent=2) + "\n")
            for case in cases:
                identity = key(case, value)
                if identity not in previous:

                    def argv(snap, case=case):
                        return replay.argv({**bound, "case": case, "repo": str(snap)})

                    label = f"checkpoint {case}" + (f" {knob}={value}" if knob else "")
                    job = jobs.submit(tool.name, tree, argv, label, speculative=case != requested)
                    previous[identity] = job.id
                rows.append({"case": case, "value": value, "job": previous[identity]})
        if idle:
            axis, domain, document = idle
            previous[fingerprint, requested, axis, domain[0]] = rows[0]["job"]
            rows[0].update(knob=axis, value=domain[0])
            for value in domain[1:]:
                identity = fingerprint, requested, axis, value
                if identity not in previous:
                    document.setdefault("values", {})[axis] = value
                    path = tree / hooks.KNOBS
                    path.unlink()
                    path.write_text(json.dumps(document, indent=2) + "\n")
                    job = jobs.submit(tool.name, tree, lambda snap: replay.argv({
                        **bound, "case": requested, "repo": str(snap)
                    }), f"checkpoint {requested} {axis}={value}", speculative=True)
                    previous[identity] = job.id
                rows.append({"case": requested, "knob": axis, "value": value, "job": previous[identity]})
        return {
            "snapshot": fingerprint,
            "knob": knob,
            "jobs": rows,
            "note": "Use development_results(jobs=[...]) for the batch before ending this turn. Only independent grading can promote a change.",
        }
