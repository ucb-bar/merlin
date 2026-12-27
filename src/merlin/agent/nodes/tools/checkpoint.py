"""Bounded public exploration on a frozen compiler. A checkpoint never promotes a tree."""

import json
import tempfile
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from merlin.agent.nodes.steps.snapshot import IGNORE, digest
from merlin.common import cache
from merlin.common.digest import sha256_file
from merlin.oot.repository import hooks, manifest

MAX_REPLAYS = 12


def witnesses(assignment, family=None):
    """Round robin over public families, keeping the assignment order within each."""
    groups = defaultdict(list)
    for case in assignment["cases"]:
        groups["dense"].append(case)
    for case, row in assignment.get("functional", {}).items():
        groups[row["family"]].append(case)
    for case, row in assignment.get("timing", {}).items():
        groups[row["family"]].append(case)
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


def submit(broker, tool, arguments):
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
        cases = [c for c in cases if not all(key(c, v) in previous for v in values)]
        cases = cases[: limit // len(values)]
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
                    job = jobs.submit(tool.name, tree, argv, label, speculative=True)
                    previous[identity] = job.id
                rows.append({"case": case, "value": value, "job": previous[identity]})
        return {
            "snapshot": fingerprint,
            "knob": knob,
            "jobs": rows,
            "note": "Collect development_result before ending this turn. Only independent grading can promote a change.",
        }
