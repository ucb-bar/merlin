"""Write a portable manifest of verified inputs and qualification evidence."""

import json
from collections import defaultdict
from pathlib import Path

from merlin.common.digest import sha256_file, write_pretty_json
from merlin.testgen.workload.index import index_cases


def write_handoff(root, corpus, *, targets, evidence, preparation_sha256=None, missing_optional=None):
    """Pin artifacts by role, relative to their common root.

    Target roles and optional evidence come from the study that selected them.
    A supplied file must exist and resolve inside the artifact root.
    """
    root = Path(root).resolve()
    if {"schema", "functional_corpus", "targets", "preparation_sha256", "missing_optional"} & evidence.keys():
        raise ValueError("handoff evidence uses a reserved manifest key")
    hashes = {}

    def pin(path):
        path = (root / path).resolve(strict=True)
        relative = path.relative_to(root).as_posix()
        if path not in hashes:
            hashes[path] = sha256_file(path)
        return {"path": relative, "sha256": hashes[path]}

    def groups(entries):
        return {role: [pin(path) for path in dict.fromkeys(paths)] for role, paths in entries.items()}

    receipt = root / "experiment-inputs.json"
    write_pretty_json(receipt, {
        "schema": "merlin.experiment_inputs.v1",
        "functional_corpus": pin(corpus),
        **groups(evidence),
        "targets": {target: groups(artifacts) for target, artifacts in targets.items()},
        **({"preparation_sha256": preparation_sha256, "missing_optional": missing_optional or {}}
           if preparation_sha256 is not None else {}),
    })
    return receipt


def dispatch_inventory(root):
    """Summarize the dispatch catalogs published by every repository in this run."""
    root = Path(root)
    catalogs = defaultdict(list)
    for path in sorted(root.glob("oot/*/experiment/dispatch/*/catalog.json")):
        record = json.loads(path.read_text())
        catalogs[record["design"]].append((path.relative_to(root).as_posix(), record["programs"]))

    rows, index = [], {}
    fields = ("device_sites", "source_sites", "candidate_regions", "bound_tile_reuse_candidates")
    for target, entries in sorted(catalogs.items()):
        rows_for_target = [row for _, programs in entries for row in programs.values()]
        totals = [sum(row[field] for row in rows_for_target) for field in fields]
        capped = sum(not row["components_complete_for_candidates"] for row in rows_for_target)
        rows.append((target, len(entries), len(rows_for_target), *totals, capped))
        index[target] = [path for path, _ in entries]
    return rows, index


def _files(root, rules, label, missing):
    if not isinstance(rules, dict) or rules.keys() - {"required", "optional"}:
        raise ValueError(f"{label}: expected required or optional artifact paths")
    files = []
    for presence, paths in rules.items():
        if not isinstance(paths, list):
            raise ValueError(f"{label}.{presence}: expected a list of relative paths")
        for item in paths:
            pattern = Path(item)
            if pattern.is_absolute() or ".." in pattern.parts:
                raise ValueError(f"{label}: artifact paths must stay in the run directory")
            matches = sorted(path for path in root.glob(item) if path.is_file())
            if not matches:
                if presence == "required":
                    raise FileNotFoundError(f"{label}: required artifact {item}")
                missing.setdefault(label, []).append(item)
            for match in matches:
                _relative_file(root, match)
            files.extend(matches)
    return list(dict.fromkeys(files))


def _relative_file(root, path):
    resolved = (root / path).resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"{path}: artifact must be a file in the run directory")
    return resolved


def prepare_handoff(root, config, *, boundary_reports=(), section_replays=None):
    """Build the corpus and pin required and available optional study evidence."""
    root = Path(root).resolve(strict=True)
    config = Path(config)
    declared = json.loads(config.read_text())
    if declared.get("schema") != "merlin.study_preparation.v1":
        raise ValueError("expected merlin.study_preparation.v1")
    selection = declared["handoff"]
    missing = {}
    sections = section_replays or {}
    _, catalogs = dispatch_inventory(root)
    targets = {}
    for target, declaration in selection["targets"].items():
        groups = {role: _files(root, rules, f"{target}.{role}", missing)
                  for role, rules in declaration.items()}
        groups["catalogs"] = [root / path for path in catalogs.get(target, ())]
        if not groups["catalogs"]:
            raise ValueError(f"{target}: no published dispatch catalogs")
        if target in sections:
            directory = Path(sections[target])
            groups["section_replays"] = [
                _relative_file(root, directory / name) for name in ("replay.json", "interface-replay.json")
            ]
            groups.setdefault("functional_bundles", []).append(
                _relative_file(root, directory / "bundle/bundle.json")
            )
        else:
            groups["section_replays"] = []
        targets[target] = groups
    if sections.keys() - targets.keys():
        raise ValueError("a section replay names a target absent from the preparation manifest")

    evidence = {role: _files(root, rules, role, missing) for role, rules in selection["evidence"].items()}
    evidence["section_boundaries"] = [_relative_file(root, path) for path in boundary_reports]
    lowerings = _files(root, selection["corpus"], "corpus", missing)
    lowerings.extend(bundle.parent.parent / "lowered/lowering.json"
                     for groups in targets.values() for bundle in groups.get("functional_bundles", ()))
    packages = [(summary.parent.parent / "bundle/bundle.json", summary) for summary in lowerings]
    for pair in selection.get("packages", ()):
        files = [root / pair[name] for name in ("bundle", "lowering")]
        present = [path.is_file() for path in files]
        if all(present):
            packages.append(tuple(files))
        elif any(present) or not pair.get("optional", False):
            absent = ", ".join(path.relative_to(root).as_posix()
                              for path, exists in zip(files, present, strict=True) if not exists)
            raise FileNotFoundError(f"corpus package missing {absent}")
        else:
            missing.setdefault("corpus_packages", []).extend(path.relative_to(root).as_posix() for path in files)
    programs = list(index_cases(root, packages))
    if not programs:
        raise ValueError("the preparation manifest selected no verified programs")

    corpus = root / "functional-corpus.json"
    write_pretty_json(corpus, {"schema": "merlin.functional_corpus.v1", "programs": programs})
    receipt = write_handoff(root, corpus, targets=targets, evidence=evidence,
                            preparation_sha256=sha256_file(config), missing_optional=missing)
    return receipt, corpus, len(programs)
