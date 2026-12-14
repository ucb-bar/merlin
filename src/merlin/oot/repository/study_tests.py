"""Publish experiment test selections alongside the generated OOT test suites."""

import json
from os.path import relpath
from pathlib import Path
from shutil import copyfile
from urllib.parse import quote

from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json
from merlin.oot.repository.manifest import load
from merlin.oot.repository.preparation import _files_page, _tree


def _functional_scopes(repository, functional_path, functional):
    scopes = {"aten": "aten", "op": "op", "attention": "layer", "quantization": "layer"}
    destinations = {}
    selected = set(functional["selected"])
    if not selected or not selected <= functional["full_cases"].keys():
        raise ValueError("functional gate must select cases from its full roster")
    for name, row in functional["full_cases"].items():
        scope = scopes[row["family"]]
        destination = repository / "tests" / scope
        paths = {}
        for key, pin in row["artifacts"].items():
            if Path(pin["path"]).is_absolute():
                raise ValueError(f"{name}: expected a relative artifact path for {key}")
            source = (functional_path.parent / pin["path"]).resolve(strict=True)
            if sha256_file(source) != pin["sha256"]:
                raise ValueError(f"{name}: {key} differs from the functional gate digest")
            if scope != "aten" and key in {"declaration", "workload_source", "workload_config"}:
                if any(not part or part in {".", ".."} for part in name.split("/")):
                    raise ValueError(f"invalid functional case name {name!r}")
                case = destination / "cases" / name
                case.mkdir(parents=True, exist_ok=True)
                source = Path(copyfile(source, case / source.name))
            paths[key] = pin | {"path": relpath(source, destination)}
        destinations.setdefault(destination, {})[name] = row | {
            "selected": name in selected, "artifacts": paths,
        }
    return destinations


def _scope_page(destination, cases, index):
    lines = ["# Study functional cases", "", "The selected cases form the per-change gate.", "",
             "| Case | In gate | Placement | PyTorch | Golden | Interface |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name, row in cases.items():
        artifacts = row["artifacts"]
        source = artifacts.get("declaration") or artifacts.get("workload_source") or artifacts.get("export")
        paths = (source, artifacts.get("golden"), artifacts.get("interface"))
        links = [f"[{label}]({quote(pin['path'])})" if pin else "—"
                 for label, pin in zip(("Source", "Expected", "IR"), paths, strict=True)]
        cells = [f"`{name}`", "yes" if row["selected"] else "", row["placement"], *links]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(("", f"[Manifest]({index.name})"))
    page = destination / "study-functional.md"
    page.write_text("\n".join(lines) + "\n")
    return page


def _native_runs(path, engine):
    replay = json.loads(path.read_text())
    if "runs" in replay:
        runs = [row for row in replay["runs"] if row["engine"] == engine]
        return bool(runs) and all(row["passed"] is True for row in runs)
    samples = replay.get("samples", ())
    if not samples or replay.get("passed") is not True:
        return False
    for sample in samples:
        source = Path(sample["path"])
        if source.is_absolute():
            raise ValueError("native cohort sample paths must be relative")
        receipt = path.parent / source
        if sha256_file(receipt) != sample["sha256"]:
            raise ValueError("native cohort sample differs from its receipt")
        leaf = json.loads(receipt.read_text())
        runs = [row for row in leaf.get("runs", ()) if row["engine"] == engine]
        if not runs or any(row["passed"] is not True for row in runs):
            return False
    return True


def publish_study_tests(repository, *, functional=None, performance=None, proofs=(), native=()):
    """Index the gate and rebased case links while keeping its proof and execution scope."""
    repository = Path(repository).resolve(strict=True)
    target = load(repository).target
    entries = []
    functional_record = None
    if functional is not None:
        functional = Path(functional).resolve(strict=True)
        functional_record = json.loads(functional.read_text())
        if (functional_record.get("schema"), functional_record.get("target")) != ("merlin.functional_gate.v1", target):
            raise ValueError("functional gate must identify the OOT target")
        entries.append((f"Functional gate ({len(functional_record['selected'])} selected)", functional))
    if performance is not None:
        performance = Path(performance).resolve(strict=True)
        record = json.loads(performance.read_text())
        digest = record.pop("gate_sha256", None)
        if (record.get("schema"), record.get("target")) != ("merlin.measured_performance_gate.v1", target):
            raise ValueError("performance gate must identify the OOT target")
        if digest != canonical_sha256(record):
            raise ValueError("invalid measured performance gate digest")
        if functional_record is not None and any(record[key] != functional_record[key]
                                                  for key in ("design_sha256", "facts_sha256")):
            raise ValueError("functional and performance gates describe different hardware")
        entries.append((f"Dense performance gate ({len(record['selected_cases'])} selected)", performance))
        _files_page(repository / "tests/kernel/performance", "Dense performance selection", [entries[-1]],
                    introduction="The gate records measured standalone shapes, schedule variants and RTL "
                                 "confirmation runs. Held-out shapes use a separate cohort.")
    if functional_record is not None:
        for destination, cases in _functional_scopes(repository, functional, functional_record).items():
            index = destination / "study-functional.json"
            write_pretty_json(index, {"target": target, "gate_sha256": sha256_file(functional), "cases": cases}, mkdir=True)
            page = _scope_page(destination, cases, index)
            entries.append((f"{destination.name.capitalize()} cases ({len(cases)})", page))
    for path in proofs:
        path = Path(path).resolve(strict=True)
        entries.append(("Lean proof · " + path.parent.name, path))
    native_entries = {}
    for scope, path in native:
        if scope not in {"layer", "model"}:
            raise ValueError(f"unknown native application scope {scope!r}")
        path = Path(path).resolve(strict=True)
        receipt = json.loads(path.read_text())
        if (receipt.get("schema"), receipt.get("target"), receipt.get("scope")) != (
            "merlin.native_application_evidence.v1", target, scope,
        ):
            raise ValueError("native evidence must identify the OOT target and application scope")
        if functional_record is not None and receipt["design_sha256"] != functional_record["design_sha256"]:
            raise ValueError("native and functional evidence describe different hardware")
        for key in ("bundle", "interface", "artifact", "native_receipt"):
            source = Path(receipt[key])
            if source.is_absolute() or sha256_file(path.parent / source) != receipt[f"{key}_sha256"]:
                raise ValueError(f"native {key} differs from its receipt")
        comparison = receipt["comparisons"]
        passed = (_native_runs(path.parent / receipt["native_receipt"], receipt["native_engine"])
                  and bool(comparison) and all(row["ok"] is True for row in comparison))
        outcome = "passed" if passed else "failed"
        cohort = " · held-out" if receipt.get("visible") is False else ""
        label = f"Native {scope} · {receipt['program']}{cohort} ({outcome})"
        entries.append((label, path))
        native_entries.setdefault(scope, []).append((label, path))
    for scope, receipts in native_entries.items():
        _files_page(repository / "tests" / scope / "native", "Native application execution", receipts)
    directory = repository / "tests/study"
    _files_page(directory, "Experiment test gates", entries,
                introduction="Open the case index for source, goldens and cached interfaces. The gate receipts record "
                             "the proof scope or execution engine for each check.")
    readme = repository / "tests/README.md"
    link = "[Experiment test gates](study/README.md)"
    previous = readme.read_text() if readme.is_file() else "# Compiler tests\n"
    if link not in previous:
        readme.write_text(previous.rstrip() + f"\n\n{link}\n")
    tree = repository / "experiment/repository-tree.txt"
    if tree.is_file():
        tree.write_text(_tree(repository))
    return directory / "README.md"
