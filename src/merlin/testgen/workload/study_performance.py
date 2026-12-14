"""Reduce a measured dense tuning roster to a reproducible per-change gate."""

from collections import Counter, defaultdict
from math import prod

from merlin.common.digest import canonical_sha256
from merlin.testgen.workload.study_geometry import AXES
from merlin.testgen.workload.study_precision import choose_schedules


def _measurements(panel, receipt, engines, baseline):
    if receipt.get("study_panel_sha256") != canonical_sha256(panel):
        raise ValueError("schedule results must identify this exact study panel")
    roster = set(panel["performance_cover"]["selected_cases"])
    names = defaultdict(list)
    for key in roster:
        row = panel["performance_candidates"][key]
        shape = "x".join(map(str, row["shape_mkn"]))
        names[f"perf_{row['mapping']}_{shape}"].append(key)
    indexed = {}
    engine_builds = defaultdict(set)
    evidence_levels = defaultdict(set)
    for result in receipt["results"]:
        matches = names[result["name"]]
        key = result.get("case") or (matches[0] if len(matches) == 1 else None)
        if key not in roster or key in indexed or tuple(result["shape_mkn"]) != tuple(
            panel["performance_candidates"][key]["shape_mkn"]
        ):
            raise ValueError(f"unexpected, ambiguous or duplicate measured case {result['name']!r}")
        indexed[key] = result
        for schedule, arm in result["arms"].items():
            seen = set()
            for run in arm.get("runs", ()):
                engine = run["engine"]
                if engine not in engines:
                    continue
                if engine in seen:
                    raise ValueError(f"duplicate {engine} measurement for {key!r} on {schedule!r}")
                seen.add(engine)
                build = (run.get("engine_build") or {}).get("sha256")
                if build:
                    engine_builds[engine].add(canonical_sha256(build))
                if level := run.get("fidelity"):
                    evidence_levels[engine].add(level)
    if any(len(values) > 1 for values in (*engine_builds.values(), *evidence_levels.values())):
        raise ValueError("schedule comparisons mix builds or fidelity for the same engine")
    selected = sorted(indexed)
    rows = [indexed[key] for key in selected]
    timings = {engine: dict(zip(selected, choose_schedules(rows, engine=engine, baseline=baseline), strict=True))
               for engine in engines}
    builds = {engine: next(iter(hashes)) for engine, hashes in engine_builds.items()}
    levels = {engine: next(iter(values)) for engine, values in evidence_levels.items()}
    return timings, indexed, builds, levels


def _axis_regime(extent, step):
    if extent == 1:
        return "singleton"
    if extent < step:
        return "subtile"
    return "tail" if extent % step else "aligned"


def _crossovers(measured, candidates):
    """Bracket measured reversals while holding the other axes and arm set fixed."""
    series = defaultdict(list)
    for key, row in measured.items():
        if not row["paired"]:
            continue
        shape = tuple(row["mkn"])
        arms = tuple(sorted(row["exact_cycles"]))
        for dim in range(len(AXES)):
            series[(candidates[key]["mapping"], dim, shape[:dim] + shape[dim + 1:], arms)].append(
                (shape[dim], key)
            )
    for (mapping, dim, _fixed, _arms), points in sorted(series.items()):
        untied = [(extent, case) for extent, case in sorted(points) if len(measured[case]["best_checked"]) == 1]
        for (_, left), (_, right) in zip(untied, untied[1:]):
            low = measured[left]["best_checked"]
            high = measured[right]["best_checked"]
            if set(low).isdisjoint(high):
                yield {"mapping": mapping, "axis": AXES[dim], "cases": [left, right], "winners": [low, high]}


def _engine_agreement(timings, engine, confirmations):
    comparisons = []
    for other in confirmations:
        for key in sorted(timings[engine].keys() & timings[other].keys()):
            first, second = (timings[name][key] for name in (engine, other))
            if not _comparable(first, second):
                continue
            left, right = first["best_checked"], second["best_checked"]
            if left == right:
                status = "same_winners"
            else:
                status = "reversal" if set(left).isdisjoint(right) else "overlapping_tie"
            comparisons.append({"case": key, "shape_mkn": first["mkn"], "status": status,
                                "winners": {engine: left, other: right}})
    return comparisons


def _comparable(primary, other):
    return primary["paired"] and other["paired"] and primary["exact_cycles"].keys() == other["exact_cycles"].keys()


def _application_obligations(panel, candidates, timed, offer):
    """Count captured rank-two products by phase and keep the highest-work eligible shape."""
    groups = defaultdict(list)
    for key, row in candidates.items():
        for origin in row.get("application_sites", ()):
            groups[(origin["application"], origin["program"])].append(key)
    for capture in panel["captures"]:
        for phase in capture["phases"]:
            app, program = capture["application"], phase["program"]
            keys = groups[app, program]
            label = f"application:{app}:{phase['phase']}:dense"
            occurrences = Counter(keys)
            ranked = sorted(occurrences.keys() & timed.keys(), key=lambda key: (
                -prod(candidates[key]["shape_mkn"]) * occurrences[key], key
            ))
            offer(label, *[(key,) for key in ranked[:1]])


def _selection(panel, candidates, result, baseline, fixed):
    timed = {key: row for key, row in result.items() if baseline in row["exact_cycles"]}
    offered = defaultdict(list)

    def offer(label, *choices):
        offered[label].extend(choices)

    contracts = {row["mapping"]: row["tile_mkn"] for row in panel["functional_mapping_contracts"] if "tile_mkn" in row}
    for mapping, tile in contracts.items():
        for axis, step in zip(AXES, tile, strict=True):
            regimes = ["singleton", "aligned"]
            if step > 2:
                regimes.append("subtile")
            if step > 1:
                regimes.append("tail")
            for regime in regimes:
                offer(f"{mapping}:axis:{axis}:{regime}")
        offer(f"{mapping}:single_tile")
    for key, row in timed.items():
        mapping = candidates[key]["mapping"]
        for axis, extent, step in zip(AXES, row["mkn"], contracts[mapping], strict=True):
            offer(f"{mapping}:axis:{axis}:{_axis_regime(extent, step)}", (key,))
        if tuple(row["mkn"]) == tuple(contracts[mapping]):
            offer(f"{mapping}:single_tile", (key,))
        if row["paired"]:
            offer(f"{mapping}:winners:{'+'.join(row['best_checked'])}", (key,))
    for label in panel["performance_obligations"]:
        if label.split(":")[1] in {"tile", "operand", "result"}:
            offer(label)
    for row in panel["performance_panels"].values():
        cases = tuple(row["cases"])
        if len(cases) > 1 and all(key in timed for key in cases):
            for label in row["covers"]:
                offer(label, cases)
    _application_obligations(panel, candidates, timed, offer)
    for label, cases in fixed.items():
        if cases:
            offer(label, tuple(cases))
        else:
            offer(label)

    # Select whole boundary groups. Charge only for new executions and reuse
    # previously selected cases where they cover another decision.
    selected = set()
    witnesses = {}
    for label, choices in sorted(offered.items(), key=lambda item: (len(item[1]), item[0])):
        if not choices:
            continue
        cases = min(choices, key=lambda ids: (
            len(set(ids) - selected), sum(timed[key]["exact_cycles"][baseline] for key in set(ids) - selected), ids
        ))
        selected.update(cases)
        witnesses[label] = list(cases)
    return sorted(selected), witnesses, sorted(offered.keys() - witnesses.keys())


def performance_gate(panel, receipt, *, engine, baseline, confirmations=(), holdout=None):
    """Select measured development witnesses and report independent holdout evidence."""
    confirmations = tuple(sorted(set(confirmations) - {engine}))
    engines = (engine, *confirmations)
    evidence, raw, builds, levels = _measurements(panel, receipt, engines, baseline)
    candidates = panel["performance_candidates"]
    primary = evidence[engine]
    crossovers = list(_crossovers(primary, candidates))
    agreement = _engine_agreement(evidence, engine, confirmations)
    fixed = {f"crossover:{row['axis']}:{':'.join(row['cases'])}": row["cases"] for row in crossovers}
    for row in agreement:
        if row["status"] == "reversal":
            fixed[f"engine_reversal:{row['case']}"] = [row["case"]]
    refusals = defaultdict(list)
    for key, result in raw.items():
        if baseline not in primary[key]["exact_cycles"]:
            continue
        for arm, evidence_row in result["arms"].items():
            if evidence_row.get("refusal"):
                refusals[(candidates[key]["mapping"], arm, evidence_row["refusal"])].append(key)
    for (mapping, arm, reason), keys in refusals.items():
        label = f"{mapping}:refusal:{arm}:{reason}"
        legal = [key for key, row in primary.items() if {arm, baseline} <= row["exact_cycles"].keys()
                 and candidates[key]["mapping"] == mapping]
        pairs = [(left, right) for left in legal for right in keys]

        # Keep the closest measured positive comparator and refusal.
        fixed[label] = min(pairs, key=lambda pair: (
            sum(abs(x - y) for x, y in zip(*(primary[key]["mkn"] for key in pair), strict=True)), pair
        )) if pairs else ()
    selected, witnesses, missing = _selection(panel, candidates, primary, baseline, fixed)
    result = {
        "schema": "merlin.measured_performance_gate.v1",
        "target": panel["target"],
        "panel_sha256": canonical_sha256(panel),
        "receipt_sha256": canonical_sha256(receipt),
        "package_sha256": receipt.get("package_sha256"),
        "design_sha256": panel["design_sha256"],
        "facts_sha256": panel["facts_sha256"],
        "scope": "standalone_dense",
        "engine": engine,
        "baseline": baseline,
        "engine_build_sha256": builds,
        "engine_fidelity": levels,
        "confirmation_engines": list(confirmations),
        "selected_cases": selected,
        "development_case_count": len(panel["performance_cover"]["selected_cases"]),
        "timed_baseline_case_count": sum(baseline in row["exact_cycles"] for row in primary.values()),
        "missing_receipts": sorted(set(panel["performance_cover"]["selected_cases"]) - raw.keys()),
        "witnesses": witnesses,
        "uncovered": missing,
        "crossovers": crossovers,
        "engine_comparisons": agreement,
        "confirmation_needed": {other: [key for key in selected if primary[key]["paired"]
                                        and not _comparable(primary[key], evidence[other][key])]
                                for other in confirmations},
        "cases": {key: {"shape_mkn": candidates[key]["shape_mkn"], "mapping": candidates[key]["mapping"],
                        "application_sites": candidates[key].get("application_sites", []),
                        "arms": raw[key]["arms"], "timings": {name: evidence[name][key] for name in engines}}
                  for key in selected},
    }
    input_paths = ("panel", "package", "source_receipt")
    if all(key in receipt for key in input_paths):
        result["inputs"] = {key: receipt[key] for key in input_paths}
    if holdout:
        independent, checked = holdout["panel"], holdout["receipt"]
        if (independent.get("source_panel_sha256") != result["panel_sha256"]
                or independent.get("design_sha256") != result["design_sha256"]):
            raise ValueError("holdout was selected from a different development panel")
        visible = {tuple(row["shape_mkn"]) for row in candidates.values()}
        holdout_cases = independent["performance_candidates"]
        if visible.intersection(tuple(row["shape_mkn"]) for row in holdout_cases.values()):
            raise ValueError("holdout shape overlaps the development roster")
        separate, holdout_raw, holdout_builds, holdout_levels = _measurements(independent, checked, engines, baseline)
        if (any(builds.get(name, digest) != digest for name, digest in holdout_builds.items())
                or any(levels.get(name, fidelity) != fidelity for name, fidelity in holdout_levels.items())):
            raise ValueError("holdout and development mix builds or fidelity for the same engine")
        result["holdout"] = {"panel_sha256": canonical_sha256(independent),
                             "receipt_sha256": canonical_sha256(checked),
                             "engine_build_sha256": holdout_builds,
                             "engine_fidelity": holdout_levels,
                             "case_count": len(holdout_cases), "timings": separate,
                             "package_sha256": checked.get("package_sha256"),
                             "missing_receipts": sorted(set(independent["performance_cover"]["selected_cases"])
                                                        - holdout_raw.keys()),
                             "engine_comparisons": _engine_agreement(separate, engine, confirmations)}
        if all(key in checked for key in input_paths):
            result["holdout"]["inputs"] = {key: checked[key] for key in input_paths}
    result["gate_sha256"] = canonical_sha256(result)
    return result
