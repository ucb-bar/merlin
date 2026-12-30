"""Join frozen compiler measurements with the archived reference series."""

import csv
import json

from merlin.oot.grading.archive import ARCHIVE
from merlin.common.digest import canonical_sha256, sha256_file, write_pretty_json
from merlin.oot.grading.measurement import WARM_PROTOCOL, genuine_cycles
from merlin.oot.grading.frozen import checked_reference
from merlin.oot.grading.historical_cases import CATALOG_SHA256
from merlin.oot.grading.run import geomean

PEAK_MACS = ARCHIVE["PEAK_MACS"]
FIGURE_INPUTS = ARCHIVE["FIGURE_INPUTS"]
EXTERNAL = {"iree", "tvm", "voyager", "agentic"}
REFERENCE_AGFI = ARCHIVE["REFERENCE_AGFI"]
REFERENCE_HW_CONFIG = ARCHIVE["REFERENCE_HW_CONFIG"]
SPIKE_SERIES = "Merlin candidate (Spike)"
FIRESIM_SERIES = "Merlin candidate (FireSim)"


def _read(path):
    return json.loads(path.read_text())


def _originals(figure_data):
    originals = {}
    for figure, (filename, digest) in FIGURE_INPUTS.items():
        path = figure_data / filename
        if sha256_file(path) != digest:
            raise ValueError(f"{path}: figure data differs from the archived historical input")
        originals[figure] = _read(path)
    return originals


def _candidate_point(case, macs, candidate, *, series, source):
    cycles = candidate.get("cycles")
    measured = candidate.get("passed") is True and candidate.get("status") == "timed" and genuine_cycles(cycles)
    return {"case": case, "series": series, "source": source, "status": candidate.get("status", "not_run"),
            "cycles": cycles if measured else None, "utilization_pct": 100 * macs / (PEAK_MACS * cycles) if measured else None,
            "elf_sha256": candidate.get("elf_sha256"), "detail": candidate.get("detail")}


def _firesim_receipts(directory, coverage, libraries):
    """Revalidate frozen evaluator logs before using any hardware point."""
    from merlin.oot.grading.frozen import _validate

    plan = _read(directory / "plan.json")
    hardware = plan["hardware"]
    pins = hardware["remote"]
    if (plan["schema"] != "merlin.frozen_fpga.v1" or plan["target"] != ARCHIVE["target"]
            or hardware["name"] != "firesim" or hardware["driver"] != "firesim"
            or pins.get("agfi") != REFERENCE_AGFI or pins.get("hw_config") != REFERENCE_HW_CONFIG):
        raise ValueError("FireSim plan did not identify the reference hardware")
    if not coverage or plan.get("coverage_sha256") != sha256_file(coverage):
        raise ValueError("FireSim requires the exact reviewed compiler coverage")
    replay = _read(coverage)
    if plan["compiler_sha256"] != _read(coverage.with_name("measurement.json"))["identity"]["candidate"]:
        raise ValueError("FireSim plan and compiler identity differ")
    sources = {"historical": {row["case"]: row["candidate"] for row in replay["cases"]}}
    if "libraries_sha256" in plan:
        if not libraries or plan["libraries_sha256"] != sha256_file(libraries):
            raise ValueError("FireSim requires the exact reviewed library report")
        sources.update(_read(libraries)["systems"])
    measured = {system: {} for system in sources}
    pending = {f"{system}/{case}": (system, case, row["elf_sha256"])
               for system, cases in sources.items() for case, row in cases.items()}
    digests = {}
    fingerprint = canonical_sha256(plan)
    if "boots" in plan:
        from merlin.oot.grading.campaign import boot_results

        if (plan.get("boot_protocol") != "merlin.rv64.sequential.v1" or len(plan["cases"]) != len(pending)
                or {r["name"]: r["elf_sha256"] for r in plan["cases"]} != {k: v[2] for k, v in pending.items()}):
            raise ValueError("unexpected sequential comparison roster")
        points, digests = boot_results(directory, plan)
        return {pending[name][1]: point for name, point in points.items()}, {}, digests
    for index, row in enumerate(plan["cases"]):
        if row["tier"] not in ("historical", "control"):
            continue
        match = pending.pop(row["name"], None)
        if not match or match[2] != row["elf_sha256"] or row["protocol"] != WARM_PROTOCOL:
            raise ValueError(f"{row['name']}: unpaired FireSim ELF or protocol")
        system, case, digest = match
        path = directory / "receipts" / f"{index:04d}" / "result.json"
        if not path.exists():
            continue
        result = _read(path)
        _validate(result, row, fingerprint, hardware, plan["limit"], path.parent)
        timed = result["passed"] and genuine_cycles(result["cycles"])
        measured[system][case] = {
            "status": "timed" if timed else "untimed" if result["passed"] else "failed",
            "passed": result["passed"], "cycles": result["cycles"] if timed else None,
            "elf_sha256": digest, "detail": result.get("detail"),
        }
        digests[row["name"]] = sha256_file(path)
    if pending:
        raise ValueError("FireSim plan omits reviewed comparisons")
    return measured.pop("historical"), measured, digests


def _archived(case, series, utilization, mark=""):
    source = "supplied reference result" if series in EXTERNAL else "archived reference FireSim"
    status = mark or ("reported" if genuine_cycles(utilization) else "unavailable")
    return {"case": case, "series": series, "source": source, "status": status, "utilization_pct": utilization}


def _paired(speedups, rows):
    expected = len({row["case"] for row in rows})
    return {"paired": len(speedups), "total": expected,
            "speedup": geomean(speedups.values()) if len(speedups) == expected else None}


def _paired_panel(cases, reference, candidate, *, hardware):
    """Count every case once, even when several sweeps include it."""
    rows = []
    for name, case in cases.items():
        point = candidate.get(name, {})
        base = reference["cases"][name]["firesim_cycles" if hardware else "cycles"]
        cycles = point.get("cycles")
        valid = (point.get("passed") is True and point.get("status") == "timed"
                 and genuine_cycles(cycles) and genuine_cycles(base))
        rows.append(dict(case=name, family=case["family"], reference_cycles=base,
                         candidate_cycles=cycles if valid else None,
                         speedup=base / cycles if valid else None,
                         within_2pct=valid and 100 * cycles <= 102 * base))

    def summarize(group):
        ratios = {r["case"]: r["speedup"] for r in group if r["speedup"] is not None}
        return dict(_paired(ratios, group), within_2pct=sum(r["within_2pct"] for r in group),
                    missing=[r["case"] for r in group if r["speedup"] is None],
                    regressions=[r["case"] for r in group if r["speedup"] is not None and not r["within_2pct"]])

    families = sorted({r["family"] for r in rows})
    return dict(all=summarize(rows), cases=rows,
                families={f: summarize([r for r in rows if r["family"] == f]) for f in families})


def _checked_points(root, manifest, candidates):
    """Bind every scored point to its executed binary and timing window."""
    from merlin.oot.grading.frozen import _replay_elf

    identity = manifest["identity"]
    roster = [p["name"] for p in identity["programs"]]
    if roster != list(candidates):
        raise ValueError("candidate rows differ from the measurement order")
    for index, name in enumerate(roster):
        point = candidates[name]
        if point.get("status") != "timed":
            if point.get("cycles") is not None:
                raise ValueError(f"unscored candidate claims cycles for {name}")
            continue
        receipt = _read(root / "receipts" / "candidate" / f"{index:04d}.json")
        result = receipt["outcome"]
        if (receipt["measurement_sha256"] != manifest["sha256"] or receipt["side"] != "candidate"
                or receipt["case"] != name or result["program"] != name or point["passed"] is not True
                or not genuine_cycles(point["cycles"]) or point["cycles"] != result["cycles"]
                or point["elf_sha256"] != result["sha256"]):
            raise ValueError(f"candidate timing does not match the receipt for {name}")
        _replay_elf(receipt, root / "candidate" / f"{index:03d}", identity["engine"])


def _comparisons(references, catalog, coverage, replay, cases, candidates, hardware):
    """Additional evaluator comparisons never change the study's selection or baseline."""
    if not references:
        return {}
    if not coverage:
        raise ValueError("a reference comparison requires a candidate replay")
    manifest = _read(coverage.with_name("measurement.json"))
    identity = manifest["identity"]
    digest = canonical_sha256({"schema": manifest["schema"], "identity": identity})
    if (digest != manifest["sha256"] or digest != replay["measurement_sha256"]
            or identity["panel_sha256"] != CATALOG_SHA256 or identity["protocol"] != WARM_PROTOCOL
            or len(candidates) != len(replay["cases"]) or not candidates.keys() <= cases.keys()):
        raise ValueError("candidate measurement or case roster differs from the warm panel")
    _checked_points(coverage.parent, manifest, candidates)
    result = {}
    for path in references:
        reference = checked_reference(path, catalog, identity["engine"])
        name = reference["name"]
        if (not name or name in result or reference["protocol"] != WARM_PROTOCOL
                or any(row.get("passed") is not True or not genuine_cycles(row.get("firesim_cycles"))
                       for row in reference["cases"].values())):
            raise ValueError("expected distinct passing references with archived warm hardware timings")
        result[name] = dict(sha256=sha256_file(path),
                            spike=_paired_panel(cases, reference, candidates, hardware=False),
                            firesim=_paired_panel(cases, reference, hardware, hardware=True))
    return result


def compare(catalog, figure_data, out, *, coverage=None, firesim=None, libraries=None, references=()):
    """Write plot-ready CSVs. A missing or failed candidate stays visible as a blank point."""
    if sha256_file(catalog) != CATALOG_SHA256:
        raise ValueError("the case catalog differs from the frozen historical catalog")
    cases = {row["case_id"]: row for row in _read(catalog)["cases"]}
    replay = _read(coverage) if coverage else {}
    if coverage and (replay.get("schema") != "merlin.historical_replay" or replay.get("catalog_sha256") != CATALOG_SHA256):
        raise ValueError("the candidate report belongs to a different historical catalog")
    candidates = {row["case"]: row["candidate"] for row in replay.get("cases", [])}
    hardware, stock, hardware_digests = _firesim_receipts(firesim, coverage, libraries) if firesim else ({}, {}, {})
    comparisons = _comparisons(references, catalog, coverage, replay, cases, candidates, hardware)
    controls = _read(libraries) if libraries else {}
    if libraries and (controls.get("schema") != "merlin.historical_library_replay"
                      or controls.get("catalog_sha256") != CATALOG_SHA256 or controls.get("protocol") not in (WARM_PROTOCOL, ARCHIVE["warm_protocol"])
                      or not controls.get("engine", {}).get("pinned")):
        raise ValueError("library results belong to a different historical panel or timing scope")
    if libraries and coverage:
        manifest = _read(coverage.with_name("measurement.json"))
        if (manifest["sha256"] != replay.get("measurement_sha256") or manifest["identity"]["protocol"] not in (WARM_PROTOCOL, ARCHIVE["warm_protocol"])
                or manifest["identity"]["engine"] != controls.get("engine")):
            raise ValueError("candidate and library measurements use different pinned engines")

    def candidate_points(case):
        macs = cases[case]["useful_macs"]
        yield _candidate_point(case, macs, candidates.get(case, {}), series=SPIKE_SERIES, source="pinned Annotated Spike")
        if firesim is not None:
            yield _candidate_point(case, macs, hardware.get(case, {}), series=FIRESIM_SERIES, source="reference FireSim image")
        for system, results in stock.items():
            yield _candidate_point(case, macs, results.get(case, {}), series=f"{system} (FireSim)",
                                   source="reference FireSim image")
        for system, results in controls.get("systems", {}).items():
            saved = results.get(case)
            if saved is None:
                continue
            status = ("failed" if not saved["passed"] else "timed" if genuine_cycles(saved["cycles"]) else "untimed")
            detail = ", ".join(saved.get("timing_limitations", ())) or saved.get("detail")
            yield _candidate_point(case, macs, dict(saved, status=status, detail=detail), series=f"{system} (Spike)",
                                   source="pinned Annotated Spike")

    originals = _originals(figure_data)
    framework = []
    framework_positions = {}
    for key, (utilization, mark) in originals["framework-utilization"]["values"].items():
        system, case = key.split("|")
        position = framework_positions.setdefault(case, len(framework_positions) + 1)
        framework.append(dict(_archived(case, system, utilization, mark), position=position))
    framework.extend(dict(point, position=position) for case, position in framework_positions.items()
                     for point in candidate_points(case))
    sweeps, sweep_positions = [], {}
    for row in originals["shape-sweeps"]["cells"]:
        sweep, case = row["strip"], row["case_id"]
        positions = sweep_positions.setdefault(sweep, {})
        position = positions.setdefault(case, len(positions) + 1)
        sweeps.append(dict(_archived(case, row["system"], row["util_pct"]), sweep=sweep, position=position))
    sweeps.extend(dict(point, sweep=sweep, position=position)
                  for sweep, positions in sweep_positions.items() for case, position in positions.items()
                  for point in candidate_points(case))
    out.mkdir(parents=True, exist_ok=True)
    receipts = {}
    for figure, rows in (("framework-utilization", framework), ("shape-sweeps", sweeps)):
        path = out / f"{figure}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, ("sweep", "position", "case", "series", "source", "status", "cycles",
                                             "utilization_pct", "elf_sha256", "detail"))
            writer.writeheader()
            writer.writerows(rows)
        new = [row for row in rows if row["series"] == SPIKE_SERIES]
        main = [row for row in new if cases[row["case"]]["family"] == "main16"]
        pairs = {}
        for system, results in controls.get("systems", {}).items():
            speedups = {}
            for row in new:
                case, cycles = row["case"], row["cycles"]
                reference = results.get(case, {})
                if cycles is not None and reference.get("passed") and genuine_cycles(reference.get("cycles")):
                    speedups[case] = reference["cycles"] / cycles
            pairs[system] = _paired(speedups, new)
        on_device = {}
        for system, results in stock.items():
            speedups = {case: results[case]["cycles"] / hardware[case]["cycles"]
                        for case in {row["case"] for row in new}
                        if all(side.get(case, {}).get("status") == "timed" for side in (results, hardware))}
            on_device[system] = _paired(speedups, new)
        receipts[figure] = {"file": path.name, "sha256": sha256_file(path),
                            "cases": len({row["case"] for row in new}),
                            "main16_cases": len(main),
                            "spike_timed": len({row["case"] for row in new if row["cycles"] is not None}),
                            "firesim_timed": len({row["case"] for row in rows
                                                  if row["series"] == FIRESIM_SERIES and row["cycles"] is not None}),
                            "paired_library_spike": pairs,
                            "paired_library_firesim": on_device}
    sequential = firesim and "boots" in _read(firesim / "plan.json")
    write_pretty_json(out / "comparison.json", {
        "catalog_sha256": CATALOG_SHA256, "series_inputs": {fig: digest for fig, (_, digest) in FIGURE_INPUTS.items()},
        "peak_macs_per_cycle": PEAK_MACS,
        "coverage_sha256": sha256_file(coverage) if coverage else None,
        "libraries_sha256": sha256_file(libraries) if libraries else None,
        "firesim_receipts": hardware_digests,
        "references": comparisons,
        "timing": {"spike": "one warm-up, one timed complete call (estimated)",
                   "candidate_firesim": "one warm-up, one timed complete call on the reference image"
                                         + (" (sequential guests share device state within a boot)" if sequential else ""),
                   "archived_firesim": "median of five warmed calls in the archived measurement"},
        "figures": receipts,
    })
    return receipts
