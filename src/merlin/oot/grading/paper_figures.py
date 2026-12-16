"""Join frozen compiler measurements with the original Gemmini paper figure data."""

import csv
import json
from pathlib import Path
from tempfile import mkdtemp

from merlin.common.digest import is_sha256, sha256_file, write_pretty_json
from merlin.oot.grading.measurement import INDEX, WARM_PROTOCOL, genuine_cycles
from merlin.oot.grading.paper import CATALOG_SHA256
from merlin.oot.grading.run import geomean

PEAK_MACS = 256
FIGURE_INPUTS = {
    "figure-8": ("f1_cross_framework_compact.notes.json",
                 "d669f80d25910881a7ba36e6c6c2611f0fa345928a2bd482630155569b2d6825"),
    "figure-12": ("f2_sandwich_warm_repeat.notes.json",
                  "563933ab7809e07c80ffe73548652a33a4c3e2f5240e0f83baaef62d86afaf1d"),
}
EXTERNAL = {"iree", "tvm", "voyager", "agentic"}
PAPER_AGFI = "agfi-09268e63eac5f1c08"
PAPER_HW_CONFIG = "firesim_rocket_singlecore_gemmini_no_nic_l2_llc4mb_ddr3"
SPIKE_SERIES = "Merlin EL3 (Spike)"
FIRESIM_SERIES = "Merlin EL3 (FireSim)"


def _read(path):
    return json.loads(path.read_text())


def _originals(figure_data):
    originals = {}
    for figure, (filename, digest) in FIGURE_INPUTS.items():
        path = figure_data / filename
        if sha256_file(path) != digest:
            raise ValueError(f"{path}: figure data differs from the archived paper input")
        originals[figure] = _read(path)
    return originals


def _candidate_point(case, macs, candidate, *, series, source):
    cycles = candidate.get("cycles")
    measured = candidate.get("passed") and genuine_cycles(cycles)
    return {"case": case, "series": series, "source": source, "status": candidate.get("status", "not_run"),
            "cycles": cycles if measured else None, "utilization_pct": 100 * macs / (PEAK_MACS * cycles) if measured else None,
            "elf_sha256": candidate.get("elf_sha256"), "detail": candidate.get("detail")}


def _firesim_receipts(replays, candidates):
    measurements, digests = {}, {}
    if replays is None:
        return measurements, digests
    for path in sorted(replays.glob("*/elf-replay.json")):
        case = path.parent.name
        measurements[case] = _firesim_result(path, candidates.get(case, {}))
        digests[case] = sha256_file(path)
    return measurements, digests


def _firesim_result(path, source):
    case = path.parent.name
    record = _read(path)
    digest = record["elf_sha256"]
    if not digest or source.get("elf_sha256") != digest:
        raise ValueError(f"{case}: FireSim replay differs from the frozen candidate ELF")
    entries = [row for row in record["runs"] if row["fidelity"] == "fpga-sim"]
    if len(entries) != 1:
        raise ValueError(f"{case}: expected one FireSim result")
    (result,) = entries
    profile = result["profile"]
    if (profile.get("pinned") is not True or profile.get("agfi") != PAPER_AGFI
            or profile.get("hw_config") != PAPER_HW_CONFIG):
        raise ValueError(f"{case}: FireSim replay did not identify the paper hardware")
    cycles = result.get("timed_cycles")
    status = "failed" if not result["passed"] else "timed" if genuine_cycles(cycles) else "untimed"
    return {"passed": result["passed"], "cycles": cycles, "status": status, "elf_sha256": digest,
            "detail": result.get("detail")}


def _firesim_inputs(coverage, libraries, cases):
    report, controls = _read(coverage), _read(libraries)
    manifest = _read(coverage.with_name(INDEX))
    if (report.get("schema") != "merlin.paper_replay.v1" or report.get("catalog_sha256") != CATALOG_SHA256
            or report.get("measurement_sha256") != manifest["sha256"]
            or manifest["identity"]["protocol"] != WARM_PROTOCOL
            or controls.get("schema") != "merlin.paper_library_replay.v1"
            or controls.get("catalog_sha256") != CATALOG_SHA256 or controls.get("protocol") != WARM_PROTOCOL):
        raise ValueError("FireSim replay needs the frozen paper measurement and matching stock FSM ELF receipts")
    candidates = {row["case"]: row["candidate"] for row in report["cases"]}
    fsm = controls["systems"]["gemmini-fsm"]
    if (not cases or len(set(cases)) != len(cases) or set(cases) - (candidates.keys() & fsm.keys())
            or any(Path(case).name != case or case == ".." for case in cases)):
        raise ValueError("choose distinct cases available in both frozen paper reports")
    paths = {row["case"]: row["outcome"]["elf"] for ref in coverage.parent.glob("receipts/candidate/*.json")
             if (row := _read(ref))["measurement_sha256"] == manifest["sha256"] and row.get("outcome")}
    tasks = []
    for case in cases:
        for side, row, elf in (("candidate", candidates[case], paths.get(case)),
                               ("gemmini-fsm", fsm[case], libraries.parent / "gemmini-fsm" / case / "forward.elf")):
            digest = row.get("elf_sha256")
            if not row.get("passed") or not elf or not is_sha256(digest) or sha256_file(elf) != digest:
                raise ValueError(f"{case} {side}: exact passing frozen ELF is unavailable")
            tasks.append((case, side, Path(elf), digest))
    return tasks


def replay_firesim(coverage, libraries, out, *, cases, plan=False):
    """Replay the exact frozen compiler and stock-FSM binaries on the pinned paper image."""
    from merlin.oot.engines import ToolsMissing
    from merlin.oot.grading.measurement import claim, write
    from merlin.runtime.elf import replay_elf
    from merlin.runtime.toolchain import Tools

    tasks = _firesim_inputs(coverage, libraries, cases)
    if plan:
        write(out / "plan.json", {"requested": list(cases), "elfs": [
            {"case": case, "side": side, "elf_sha256": digest} for case, side, _, digest in tasks
        ]})
        return {}
    tools = Tools.find()
    failures = {}
    with claim(out):
        for case, side, elf, digest in tasks:
            target = out / side / case
            receipt = target / "elf-replay.json"
            try:
                if not receipt.is_file():
                    if target.exists():
                        archive = Path(mkdtemp(dir=target.parent, prefix=f".{case}.incomplete-"))
                        target.rename(archive / "replay")
                    replay_elf(elf, "gemmini", ("firesim",), target, sha256=digest, tools=tools)
                measured = _firesim_result(receipt, {"elf_sha256": digest})
                if measured["status"] != "timed":
                    failures[f"{side}/{case}"] = measured["detail"] or measured["status"]
            except (OSError, ValueError, ToolsMissing) as exc:
                failures[f"{side}/{case}"] = str(exc)
        write(out / "status.json", {"requested": list(cases), "failures": failures})
    return failures


def _archived(case, series, utilization, mark=""):
    source = "supplied paper result" if series in EXTERNAL else "archived paper FireSim"
    status = mark or ("reported" if genuine_cycles(utilization) else "unavailable")
    return {"case": case, "series": series, "source": source, "status": status, "utilization_pct": utilization}


def compare(catalog, figure_data, out, *, coverage=None, firesim=None, libraries=None, firesim_libraries=None):
    """Write plot-ready CSVs. A missing or failed candidate stays visible as a blank point."""
    if sha256_file(catalog) != CATALOG_SHA256:
        raise ValueError("the case catalog differs from the frozen paper catalog")
    cases = {row["case_id"]: row for row in _read(catalog)["cases"]}
    replay = _read(coverage) if coverage else {}
    if coverage and (replay.get("schema") != "merlin.paper_replay.v1" or replay.get("catalog_sha256") != CATALOG_SHA256):
        raise ValueError("the candidate report belongs to a different paper catalog")
    candidates = {row["case"]: row["candidate"] for row in replay.get("cases", [])}
    hardware, hardware_digests = _firesim_receipts(firesim, candidates)
    controls = _read(libraries) if libraries else {}
    if libraries and (controls.get("schema") != "merlin.paper_library_replay.v1"
                      or controls.get("catalog_sha256") != CATALOG_SHA256 or controls.get("protocol") != WARM_PROTOCOL
                      or not controls.get("engine", {}).get("pinned")):
        raise ValueError("library results belong to a different paper panel or timing scope")
    if libraries and coverage:
        manifest = _read(coverage.with_name("measurement.json"))
        if (manifest["sha256"] != replay.get("measurement_sha256") or manifest["identity"]["protocol"] != WARM_PROTOCOL
                or manifest["identity"]["engine"] != controls.get("engine")):
            raise ValueError("candidate and library measurements use different pinned engines")
    if firesim_libraries is not None and (libraries is None or firesim is None):
        raise ValueError("stock FSM FireSim results require both the library manifest and candidate FireSim directory")
    fsm, fsm_digests = _firesim_receipts(firesim_libraries, controls.get("systems", {}).get("gemmini-fsm", {}))

    def candidate_points(case):
        macs = cases[case]["useful_macs"]
        yield _candidate_point(case, macs, candidates.get(case, {}), series=SPIKE_SERIES, source="pinned Annotated Spike")
        if firesim is not None:
            yield _candidate_point(case, macs, hardware.get(case, {}), series=FIRESIM_SERIES, source="paper FireSim image")
        if firesim_libraries is not None:
            yield _candidate_point(case, macs, fsm.get(case, {}), series="gemmini-fsm (FireSim)",
                                   source="paper FireSim image")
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
    for key, (utilization, mark) in originals["figure-8"]["values"].items():
        system, case = key.split("|")
        position = framework_positions.setdefault(case, len(framework_positions) + 1)
        framework.append(dict(_archived(case, system, utilization, mark), position=position))
    framework.extend(dict(point, position=position) for case, position in framework_positions.items()
                     for point in candidate_points(case))
    sweeps, sweep_positions = [], {}
    for row in originals["figure-12"]["cells"]:
        sweep, case = row["strip"], row["case_id"]
        positions = sweep_positions.setdefault(sweep, {})
        position = positions.setdefault(case, len(positions) + 1)
        sweeps.append(dict(_archived(case, row["system"], row["util_pct"]), sweep=sweep, position=position))
    sweeps.extend(dict(point, sweep=sweep, position=position)
                  for sweep, positions in sweep_positions.items() for case, position in positions.items()
                  for point in candidate_points(case))
    out.mkdir(parents=True, exist_ok=True)
    receipts = {}
    for figure, rows in (("figure-8", framework), ("figure-12", sweeps)):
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
            pairs[system] = {"paired": len(speedups), "speedup": geomean(speedups.values())}
        fsm_pairs = {case: fsm[case]["cycles"] / hardware[case]["cycles"] for case in {row["case"] for row in new}
                     if all(side.get(case, {}).get("status") == "timed" for side in (fsm, hardware))}
        receipts[figure] = {"file": path.name, "sha256": sha256_file(path),
                            "cases": len({row["case"] for row in new}),
                            "main16_cases": len(main),
                            "spike_timed": len({row["case"] for row in new if row["cycles"] is not None}),
                            "firesim_timed": len({row["case"] for row in rows
                                                  if row["series"] == FIRESIM_SERIES and row["cycles"] is not None}),
                            "paired_library_spike": pairs,
                            "paired_fsm_firesim": {"paired": len(fsm_pairs), "speedup": geomean(fsm_pairs.values())}}
    write_pretty_json(out / "comparison.json", {
        "catalog_sha256": CATALOG_SHA256, "paper_inputs": {fig: digest for fig, (_, digest) in FIGURE_INPUTS.items()},
        "peak_macs_per_cycle": PEAK_MACS,
        "coverage_sha256": sha256_file(coverage) if coverage else None,
        "libraries_sha256": sha256_file(libraries) if libraries else None,
        "firesim_receipts": hardware_digests,
        "fsm_firesim_receipts": fsm_digests,
        "timing": {"spike": "one warm-up, one timed complete call (estimated)",
                   "candidate_firesim": "one warm-up, one timed complete call on the paper image",
                   "archived_firesim": "median of five warmed calls in the original paper"},
        "figures": receipts,
    })
    return receipts
