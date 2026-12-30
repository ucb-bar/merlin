"""Export per-program, per-resource and overlap observations from a grade."""

import csv
import json
import math
from collections import defaultdict

from merlin.agent.priorities import measured_window
from merlin.common.digest import sha256_file, write_pretty_json
from merlin.oot.engines.drivers.counter_trace import observe
from merlin.oot.engines.drivers.service import envelope, host_pressure


def _programs(verdict):
    tiers = dict(verdict.get("metrics_by_tier", {}))
    for name, row in verdict.get("measured", {}).items():
        tiers.setdefault(name, row.get("metrics") or {})
    if not tiers and verdict.get("metrics"):
        tiers[verdict.get("tier") or "grade"] = verdict["metrics"]
    for tier, metrics in tiers.items():
        profiles = metrics.get("profile_by_program", {})
        lost = set(metrics.get("lost_timing", ())) | set(metrics.get("untimed", ()))
        for name in sorted(
            set(profiles)
            | lost
            | set(metrics.get("cycles_by_program", {}))
            | set(metrics.get("baseline_cycles_by_program", {}))
        ):
            profile = profiles.get(name, {})
            row = profile.get("activity") or {}
            if name in lost or profile.get("timing_complete") is not True:
                row = {}
            yield tier, name, profile, row, metrics


def _table(path, rows):
    with path.open("w", newline="") as stream:
        fields = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _calibrate(path, evaluation):
    """Nearest-rank p95 over distinct executables, with one model and no test reuse."""
    targets = [
        (n, p.get("model_sha256"), r.get("elf_sha256"))
        for _, n, p, r, _ in _programs(evaluation)
        if r.get("streams")
    ]
    if not targets or any(not model or not elf for _, model, elf in targets):
        raise ValueError("evaluation needs model and executable identities")
    models = {m for _, m, _ in targets}
    cases = {n for n, _, _ in targets}
    held = {e for _, _, e in targets}
    seen = set()
    rates = defaultdict(list)
    source = json.loads(path.read_text())
    if source.get("passed") is False or source.get("ok") is False:
        raise ValueError("failed calibration grade")
    def protocols(grade):
        return {metrics.get("invocation_protocol") for _, _, _, r, metrics in _programs(grade)
                if r.get("streams")}

    modes = protocols(evaluation)
    if len(modes) != 1 or modes != protocols(source):
        raise ValueError("calibration invocation protocol mismatch")
    for _, name, profile, row, _ in _programs(source):
        if not row.get("streams"):
            continue
        elf = row.get("elf_sha256")
        if not elf or name in cases or elf in held:
            raise ValueError("missing identity or overlap with evaluation")
        if models != {profile.get("model_sha256")}:
            raise ValueError("calibration model mismatch")
        if elf in seen:
            continue
        seen.add(elf)
        for stream, item in row["streams"].items():
            rate = item["per_cycle"]
            if math.isfinite(rate) and rate > 0 and not stream.startswith("host_"):
                rates[stream].append(rate)
    sustained = {
        k: sorted(v)[math.ceil(0.95 * len(v)) - 1]
        for k, v in rates.items()
        if len(v) >= 5
    }
    if "compute" not in sustained:
        raise ValueError("need five independent calibration programs with compute")
    return {
        "source_sha256": sha256_file(path),
        "model_sha256": models.pop(),
        "positive_samples": {k: len(v) for k, v in rates.items()},
        "p95_per_cycle": sustained,
    }


def export(verdict_path, directory, *, calibration=None, traces=()):
    """Retain missing timings. No summation across tests with different windows."""
    verdict = json.loads(verdict_path.read_text())
    observations = []
    windows = {
        (r.get("elf_sha256"), r.get("scope_sha256"))
        for _, _, _, r, _ in _programs(verdict)
        if r
    }
    for path in traces:
        with path.open() as lines:
            header = json.loads(next(lines, "null"))
        if (
            not isinstance(header, dict)
            or (header.get("elf_sha256"), header.get("scope_sha256")) not in windows
        ):
            raise ValueError("no matching ELF and scope in grade")
        observations.append(
            observe(
                path,
                elf_sha256=header["elf_sha256"],
                scope_sha256=header["scope_sha256"],
            )
        )
    reference = _calibrate(calibration, verdict) if calibration else None
    programs, units, pairs, components, streams = [], [], [], [], []
    loops = []
    for tier, name, profile, row, metrics in _programs(verdict):
        key = {"tier": tier, "program": name, "invocation_protocol": metrics.get("invocation_protocol")}
        loops.extend(key | item for item in row.get("host_loops", ()))
        roof = row.get("roofline") or {}
        placement = row.get("placement") or {}
        cpu = row.get("resources", {}).get("cpu.issue", {})
        fitted = {}
        if reference and row.get("streams"):
            fitted = envelope(row, reference["p95_per_cycle"]) or {}
        service = row.get("service") or {}
        window = measured_window(metrics, name) if row else None
        for name_, item in row.get("streams", {}).items():
            demand = service.get("service_cycles", {}).get(name_)
            streams.append(
                key
                | {"stream": name_}
                | item
                | {
                    "service_cycles": demand,
                    "useful_macs_per_cycle_ceiling": row["useful_macs"] / demand if demand else None,
                    "p95_per_cycle": (reference or {})
                    .get("p95_per_cycle", {})
                    .get(name_),
                    "p95_cycles": fitted.get("service_cycles", {}).get(name_),
                }
            )
        programs.append(
            key
            | {
                "service_gap_cycles": window.gap if window else None,
                "crossover_limit": window.next_limit if window else None,
                "crossover_cycles": window.crossover if window else None,
                "single_service_bound_change_cycles": (
                    window.sensitivity if window and window.crossover is not None else None
                ),
                **{
                    f"{prefix}_{k}": data.get(k)
                    for prefix, data in (("service", service), ("p95", fitted))
                    for k in (
                        "limit",
                        "fraction",
                        "memory_to_compute",
                        "macs_per_cycle",
                        "outside_envelope",
                    )
                },
                "application_occurrences": (metrics.get("application_occurrences_by_program") or {}).get(name),
                "model_sha256": profile.get("model_sha256"),
                "elf_sha256": row.get("elf_sha256"),
                "scope_sha256": row.get("scope_sha256"),
                "near_limits": ",".join(service.get("near_limit", [])),
                "p95_unrated": ",".join(fitted.get("unrated", [])) if fitted else None,
                "p95_near_limits": ",".join(fitted.get("near_limit", []))
                if fitted
                else None,
                "cycles": row.get("cycles"),
                "baseline_cycles": metrics.get("baseline_cycles_by_program", {}).get(
                    name
                ),
                "speedup": metrics.get("speedup_by_program", {}).get(name)
                if row
                else None,
                "missing": ",".join(row.get("missing", ["activity"])),
                "unresolved": " | ".join(profile.get("unresolved", ())),
                "host_instructions": row.get("host_instructions"),
                **{f"{group}_{key}": value
                   for group in ("issue", "movement", "output_cost", "static_device")
                   for key, value in (row.get(group) or {}).items() if type(value) in (int, float)},
                "host_issue_fraction": cpu.get("active_fraction"),
                **host_pressure(row, service),
                "host_exceeds_p95": host_pressure(row, fitted).get("host_exceeds_service"),
                "host_generic_sites": row.get("host_generic_sites"),
                "device_site_fraction": placement.get("device_site_fraction"),
                **{
                    f"static_integer_{k}": v
                    for k, v in row.get("static_integer_work", {}).items()
                },
                "dispatches": placement.get("dispatches"),
                "host_sites": placement.get("sites", {}).get("host", 0)
                if placement
                else None,
                "sites": sum(placement["sites"].values()) if placement else None,
                **{
                    k: row.get(k)
                    for k in (
                        "useful_macs",
                        "padded_macs",
                        "unused_mac_slots",
                        "shape_efficiency",
                        "macs_per_cycle",
                    )
                },
                **{
                    k: roof.get(k)
                    for k in (
                        "compute_utilization",
                        "limiting_service",
                        "peak_macs_per_cycle",
                        "roof_macs_per_cycle",
                        "attainment",
                    )
                },
                **{
                    f"{k}_macs_per_byte": v
                    for k, v in row.get("intensity_macs_per_byte", {}).items()
                },
                **{
                    f"{space}_{d}_bytes": v
                    for space, traffic in row.get("traffic_bytes", {}).items()
                    for d, v in traffic.items()
                },
                **{f"dram_{d}_bytes": v for d, v in roof.get("dram_bytes", {}).items()},
                **{
                    f"overlap_{k}": v
                    for k, v in row.get("host_device_overlap_bounds", {}).items()
                },
            }
        )
        for group in ("actors", "resources", "groups"):
            for unit, values in row.get(group, {}).items():
                units.append(
                    key
                    | {"kind": group, "unit": unit, "cycles": row["cycles"]}
                    | values
                )
            for pair in row.get(group + "_overlap", ()):
                pairs.append(key | {"kind": group} | pair)
        for group, source in (
            ("instruction_classes", profile),
            ("target_commands", profile),
            ("wait_cycles", row),
        ):
            for counter, value in source.get(group, {}).items():
                components.append(
                    key | {"kind": group, "counter": counter, "value": value}
                )
    directory.mkdir(parents=True, exist_ok=True)
    summary = {
        "verdict_sha256": sha256_file(verdict_path),
        "roofs": sum(r["attainment"] is not None for r in programs),
        "profiled": sum(r["cycles"] is not None for r in programs),
    }
    for stem, rows in (
        ("programs", programs),
        ("units", units),
        ("streams", streams),
        ("overlaps", pairs),
        ("counters", components),
        ("host_loops", loops),
    ):
        _table(directory / (stem + ".csv"), rows)
        summary[stem] = len(rows)
    if observations:
        summary["independent_traces"] = observations
    if reference:
        summary["calibration"] = reference
    write_pretty_json(directory / "summary.json", summary)
    return summary
