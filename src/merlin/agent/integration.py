"""Use public measurements to order integration work. Only a combined grade can win."""

from __future__ import annotations

from statistics import median

from merlin.common.digest import canonical_sha256
from merlin.oot.grading.measurement import genuine_cycles


def panels(grade, names):
    """Keep enough for paired differences without retaining multi-MB command traces."""
    result = {}
    for name in names:
        measured = grade.measured.get(name) or {}
        metrics = measured.get("metrics") or {}
        cases = metrics.get("cycles_by_program") or {}
        identity = [metrics.get(key) for key in ("workload_sha256", "engine_build", "invocation_protocol")]
        checks = measured.get("checks") or ()
        if (not measured.get("passed") or measured.get("error") or not cases or not all(identity)
                or any(not genuine_cycles(c) for c in cases.values())
                or any(metrics.get(k) for k in ("lost_timing", "untimed", "incorrect", "timed_out", "missing_timing"))
                or (checks and (len(checks) != len(cases) or {c["name"] for c in checks} != cases.keys()))
                or any(not c["passed"] for c in checks)):
            continue
        counts = metrics.get("application_occurrences_by_program") or {}
        result[name] = {
            "domain": canonical_sha256(identity),
            "cycles": cases,
            "counts": {k: v for k, v in counts.items() if k in cases and type(v) is int and v > 0},
        }
    return result


def paired(old, new):
    return old and new and old["domain"] == new["domain"] and old["cycles"].keys() == new["cycles"].keys()


def delta(before, after):
    """Count every public probe at least once. Trust frequencies only on the accepted tree."""
    if not after or not all(paired(before.get(k), v) for k, v in after.items()):
        return None
    return sum((cycles - new["cycles"][case]) * before[name]["counts"].get(case, 1)
               for name, new in after.items() for case, cycles in before[name]["cycles"].items())


def repair_evidence(before, after):
    """Preserve a complete, net-positive alternative with localized slowdowns."""
    if not before or before.keys() != after.keys():
        return None
    saved = delta(before, after)
    if saved is None or saved <= 0:
        return None
    regressions = [
        {"tier": name, "case": case, "before": old, "after": after[name]["cycles"][case]}
        for name, panel in before.items() for case, old in panel["cycles"].items()
        if after[name]["cycles"][case] > old / 0.99
    ]
    if not regressions:
        return None
    return {"weighted_cycles_saved": saved, "regressions": regressions}


def dominates(new, old):
    """Only suppress an ancestor if every matched case is at least as fast."""
    if new["arm"] != old["arm"] or new["round"] <= old["round"]:
        return False
    a, b = new.get("panels", {}), old.get("panels", {})
    scores = old["focused_scores"]
    if not b or a.keys() != b.keys() or b.keys() != scores.keys():
        return False
    if any(new["focused_scores"].get(k, 0) < v for k, v in scores.items()):
        return False
    if not all(paired(b[name], row) for name, row in a.items()):
        return False
    diffs = [value - a[name]["cycles"][case] for name, row in b.items() for case, value in row["cycles"].items()]
    return min(diffs) >= 0 and max(diffs) > 0


def rank(queued, *, before, peak, history, seed_seconds, now, coverage, min_gain):
    """Prioritize new coverage, then measured gain per grader second.

    One estimated grade of waiting increases a bid's weight by one. Unknown
    timings keep a discovery lane. Stale trials pay their observed retry cost.
    """
    costs = {}
    all_costs = []
    for row in history:
        for attempt in row.get("attempts", ()):
            seconds = attempt["seconds"]
            if genuine_cycles(seconds):
                all_costs.append(seconds)
                costs.setdefault(row["arm"], []).append(seconds)
    typical = median(all_costs) if all_costs else (seed_seconds or 1)
    for row in queued:
        names = row["focused_scores"]
        missing = sorted(k for k in names if k not in peak and k not in coverage)
        observed = row.get("panels", {})
        gain = delta(before, observed) if observed.keys() == names.keys() else None
        cost = median(costs.get(row["arm"], [typical]))
        relative = max((v / peak[k] - 1 for k, v in names.items() if peak.get(k, 0) > 0), default=0.)
        wait = max(0, now - row.get("ready_at", now))
        value = max(0, gain if gain is not None else relative)
        bid = value / cost * (1 + wait / typical) / (1 + row.get("rebases", 0))
        row["priority"] = {"coverage": missing, "cycles_saved": gain, "service_s": cost,
                           "relative_gain": relative, "bid": bid}
        if missing:
            category = 0
        elif row["arm"] == "reconcile":
            category = 1
        elif relative >= min_gain and gain is not None and gain > 0:
            category = 2
        elif relative >= min_gain or gain is None:
            category = 3
        else:
            category = 4
        row["priority"]["category"] = category
    return sorted(queued, key=lambda p: (p["priority"]["category"], -p["priority"]["bid"],
                                         p.get("ready_at", 0)))


def repair_brief(evidence):
    worst = sorted(evidence["regressions"], key=lambda r: r["before"] - r["after"])[:4]
    changes = ", ".join(f"{r['tier']}/{r['case']} {r['before']} → {r['after']}" for r in worst)
    return (f"Experimental only. The public panel saved {evidence['weighted_cycles_saved']:,} weighted cycles. "
            f"Recheck these regressions in cycles ({changes}). Preserve the gain with a general fallback.")
