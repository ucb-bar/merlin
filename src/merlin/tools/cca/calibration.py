"""Predict the log speedup of a checked rewrite from command costs alone.

A qualification is local to one transformation, design and measurement domain.
A neighbor is a distinct workload, never another invocation of the same shape.
"""
import json
from math import dist, exp, isfinite, log
from pathlib import Path
from statistics import fmean, median

from merlin.common.digest import canonical_sha256


def features(before, after):
    """Ratios describe issue pressure, reuse, traffic and placement without workload identifiers."""
    def row(s):
        c = s["costs"]
        issues, loads = max(c["dynamic_issues"], 1), max(s["loads"], 1)
        band = s.get("weight_staging", {})
        first = s.get("first_compute") or {}
        return [
            c["static_issue_sites"] / issues, c["configuration_issues"] / issues, c["waits"] / issues,
            s["loads"] / issues, s["bytes"] / loads, first.get("loads", 0) / loads,
            c["operand_rows"] / issues, c["accumulator_rows"] / issues,
            s["resident"] / max(s["fresh"] + s["resident"], 1),
            band.get("same_band_preloads", 0) / max(s["fresh"], 1),
            band.get("partial_transfers", 0) / max(band.get("requests", 0), 1),
        ]
    a, b = row(before), row(after)
    return a + [y - x for x, y in zip(a, b)]


def revision(transformation):
    from merlin import library

    return canonical_sha256(library.entry_sources(library.catalog()[transformation]))


def shape_id(routine):
    return canonical_sha256([list(t.shape) for t in routine.args])


def sample(old, new, design, binding, *, transformation=None):
    from merlin.compiler.target.common.loops.scf_commands import read_schedules
    from merlin.compiler.target.systolic.dense.products import resolve
    from merlin.compiler.target.systolic.dense.weight_staging import geometry
    from . import advice, counted, profitability

    layout = geometry(design)
    stats, shapes = [], []
    for text in (old, new):
        routine, = read_schedules(text).values()
        if routine.window or routine.offset is not None:
            raise ValueError("static calibration requires a single counted product")
        shapes.append(shape_id(routine))
        view = advice._summary(counted._project(routine, resolve(design), 100_000,
                                               bank_rows=layout[1] if layout else None))
        view["costs"] = profitability.issue_costs(routine, design, binding) | view["rows_touched"]
        stats.append(view)
    if shapes[0] != shapes[1]:
        raise ValueError("rewrite changed the tensor shapes")
    sample = {"shape": shapes[0], "features": features(*stats)}
    if transformation:
        from merlin import library

        entry = library.catalog()[transformation]
        rule = entry.get("cca", {}).get("probe")
        if rule:
            menu = library.transformations(design)["catalog"]["applicable"]
            proposal = advice.checked_effect(rule, *stats)
            proposal["eligible"] = any(row["id"] == transformation for row in menu)
            sample.update(advice.screen_proposal(stats[0], proposal))
    return sample


def _predict(training, point):
    """Coordinate ranges come exclusively from the training population."""
    columns = list(zip(*(r["features"] for r in training), strict=True))
    bounds = [(min(v), max(v)) for v in columns]

    def normalize(row):
        return [(v - lo) / (hi - lo) if hi > lo else v - lo
                for v, (lo, hi) in zip(row, bounds, strict=True)]

    query = normalize(point)
    near = sorted(training, key=lambda r: dist(query, normalize(r["features"])))[:5]
    estimate = median(r["gain"] for r in near)
    outside = any(not lo <= v <= hi for v, (lo, hi) in zip(point, bounds, strict=True))
    return estimate, outside


def qualify(training, validation):
    """Withhold the entire model if a disjoint validation panel fails to beat no change."""
    if len(training) < 5 or len(validation) < 5:
        raise ValueError("need at least five distinct changed workloads per split")
    rows = training + validation
    if any(len(r["features"]) != 22 or not all(map(isfinite, [r["gain"], *r["features"]])) for r in rows):
        raise ValueError("expected finite cost features and gains")
    if len({r["shape"] for r in rows}) != len(rows):
        raise ValueError("repeated workload within or across splits")
    if any(r["domain"] != rows[0]["domain"] for r in rows):
        raise ValueError("cannot pool timing domains or transformations")
    tests = []
    for r in validation:
        estimate, outside = _predict(training, r["features"])
        tests.append(dict(shape=r["shape"], estimate=estimate, observed=r["gain"], outside=outside))
    error = fmean(abs(t["estimate"] - t["observed"]) for t in tests)
    neutral = fmean(abs(t["observed"]) for t in tests)
    # A training-only margin avoids choosing a cutoff on the validation labels.
    margin = max(abs(_predict(training[:i] + training[i + 1:], r["features"])[0] - r["gain"])
                 for i, r in enumerate(training))
    trials = [t for t in tests if not t["outside"] and t["estimate"] > margin]
    losses = sum(t["observed"] <= 0 for t in trials)
    eligible = error < neutral and len(trials) >= 3 and losses == 0
    record = dict(schema="merlin.cca_static_model.v1", domain=rows[0]["domain"], training=training,
                  validation=tests, error=error, neutral_error=neutral, margin=margin,
                  trials=len(trials), non_wins=losses, qualified=eligible)
    return record | {"citation": canonical_sha256(record)}


def observations(panel, *, rtl=False):
    """Use the whole published population. Identical IR supplies no training signal."""
    if panel["schema"] != "merlin.cca_panel.v1" or panel["citation"] != canonical_sha256(
            {k: v for k, v in panel.items() if k != "citation"}):
        raise ValueError("changed screening panel")
    if "target" not in panel or "revision" not in panel:
        raise ValueError("static calibration needs a panel generated with --facts")
    for case in panel["cases"].values():
        a, b = case["before"], case["after"]
        if a["commands_sha256"] == b["commands_sha256"]:
            continue
        if rtl and any("rtl" not in arm for arm in (a, b)):
            raise ValueError("missing paired RTL receipts")
        scope = a["domain"]
        domain = {k: scope[k] for k in ("invocation_protocol", "scope_sha256", "device_sha256")}
        domain.update(transformation=panel["transformation"], target=panel["target"], revision=panel["revision"],
                      fidelity="rtl" if rtl else "modeled",
                      engine=a["rtl"]["emulator"] if rtl else scope["engine"])
        def cycles(arm):
            return arm["rtl"]["call_cycles"] if rtl else arm["modeled_cycles"]
        yield dict(case["static"], domain=domain, gain=log(cycles(a) / cycles(b)), panel=panel["citation"])


def forecast(model, target, transformation, before, after, *, shape):
    if (model.get("schema") != "merlin.cca_static_model.v1" or model["citation"] != canonical_sha256(
            {k: v for k, v in model.items() if k != "citation"})):
        raise ValueError("changed calibration")
    if model["domain"]["target"] != target or model["domain"]["transformation"] != transformation:
        return {"decision": "abstain", "reason": "different target or transformation"}
    if model["domain"].get("revision") != revision(transformation):
        return {"decision": "abstain", "reason": "different transformation or checker source"}
    if shape in {row["shape"] for row in model["training"] + model["validation"]}:
        return {"decision": "abstain", "reason": "previously seen shape"}
    if not model["qualified"]:
        return {"decision": "abstain", "reason": "failed held-out validation", "model": model["citation"]}
    estimate, outside = _predict(model["training"], features(before, after))
    decision = "trial" if not outside and estimate > model["margin"] else "abstain"
    return dict(decision=decision, estimated_speedup=exp(estimate), outside=outside,
                model=model["citation"], domain=model["domain"], timing="unmeasured")


def run(args):
    def collect(paths):
        return [row for p in paths for row in observations(json.loads(p.read_bytes()), rtl=args.rtl)]
    model = qualify(collect(args.train), collect(args.validate))
    with Path(args.out).open("x") as f:
        json.dump(model, f, indent=2)
        f.write("\n")
    print(args.out, "qualified" if model["qualified"] else "abstain")
    return 0
