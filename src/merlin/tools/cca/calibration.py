"""Predict the log speedup of a checked rewrite from command costs alone.

A qualification is local to one transformation, design and measurement domain.
A neighbor is a distinct workload, never another invocation of the same shape.
"""
import json
from argparse import Namespace
from collections.abc import Iterator
from math import dist, exp, isfinite, log
from pathlib import Path
from statistics import fmean, median

from merlin.common.digest import canonical_sha256
from merlin.compiler.schedule.commands.ir import CommandSchedule
from merlin.contracts import Design
from merlin.contracts.isa.command_binding import Target
from merlin.contracts.views import Record

from .outcomes import DEFAULT_PARITY_BPS, Cycles, check_band

SCHEMA = "merlin.cca_static_model.v2"


def features(before: Record, after: Record) -> list[float]:
    """Ratios describe issue pressure, reuse, traffic and placement without workload identifiers."""
    def row(s: Record) -> list[float]:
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


def revision(transformation: str) -> str:
    from merlin import library

    return canonical_sha256(library.entry_sources(library.catalog()[transformation]))


def shape_id(routine: CommandSchedule) -> str:
    return canonical_sha256([list(t.shape) for t in routine.args])


def sample(old: str, new: str, design: Design, binding: Target, *, transformation: str | None = None) -> Record:
    from merlin.compiler.target.common.loops.scf_commands import read_schedules
    from .read_traffic import cost_change
    from merlin.compiler.target.systolic.dense.weight_staging import geometry
    from . import advice, counted, profitability

    layout = geometry(design)
    stats, shapes = [], []
    for text in (old, new):
        routine, = read_schedules(text).values()
        if routine.window or routine.offset is not None:
            raise ValueError("static calibration requires a single counted product")
        shapes.append(shape_id(routine))
        view = advice._summary(counted._project(routine, design, 100_000,
                                               bank_rows=layout[1] if layout else None))
        view["costs"] = profitability.issue_costs(routine, design, binding) | view["rows_touched"]
        stats.append(view)
    if shapes[0] != shapes[1]:
        raise ValueError("rewrite changed the tensor shapes")
    sample = {"shape": shapes[0], "features": features(*stats)}
    sample.update(cost_change(*stats))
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


def _predict(training: list[Record], point: list[float]) -> tuple[float, bool]:
    """Coordinate ranges come exclusively from the training population."""
    columns = list(zip(*(r["features"] for r in training), strict=True))
    bounds = [(min(v), max(v)) for v in columns]

    def normalize(row: list[float]) -> list[float]:
        return [(v - lo) / (hi - lo) if hi > lo else v - lo
                for v, (lo, hi) in zip(row, bounds, strict=True)]

    query = normalize(point)
    # A tie at the fifth neighbor must not let file order select labels.
    neighbors = sorted((dist(query, normalize(r["features"])), r["gain"]) for r in training)
    radius = neighbors[min(5, len(neighbors)) - 1][0]
    estimate = median(gain for distance, gain in neighbors if distance <= radius)
    outside = any(not lo <= v <= hi for v, (lo, hi) in zip(point, bounds, strict=True))
    return estimate, outside


def qualify(training: list[Record], validation: list[Record], *, band_bps: int = DEFAULT_PARITY_BPS) -> Record:
    """Withhold the entire model if a disjoint validation panel fails to beat no change."""
    check_band(band_bps)
    if len(training) < 5 or len(validation) < 5:
        raise ValueError("need at least five distinct changed workloads per split")
    rows = training + validation
    if any(len(r["features"]) != 22 or any(type(n) not in (int, float) or not isfinite(n)
                                           for n in (r["gain"], *r["features"])) for r in rows):
        raise ValueError("expected finite cost features and gains")
    if len({r["shape"] for r in rows}) != len(rows):
        raise ValueError("repeated workload within or across splits")
    if any(r["domain"] != rows[0]["domain"] for r in rows):
        raise ValueError("cannot pool timing domains or transformations")
    tests = []
    for r in validation:
        estimate, outside = _predict(training, r["features"])
        tests.append(dict(shape=r["shape"], estimate=estimate, observed=r["gain"], outside=outside,
                          features=r["features"], panel=r["panel"]))
    error = fmean(abs(t["estimate"] - t["observed"]) for t in tests)
    neutral = fmean(abs(t["observed"]) for t in tests)
    baseline = median(r["gain"] for r in training)
    median_error = fmean(abs(t["observed"] - baseline) for t in tests)
    # A training-only margin avoids choosing a cutoff on the validation labels.
    margin = max(abs(_predict(training[:i] + training[i + 1:], r["features"])[0] - r["gain"])
                 for i, r in enumerate(training))
    floor = log((10_000 + band_bps) / 10_000)
    threshold = margin + floor
    trials = [t for t in tests if not t["outside"] and t["estimate"] > threshold]
    losses = sum(t["observed"] <= floor for t in trials)
    eligible = error < neutral and len(trials) >= 3 and losses == 0
    record = dict(schema=SCHEMA, domain=rows[0]["domain"], training=training,
                  band_bps=band_bps, trial_threshold=threshold, training_median=baseline,
                  median_error=median_error, outside=sum(t["outside"] for t in tests),
                  validation=tests, error=error, neutral_error=neutral, margin=margin,
                  trials=len(trials), non_wins=losses, qualified=eligible)
    return record | {"citation": canonical_sha256(record)}


def observations(panel: Record, *, rtl: bool = False) -> Iterator[Record]:
    """Use the whole published population. Identical IR supplies no training signal."""
    if panel["schema"] != "merlin.cca_panel.v1" or panel["citation"] != canonical_sha256(
            {k: v for k, v in panel.items() if k != "citation"}):
        raise ValueError("changed screening panel")
    if "target" not in panel or "revision" not in panel:
        raise ValueError("static calibration needs a panel generated with --facts")
    if panel.get("design_sha256", panel["target"]["spec_sha256"]) != panel["target"]["spec_sha256"]:
        raise ValueError("different design from the panel target")
    for case in panel["cases"].values():
        a, b = case["before"], case["after"]
        scope = a["domain"]
        if scope != b["domain"]:
            raise ValueError("different inputs or timing domains in a measured pair")
        if rtl:
            if any("rtl" not in arm for arm in (a, b)):
                raise ValueError("missing paired RTL receipts")
            engine = a["rtl"]["emulator"]
            if not engine or engine != b["rtl"]["emulator"]:
                raise ValueError("different RTL builds in a measured pair")
            cycles = Cycles(a["rtl"]["call_cycles"], b["rtl"]["call_cycles"])
        else:
            engine = scope["engine"]
            cycles = Cycles(a["modeled_cycles"], b["modeled_cycles"])
        if a["commands_sha256"] == b["commands_sha256"]:
            continue
        domain = {k: scope[k] for k in ("invocation_protocol", "scope_sha256", "device_sha256")}
        for key in ("domain_sha256", "model_sha256", "memory_initial_state", "engine_qualification"):
            if key in scope:
                domain[key] = scope[key]
        domain.update(transformation=panel["transformation"], target=panel["target"], revision=panel["revision"],
                      fidelity="rtl" if rtl else "modeled", engine=engine)
        yield dict(case["static"], domain=domain, gain=log(cycles.speedup), panel=panel["citation"])


def forecast(model: Record, target: Record, transformation: str, before: Record, after: Record, *, shape: str) -> Record:
    if model.get("citation") != canonical_sha256({k: v for k, v in model.items() if k != "citation"}):
        raise ValueError("changed calibration")
    if model.get("schema") != SCHEMA:
        return {"decision": "abstain", "reason": "recalibrate with an explicit parity band"}
    # The digest checks transport. Replay the gate to catch a relabeled verdict.
    validation = [dict(shape=r["shape"], features=r["features"], gain=r["observed"],
                       domain=model["domain"], panel=r["panel"]) for r in model["validation"]]
    checked = qualify(model["training"], validation, band_bps=model["band_bps"])
    if model["citation"] != checked["citation"]:
        raise ValueError("changed calibration verdict")
    if model["domain"]["target"] != target or model["domain"]["transformation"] != transformation:
        return {"decision": "abstain", "reason": "different target or transformation"}
    if model["domain"].get("revision") != revision(transformation):
        return {"decision": "abstain", "reason": "different transformation or checker source"}
    if shape in {row["shape"] for row in model["training"] + model["validation"]}:
        return {"decision": "abstain", "reason": "previously seen shape"}
    if not model["qualified"]:
        return {"decision": "abstain", "reason": "failed held-out validation", "model": model["citation"]}
    estimate, outside = _predict(model["training"], features(before, after))
    decision = "trial" if not outside and estimate > model["trial_threshold"] else "abstain"
    return dict(decision=decision, estimated_speedup=exp(estimate), outside=outside,
                model=model["citation"], domain=model["domain"], timing="unmeasured",
                band_bps=model["band_bps"], trial_threshold=model["trial_threshold"])


def run(args: Namespace) -> int:
    def collect(paths: list[Path]) -> list[Record]:
        return [row for p in paths for row in observations(json.loads(p.read_bytes()), rtl=args.rtl)]
    model = qualify(collect(args.train), collect(args.validate),
                    band_bps=getattr(args, "parity_bps", DEFAULT_PARITY_BPS))
    with Path(args.out).open("x") as f:
        json.dump(model, f, indent=2)
        f.write("\n")
    print(args.out, "qualified" if model["qualified"] else "abstain")
    return 0
