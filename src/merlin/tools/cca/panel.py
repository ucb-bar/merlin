"""Compare two evaluator-owned public grades for an exact library rewrite."""

import json
from pathlib import Path
from statistics import geometric_mean

from merlin import library
from merlin.common.digest import (
    canonical_json,
    canonical_sha256,
    sha256_bytes,
    sha256_text,
)
from merlin.contracts import load_design
from merlin.contracts.views import Record
from merlin.tools.cca import advice, compiler, feedback, profitability
from merlin.tools.cca.outcomes import Cycles, assess


def _arm(grade, program, design):
    return verified_arm(grade, program, design.sha256)


def verified_arm(grade: Record, program: Record, design_sha256: str) -> tuple[str, Record]:
    """Verify one execution under its recorded design. Rewrite identity is a separate check."""
    case = program["name"]
    metrics = grade["metrics"]
    folder = Path(metrics["profile_by_program"][case]["report"]).parent
    proof = advice._executed(folder, grade, case)
    stamp = feedback._timing(folder, metrics, program, grade["panel_sha256"], proof["elf_sha256"])
    build = folder / "compile"
    record = json.loads(compiler._read(build, "command-schedules.json"))
    text = compiler._read(build, record["commands"])
    if (record["design_sha256"] != design_sha256 or proof.get("exact_match") is not True
            or record["commands_sha256"] != proof["commands_sha256"] or sha256_text(text) != proof["commands_sha256"]):
        raise ValueError("mismatched command receipts or design")
    stamp["domain"].update(invocation_protocol=metrics["invocation_protocol"],
                           host=sha256_text(compiler._read(build, "host.graph.mlir")))
    return text, dict(stamp, elf_sha256=proof["elf_sha256"], commands_sha256=proof["commands_sha256"])


def _score(cases, *, screen, rtl):
    """Include every fallback at unit speedup, even when a profitable change was missed."""
    ratios = []
    chosen = []
    for case in cases:
        def cycles(arm):
            return arm["rtl"]["call_cycles"] if rtl else arm["modeled_cycles"]

        ratios.append(cycles(case["before"]) / cycles(case["after"]))
        chosen.append(case["static"][screen]["decision"] == "trial")
    trials = [r for r, selected in zip(ratios, chosen) if selected]
    return {"trials": len(trials), "wins": sum(r > 1 for r in trials), "losses": sum(r < 1 for r in trials),
            "missed_wins": sum(r > 1 for r in ratios) - sum(r > 1 for r in trials),
            "unfiltered": geometric_mean(ratios),
            "selected": geometric_mean(r if selected else 1 for r, selected in zip(ratios, chosen, strict=True))}


def assessment(cases, *, rtl):
    """Report static choices on all paired observations, including the cost of missed gains."""
    def timing(row):
        def cycles(arm):
            return arm["rtl"]["call_cycles"] if rtl else arm["modeled_cycles"]

        return Cycles(cycles(row["before"]), cycles(row["after"]))

    times = {key: timing(row) for key, row in cases.items()}
    result = {}
    for name in advice.SCREENS:
        if all(name in row.get("static", {}) for row in cases.values()):
            choices = {key: row["static"][name]["decision"] == "trial" for key, row in cases.items()}
            result[name] = assess(times, choices)
    if rtl:
        # The cost model is a separate selection policy. Score it only on independent timing.
        result["modeled_improvement"] = assess(times, {k: row["trial"] for k, row in cases.items()})
    return result


def compare(before, after, target, transformation, *, rtl=None, facts=None, forecast=None, forecast_sha256=None):
    """Score only an identical case population, including regressions and unchanged schedules."""
    if (forecast is None) != (forecast_sha256 is None) or (forecast is not None and not facts):
        raise ValueError("forecast verification requires the forecast, its independent digest and hardware facts")
    design = load_design(Path(target))
    entry = library.catalog()[transformation]
    if entry.get("interface") != "mlir" or entry.get("level") != "commands":
        raise ValueError("expected a command MLIR transformation")
    raw = [Path(p).read_bytes() for p in (before, after)]
    left, right = map(json.loads, raw)
    programs = left["programs"]
    names = {p["name"] for p in programs}
    if (not programs or len(names) != len(programs)
            or any(canonical_json(left.get(k)) != canonical_json(right.get(k))
                   for k in ("programs", "panel_sha256", "seed"))
            or any(set(g["metrics"]["profile_by_program"]) != names for g in (left, right))
            or rtl is not None and set(rtl) != names):
        raise ValueError("expected complete matching panels")
    if facts:
        from . import calibration
        from .lifting import load_target

        binding = load_target(Path(target), Path(facts), shared_only=True)
        if not binding.effect_identity or not binding.spec or binding.spec["sha256"] != design.sha256:
            raise ValueError("static screening requires a matching hardware binding")
    cases = {}
    emulator = None
    for program in programs:
        case = program["name"]
        old, a = _arm(left, program, design)
        new, b = _arm(right, program, design)
        if canonical_json(a["domain"]) != canonical_json(b["domain"]):
            raise ValueError(f"{case} changed inputs, host or measurement domain")
        if library.resolve(entry["call"])(old, design) != new:
            raise ValueError(f"{case} did not execute the exact proposed rewrite")
        library.judge(transformation, old, new, design)
        modeled = b["modeled_cycles"] - a["modeled_cycles"]
        delta = None
        if rtl is not None:
            for key, arm in (("before", a), ("after", b)):
                arm["rtl"] = feedback._rtl(Path(rtl[case][key]), arm)
            emulator = emulator or a["rtl"]["emulator"]
            if any(arm["rtl"]["emulator"] != emulator for arm in (a, b)):
                raise ValueError(f"{case} used a different RTL build from the panel")
            delta = b["rtl"]["call_cycles"] - a["rtl"]["call_cycles"]
        cases[case] = {"before": a, "after": b, "modeled_delta": modeled, "rtl_delta": delta,
                       "trial": old != new and modeled < 0,
                       "decision": profitability.timing_verdict(modeled, delta) if old != new else "unchanged"}
        if facts:
            cases[case]["static"] = calibration.sample(old, new, design, binding, transformation=transformation)
    result = {"schema": "merlin.cca_panel.v1", "transformation": transformation, "design_sha256": design.sha256,
              "grades": list(map(sha256_bytes, raw)), "cases": cases, "trials": sum(c["trial"] for c in cases.values())}
    if facts:
        for screen in advice.SCREENS:
            if all(screen in case["static"] for case in cases.values()):
                result[screen] = {"modeled": _score(cases.values(), screen=screen, rtl=False)}
                if rtl is not None:
                    result[screen]["rtl"] = _score(cases.values(), screen=screen, rtl=True)
        result["revision"] = calibration.revision(transformation)
        result["target"] = dict(spec_sha256=design.sha256, **binding.effect_identity)
    if rtl is not None:
        result["rtl_regressions_selected"] = sum(c["trial"] and c["rtl_delta"] > 0 for c in cases.values())
        result["rtl_wins_missed"] = sum(not c["trial"] and c["rtl_delta"] < 0 for c in cases.values())
        for key in ("all", "screened"):
            result[key + "_rtl_geomean"] = geometric_mean(
                c["before"]["rtl"]["call_cycles"] / c["after"]["rtl"]["call_cycles"]
                if key == "all" or c["trial"] else 1.0 for c in cases.values())
    result["panel_sha256"] = left.get("panel_sha256")
    if forecast is not None:
        from .forecast import reconcile

        reconcile(Path(forecast), forecast_sha256, result)
        result["forecast_sha256"] = forecast_sha256
    result["assessment"] = {"modeled": assessment(cases, rtl=False)}
    if rtl is not None:
        result["assessment"]["rtl"] = assessment(cases, rtl=True)
    return result | {"citation": canonical_sha256(result)}


def run(args):
    rtl = json.loads(args.rtl_index.read_bytes()) if args.rtl_index else None
    result = compare(args.before, args.after, args.target, args.transformation, rtl=rtl, facts=args.facts,
                     forecast=args.forecast, forecast_sha256=args.forecast_sha256)
    with args.out.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(args.out, result["citation"])
    return 0
