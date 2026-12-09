"""Differences between two lifted implementations: roles, commands, operand fields and loops.

Counts are exact totals over every execution. Field values are compared per role and field name,
so two implementations that issue differently named commands for the same role still line up.
"""

from __future__ import annotations

from collections import defaultdict

from merlin.tools.cca.roles import ROLES, summarize


def _field_values(lifted: dict) -> tuple[dict[tuple[str, str], set | None], dict[tuple[str, str], str]]:
    """Observed values and coverage gaps, keyed by role and field."""
    out: dict[tuple[str, str], set | None] = defaultdict(set)
    gaps = {}
    for site in lifted["sites"]:
        for field in site["fields"]:
            key = (site["role"] or "unbound", field["name"])
            if field.get("unknown"):
                gaps[key] = "one or more executions have an unknown value"
            if out[key] is None or "values" not in field:
                gaps.setdefault(key, "distinct values exceed the enumeration limit")
                out[key] = None
            else:
                out[key] |= set(field["values"])
    return out, gaps


def _loop_shape(lifted: dict) -> dict:
    loops = {lp["id"]: lp for lp in lifted["loops"]}
    issuing = [lp for lp in lifted["loops"] if lp["commands"]]

    def depth(lp):
        d = 1
        while lp["parent"] is not None:
            lp, d = loops[lp["parent"]], d + 1
        return d

    innermost = [lp for lp in issuing if not any(o["parent"] == lp["id"] and o["commands"] for o in issuing)]
    return {"loops issuing commands": len(issuing), "deepest command loop nest": max(map(depth, issuing), default=0),
            "innermost iterations": sum(lp["iterations"] for lp in innermost),
            "commands per innermost iteration": round(sum(lp["commands"] for lp in innermost)
                                                      / max(1, sum(lp["iterations"] for lp in innermost)), 3)}


def profile(lifted: dict) -> dict:
    summary = summarize(lifted["sites"])
    roles = summary["by_role"]
    compute = roles.get("compute", 0)
    ratios = {f"{r} per compute": round(roles.get(r, 0) / compute, 3) for r in ROLES if r != "compute" and compute}
    fields, gaps = _field_values(lifted)
    return {"commands": lifted["status"]["commands"], "scalar instructions": lifted["status"]["steps"],
            "scalar instructions per command": round(lifted["status"]["steps"] / max(1, lifted["status"]["commands"]), 1),
            "roles": roles, "names": summary["by_name"], "ratios": ratios, "loops": _loop_shape(lifted),
            "fields": fields, "field_gaps": gaps}


def _label(lifted: dict) -> str:
    return f"{lifted['program']['path']}:{lifted['program']['entry']}"


def _complete(lift: dict) -> bool:
    reason = lift["status"]["reason"]
    if reason.startswith(("returned from the entry", "the program called ")):
        return True
    return lift["program"].get("kind") == "words" and reason in {"ecall", "ebreak", "ran past the last instruction"}


def compare(a: dict, b: dict) -> dict:
    """Every axis on which the two lifted kernels differ, and the ones on which they agree."""
    pa, pb = profile(a), profile(b)
    diffs, same = [], []

    def axis(kind: str, key: str, va, vb):
        (same if va == vb else diffs).append({"axis": kind, "key": key, "a": va, "b": vb})

    for key in ("commands", "scalar instructions", "scalar instructions per command"):
        axis("totals", key, pa[key], pb[key])
    for group in ("roles", "names", "ratios", "loops"):
        for key in sorted(set(pa[group]) | set(pb[group])):
            axis(group, key, pa[group].get(key, 0), pb[group].get(key, 0))
    unknown = []
    for role, name in sorted(set(pa["fields"]) | set(pb["fields"])):
        key = (role, name)
        gaps = {
            side: profile["field_gaps"].get(key, "field not observed" if key not in profile["fields"] else None)
            for side, profile in (("a", pa), ("b", pb))
        }
        if any(gaps.values()):
            unknown.append({"axis": "fields", "key": f"{role}.{name}", **gaps})
            continue
        axis("fields", f"{role}.{name}", sorted(pa["fields"][key]), sorted(pb["fields"][key]))
    stops = {side: lift["status"]["reason"] for side, lift in (("a", a), ("b", b))}
    complete = _complete(a) and _complete(b)
    coverage = {"complete": complete, "stop": stops, "compared_axes": len(diffs) + len(same), "unknown_axes": unknown}
    return {"a": _label(a), "b": _label(b), "design": a["target"]["design"],
            "same_design": a["target"]["design"] == b["target"]["design"], "differences": diffs,
            "agreements": same, "coverage": coverage}
