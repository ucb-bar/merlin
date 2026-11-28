"""Differences between two lifted implementations: roles, commands, operand fields and loops.

Counts are exact totals over every execution. Field values are compared per role and field name,
so two implementations that issue differently named commands for the same role still line up.
"""

from __future__ import annotations

from collections import defaultdict

from merlin.tools.cca.roles import ROLES, summarize


def _field_values(lifted: dict) -> dict[tuple[str, str], set]:
    """``(role, field) -> values`` over all sites; ``None`` stands for values not enumerated."""
    out: dict[tuple[str, str], set | None] = defaultdict(set)
    for site in lifted["sites"]:
        for field in site["fields"]:
            key = (site["role"] or "unbound", field["name"])
            if out[key] is None or "values" not in field:
                out[key] = None
            else:
                out[key] |= set(field["values"])
    return out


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
    return {"commands": lifted["status"]["commands"], "scalar instructions": lifted["status"]["steps"],
            "scalar instructions per command": round(lifted["status"]["steps"] / max(1, lifted["status"]["commands"]), 1),
            "roles": roles, "names": summary["by_name"], "ratios": ratios, "loops": _loop_shape(lifted),
            "fields": _field_values(lifted)}


def _label(lifted: dict) -> str:
    return f"{lifted['program']['path']}:{lifted['program']['entry']}"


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
    for role, name in sorted(set(pa["fields"]) | set(pb["fields"])):
        va, vb = pa["fields"].get((role, name), set()), pb["fields"].get((role, name), set())
        show = lambda v: "more than 16 values" if v is None else sorted(v)  # noqa: E731
        axis("fields", f"{role}.{name}", show(va), show(vb))
    return {"a": _label(a), "b": _label(b), "design": a["target"]["design"],
            "same_design": a["target"]["design"] == b["target"]["design"], "differences": diffs, "agreements": same}
