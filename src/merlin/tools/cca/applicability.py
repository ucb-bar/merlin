"""Match differences between two lifted implementations to capabilities the hardware has.

A capability is a command the design's RTL decodes, bound to a role. For every role on which the
two implementations differ, the commands of that role are split into those each implementation
uses and those neither uses. A command used by the implementation that issues fewer commands of
that role, and not by the other, is a candidate for the other to adopt. For every operand field
that both implementations set to different values, the RTL slices reading from the field's low bit
are listed, widest first, with the names their source lines give them. Matching is only meaningful
between two implementations of one computation.
Each capability cites the source line that defines it and the modules that decode it.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from merlin.tools.cca.lifting import Target, load_target, rtl_slices
from merlin.tools.cca.roles import summarize
from merlin.tools.circt.facts import FactSet


def _target(lifted: dict) -> Target:
    return load_target(Path(lifted["target"]["description"]), Path(lifted["target"]["facts"]))


def _decoders(facts_dir: str) -> dict[str, list[str]]:
    """Command name -> RTL modules that decode it."""
    facts = FactSet.read(Path(facts_dir) / "facts.json")
    out: dict[str, set] = defaultdict(set)
    for fact in facts.of_kind("decode"):
        module = fact.id.split(".")[1]
        for entry in fact.value["entries"]:
            if entry["name"] and entry["compare"] == "==":
                out[entry["name"]].add(module)
    return {k: sorted(v) for k, v in out.items()}


def _capability(target: Target, decoders: dict, name: str) -> dict:
    pattern = next((p for p in target.patterns if p.name == name), None)
    return {"command": name, "defined_at": pattern.defined_at if pattern else None,
            "decoded_in": decoders.get(name, [])}


def applicability(a: dict, b: dict) -> dict:
    """Capabilities of the shared design that bear on each difference between ``a`` and ``b``."""
    if (a["target"]["description"], a["target"]["facts"]) != (b["target"]["description"], b["target"]["facts"]):
        raise ValueError("applicability compares two lifts of one design description and one set of RTL facts")
    target = _target(a)
    decoders = _decoders(a["target"]["facts"])
    by_role: dict[str, list[str]] = defaultdict(list)
    for name, role in target.roles.items():
        by_role[role].append(name)
    names = {"a": summarize(a["sites"])["by_name"], "b": summarize(b["sites"])["by_name"]}

    roles = []
    for role in sorted(set(by_role) | {s["role"] for s in a["sites"] + b["sites"] if s["role"]}):
        decoded = sorted(by_role.get(role, []))
        used = {side: sorted(n for n in names[side] if target.roles.get(n) == role) for side in "ab"}
        counts = {side: sum(names[side][n] for n in used[side]) for side in "ab"}
        if counts["a"] == counts["b"] and used["a"] == used["b"]:
            continue
        fewer, more = ("a", "b") if counts["a"] <= counts["b"] else ("b", "a")
        adopt = [n for n in used[fewer] if n not in used[more]]
        roles.append({
            "role": role, "commands": counts,
            "used": used,
            "unused_by_both": [_capability(target, decoders, n) for n in decoded
                               if n not in used["a"] and n not in used["b"]],
            "candidates": [{"for": more, "adopt": _capability(target, decoders, n), "used_by": fewer,
                            "issued_by_" + fewer: names[fewer][n]} for n in adopt],
        })

    fields = []
    values: dict[tuple[str, str], dict] = defaultdict(dict)
    for side, lifted in (("a", a), ("b", b)):
        for site in lifted["sites"]:
            for f in site["fields"]:
                entry = values[(site["name"], f["name"])].setdefault(side, set())
                entry |= set(f.get("values", [f["min"], f["max"]]))  # range ends when values are many
    for (name, field), seen in sorted(values.items()):
        va = sorted(v for v in seen.get("a", ()) if v is not None)
        vb = sorted(v for v in seen.get("b", ()) if v is not None)
        spec = next((f for f in target.formats.get(name, []) if f["name"] == field), None)
        if not va or not vb or va == vb or spec is None:
            continue  # a command one side never issues is covered by the role comparison
        low, width = spec.get("bits") or [0, target.machine.xlen]
        readers = [{"slice": s["id"], "bits": s["width"], "names": s["names"]}
                   for s in rtl_slices(target, spec.get("from", "word"), low, width) if s["low"] == low]
        fields.append({"command": name, "field": field, "a": va, "b": vb, "declared_bits": width,
                       "rtl_readers": readers})
    return {"design": target.design, "roles": roles, "fields": fields}
