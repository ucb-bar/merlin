"""Decode tables: which values of a command source the hardware compares against.

Every equality compare between carried source bits and a constant becomes a pattern ``(mask,
match)`` over one source field. Patterns are grouped per module and mask. A name is taken from
the compare's source line when that line names a constant with the compared value, or from a
BitPat defined in the design sources with exactly the same pattern.
"""

from __future__ import annotations

from collections import defaultdict

from merlin.tools.circt.dataflow import Field, Flow, pattern
from merlin.tools.circt.facts import Evidence, Fact
from merlin.tools.circt.ir import Design, source_refs
from merlin.tools.circt.sources import DefinitionIndex, Sources


def bits_text(mask: int, match: int, width: int) -> str:
    """BitPat-style text, most significant bit first, ``?`` for bits not compared."""
    return "b" + "".join("?" if not (mask >> i) & 1 else str((match >> i) & 1) for i in reversed(range(width)))


def contiguous(mask: int) -> tuple[int, int] | None:
    """``(low, width)`` when the mask is one run of ones."""
    low = (mask & -mask).bit_length() - 1
    run = mask >> low
    return (low, run.bit_length()) if run & (run + 1) == 0 else None


def _candidates(relation: str, value: int) -> list[tuple[int, str]]:
    """Constants a compare may have been written with: CIRCT rewrites ``x >= C`` as ``x > C-1``."""
    if relation == ">":
        return [(value, ">"), (value + 1, ">=")]
    if relation == "<":
        return [(value, "<"), (value - 1, "<=")]
    return [(value, relation)]


def _name(index: DefinitionIndex, sources: Sources, refs, mask: int, match: int, relation: str) -> dict:
    run = contiguous(mask)
    if run is not None:
        for ref in sources.authored(refs):
            for value, written in _candidates(relation, match >> run[0]):
                hit = index.name_on_line(sources.line(ref), value)
                basis = "named on the compare line"
                if hit is None and relation == "==":
                    for case_ref, case in sources.cases(ref):
                        hit = index.name_on_line(case, value)
                        if hit is not None:
                            basis = f"case at {case_ref}"
                            break
                if hit is not None:
                    name = hit.name if written == "==" else f"{written} {hit.name}"
                    return {"name": name, "defined_at": str(hit.ref), "basis": basis}
    hit = index.bitpat(mask, match) if relation == "==" else None
    if hit is not None:
        return {"name": hit.name, "defined_at": str(hit.ref), "basis": "BitPat with the same pattern"}
    return {"name": None, "defined_at": None, "basis": None}


def extract(design: Design, flow: Flow, sources: Sources) -> list[Fact]:
    fields = flow.fields
    seen: dict[tuple, dict] = {}  # (module, field, mask, match) -> entry
    groups: dict[tuple, list[tuple]] = defaultdict(list)
    for path, module in flow.contexts():
        for op in module.ops("comb.icmp"):
            found = pattern(flow, path, module, op)
            if found is None:
                continue
            field, mask, match, relation = found
            key = (module.name, field, mask, match, relation)
            if key in seen:
                seen[key]["instances"].add(path)
                continue
            seen[key] = {"instances": {path}, "evidence": design.evidence(module.name, op, path),
                         "refs": source_refs(op.location)}
            groups[(module.name, field, mask)].append(key)

    index = sources.index(r for e in seen.values() for r in e["refs"])
    facts = []
    for (module, field, mask), keys in sorted(groups.items(), key=lambda kv: (fields[kv[0][1]].port, kv[0][0], kv[0][2])):
        f: Field = fields[field]
        run = contiguous(mask)
        entries, evidence = [], []
        for key in sorted(keys, key=lambda k: (k[4] != "==", k[3], k[4])):
            match, relation = key[3], key[4]
            value = match >> run[0] if run else None
            entry = {"compare": relation,
                     "pattern": bits_text(mask, match, f.width) if relation == "==" else f"{relation} {value}",
                     "value": value, **_name(index, sources, seen[key]["refs"], mask, match, relation)}
            entries.append(entry)
            evidence.append(seen[key]["evidence"])
        instances = sorted({p for k in keys for p in seen[k]["instances"]})
        exhaustive = run is not None and sum(e["compare"] == "==" for e in entries) == 1 << run[1]
        bits = f"[{run[0] + run[1] - 1}:{run[0]}]" if run else f" (mask 0x{mask:x})"
        named = sum(1 for e in entries if e["name"])
        facts.append(Fact(
            f"decode.{module}.{f.port}.{mask:x}", "decode",
            f"{module} compares {f.port}{bits} against {len(entries)} value(s), {named} named",
            {"source": str(f), "field_width": f.width, "mask": f"0x{mask:x}", "bits": bits,
             "exhaustive": exhaustive, "instances": instances, "entries": entries},
            tuple(evidence)))
    facts.extend(_catalog(facts, fields))
    return facts


def _catalog(decode_facts: list[Fact], fields: list[Field]) -> list[Fact]:
    """Per source field: every distinct pattern decoded anywhere, except unnamed index selects."""
    by_field: dict[str, dict[str, dict]] = defaultdict(dict)
    support: dict[str, list[Evidence]] = defaultdict(list)
    for fact in decode_facts:
        v = fact.value
        for entry, ev in zip(v["entries"], fact.evidence):
            if v["exhaustive"] and not entry["name"]:
                continue
            row = by_field[v["source"]].setdefault(entry["pattern"], {
                "compare": entry["compare"], "pattern": entry["pattern"], "value": entry["value"], "name": entry["name"],
                "defined_at": entry["defined_at"], "decoded_in": []})
            row["name"] = row["name"] or entry["name"]
            row["defined_at"] = row["defined_at"] or entry["defined_at"]
            module = fact.id.split(".")[1]
            if module not in row["decoded_in"]:
                row["decoded_in"].append(module)
                support[v["source"]].append(ev)
    out = []
    for f in fields:
        rows = by_field.get(str(f))
        if not rows:
            continue
        ordered = sorted(rows.values(), key=lambda r: (r["compare"] != "==", r["value"] is None, r["value"] or 0,
                                                     r["pattern"]))
        named = sum(1 for r in ordered if r["name"])
        accepted = _accepted([d for d in decode_facts if d.value["source"] == str(f)], f.width)
        out.append(Fact(f"command.{f.port}", "command",
                        f"{f.port}: {len(ordered)} decoded pattern(s), {named} named; "
                        f"{len(accepted)} whole-field value(s) accepted",
                        {"source": str(f), "field_width": f.width, "entries": ordered, "accepted": accepted},
                        tuple(support[str(f)])))
    return out


RANGE_LIMIT = 256  # widest bound-delimited interval enumerated as accepted values


def _accepted(decode_facts: list[Fact], width: int) -> list[dict]:
    """Whole-field values some module accepts: equality compares, and intervals between its bounds.

    Within one module, each lower bound pairs with the nearest upper bound above it, as
    ``x >= LO && x <= HI`` lowers to two ordered compares on the same bits.
    """
    accepted: dict[int, dict] = {}
    for fact in decode_facts:
        v = fact.value
        if v["bits"] != f"[{width - 1}:0]":
            continue
        module = fact.id.split(".")[1]
        lows, highs = [], []
        for e in v["entries"]:
            if e["compare"] == "==":
                row = accepted.setdefault(e["value"], {"value": e["value"], "name": e["name"], "how": []})
                row["name"] = row["name"] or e["name"]
                row["how"].append(f"equality in {module}")
            elif e["compare"] in (">", ">="):
                lows.append((e["value"] + (e["compare"] == ">"), e["name"]))
            else:
                highs.append((e["value"] - (e["compare"] == "<"), e["name"]))
        for low, low_name in sorted(lows):
            above = [h for h in sorted(highs) if h[0] >= low]
            if not above or above[0][0] - low >= RANGE_LIMIT:
                continue
            high, high_name = above[0]
            for value in range(low, high + 1):
                bound = low_name if value == low else high_name if value == high else None
                row = accepted.setdefault(value, {"value": value, "name": None, "how": []})
                row["name"] = row["name"] or (bound.split(" ", 1)[1] if bound else None)
                row["how"].append(f"range {low}..{high} in {module}")
    return [accepted[k] for k in sorted(accepted)]
