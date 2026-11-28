"""Operand fields: the bit ranges of a command source that the hardware slices out and uses.

A slice is a ``comb.extract`` whose result carries one contiguous, ascending run of bits of a
single source field, narrower than the field. Copies of a whole field (queue packing, wiring)
are not slices. Each slice lists where it is used and the name its source line gives it.
"""

from __future__ import annotations

import re
from collections import defaultdict

from merlin.tools.circt.dataflow import CONFLICT, Flow
from merlin.tools.circt.facts import Fact
from merlin.tools.circt.ir import Design, source_refs, text_attr
from merlin.tools.circt.sources import Sources

_ASSIGNED = re.compile(r"\b(?:val|var)\s+(\w+)\s*=")


def _run(bits) -> tuple[int, int, int] | None:
    """``(field, low, width)`` when the bits are one ascending run of one field."""
    if any(b is None or b == CONFLICT for b in bits):
        return None
    field, low = bits[0]
    if any(b != (field, low + k) for k, b in enumerate(bits)):
        return None
    return field, low, len(bits)


def _name(sources: Sources, op, refs) -> str | None:
    for ref in sources.authored(refs):
        m = _ASSIGNED.search(sources.line(ref))
        if m:
            return m.group(1)
    hint = text_attr(op, "sv.namehint")
    return hint if hint and not hint.startswith("_") else None


def extract(design: Design, flow: Flow, sources: Sources, decode_facts: list[Fact]) -> list[Fact]:
    decoded_in = defaultdict(set)  # module -> command names that module decodes
    for fact in decode_facts:
        if fact.kind == "decode":
            decoded_in[fact.id.split(".")[1]].update(e["name"] for e in fact.value["entries"] if e["name"])

    uses: dict[tuple, dict] = defaultdict(dict)  # (field, low, width) -> (module, line) -> use
    evidence: dict[tuple, list] = defaultdict(list)
    for path, module in flow.contexts():
        for op in module.ops("comb.extract"):
            bits = flow.bits(path, op.results[0])
            run = _run(bits) if bits else None
            if run is None or run[2] >= flow.fields[run[0]].width:
                continue
            refs = source_refs(op.location)
            authored = sources.authored(refs)
            where = str(authored[0]) if authored else None
            use_key = (module.name, where)
            if use_key in uses[run]:
                continue
            uses[run][use_key] = {"module": module.name, "instance": path, "name": _name(sources, op, refs),
                                  "rtl": where, "decoded_in_module": sorted(decoded_in[module.name])}
            evidence[run].append(design.evidence(module.name, op, path))

    facts = []
    for (field, low, width), found in sorted(uses.items(), key=lambda kv: (flow.fields[kv[0][0]].port, kv[0][1], kv[0][2])):
        f = flow.fields[field]
        rows = sorted(found.values(), key=lambda u: (u["module"], u["rtl"] or ""))
        names = sorted({u["name"] for u in rows if u["name"]})
        facts.append(Fact(
            f"operand.{f.port}.{low + width - 1}_{low}", "operand",
            f"{f.port}[{low + width - 1}:{low}] ({width} bits) used in {len({u['module'] for u in rows})} module(s)"
            + (f" as {', '.join(names[:4])}" if names else ""),
            {"source": str(f), "low": low, "width": width, "names": names, "uses": rows},
            tuple(evidence[(field, low, width)])))
    return facts
