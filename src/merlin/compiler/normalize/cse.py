"""Common subexpressions that differ only in ``prov.*`` provenance.

Every captured operation carries its own provenance (source op, region, original
sites), so two identical computations never compare equal and ordinary CSE keeps
both. Here provenance is left out of the comparison. An origin trace records
the absorbed ATen calls on the survivor. Operations marked ``prov.int8_conversion`` keep that
mark in the comparison, so no verifier anchor is merged away.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from xdsl.dialects.builtin import ArrayAttr
from xdsl.rewriter import Rewriter

from merlin.compiler.normalize.canonical import pure

ANCHOR = "prov.int8_conversion"


def _key(op) -> tuple:
    attributes = tuple(sorted((k, str(v)) for k, v in op.attributes.items() if not k.startswith("prov.") or k == ANCHOR))
    properties = tuple(sorted((k, str(v)) for k, v in op.properties.items()))
    return (op.name, tuple(map(id, op.operands)), tuple(str(r.type) for r in op.results), attributes, properties,
            len(op.regions))


def _same_regions(a, b) -> bool:
    return all(x.is_structurally_equivalent(y) for x, y in zip(a.regions, b.regions, strict=True))


def eliminate_common(function: Any, *, trace_origins=False) -> int:
    seen: dict[tuple, list] = defaultdict(list)
    count = 0
    for op in list(function.body.block.ops):
        if not pure(op) or not op.results:
            continue
        candidates = seen[_key(op)]
        kept = next((c for c in candidates if _same_regions(c, op)), None)
        if kept is None:
            candidates.append(op)
            continue
        if trace_origins:
            sites = dict.fromkeys(site for part in (kept, op) for site in part.attributes.get("prov.original_sites", ()))
            if sites:
                kept.attributes["prov.original_sites"] = ArrayAttr(sites)
        for old, new in zip(op.results, kept.results, strict=True):
            old.replace_all_uses_with(new)
        Rewriter.erase_op(op)
        count += 1
    return count
