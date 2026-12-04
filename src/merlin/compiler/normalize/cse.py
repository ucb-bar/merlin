"""Common subexpressions that differ only in ``prov.*`` provenance.

Every captured operation carries its own provenance (source op, region, original
sites), so two identical computations never compare equal and ordinary CSE keeps
both. Here provenance is left out of the comparison and the first operation is
kept with its own provenance. Operations marked ``prov.int8_conversion`` keep that
mark in the comparison, so no verifier anchor is merged away.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from xdsl.rewriter import Rewriter

from merlin.compiler.normalize.canonical import pure

ANCHOR = "prov.int8_conversion"


def _key(op, location_attributes) -> tuple:
    attributes = tuple(sorted((k, str(v)) for k, v in op.attributes.items() if k == ANCHOR or (not k.startswith("prov.") and k not in location_attributes)))
    properties = tuple(sorted((k, str(v)) for k, v in op.properties.items()))
    return (op.name, tuple(map(id, op.operands)), tuple(str(r.type) for r in op.results), attributes, properties,
            len(op.regions))


def _same_regions(a, b) -> bool:
    return all(x.is_structurally_equivalent(y) for x, y in zip(a.regions, b.regions, strict=True))


def common_pure_operations(operations, *, location_attributes=()):
    """Yield duplicate and original operations in order without changing the IR.

    The caller selects operations known to be pure and may identify frontend
    source-location attributes. Numerical attributes and verifier anchors are
    always part of the comparison unless explicitly classified as locations.
    """
    seen: dict[tuple, list] = defaultdict(list)
    for op in operations:
        if not op.results:
            continue
        candidates = seen[_key(op, location_attributes)]
        kept = next((c for c in candidates if _same_regions(c, op)), None)
        if kept is None:
            candidates.append(op)
        else:
            yield op, kept


def eliminate_common(function: Any) -> int:
    count = 0
    operations = [op for op in function.body.block.ops if pure(op)]
    for op, kept in common_pure_operations(operations):
        for old, new in zip(op.results, kept.results, strict=True):
            old.replace_all_uses_with(new)
        Rewriter.erase_op(op)
        count += 1
    return count
