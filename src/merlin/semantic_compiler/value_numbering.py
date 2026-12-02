"""Common value elimination: merge pure source nodes proven to compute the same value.

Two pure nodes are the same value when they have the same operation, the same
resolved operand values (in order), the same semantic attributes, index maps
and result type. Provenance attributes (``prov.*``) only record where a node
came from and do not take part in evaluation, so they are not compared. The
first node in source order stays the representative; every later equal node is
removed and its readers read the representative. Merging is transitive
(numbering runs in source order over already-resolved operands), so equal
quantizers fed by equal conversions merge too.

The target names the operations it evaluates as deterministic pure functions of
their operands and attributes (``rules.mergeable(node)``); everything else is left
alone. Application outputs are never removed. The receipt records every removed
or rewired original node and is checked by exact replay.
"""

from __future__ import annotations

import json
from dataclasses import replace

from .model import SemanticNode

SCHEMA = "merlin.value_numbering.v1"
PROVENANCE_PREFIX = "prov."


def _key(node, resolve):
    record = node.record()
    record["attrs"] = {
        name: value for name, value in record.get("attrs", {}).items() if not name.startswith(PROVENANCE_PREFIX)
    }
    record["inputs"] = [resolve(key) for key in node.inputs]
    del record["id"]
    return json.dumps(record, sort_keys=True)


def number_values(source, rules=None):
    """Return (rewritten source, receipt); unchanged when nothing merges."""
    outputs = set(source.outputs)
    aliases, seen = {}, {}

    def resolve(key):
        while key in aliases:
            key = aliases[key]
        return key

    if rules is not None:
        for node in source.nodes:
            if node.effect != "pure" or not rules.mergeable(node):
                continue
            key = _key(node, resolve)
            if key in seen and node.id not in outputs:
                aliases[node.id] = seen[key]
            else:
                seen.setdefault(key, node.id)
    identity = getattr(rules, "identity", None)
    if not aliases:
        return source, {
            "schema": SCHEMA,
            "rules": identity,
            "before_digest": source.digest(),
            "after_digest": source.digest(),
            "merged": [],
            "original_nodes": [],
            "original_order": [],
        }
    nodes = tuple(
        replace(node, inputs=tuple(resolve(key) for key in node.inputs))
        for node in source.nodes
        if node.id not in aliases
    )
    merged = replace(source, nodes=nodes)
    changed = [
        node.record() for node in source.nodes if node.id in aliases or any(key in aliases for key in node.inputs)
    ]
    return merged, {
        "schema": SCHEMA,
        "rules": identity,
        "before_digest": source.digest(),
        "after_digest": merged.digest(),
        "merged": sorted([key, resolve(key)] for key in aliases),
        "original_nodes": changed,
        "original_order": [node.id for node in source.nodes],
    }


def verify_value_numbering(source, record, rules=None):
    """Rebuild the original source from the receipt and replay the merge exactly."""
    fields = {"schema", "rules", "before_digest", "after_digest", "merged", "original_nodes", "original_order"}
    if (
        not isinstance(record, dict)
        or set(record) != fields
        or record["schema"] != SCHEMA
        or record["after_digest"] != source.digest()
        or record["rules"] != getattr(rules, "identity", None)
    ):
        raise ValueError("value numbering receipt has invalid fields, rules or result identity")
    originals = {}
    for row in record["original_nodes"]:
        node = SemanticNode.from_record(row)
        originals[node.id] = node
    current = {node.id: node for node in source.nodes}
    if record["original_order"]:
        try:
            nodes = tuple(originals[key] if key in originals else current[key] for key in record["original_order"])
        except KeyError as error:
            raise ValueError("value numbering receipt refers to a missing node") from error
        original = replace(source, nodes=nodes)
    else:
        original = source
    if original.digest() != record["before_digest"]:
        raise ValueError("value numbering original source changed")
    replayed, expected = number_values(original, rules)
    if replayed.digest() != source.digest() or expected != record:
        raise ValueError("value numbering differs from replay")
    return original
