"""Hoist session-invariant work out of a recurrent per-step application.

A recurrent stage (for example ten flow steps) reads some inputs that are the
same for every step of one inference (the prefix KV cache). A pure node is
*session-invariant* when it depends on at least one declared session-invariant
input and every runtime input it depends on is session-invariant. Parameters and
constants are static: they never make a node invariant or variant on their own,
so weight-only preparation is not hoisted.

The source splits at the invariant frontier F (invariant nodes read by a
non-invariant node or published as an output):

* ``preamble``: the ancestor closure of F, publishing F. It runs once per inference.
* ``step``: the original graph with every invariant node removed and each F node
  replaced by a runtime input of the same id and type, appended to the ABI.

Composition is exact: substituting the preamble's outputs for the step's F
inputs gives back the original graph node for node. Each part's receipt keeps
what the part omits (node records, constant bindings, boundary order), so
verification rebuilds the original request and replays the split exactly.
"""

from __future__ import annotations

from dataclasses import replace

from .model import ConstantBinding, SemanticNode

SCHEMA = "merlin.session_hoisting.v1"
PARTS = ("preamble", "step")


def _classify(source, invariant, static):
    inputs = {node.id for node in source.nodes if node.effect == "input"}
    if not invariant or not set(invariant) <= inputs or set(invariant) & set(static):
        raise ValueError("session-invariant inputs must be declared runtime inputs of the source")
    session, variant = {}, {}
    for node in source.nodes:
        if node.effect == "input":
            session[node.id] = node.id in invariant
            variant[node.id] = node.id not in invariant and node.id not in static
        else:
            session[node.id] = any(session[key] for key in node.inputs)
            variant[node.id] = any(variant[key] for key in node.inputs)
    hoisted = {node.id for node in source.nodes if node.effect == "pure" and session[node.id] and not variant[node.id]}
    readers = {}
    for node in source.nodes:
        for key in node.inputs:
            readers.setdefault(key, set()).add(node.id)
    outputs = set(source.outputs)
    frontier = [
        node.id
        for node in source.nodes
        if node.id in hoisted and (node.id in outputs or readers.get(node.id, set()) - hoisted)
    ]
    return hoisted, frontier


def split_session(source, invariant_inputs, static_inputs, part):
    """Return (part source, receipt); the receipt is empty when nothing is invariant."""
    if part not in PARTS:
        raise ValueError(f"session part must be one of {PARTS}")
    if source.physical_extents or source.boundary_layouts or source.output_layouts:
        raise ValueError("session hoisting requires logical boundary values")
    invariant, static = sorted(set(invariant_inputs)), sorted(set(static_inputs))
    hoisted, frontier = _classify(source, invariant, static)
    receipt = {
        "schema": SCHEMA,
        "part": part,
        "invariant_inputs": invariant,
        "static_inputs": static,
        "before_digest": source.digest(),
        "frontier": frontier,
    }
    if not frontier:
        return source, {**receipt, "after_digest": source.digest(), "original": None}
    nodes = {node.id: node for node in source.nodes}
    if part == "preamble":
        keep, pending = set(), list(frontier)
        while pending:
            key = pending.pop()
            if key not in keep:
                keep.add(key)
                pending.extend(nodes[key].inputs)
        kept = tuple(node for node in source.nodes if node.id in keep)
        result = replace(
            source,
            nodes=kept,
            outputs=tuple(frontier),
            output_storages=("external",) * len(frontier),
            input_storages=tuple(row for row in source.input_storages if row[0] in keep),
            constants=tuple(binding for binding in source.constants if binding.node_id in keep),
        )
    else:
        boundary = set(frontier)
        kept = tuple(
            SemanticNode(node.id, "input", (), node.type, effect="input") if node.id in boundary else node
            for node in source.nodes
            if node.id not in hoisted or node.id in boundary
        )
        used = {key for node in kept for key in node.inputs} | set(source.outputs)
        kept = tuple(node for node in kept if node.effect != "constant" or node.id in used)
        present = {node.id for node in kept}
        result = replace(
            source,
            nodes=kept,
            input_storages=(*source.input_storages, *((key, "external") for key in frontier)),
            constants=tuple(binding for binding in source.constants if binding.node_id in present),
        )
    current = {node.id: node for node in result.nodes}
    present = {binding.node_id for binding in result.constants}
    original = {
        "order": [node.id for node in source.nodes],
        "nodes": [node.record() for node in source.nodes if current.get(node.id) != node],
        "constants": [
            {"node_id": b.node_id, "encoding": b.encoding, "data_hex": b.data_hex}
            for b in source.constants
            if b.node_id not in present
        ],
        "constant_order": [b.node_id for b in source.constants],
        "input_storages": [list(row) for row in source.input_storages],
        "outputs": list(source.outputs),
        "output_storages": list(source.output_storages),
    }
    return result, {**receipt, "after_digest": result.digest(), "original": original}


def frontier_types(source, record):
    """The published frontier (id, type record) in boundary order, for drivers and placement."""
    nodes = {node.id: node for node in source.nodes}
    return [(key, nodes[key].type.record()) for key in record["frontier"]]


def verify_session_hoisting(source, record):
    """Rebuild the original request from a part and its receipt and replay the split."""
    fields = {
        "schema",
        "part",
        "invariant_inputs",
        "static_inputs",
        "before_digest",
        "frontier",
        "after_digest",
        "original",
    }
    if (
        not isinstance(record, dict)
        or set(record) != fields
        or record["schema"] != SCHEMA
        or record["part"] not in PARTS
        or record["after_digest"] != source.digest()
    ):
        raise ValueError("session hoisting receipt has invalid fields or result identity")
    if record["original"] is None:
        original = source
    else:
        row = record["original"]
        if not isinstance(row, dict) or set(row) != {
            "order",
            "nodes",
            "constants",
            "constant_order",
            "input_storages",
            "outputs",
            "output_storages",
        }:
            raise ValueError("session hoisting receipt has an invalid original description")
        replaced = {item["id"]: SemanticNode.from_record(item) for item in row["nodes"]}
        current = {node.id: node for node in source.nodes}
        bindings = {b.node_id: b for b in source.constants}
        bindings.update(
            {
                item["node_id"]: ConstantBinding(item["node_id"], item["encoding"], item["data_hex"])
                for item in row["constants"]
            }
        )
        try:
            original = replace(
                source,
                nodes=tuple(replaced[key] if key in replaced else current[key] for key in row["order"]),
                constants=tuple(bindings[key] for key in row["constant_order"]),
                input_storages=tuple(tuple(item) for item in row["input_storages"]),
                outputs=tuple(row["outputs"]),
                output_storages=tuple(row["output_storages"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("session hoisting receipt does not rebuild a valid original request") from error
    if original.digest() != record["before_digest"]:
        raise ValueError("session hoisting original source changed")
    replayed, expected = split_session(original, record["invariant_inputs"], record["static_inputs"], record["part"])
    if replayed.digest() != source.digest() or expected != record:
        raise ValueError("session hoisting differs from replay")
    return original
