"""Lift a finite exact input schedule out of one compiled application.

A recurrent application may receive an input whose every value is fixed by
the source schedule (for example an iterative F32 timestep). Specializing one
step at a time duplicates the whole application per step. Instead, the
closure of computations that depend only on that input and constants is
evaluated at compile time for every scheduled value, with the ordinary exact
source preparation (and its selected constant-math policy). The closure's
frontier values become ordinary runtime inputs; their per-step bytes are
published in the receipt. One compiled application then serves every step.

The receipt keeps original node records and positions, so verification
reconstructs the prepared source and replays the closure, frontier and every
per-step value. A frontier value the exact folder cannot produce refuses.
"""

from dataclasses import replace
from hashlib import sha256

from .model import ConstantBinding, KernelRequest, SemanticNode

SCHEMA = "merlin.input_schedule_lifting.v1"
_ENCODINGS = {
    "i1": "i1-raw",
    "i8": "i8",
    "i32": "i32-le",
    "i64": "i64-le",
    "bf16": "bf16-le-raw",
    "f32": "f32-le-raw",
    "f64": "f64-le-raw",
}


def _closure(source, input_id):
    # Static values need no runtime input: constants and computations on them.
    static, closure = set(), {input_id}
    for node in source.nodes:
        if node.effect == "constant" or node.effect == "pure" and node.inputs and set(node.inputs) <= static:
            static.add(node.id)
        elif (
            node.effect == "pure"
            and node.inputs
            and set(node.inputs) <= closure | static
            and closure.intersection(node.inputs)
        ):
            closure.add(node.id)
    readers = {key for node in source.nodes if node.id not in closure for key in node.inputs}
    frontier = [
        node.id
        for node in source.nodes
        if node.id in closure and node.id != input_id and (node.id in readers or node.id in source.outputs)
    ]
    return closure, frontier, input_id in readers or input_id in source.outputs


def _evaluate(source, input_id, closure, frontier, value, prepare):
    """Fold the closure for one scheduled value; every frontier must become bytes."""
    constants = {binding.node_id: binding for binding in source.constants}
    needed, pending = set(), list(frontier)
    while pending:
        key = pending.pop()
        if key not in needed:
            needed.add(key)
            pending.extend(source.node(key).inputs)
    nodes, bindings = [], []
    for node in source.nodes:
        if node.id not in needed:
            continue
        if node.id == input_id:
            encoding = _ENCODINGS.get(node.type.dtype)
            if encoding is None:
                raise ValueError("scheduled input dtype has no exact constant encoding")
            node = replace(node, op="constant", effect="constant")
            bindings.append(ConstantBinding(input_id, encoding, value.hex()))
        elif node.effect == "constant":
            bindings.append(constants[node.id])
        nodes.append(node)
    request = KernelRequest(
        tuple(nodes),
        tuple(frontier),
        ("external",) * len(frontier),
        (),
        source.target_identity,
        source.lowering_policy,
        source.source_identity,
        constants=tuple(bindings),
    )
    folded, _ = prepare(request)
    produced = {binding.node_id: binding for binding in folded.constants}
    values = []
    for key in frontier:
        if folded.node(key).effect != "constant" or key not in produced:
            raise ValueError(f"scheduled input closure does not fold exactly at {key}")
        values.append(produced[key].data_hex)
    return values


def lift_input_schedule(source, input_id, schedule, prepare):
    """Replace the closure frontier of ``input_id`` by runtime inputs with per-step bytes.

    ``schedule`` is the ordered list of exact input bytes; ``prepare`` is the
    caller's exact source preparation for an isolated closure request.
    """
    node = source.node(input_id)
    if node.effect != "input" or not schedule or any(not isinstance(value, bytes) for value in schedule):
        raise ValueError("input schedule lifting needs a declared input and exact step bytes")
    if source.physical_extents or source.boundary_layouts or source.output_layouts:
        raise ValueError("input schedule lifting requires logical source values")
    closure, frontier, direct = _closure(source, input_id)
    if direct:
        raise ValueError("scheduled input is read directly by a runtime computation; nothing to lift")
    if not frontier:
        raise ValueError("scheduled input has no live closure")
    steps = [_evaluate(source, input_id, closure, frontier, value, prepare) for value in schedule]
    lifted = {key: SemanticNode(key, "input", (), source.node(key).type, effect="input") for key in frontier}
    # The closure is replaced by its frontier inputs; static computations that
    # only fed the closure become dead and are removed with it.
    kept = [lifted.get(item.id, item) for item in source.nodes if item.id not in closure or item.id in lifted]
    live = set(source.outputs)
    for item in reversed(kept):
        if item.id in live or item.effect != "pure":
            live.update(item.inputs)
    kept_ids = {item.id for item in kept if item.effect != "pure" or item.id in live}
    removed = [
        {"position": index, "node": item.record()}
        for index, item in enumerate(source.nodes)
        if item.id in closure or item.id not in kept_ids
    ]
    storages = [row for row in source.input_storages if row[0] != input_id]
    position = [key for key, _ in source.input_storages].index(input_id)
    result = replace(
        source,
        nodes=tuple(item for item in kept if item.id in kept_ids),
        input_storages=(*storages, *((key, "external") for key in frontier)),
    )
    return result, {
        "schema": SCHEMA,
        "input": input_id,
        "input_storage": [position, dict(source.input_storages)[input_id]],
        "schedule_hex": [value.hex() for value in schedule],
        "schedule_sha256": sha256(b"".join(schedule)).hexdigest(),
        "before_digest": source.digest(),
        "after_digest": result.digest(),
        "removed": removed,
        "lifted_inputs": [
            {
                "node_id": key,
                "values_hex": [step[index] for step in steps],
                "values_sha256": [sha256(bytes.fromhex(step[index])).hexdigest() for step in steps],
            }
            for index, key in enumerate(frontier)
        ],
    }


def verify_input_schedule_lifting(source, record, prepare):
    """Reconstruct the prepared source and replay closure, frontier and step bytes."""
    if (
        not isinstance(record, dict)
        or set(record)
        != {
            "schema",
            "input",
            "input_storage",
            "schedule_hex",
            "schedule_sha256",
            "before_digest",
            "after_digest",
            "removed",
            "lifted_inputs",
        }
        or record["schema"] != SCHEMA
        or record["after_digest"] != source.digest()
        or not isinstance(record["removed"], list)
        or not isinstance(record["lifted_inputs"], list)
        or not isinstance(record["input_storage"], list)
        or len(record["input_storage"]) != 2
    ):
        raise ValueError("input schedule lifting receipt has invalid fields or result identity")
    lifted = [row.get("node_id") if isinstance(row, dict) else None for row in record["lifted_inputs"]]
    if any(not isinstance(key, str) for key in lifted) or len(set(lifted)) != len(lifted):
        raise ValueError("input schedule lifting receipt has invalid lifted inputs")
    originals = {}
    for row in record["removed"]:
        if not isinstance(row, dict) or set(row) != {"position", "node"} or type(row["position"]) is not int:
            raise ValueError("input schedule lifting receipt has an invalid removal")
        originals[row["position"]] = SemanticNode.from_record(row["node"])
    retained = [node for node in source.nodes if node.id not in lifted]
    total = len(retained) + len(originals)
    if sorted(originals) != sorted(set(originals)) or any(not 0 <= index < total for index in originals):
        raise ValueError("input schedule lifting receipt positions exceed the original graph")
    remaining = iter(retained)
    nodes = tuple(originals[index] if index in originals else next(remaining) for index in range(total))
    position, storage = record["input_storage"]
    storages = [row for row in source.input_storages if row[0] not in lifted]
    if type(position) is not int or not 0 <= position <= len(storages):
        raise ValueError("input schedule lifting receipt has an invalid input position")
    storages.insert(position, (record["input"], storage))
    original = replace(source, nodes=nodes, input_storages=tuple(storages))
    if original.digest() != record["before_digest"]:
        raise ValueError("input schedule lifting original source changed")
    schedule = [bytes.fromhex(value) for value in record["schedule_hex"]]
    replayed, expected = lift_input_schedule(original, record["input"], schedule, prepare)
    if replayed.digest() != source.digest() or expected != record:
        raise ValueError("input schedule lifting differs from replay")
    return original
