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


def _prod(values):
    result = 1
    for value in values:
        result *= value
    return result


def _reshape_axis(before, after, axis):
    """The axis of ``after`` carrying ``before[axis]`` unchanged under a row-major reshape, else None."""
    head, tail = _prod(before[:axis]), _prod(before[axis + 1 :])
    for index, extent in enumerate(after):
        if extent == before[axis] and _prod(after[:index]) == head and _prod(after[index + 1 :]) == tail:
            return index
    return None


def _mapped_axis(node, axis):
    """Output axis of an affine single-input movement that reads input ``axis`` one-to-one, else None."""
    if len(node.inputs) != 1 or len(node.index_maps) != 2:
        return None
    read, write = node.index_maps
    rank = len(node.type.shape)
    if write.coefficients != tuple(tuple(int(i == j) for j in range(rank)) for i in range(rank)) or any(write.offsets):
        return None
    row = read.coefficients[axis]
    if read.offsets[axis] or sorted(row) != [0] * (rank - 1) + [1]:
        return None
    column = row.index(1)
    if any(other[column] for index, other in enumerate(read.coefficients) if index != axis):
        return None
    return column


def sink_concats(source, invariant, static, rules):
    """Distribute concats of invariant and per-step operands through their single-reader chains.

    For v = concat(x_0..x_n, axis) whose operands differ in session variance, each
    single-reader successor that is a row-major reshape keeping the axis, an affine
    movement reading the axis one-to-one, or a target-declared elementwise operation
    (``rules.distributive``) is cloned per operand on its slice; one concat of the
    clones replaces the last node of the chain. A companion read of a distributed
    node whose value does not depend on its operand's data (``rules.data_independent``,
    such as a static quantizer's exponent) reads operand 0's clone. Nothing else changes.
    """
    if rules is None or not hasattr(rules, "distributive"):
        return source, []
    session, variant = {}, {}
    for node in source.nodes:
        if node.effect == "input":
            session[node.id] = node.id in invariant
            variant[node.id] = node.id not in invariant and node.id not in static
        else:
            session[node.id] = any(session[key] for key in node.inputs)
            variant[node.id] = any(variant[key] for key in node.inputs)
    readers = {}
    for node in source.nodes:
        for key in node.inputs:
            readers.setdefault(key, []).append(node)
    outputs = set(source.outputs)
    nodes = {node.id: node for node in source.nodes}
    plans, claimed = [], set()
    for node in source.nodes:
        attrs = dict(node.attrs)
        if node.op != "concat" or node.index_maps or set(attrs) != {"axis"} or node.id in claimed:
            continue
        hoistable = [session[key] and not variant[key] for key in node.inputs]
        if all(hoistable) or not any(hoistable):
            continue
        axis, chain, companions, current = attrs["axis"], [], [], node
        while current.id not in outputs:
            followers = readers.get(current.id, [])
            main = [r for r in followers if not (chain and rules.data_independent(r))]
            if len(main) != 1 or main[0].inputs != (current.id,):
                break
            nxt = main[0]
            if nxt.op == "reshape" and not nxt.index_maps and not nxt.attrs:
                moved = _reshape_axis(current.type.shape, nxt.type.shape, axis)
            elif nxt.op in {"gather", "transpose", "copy"} and not nxt.attrs:
                moved = _mapped_axis(nxt, axis)
            elif (
                rules.distributive(nxt)
                and nxt.type.shape == current.type.shape
                and (not nxt.index_maps or _mapped_axis(nxt, axis) == axis)
            ):
                moved = axis
            else:
                moved = None
            if moved is None and nxt.op == "reshape" and not nxt.index_maps and not nxt.attrs:
                # A flattening reshape followed by a reshape is one reshape; test the composite.
                after = readers.get(nxt.id, [])
                if (
                    len(after) == 1
                    and after[0].op == "reshape"
                    and not after[0].index_maps
                    and not after[0].attrs
                    and after[0].inputs == (nxt.id,)
                    and nxt.id not in outputs
                ):
                    composite = _reshape_axis(current.type.shape, after[0].type.shape, axis)
                    if composite is not None:
                        companions.extend((r, current.id) for r in followers if r is not nxt)
                        chain.extend(((nxt, None), (after[0], composite)))
                        axis, current = composite, after[0]
                        continue
            if moved is None:
                break
            companions.extend((r, current.id) for r in followers if r is not nxt)
            chain.append((nxt, moved))
            axis, current = moved, nxt
        if chain:
            plans.append((node, chain, companions))
            claimed.update(n.id for n, _ in chain)
    if not plans:
        return source, []
    replaced, added, rewired, sunk, clones = {}, {}, {}, [], {}
    for concat, chain, companions in plans:
        axis = dict(concat.attrs)["axis"]
        tails = []
        for index, operand in enumerate(concat.inputs):
            extent = nodes[operand].type.shape[axis]
            previous, inserted = operand, []
            for step, (original, moved) in enumerate(chain):
                if moved is None:
                    continue  # absorbed into the following composite reshape
                shape = list(original.type.shape)
                shape[moved] = extent
                clone = replace(
                    original,
                    id=f"{original.id}_cat{index}",
                    inputs=(previous,),
                    type=replace(original.type, shape=tuple(shape)),
                )
                inserted.append(clone)
                clones[(original.id, index)] = clone.id
                if index == 0:
                    rewired[original.id] = clone.id
                previous = clone.id
            for reader, read in companions:
                if index:
                    # Each operand's slice keeps a complete (codes, exponent) pair.
                    inserted.append(
                        replace(
                            reader,
                            id=f"{reader.id}_cat{index}",
                            inputs=tuple(clones[(key, index)] if key == read else key for key in reader.inputs),
                        )
                    )
            added.setdefault(chain[-1][0].id, []).extend(inserted)
            tails.append(previous)
        last, moved = chain[-1]
        replaced[last.id] = SemanticNode(last.id, "concat", tuple(tails), last.type, (("axis", moved),))
        for reader, read in companions:
            replaced[reader.id] = replace(
                reader, inputs=tuple(rewired[key] if key == read else key for key in reader.inputs)
            )
        sunk.append(
            {"concat": concat.id, "chain": [n.id for n, _ in chain], "companions": [r.id for r, _ in companions]}
        )
    removed = {n.id for _, chain, _ in plans for n, _ in chain[:-1]} | {concat.id for concat, _, _ in plans}
    result = []
    for node in source.nodes:
        if node.id in removed:
            continue
        result.extend(added.get(node.id, ()))
        result.append(replaced.get(node.id, node))
    # Companions read clones inserted before the chain tail; restore topological order.
    ordered, placed, pending = [], set(), list(result)
    while pending:
        progress = []
        for node in pending:
            if all(key in placed for key in node.inputs):
                ordered.append(node)
                placed.add(node.id)
            else:
                progress.append(node)
        if len(progress) == len(pending):
            raise ValueError("concat sinking produced a cyclic graph")
        pending = progress
    return replace(source, nodes=tuple(ordered)), sunk


def materialize_operand_storage(source, invariant, static, rules):
    """Publish invariant operands in the storage order their per-step readers natively expect.

    A per-step node may read an invariant value through a declared operand storage
    permutation (``rules.operand_storage(node)`` -> {input index: perm}, storage dim j
    holding logical dim perm[j]). The permutation is then materialized once, by an exact
    transpose to logical order next to the invariant value, and the reader reads that
    transpose without the permutation (``rules.without_operand_storage(node, index)``).
    The transpose is invariant, so it runs in the preamble.
    """
    if rules is None or not hasattr(rules, "operand_storage"):
        return source, []
    from .model import IndexMap, pointwise_identity_maps

    hoisted, _ = _classify(source, invariant, static)
    nodes = {node.id: node for node in source.nodes}
    added, replaced, records = {}, {}, []
    for node in source.nodes:
        if node.id in hoisted:
            continue
        current = node
        for index, perm in sorted(rules.operand_storage(node).items()):
            key = node.inputs[index]
            if key not in hoisted or tuple(perm) == tuple(range(len(perm))):
                continue
            stored = nodes[key]
            rank = len(stored.type.shape)
            shape = [0] * rank
            for position, dimension in enumerate(perm):
                shape[dimension] = stored.type.shape[position]
            name = f"{key}_storage_" + "".join(map(str, perm))
            if name not in added:
                read = IndexMap(
                    rank,
                    tuple(tuple(int(column == perm[row]) for column in range(rank)) for row in range(rank)),
                    (0,) * rank,
                )
                added[name] = SemanticNode(
                    name,
                    "transpose",
                    (key,),
                    replace(stored.type, shape=tuple(shape)),
                    index_maps=(read, pointwise_identity_maps(rank, 1)[-1]),
                )
            current = rules.without_operand_storage(current, index)
            current = replace(current, inputs=tuple(name if i == index else k for i, k in enumerate(current.inputs)))
            records.append({"reader": node.id, "input": index, "value": key, "perm": list(perm), "node": name})
        if current is not node:
            replaced[node.id] = current
    if not records:
        return source, []
    after = {}
    for transposed in added.values():
        after.setdefault(transposed.inputs[0], []).append(transposed)
    result = []
    for node in source.nodes:
        result.append(replaced.get(node.id, node))
        result.extend(after.get(node.id, ()))
    return replace(source, nodes=tuple(result)), records


def split_session(source, invariant_inputs, static_inputs, part, rules=None):
    """Return (part source, receipt); the receipt is empty when nothing is invariant."""
    if part not in PARTS:
        raise ValueError(f"session part must be one of {PARTS}")
    if source.physical_extents or source.boundary_layouts or source.output_layouts:
        raise ValueError("session hoisting requires logical boundary values")
    invariant, static = sorted(set(invariant_inputs)), sorted(set(static_inputs))
    _classify(source, invariant, static)  # validates the declaration on the original request
    original_source = source
    source, sunk = sink_concats(source, set(invariant), set(static), rules)
    source, materialized = materialize_operand_storage(source, invariant, static, rules)
    hoisted, frontier = _classify(source, invariant, static)
    receipt = {
        "schema": SCHEMA,
        "part": part,
        "invariant_inputs": invariant,
        "static_inputs": static,
        "rules": getattr(rules, "identity", None),
        "before_digest": original_source.digest(),
        "sunk_concats": sunk,
        "materialized_storage": materialized,
        "frontier": frontier,
    }
    if not frontier:
        return original_source, {**receipt, "after_digest": original_source.digest(), "original": None}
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
        "order": [node.id for node in original_source.nodes],
        "nodes": [node.record() for node in original_source.nodes if current.get(node.id) != node],
        "constants": [
            {"node_id": b.node_id, "encoding": b.encoding, "data_hex": b.data_hex}
            for b in original_source.constants
            if b.node_id not in present
        ],
        "constant_order": [b.node_id for b in original_source.constants],
        "input_storages": [list(row) for row in original_source.input_storages],
        "outputs": list(original_source.outputs),
        "output_storages": list(original_source.output_storages),
    }
    return result, {**receipt, "after_digest": result.digest(), "original": original}


def frontier_types(source, record):
    """The published frontier (id, type record) in boundary order, for drivers and placement."""
    nodes = {node.id: node for node in source.nodes}
    return [(key, nodes[key].type.record()) for key in record["frontier"]]


def verify_session_hoisting(source, record, rules=None):
    """Rebuild the original request from a part and its receipt and replay the split."""
    fields = {
        "schema",
        "part",
        "invariant_inputs",
        "static_inputs",
        "rules",
        "sunk_concats",
        "materialized_storage",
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
    replayed, expected = split_session(
        original, record["invariant_inputs"], record["static_inputs"], record["part"], rules
    )
    if replayed.digest() != source.digest() or expected != record:
        raise ValueError("session hoisting differs from replay")
    return original
