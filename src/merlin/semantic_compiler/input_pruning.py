"""Remove declared boundary inputs that no computation or output reads.

Only caller-named candidates are eligible, for example immutable model
parameters bound outside the invocation ABI. Runtime inputs are never removed
implicitly. The receipt keeps each node record and its node and boundary
positions so verification reconstructs the exact original request.
"""

from dataclasses import replace

from .model import SemanticNode

SCHEMA = "merlin.unused_input_pruning.v1"


def prune_unused_inputs(source, candidates):
    """Drop candidate input nodes with no reader and no output use."""
    candidates = sorted(set(candidates))
    if any(not isinstance(key, str) or not key for key in candidates):
        raise ValueError("input pruning candidates must be node identifiers")
    read = {key for node in source.nodes for key in node.inputs} | set(source.outputs)
    eligible = set(candidates) - read
    storages = [key for key, _ in source.input_storages]
    removed = []
    for position, node in enumerate(source.nodes):
        if node.id in eligible and node.effect == "input":
            if any(key == node.id for key, _ in (*source.physical_extents, *source.boundary_layouts)):
                raise ValueError("input pruning requires logical boundary inputs")
            index = storages.index(node.id)
            removed.append(
                {
                    "position": position,
                    "storage_position": index,
                    "storage": source.input_storages[index][1],
                    "node": node.record(),
                }
            )
    if removed:
        dropped = {row["node"]["id"] for row in removed}
        result = replace(
            source,
            nodes=tuple(node for node in source.nodes if node.id not in dropped),
            input_storages=tuple(row for row in source.input_storages if row[0] not in dropped),
        )
    else:
        result = source
    return result, {
        "schema": SCHEMA,
        "candidates": candidates,
        "before_digest": source.digest(),
        "after_digest": result.digest(),
        "removed": removed,
    }


def verify_unused_input_pruning(source, record):
    """Reinsert removed inputs at their positions and replay the pruning."""
    if (
        not isinstance(record, dict)
        or set(record) != {"schema", "candidates", "before_digest", "after_digest", "removed"}
        or record["schema"] != SCHEMA
        or record["after_digest"] != source.digest()
        or not isinstance(record["candidates"], list)
        or not isinstance(record["removed"], list)
    ):
        raise ValueError("input pruning receipt has invalid fields or result identity")
    nodes, storages = list(source.nodes), list(source.input_storages)
    for row in sorted(record["removed"], key=lambda item: item.get("position", -1) if isinstance(item, dict) else -1):
        if not isinstance(row, dict) or set(row) != {"position", "storage_position", "storage", "node"}:
            raise ValueError("input pruning receipt has an invalid removal")
        node = SemanticNode.from_record(row["node"])
        position, index = row["position"], row["storage_position"]
        if (
            node.effect != "input"
            or type(position) is not int
            or type(index) is not int
            or not 0 <= position <= len(nodes)
            or not isinstance(row["storage"], str)
        ):
            raise ValueError("input pruning receipt has an invalid input or position")
        nodes.insert(position, node)
    for row in sorted(record["removed"], key=lambda item: item["storage_position"]):
        if not 0 <= row["storage_position"] <= len(storages):
            raise ValueError("input pruning receipt has an invalid boundary position")
        storages.insert(row["storage_position"], (row["node"]["id"], row["storage"]))
    original = replace(source, nodes=tuple(nodes), input_storages=tuple(storages))
    if original.digest() != record["before_digest"]:
        raise ValueError("input pruning original source changed")
    replayed, expected = prune_unused_inputs(original, record["candidates"])
    if replayed.digest() != source.digest() or expected != record:
        raise ValueError("input pruning derivation differs from replay")
    return original
