"""Keep BF16-exact values in BF16 through pure movement instead of re-converting them.

Pattern: a BF16-exact F32 value (an explicit ``bf16_to_f32`` widening, or a
producer the target declares BF16-exact) flows only through pure movement
(reshape, transpose, gather, concat, copy, identity) into ``f32_to_bf16``
narrowings. RNE narrowing of a BF16-exact value is the identity on its upper
16 bits, so the same movement on BF16 data yields identical bytes with half
the traffic and no conversion. The rewrite applies only when every consumer
in the movement closure is movement or such a narrowing, so no F32 reader
loses its widened value. Target facts enter only through ``rules``:
``bf16_exact(node)`` and ``narrow(node)`` (the producer emitting BF16 directly).
"""

from dataclasses import replace

from .model import SemanticNode, TensorType, pointwise_identity_maps

SCHEMA = "merlin.representation_folding.v1"
_MOVEMENT = {"reshape", "transpose", "gather", "concat", "copy", "identity"}
_NARROW = (("numeric_semantics", "f32-to-bf16-rne-v1"),)
_WIDEN = (("numeric_semantics", "bf16-to-f32-exact-v1"),)


def _f32(node):
    return node.type.dtype == "f32" and node.type.numerical_policy == "raw-bit-pattern"


def _narrowing(node):
    rank = len(node.type.shape)
    return (
        node.op == "f32_to_bf16"
        and node.effect == "pure"
        and len(node.inputs) == 1
        and node.attrs == _NARROW
        and node.type.dtype == "bf16"
        and node.index_maps in ((), pointwise_identity_maps(rank, 1))
    )


def _widening(node):
    rank = len(node.type.shape)
    return (
        node.op == "bf16_to_f32"
        and node.effect == "pure"
        and len(node.inputs) == 1
        and node.attrs == _WIDEN
        and _f32(node)
        and node.index_maps in ((), pointwise_identity_maps(rank, 1))
    )


def _movement(node):
    return node.op in _MOVEMENT and node.effect == "pure" and _f32(node) and set(dict(node.attrs)) <= {"axis"}


def _closure(nodes, users, narrowing, rules):
    """Movement closure feeding one narrowing; None unless it is closed and BF16-exact."""
    region, producers, pending = set(), set(), [narrowing.inputs[0]]
    while pending:
        key = pending.pop()
        if key in region or key in producers:
            continue
        node = nodes[key]
        if _movement(node):
            region.add(key)
            pending.extend(node.inputs)
        elif _widening(node) or (rules is not None and node.effect == "pure" and _f32(node) and rules.bf16_exact(node)):
            producers.add(key)
        else:
            return None
    # Every reader of a closure value must be movement in the closure or a narrowing.
    for key in region | producers:
        for user in users.get(key, ()):
            if user.id not in region and not _narrowing(user):
                return None
    return region, producers


def fold_representations(source, rules=None):
    """Return (rewritten source, receipt); unchanged when nothing applies."""
    if source.physical_extents or source.boundary_layouts or source.output_layouts:
        raise ValueError("representation folding requires logical source values")
    nodes = {node.id: node for node in source.nodes}
    users = {}
    for node in source.nodes:
        for key in node.inputs:
            users.setdefault(key, []).append(node)
    outputs = set(source.outputs)
    rewritten, aliases = {}, {}
    for node in source.nodes:
        if not _narrowing(node) or node.id in outputs or node.inputs[0] in rewritten or node.inputs[0] in aliases:
            continue
        found = _closure(nodes, users, node, rules)
        if found is None:
            continue
        region, producers = found
        if (region | producers) & outputs:
            continue
        narrowed = {}
        for key in producers:
            producer = nodes[key]
            if _widening(producer):
                narrowed[key] = None  # readers take the BF16 source directly
            else:
                result = rules.narrow(producer)
                if (
                    result is None
                    or result.id != key
                    or result.type != TensorType(producer.type.shape, "bf16", "raw-bit-pattern")
                ):
                    break
                narrowed[key] = result
        else:
            for key, result in narrowed.items():
                if result is None:
                    aliases[key] = nodes[key].inputs[0]
                else:
                    rewritten[key] = result
            for key in region:
                rewritten[key] = replace(nodes[key], type=replace(nodes[key].type, dtype="bf16"))
            for key in region | producers:
                for user in users.get(key, ()):
                    if _narrowing(user):
                        aliases[user.id] = key
    if not rewritten and not aliases:
        return source, {
            "schema": SCHEMA,
            "rules": getattr(rules, "identity", None),
            "before_digest": source.digest(),
            "after_digest": source.digest(),
            "original_nodes": [],
            "original_order": [],
        }

    def resolve(key):
        while key in aliases:
            key = aliases[key]
        return key

    result = []
    for node in source.nodes:
        if node.id in aliases:
            continue
        node = rewritten.get(node.id, node)
        result.append(replace(node, inputs=tuple(resolve(key) for key in node.inputs)))
    folded = replace(source, nodes=tuple(result))
    changed = [
        node.record()
        for node in source.nodes
        if node.id in aliases or node.id in rewritten or any(key in aliases for key in node.inputs)
    ]
    return folded, {
        "schema": SCHEMA,
        "rules": getattr(rules, "identity", None),
        "before_digest": source.digest(),
        "after_digest": folded.digest(),
        "original_nodes": changed,
        "original_order": [node.id for node in source.nodes],
    }


def verify_representation_folding(source, record, rules=None):
    if (
        not isinstance(record, dict)
        or set(record) != {"schema", "rules", "before_digest", "after_digest", "original_nodes", "original_order"}
        or record["schema"] != SCHEMA
        or record["after_digest"] != source.digest()
        or record["rules"] != getattr(rules, "identity", None)
    ):
        raise ValueError("representation folding receipt has invalid fields, rules or result identity")
    originals = {}
    for row in record["original_nodes"]:
        node = SemanticNode.from_record(row)
        originals[node.id] = node
    current = {node.id: node for node in source.nodes}
    if record["original_order"]:
        try:
            nodes = tuple(originals[key] if key in originals else current[key] for key in record["original_order"])
        except KeyError as error:
            raise ValueError("representation folding receipt refers to a missing node") from error
        original = replace(source, nodes=nodes)
    else:
        original = source
    if original.digest() != record["before_digest"]:
        raise ValueError("representation folding original source changed")
    replayed, expected = fold_representations(original, rules)
    if replayed.digest() != source.digest() or expected != record:
        raise ValueError("representation folding differs from replay")
    return original
