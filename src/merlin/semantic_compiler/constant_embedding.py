"""Replace embedding lookups with declared constant indices by exact affine gathers.

An ``embedding_lookup`` copies whole table rows selected by signed-i64 indices.
When every index is a compiler-owned constant, in bounds, and the complete
index tensor is one affine function of the output coordinate, the lookup is
the same row copy as a ``gather`` with that affine read. No arithmetic,
rounding, element order or declared input changes; the index constant stays
declared. Runtime, out-of-range or non-affine indices are left unchanged.
"""

from dataclasses import replace
from itertools import product
from math import prod

from .model import IndexMap, SemanticNode, TensorType, pointwise_identity_maps

SCHEMA = "merlin.constant_index_embedding.v1"


def _affine_rows(indices, shape, rows):
    """Return (coefficients, offset) of an exact in-bounds affine row index, or None."""
    rank = len(shape)
    strides = [prod(shape[axis + 1 :]) for axis in range(rank)]

    def at(point):
        return indices[sum(i * s for i, s in zip(point, strides, strict=True))]

    origin = at((0,) * rank)
    coefficients = tuple(
        at(tuple(int(d == axis) for d in range(rank))) - origin if shape[axis] > 1 else 0 for axis in range(rank)
    )
    for point in product(*(range(n) for n in shape)):
        value = at(point)
        if not 0 <= value < rows or value != origin + sum(c * i for c, i in zip(coefficients, point, strict=True)):
            return None
    return coefficients, origin


def _candidate(node, seen, constants, max_work):
    if node.op != "embedding_lookup" or node.effect != "pure" or len(node.inputs) != 2 or node.index_maps:
        return None
    index, table = (seen[key] for key in node.inputs)
    shape = index.type.shape
    if (
        index.effect != "constant"
        or index.type != TensorType(shape, "i64", "signed-i64")
        or not shape
        or len(table.type.shape) != 2
        or node.type != TensorType((*shape, table.type.shape[1]), table.type.dtype, table.type.numerical_policy)
        or dict(node.attrs).get("index_domain") != "nonnegative-below-table-rows"
        or prod(shape) > max_work
    ):
        return None
    data = bytes.fromhex(constants[index.id].data_hex)
    if len(data) != prod(shape) * 8:
        return None
    indices = [int.from_bytes(data[i : i + 8], "little", signed=True) for i in range(0, len(data), 8)]
    found = _affine_rows(indices, shape, table.type.shape[0])
    if found is None:
        return None
    coefficients, origin = found
    rank = len(shape) + 1
    read = IndexMap(rank, ((*coefficients, 0), (0,) * len(shape) + (1,)), (origin, 0))
    return replace(
        node, op="gather", inputs=(table.id,), attrs=(), index_maps=(read, pointwise_identity_maps(rank, 1)[-1])
    )


def rewrite_constant_embeddings(source, *, max_work=1 << 20):
    """Rewrite admitted lookups; the receipt keeps each original node for replay."""
    if type(max_work) is not int or max_work < 0:
        raise ValueError("constant embedding rewrite needs a nonnegative work budget")
    constants = {binding.node_id: binding for binding in source.constants}
    seen, nodes, rewrites = {}, [], []
    for node in source.nodes:
        rewritten = _candidate(node, seen, constants, max_work)
        if rewritten is not None:
            rewrites.append({"original": node.record()})
            node = rewritten
        seen[node.id] = node
        nodes.append(node)
    result = replace(source, nodes=tuple(nodes)) if rewrites else source
    return result, {
        "schema": SCHEMA,
        "max_work": max_work,
        "before_digest": source.digest(),
        "after_digest": result.digest(),
        "rewrites": rewrites,
    }


def verify_constant_embeddings(source, record):
    """Reconstruct original lookups and replay every precondition and byte."""
    if (
        not isinstance(record, dict)
        or set(record) != {"schema", "max_work", "before_digest", "after_digest", "rewrites"}
        or record["schema"] != SCHEMA
        or record["after_digest"] != source.digest()
        or not isinstance(record["rewrites"], list)
    ):
        raise ValueError("constant embedding receipt has invalid fields or result identity")
    originals = {}
    for row in record["rewrites"]:
        if not isinstance(row, dict) or set(row) != {"original"}:
            raise ValueError("constant embedding receipt has an invalid rewrite")
        node = SemanticNode.from_record(row["original"])
        if node.id in originals or node.op != "embedding_lookup":
            raise ValueError("constant embedding receipt repeats or changes a lookup")
        originals[node.id] = node
    if not set(originals) <= {node.id for node in source.nodes}:
        raise ValueError("constant embedding receipt refers to missing nodes")
    original = replace(source, nodes=tuple(originals.get(node.id, node) for node in source.nodes))
    if original.digest() != record["before_digest"]:
        raise ValueError("constant embedding original source changed")
    replayed, expected = rewrite_constant_embeddings(original, max_work=record["max_work"])
    if replayed.digest() != source.digest() or expected != record:
        raise ValueError("constant embedding derivation differs from replay")
    return original
