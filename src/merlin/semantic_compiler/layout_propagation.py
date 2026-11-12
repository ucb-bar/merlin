"""Propagate pure dimension permutations to their consumers instead of moving data.

A permutation is a ``transpose`` or ``gather`` whose read map is a complete
dimension permutation (no offsets, no broadcast). The pass

1. composes chains of permutations into one and removes identity compositions;
2. sinks a permutation below layout-agnostic consumers: unary pointwise
   operations (identity maps, any dtype change) and target-declared
   equivariant operations; target-declared invariant consumers read the
   unpermuted value directly;
3. lets target-declared consumers absorb the permutation into their operand
   access (for example a contraction operand storage order).

A permutation moves only when every consumer can take it; otherwise it is
materialized once where it stands. Element values are never read or changed:
every rewrite is a pure index remapping. Target knowledge enters only through
``rules`` (``equivariant(node)``, ``invariant(node)``, ``absorb(node, index,
read_map, operand)``); without rules only generic pointwise sinking and chain
composition apply. The receipt keeps original node records and order so
verification reconstructs the source and replays the pass with the same rules.
"""

from dataclasses import replace
from math import prod

from .model import IndexMap, SemanticNode, pointwise_identity_maps

SCHEMA = "merlin.layout_propagation.v1"


def permutation_map(node, operand):
    """Read map of a pure dimension permutation, or None."""
    if (
        node.effect != "pure"
        or node.op not in {"transpose", "gather"}
        or len(node.inputs) != 1
        or node.attrs
        or len(node.index_maps) != 2
    ):
        return None
    read, write = node.index_maps
    rank = len(node.type.shape)
    if (
        write != pointwise_identity_maps(rank, 1)[-1]
        or read.loop_rank != rank
        or any(read.offsets)
        or len(read.coefficients) != rank
        or len(operand.type.shape) != rank
        or (operand.type.dtype, operand.type.numerical_policy) != (node.type.dtype, node.type.numerical_policy)
    ):
        return None
    columns = []
    for row in read.coefficients:
        if set(row) - {0, 1} or sum(row) != 1:
            return None
        columns.append(row.index(1))
    if sorted(columns) != list(range(rank)) or any(
        operand.type.shape[i] != node.type.shape[j] for i, j in enumerate(columns)
    ):
        return None
    return read


def compose(first, second):
    """Read map of ``second`` applied to the output of ``first`` (first reads X)."""
    rank = second.loop_rank
    rows = tuple(
        tuple(sum(a * second.coefficients[k][j] for k, a in enumerate(row)) for j in range(rank))
        for row in first.coefficients
    )
    return IndexMap(rank, rows, (0,) * len(rows))


def _identity(read):
    return read == IndexMap(
        read.loop_rank, pointwise_identity_maps(read.loop_rank, 1)[0].coefficients, (0,) * read.loop_rank
    )


_PROBE_BUDGET = 1 << 22


def _reader(node, operand):
    """Vectorized coordinate function (N x out_rank -> N x operand_rank) for one movement node, or None."""
    import numpy as np

    if (
        node.effect != "pure"
        or len(node.inputs) != 1
        or node.attrs
        or (operand.type.dtype, operand.type.numerical_policy) != (node.type.dtype, node.type.numerical_policy)
    ):
        return None
    shape, source = node.type.shape, operand.type.shape
    if node.op == "reshape" and not node.index_maps and prod(shape) == prod(source):
        strides = np.array([prod(source[i + 1 :]) for i in range(len(source))], dtype=np.int64)
        extents = np.array(source, dtype=np.int64)
        out_strides = np.array([prod(shape[i + 1 :]) for i in range(len(shape))], dtype=np.int64)
        return lambda points: (points @ out_strides)[:, None] // strides[None, :] % extents[None, :]
    if node.op in {"transpose", "gather"} and len(node.index_maps) == 2:
        read, write = node.index_maps
        if write != pointwise_identity_maps(len(shape), 1)[-1] or len(read.coefficients) != len(source):
            return None
        matrix = np.array(read.coefficients, dtype=np.int64).reshape(len(source), len(shape))
        offsets = np.array(read.offsets, dtype=np.int64)
        return lambda points: points @ matrix.T + offsets[None, :]
    return None


def _affine(function, shape, source_shape):
    """Evaluate an index function over its full domain; return an IndexMap if it is affine and in bounds."""
    import numpy as np

    rank = len(shape)
    if prod(shape) > _PROBE_BUDGET:
        return None
    points = np.indices(shape, dtype=np.int64).reshape(rank, -1).T
    values = function(points)
    origin = function(np.zeros((1, rank), dtype=np.int64))[0]
    columns = []
    for axis in range(rank):
        if shape[axis] > 1:
            unit = np.zeros((1, rank), dtype=np.int64)
            unit[0, axis] = 1
            columns.append(function(unit)[0] - origin)
        else:
            columns.append(np.zeros(len(origin), dtype=np.int64))
    rows = [[int(column[d]) for column in columns] for d in range(len(origin))]
    # Extent-one axes carry no index; pair zero rows of extent-one source dims
    # with unused extent-one output axes so pure permutations stay recognizable.
    used = {j for row in rows for j, value in enumerate(row) if value}
    spare = [j for j in range(rank) if shape[j] == 1 and j not in used]
    for d, row in enumerate(rows):
        if not any(row) and source_shape[d] == 1 and origin[d] == 0 and spare:
            row[spare.pop(0)] = 1
    mapping = IndexMap(rank, tuple(tuple(row) for row in rows), tuple(int(v) for v in origin))
    predicted = points @ np.array(rows, dtype=np.int64).reshape(len(origin), rank).T + origin[None, :]
    bounds = np.array(source_shape, dtype=np.int64)[None, :]
    if not np.array_equal(values, predicted) or (values < 0).any() or (values >= bounds).any():
        return None
    return mapping


def _pointwise_unary(node):
    rank = len(node.type.shape)
    return (
        node.effect == "pure"
        and len(node.inputs) == 1
        and rank > 0
        and node.index_maps == pointwise_identity_maps(rank, 1)
    )


class _Nodes(dict):
    """Node table that invalidates the owner's reader index on every mutation."""

    def __init__(self, owner, items):
        super().__init__(items)
        self.owner = owner

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.owner.readers = None

    def __delitem__(self, key):
        super().__delitem__(key)
        self.owner.readers = None


class _Graph:
    def __init__(self, source):
        self.order = [node.id for node in source.nodes]
        self.readers = None
        self.nodes = _Nodes(self, {node.id: node for node in source.nodes})
        self.outputs = set(source.outputs)
        self.serial = 0
        self.refused = {}
        self.materialized = set()

    def users(self, key):
        if self.readers is None:
            self.readers = {}
            for item in self.order:
                for operand in dict.fromkeys(self.nodes[item].inputs):
                    self.readers.setdefault(operand, []).append(item)
        return [self.nodes[item] for item in self.readers.get(key, ())]

    def fresh(self, base):
        while True:
            self.serial += 1
            key = f"{base}_lp{self.serial}"
            if key not in self.nodes:
                return key

    def insert_before(self, anchor, node):
        self.order.insert(self.order.index(anchor), node.id)
        self.nodes[node.id] = node

    def remove(self, key):
        self.order.remove(key)
        del self.nodes[key]
        self.readers = None

    def replace_uses(self, old, new):
        for key in self.order:
            node = self.nodes[key]
            if old in node.inputs:
                self.nodes[key] = replace(node, inputs=tuple(new if item == old else item for item in node.inputs))
        if old in self.outputs:
            raise ValueError("layout propagation cannot alias an ordered output")


_CHAIN_DEPTH = 6


def _compose_movement(graph, key, node, operand):
    """Compose a movement node with its chain of movement ancestors into one affine read.

    Pairwise compositions through a flattening reshape are often not affine
    although the whole chain is (for example NCHW -> flatten -> transpose).
    The deepest ancestor (up to six steps) whose composed index function is
    exactly affine and in bounds over the full domain is chosen. Identity
    results alias that ancestor; other results become one gather.
    """
    outer = _reader(node, operand)
    if outer is None:
        return False
    function, chain, current, best = outer, [], operand, None
    for _ in range(_CHAIN_DEPTH):
        if not current.inputs or current.effect != "pure":
            break
        root = graph.nodes[current.inputs[0]]
        inner = _reader(current, root)
        if inner is None:
            break
        function = (lambda first, second: lambda points: second(first(points)))(function, inner)
        chain.append(current)
        if not (node.op == "reshape" and len(chain) == 1 and current.op == "reshape"):
            mapping = _affine(function, node.type.shape, root.type.shape)
            if mapping is not None:
                best = (root, mapping, list(chain))
        current = root
    if best is None:
        return False
    root, mapping, chain = best
    rank = len(node.type.shape)
    if (
        node.type == root.type
        and mapping == IndexMap(rank, pointwise_identity_maps(rank, 1)[0].coefficients, (0,) * rank)
        and key not in graph.outputs
    ):
        graph.replace_uses(key, root.id)
        graph.remove(key)
    else:
        graph.nodes[key] = replace(
            node, op="gather", inputs=(root.id,), attrs=(), index_maps=(mapping, pointwise_identity_maps(rank, 1)[-1])
        )
    for skipped in chain:
        if skipped.id in graph.nodes and skipped.id not in graph.outputs and not graph.users(skipped.id):
            graph.remove(skipped.id)
    return True


def _compose_chains(graph):
    changed = False
    for key in list(graph.order):
        node = graph.nodes.get(key)
        if node is None or not node.inputs:
            continue
        operand = graph.nodes[node.inputs[0]]
        read = permutation_map(node, operand)
        inner = permutation_map(operand, graph.nodes[operand.inputs[0]]) if operand.inputs else None
        if read is None or inner is None:
            continue
        root = graph.nodes[operand.inputs[0]]
        combined = compose(inner, read)
        if _identity(combined) and root.type == node.type and key not in graph.outputs:
            graph.replace_uses(key, root.id)
            graph.remove(key)
        else:
            graph.nodes[key] = replace(
                node, op="transpose", inputs=(root.id,), index_maps=(combined, node.index_maps[1])
            )
        # The skipped inner permutation is removed once nothing reads it.
        if operand.id in graph.nodes and operand.id not in graph.outputs and not graph.users(operand.id):
            graph.remove(operand.id)
        changed = True
    return changed


def _compose_movements(graph):
    """General affine composition, tried only after permutations can no longer move."""
    for key in list(graph.order):
        node = graph.nodes.get(key)
        if node is None or not node.inputs:
            continue
        operand = graph.nodes[node.inputs[0]]
        if graph.refused.get(key) == (node, operand):
            continue
        if _compose_movement(graph, key, node, operand):
            return True
        graph.refused[key] = (node, operand)
    return False


def _plan(graph, key, read, operand, rules):
    """Actions moving permutation ``key`` (of ``operand``) into every consumer, or None.

    A permutation moves only if every transitive consumer finally absorbs it
    or is invariant to it, so it is never duplicated or materialized later.
    """
    users = graph.users(key)
    if key in graph.outputs or not users:
        return None
    actions = []
    for user in users:
        positions = [i for i, item in enumerate(user.inputs) if item == key]
        if len(positions) != 1:
            return None
        if len(user.inputs) == 1 and (_pointwise_unary(user) or rules is not None and rules.equivariant(user)):
            rank = len(operand.type.shape)
            lifted = replace(
                user,
                id=graph.fresh(user.id),
                inputs=(operand.id,),
                type=replace(user.type, shape=operand.type.shape),
                index_maps=pointwise_identity_maps(rank, 1) if user.index_maps else (),
            )
            below = _plan(graph, user.id, read, lifted, rules)
            if below is None:
                return None
            actions.append(("sink", user, lifted, below))
        elif len(user.inputs) == 1 and rules is not None and rules.invariant(user):
            actions.append(("invariant", user, replace(user, inputs=(operand.id,)), None))
        else:
            absorbed = rules.absorb(user, positions[0], read, operand) if rules is not None else None
            residual = None
            if isinstance(absorbed, tuple):
                # Partial absorption: the consumer takes part of the permutation and
                # the residual (a target-preferred layout) is materialized once.
                absorbed, residual = absorbed
                if residual is not None and _identity(residual):
                    residual = None
            if absorbed is None or absorbed.id != user.id or absorbed.inputs[positions[0]] != operand.id:
                return None
            if residual is not None:
                if permutation_map(_materialized(operand, residual, "probe"), operand) is None:
                    return None
                node = _materialized(operand, residual, graph.fresh(operand.id))
                inputs = list(absorbed.inputs)
                inputs[positions[0]] = node.id
                actions.append(("absorb_residual", user, replace(absorbed, inputs=tuple(inputs)), node))
                continue
            actions.append(("absorb", user, absorbed, None))
    return actions


def _materialized(operand, read, key):
    """Pure permutation of ``operand`` with read map ``read`` (operand dim i <- output dim)."""
    rank = len(operand.type.shape)
    shape = [0] * rank
    for i, row in enumerate(read.coefficients):
        shape[row.index(1)] = operand.type.shape[i]
    return SemanticNode(
        key,
        "transpose",
        (operand.id,),
        replace(operand.type, shape=tuple(shape)),
        index_maps=(read, pointwise_identity_maps(rank, 1)[-1]),
    )


def _apply(graph, key, actions):
    for kind, user, rewritten, below in actions:
        if kind == "sink":
            graph.insert_before(user.id, rewritten)
            _apply(graph, user.id, below)
        elif kind == "absorb_residual":
            graph.insert_before(user.id, below)
            graph.materialized.add(below.id)
            graph.nodes[user.id] = rewritten
        else:
            graph.nodes[user.id] = rewritten
    graph.remove(key)


def _sink(graph, rules):
    for key in list(graph.order):
        node = graph.nodes.get(key)
        if node is None or not node.inputs or key in graph.materialized:
            continue
        root = graph.nodes[node.inputs[0]]
        read = permutation_map(node, root)
        if read is None:
            continue
        actions = _plan(graph, key, read, root, rules)
        if actions is not None:
            _apply(graph, key, actions)
            return True
    return False


def propagate_layouts(source, rules=None, *, max_steps=100000):
    """Return (rewritten source, receipt); unchanged when nothing applies."""
    if source.physical_extents or source.boundary_layouts or source.output_layouts:
        raise ValueError("layout propagation requires logical source values")
    graph = _Graph(source)
    steps = 0
    # Permutation composition and sinking take priority: a general affine
    # composition could otherwise fold a movable permutation into a gather.
    while steps < max_steps and (_compose_chains(graph) or _sink(graph, rules) or _compose_movements(graph)):
        steps += 1
    if steps >= max_steps:
        raise ValueError("layout propagation did not reach a fixed point")
    nodes = tuple(graph.nodes[key] for key in graph.order)
    result = replace(source, nodes=nodes) if nodes != source.nodes else source
    originals = {node.id: node for node in source.nodes}
    changed = [
        originals[key].record() for key in originals if key not in graph.nodes or graph.nodes[key] != originals[key]
    ]
    return result, {
        "schema": SCHEMA,
        "rules": getattr(rules, "identity", None),
        "before_digest": source.digest(),
        "after_digest": result.digest(),
        "original_order": [node.id for node in source.nodes] if changed else [],
        "original_nodes": changed,
        "steps": steps,
    }


def verify_layout_propagation(source, record, rules=None):
    """Reconstruct the original source and replay the propagation."""
    if (
        not isinstance(record, dict)
        or set(record)
        != {"schema", "rules", "before_digest", "after_digest", "original_order", "original_nodes", "steps"}
        or record["schema"] != SCHEMA
        or record["after_digest"] != source.digest()
        or record["rules"] != getattr(rules, "identity", None)
    ):
        raise ValueError("layout propagation receipt has invalid fields, rules or result identity")
    originals = {}
    for row in record["original_nodes"]:
        node = SemanticNode.from_record(row)
        if node.id in originals:
            raise ValueError("layout propagation receipt repeats a node")
        originals[node.id] = node
    current = {node.id: node for node in source.nodes}
    if record["original_order"]:
        try:
            nodes = tuple(originals[key] if key in originals else current[key] for key in record["original_order"])
        except KeyError as error:
            raise ValueError("layout propagation receipt refers to a missing node") from error
        original = replace(source, nodes=nodes)
    else:
        original = source
    if original.digest() != record["before_digest"]:
        raise ValueError("layout propagation original source changed")
    replayed, expected = propagate_layouts(original, rules)
    if replayed.digest() != source.digest() or expected != record:
        raise ValueError("layout propagation differs from replay")
    return original
