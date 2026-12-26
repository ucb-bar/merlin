"""What stands between the compute steps of a lowered program, and how much of the memories of a design it needs at once."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from math import prod

from merlin.contracts.isa.computations import COMPUTATIONS, CONTRACTIONS, MOVEMENT

from .moves import LOWERED
from .scope import MOVING, outside

MOVEMENTS = {name for name, row in COMPUTATIONS.items() if row.group == MOVEMENT} - {"copy", "iota"}
WIDENING = {"cast", "bitcast", "dequantize"}


@dataclass(frozen=True)
class Node:
    """An operation of a lowered program. ``reads`` has the operations that each tensor comes from, -1 - i for input i and none for a
    constant, ``sizes`` their numbers of elements, ``size`` and ``bits`` the number and width of the elements of the result."""
    steps: tuple
    reads: tuple
    sizes: tuple
    size: int
    bits: int


def graph(main):
    """The operations of a lowered function that do something, and at the end one without steps that reads the results."""
    from xdsl.dialects.builtin import TensorType
    from xdsl.ir import BlockArgument

    from merlin.compiler.discovery.steps import number, operation_steps

    found, origin, done = [], {value: {-1 - i} for i, value in enumerate(main.body.block.args)}, set()

    def outer(value):
        block = value.block if isinstance(value, BlockArgument) else value.owner.parent
        return block is main.body.block and isinstance(value.type, TensorType) and (
            isinstance(value, BlockArgument) or value.owner.name != "tensor.empty")

    for op in main.body.block.ops:
        read = [value for value in dict.fromkeys((*op.operands, *(one for inner in op.walk() for one in inner.operands))) if outer(value)]
        places = tuple(frozenset() if number(value) is not None else frozenset(origin.get(value, ())) for value in read)
        own = operation_steps(op, done)
        if {step["computation"] for step in own} <= WIDENING:
            origin |= dict.fromkeys(op.results, frozenset().union(*places))
        else:
            kind = op.results[0].type
            tensor = isinstance(kind, TensorType)
            found.append(Node(tuple(own), places, tuple(prod(value.type.get_shape()) for value in read),
                              prod(kind.get_shape()) if tensor else 1, (kind.element_type if tensor else kind).bitwidth))
            origin |= dict.fromkeys(op.results, frozenset({len(found) - 1}))
    results = main.body.block.last_op.operands
    return *found, Node((), tuple(frozenset(origin.get(value, ())) for value in results), (), 0, 0)


DEPENDENCIES = ("read after write", "read before and after its copy", "write after read", "moved twice", "moved in two ways")


def dependencies(nodes, have, whole=()):
    """{movement: the kinds of dependencies that it stands in}, between two compute steps that both run on the device."""
    roles, at, reads, readers = [], [], [], defaultdict(list)
    for i, node in enumerate(nodes):
        names = {step["computation"] for step in node.steps}
        roles.append("host" if outside(node.steps, have, whole) else "compute" if names - MOVING - {"quantize"} else
                     "move" if names & MOVEMENTS else "pass")
        reads.append([frozenset().union(*(at[one] if one >= 0 else {one} for one in places)) for places in node.reads])
        sources = frozenset().union(*reads[i])
        at.append(sources if roles[i] == "pass" else {i})
        for source in sources if roles[i] != "pass" else ():
            readers[source].append(i)
    moves = [i for i, role in enumerate(roles) if role == "move"]
    writes = [i for i in moves if any(step["computation"] == "insert_slice" for step in nodes[i].steps)]

    @cache
    def origins(i):
        """The values that a movement moves, itself or over other movements."""
        direct = frozenset().union(*reads[i])
        return direct.union(*(origins(one) for one in direct if one in moves))

    @cache
    def used(i):
        """The compute steps that read the result of a movement, itself or over other movements."""
        return {one for one in readers[i] if roles[one] == "compute"}.union(*(used(one) for one in readers[i] if one in moves))

    def computing(value):
        return [one for one in readers[value] if roles[one] == "compute"]

    found = defaultdict(set)
    for i in moves:
        if not used(i) or not any(roles[one] == "compute" for one in origins(i) if one >= 0):
            continue
        first, others = min(used(i)), [one for one in moves if one != i and one not in origins(i) and i not in origins(one)]
        kinds = {
            DEPENDENCIES[0]: True,
            DEPENDENCIES[1]: any(min(one) < first < max(one) for value in origins(i) if (one := computing(value))),
            DEPENDENCIES[2]: any(used(one) and (one > i and reads[one][1] & origins(i) or one == i and any(
                reader < i for value in reads[i][1] for reader in computing(value))) for one in writes),
            DEPENDENCIES[3]: any(one in moves for one in (*frozenset().union(*reads[i]), *readers[i])),
            DEPENDENCIES[4]: any(used(i) & used(one) and origins(i) & origins(one) for one in others)}
        names = {LOWERED.get(step["computation"], step["computation"]) for step in nodes[i].steps if step["computation"] in MOVEMENTS}
        for name in names | ({"fill"} if frozenset() in reads[i] else set()):
            found[name] |= {kind for kind, holds in kinds.items() if holds}
    return {name: [kind for kind in DEPENDENCIES if kind in kinds] for name, kinds in sorted(found.items())}


def behind(nodes):
    """{group of computations: the fewest other compute steps between one of them and the first result of a program}"""
    found, far = {}, dict.fromkeys(nodes[-1].reads[0], 0)
    for i in reversed(range(len(nodes))):
        if i in far:
            names = {step["computation"] for step in nodes[i].steps} - MOVING
            for source in frozenset().union(*nodes[i].reads):
                far[source] = min(far.get(source, len(nodes)), far[i] + bool(names))
            for group in {COMPUTATIONS[name].group for name in names}:
                found[group] = min(found.get(group, len(nodes)), far[i])
    return found


def shares(nodes, places, capacity, operand, vector):
    """{memory: (the largest share of it that the operands of one product take, the same for all computed values that are read
    again later)}. ``places`` are the memories of the factors and the result, ``operand`` and ``vector`` the bits of a number."""
    product = dict.fromkeys(capacity, 0)
    for node in nodes:
        if CONTRACTIONS.isdisjoint(step["computation"] for step in node.steps):
            continue
        taken = dict.fromkeys(capacity, 0)
        for size, bits, memories in zip((*node.sizes[:2], node.size), (operand, operand, vector), places, strict=True):
            for memory in memories:
                taken[memory] += size * bits // 8
        product = {memory: max(product[memory], taken[memory]) for memory in capacity}
    last = {source: i for i, node in enumerate(nodes) if node.steps for places in node.reads for source in places}
    alive = max((sum(node.size * min(node.bits, vector) // 8 for i, node in enumerate(nodes) if i <= now <= last.get(i, -1))
                 for now in range(len(nodes))), default=0)
    return {memory: (product[memory] / size, alive / size) for memory, size in capacity.items()}
