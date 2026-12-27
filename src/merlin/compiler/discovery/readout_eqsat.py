"""Guarded equality saturation of a finite scaled readout, projected after its f32 multiply."""

from __future__ import annotations

import math
from functools import lru_cache

from xdsl.dialects import arith, builtin, equivalence, func, math as xmath
from xdsl.ir import Block, Region


def _swap(a, b, bounds):
    if "round_even" in (a, b):
        bound = b if a == "round_even" else a
        if round(bounds[bound]) == bounds[bound]:
            return "round_fixed_" + bound
    elif a != b and bounds["lower"] <= bounds["upper"]:
        return "ordered_clamps"
    return None


def readout_graph(lower, upper, seed=("round_even", "lower", "upper")):
    """Match adjacent stages in actual xDSL e-classes and insert the guarded reverse composition.

    Each class has a fixed number of stages. Rewrites preserve this number and the
    multiset of stages, so this three-stage search terminates without a fuel cutoff.
    """
    if sorted(seed) != ["lower", "round_even", "upper"]:
        raise ValueError("expected one rounding operation and both clamps")
    bounds = {"lower": lower, "upper": upper}
    if not all(math.isfinite(v) and builtin.FloatAttr(v, builtin.f32).value.data == v for v in bounds.values()) or lower > upper:
        raise ValueError("expected finite ordered binary32 clamp endpoints")
    entry = Block(arg_types=(builtin.f32,))
    leaf = equivalence.ClassOp(entry.args[0])
    constants = {key: arith.ConstantOp(builtin.FloatAttr(value, builtin.f32)) for key, value in bounds.items()}
    # Hash-cons (operation, child class). Each value has exactly one owning e-class.
    owners = {}
    stages = {}
    classes = [leaf]

    def insert(stage, child, owner=None):
        key = (stage, child)
        if key in owners:
            if owner is not None and owners[key] is not owner:
                raise ValueError("unexpected overlapping readout classes")
            return owners[key], False
        if stage == "round_even":
            op = xmath.RoundEvenOp(child.result)
        else:
            constructor = arith.MaximumfOp if stage == "lower" else arith.MinimumfOp
            op = constructor(child.result, constants[stage].result)
        result, = op.results
        stages[op] = stage
        if owner is None:
            owner = equivalence.ClassOp(result)
            classes.append(owner)
        else:
            owner.set_operands((*owner.operands, result))
        owners[key] = owner
        return owner, True

    root = leaf
    for stage in seed:
        root, _ = insert(stage, root)
    edges = []
    changed = True
    while changed:
        changed = False
        for outer_class in tuple(classes[1:]):
            for outer in tuple(outer_class.operands):
                b = stages[outer.owner]
                inner_class = outer.owner.operands[0].owner
                if inner_class is leaf:
                    continue
                for inner in tuple(inner_class.operands):
                    a = stages[inner.owner]
                    law = _swap(a, b, bounds)
                    if law:
                        prefix = inner.owner.operands[0].owner
                        other, _ = insert(b, prefix)
                        _, added = insert(a, other, outer_class)
                        if added:
                            edges.append({"rule": law, "before": [a, b], "after": [b, a]})
                            changed = True

    # Print in dependency order so the graph also verifies as ordinary SSA.
    graph_block = Block()
    graph_block.add_ops(constants.values())
    emitted = set()

    def emit(group):
        if group in emitted:
            return
        for value in group.operands:
            if group is not leaf:
                emit(value.owner.operands[0].owner)
                graph_block.add_op(value.owner)
        graph_block.add_op(group)
        emitted.add(group)

    emit(root)
    graph_block.add_op(equivalence.YieldOp(root.result))
    graph = equivalence.GraphOp([builtin.f32], Region(graph_block))
    entry.add_ops([graph, func.ReturnOp(graph.outputs[0])])
    module = builtin.ModuleOp([func.FuncOp("finite_readout", ([builtin.f32], [builtin.f32]), Region(entry))])
    module.verify()

    orders = read_orders(module, lower, upper)
    if tuple(seed) not in orders:
        raise ValueError("source missing from readout class")
    return module, orders, edges


def read_orders(module, lower, upper):
    """Decode the actual typed graph used for replay, including its literal endpoints."""
    module.verify()
    function, = module.ops
    arg, = function.args
    graph, ret = function.body.block.ops
    if not isinstance(graph, equivalence.GraphOp) or not isinstance(ret, func.ReturnOp) or tuple(ret.operands) != tuple(graph.results):
        raise ValueError("expected the readout graph result")
    root, = graph.body.block.last_op.operands

    def terms(group):
        if not isinstance(group, equivalence.ClassOp) or group.result.type != builtin.f32:
            raise ValueError("expected a binary32 readout class")
        for value in group.operands:
            if value is arg:
                yield ()
                continue
            op = value.owner
            if op.name == "math.roundeven":
                stage = "round_even"
            elif op.name in {"arith.maximumf", "arith.minimumf"}:
                stage = "lower" if op.name == "arith.maximumf" else "upper"
                bound = op.operands[1].owner
                if not isinstance(bound, arith.ConstantOp) or bound.value.value.data != (lower if stage == "lower" else upper):
                    raise ValueError("clamp differs from the projected endpoint")
            else:
                raise ValueError("unexpected readout stage")
            if (flags := op.properties.get("fastmath")) and flags.data:
                raise ValueError("expected ordinary finite arithmetic")
            for prefix in terms(op.operands[0].owner):
                yield (*prefix, stage)

    return tuple(terms(root.owner))


@lru_cache(maxsize=64)
def reachable_orders(lower, upper):
    """Canonical target readout alternatives; cache only immutable terms, never mutable SSA."""
    _, orders, _ = readout_graph(lower, upper)
    return frozenset(orders)
