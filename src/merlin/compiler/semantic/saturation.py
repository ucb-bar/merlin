"""Bounded equality saturation over pure indexed tensor expressions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import monotonic
from typing import Any

from merlin.contracts.indexed import Equation
from merlin.contracts.kernels import Kernel, identity

from .model import IndexMap, SemanticNode, pointwise_identity_maps


@dataclass(frozen=True)
class Budget:
    nodes: int = 2048
    iterations: int = 12
    checks: int = 16384
    milliseconds: int = 1000

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 1 for n in vars(self).values()):
            raise ValueError("search bounds must be positive integers")


class _Limit(Exception):
    pass


def _compose(read: IndexMap, domain: IndexMap) -> IndexMap:
    """Substitute a consumer's index expressions into a producer's read map."""
    def dot(row: tuple[int, ...], column: tuple[int, ...]) -> int:
        return sum(a * b for a, b in zip(row, column, strict=True))

    columns = tuple(zip(*domain.coefficients, strict=True))
    return IndexMap(domain.loop_rank,
                    tuple(tuple(dot(row, c) for c in columns) for row in read.coefficients),
                    tuple(offset + dot(row, domain.offsets)
                          for row, offset in zip(read.coefficients, read.offsets, strict=True)))


class _Graph:
    """Hash-cons typed terms modulo equivalent children. Input identity is observable."""

    def __init__(self, budget: Budget) -> None:
        self.deadline = monotonic() + budget.milliseconds / 1000
        self.budget = budget
        self.checks = 0
        self.terms: list[SemanticNode] = []
        self.parent: list[int] = []
        self.keys: dict[tuple[Any, ...], int] = {}
        self.sources: dict[str, int] = {}
        self.proofs: list[dict[str, Any]] = []

    def check(self) -> None:
        if monotonic() >= self.deadline:
            raise _Limit("milliseconds")
        if self.checks >= self.budget.checks:
            raise _Limit("checks")
        self.checks += 1

    def root(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def key(self, node: SemanticNode) -> tuple[Any, ...]:
        if node.effect == "input":
            return ("input", node.id, node.type)
        return (node.semantic_key(), *(self.root(self.sources[x]) for x in node.inputs))

    def insert(self, node: SemanticNode, *, source: bool = False) -> int:
        self.check()
        key = self.key(node)
        # Preserve individual SSA sites even when congruence will merge their classes.
        if not source and key in self.keys:
            return self.keys[key]
        index = len(self.terms)
        if index >= self.budget.nodes:
            raise _Limit("nodes")
        self.terms.append(node)
        self.parent.append(index)
        self.keys[key] = index
        return index

    def union(self, i: int, j: int, rule: str) -> None:
        a, b = self.root(i), self.root(j)
        if a != b:
            if self.terms[a].type != self.terms[b].type:
                raise ValueError("rewrite changed shape, dtype or numerical policy")
            self.parent[max(a, b)] = min(a, b)
            self.proofs.append({"rule": rule, "terms": [i, j]})

    def source(self, eq: Equation) -> None:
        for node in eq.input_nodes():
            if node.id in self.sources:
                if self.terms[self.sources[node.id]].type != node.type:
                    raise ValueError(f"{node.id}: incompatible producer type or policy")
            else:
                self.sources[node.id] = self.insert(node)
        out = eq.node()
        if out.id in self.sources:
            raise ValueError(f"{out.id}: expected fresh SSA result")
        self.sources[out.id] = self.insert(out, source=True)

    def absorb_product(self, i: int, reduction: SemanticNode, product: SemanticNode) -> None:
        """An exact widening multiply can feed the same ordered sum directly."""
        operands = [self.terms[self.sources[x]] for x in product.inputs]
        if (product.type.dtype != "int32" or reduction.type.dtype not in ("int32", "int64")
                or any(n.type.numerical_policy != "exact" for n in (*operands, product, reduction))
                or any(n.type.dtype != "int8" for n in operands)):
            return
        # Every signed byte product lies in [-16256, 16384]. The product's
        # output map is identity by construction of an indexed equation.
        domain, result = reduction.index_maps
        reads = tuple(_compose(m, domain) for m in product.index_maps[:-1])
        dot = replace(reduction, op="sum_product", inputs=product.inputs, index_maps=(*reads, result))
        self.union(i, self.insert(dot), "exact_widening_product_sum")

    def step(self) -> bool:
        before = len(self.proofs)
        for i, node in enumerate(tuple(self.terms)):
            self.check()
            if node.effect != "pure":
                continue
            args = [self.terms[self.sources[x]] for x in node.inputs]
            if node.op == "identity" and args[0].type == node.type:
                self.union(i, self.sources[node.inputs[0]], "identity_view")
            if not all(n.type.dtype in {"int8", "int16", "int32", "int64"}
                       and n.type.numerical_policy in {"exact", "wrap"} for n in (*args, node)):
                continue
            if node.op == "sum" and args[0].op == "mul":
                self.absorb_product(i, node, args[0])
            if node.op in {"add", "mul", "sum_product"}:
                left, right, out = node.index_maps
                swap = replace(node, inputs=node.inputs[::-1], index_maps=(right, left, out))
                self.union(i, self.insert(swap), "integer_operand_exchange")
            if node.op == "max_zero" and args[0].type == node.type and node.type.shape:
                maps = pointwise_identity_maps(len(node.type.shape), 1)
                if args[0].op == "max_zero" and node.index_maps == maps == args[0].index_maps:
                    self.union(i, self.sources[node.inputs[0]], "idempotent_integer_relu")
        self.keys.clear()
        for i, node in enumerate(self.terms):
            self.check()
            other = self.keys.setdefault(self.key(node), i)
            self.union(i, other, "congruence")
        return len(self.proofs) != before


def saturate(equations: tuple[Equation, ...], kernels: tuple[Kernel, ...],
             budget: Budget = Budget()) -> dict[str, Any]:
    """Return alternatives with proof edges. No rule changes rounding or reduction order."""
    graph = _Graph(budget)
    matches: list[dict[str, Any]] = []
    reason = None
    rounds = 0
    try:
        for eq in equations:
            graph.source(eq)
        for rounds in range(1, budget.iterations + 1):
            if not graph.step():
                break
        else:
            reason = "iterations"
        descriptors = []
        for kernel in kernels:
            graph.check()
            descriptors.append((kernel, kernel.descriptor(), identity(kernel.equation)))
        for i, term in enumerate(graph.terms):
            if term.effect != "pure":
                continue
            inputs = tuple(graph.terms[graph.sources[x]] for x in term.inputs)
            for kernel, descriptor, digest in descriptors:
                graph.check()
                if not descriptor.accepts(term, inputs):
                    continue
                # Repeated inputs constrain which SSA values may feed the ports.
                bound: dict[str, int] = {}
                for tensor, value in zip(kernel.equation.inputs, term.inputs, strict=True):
                    root = graph.root(graph.sources[value])
                    if bound.setdefault(tensor.name, root) != root:
                        break
                else:
                    matches.append({"site": term.id, "term": i, "mapping": kernel.name,
                                    "operation": term.op, "equation_sha256": digest,
                                    "inputs": list(term.inputs), "instruction": kernel.instruction})
    except _Limit as error:
        reason = str(error)
    return {"schema": "merlin.indexed_equivalence.v1", "complete": reason is None, "limit": reason,
            "iterations": rounds, "checks": graph.checks, "budget": vars(budget).copy(),
            "nodes": [dict(n.record(), eclass=graph.root(i)) for i, n in enumerate(graph.terms)],
            "values": {key: graph.root(i) for key, i in graph.sources.items()},
            "equalities": graph.proofs, "matches": matches}
