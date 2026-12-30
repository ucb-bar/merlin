"""Bounded equality saturation over pure indexed tensor expressions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from time import monotonic
from typing import Any

from merlin.contracts.indexed import Equation, Operation
from merlin.contracts.kernels import Kernel, identity

from .egraph import IndexedGraph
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


def _reduction_order(eq: Equation) -> tuple[int, ...]:
    """Return interchangeable reduction dimensions in the input's coordinate system."""
    value = eq.value
    if (not isinstance(value, Operation) or len(value.reductions) < 2
            or eq.numerical_policy != "exact" or eq.input_policies != ("exact",)):
        return ()
    source, = eq.inputs
    result = eq.output.tensor
    if eq.op in ("min", "max"):
        if source.dtype != result.dtype or source.dtype not in ("int8", "int32"):
            return ()
    elif eq.op == "sum":
        # Bound every partial sum, independent of the input order.
        terms = prod(a.extent for a in value.reductions)
        if (source.dtype, result.dtype) != ("int8", "int32") or terms * 128 >= 2**31:
            return ()
    else:
        return ()
    axes = value.arguments[0].projection()
    if axes is None or len(set(axes)) != len(axes):
        return ()
    return tuple(axes.index(a) for a in value.reductions)


def _compose(read: IndexMap, domain: IndexMap) -> IndexMap:
    """Substitute a consumer's index expressions into a producer's read map."""
    def dot(row: tuple[int, ...], column: tuple[int, ...]) -> int:
        return sum(a * b for a, b in zip(row, column, strict=True))

    columns = tuple(zip(*domain.coefficients, strict=True))
    return IndexMap(domain.loop_rank,
                    tuple(tuple(dot(row, c) for c in columns) for row in read.coefficients),
                    tuple(offset + dot(row, domain.offsets)
                          for row, offset in zip(read.coefficients, read.offsets, strict=True)))


class _Search:
    """Guarded tensor rules and a bounded driver for xDSL EqSat."""

    def __init__(self, budget: Budget) -> None:
        self.deadline = monotonic() + budget.milliseconds / 1000
        self.budget = budget
        self.checks = 0
        self.terms: list[SemanticNode] = []
        self.graph = IndexedGraph()
        self.sources: dict[str, int] = {}

    def check(self) -> None:
        if monotonic() >= self.deadline:
            raise _Limit("milliseconds")
        if self.checks >= self.budget.checks:
            raise _Limit("checks")
        self.checks += 1

    def insert(self, node: SemanticNode, *, source: bool = False) -> int:
        self.check()
        index = self.graph.add(node, tuple(self.sources[x] for x in node.inputs), source=source, limit=self.budget.nodes)
        if index is None:
            raise _Limit("nodes")
        if index == len(self.terms):
            self.terms.append(node)
        return index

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

    def reduction_orders(self, eq: Equation, kernels: tuple[Kernel, ...]) -> None:
        """Try only orders requested by the machine. Never permute result axes."""
        order = _reduction_order(eq)
        if not order or not isinstance(eq.value, Operation):
            return
        axes = dict(zip(order, eq.value.reductions, strict=True))
        tried = {order}
        for kernel in kernels:
            self.check()
            target = kernel.equation
            if target.op != eq.op:
                continue
            requested = _reduction_order(target)
            if requested in tried or set(requested) != axes.keys():
                continue
            tried.add(requested)
            value = replace(eq.value, reductions=tuple(axes[i] for i in requested))
            variant = replace(eq, value=value).node()
            self.graph.union(self.sources[variant.id], self.insert(variant), "exact_integer_reduction_order")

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
        self.graph.union(i, self.insert(dot), "exact_widening_product_sum")

    def step(self) -> bool:
        before = len(self.graph.proofs)
        for i, node in enumerate(tuple(self.terms)):
            self.check()
            if node.effect != "pure":
                continue
            args = [self.terms[self.sources[x]] for x in node.inputs]
            if node.op == "identity" and args[0].type == node.type:
                self.graph.union(i, self.sources[node.inputs[0]], "identity_view")
            if not all(n.type.dtype in {"int8", "int16", "int32", "int64"}
                       and n.type.numerical_policy in {"exact", "wrap"} for n in (*args, node)):
                continue
            if node.op == "sum":
                for j in self.graph.members(self.sources[node.inputs[0]]):
                    self.check()
                    if self.terms[j].op == "mul":
                        self.absorb_product(i, node, self.terms[j])
            if node.op in {"add", "mul", "sum_product"}:
                left, right, out = node.index_maps
                swap = replace(node, inputs=node.inputs[::-1], index_maps=(right, left, out))
                self.graph.union(i, self.insert(swap), "integer_operand_exchange")
            if node.op == "max_zero" and args[0].type == node.type and node.type.shape:
                maps = pointwise_identity_maps(len(node.type.shape), 1)
                for j in self.graph.members(self.sources[node.inputs[0]]):
                    self.check()
                    inner = self.terms[j]
                    if inner.op == "max_zero" and node.index_maps == maps == inner.index_maps:
                        self.graph.union(i, j, "idempotent_integer_relu")
                        break
        self.graph.repair_classes()
        return len(self.graph.proofs) != before


def saturate(equations: tuple[Equation, ...], kernels: tuple[Kernel, ...],
             budget: Budget = Budget(), *, include_graph: bool = False) -> dict[str, Any]:
    """Return alternatives with proof edges. No rule changes rounding."""
    search = _Search(budget)
    graph = search.graph
    matches: list[dict[str, Any]] = []
    reason = None
    rounds = 0
    try:
        for eq in equations:
            search.source(eq)
        for eq in equations:
            search.reduction_orders(eq, kernels)
        for rounds in range(1, budget.iterations + 1):
            if not search.step():
                break
        else:
            reason = "iterations"
        descriptors = []
        for kernel in kernels:
            search.check()
            descriptors.append((kernel, kernel.descriptor(), identity(kernel.equation)))
        for i, term in enumerate(search.terms):
            if term.effect != "pure":
                continue
            inputs = tuple(search.terms[search.sources[x]] for x in term.inputs)
            for kernel, descriptor, digest in descriptors:
                search.check()
                if not descriptor.accepts(term, inputs):
                    continue
                # Repeated inputs constrain which SSA values may feed the ports.
                bound: dict[str, int] = {}
                for tensor, value in zip(kernel.equation.inputs, term.inputs, strict=True):
                    root = graph.root(search.sources[value])
                    if bound.setdefault(tensor.name, root) != root:
                        break
                else:
                    matches.append({"site": term.id, "term": i, "mapping": kernel.name,
                                    "operation": term.op, "equation_sha256": digest,
                                    "inputs": list(term.inputs), "instruction": kernel.instruction})
    except _Limit as error:
        reason = str(error)
    return {**({"egraph_mlir": graph.finish(search.sources)} if include_graph else {}),
            "schema": "merlin.indexed_equivalence.v1", "engine": "xdsl.eqsat", "complete": reason is None, "limit": reason,
            "iterations": rounds, "checks": search.checks, "budget": vars(budget).copy(),
            "nodes": [dict(n.record(), eclass=graph.root(i)) for i, n in enumerate(search.terms)],
            "values": {key: graph.root(i) for key, i in search.sources.items()},
            "equalities": graph.proofs, "matches": matches}
