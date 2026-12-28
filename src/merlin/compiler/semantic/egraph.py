"""Typed indexed expressions in xDSL's equivalence dialect."""

from __future__ import annotations

from typing import Any

from xdsl.dialects import builtin as b
from xdsl.dialects import equivalence as eq
from xdsl.interpreter import Interpreter
from xdsl.interpreters.eqsat_pdl_interp import EqsatPDLInterpFunctions
from xdsl.interpreters.pdl_interp import PDLInterpFunctions
from xdsl.ir import (
    Block,
    Dialect,
    Operation,
    ParametrizedAttribute,
    Region,
    TypeAttribute,
)
from xdsl.ir.affine import AffineExpr, AffineMap
from xdsl.irdl import (
    IRDLOperation,
    attr_def,
    irdl_attr_definition,
    irdl_op_definition,
    opt_attr_def,
    result_def,
    traits_def,
    var_operand_def,
)
from xdsl.pattern_rewriter import PatternRewriter
from xdsl.traits import Pure
from xdsl.transforms.common_subexpression_elimination import KnownOps

from .model import IndexMap, SemanticNode


@irdl_attr_definition
class Element(ParametrizedAttribute, TypeAttribute):
    name = "indexed.element"
    dtype: b.StringAttr
    policy: b.StringAttr


@irdl_op_definition
class Term(IRDLOperation):
    name = "indexed.term"
    args = var_operand_def(b.TensorType)
    result = result_def(b.TensorType)
    kind = attr_def(b.StringAttr)
    domain = attr_def(b.DictionaryAttr)
    maps = attr_def(b.ArrayAttr[b.AffineMapAttr])
    source = opt_attr_def(b.StringAttr)
    traits = traits_def(Pure())


Indexed = Dialect("indexed", [Term], [Element])


def affine(mapping: IndexMap) -> b.AffineMapAttr:
    results = []
    for row, offset in zip(mapping.coefficients, mapping.offsets, strict=True):
        expr = AffineExpr.constant(offset)
        for axis, coeff in enumerate(row):
            if coeff:
                expr += AffineExpr.dimension(axis) * coeff
        results.append(expr)
    return b.AffineMapAttr(AffineMap(mapping.loop_rank, 0, tuple(results)))


class EqSat(EqsatPDLInterpFunctions):
    """Use xDSL's EqSat interpreter directly so guarded rewrites can run in Python."""

    def __init__(self) -> None:
        super().__init__()
        self.block = Block()
        graph = eq.GraphOp([], Region(self.block))
        self.module = b.ModuleOp([graph])
        self.interpreter = Interpreter(self.module)
        rewriter = PatternRewriter(graph)
        rewriter.operation_modification_handler.append(self.modification_handler)
        PDLInterpFunctions.set_rewriter(self.interpreter, rewriter)

    def intern(self, op: Operation, *, allow_new: bool = True) -> Operation | None:
        """Enter a single-result expression once, using the interpreter's own CSE table."""
        if (old := self.known_ops.get(op)) is not None:
            op.erase()
            return old
        if not allow_new:
            op.erase()
            return None
        result, = op.results
        group = eq.ClassOp(result)
        self.block.add_ops((op, group))
        self.eclass_union_find.add(group)
        self.known_ops[op] = op
        return op

    @staticmethod
    def group(op: Operation) -> eq.ClassOp:
        use = op.results[0].first_use
        assert use and isinstance(use.operation, eq.ClassOp)
        return use.operation

    def merge(self, a: eq.AnyClassOp, b: eq.AnyClassOp) -> bool:
        if not self.eclass_union(self.interpreter, a, b):
            return False
        self.worklist.append(a)
        return True

    def repair_classes(self) -> None:
        if not self.worklist:
            return
        self.rebuild(self.interpreter)
        # Repair can erase a duplicate parent in xDSL 0.80. Retain only live
        # operations before the next round looks up an equivalent expression.
        self.known_ops = KnownOps()
        for op in self.block.ops:
            if not isinstance(op, eq.AnyClassOp):
                self.known_ops[op] = op


class IndexedGraph(EqSat):
    """Keep original SSA occurrences separate from xDSL's canonical operations."""

    def __init__(self) -> None:
        super().__init__()
        self.classes: list[eq.AnyClassOp] = []
        self.term_ids: dict[Operation, int] = {}
        self.indices: dict[eq.AnyClassOp, int] = {}
        self.proofs: list[dict[str, Any]] = []

    def owner(self, i: int) -> eq.AnyClassOp:
        return self.eclass_union_find.find(self.classes[i])

    def root(self, i: int) -> int:
        return self.indices[self.owner(i)]

    def members(self, i: int) -> tuple[int, ...]:
        """Follow the actual e-class, including alternatives reached through rewrites."""
        return tuple(self.term_ids[v.owner] for v in self.owner(i).operands if isinstance(v.owner, Term))

    def add(self, node: SemanticNode, children: tuple[int, ...], *, source: bool, limit: int) -> int | None:
        element = Element(b.StringAttr(node.type.dtype), b.StringAttr(node.type.numerical_policy))
        domain = {k: b.IntAttr(v) for k, v in node.attrs if isinstance(v, int)}
        if len(domain) != len(node.attrs):
            raise ValueError("expected integer extent attributes")
        op = Term(operands=[[self.owner(i).result for i in children]],
                  result_types=[b.TensorType(element, node.type.shape)],
                  attributes={"kind": b.StringAttr(node.op),
                              "source": b.StringAttr(node.id) if node.effect == "input" else None,
                              "domain": b.DictionaryAttr(domain),
                              "maps": b.ArrayAttr(affine(m) for m in node.index_maps)})
        i = len(self.classes)
        canonical = self.intern(op, allow_new=i < limit)
        if canonical is None:
            return None
        group = self.group(canonical)
        if canonical is not op:
            if not source:
                return self.term_ids[canonical]
            if i >= limit:
                return None
            self.proofs.append({"rule": "congruence", "terms": [self.indices[group], i]})
        else:
            self.term_ids[op] = i
            self.indices[group] = i
        self.classes.append(group)
        return i

    def eclass_union(self, interpreter: Interpreter, a: eq.AnyClassOp, b: eq.AnyClassOp,
                     rule: str = "congruence") -> bool:
        """Record both guarded merges and those triggered by xDSL's rebuild."""
        if a.result.type != b.result.type:
            raise ValueError("rewrite changed shape, dtype or numerical policy")
        if not super().eclass_union(interpreter, a, b):
            return False
        self.proofs.append({"rule": rule, "terms": [self.indices[a], self.indices[b]]})
        return True

    def union(self, i: int, j: int, rule: str) -> None:
        if self.eclass_union(self.interpreter, self.classes[i], self.classes[j], rule):
            self.worklist.append(self.classes[i])

    def finish(self, sources: dict[str, int]) -> str:
        """Expose site names on the graph, keeping them out of the CSE key."""
        values = [self.owner(i).result for i in sources.values()]
        self.block.add_op(eq.YieldOp(*values))
        region = self.module.body.block.first_op
        assert isinstance(region, eq.GraphOp)
        graph = eq.GraphOp([v.type for v in values], region.detach_region(0))
        graph.attributes["indexed.sites"] = b.ArrayAttr(b.StringAttr(k) for k in sources)
        graph.attributes["indexed.classes"] = b.ArrayAttr(b.IntAttr(self.root(i)) for i in sources.values())
        module = b.ModuleOp([graph])
        module.verify()
        return str(module) + "\n"
