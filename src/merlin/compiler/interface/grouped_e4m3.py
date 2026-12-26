"""Check a paired BF16 group reduction and E4M3 pack in standard MLIR."""

from dataclasses import dataclass
from itertools import islice

from xdsl.dialects import arith, func
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir import Block, Operation, SSAValue

from merlin.compiler.frontend.ir import same_typed_graph
from merlin.compiler.interface import InterfaceError
from merlin.compiler.lower.quant.grouped_e4m3 import emit


@dataclass(frozen=True)
class GroupedE4M3:
    source: SSAValue
    codes: SSAValue
    exponent: SSAValue
    rule: str
    operations: tuple[Operation, ...]


MAX_OPERATIONS = 192


def _dependency_body(source, results):
    """Order the slice by SSA dependencies. Intern shared top-level literals."""
    graph = Block(arg_types=[source.type])
    values = {source: graph.args[0]}
    literals, operations = {}, []
    scope = results[0].owner.parent_block()
    budget = MAX_OPERATIONS

    def visit(value):
        nonlocal budget
        if value in values:
            return values[value]
        owner = value.owner
        if (not isinstance(owner, Operation) or owner.parent_block() is not scope
                or len(owner.results) != 1 or owner.successors or not budget):
            raise InterfaceError("grouped E4M3 requires a bounded local graph with one input")
        nested = tuple(islice(owner.walk(), budget + 1))
        if len(nested) > budget:
            raise InterfaceError("grouped E4M3 exceeds the operation proof budget")
        budget -= len(nested)
        for operand in owner.operands:
            visit(operand)

        for op in nested:
            if any(operand not in values and not owner.is_ancestor(operand.owner) for operand in op.operands):
                raise InterfaceError("grouped E4M3 has an external scalar capture")
        clone = owner.clone(values)
        for op in clone.walk():
            op.attributes = {key: attr for key, attr in op.attributes.items() if not key.startswith("prov.")}
        operations.append(owner)
        if isinstance(clone, arith.ConstantOp) and not clone.attributes:
            key = clone.result.type, clone.value
            literal = literals.setdefault(key, clone.result)
            if literal is not clone.result:
                values[value] = literal
                return literal
        graph.add_op(clone)
        return values[value]

    graph.add_op(func.ReturnOp(*(visit(result) for result in results)))
    return graph, tuple(operations)


def match(codes: SSAValue, exponent: SSAValue, *, rules=("ref", "nc")) -> GroupedE4M3:
    """Prove both outputs have the authored arithmetic and share a single reduction.

    The caller identifies the result ports by their meaning. Source ordering,
    duplicate identical literals and provenance attributes do not affect the proof.
    """
    pack = codes.owner
    if not isinstance(pack, GenericOp) or len(pack.inputs) != 2 or pack.parent_block() is None:
        raise InterfaceError("grouped E4M3 requires a mapped pack with one data and one scale input")
    source = pack.inputs[0]
    actual, operations = _dependency_body(source, (codes, exponent))
    for rule in rules:
        graph = Block(arg_types=[source.type])
        try:
            expected_ops, expected_results = emit(graph.args[0], rule=rule)
        except ValueError as error:
            raise InterfaceError(str(error)) from error
        graph.add_ops(expected_ops)
        expected, _ = _dependency_body(graph.args[0], expected_results)
        if same_typed_graph(actual, expected):
            return GroupedE4M3(source, codes, exponent, rule, operations)
    raise InterfaceError("grouped E4M3 codes and exponent differ from the declared reduction and pack")
