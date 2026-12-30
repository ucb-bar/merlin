"""The boundary between host code and a placed computation.

A placed program is standard MLIR: each device dispatch is a call to a private function
(``merlin.compiler.placement.outlined``). The modules here write and read the bodies of
those functions: products and windows (``structured``), bound tiles (``tiles``), lane
operations (``elementwise``) and moves (``moves``).
"""

from __future__ import annotations

from typing import Any


class InterfaceError(ValueError):
    """A program that breaks the rules of a placed computation."""


def _shape(value_type: Any) -> tuple[int, ...]:
    return tuple(value_type.get_shape())


def _element(value_type: Any) -> str:
    return str(value_type.get_element_type())


def _check_matmul_signature(operands, results) -> None:
    if len(operands) not in (2, 3) or len(results) != 1:
        raise InterfaceError("matmul takes lhs, rhs and an optional bias, and has one result")
    lhs, rhs = (_shape(v.type) for v in operands[:2])
    out = results[0].type
    if (len(lhs) not in (2, 3) or len(rhs) != len(lhs) or lhs[:-2] != rhs[:-2] or lhs[-1] != rhs[-2]
            or _shape(out) != (*lhs[:-1], rhs[-1])):
        raise InterfaceError(f"matmul shapes {lhs} x {rhs} -> {_shape(out)}")
    if [_element(v.type) for v in operands[:2]] != ["i8", "i8"] or _element(out) != "i32":
        raise InterfaceError("matmul is i8 x i8 -> i32")
    if len(operands) == 3 and (_element(operands[2].type) != "i32" or _shape(operands[2].type) != (rhs[-1],)):
        raise InterfaceError("a matmul bias is i32, one per column")


def _check_tensor_body(block, *, allow_scalar_loops=False):
    from xdsl.dialects.builtin import MemRefType, TensorType
    from xdsl.dialects.linalg.abstract_ops import LinalgStructuredOperation
    from xdsl.dialects.linalg.ops import ReduceOp
    from xdsl.ir import BlockArgument
    from xdsl.traits import is_side_effect_free

    # xDSL does not yet attach memory-effect traits to these two scalar ops.
    pure_without_traits = {"arith.extsi", "arith.extui", "linalg.yield"}
    dialects = ("linalg.", "tensor.", "arith.", "math.")
    if allow_scalar_loops:
        pure_without_traits.update(("arith.extui", "arith.remui", "linalg.index", "scf.yield"))
        dialects += ("scf.",)
    for child in block.walk():
        tensor_only = isinstance(child, LinalgStructuredOperation) and child.outputs and all(
            isinstance(value.type, TensorType) for value in child.outputs
        ) and not any(isinstance(value.type, MemRefType) for value in child.inputs) or (
            isinstance(child, ReduceOp) and child.results
            and all(isinstance(value.type, TensorType) for value in (*child.operands, *child.results)))
        if child is not block.last_op and (
            not child.name.startswith(dialects)
            or not (tensor_only or child.name in pure_without_traits or is_side_effect_free(child)
                    or allow_scalar_loops and child.name == "scf.for")
        ):
            raise InterfaceError(f"{child.name} is not a pure structured dispatch operation")
        for value in child.operands:
            owner = value.owner
            if isinstance(value, BlockArgument):
                in_scope = block.is_ancestor(owner) and owner.is_ancestor(child)
            else:
                scope = owner.parent_block()
                reader = child
                while reader is not None and reader.parent_block() is not scope:
                    reader = reader.parent_op()
                in_scope = (scope is not None and block.is_ancestor(scope) and reader is not None
                            and owner is not reader and owner.is_before_in_block(reader))
            if not in_scope:
                raise InterfaceError(f"{child.name} reads a value outside its dispatch scope")


__all__ = ["InterfaceError"]
