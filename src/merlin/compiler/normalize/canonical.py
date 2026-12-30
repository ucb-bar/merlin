"""Identity reshapes and slices, products of two literals, and values nothing reads.

``tensor.expand_shape`` and ``tensor.collapse_shape`` are row-major reshapes, so any
pair of them whose result has the type of the first operand is the identity. A
``tensor.extract_slice`` with zero offsets, unit strides and the source's type reads
the whole source.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from xdsl.dialects import arith
from xdsl.dialects.builtin import FloatAttr, TensorType
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.ir import Block, Operation
from xdsl.rewriter import Rewriter
from xdsl.traits import is_side_effect_free

from merlin.verification.reference import storage_dtype

RESHAPES = ("tensor.expand_shape", "tensor.collapse_shape")
#: Operations on tensors without effects: unread results may be erased.
PURE_DIALECTS = ("arith.", "math.", "tensor.", "linalg.")


def _identity_source(op: Operation) -> Any | None:
    if op.name in RESHAPES:
        source = op.operands[0]
        inner = source.owner
        if isinstance(inner, Operation) and inner.name in RESHAPES and inner.operands[0].type == op.results[0].type:
            return inner.operands[0]
    if op.name == "tensor.extract_slice" and op.operands[0].type == op.results[0].type and len(op.operands) == 1:
        offsets = list(op.properties["static_offsets"].get_values())
        strides = list(op.properties["static_strides"].get_values())
        if all(v == 0 for v in offsets) and all(v == 1 for v in strides):
            return op.operands[0]
    return None


def _literal(value) -> Any | None:
    """The scalar constant that every element of ``value`` holds, or None."""
    if isinstance(value.owner, Block):
        nest = value.owner.parent_op()
        if not isinstance(nest, GenericOp) or value.index >= len(nest.inputs):
            return None
        value = nest.inputs[value.index]
    if getattr(value.owner, "name", None) == "tensor.splat":
        value = value.owner.operands[0]
    constant = isinstance(value.owner, arith.ConstantOp) and not isinstance(value.type, TensorType)
    return value.owner.value.value.data if constant else None


def _fold_products(nest: GenericOp) -> int:
    """Replace each float product of two literals by the literal that it computes in its own type."""
    count = 0
    for op in list(nest.body.block.ops):
        if op.name == "arith.mulf" and None not in (factors := [_literal(v) for v in op.operands]):
            element = op.results[0].type
            product = np.prod(np.array(factors, storage_dtype(str(element))))
            if np.isfinite(product):
                Rewriter.replace_op(op, arith.ConstantOp(FloatAttr(float(product), element)))
                count += 1
    return count and count + eliminate_dead_block(nest.body.block, pure)


def canonicalize(function: Any) -> int:
    count = 0
    for op in list(function.body.block.ops):
        if isinstance(op, GenericOp):
            count += _fold_products(op)
        source = _identity_source(op)
        if source is not None:
            op.results[0].replace_all_uses_with(source)
            count += 1
    return count + eliminate_dead(function)


def pure(op: Operation) -> bool:
    return op.name.startswith(PURE_DIALECTS) and op.name != "linalg.yield"


def eliminate_dead(function: Any) -> int:
    return eliminate_dead_block(function.body.block, pure)


def eliminate_dead_block(block: Block, removable=is_side_effect_free) -> int:
    """Erase unused results whose operations are proven pure in this block."""
    count = 0
    for op in reversed(tuple(block.ops)):
        if op.results and not any(r.uses for r in op.results) and removable(op):
            Rewriter.erase_op(op)
            count += 1
    return count
