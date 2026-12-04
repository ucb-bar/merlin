"""Identity reshapes and slices, and values nothing reads.

``tensor.expand_shape`` and ``tensor.collapse_shape`` are row-major reshapes, so any
pair of them whose result has the type of the first operand is the identity. A
``tensor.extract_slice`` with zero offsets, unit strides and the source's type reads
the whole source.
"""

from __future__ import annotations

from typing import Any

from xdsl.ir import Operation
from xdsl.rewriter import Rewriter

RESHAPES = ("tensor.expand_shape", "tensor.collapse_shape")
#: Operations on tensors without effects: unread results may be erased.
PURE_DIALECTS = ("arith.", "math.", "tensor.", "linalg.")


def _identity_source(op: Operation) -> Any | None:
    if op.name == "linalg.transpose" and len(op.results) == 1 and "prov.int8_conversion" not in op.attributes:
        source = op.operands[0]
        if source.type == op.results[0].type:
            shape = source.type.get_shape()
            order = tuple(op.permutation.get_values())
            # Only singleton axes may change places without changing the
            # flattened source coordinate. Keep dynamic extents conservative.
            live = tuple(i for i, size in enumerate(shape) if size != 1)
            if (all(size > 0 for size in shape) and sorted(order) == list(range(len(shape)))
                    and tuple(i for i in order if shape[i] != 1) == live):
                return source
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


def canonicalize(function: Any) -> int:
    count = 0
    for op in list(function.body.block.ops):
        source = _identity_source(op)
        if source is not None:
            op.results[0].replace_all_uses_with(source)
            count += 1
    return count + eliminate_dead(function)


def pure(op: Operation) -> bool:
    return op.name.startswith(PURE_DIALECTS) and op.name != "linalg.yield"


def eliminate_dead(function: Any) -> int:
    count = 0
    for op in reversed(list(function.body.block.ops)):
        if pure(op) and op.results and not any(r.uses for r in op.results):
            Rewriter.erase_op(op)
            count += 1
    return count
