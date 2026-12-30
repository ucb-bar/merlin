"""Recover an indexed arithmetic signature from a proved matrix recurrence."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..indexed import Axis, Equation, Tensor, sum_over
from ..iteration import MATMUL, Contraction
from ..views import Record
from .arithmetic import signed_dot_derivation

if TYPE_CHECKING:
    from ..model import Design


def signed_panel(design: Design, mapping: str, depth: int) -> tuple[Equation, Record] | None:
    """One logical, zero-seeded panel. No packing, instruction or scheduling assumption.

    The recurrence proof covers the full source reduction. Only its proved
    panel length may be used to derive the static tensor signature.
    """
    proof = signed_dot_derivation(design, mapping, depth)
    if proof is None:
        return None
    row = design.software["mappings"][mapping]
    rule = design.numerics["reductions"][row["reduction"]]
    formats = design.numerics["formats"]
    operand = f"int{formats[rule['operand']]['bits']}"
    result = f"int{formats[rule['result']]['bits']}"
    # MatrixCapability's default is a direct logical product. Physical orientation
    # (including transposed weight storage) is checked separately by the compiler.
    indexing = Contraction.read_matmul(row["indexing"]) if "indexing" in row else MATMUL
    m, n, _ = row["tile"]
    domain = indexing.bind(m, n, proof["panel_length"])
    axes = {name: Axis(name, size) for name, size in zip(indexing.loops, domain.extents, strict=True)}
    lhs = Tensor("lhs", domain.shape("lhs"), operand)
    rhs = Tensor("rhs", domain.shape("rhs"), operand)
    out = Tensor("out", domain.shape("out"), result)
    x = lhs[tuple(axes[key] for key in indexing.lhs)]
    y = rhs[tuple(axes[key] for key in indexing.rhs)]
    z = out[tuple(axes[key] for key in indexing.out)]
    return Equation(z, sum_over(axes[indexing.reduce], x * y), "exact"), proof
