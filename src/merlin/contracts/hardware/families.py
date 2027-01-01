"""Execution families belong to individual dataflow engines, even on heterogeneous cores."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import lcm
from typing import TYPE_CHECKING, Literal, TypeAlias

from ..views import Record
from .divergence import BlockLimits, LanePredicate, SharedPool, Warp
from .lanes import SIMD, ScalableVector, Vector
from .strips import StripControl
from .windows import ResultPanels

if TYPE_CHECKING:
    from ..dataflow import Engine
    from ..programming import MatrixCapability


@dataclass(frozen=True)
class Matrix:
    """One physical engine may accept several logical product shapes and formats."""

    organization: Literal["systolic", "inner_product_tree", "outer_product"] | None = None
    stationary: Literal["lhs", "rhs", "out"] | None = None

    def __post_init__(self) -> None:
        if self.organization not in (None, "systolic", "inner_product_tree", "outer_product"):
            raise ValueError("unknown matrix organization")
        if self.stationary not in (None, "lhs", "rhs", "out"):
            raise ValueError("unknown stationary operand")

    def engine(self, name: str, *modes: MatrixCapability) -> Engine:
        from ..dataflow import Engine

        return Engine(name, tuple(mode.name for mode in modes), self)


@dataclass(frozen=True)
class MatrixProduct:
    """One logical M, N, K tile and the arithmetic implemented by its engine."""

    tile: tuple[int, int, int]
    arithmetic: str
    family: Matrix = Matrix()

    def __post_init__(self) -> None:
        if len(self.tile) != 3 or any(type(n) is not int or n < 1 for n in self.tile):
            raise ValueError("expected positive M, N and K extents")
        if not self.arithmetic:
            raise ValueError("a matrix product needs a numerical contract")


def SystolicArray(*, tile: int, arithmetic: str,
                  stationary: Literal["lhs", "rhs", "out"] | None = None) -> MatrixProduct:
    """A square tile with one reduction step per array column."""
    return MatrixProduct((tile, tile, tile), arithmetic, Matrix("systolic", stationary))


def InnerProductTree(*, tile: int, arithmetic: str) -> MatrixProduct:
    return MatrixProduct((tile, tile, tile), arithmetic, Matrix("inner_product_tree"))


@dataclass(frozen=True, kw_only=True)
class BlockScaledArray:
    """Packed operands expand M and N independently and reduce one scale block."""

    tile: int
    block: int
    packing: tuple[int, int]
    panels: ResultPanels | None = None

    def __post_init__(self) -> None:
        if len(self.packing) != 2 or any(type(n) is not int or n < 1 for n in (self.tile, self.block, *self.packing)):
            raise ValueError("expected positive tile, block and packing factors")

    def native(self, arithmetic: str) -> MatrixProduct:
        return MatrixProduct((self.tile, self.tile, self.tile), arithmetic)

    def packed(self, arithmetic: str, *, group: int = 1) -> MatrixProduct:
        """Cover whole operand groups and any required output panel in one logical tile."""
        if type(group) is not int or group <= 0:
            raise ValueError("expected a positive operand group size")
        rows, columns = self.packing
        width = self.panels.columns if self.panels and self.panels.full_column_groups else 1
        m = lcm(rows * self.tile, group)
        n = lcm(columns * self.tile, group, width)
        return MatrixProduct((m, n, self.block), arithmetic)


LaneFamily: TypeAlias = Vector | ScalableVector | Warp
Family: TypeAlias = LaneFamily | Matrix


def describe(family: Family) -> Record:
    if isinstance(family, Matrix):
        row: Record = {"family": "matrix"}
        if family.organization:
            row["organization"] = family.organization
        if family.stationary:
            row["stationary"] = family.stationary
        return row
    if isinstance(family, Warp):
        row = {"family": "simt", "threads": family.width}
        if family.leader is not None:
            row["leader"] = family.leader
        if family.branch is not None:
            row["branch"] = family.branch
        if family.selection is not None:
            row["selection"] = asdict(family.selection)
        if family.block is not None:
            row["block"] = {key: value for key, value in asdict(family.block).items() if value is not None}
        if family.first is not None:
            row.update(stack_depth=family.stack_depth, first=family.first)
            if family.uniform_frame:
                row["uniform_frame"] = True
    elif isinstance(family, Vector):
        row = {"family": "vector", "elements": family.elements}
    elif isinstance(family, ScalableVector):
        row = {"family": "vector", "registers": family.registers}
        if family.control:
            row["control"] = family.control.record()
    else:
        raise TypeError("expected a matrix, vector or SIMT declaration")
    if family.simd is not None:
        row["simd_lanes"] = family.simd.lanes
    return row


def read_family(row: Record) -> Family:
    """Recheck the same typed declarations when reading a data-only snapshot."""
    if not isinstance(row, dict):
        raise TypeError("expected an execution family record")
    simd = SIMD(row["simd_lanes"]) if "simd_lanes" in row else None
    result: Family
    match row:
        case {"family": "matrix"}:
            result = Matrix(row.get("organization"), row.get("stationary"))
        case {"family": "vector", "elements": n}:
            result = Vector(n, simd)
        case {"family": "vector", "registers": count}:
            result = ScalableVector(count, simd, StripControl.read(row["control"]) if "control" in row else None)
        case {"family": "simt", "threads": width, "stack_depth": depth, "first": first}:
            result = Warp(width, depth, first, simd, uniform_frame=row.get("uniform_frame", False))
        case {"family": "simt", "threads": width}:
            result = Warp(width, simd=simd)
        case _:
            raise ValueError("unknown or incomplete execution family")
    if isinstance(result, Warp):
        result = replace(result, leader=row.get("leader"), branch=row.get("branch"))
    if isinstance(result, Warp) and "selection" in row:
        selection = row["selection"]
        if not isinstance(selection, dict) or selection.keys() != {"bit", "fallback"}:
            raise ValueError("invalid predicate fields")
        result = replace(result, selection=LanePredicate(**selection))
    if isinstance(result, Warp) and "block" in row:
        limits = row["block"]
        try:
            values = dict(limits)
            if "shared" in values:
                values["shared"] = SharedPool(**values["shared"])
            result = replace(result, block=BlockLimits(**values))
        except (TypeError, ValueError) as error:
            raise ValueError("invalid block limits") from error
    if describe(result) != row:
        raise ValueError("unexpected execution family fields")
    return result
