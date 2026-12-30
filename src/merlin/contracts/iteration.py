"""Logical domains and direct subscript projections for binary contractions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from .formulas import Formula, ceil_div
from .hardware.schedule import Buffer
from .views import Record

Operand = Literal["lhs", "rhs", "out"]
Extent = TypeVar("Extent", int, Formula)


@dataclass(frozen=True)
class Contraction:
    """The reduction equation lives in numerics. This view only names its indices."""

    loops: tuple[str, ...]
    reduce: str
    lhs: tuple[str, ...]
    rhs: tuple[str, ...]
    out: tuple[str, ...]

    def __post_init__(self) -> None:
        for axes in (self.loops, self.lhs, self.rhs, self.out):
            if len(set(axes)) != len(axes) or not all(axis.isidentifier() for axis in axes):
                raise ValueError(f"expected distinct named axes in {axes}")
        if set(self.lhs + self.rhs) != set(self.loops):
            raise ValueError("input projections must cover exactly the loop axes")
        if self.reduce not in self.lhs or self.reduce not in self.rhs:
            raise ValueError("both operands must use the reduction axis")
        if set(self.out) != set(self.loops) - {self.reduce}:
            raise ValueError("output must contain exactly the free axes")

    def axes(self, operand: Operand) -> tuple[str, ...]:
        return {"lhs": self.lhs, "rhs": self.rhs, "out": self.out}[operand]

    def record(self) -> Record:
        return {"loops": list(self.loops), "reduce": self.reduce,
                "lhs": list(self.lhs), "rhs": list(self.rhs), "out": list(self.out)}

    @classmethod
    def matmul(cls, m: str, n: str, k: str) -> Contraction:
        return cls((m, n, k), k, lhs=(m, k), rhs=(k, n), out=(m, n))

    @classmethod
    def read_matmul(cls, mapping: Record) -> Contraction:
        """Validate a serialized matrix mapping, allowing the author to rename axes."""
        if not isinstance(mapping, dict) or set(mapping) != {"loops", "reduce", "lhs", "rhs", "out"}:
            raise ValueError("matrix mapping needs its input, result and reduction indices")
        loops = mapping["loops"]
        if (not isinstance(loops, list) or len(loops) != 3
                or not all(isinstance(i, str) and i.isidentifier() for i in loops) or len(set(loops)) != 3):
            raise ValueError("invalid iteration domain")
        indexing = cls.matmul(*loops)
        if mapping != indexing.record():
            raise ValueError("unsupported matrix-product index mapping")
        return indexing

    def bind(self, *extents: Extent) -> Domain[Extent]:
        return Domain(self, extents)


@dataclass(frozen=True)
class Domain(Generic[Extent]):
    indexing: Contraction
    extents: tuple[Extent, ...]

    def __post_init__(self) -> None:
        if len(self.extents) != len(self.indexing.loops):
            raise ValueError("expected one extent per loop")
        if any(isinstance(n, Formula) != isinstance(self.extents[0], Formula) for n in self.extents):
            raise TypeError("use Formula.constant for a fixed dimension of a symbolic domain")
        for n in self.extents:
            if not isinstance(n, Formula) and (type(n) is not int or n <= 0):
                raise ValueError("expected positive integer or symbolic extents")

    def shape(self, operand: Operand) -> tuple[Extent, ...]:
        return tuple(self.extents[self.indexing.loops.index(axis)] for axis in self.indexing.axes(operand))

    def buffer(self: Domain[int], operand: Operand, name: str, memory: str, *,
               elements_per_row: int, alignment: int = 1) -> Buffer:
        """Row-aligned contiguous storage. The caller supplies the physical packing."""
        if isinstance(self.extents[0], Formula):
            raise TypeError("allocation requires concrete dimensions")
        if type(elements_per_row) is not int or elements_per_row < 1:
            raise ValueError("expected positive logical elements per physical row")
        shape = self.shape(operand)
        if not shape:
            return Buffer(name, memory, 1, alignment)
        rows = ceil_div(shape[-1], elements_per_row)
        for extent in shape[:-1]:
            rows *= extent
        return Buffer(name, memory, rows, alignment)

    def volume(self, operand: Operand | None = None, *, scale: Extent | None = None) -> Extent:
        """Count work or distinct elements, preserving declared loop order."""
        axes = self.indexing.loops if operand is None else self.indexing.axes(operand)
        return self._product(axes, scale)

    def reuse(self, operand: Operand) -> Extent:
        """Visits per distinct element if it remains resident across all missing axes."""
        return self._product(tuple(a for a in self.indexing.loops if a not in self.indexing.axes(operand)))

    def _product(self, axes: tuple[str, ...], scale: Extent | None = None) -> Extent:
        sizes = [n for axis, n in zip(self.indexing.loops, self.extents, strict=True) if axis in axes]
        if scale is not None:
            sizes.insert(0, scale)
        if not sizes:  # Scalar result of a dot product.
            return Formula.constant(1) if isinstance(self.extents[0], Formula) else 1
        result = sizes[0]
        for n in sizes[1:]:
            result = result * n
        return result


MATMUL = Contraction.matmul("m", "n", "k")
