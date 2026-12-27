"""Bind logical projections to square tiles and physical DMA ports."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ..formulas import Formula, all_of, ceil_div, minimum, negate
from ..iteration import Domain, Operand
from ..views import Record
from .effects import tiled_rows
from .equations import Address, Bytes, Scalar


@dataclass(frozen=True)
class TileGrid:
    domain: Domain[Formula]
    padding: tuple[Formula, ...]
    tile: Formula
    offset_limit: Scalar

    def __post_init__(self) -> None:
        if len(self.padding) != len(self.domain.extents):
            raise ValueError("expected one tail per loop")
        if not all(isinstance(n, Formula) for n in (*self.domain.extents, *self.padding, self.tile)):
            raise TypeError("tile grid requires symbolic extents, padding and tile size")

    def port(self, operand: Operand, name: str, base: Address, *, stride: Formula, pitch: Bytes,
             element: Bytes, when: Formula, transpose: Formula | None = None, trim: bool = True,
             requires: Formula | None = None) -> TilePort:
        """Stride counts elements between rows of the outer layout. Pitch is local to a burst."""
        loops = self.domain.indexing.loops
        axes = self.domain.indexing.axes(operand)
        if len(axes) != 2:
            raise ValueError("a tiled port needs exactly two projected axes")
        row, col = (loops.index(axis) for axis in axes)
        return TilePort(self, (row, col), name, base, stride, pitch, element, when, transpose, trim, requires)


@dataclass(frozen=True)
class TilePort:
    grid: TileGrid
    axes: tuple[int, int]
    name: str
    base: Address
    stride: Formula
    pitch: Bytes
    element: Bytes
    when: Formula
    transpose: Formula | None
    trim: bool
    requires: Formula | None

    def __post_init__(self) -> None:
        if not isinstance(self.base, Address) or not isinstance(self.pitch, Bytes) or not isinstance(self.element, Bytes):
            raise TypeError("a port needs an address, byte pitch and element size")
        if not self.name or not isinstance(self.stride, Formula) or not isinstance(self.when, Formula):
            raise TypeError("expected a named port with symbolic stride and enable")
        if type(self.trim) is not bool or any(
            f is not None and not isinstance(f, Formula) for f in (self.transpose, self.requires)
        ):
            raise TypeError("expected a static trim choice and symbolic conditions")
        if type(self.element.value) is int and self.element.value == 0:
            raise ValueError("zero element size")

    def burst(self, limit: Scalar) -> Formula:
        if type(limit) is int and limit <= 0:
            raise ValueError("burst limit must be positive")
        rows, cols = (self.grid.domain.extents[i] for i in self.axes)
        t = self.transpose
        width = cols if t is None else t * rows + (1 - t) * cols
        return minimum(width, limit)

    def requests(self, burst: Scalar = 1) -> Formula:
        """One request per row group and contiguous burst, in the domain's axis order."""
        if type(burst) is int and burst <= 0:
            raise ValueError("burst size must be positive")
        row, col = self.axes

        def count(enabled: Formula, inner: int) -> Formula:
            for axis in sorted(self.axes):
                size = self.grid.domain.extents[axis]
                enabled = enabled * (ceil_div(size, burst) if axis == inner else size)
            return enabled

        t = self.transpose
        if t is None:
            return count(self.when, col)
        return self.when * (count(t, row) + count(1 - t, col))

    def regions(self, burst: Scalar = 1) -> Iterator[Record]:
        if type(burst) is int and burst <= 0:
            raise ValueError("burst size must be positive")
        address = self.base.value
        pitch = self.pitch.value
        if isinstance(address, int):
            address = Formula.constant(address)
        if isinstance(pitch, int):
            pitch = Formula.constant(pitch)
        grid, t = self.grid, self.transpose
        for swapped in ((False,) if t is None else (False, True)):
            row, col = self.axes[::-1] if swapped else self.axes
            yield from tiled_rows(
                self.name + (" transposed" if swapped else ""), address,
                groups=grid.domain.extents[row], columns=grid.domain.extents[col], tile=grid.tile,
                row_stride=pitch, group_stride=self.stride, element_bytes=self.element.value,
                row_tail=grid.padding[row] if self.trim else None, column_tail=grid.padding[col],
                burst_tiles=burst, offset_limit=grid.offset_limit,
                when=self.when if t is None else all_of(self.when, t if swapped else negate(t)),
                requires=self.requires,
            )


@dataclass(frozen=True)
class ProductStages:
    """Setup per product, first use per resident group and subsequent reuses."""

    setup: str
    first: str
    reuse: str

    def __post_init__(self) -> None:
        if len(set(self.order)) != 3 or not all(name.isidentifier() for name in self.order):
            raise ValueError("expected distinct setup, first-use and reuse commands")

    @property
    def order(self) -> tuple[str, str, str]:
        return self.setup, self.first, self.reuse

    def counted(self, total: Formula, groups: Formula) -> dict[str, Scalar]:
        return {self.setup: total, self.first: groups, self.reuse: total - groups}

    def uniform(self, groups: Formula, visits: Formula) -> dict[str, Scalar]:
        return {self.setup: groups * visits, self.first: groups, self.reuse: groups * (visits - 1)}

    def stationary(self, domain: Domain[Formula], operand: Operand,
                   *, enabled: Formula | None = None) -> dict[str, Scalar]:
        visits = domain.reuse(operand)
        if enabled is None:
            return self.uniform(domain.volume(operand), visits)
        return {self.setup: domain.volume(operand, scale=enabled * visits),
                self.first: domain.volume(operand, scale=enabled),
                self.reuse: domain.volume(operand, scale=enabled * (visits - 1))}


@dataclass(frozen=True, kw_only=True)
class ProductLoop:
    """An issue model over positive iteration counts and two independent DMA footprints."""

    source: str
    dimensions: dict[str, Formula]
    counts: dict[str, Scalar]
    when: Formula
    overwrites: dict[str, Scalar]
    reads: Record
    writes: Record

    def expansion(self, rule: Record, stages: ProductStages) -> Record:
        from .equations import Controller, LoopInputs

        if rule.get("kind") != "launch":
            raise ValueError("expected a launch protocol")
        ports = LoopInputs(shape=self.dimensions)
        controller = Controller(self.source, rule["slots"], stages.order)
        nonempty = (Formula.symbol(name) > 0 for name in self.dimensions)
        return controller.expand(
            configured_by=rule["configured_by"], axes=ports.axes, values=ports.values,
            when=all_of(self.when, *nonempty), counts=self.counts,
            overwrites={key: str(flag) for key, flag in self.overwrites.items()},
            resets=rule["resets"] or None,
        )
