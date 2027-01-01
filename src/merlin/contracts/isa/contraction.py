"""Projections of hardware contractions into issue counts and host address ranges."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Generic, Literal, Self, TypeVar

from ..formulas import Formula, all_of, any_of, maximum, negate
from ..iteration import MATMUL, Operand
from ..views import Record
from .effects import footprint
from .equations import Address, Bytes, ConditionalTransfer, Equations, Scalar
from .projections import LoadPort
from .sequence import Registers, Stage
from .traversal import Bursts, ProductLoop, ProductStages, TileGrid, TilePort


@dataclass(frozen=True)
class ElementWidths:
    """Narrow and full transfer widths selected by one instruction bit."""

    narrow_bits: int
    full_bits: int

    def __post_init__(self) -> None:
        if any(type(n) is not int or n <= 0 or n % 8 for n in (self.narrow_bits, self.full_bits)):
            raise ValueError("expected positive whole-byte element widths")
        if self.narrow_bits >= self.full_bits:
            raise ValueError("the narrow transfer must be smaller than the full transfer")

    @property
    def narrow(self) -> int:
        return self.narrow_bits // 8

    @property
    def full(self) -> int:
        return self.full_bits // 8

    def narrow_if(self, bit: Formula) -> Formula:
        return self.full - (self.full - self.narrow) * bit

    def full_if(self, bit: Formula) -> Formula:
        return self.narrow + (self.full - self.narrow) * bit


class MatrixOperand:
    """A panel's position in a product determines its two traversal axes."""

    def __matmul__(self, rhs: Self) -> PanelProduct[Self]:
        return PanelProduct(self, rhs)


_P = TypeVar("_P", bound=MatrixOperand)


@dataclass(frozen=True)
class PanelProduct(Generic[_P]):
    """Ordered panel reads, independent of the numerical reduction policy."""

    lhs: _P
    rhs: _P
    seed: _P | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.lhs, MatrixOperand) or type(self.rhs) is not type(self.lhs):
            raise TypeError("expected two matrix operands of the same kind")
        if self.seed is not None and type(self.seed) is not type(self.lhs):
            raise TypeError("expected a seed of the same kind as the operands")

    def __add__(self, seed: _P) -> PanelProduct[_P]:
        if self.seed is not None:
            raise ValueError("a matrix product has at most one seed")
        if seed is None:
            raise TypeError("expected a seed panel")
        return PanelProduct(self.lhs, self.rhs, seed)


@dataclass(frozen=True)
class PanelPort:
    """The launch provides a matrix view. The transfer supplies its row pitch and element size."""

    name: str
    base: Formula
    stride: Formula
    skip: Formula

    def via(
        self,
        pitch: Formula,
        element: Scalar,
        *,
        transpose: Formula | None = None,
        trim: bool = True,
        requires: Formula | None = None,
        spacing: Formula | None = None,
        layout: MatrixLayout | None = None,
    ) -> Panel:
        return Panel(
            self.name, self.base, self.stride, pitch, self.skip, element,
            transpose=transpose, trim=trim, requires=requires, spacing=spacing, layout=layout,
        )


@dataclass(frozen=True)
class Panel(MatrixOperand):
    """One matrix port. A null base or a skip bit suppresses the transfer."""

    name: str
    base: Formula
    stride: Formula
    pitch: Formula
    skip: Formula
    element: Scalar
    transpose: Formula | None = None
    trim: bool = True
    requires: Formula | None = None
    spacing: Formula | None = None
    layout: MatrixLayout | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.spacing is not None and not isinstance(self.spacing, Formula):
            raise TypeError("expected symbolic address spacing")
        if not self.name.isidentifier():
            raise ValueError("expected a named matrix panel")
        if not all(isinstance(field, Formula) for field in (self.base, self.stride, self.pitch, self.skip)):
            raise TypeError("expected symbolic address, stride, pitch and skip flag")
        if not isinstance(self.element, Formula) and (type(self.element) is not int or self.element < 1):
            raise ValueError("expected a positive element byte width")

    def write(
        self,
        product: PanelProduct[Panel],
        *,
        tile: int,
        bounds: dict[str, Formula],
        padding: tuple[Formula, Formula, Formula],
        offset_bits: int,
        burst_bytes: int | None = None,
    ) -> TiledProduct:
        """Bind the panel equation to the loop's geometry and address limits."""
        if not isinstance(product, PanelProduct) or not isinstance(product.lhs, Panel):
            raise TypeError("expected a product of bound panels")
        return TiledProduct(
            lhs=product.lhs, rhs=product.rhs, seed=product.seed, result=self,
            tile=tile, bounds=bounds, padding=padding, offset_bits=offset_bits, burst_bytes=burst_bytes,
        )

    @property
    def enabled(self) -> Formula:
        return all_of(self.base != 0, negate(self.skip))

    def bind(self, grid: TileGrid, operand: Operand, *, when: Formula | None = None) -> TilePort:
        return grid.port(
            operand,
            self.name,
            Address(self.base),
            stride=self.stride,
            pitch=Bytes(self.pitch),
            element=Bytes(self.element),
            when=self.enabled if when is None else when,
            transpose=self.transpose,
            trim=self.trim,
            requires=self.requires,
        )


@dataclass(frozen=True, kw_only=True)
class MatrixLayout:
    """The launch sets one grid for all panels. A load selects its own configuration bank."""

    widths: ElementWidths
    tile: int
    bounds: dict[str, Formula]
    padding: tuple[Formula, Formula, Formula]
    offset_bits: int
    burst_bytes: int | None = None

    def input(
        self, name: str, base: Formula, stride: Formula, skip: Formula, *, narrow_when: str | None = None,
    ) -> PanelInput:
        return PanelInput(PanelPort(name, base, stride, skip), self, narrow_when)

    def output(self, name: str, base: Formula, stride: Formula, skip: Formula) -> PanelOutput:
        return PanelOutput(PanelPort(name, base, stride, skip), self)


@dataclass(frozen=True)
class PanelInput:
    """Operands use the narrow format. A configurable input can also carry full elements."""

    port: PanelPort
    layout: MatrixLayout
    narrow_when: str | None

    def via(
        self, load: LoadPort, *, transpose: Formula | None = None, trim: bool = True, spacing: Formula | None = None,
    ) -> Panel:
        element: Scalar = self.layout.widths.narrow
        if self.narrow_when is not None:
            element = self.layout.widths.narrow_if(load.flag(self.narrow_when))
        return self.port.via(load.pitch, element, transpose=transpose, trim=trim, spacing=spacing, layout=self.layout)


@dataclass(frozen=True)
class PanelOutput:
    port: PanelPort
    layout: MatrixLayout

    def via(self, pitch: Formula, *, full: Formula) -> PanelWrite:
        panel = self.port.via(pitch, self.layout.widths.full_if(full))
        return PanelWrite(panel, self.layout)


@dataclass(frozen=True)
class PanelWrite:
    panel: Panel
    layout: MatrixLayout

    def write(self, product: PanelProduct[Panel]) -> TiledProduct:
        grid = self.layout
        for source in (product.lhs, product.rhs, product.seed):
            if source is not None and (not isinstance(source, Panel) or source.layout is not grid):
                raise ValueError("all matrix panels must belong to the same grid")
        return self.panel.write(
            product, tile=grid.tile, bounds=grid.bounds, padding=grid.padding,
            offset_bits=grid.offset_bits, burst_bytes=grid.burst_bytes,
        )


@dataclass(frozen=True)
class PanelLoads:
    """Derive command counts, address guards and ranges from the same set of load ports."""

    grid: TileGrid
    ports: dict[str, tuple[Operand, Panel, Scalar]]

    def __post_init__(self) -> None:
        if not self.ports or len({p.name for _, p, _ in self.ports.values()}) != len(self.ports):
            raise ValueError("expected distinct panel names")

    def fetch(
        self, *, limit: Formula, requires: tuple[Formula, ...] = (), **once: tuple[ConditionalTransfer, ...]
    ) -> Stage:
        """Each auxiliary transfer issues one command when enabled, regardless of byte count."""
        bursts = self.bursts
        guards = (*requires, *self.bounds(limit))
        counts = Equations()
        extras: list[ConditionalTransfer] = []
        for command, requests in once.items():
            if not requests or not all(isinstance(r, ConditionalTransfer) for r in requests):
                raise ValueError(f"{command} needs at least one conditional request")
            total = requests[0].condition
            for request in requests[1:]:
                total = total + request.condition
            counts[command] = total
            extras.extend(requests)
        return Stage(
            equations=Equations(bursts.equations, self.enables),
            counts=Equations(counts, bursts.counts),
            reads=footprint(*bursts.regions(), *extras, requires=guards[0] if len(guards) == 1 else all_of(*guards)),
        )

    @property
    def enables(self) -> Equations:
        return Equations({f"loads_{p.name}": p.enabled for _, p, _ in self.ports.values()})

    def bounds(self, limit: Formula) -> tuple[Formula, ...]:
        return tuple(any_of(p.skip, p.base < limit) for _, p, _ in self.ports.values())

    @property
    def bursts(self) -> Bursts:
        return Bursts(
            {
                command: (
                    panel.bind(self.grid, operand, when=Formula.symbol(f"loads_{panel.name}")),
                    limit,
                )
                for command, (operand, panel, limit) in self.ports.items()
            }
        )


@dataclass(frozen=True, kw_only=True)
class TiledProduct:
    """One stationary product, optional accumulator seed and a host result.

    Bounds count tiles. A tail removes elements from the final tile on an axis.
    Address analysis can require a more restricted mode than product counting.
    """

    tile: int
    bounds: dict[str, Formula]
    padding: tuple[Formula, Formula, Formula]
    offset_bits: int
    lhs: Panel
    rhs: Panel
    result: Panel
    seed: Panel | None = None
    burst_bytes: int | None = None

    def __post_init__(self) -> None:
        if len(self.bounds) != 3 or not all(n.isidentifier() for n in self.bounds):
            raise ValueError("expected three ordered product axes")
        if not all(isinstance(n, Formula) for n in self.bounds.values()):
            raise TypeError("expected symbolic tile counts")
        if len(self.padding) != 3 or not all(isinstance(n, Formula) for n in self.padding):
            raise ValueError("expected one symbolic tail per product axis")
        if type(self.tile) is not int or self.tile < 1 or not 1 <= self.offset_bits <= 64:
            raise ValueError("invalid tile or offset width")

        if self.burst_bytes is not None and (type(self.burst_bytes) is not int or self.burst_bytes < 1):
            raise ValueError("expected a positive burst size")

    def fits_partition(self, loop: Registers, *, inputs: int, sums: int) -> Formula:
        """Every live launch occupies a disjoint partition of both stores."""
        return self.fits(operand_rows=loop.rows_per_slot(inputs), result_rows=loop.rows_per_slot(sums))

    def fits(self, *, operand_rows: int, result_rows: int) -> Formula:
        """Both operand panels and the full result tile set must fit their respective partitions."""
        if any(type(rows) is not int or rows < 1 for rows in (operand_rows, result_rows)):
            raise ValueError("expected positive row capacities")
        m, n, k = map(Formula.symbol, self.bounds)
        return all_of((m + n) * k * self.tile <= operand_rows, m * n * self.tile <= result_rows)

    def _regions(self, grid: TileGrid, panel: Panel, operand: Operand) -> tuple[Record, ...]:
        port = panel.bind(grid, operand)
        if self.burst_bytes is None:
            if panel.spacing is not None:
                raise ValueError("independent address spacing needs a burst size")
            return tuple(port.regions())
        unit = panel.element if panel.spacing is None else panel.spacing
        burst = maximum(1, Formula.constant(self.burst_bytes) // (grid.tile * unit))
        return tuple(port.regions(burst, spacing=panel.spacing))

    def stationary(
        self,
        operand: Literal["lhs", "rhs"],
        stages: ProductStages,
        *,
        source: str,
        bypass: Formula,
        skip: Formula,
        local: Formula,
        enabled: tuple[Formula, ...] = (),
        requires: tuple[Formula, ...],
        overwrites: Mapping[str, Scalar],
    ) -> ProductLoop:
        m, n, k = map(Formula.symbol, self.bounds)
        grid = TileGrid(
            MATMUL.bind(m, n, k),
            self.padding,
            Formula.constant(self.tile),
            1 << self.offset_bits,
        )
        inputs = (*self._regions(grid, self.lhs, "lhs"), *self._regions(grid, self.rhs, "rhs"))
        if self.seed is not None:
            inputs += self._regions(grid, self.seed, "out")
        when = all_of(negate(bypass), negate(skip), negate(local), *enabled,
                      *(p < self.tile for p in self.padding))
        guard = all_of(when, *requires, *(e > 0 for e in grid.domain.extents))
        return ProductLoop(
            source=source,
            dimensions=self.bounds,
            counts=stages.stationary(grid.domain, operand),
            when=when,
            overwrites=dict(overwrites),
            reads=footprint(*inputs, requires=guard),
            writes=footprint(*self._regions(grid, self.result, "out"), requires=guard),
        )
