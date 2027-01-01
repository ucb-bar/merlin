"""Projections of hardware contractions into issue counts and host address ranges."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Generic, Literal, Self, TypeVar

from ..formulas import Formula, all_of, any_of, maximum, negate
from ..iteration import MATMUL, Operand
from ..views import Record
from .effects import footprint
from .equations import (
    Address,
    Bytes,
    ConditionalTransfer,
    Equations,
    LoopInputs,
    Scalar,
)
from .projections import LoadPort
from .rocc import Sequencer
from .sequence import Stage
from .traversal import Bursts, Launch, ProductStages, TileGrid, TilePort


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

    tiles: TileGrid = field(init=False)

    def __post_init__(self) -> None:
        if len(self.bounds) != 3 or not all(n.isidentifier() for n in self.bounds):
            raise ValueError("expected three ordered product axes")
        if not all(isinstance(n, Formula) for n in self.bounds.values()):
            raise TypeError("expected symbolic tile counts")
        if type(self.tile) is not int or self.tile < 1 or not 1 <= self.offset_bits <= 64:
            raise ValueError("invalid tile or offset width")

        if self.burst_bytes is not None and (type(self.burst_bytes) is not int or self.burst_bytes < 1):
            raise ValueError("expected a positive burst size")
        domain = MATMUL.bind(*map(Formula.symbol, self.bounds))
        grid = TileGrid(domain, self.padding, Formula.constant(self.tile), 1 << self.offset_bits)
        object.__setattr__(self, "tiles", grid)

    def fits_partition(self, loop: Sequencer, *, inputs: int, sums: int) -> Formula:
        """Count panels in the partitions reserved for one in-flight launch."""
        m, n, k = self.tiles.domain.extents
        return all_of((m + n) * k * self.tile <= loop.rows_per_slot(inputs),
                      m * n * self.tile <= loop.rows_per_slot(sums))

    def regions(self, panel: Panel, operand: Operand) -> tuple[Record, ...]:
        port = panel.bind(self.tiles, operand)
        if self.burst_bytes is None:
            if panel.spacing is not None:
                raise ValueError("independent address spacing needs a burst size")
            return tuple(port.regions())
        unit = panel.element if panel.spacing is None else panel.spacing
        burst = maximum(1, Formula.constant(self.burst_bytes) // (self.tiles.tile * unit))
        return tuple(port.regions(burst, spacing=panel.spacing))

    def loads(self, ports: tuple[LoadPort, ...]) -> tuple[PanelInput, ...]:
        """Each instruction reads the pitch and width of its own load context."""
        return tuple(PanelInput(self, port) for port in ports)

    def output(self, name: str, address: tuple[Formula, Formula], skip: Formula, *, pitch: Formula, full: Formula) -> PanelWrite:
        base, stride = address
        return PanelWrite(Panel(name, base, stride, pitch, skip, self.widths.full_if(full)), self)


@dataclass(frozen=True)
class PanelInput:
    """The load context selects the transfer width independently of address spacing."""

    layout: MatrixLayout
    port: LoadPort

    def __call__(
        self, name: str, address: tuple[Formula, Formula], skip: Formula, *, transpose: Formula | None = None,
        trim: bool = True, narrow_when: str | None = None, spacing: Formula | None = None,
    ) -> Panel:
        base, stride = address
        widths = self.layout.widths
        element = widths.narrow if narrow_when is None else widths.narrow_if(self.port.flag(narrow_when))
        return Panel(name, base, stride, self.port.pitch, skip, element, transpose=transpose,
                     trim=trim, spacing=spacing, layout=self.layout)


@dataclass(frozen=True)
class PanelWrite:
    panel: Panel
    layout: MatrixLayout

    def write(self, product: PanelProduct[Panel]) -> TiledProduct:
        if not isinstance(product, PanelProduct):
            raise TypeError("expected a product of bound panels")
        for source in (product.lhs, product.rhs, product.seed):
            if source is not None and (not isinstance(source, Panel) or source.layout is not self.layout):
                raise ValueError("all matrix panels must belong to the same grid")
        return TiledProduct(self.layout, product, self.panel)


@dataclass(frozen=True)
class PanelLoads:
    """Derive command counts, address guards and ranges from the same set of load ports."""

    grid: TileGrid
    ports: dict[str, tuple[Operand, Panel, Scalar]]

    def __post_init__(self) -> None:
        if not self.ports or len({p.name for _, p, _ in self.ports.values()}) != len(self.ports):
            raise ValueError("expected distinct panel names")

    def fetch(
        self, *layout: Equations, limit: Formula, requires: tuple[Formula, ...] = (), **once: tuple[ConditionalTransfer, ...]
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
            equations=Equations(*layout, bursts.equations, self.enables),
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


@dataclass(frozen=True)
class TiledProduct:
    """Operand roles come from the equation. The output fixes the common grid."""

    layout: MatrixLayout
    equation: PanelProduct[Panel]
    result: Panel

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
    ) -> Launch:
        layout, product = self.layout, self.equation
        grid = layout.tiles
        inputs = (*layout.regions(product.lhs, "lhs"), *layout.regions(product.rhs, "rhs"))
        if product.seed is not None:
            inputs += layout.regions(product.seed, "out")
        when = all_of(negate(bypass), negate(skip), negate(local), *enabled,
                      *(p < layout.tile for p in grid.padding))
        nonempty = tuple(e > 0 for e in grid.domain.extents)
        guard = all_of(when, *requires, *nonempty)
        return Launch(
            source=source,
            inputs=LoopInputs(shape=layout.bounds),
            counts=stages.stationary(grid.domain, operand),
            when=all_of(when, *nonempty),
            overwrites=dict(overwrites),
            reads=footprint(*inputs, requires=guard),
            writes=footprint(*layout.regions(self.result, "out"), requires=guard),
        )
