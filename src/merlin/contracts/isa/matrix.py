"""Matrix hardware relationships. Geometry drives the operand ports and issue counts."""

from __future__ import annotations

from dataclasses import dataclass

from ..formulas import Formula, all_of, maximum
from ..iteration import MATMUL, Operand
from .contraction import Panel, PanelLoads
from .equations import Bytes, ConditionalTransfer, Equations, LoopInputs, Rows, Scalar
from .fields import OperandField
from .packing import PairAxis, PitchedPlane
from .paired import PairedTiles, PanelFormat
from .projections import LoadPort
from .sequence import Stage
from .traversal import ProductStages, TileGrid

Triple = tuple[Formula, Formula, Formula]


def _symbols(*fields: Formula) -> None:
    if not all(isinstance(f, Formula) and str(f).isidentifier() for f in fields):
        raise ValueError("expected named controller variables")
    if len(set(map(str, fields))) != len(fields):
        raise ValueError("repeated controller variable")


@dataclass(frozen=True)
class PanelRead:
    """A panel is addressed by its base, outer stride and the pitch sampled by its load."""

    base: Formula
    via: LoadPort
    format: PanelFormat
    transpose: Formula | None = None
    trim: bool = True
    requires: Formula | None = None

    def __post_init__(self) -> None:
        _symbols(self.base)
        if not isinstance(self.via, LoadPort) or not isinstance(self.format, PanelFormat):
            raise TypeError("expected a bound load port and panel format")


@dataclass(frozen=True)
class Matmul:
    """Three tile counts. Each port projects its own two axes from this domain."""

    m: Formula
    n: Formula
    k: Formula
    tile: Formula
    offset_limit: Formula

    def __post_init__(self) -> None:
        _symbols(self.m, self.n, self.k, *self.tails)
        if not isinstance(self.tile, Formula) or not isinstance(self.offset_limit, Formula):
            raise TypeError("expected symbolic tile width and offset limit")

    @property
    def tails(self) -> Triple:
        a, b, c = (Formula.symbol(f"pad_{axis}") for axis in (self.m, self.n, self.k))
        return a, b, c

    @property
    def grid(self) -> TileGrid:
        return TileGrid(MATMUL.bind(self.m, self.n, self.k), self.tails, self.tile, self.offset_limit)

    @property
    def nonempty(self) -> Triple:
        return self.m > 0, self.n > 0, self.k > 0

    def inputs(self, bounds: Triple, *, tails: Triple, **ports: Formula | tuple[Formula, Formula]) -> LoopInputs:
        """Bind tile counts and trimmed lanes in m,n,k order. Tail decoding belongs to the hardware."""
        if len(bounds) != 3 or len(tails) != 3:
            raise ValueError("expected three bounds and three tails")
        shape = dict(zip(map(str, (self.m, self.n, self.k, *self.tails)), (*bounds, *tails), strict=True))
        return LoopInputs.panels(shape, **ports)

    def rows(self, operand: Operand, *, per_tile: Formula | None = None) -> Rows:
        """Dense panels project their own tile axes. A wider result can override the row count per tile."""
        return Rows(self.grid.domain.volume(operand, scale=self.tile if per_tile is None else per_tile))

    def fits(self, m: OperandField, n: OperandField, k: OperandField) -> Formula:
        """Can a controller copy the tile counts into this bounded instruction?"""
        return all_of(m.fits(self.m), n.fits(self.n), k.fits(self.k))

    def loads(self, *, lhs: PanelRead, rhs: PanelRead, seed: PanelRead | None = None) -> PanelLoads:
        if not isinstance(lhs, PanelRead) or not isinstance(rhs, PanelRead):
            raise TypeError("expected both matrix operands")
        ports: dict[str, tuple[Operand, Panel, Scalar]] = {}
        reads: tuple[tuple[Operand, PanelRead | None], ...] = (("lhs", lhs), ("rhs", rhs), ("out", seed))
        for role, read in reads:
            if read is None:
                continue
            command = read.via.command
            if command in ports:
                raise ValueError(f"{command}: multiple panels require distinct load commands")
            ports[command] = read.format.load(
                role,
                read.base,
                read.via.pitch,
                transpose=read.transpose,
                trim=read.trim,
                requires=read.requires,
            )
        return PanelLoads(self.grid, ports)

    def stationary(self, operand: Operand, stages: ProductStages, *, enabled: Formula) -> Stage:
        """Count distinct operand tiles and the product visits that reuse each one."""
        return Stage(counts=stages.stationary(self.grid.domain, operand, enabled=enabled))

    def paired(
        self,
        *,
        rows: Formula,
        columns: Formula,
        columns_per_unit: int,
        address_limit: Formula,
        fold: Formula | None = None,
    ) -> PairedTiles:
        return PairedTiles(
            rows=PairAxis(self.m, rows, self.tile),
            columns=PairAxis(self.n, columns, self.tile),
            column_tail=self.tails[1],
            columns_per_unit=columns_per_unit,
            address_limit=address_limit,
            offset_limit=self.offset_limit,
            fold=fold,
        )

    def grouped_along(self, axis: Formula, *, elements: Formula, step: Formula) -> ReductionGroups:
        """A complete block consumes a fixed number of reduction tiles."""
        if not isinstance(elements, Formula) or not isinstance(axis, Formula):
            raise TypeError("expected a symbolic axis and group size")
        if str(axis) != str(self.k):
            raise ValueError("scale groups must follow the shared reduction axis")
        _symbols(self.m, self.n, self.k, *self.tails, step)
        return ReductionGroups(self, elements, step)


@dataclass(frozen=True)
class ScalePlane:
    """A power-of-two number of scale bytes per lane along the operand's free axis."""

    label: str
    base: Formula
    shift: Formula
    when: Formula

    def __post_init__(self) -> None:
        _symbols(self.base)
        if not self.label or not isinstance(self.shift, Formula) or not isinstance(self.when, Formula):
            raise ValueError("expected a named plane, symbolic width shift and issue condition")


@dataclass(frozen=True)
class PlaneReads:
    equations: Equations
    requests: tuple[ConditionalTransfer, ...]


@dataclass(frozen=True)
class ReductionGroups:
    domain: Matmul
    elements: Formula
    step: Formula

    @property
    def constants(self) -> Equations:
        return Equations({str(self.step): maximum(self.elements // self.domain.tile, 1)})

    @property
    def complete(self) -> Formula:
        """Count whole groups before any minimum transfer size or field truncation."""
        return self.domain.k // self.step

    def planes(
        self, port: PitchedPlane, *, rows: Formula, beat_bytes: int, lhs: ScalePlane, rhs: ScalePlane
    ) -> PlaneReads:
        """One pitched read per enabled operand. Validate the encoded geometry before claiming a footprint."""
        _symbols(rows, lhs.base, rhs.base)
        if type(beat_bytes) is not int or beat_bytes <= 0:
            raise ValueError("expected a positive beat width")
        equations = Equations({str(rows): port.rows(self.complete)})
        requests = []
        for plane, extent in ((lhs, self.domain.m), (rhs, self.domain.n)):
            stride = Formula.symbol(f"{plane.base}_stride")
            width = Formula.symbol(f"{plane.base}_row")
            size = (extent << plane.shift) * self.domain.tile
            equations = Equations(equations, {str(width): size // beat_bytes * beat_bytes})
            request = port.read(
                plane.label,
                plane.base,
                Bytes(width),
                stride=stride,
                rows=rows,
                when=plane.when,
                requires=all_of(
                    port.count.fits(self.complete),
                    port.address.truncate(plane.base) % beat_bytes == 0,
                    port.pitch.truncate(stride) % beat_bytes == 0,
                    width >= beat_bytes,
                ),
            )
            requests.append(request)
        return PlaneReads(equations, tuple(requests))
