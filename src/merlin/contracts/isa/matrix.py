"""Matrix hardware relationships. Geometry drives the operand ports and issue counts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..formulas import Formula, Symbols, all_of, maximum
from ..hardware.configuration import DMA
from ..hardware.storage import TileEntry
from ..iteration import MATMUL, Operand
from .contraction import MatrixOperand, Panel, PanelLoads, PanelProduct
from .equations import Bytes, ConditionalTransfer, Equations, LoopInputs, Rows, Scalar
from .fields import OperandField
from .launch_rows import RowUse
from .packing import PairAxis, PitchedPlane, TableRead
from .paired import PairedTiles, PanelFormat
from .projections import LoadPort
from .rocc import Sequencer
from .rocc_binding import Fields, register_pair, register_words
from .sequence import Stage
from .traversal import ProductStages, TileGrid

Triple = tuple[Formula, Formula, Formula]
Port = tuple[Formula, Formula]


def panel_pair(bases: Fields, strides: Fields) -> tuple[Port, Port]:
    """Match each base with the stride carried in the corresponding source register."""
    x, y = register_pair(bases)
    dx, dy = register_pair(strides)
    return (x, dx), (y, dy)


def _symbols(*fields: Formula) -> None:
    if not all(isinstance(f, Formula) and str(f).isidentifier() for f in fields):
        raise ValueError("expected named controller variables")
    if len(set(map(str, fields))) != len(fields):
        raise ValueError("repeated controller variable")


@dataclass(frozen=True)
class PanelRead(MatrixOperand):
    """A panel is addressed by its base, outer stride and the pitch sampled by its load."""

    base: Formula
    via: LoadPort
    format: PanelFormat
    transpose: Formula | None = None
    trim: bool = True
    requires: Formula | None = None
    scales: ScalePlane | None = None
    table: TableRead | None = None

    def __post_init__(self) -> None:
        _symbols(self.base)
        if not isinstance(self.via, LoadPort) or not isinstance(self.format, PanelFormat):
            raise TypeError("expected a bound load port and panel format")


@dataclass(frozen=True)
class PackedLoad:
    """Address a packed panel with the selected instruction's host pitch."""

    port: LoadPort
    element: Formula

    def __call__(
        self, base: Formula, *, transpose: Formula | None = None, trim: bool = True,
        narrow: Formula | None = None, requires: Formula | None = None,
        scales: ScalePlane | None = None, table: TableRead | None = None,
    ) -> PanelRead:
        v = Symbols()
        data = PanelFormat(self.element, v.block_len)
        if narrow is not None:
            data = data.select(narrow, PanelFormat(v.acc_bytes, v.block_len_acc))
        return PanelRead(base, self.port, data, transpose=transpose, trim=trim, requires=requires,
                         scales=scales, table=table)


@dataclass(frozen=True, kw_only=True)
class TileDMA:
    """One row per tile lane. Transfers group as many complete tile rows as fit in a burst."""

    bus: DMA
    accumulator: TileEntry
    offset_bits: int
    lanes: Formula = field(default_factory=lambda: Symbols().sw.mesh_dim)
    element: Formula = field(default_factory=lambda: Symbols().bytes.operand)

    def __post_init__(self) -> None:
        if not isinstance(self.accumulator, TileEntry) or type(self.offset_bits) is not int or self.offset_bits < 1:
            raise ValueError("expected an accumulator entry and positive offset width")

    @property
    def address_limit(self) -> Formula:
        return Formula.constant(1) << self.bus.address_bits

    @property
    def offset_limit(self) -> Formula:
        return Formula.constant(1) << self.offset_bits

    @property
    def geometry(self) -> Equations:
        return Equations(
            DIM=self.lanes, dma_bytes=Formula.constant(self.bus.max_bytes),
            addr_bits=Formula.constant(self.bus.address_bits), acc_bytes=Formula.constant(self.accumulator.bytes),
        )

    @property
    def bursts(self) -> Equations:
        v = Symbols()
        return Equations(
            block_len=maximum(v.dma_bytes // (v.DIM * self.element), 1),
            block_len_acc=maximum(v.dma_bytes // (v.DIM * v.acc_bytes), 1),
        )

    @property
    def loop_end(self) -> Formula:
        """Launch equations refer to the address width latched in the geometry."""
        return 1 << Symbols().addr_bits

    def loads(self, ports: tuple[LoadPort, ...]) -> tuple[PackedLoad, ...]:
        return tuple(PackedLoad(port, self.element) for port in ports)


@dataclass(frozen=True)
class Matmul:
    """Three tile counts. Each port projects its own two axes from this domain."""

    m: Formula
    n: Formula
    k: Formula
    tile: Formula
    offset_limit: Formula
    stationary: Operand | None = None

    def __post_init__(self) -> None:
        if self.stationary not in (None, "lhs", "rhs", "out"):
            raise ValueError("unknown stationary operand")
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

    def loads(self, product: PanelProduct[PanelRead]) -> PanelLoads:
        if not isinstance(product, PanelProduct) or not isinstance(product.lhs, PanelRead):
            raise TypeError("expected a product of panel reads")
        ports: dict[str, tuple[Operand, Panel, Scalar]] = {}
        reads: tuple[tuple[Operand, PanelRead | None], ...] = (
            ("lhs", product.lhs), ("rhs", product.rhs), ("out", product.seed),
        )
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

    def issue(self, stages: ProductStages, *bindings: Equations, enabled: Formula, **setup: Formula) -> Stage:
        """Count products and reloads for the same traversal as the local reads."""
        if self.stationary is None:
            raise ValueError("issue counts require a stationary operand")
        counts = stages.stationary(self.grid.domain, self.stationary, enabled=enabled)
        return Stage(equations=Equations(*bindings), counts=Equations(setup, counts))

    def resident(self, store: str, *, left_base: Formula, right_end: Formula) -> ResidentPanels:
        """Two panels grow from opposite ends of a row store."""
        _symbols(left_base, right_end)
        return ResidentPanels(self, store, (left_base, right_end))

    def read(
        self, operand: Literal["lhs", "rhs"], store: str, *, start: Rows | None = None, end: Rows | None = None,
        requires: Formula, per_tile: Formula | None = None,
    ) -> RowUse:
        """Read a held tile once. Stream the other input once per loop outside its projection."""
        if self.stationary is None or operand not in ("lhs", "rhs"):
            raise ValueError("a resident read needs an input and a stationary operand")
        count = self.rows(operand, per_tile=per_tile)
        if isinstance(end, Rows) and start is None:
            start = Rows(end.value - count.value)
        elif not isinstance(start, Rows) or end is not None:
            raise ValueError("supply one row start or exclusive end")
        visits = 1 if operand == self.stationary else self.grid.domain.reuse(operand)
        return RowUse(operand, "read", store, start, count, visits=visits, requires=requires)

    def write(
        self, store: str, *, start: Rows, when: Formula, requires: Formula, per_tile: Formula | None = None,
    ) -> RowUse:
        """Write each final output tile once, with the declared physical packing."""
        return RowUse("out", "write", store, start, self.rows("out", per_tile=per_tile),
                      visits=1, when=when, requires=requires)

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

    def output(self, base: Formula, tiles: PairedTiles) -> MatrixOutput:
        """Bind a packed destination to the same row and column axes as its matrix product."""
        _symbols(base)
        layout = tiles.rows.tiles, tiles.columns.tiles, tiles.rows.lanes, tiles.columns.lanes, tiles.column_tail
        expected = self.m, self.n, self.tile, self.tile, self.tails[1]
        if tuple(map(str, layout)) != tuple(map(str, expected)):
            raise ValueError("output layout does not match the matrix axes")
        return MatrixOutput(self, base, tiles)

    def grouped_along(self, axis: Formula, *, elements: Formula, step: Formula) -> ReductionGroups:
        """A complete block consumes a fixed number of reduction tiles."""
        if not isinstance(elements, Formula) or not isinstance(axis, Formula):
            raise TypeError("expected a symbolic axis and group size")
        if str(axis) != str(self.k):
            raise ValueError("scale groups must follow the shared reduction axis")
        _symbols(self.m, self.n, self.k, *self.tails, step)
        return ReductionGroups(self, elements, step)


@dataclass(frozen=True)
class MatrixOutput:
    """The output panel determines both the traversal and the address range."""

    domain: Matmul
    base: Formula
    tiles: PairedTiles

    def write(self, product: PanelProduct[PanelRead]) -> MatrixTransfer:
        return MatrixTransfer(self, product, self.domain.loads(product))


@dataclass(frozen=True)
class MatrixTransfer:
    """One product with its panel loads. Each input can bring its own scales and lookup table."""

    output: MatrixOutput
    equation: PanelProduct[PanelRead]
    loads: PanelLoads

    @property
    def inputs(self) -> tuple[PanelRead, PanelRead]:
        return self.equation.lhs, self.equation.rhs

    @property
    def seed(self) -> PanelRead:
        if self.equation.seed is None:
            raise ValueError("this product starts from zero")
        return self.equation.seed

    @property
    def tables(self) -> tuple[ConditionalTransfer, ...]:
        names = "activation codebooks", "weight codebooks"
        return tuple(x.table.request(name) for name, x in zip(names, self.inputs, strict=True) if x.table is not None)

    @property
    def side_addresses(self) -> tuple[Formula, ...]:
        """Table and scale addresses. A product on resident operands leaves them all at zero."""
        tables = (x.table.base for x in self.inputs if x.table is not None)
        return *tables, *(x.scales.base for x in self.inputs if x.scales is not None)

    @property
    def scales(self) -> PlaneReads:
        lhs, rhs = self.inputs
        if lhs.scales is None or rhs.scales is None or lhs.scales.port is not rhs.scales.port:
            raise ValueError("expected scales on both inputs through one port")
        if lhs.scales.port.groups.domain is not self.output.domain:
            raise ValueError("scale groups follow another product")
        return lhs.scales.port.read({f"{lhs.base} scales": lhs.scales, f"{rhs.base} scales": rhs.scales})

    def fetch(self, *layout: Equations, requires: tuple[Formula, ...]) -> Stage:
        """Load the panels, then one scale and one table request for each input that has them."""
        once: dict[str, tuple[ConditionalTransfer, ...]] = {}
        if any(x.scales is not None for x in self.inputs):
            once[self.scales.command] = self.scales.requests
        for table in (x.table.table for x in self.inputs if x.table is not None):
            once[str(table.command)] = self.tables
        return self.loads.fetch(*layout, limit=self.output.tiles.address_limit, requires=requires, **once)


@dataclass(frozen=True)
class ResidentPanels:
    """Use the same endpoints for register binding, row ranges and the resident protocol."""

    domain: Matmul
    store: str
    endpoints: tuple[Formula, Formula]

    def bind(self, left: Formula, right: Formula) -> dict[str, Formula]:
        start, end = self.endpoints
        return {str(start): left, str(end): right}

    def inputs(self, r: Sequencer) -> LoopInputs:
        """A × B + D → C. The setup ports name their role. Padding is in the first bounds word, tile counts in the second."""
        tails, counts = register_words(r.bounds)
        if len(tails) != 3 or len(counts) != 3:
            raise ValueError("expected three pad fields and three tile counts")
        a, b = panel_pair(r.operands, r.operand_strides)
        d, c = panel_pair(r.result, r.result_stride)
        lhs_scale, rhs_scale = panel_pair(r.bind_scales, r.bind_scale_strides)
        lhs_table, rhs_table = register_pair(r.bind_weight_codebooks)
        x, y, z = tails
        tile = self.domain.tile
        return self.domain.inputs(
            (counts[0], counts[1], counts[2]), tails=(x % tile, y % tile, z % tile),
            **self.bind(*register_pair(r.local)), A=a, B=b, C=c, D=d,
            A_scale=lhs_scale, B_scale=rhs_scale, A_lut=lhs_table, B_lut=rhs_table,
        )

    def footprint(
        self, *, requires: Formula, sums: tuple[str, Formula], complete: Formula,
        output: Rows, per_tile: Formula, write: Formula, direct: tuple[Formula, ...],
    ) -> tuple[RowUse, ...]:
        """Reads need resident panels. Capacity and write bounds also require complete accumulator groups."""
        memory, rows = sums
        count = Rows(self.domain.m * self.domain.n * rows)
        return (
            *self.reads(requires=requires),
            RowUse.capacity(memory, count, requires=all_of(requires, complete)),
            self.domain.write(self.store, start=output, per_tile=per_tile, when=write,
                              requires=all_of(requires, complete, *direct)),
        )

    def reads(self, *, requires: Formula) -> tuple[RowUse, RowUse]:
        start, end = self.endpoints
        return (
            self.domain.read("lhs", self.store, start=Rows(start), requires=requires),
            self.domain.read("rhs", self.store, end=Rows(end), requires=requires),
        )


@dataclass(frozen=True)
class ScalePlane:
    """A power-of-two number of scale bytes per lane along the operand's free axis."""

    port: ScalePort
    base: Formula
    shift: Formula
    when: Formula

    def __post_init__(self) -> None:
        _symbols(self.base)
        if not isinstance(self.shift, Formula) or not isinstance(self.when, Formula):
            raise TypeError("expected a symbolic width shift and issue condition")


@dataclass(frozen=True)
class ScalePort:
    """One scale transfer reads `rows` complete groups for either input."""

    command: str
    groups: ReductionGroups
    transfer: PitchedPlane
    rows: Formula

    def __call__(self, base: Formula, *, shift: Formula, when: Formula) -> ScalePlane:
        return ScalePlane(self, base, shift, when)

    def read(self, planes: dict[str, ScalePlane]) -> PlaneReads:
        """One pitched read per enabled operand. Validate the encoded geometry before claiming a footprint."""
        port, groups, grid = self.transfer, self.groups, self.groups.domain
        _symbols(self.rows)
        beat_bytes = port.beat_bytes
        if type(beat_bytes) is not int or beat_bytes <= 0:
            raise ValueError("expected a positive beat width")
        equations = Equations({str(self.rows): port.rows(groups.complete)})
        requests, widths = [], []
        for (label, plane), extent in zip(planes.items(), (grid.m, grid.n), strict=True):
            stride, width = (Formula.symbol(f"{plane.base}_{part}") for part in ("stride", "row"))
            size = (extent << plane.shift) * grid.tile
            equations = Equations(equations, {str(width): size // beat_bytes * beat_bytes})
            requests.append(port.read(
                label, plane.base, Bytes(width), stride=stride, rows=self.rows, when=plane.when,
                requires=all_of(
                    port.count.fits(groups.complete), port.address.truncate(plane.base) % beat_bytes == 0,
                    port.pitch.truncate(stride) % beat_bytes == 0, width >= beat_bytes,
                ),
            ))
            widths.append(width)
        return PlaneReads(self.command, equations, tuple(requests), groups, self.rows, tuple(widths))


@dataclass(frozen=True)
class PlaneReads:
    command: str
    equations: Equations
    requests: tuple[ConditionalTransfer, ...]
    groups: ReductionGroups
    rows: Formula
    widths: tuple[Formula, ...]

    @property
    def sizes(self) -> tuple[Formula, ...]:
        return tuple(self.rows * width for width in self.widths)

    def covers(self, *window: Formula) -> tuple[Formula, ...]:
        """Only whole blocks, with no clipped row count or tail, can use an existing scale window."""
        groups = self.groups
        grid = groups.domain
        same = (axis == extent for axis, extent in zip((grid.m, grid.n, grid.k), window, strict=True))
        return (grid.k % groups.step == 0, self.rows == groups.complete, *same, *(tail == 0 for tail in grid.tails))

    @property
    def result_size(self) -> Formula:
        grid = self.groups.domain
        return grid.m * grid.tile * grid.n * grid.tile // self.groups.elements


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
