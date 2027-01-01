"""Two independently pairable matrix axes shared by issue counts and result DMA."""

from __future__ import annotations

from dataclasses import dataclass

from ..formulas import UNKNOWN, Formula, all_of, any_of, select
from ..iteration import Operand
from ..views import Record
from .contraction import Panel, PanelPort
from .effects import footprint
from .equations import Axis, BeatAxis, Bytes, Equations, PairedRows
from .packing import PairAxis, TileWrite
from .sequence import Stage


@dataclass(frozen=True, kw_only=True)
class PairedTiles:
    """Rows count lanes. Column padding counts packed storage units.

    Both axes group a last odd tile with an unused tile. A partial column
    suppresses the second transfer. Local writes may split full row groups.
    """

    rows: PairAxis
    columns: PairAxis
    columns_per_unit: int
    column_tail: Formula
    address_limit: Formula
    offset_limit: Formula
    fold: Formula | None = None

    def __post_init__(self) -> None:
        axes = {str(self.rows.tiles), str(self.columns.tiles)}
        if len(axes) != 2 or not all(name.isidentifier() for name in axes):
            raise ValueError("expected two distinct named tile axes")
        if self.fold is not None and not isinstance(self.fold, Formula):
            raise TypeError("expected a symbolic folding factor")
        if type(self.columns_per_unit) is not int or self.columns_per_unit <= 0:
            raise ValueError("expected positive column packing")
        if not all(
            isinstance(x, Formula)
            for x in (self.address_limit, self.offset_limit, self.column_tail)
        ):
            raise TypeError("expected symbolic address and offset limits")

    @property
    def row_groups(self) -> Formula:
        return Formula.symbol(f"iter_{self.rows.tiles}")

    @property
    def column_groups(self) -> Formula:
        return Formula.symbol(f"iter_{self.columns.tiles}")

    @property
    def row_padding(self) -> Formula:
        return Formula.symbol(f"st_pad_{self.rows.tiles}")

    def geometry(self, row_tail: Formula) -> Equations:
        return Equations(
            {
                str(self.row_groups): self.rows.iterations,
                str(self.column_groups): self.columns.iterations,
                str(self.row_padding): self.rows.padding(row_tail),
            },
            pair_pad=self.columns.unused // self.columns_per_unit,
            rows_full=self.rows.width,
            rows_last=Formula.symbol("rows_full") - self.row_padding,
            last_col_full=self.column_tail + Formula.symbol("pair_pad") == 0,
        )

    def aligned(self, *, skip: Formula) -> Formula:
        """A folded output needs a whole number of physical column groups, even at a null base."""
        if self.fold is None:
            raise ValueError("expected a folded output layout")
        return any_of(skip, self.fold == 1, self.column_groups % self.fold == 0)

    def requests(self, enabled: Formula, *, split: Formula | None = None) -> Formula:
        columns = self.column_groups
        if self.fold is not None:
            # Unused stores issue no commands. A partial physical group has no legal count.
            aligned = all_of(self.fold > 0, columns % self.fold == 0)
            columns = select(aligned, columns // self.fold, UNKNOWN)
        if split is None:
            count = enabled * self.row_groups * columns
        else:
            complete = self.row_groups - 1 + (self.row_padding < self.rows.lanes)
            count = enabled * columns * (self.row_groups + split * complete)
        return count if self.fold is None else select(enabled, count, 0)

    def store(
        self,
        command: str,
        base: Formula,
        port: PairedRows,
        *,
        pitches: tuple[Formula, Formula],
        valid: Formula,
        requires: tuple[Formula, ...] = (),
        auxiliary: tuple[Record, ...] = (),
        local: tuple[str, Formula, Formula] | None = None,
    ) -> Stage:
        """Count the same gated host writes that supply the footprint. Local writes may split."""
        if port.when is None:
            raise ValueError("expected an explicit host store enable")
        counts = Equations({command: self.requests(port.when)})
        if local is not None:
            move, enabled, split = local
            counts = Equations(counts, {move: self.requests(enabled, split=split)})
        stride = Formula.symbol(f"{base}_stride")
        tiles = self.write(port, base, stride, pitches=pitches, requires=requires)
        return Stage(
            counts=counts, writes=footprint(*tiles, *auxiliary, requires=valid)
        )

    def write(
        self,
        port: PairedRows,
        base: Formula,
        stride: Formula,
        *,
        pitches: tuple[Formula, Formula],
        requires: tuple[Formula, ...] = (),
    ) -> tuple[Record, ...]:
        name = str(base)
        if not name.isidentifier():
            raise ValueError("expected a named result panel")
        if self.fold is not None:
            # A different physical row width requires a separate byte layout.
            requires = (*requires, self.fold == 1)
        rows, final, complete, padding = map(
            Formula.symbol, ("rows_full", "rows_last", "last_col_full", "pair_pad")
        )
        tiles = TileWrite(
            Axis(self.row_groups, Bytes(pitches[0])),
            BeatAxis(
                self.column_groups,
                Bytes(pitches[1]),
                complete=self.column_groups - 1 + complete,
            ),
        )
        return tiles.emit(
            port,
            name,
            base,
            rows=rows,
            tail=f"{name} last row tile",
            tail_rows=final,
            offset_limit=self.offset_limit,
            requires=(
                self.row_padding < rows,
                self.column_tail + padding < self.columns.lanes,
                base < self.address_limit,
                stride < self.address_limit,
                *requires,
            ),
        )


@dataclass(frozen=True)
class PanelFormat:
    """A panel's burst limit and transfer size must use the same precision."""

    element: Formula
    limit: Formula

    def __post_init__(self) -> None:
        if not all(isinstance(x, Formula) for x in (self.element, self.limit)):
            raise TypeError("expected symbolic element width and burst count")

    def select(self, flag: Formula, otherwise: PanelFormat) -> PanelFormat:
        return PanelFormat(
            flag * self.element + (1 - flag) * otherwise.element,
            flag * self.limit + (1 - flag) * otherwise.limit,
        )

    def load(
        self,
        operand: Operand,
        base: Formula,
        pitch: Formula,
        *,
        transpose: Formula | None = None,
        trim: bool = True,
        requires: Formula | None = None,
    ) -> tuple[Operand, Panel, Formula]:
        """Use a named panel's conventional stride and skip symbols."""
        name = str(base)
        if not name.isidentifier():
            raise ValueError("expected a named panel")
        stride, skip = Formula.symbol(f"{name}_stride"), Formula.symbol(f"skip_{name}")
        port = PanelPort(name, base, stride, skip)
        panel = port.via(pitch, self.element, transpose=transpose, trim=trim, requires=requires)
        return operand, panel, self.limit
