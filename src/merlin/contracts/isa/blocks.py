"""A block conversion consumes one tile and writes codes and scales atomically."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..hardware.storage import SRAM
from ..numerics.declarations import BinaryFloat
from ..views import Record
from .access import RowBands
from .operands import Result, Tile, Value, write_outputs

if TYPE_CHECKING:
    from ..numerics.scaled import Codes, Scales


@dataclass(frozen=True)
class BlockWalk:
    """A block reads whole input rows and produces flat or tile-major code rows.

    Adjacent rows may share a destination byte. Test the earliest possible
    update, even when the implementation buffers several input blocks.
    """

    rows: int
    columns: int
    elements: int
    input_lanes: int
    output_lanes: int
    packing: int
    tile: int | None

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 1 for n in
               (self.rows, self.columns, self.elements, self.input_lanes, self.output_lanes, self.packing)):
            raise ValueError("block traversal requires positive extents")
        if (self.columns % self.elements or self.elements % self.input_lanes
                or self.elements % self.output_lanes or self.rows % self.packing):
            raise ValueError("expected whole storage rows per block")
        if self.tile is not None and self.tile != self.output_lanes:
            raise ValueError("a code tile must span one storage row")

    @property
    def codes(self) -> RowBands:
        return RowBands(self.rows // self.packing, self.columns // self.output_lanes, self.tile or 1)

    def beats(self, lanes: int) -> Iterator[tuple[range, tuple[int, ...]]]:
        """Ordered physical input and output row offsets per conversion beat.

        The converter traverses groups of columns first, then rows. A packed
        result appears only on the last input row of each packing group.
        """
        if type(lanes) is not int or lanes < 1 or lanes % self.elements or self.columns % lanes:
            raise ValueError("a row must contain whole beats of complete scale groups")
        layout = self.codes
        for col in range(0, self.columns, lanes):
            for row in range(self.rows):
                x = (row * self.columns + col) // self.input_lanes
                y = (row // self.packing * self.columns + col) // self.output_lanes
                reads = range(x, x + lanes // self.input_lanes)
                writes = tuple(layout.offset(i) for i in range(y, y + lanes // self.output_lanes))
                yield reads, writes if (row + 1) % self.packing == 0 else ()

    def conflict(self, src: int, dst: int) -> tuple[int, int, int] | None:
        """Find a destination that could destroy an unread input.

        A read is guaranteed to precede a write in *both* row-first and
        group-first traversals iff both its indices are no larger. A command
        consumes its own input before publishing that block's output.
        """
        groups = self.columns // self.elements
        inputs = self.elements // self.input_lanes
        outputs = self.elements // self.output_lanes
        end = src + self.rows * groups * inputs
        bands = self.codes
        if dst >= end or dst + bands.capacity <= src:
            return None
        for r in range(0, self.rows, self.packing):
            for g in range(groups):
                for part in range(outputs):
                    row = dst + bands.offset((r // self.packing * groups + g) * outputs + part)
                    if src <= row < end:
                        x, y = divmod((row - src) // inputs, groups)
                        if x > r or y > g:
                            return row, x, y
        return None


@dataclass(frozen=True, kw_only=True)
class BlockWriter:
    memory: str
    storage: SRAM
    source: BinaryFloat
    source_format: str
    scale_format: str
    multiple: int
    limit: int
    mode_flag: str | None = None

    def __post_init__(self) -> None:
        self.storage.lanes(self.source.bits)
        if not all(type(n) is int and n > 0 for n in (self.multiple, self.limit)) or self.limit < self.multiple:
            raise ValueError("invalid block count constraints")

    def read(self, base: Value, rows: Value, columns: Value) -> Tile:
        return Tile(self.memory, base, rows, columns, format=self.source_format)

    def write(self, dst: Value, values: Codes, address: Value, scales: Scales, *,
              tile: int | None = None, mirror: str | None = None) -> None:
        x, encoding = scales.source, values.encoding
        if values.scales is not scales or x.memory != self.memory or x.format != self.source_format:
            raise ValueError("expected paired codes and scales for the source port")
        if encoding.elements_per_byte > 1 and encoding.packing.activation != "rows":
            raise ValueError("this port pairs adjacent rows")
        m, n = x.rows, x.columns
        if not isinstance(m, Value) or not isinstance(n, Value):
            raise TypeError("expected explicit conversion dimensions")
        width, lanes = self.storage.row_bytes, self.storage.lanes(self.source.bits)
        density = encoding.elements_per_byte
        source = Tile(self.memory, x.at, m * n // lanes, lanes, format=self.source_format)
        codes = Tile(self.memory, dst, m * n // (width * density), width, format=values.storage)
        groups = Tile("host", address, n // scales.scale.elements, m, stride=m, format=self.scale_format)
        layout: Record = {
            "rows": m, "columns": n, "elements": scales.scale.elements, "order": "block_major",
            "multiple": self.multiple, "limit": self.limit, "row_bytes": width,
            "packing": density, "codec": values.codec, "tile": tile, "mirror": mirror,
        }
        if self.mode_flag:
            layout["mode_flag"] = self.mode_flag
        if values.table is not None:
            base, count, bits, log_rows = values.table
            layout["codebook"] = {
                "base": base, "count": count, "bits": bits, "log_rows": log_rows,
                "entries": encoding.codebook_entries, "entry_width": encoding.operand.bits,
            }
        write_outputs(
            (codes, Result("block_codes", source)), (groups, Result("block_scales", source)), block=layout
        )
