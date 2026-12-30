"""A block conversion consumes one tile and writes codes and scales atomically."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import lcm
from typing import TYPE_CHECKING

from ..hardware.storage import SRAM
from ..numerics.blocks import BlockScale, PackedFormat
from ..numerics.declarations import BinaryFloat
from ..views import Record
from .access import RowBands
from .operands import Result, Tile, Value, write_outputs

if TYPE_CHECKING:
    from .rocc import SourceRegisters


def bind_steps(case: Record, fields: SourceRegisters) -> Record:
    """The encoding supplies the two independent alignment requirements."""
    if not (block := case.get("block")):
        return case

    def step(key: str) -> int:
        match block[key]:
            case ["this", str(name)]:
                return fields[name].step
        raise ValueError("a block extent must be an encoded field")

    geometry = {**block, "row_step": step("rows"), "column_step": lcm(block["elements"], step("columns"))}
    return {**case, "block": geometry}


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
    scale: BlockScale
    scale_format: str
    multiple: int
    limit: int
    mode_flag: str | None = None

    def __post_init__(self) -> None:
        self.storage.lanes(self.source.bits)
        if not all(type(n) is int and n > 0 for n in (self.multiple, self.limit)) or self.limit < self.multiple:
            raise ValueError("invalid block count constraints")
        if self.scale.nonfinite_code >= 256:
            raise ValueError("the scale port writes one byte per block")

    def write(
        self,
        src: Value,
        dst: Value,
        scales: Value,
        *,
        shape: tuple[Value, Value],
        encoding: PackedFormat,
        codec: str,
        code_format: str,
        tile: int | None = None,
        mirror: str | None = None,
        table: Record | None = None,
    ) -> None:
        if (table is None) != (encoding.tile is None):
            raise ValueError("codebook port and encoding disagree")
        if encoding.elements_per_byte > 1 and encoding.packing.activation != "rows":
            raise ValueError("this port pairs adjacent rows")
        m, n = shape
        width, lanes = self.storage.row_bytes, self.storage.lanes(self.source.bits)
        density = encoding.elements_per_byte
        source = Tile(self.memory, src, m * n // lanes, lanes, format=self.source_format)
        codes = Tile(self.memory, dst, m * n // (width * density), width, format=code_format)
        groups = Tile("host", scales, n // self.scale.elements, m, stride=m, format=self.scale_format)
        layout: Record = {
            "rows": m,
            "columns": n,
            "elements": self.scale.elements,
            "order": "block_major",
            "multiple": self.multiple,
            "limit": self.limit,
            "row_bytes": width,
            "packing": density,
            "codec": codec,
            "tile": tile,
            "mirror": mirror,
        }
        if self.mode_flag:
            layout["mode_flag"] = self.mode_flag
        if table is not None:
            layout["codebook"] = {
                **table,
                "entries": encoding.codebook_entries,
                "entry_width": encoding.operand.bits,
            }
        write_outputs(
            (codes, Result("block_codes", source)), (groups, Result("block_scales", source)), block=layout
        )
