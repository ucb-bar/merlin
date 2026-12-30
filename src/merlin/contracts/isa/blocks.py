"""A block conversion consumes one tile and writes codes and scales atomically."""

from __future__ import annotations

from dataclasses import dataclass

from ..hardware.storage import SRAM
from ..numerics.blocks import BlockScale, PackedFormat
from ..numerics.declarations import BinaryFloat
from ..views import Record
from .operands import Result, Tile, Value, write_outputs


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
            "row_step": width,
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
