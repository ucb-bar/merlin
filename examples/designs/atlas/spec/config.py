"""Geometry of one Atlas build. VMEM addresses count tile-width lines."""

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class AtlasConfig:
    tile: int = 32
    mreg_banks: int = 32
    inner_product_cuts: tuple[str | int, ...] | None = None  # use the tree's declared stages
    pe_rows_per_stage: int = 1
    dma_outstanding: int = 64

    matrix_registers: ClassVar[int] = 64
    imem_bytes: ClassVar[int] = 128 * 1024
    vmem_banks: ClassVar[int] = 6
    vmem_bank_bytes: ClassVar[int] = 256 * 1024

    def __post_init__(self):
        if type(self.tile) is not int or self.tile not in (16, 32):
            raise ValueError("Atlas tile width must be 16 or 32")
        if type(self.mreg_banks) is not int or self.mreg_banks not in (32, 64):
            raise ValueError("64 architectural registers occupy 32 or 64 physical banks")
        if type(self.pe_rows_per_stage) is not int or self.pe_rows_per_stage < 1:
            raise ValueError("PE rows per stage must be a positive integer")

    @property
    def mreg_bank_rows(self):
        return (self.matrix_registers // self.mreg_banks) * self.tile

    @property
    def vmem_line_bytes(self):
        return self.tile                 # one E4M3 byte per column

    @property
    def vmem_lines_per_bank(self):
        return self.vmem_bank_bytes // self.vmem_line_bytes
