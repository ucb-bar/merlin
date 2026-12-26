"""Geometry of one Atlas build. VMEM addresses count tile-width lines."""

from dataclasses import dataclass
from typing import ClassVar

REVISION = "0079c0541111197741a231c002e3843fa6f545b2"
PROFILE = "atlas-native-default-0079c054"

# Address map seen by the host and the scalar core.
IMEM_BASE, CSR_BASE, VMEM_BASE = 0x00020000, 0x00040000, 0x20000000
CSR_BYTES, CSR_IMPLEMENTED_BYTES = 0x1000, 32

# The tile's links to the surrounding SoC.
PLATFORM = {
    "peripheral_bytes": 8, "system_bytes": 32, "system_max_transfer_bytes": 4096, "peripheral_block_bytes": 64,
    "host_source_bits": 4, "address_bits": 64, "peripheral_clock": "core", "system_clock": "core", "monitors": True,
}


@dataclass(frozen=True)
class AtlasConfig:
    tile: int = 32
    mreg_banks: int = 32
    inner_product_cuts: tuple[int, ...] = (1,)  # pipeline stage cuts of the MXU1 inner-product tree
    pe_rows_per_stage: int = 1
    dma_outstanding: int = 64

    matrix_registers: ClassVar[int] = 64
    imem_bytes: ClassVar[int] = 128 * 1024
    vmem_banks: ClassVar[int] = 6
    vmem_bank_bytes: ClassVar[int] = 256 * 1024
    dma_channels: ClassVar[int] = 8
    dma_max_bytes: ClassVar[int] = 4096
    weight_slots: ClassVar[int] = 2
    accumulators: ClassVar[int] = 2
    systolic_trackers: ClassVar[int] = 3
    inner_product_trackers: ClassVar[int] = 2

    def __post_init__(self):
        if type(self.tile) is not int or self.tile not in (16, 32):
            raise ValueError("Atlas tile width must be 16 or 32")
        if type(self.mreg_banks) is not int or self.mreg_banks not in (32, 64):
            raise ValueError("64 architectural registers occupy 32 or 64 physical banks")
        if type(self.pe_rows_per_stage) is not int or self.pe_rows_per_stage < 1:
            raise ValueError("PE rows per stage must be a positive integer")
        if self.vmem_bank_bytes < self.vmem_line_bytes or self.vmem_bank_bytes & (self.vmem_bank_bytes - 1):
            raise ValueError("a VMEM bank holds a power-of-two number of bytes and at least one line")
        if self.dma_outstanding < 1 or 1 << self.dma_source_bits != self.dma_outstanding:
            raise ValueError("every outstanding DMA transfer needs its own link source ID")

    @property
    def mreg_bank_rows(self):
        return (self.matrix_registers // self.mreg_banks) * self.tile

    @property
    def vmem_line_bytes(self):
        return self.tile                 # one E4M3 byte per column

    @property
    def vmem_lines_per_bank(self):
        return self.vmem_bank_bytes // self.vmem_line_bytes

    @property
    def vmem_lines(self):
        return self.vmem_banks * self.vmem_lines_per_bank

    @property
    def vmem_bytes(self):
        return self.vmem_lines * self.vmem_line_bytes

    @property
    def bf16_lanes(self):
        return self.tile // 2           # one BF16 row spans an MREG pair

    @property
    def dma_source_bits(self):
        return (self.dma_outstanding - 1).bit_length()


def configuration(cfg):
    line_bits = (cfg.vmem_lines - 1).bit_length()
    byte_bits = (cfg.vmem_bytes - 1).bit_length()
    return {
        "schema": "merlin.design.config",
        "target": "atlas",
        "parameters": {
            "tile": cfg.tile, "mreg_banks": cfg.mreg_banks, "vmem_banks": cfg.vmem_banks,
            "vmem_bank_bytes": cfg.vmem_bank_bytes, "vmem_line_bytes": cfg.vmem_line_bytes,
            "imem_bytes": cfg.imem_bytes, "dma_channels": cfg.dma_channels, "dma_inflight": cfg.dma_outstanding,
            "pe_rows_per_stage": cfg.pe_rows_per_stage, **PLATFORM,
            "inner_product_cuts": list(cfg.inner_product_cuts),
        },
        "constants": {
            "REVISION": REVISION, "PROFILE": PROFILE,
            "TILE": cfg.tile, "LAST_TILE_ROW": cfg.tile - 1,
            "MREGS": cfg.matrix_registers, "MREG_INDEX_MASK": cfg.matrix_registers - 1,
            "MREG_BANKS": cfg.mreg_banks, "MREG_BANK_ROWS": cfg.mreg_bank_rows, "MREG_ROW_BYTES": cfg.tile,
            "MREG_PAIR_SIZE": 2, "BF16_LANES_PER_MREG_ROW": cfg.bf16_lanes, "BF16_TILE_BEATS": 2 * cfg.tile,
            "VMEM_BANKS": cfg.vmem_banks, "VMEM_BANK_BYTES": cfg.vmem_bank_bytes,
            "VMEM_LINE_BYTES": cfg.vmem_line_bytes, "VMEM_LINES_PER_BANK": cfg.vmem_lines_per_bank,
            "VMEM_LINES": cfg.vmem_lines, "VMEM_BYTES": cfg.vmem_bytes,
            "VMEM_BANK_BITS": max(1, (cfg.vmem_banks - 1).bit_length()),
            "VMEM_ROW_BITS": (cfg.vmem_lines_per_bank - 1).bit_length(),
            "VMEM_LINE_ADDRESS_BITS": line_bits, "VMEM_BYTE_ADDRESS_BITS": byte_bits,
            "VMEM_LINE_MASK": (1 << line_bits) - 1, "VMEM_BYTE_MASK": (1 << byte_bits) - 1,
            "IMEM_BASE": IMEM_BASE, "IMEM_BYTES": cfg.imem_bytes, "CSR_BASE": CSR_BASE, "CSR_BYTES": CSR_BYTES,
            "CSR_IMPLEMENTED_BYTES": CSR_IMPLEMENTED_BYTES, "VMEM_BASE": VMEM_BASE,
            "DMA_CHANNELS": cfg.dma_channels, "DMA_BEAT_BYTES": cfg.vmem_line_bytes,
            "DMA_INFLIGHT": cfg.dma_outstanding, "PE_ROWS_PER_STAGE": cfg.pe_rows_per_stage,
            "DMA_MAX_BYTES": cfg.dma_max_bytes, "DMA_SOURCE_BITS": cfg.dma_source_bits,
            # Every outstanding transfer owns one link source ID.
            "DMA_SOURCE_IDS": 1 << cfg.dma_source_bits, "DMA_LINK_SOURCE_IDS": cfg.dma_outstanding,
            "VPU_LANES": cfg.bf16_lanes, "VPU_ROW_LANES": 2 * cfg.bf16_lanes,
            "WEIGHT_SLOTS": cfg.weight_slots, "ACCUMULATORS": cfg.accumulators,
            "SYSTOLIC_TRACKERS": cfg.systolic_trackers, "INNER_PRODUCT_TRACKERS": cfg.inner_product_trackers,
            "INNER_PRODUCT_CUTS": list(cfg.inner_product_cuts),
        },
        "domains": {
            "tile": {"role": "architectural", "values": [16, 32]},
            "mreg_banks": {"role": "microarchitectural", "values": [32, 64]},
            "inner_product_cuts": {"role": "microarchitectural", "values": []},
            "vmem_line_bytes": {"role": "derived", "values": []},
        },
        "unresolved": ["Instruction field widths describe this selected snapshot. "
                       "Regenerate and qualify the catalog before selecting another configuration."],
    }


# RTL cut points used to extract independent hardware evidence.
CIRCT = {
  "name": "atlas",
  "top": "AtlasCore",
  "commands": ["AtlasCore/scalar/decoder:io_instr"],
  "register_arrays": [
    "AtlasCore/scalar/scaleRF:reg",
    "AtlasCore/mxu0/wbuf:weightSlot0",
    "AtlasCore/mxu0/wbuf:weightSlot1",
    "AtlasCore/mxu1/wbuf:weightSlot0",
    "AtlasCore/mxu1/wbuf:weightSlot1"
  ]
}
