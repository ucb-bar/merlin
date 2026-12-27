"""Geometry of one Atlas build. VMEM addresses count tile-width lines."""

from dataclasses import asdict, dataclass
from typing import ClassVar

from merlin.contracts.hardware.configuration import RTL, Domain, configuration_record
from merlin.contracts.isa.ports import WordPort
from merlin.contracts.views import Configuration

REVISION = "0079c0541111197741a231c002e3843fa6f545b2"
PROFILE = "atlas-native-default-0079c054"

# Address map seen by the host and the scalar core.
IMEM_BASE, CSR_BASE, VMEM_BASE = 0x00020000, 0x00040000, 0x20000000
CSR_BYTES, CSR_IMPLEMENTED_BYTES = 0x1000, 32

# The tile's links to the surrounding SoC.
@dataclass(frozen=True)
class Platform:
    peripheral_bytes: int = 8
    system_bytes: int = 32
    system_max_transfer_bytes: int = 4096
    peripheral_block_bytes: int = 64
    host_source_bits: int = 4
    address_bits: int = 64
    peripheral_clock: str = "core"
    system_clock: str = "core"
    monitors: bool = True


PLATFORM = Platform()
INSTRUCTIONS = WordPort(signal="io_instr", decoder="ScalarDecoder", registers="scalar_register",
                        reset_zero=True, csrs=("0xC10-0xC11",))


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
    frame_bytes: ClassVar[int] = 1 << 20  # Shared checker aperture
    frame_guard_bytes: ClassVar[int] = 32
    dma_channels: ClassVar[int] = 8
    dma_max_bytes: ClassVar[int] = 4096
    weight_slots: ClassVar[int] = 2
    accumulators: ClassVar[int] = 2
    systolic_trackers: ClassVar[int] = 3
    inner_product_trackers: ClassVar[int] = 2

    def __post_init__(self) -> None:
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
    def mreg_bank_rows(self) -> int:
        return (self.matrix_registers // self.mreg_banks) * self.tile

    @property
    def vmem_line_bytes(self) -> int:
        return self.tile                 # one E4M3 byte per column

    @property
    def vmem_lines_per_bank(self) -> int:
        return self.vmem_bank_bytes // self.vmem_line_bytes

    @property
    def vmem_lines(self) -> int:
        return self.vmem_banks * self.vmem_lines_per_bank

    @property
    def vmem_bytes(self) -> int:
        return self.vmem_lines * self.vmem_line_bytes

    @property
    def bf16_lanes(self) -> int:
        return self.tile // 2           # one BF16 row spans an MREG pair

    @property
    def dma_source_bits(self) -> int:
        return (self.dma_outstanding - 1).bit_length()


CONFIG = AtlasConfig()


def configuration(cfg: AtlasConfig) -> Configuration:
    line_bits = (cfg.vmem_lines - 1).bit_length()
    byte_bits = (cfg.vmem_bytes - 1).bit_length()
    geometry = dict(
        tile=cfg.tile, mreg_banks=cfg.mreg_banks, vmem_banks=cfg.vmem_banks,
        vmem_bank_bytes=cfg.vmem_bank_bytes, vmem_line_bytes=cfg.vmem_line_bytes, imem_bytes=cfg.imem_bytes,
        dma_channels=cfg.dma_channels, dma_inflight=cfg.dma_outstanding,
        pe_rows_per_stage=cfg.pe_rows_per_stage, inner_product_cuts=list(cfg.inner_product_cuts),
    )
    return configuration_record(
        "atlas",
        parameters=geometry | asdict(PLATFORM),
        export_parameters=geometry,
        domains=dict(
            tile=(16, 32),
            mreg_banks=Domain("microarchitectural", (32, 64)),
            inner_product_cuts=Domain("microarchitectural"),
            vmem_line_bytes=Domain("derived"),
        ),
        revision=REVISION, profile=PROFILE, last_tile_row=cfg.tile - 1, mregs=cfg.matrix_registers,
        mreg_index_mask=cfg.matrix_registers - 1, mreg_bank_rows=cfg.mreg_bank_rows,
        mreg_row_bytes=cfg.tile, mreg_pair_size=2, bf16_lanes_per_mreg_row=cfg.bf16_lanes,
        bf16_tile_beats=2 * cfg.tile, vmem_lines_per_bank=cfg.vmem_lines_per_bank,
        vmem_lines=cfg.vmem_lines, vmem_bytes=cfg.vmem_bytes,
        vmem_bank_bits=max(1, (cfg.vmem_banks - 1).bit_length()),
        vmem_row_bits=(cfg.vmem_lines_per_bank - 1).bit_length(), vmem_line_address_bits=line_bits,
        vmem_byte_address_bits=byte_bits, vmem_line_mask=(1 << line_bits) - 1,
        vmem_byte_mask=(1 << byte_bits) - 1, imem_base=IMEM_BASE, csr_base=CSR_BASE, csr_bytes=CSR_BYTES,
        csr_implemented_bytes=CSR_IMPLEMENTED_BYTES, vmem_base=VMEM_BASE,
        dma_beat_bytes=cfg.vmem_line_bytes, dma_max_bytes=cfg.dma_max_bytes,
        dma_source_bits=cfg.dma_source_bits, dma_source_ids=1 << cfg.dma_source_bits,
        dma_link_source_ids=cfg.dma_outstanding, vpu_lanes=cfg.bf16_lanes, vpu_row_lanes=2 * cfg.bf16_lanes,
        weight_slots=cfg.weight_slots, accumulators=cfg.accumulators,
        systolic_trackers=cfg.systolic_trackers, inner_product_trackers=cfg.inner_product_trackers,
        unresolved=(("Instruction field widths describe this selected snapshot. "
                     "Regenerate and qualify the catalog before selecting another configuration."),),
    )


CIRCT = RTL(
    name="atlas",
    top="AtlasCore",
    commands=("AtlasCore/scalar/decoder:io_instr",),
    register_arrays=(
        "AtlasCore/scalar/scaleRF:reg",
        "AtlasCore/mxu0/wbuf:weightSlot0", "AtlasCore/mxu0/wbuf:weightSlot1",
        "AtlasCore/mxu1/wbuf:weightSlot0", "AtlasCore/mxu1/wbuf:weightSlot1",
    ),
)
