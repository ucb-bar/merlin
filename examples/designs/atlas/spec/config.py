"""Geometry of one Atlas build. VMEM addresses count tile-width lines."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import ClassVar

from merlin.contracts.formulas import Symbols
from merlin.contracts.hardware.configuration import RTL, Domain
from merlin.contracts.hardware.geometry import Geometry, PhysicalStorage
from merlin.contracts.hardware.images import ImageLayout, WordImage
from merlin.contracts.hardware.storage import BankedMemory, KiB
from merlin.contracts.isa.ports import WordPort
from merlin.contracts.isa.rv32 import XLEN
from merlin.contracts.views import Configuration, Record

REVISION = "0079c0541111197741a231c002e3843fa6f545b2"
PROFILE = "atlas-native-default-0079c054"
MATRIX_ENGINES = (0, 1)
# Both PushAccBF16 sequencers split the row at lane 16.
TILE = 32
REGISTERS_PER_BF16_ROW = 2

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
    address_bits: int = 64          # DMA command
    system_address_bits: int = 37   # EE290SimConfig TileLink A channel
    system_source_bits: int = 6
    peripheral_clock: str = "core"
    system_clock: str = "core"
    monitors: bool = True
    # Obligations at the system boundary, even when the scalar core has halted.
    visibility: ClassVar[str] = (
        "Bind the DRAM aperture, cache visibility and bus response guarantees or error "
        "recovery. Drain DMA before reset or isolate all pre-reset responses, including "
        "on the reset edge."
    )


PLATFORM = Platform()
WORD_BYTES = XLEN // 8
IMAGE = WordImage(
    namespace="atlas", revision=REVISION, stage="atlas-machine.mlir", emitter_digest="atlas_emit_sha256",
    layouts={
        "f8E4M3FN": ImageLayout("fp8_e4m3fn", "row_major", 1),
        "bf16": ImageLayout("bf16", "bf16_column_halves", 2),
    },
    product_policy="mxu0-e4m3-ordered-bf16-finite-v1",
    pack_policy="fp8-e4m3-scaled-e8m0-rtl-rne-flush-clamp-0-255-v1",
)
# ScalarRegFile hardwires x0. Neither reset nor host start clears x1–x31.
INSTRUCTIONS = WordPort(signal="io_instr", decoder="ScalarDecoder", registers="scalar_register",
                        reset_zero=False, csrs=("0xC10-0xC11",))


@dataclass(frozen=True)
class AtlasConfig:
    matrix_registers: ClassVar[int] = 64
    tile: int = TILE
    mreg_banks: int = matrix_registers // 2
    inner_product_cuts: tuple[int, ...] = (1,)  # pipeline stage cuts of the MXU1 inner-product tree
    dma_outstanding: int = 64

    imem_bytes: ClassVar[int] = 128 * KiB
    vmem_banks: ClassVar[int] = 6
    vmem_bank_bytes: ClassVar[int] = 256 * KiB
    frame_bytes: ClassVar[int] = 1 << 20  # Shared checker aperture
    frame_guard_bytes: ClassVar[int] = 32
    dma_channels: ClassVar[int] = 8
    dma_max_bytes: ClassVar[int] = 4096
    weight_slots: ClassVar[int] = 2
    accumulators: ClassVar[int] = 2
    systolic_trackers: ClassVar[int] = 3
    inner_product_trackers: ClassVar[int] = 2

    def __post_init__(self) -> None:
        if type(self.tile) is not int or self.tile != TILE:
            raise ValueError(f"the BF16 register pair requires a tile width of {TILE}")
        # MregParams pairs registers i and i + numMregBanks in the same SRAM.
        if type(self.mreg_banks) is not int or 2 * self.mreg_banks != self.matrix_registers:
            raise ValueError("each matrix register bank holds exactly two registers")
        cuts = self.inner_product_cuts
        if (not isinstance(cuts, tuple) or any(type(c) is not int or not 0 <= c <= 3 for c in cuts)
                or len(set(cuts)) != len(cuts)):
            raise ValueError("tree pipeline cuts must be distinct positions from 0 through 3")
        if type(self.dma_outstanding) is not int or self.dma_outstanding > 1 << PLATFORM.system_source_bits:
            raise ValueError("outstanding DMA requests exceed the TileLink source IDs")
        if self.vmem.row_bytes != PLATFORM.system_bytes:
            raise ValueError("DMA needs exactly one transfer beat per VMEM line")
        if self.vmem_bank_bytes < self.vmem.row_bytes or self.vmem_bank_bytes & (self.vmem_bank_bytes - 1):
            raise ValueError("a VMEM bank holds a power-of-two number of bytes and at least one line")
        self.geometry()  # Check physical bank and link dimensions at construction.

    @property
    def vmem(self) -> BankedMemory:
        # Each vector line contains one E4M3 byte per tile column.
        return BankedMemory(self.vmem_banks * self.vmem_bank_bytes, banks=self.vmem_banks,
                            row_bytes=self.tile, rtl="storage.Vmem.banks")

    @property
    def bf16_lanes(self) -> int:
        return self.tile // REGISTERS_PER_BF16_ROW

    @property
    def bf16_tile_beats(self) -> int:
        return self.tile * REGISTERS_PER_BF16_ROW

    def geometry(self) -> Geometry:
        g = Geometry(tile=self.tile, imem_bytes=self.imem_bytes, pe_rows_per_stage=1,
                     inner_product_cuts=self.inner_product_cuts)
        g.lines("vmem", self.vmem)
        g.registers("mreg", count=self.matrix_registers, banks=self.mreg_banks, rows=self.tile, row_bytes=self.tile)
        g.tagged_link("dma", channels=self.dma_channels, inflight=self.dma_outstanding,
                      beat_bytes=self.vmem.row_bytes, max_bytes=self.dma_max_bytes)
        return g


CONFIG = AtlasConfig()


def configuration(cfg: AtlasConfig) -> Configuration:
    return cfg.geometry().export(
        IMAGE.namespace, platform=asdict(PLATFORM), revision=REVISION, profile=PROFILE, xlen=XLEN,
        domains={
            "tile": (TILE,),
            "pe_rows_per_stage": Domain("derived"),
            "mreg_banks": Domain("derived"),
            "inner_product_cuts": Domain("microarchitectural"),
            "vmem_line_bytes": Domain("derived"),
        },
        imem_base=IMEM_BASE, vmem_base=VMEM_BASE, csr_base=CSR_BASE,
        csr_bytes=CSR_BYTES, csr_implemented_bytes=CSR_IMPLEMENTED_BYTES,
        mregs=cfg.matrix_registers, last_tile_row=cfg.tile - 1, mreg_pair_size=REGISTERS_PER_BF16_ROW,
        bf16_lanes_per_mreg_row=cfg.bf16_lanes, bf16_tile_beats=cfg.bf16_tile_beats,
        vpu_lanes=cfg.bf16_lanes, vpu_row_lanes=cfg.tile,
        weight_slots=cfg.weight_slots, accumulators=cfg.accumulators,
        systolic_trackers=cfg.systolic_trackers, inner_product_trackers=cfg.inner_product_trackers,
        unresolved=(("Instruction field widths describe this selected snapshot. "
                     "Regenerate and qualify the catalog before selecting another configuration."),),
    )


# The extractor reads these pins without importing the Python specification.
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


def storage(cfg: AtlasConfig) -> PhysicalStorage:
    """Use the same register paths for the command interface and the RTL extractor."""
    v = Symbols()
    sw, hw = v.sw, v.config
    files = PhysicalStorage()
    files.bind("vmem", cfg.vmem.rtl, row_bytes=sw.vmem_line_bytes,
               rows=sw.vmem_banks * sw.vmem_bank_bytes // sw.vmem_line_bytes)
    files.bind("mreg", "storage.MregFile.banks", rows=hw.MREGS * sw.tile, row_bytes=hw.MREG_ROW_BYTES)
    files.bind("scale_registers", CIRCT.register_arrays[0], row_bytes=1, optional=True)
    for i in MATRIX_ENGINES:
        files.bind(f"mxu{i}_accumulator", "storage.AccumulationBuffers.buffer", copies=cfg.accumulators,
                   instance=f"AtlasCore/mxu{i}/accBuf", rows=hw.ACCUMULATORS * sw.tile,
                   row_bytes=sw.tile * v.bytes.accumulator)
        files.bind(f"mxu{i}_weights", f"AtlasCore/mxu{i}/wbuf:weightSlot", copies=cfg.weight_slots,
                   rows=hw.WEIGHT_SLOTS * sw.tile, row_bytes=sw.tile * v.bytes.operand, optional=True)
    if files.selectors != CIRCT.register_arrays:
        raise ValueError("physical register files disagree with the extractor pins")
    return files


def physical_storage(cfg: AtlasConfig, engines: Mapping[str, int]) -> Record:
    if sorted(engines.values()) != list(MATRIX_ENGINES):
        raise ValueError("instruction selectors disagree with the physical matrix engines")
    return storage(cfg).files


# Physical storage paths and the RTL locations establishing their layout.
SOURCES = (
    ("atlas/scalar/ScalarCore", 111, 174, 294, 377, 383, 497, 524, 533),
    ("atlas/mxu/AccumulationBuffers", 79),
    ("atlas/mxu/WeightBuffers", 55),
    ("atlas/scalar/ScalingFactorRegFile", 24),
    ("atlas/mxu/sa/PEMesh", 56),
    ("atlas/mxu/sa/SystolicArraySequencer", 428, 568),
    ("atlas/mxu/ipt/InnerProductTreesSequencer", 301, 461, 605),
    ("atlas/xlu/XLU", 138, 149, 175, 188),
    ("atlas/lsu/LSU", 164, 204, 210),
    ("atlas/vector/VectorFSM", 198, 410),
    ("atlas/vector/laneBoxes/VectorLoadImm", 39, 49),
    ("diplomatic/top/AtlasCore", 172),
    ("diplomatic/memory/DMA", 77, 81, 82, 165, 227, 228, 319),
)


EFFECT_SOURCES = [
    f"atlas-npu@{REVISION}:src/main/scala/{file}.scala:{line}"
    for file, *numbers in SOURCES for line in numbers
]
