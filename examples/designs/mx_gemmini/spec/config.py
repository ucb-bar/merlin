"""Profiled MX array, scale windows and optional vector port."""

from dataclasses import dataclass

from merlin.contracts.formulas import Formula, maximum
from merlin.contracts.hardware.bank_ports import RowWriters
from merlin.contracts.hardware.configuration import DMA, RTL
from merlin.contracts.hardware.geometry import Geometry
from merlin.contracts.hardware.images import BlockImage
from merlin.contracts.hardware.profile import Profile, Selection
from merlin.contracts.hardware.qualification import (
    ModelLimit,
    Resources,
    Sources,
    lines,
)
from merlin.contracts.hardware.storage import BankedMemory, KiB
from merlin.contracts.hardware.windows import ProductWindows, ResultPanels
from merlin.contracts.isa.ports import HostPort
from merlin.contracts.numerics.blocks import Index
from merlin.contracts.numerics.declarations import BF16
from merlin.contracts.views import Configuration, Record

MESHES = (4, 8, 16, 32)
FP8_MESHES = (8, 16, 32)
PACKED_MESHES = (4, 8, 16)
PROJECTION = "fp8"

# The scale block counts elements. DMA widths and alignments count bytes.
SCALE_BLOCK = 32
RESULT_BITS = BF16.bits
# Each accumulator entry holds a 2 × 2 tile of BF16.
ACCUMULATOR_GROUP = 2
RESULTS_PER_ENTRY = ACCUMULATOR_GROUP ** 2
ACCUMULATOR_BITS = RESULTS_PER_ENTRY * RESULT_BITS
ACCUMULATOR_LANE_BYTES = ACCUMULATOR_BITS // 8
CONV_SLOTS = 2
SCALE_DMA_BYTES = 32
HOST_DMA = DMA(max_bytes=64, address_bits=40, beat_bytes=64, aligned_to=1)
ADDRESS_BITS = HOST_DMA.address_bits
# Scale and table transfers go directly to TileLink, bypassing the host TLB.
PHYSICAL_BITS = 32
OFFSET_BITS = 32
SCALE_WORD_BYTES = 8
# The LUT loader assembles whole 64-bit words independently of the scale port.
LUT_WORD_BYTES = 8
LUT_TABLES_PER_BANK = 64
# A queue per unit, with one write per bank. The fused operation adds a fifth stage.
VPU_WRITERS = RowWriters("VPU_EXEC", "scratchpad", units=2, depth=8, stall_at=4, in_flight=5, interlock_read_banks=True)
VISIBILITY = "Fence before host observation. Bind the selected MX hardware and platform completion event."

XLEN = 64
ROCC_OPCODE = 0x7B
HOST = HostPort(
    port="io_cmd_bits", base=0x80000000, extensions="imafdc",
    logging=("printf", "putchar", "printMatrix", "printhex", "printstr", "sprintf", "vprintfmt"),
    exits=("exit", "abort", "tohost_exit"),
)
IMAGE = BlockImage(
    namespace="mx_gemmini", model="spike-mx", revision_field="gemmini_revision",
    layout="requant_scale_layout", scale_axes=("column_group", "row"),
    ordered_outputs={
        "output_tile_major_bf16": "physical16",
        "tile_major_fp8": "tiled8",
        "group_major_e8m0_scales": "group_major8",
    },
    host_word_bytes=SCALE_DMA_BYTES, scale_word_bytes=SCALE_WORD_BYTES,
)


def entries_per_row(dim: Index, block: Index) -> Index:
    """MxGeom.R keeps at least half a scale block of entries in an accumulator row."""
    half = block // 2
    return maximum(dim, half) if isinstance(dim, Formula) else max(dim, half)


@dataclass(frozen=True)
class MxGemminiConfig:
    dim: int = 16
    dma = HOST_DMA
    scale_elements_per_half = 4096  # Logical capacity per operand, independent of bank placement.

    def __post_init__(self) -> None:
        if type(self.dim) is not int or self.dim not in MESHES:
            raise ValueError("expected a profiled MX mesh dimension")

    @property
    def scratchpad(self) -> BankedMemory:
        capacity = (128 if self.dim == 4 else 256) * KiB
        return BankedMemory(capacity, banks=4, row_bytes=self.dim, rtl="storage.ScratchpadBank.mem")

    @property
    def accumulator_entries(self) -> int:
        return entries_per_row(self.dim, SCALE_BLOCK)

    @property
    def result_columns(self) -> int:
        return ACCUMULATOR_GROUP * self.accumulator_entries

    @property
    def accumulator(self) -> BankedMemory:
        # The standalone build uses two banks. ConfigsMx.mesh selects one for the resized arrays.
        return BankedMemory(
            64 * KiB, banks=2 if self.dim == 16 else 1, row_bytes=ACCUMULATOR_LANE_BYTES * self.accumulator_entries,
            rtl="storage.AsymmetricTwoPortSyncMem.banks",
        )

    @property
    def row_bits(self) -> int:
        return max(self.scratchpad.address_bits, self.accumulator.address_bits)

    @property
    def scale_memory(self) -> BankedMemory:
        # Four-byte lines split each of the eight banks into even and odd rows.
        banks = 16 if self.dim < SCALE_WORD_BYTES else 8
        return BankedMemory(16 * KiB, banks=banks, row_bytes=self.dim, rtl="storage.ScalingFactorMem.subs")

    @property
    def mixed_products(self) -> bool:
        """The largest mesh is specialized to E4M3."""
        return self.dim in PACKED_MESHES

    @property
    def codebook_tables(self) -> int:
        return LUT_TABLES_PER_BANK if self.mixed_products else 0

    @property
    def codebooks_per_half(self) -> int:
        return self.windows.codebooks_per_half

    @property
    def significand_fragment_bits(self) -> int:
        return 3 if self.mixed_products else 2

    @property
    def windows(self) -> ProductWindows:
        # LoopMatmul and ExecuteController share four quadrants of each result panel.
        panels = ResultPanels(
            rows=ACCUMULATOR_GROUP * self.dim, columns=self.result_columns,
            rows_per_word=ACCUMULATOR_GROUP,
            full_column_groups=self.dim < self.accumulator_entries,
        )
        return ProductWindows(
            group=SCALE_BLOCK, alignment=IMAGE.scale_word_bytes, result="bf16", result_bytes=RESULT_BITS // 8,
            scale_elements_per_half=self.scale_elements_per_half, codebook_tables=self.codebook_tables,
            panels=panels, scale_count_bits=8,
        )


CONFIG = MxGemminiConfig()


def configuration(cfg: MxGemminiConfig) -> Configuration:
    # Resolve the selected packing only after the encoding and format declarations are available.
    from .nums import SELECTED

    native_projection = cfg.windows.projection(cfg.dim, SELECTED.elements_per_byte, multiple_of_eight=True)
    geometry = Geometry(
        mesh_dim=cfg.dim, projection=PROJECTION,
        scale_block=SCALE_BLOCK, row_address_bits=cfg.row_bits,
    )
    geometry.rows("scratchpad", cfg.scratchpad)
    geometry.rows("accumulator", cfg.accumulator)
    return geometry.export(
        IMAGE.namespace, platform={"native_projection": native_projection}, domains={"mesh_dim": MESHES},
        xlen=XLEN, rocc_opcode=ROCC_OPCODE, dma=cfg.dma,
        vector_lanes=cfg.scratchpad.lanes(RESULT_BITS), bf16_results_per_row=cfg.accumulator.lanes(RESULT_BITS),
        codebook_tables=cfg.codebook_tables, codebooks_per_half=cfg.codebooks_per_half,
        mixed_products=cfg.mixed_products, significand_fragment_bits=cfg.significand_fragment_bits,
        unresolved=(("Instruction field widths describe this selected snapshot. "
                     "Regenerate and qualify the catalog before selecting another configuration."),),
    )


CIRCT = RTL(
    name="gemmini-mx", top="Gemmini", commands=("Gemmini:io_cmd_bits_*",),
    packed_inputs=("Gemmini/mx_requantizer/quantLut:io_lut_write_*",),
    env_target="gemmini_mx",
)
if CIRCT.commands != (f"{CIRCT.top}:{HOST.port}_*",):
    raise ValueError("extractor pin must match the host command bus")

RTL_SOURCES = Sources(CIRCT.name, "6ef699ba", "src/main/scala/gemmini")


def controller(unit: str) -> str:
    return f"{unit}.scala (gemmini {RTL_SOURCES.revision})"


ISSUE = RTL_SOURCES.cite(
    "One ready grant per queue, subject to downstream readiness and dependencies",
    lines("ReservationStation.scala", (618, 646)),
    lines("Controller.scala", (1440, 1453), (1640, 1683)),
)
STORE_ORDER = RTL_SOURCES.cite(
    "mx_ordered_store_configs enabled, only stores that consume a setting wait for it",
    lines("GemminiConfigs.scala", (87, 87)),
    lines("Controller.scala", (1120, 1147), (1154, 1174), (1807, 1814), (1834, 1854)),
    lines("ReservationStation.scala", (441, 445), (495, 501)),
)
VPU_PROFILE = Profile(
    schema="mx_gemmini.target_profile.v2", transport="rocket_rocc", qualification="structural_unqualified",
    revisions={IMAGE.revision_field: CIRCT.top, "mxgen_revision": "MxGen"},
    sources=(
        "chipyard/GemminiConfigs.scala", RTL_SOURCES.file("ConfigsMx.scala"), RTL_SOURCES.file("GemminiISA.scala"),
        RTL_SOURCES.file("vpu/Vpu.scala"), RTL_SOURCES.file("vpu/VpuMath.scala"),
    ),
    source_pins={"MxGemminiRocketConfig": "6e26b38f681deeed9fb2e486f41ad9523acde553a46922c14f8b10a904a5b558"},
)


def select_vpu(cfg: MxGemminiConfig, profile: Record) -> Selection:
    """The DIM16 Rocket build has two BF16 units, each processing one scratchpad row."""
    selected = VPU_PROFILE.select(profile)
    resources = Resources(selected)
    mesh = resources.has_geometry(mesh_rows=cfg.dim, mesh_columns=cfg.dim, tile_rows=1, tile_columns=1)
    if cfg.dim != 16 or not mesh or not resources.provides(vpu=True):
        raise ValueError("MX scalar compiler requires the DIM16 Rocket VPU geometry")
    scratchpad = cfg.scratchpad
    storage = resources.provides(
        scratchpad_bytes=scratchpad.size, scratchpad_banks=scratchpad.banks,
        accumulator_bytes=cfg.accumulator.size, accumulator_banks=cfg.accumulator.banks,
    )
    units = resources.resource_count("vpu_config", "units")
    lanes = resources.resource_count("vpu_config", "lanes")
    if units != VPU_WRITERS.units or lanes != scratchpad.lanes(RESULT_BITS) or not storage:
        raise ValueError("MX VPU profile and selected design disagree on storage or VPU resources")
    return selected


UNRESOLVED = (
    "The native loop owns weight reuse; a software-visible PE weight-slot count is unspecified.",
    (
        "Native projection uses separate scale and codebook windows per loop half. See "
        "config.py for limits. The physical scale banks do not define the logical window mapping "
        "or arbitration."
    ),
    "The DMA bound covers operand rows. Wider accumulator-type loads require an explicit row width.",
    "Bind the selected MX hardware implementation and memory visibility before claiming device execution.",
)

# Keep the simulator's reported capacity separate from the physical array.
MODEL_LIMITS = ModelLimit(IMAGE.model, "sims/functional.json#options/0/binaries/gemmini-params").record(
    accumulator_rows=512,
    pins={
        "spike": "437f312a1be92e0876a671a95f6863c34040c59e244f2e8092f43041dd498eff",
        "params": "ffbe72e15d45ff54c28618ed0eeb76f4a816aa6b2914120b93c4963894effc0b",
        "extension": "f44dcf511bab2a4e2acd8822843e762cf4b05a654450cb74c182228396f23406",
    },
)

EFFECT_SOURCES = [
    RTL_SOURCES.cite("tiled A, B end, shared accumulator groups and scratchpad stores",
                     lines("LoopMatmul.scala", (441, 473), (1623, 1625), (1674, 1684), (1991, 1996), (2104, 2126))),
    RTL_SOURCES.cite("E8M0 transfer and K group addressing",
                     lines("Controller.scala", (456, 493)),
                     lines("ScaleFactorMem.scala", (133, 150), (223, 227), (244, 270))),
    RTL_SOURCES.cite("opposite activation half for matmul, half zero for SPAD_REQUANT",
                     lines("MxRequantizer.scala", (600, 615), (640, 658)),
                     lines("SpadRequant.scala", (28, 53))),
    RTL_SOURCES.cite("VPU row operands, writeback, dependencies and bank arbitration",
                     lines("vpu/Vpu.scala", (10, 24), (36, 55), (140, 153), (205, 223)),
                     lines("ReservationStation.scala", (421, 431), (513, 515), (526, 539)),
                     lines("Scratchpad.scala", (770, 814), (1007, 1013))),
    f"CIRCT: {CONFIG.scale_memory.rtl} and {CONFIG.accumulator.rtl}",
    "spec/isa_encoding.py: VPU_OPS selectors 3 and 4",
    "spec/sw.py: MxGemminiSoftware.vector",
    f"CIRCT: {CONFIG.scratchpad.rtl}",
]
