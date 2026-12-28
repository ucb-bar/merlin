"""Profiled MX array and local-memory geometry."""

from dataclasses import dataclass

from merlin.contracts.hardware.configuration import RTL, configuration_record
from merlin.contracts.hardware.images import BlockImage
from merlin.contracts.hardware.profile import Profile, Selection
from merlin.contracts.hardware.storage import SRAM, BankedMemory, KiB
from merlin.contracts.isa.ports import HostPort
from merlin.contracts.views import Configuration, Record

# Rocket's RoCC interface: 64-bit source registers and the custom-3 opcode.
XLEN = 64
ROCC_OPCODE = 0x7B
HOST = HostPort(
    port="io_cmd_bits", base=0x80000000, extensions="imafdc",
    logging=("printf", "putchar", "printMatrix", "printhex", "printstr", "sprintf", "vprintfmt"),
    exits=("exit", "abort", "tohost_exit"),
)
# Elements that share one E8M0 scale.
SCALE_BLOCK = 32
# Scale DMA bus width in bytes, independent of elements per scale.
SCALE_DMA_BYTES = 32
# The elaboration's DMA (ConfigsFP.scala dma_maxbytes and aligned_to): useful bytes per row request
# and the host address alignment.
DMA_MAX_BYTES = 64
DMA_ALIGNED_TO = 1
ADDRESS_BITS = 40
OFFSET_BITS = 32
SCALE_PITCH_BITS = 24

IMAGE = BlockImage(
    namespace="mx_gemmini", model="spike-mx", revision_field="gemmini_revision",
    layout="requant_scale_layout", scale_axes=("column_group", "row"),
    ordered_outputs=dict(output_tile_major_bf16="physical16", tile_major_fp8="tiled8",
                         group_major_e8m0_scales="group_major8"),
    host_word_bytes=SCALE_DMA_BYTES, scale_word_bytes=8,
)
# Physical banks in the selected build. The sequencer owns logical placement.
SCALE_MEMORY = BankedMemory(16 * KiB, banks=8, row_bytes=16, rtl="storage.ScalingFactorMem.subs")

# The selected projection format and decoder layer.
PROJECTION = "fp8"
MODEL = "tiny"


@dataclass(frozen=True)
class MxGemminiConfig:
    dim: int = 16

    def __post_init__(self) -> None:
        if self.dim not in (4, 8, 16, 32):
            raise ValueError("expected a profiled MX mesh dimension")

    @property
    def scale_elements_per_half(self) -> int:
        return 4096

    @property
    def codebooks_per_half(self) -> int:
        """Loop-managed input codebooks available to either ping-pong half."""
        return self.codebook_tables // 2

    @property
    def codebook_tables(self) -> int:
        return 0 if self.dim == 32 else 64

    @property
    def mixed_products(self) -> bool:
        """The E4M3-only array specializes the PE to a single product."""
        return self.dim != 32

    @property
    def significand_fragment_bits(self) -> int:
        # The E4M3-only profile forms its 4x4 product from two-bit halves.
        return 3 if self.mixed_products else 2

    @property
    def scratchpad(self) -> BankedMemory:
        capacity = (128 if self.dim == 4 else 256) * KiB
        return BankedMemory(capacity, banks=4, row_bytes=self.dim, rtl="storage.ScratchpadBank.mem")

    @property
    def accumulator(self) -> SRAM:
        # Each physical lane occupies eight bytes. The profile leaves the bank partition open.
        return SRAM(64 * KiB, banks=None, row_bytes=8 * self.dim, rtl="storage.AsymmetricTwoPortSyncMem.banks")

    @property
    def row_bits(self) -> int:
        return max(14, self.scratchpad.address_bits)


CONFIG = MxGemminiConfig()


def loop_resources(cfg: MxGemminiConfig, elements_per_byte: int) -> Record:
    """Physical constraints. The compiler chooses tiling, issue order and buffer reuse."""
    return dict(
        contiguous_operands=True,
        m_and_n_multiple=cfg.dim * elements_per_byte,
        m_and_n_multiple_of_eight=True,
        k_multiple=SCALE_BLOCK,
        scale_layouts=dict(a=f"[K/{SCALE_BLOCK}][M]", b=f"[K/{SCALE_BLOCK}][N]"),
        buffer_alignment=dict(scales_and_luts_bytes=8, bf16_output_bytes=2),
        loop_storage=dict(
            scratchpad_halves=2, accumulator_halves=2,
            scale_elements_per_half=cfg.scale_elements_per_half,
            codebook_tables_per_half=cfg.codebooks_per_half,
        ),
        row_pitch_bytes=dict(a="K", b="N // elements_per_byte", store="2 * elements_per_byte * N"),
    )


def configuration(cfg: MxGemminiConfig, *, native_projection: Record) -> Configuration:
    """Selected parameters, named constants and the source parameter domain."""
    spad, acc = cfg.scratchpad, cfg.accumulator
    geometry = dict(
        mesh_dim=cfg.dim, projection=PROJECTION, model=MODEL, scale_block=SCALE_BLOCK,
        scratchpad_rows=spad.rows, row_address_bits=cfg.row_bits,
        accumulator_rows=acc.rows,
    )
    return configuration_record(
        "mx_gemmini",
        parameters=dict(geometry, native_projection=native_projection),
        export_parameters=geometry,
        domains=dict(mesh_dim=(4, 8, 16, 32)),
        xlen=XLEN, rocc_opcode=ROCC_OPCODE, dma_max_bytes=DMA_MAX_BYTES, dma_aligned_to=DMA_ALIGNED_TO,
        scratchpad_bytes=spad.size, scratchpad_banks=spad.banks,
        scratchpad_bank_bytes=spad.bank_bytes, vector_lanes=spad.lanes(16),
        scratchpad_address_bits=spad.address_bits, codebook_tables=cfg.codebook_tables,
        codebooks_per_half=cfg.codebooks_per_half, mixed_products=cfg.mixed_products,
        significand_fragment_bits=cfg.significand_fragment_bits, accumulator_bytes=acc.size,
        accumulator_row_bytes=acc.row_bytes, bf16_results_per_row=acc.lanes(16),
        unresolved=(("Instruction field widths describe this selected snapshot. "
                     "Regenerate and qualify the catalog before selecting another configuration."),),
    )


CIRCT = RTL(
    name="gemmini-mx",
    top="Gemmini",
    commands=("Gemmini:io_cmd_bits_*",),
    packed_inputs=("Gemmini/mx_requantizer/quantLut:io_lut_write_*",),
    env_target="gemmini_mx",
)


VPU_PROFILE = Profile(
    schema="mx_gemmini.target_profile.v2", transport="rocket_rocc", qualification="structural_unqualified",
    revisions={"gemmini_revision": "Gemmini", "mxgen_revision": "MxGen"},
    sources=("src/main/scala/gemmini/GemminiISA.scala", "src/main/scala/gemmini/vpu/Vpu.scala"),
)


def select_vpu(cfg: MxGemminiConfig, profile: Record) -> Selection:
    """Select the DIM16 Rocket VPU ABI supported by the placed backend."""
    selected = VPU_PROFILE.select(profile)
    geometry, resources = selected.geometry, selected.resources
    expected = {"mesh_rows": cfg.dim, "mesh_columns": cfg.dim, "tile_rows": 1, "tile_columns": 1}
    if cfg.dim != 16 or geometry != expected or resources.get("vpu") is not True:
        raise ValueError("MX scalar compiler requires the DIM16 Rocket VPU geometry")
    scratchpad = cfg.scratchpad
    vpu = resources.get("vpu_config")
    if (not isinstance(vpu, dict) or type(vpu.get("units")) is not int or vpu["units"] < 1
            or scratchpad.row_bytes != cfg.dim
            or resources.get("scratchpad_bytes") != scratchpad.size
            or resources.get("scratchpad_banks") != scratchpad.banks
            or resources.get("accumulator_bytes") != cfg.accumulator.size):
        raise ValueError("MX VPU profile and selected design disagree on storage or VPU resources")
    return selected


UNRESOLVED = (
    "The source host profile specifies accumulator row capacity but not its bank partition.",
    "The native loop owns weight reuse; a software-visible PE weight-slot count is unspecified.",
    "Native projection uses separate scale and codebook windows per loop half. See "
    "config.py for limits. The physical scale banks do not define the logical window mapping "
    "or arbitration.",
    "The DMA bound covers operand rows. Wider accumulator-type loads require an explicit row width.",
    "Bind the selected MX hardware implementation and memory visibility before claiming device execution.",
)

MODEL_LIMITS = {
    "spike-mx": {
        "accumulator_rows": 512,
        "source": "sims/functional.json#options/0/binaries/gemmini-params",
        "spike_sha256": "437f312a1be92e0876a671a95f6863c34040c59e244f2e8092f43041dd498eff",
        "params_sha256": "ffbe72e15d45ff54c28618ed0eeb76f4a816aa6b2914120b93c4963894effc0b",
        "extension_sha256": "f44dcf511bab2a4e2acd8822843e762cf4b05a654450cb74c182228396f23406",
    }
}


EFFECT_SOURCES = [
    "gemmini-mx 573c801c LoopMatmul.scala:442-478,1623-1640,1908-1955,2016-2027 (tiled A, B end, shared accumulator groups and scratchpad stores)",
    "gemmini-mx 573c801c Controller.scala:470-488 and ScaleFactorMem.scala:236-250 (E8M0 transfer and K group addressing)",
    "gemmini-mx 573c801c MxRequantizer.scala:647-699 (opposite activation half for matmul, half zero for SPAD_REQUANT)",
    "CIRCT: storage.ScalingFactorMem.subs and storage.AsymmetricTwoPortSyncMem.banks",
    "spec/isa_encoding.py: VPU_OPS selectors 3 and 4",
    "spec/sw.py: scalar_vpu_binding",
    "CIRCT: storage.ScratchpadBank.mem",
    "src/main/scala/gemmini/SpadRequant.scala: SpadRequantRows, for full non-LUT E4M3 tiles",
    "src/main/scala/gemmini/MxRequantizer.scala: group * M_rows + row, with 32-byte scale DMA words",
]
