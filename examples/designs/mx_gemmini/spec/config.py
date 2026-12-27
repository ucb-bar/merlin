"""Profiled MX array and local-memory geometry."""

from dataclasses import dataclass

from merlin.contracts.hardware.configuration import RTL, configuration_record
from merlin.contracts.hardware.profile import Profile, Selection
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
    def scratchpad_bytes(self) -> int:
        return (128 if self.dim == 4 else 256) * 1024

    @property
    def scratchpad_rows(self) -> int:
        return self.scratchpad_bytes // self.dim

    @property
    def row_bits(self) -> int:
        return max(14, self.scratchpad_address_bits)

    @property
    def accumulator_bytes(self) -> int:
        return 64 * 1024

    @property
    def accumulator_row_bytes(self) -> int:
        # One 8-byte accumulator entry per lane.
        return 8 * self.dim

    @property
    def accumulator_rows(self) -> int:
        return self.accumulator_bytes // self.accumulator_row_bytes

    @property
    def bf16_results_per_row(self) -> int:
        return self.accumulator_row_bytes // 2

    @property
    def scratchpad_address_bits(self) -> int:
        return (self.scratchpad_rows - 1).bit_length()

    @property
    def vector_lanes(self) -> int:
        return self.dim // 2

    @property
    def scratchpad_banks(self) -> int:
        return 4

    @property
    def bank_bytes(self) -> int:
        return self.scratchpad_rows * self.dim // self.scratchpad_banks


CONFIG = MxGemminiConfig()


def configuration(cfg: MxGemminiConfig, *, native_projection: Record) -> Configuration:
    """Selected parameters, named constants and the source parameter domain."""
    geometry = dict(
        mesh_dim=cfg.dim, projection=PROJECTION, model=MODEL, scale_block=SCALE_BLOCK,
        scratchpad_rows=cfg.scratchpad_rows, row_address_bits=cfg.row_bits,
        accumulator_rows=cfg.accumulator_rows,
    )
    return configuration_record(
        "mx_gemmini",
        parameters=dict(geometry, native_projection=native_projection),
        export_parameters=geometry,
        domains=dict(mesh_dim=(4, 8, 16, 32)),
        xlen=XLEN, rocc_opcode=ROCC_OPCODE, dma_max_bytes=DMA_MAX_BYTES, dma_aligned_to=DMA_ALIGNED_TO,
        scratchpad_bytes=cfg.scratchpad_bytes, scratchpad_banks=cfg.scratchpad_banks,
        scratchpad_bank_bytes=cfg.bank_bytes, vector_lanes=cfg.vector_lanes,
        scratchpad_address_bits=cfg.scratchpad_address_bits, codebook_tables=cfg.codebook_tables,
        codebooks_per_half=cfg.codebooks_per_half, mixed_products=cfg.mixed_products,
        significand_fragment_bits=cfg.significand_fragment_bits, accumulator_bytes=cfg.accumulator_bytes,
        accumulator_row_bytes=cfg.accumulator_row_bytes, bf16_results_per_row=cfg.bf16_results_per_row,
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


def select_vpu(record: Record, cfg: MxGemminiConfig, profile: Record) -> Selection:
    """Select the DIM16 Rocket VPU ABI supported by the placed backend."""
    selected = VPU_PROFILE.select(profile)
    geometry, resources = selected.geometry, selected.resources
    expected = {"mesh_rows": cfg.dim, "mesh_columns": cfg.dim, "tile_rows": 1, "tile_columns": 1}
    if cfg.dim != 16 or geometry != expected or resources.get("vpu") is not True:
        raise ValueError("MX scalar compiler requires the DIM16 Rocket VPU geometry")
    scratchpad = record["sw"]["memories"]["scratchpad"]
    vpu = resources.get("vpu_config")
    if (not isinstance(vpu, dict) or type(vpu.get("units")) is not int or vpu["units"] < 1
            or scratchpad["address_unit"]["bytes"] != cfg.dim
            or cfg.scratchpad_rows * cfg.dim != scratchpad["bytes"]
            or resources.get("scratchpad_bytes") != scratchpad["bytes"]
            or resources.get("scratchpad_banks") != scratchpad["banks"]
            or resources.get("accumulator_bytes") != record["sw"]["memories"]["accumulator"]["bytes"]):
        raise ValueError("MX VPU profile and selected design disagree on storage or VPU resources")
    return selected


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
