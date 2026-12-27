"""Profiled MX array and local-memory geometry."""

from dataclasses import dataclass

from merlin.contracts.hardware.configuration import RTL, configuration_record

# Rocket's RoCC interface: 64-bit source registers and the custom-3 opcode.
XLEN = 64
ROCC_OPCODE = 0x7B
# Elements that share one E8M0 scale.
SCALE_BLOCK = 32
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

    def __post_init__(self):
        if self.dim not in (4, 8, 16, 32):
            raise ValueError("expected a profiled MX mesh dimension")

    @property
    def codebooks_per_half(self):
        """Loop-managed input codebooks available to either ping-pong half."""
        return self.codebook_tables // 2

    @property
    def codebook_tables(self):
        return 0 if self.dim == 32 else 64

    @property
    def mixed_products(self):
        """The E4M3-only array specializes the PE to a single product."""
        return self.dim != 32

    @property
    def significand_fragment_bits(self):
        # The E4M3-only profile forms its 4x4 product from two-bit halves.
        return 3 if self.mixed_products else 2

    @property
    def scratchpad_bytes(self):
        return (128 if self.dim == 4 else 256) * 1024

    @property
    def scratchpad_rows(self):
        return self.scratchpad_bytes // self.dim

    @property
    def row_bits(self):
        return max(14, self.scratchpad_address_bits)

    @property
    def accumulator_bytes(self):
        return 64 * 1024

    @property
    def accumulator_row_bytes(self):
        # One 8-byte accumulator entry per lane.
        return 8 * self.dim

    @property
    def accumulator_rows(self):
        return self.accumulator_bytes // self.accumulator_row_bytes

    @property
    def bf16_results_per_row(self):
        return self.accumulator_row_bytes // 2

    @property
    def scratchpad_address_bits(self):
        return (self.scratchpad_rows - 1).bit_length()

    @property
    def vector_lanes(self):
        return self.dim // 2

    @property
    def scratchpad_banks(self):
        return 4

    @property
    def bank_bytes(self):
        return self.scratchpad_rows * self.dim // self.scratchpad_banks


def configuration(cfg, *, decoder_schedule, native_projection):
    """Selected parameters, named constants and the source parameter domain."""
    geometry = dict(
        mesh_dim=cfg.dim, projection=PROJECTION, model=MODEL, scale_block=SCALE_BLOCK,
        scratchpad_rows=cfg.scratchpad_rows, row_address_bits=cfg.row_bits,
        accumulator_rows=cfg.accumulator_rows,
    )
    return configuration_record(
        "mx_gemmini",
        parameters=dict(geometry, decoder_schedule=decoder_schedule, native_projection=native_projection),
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
