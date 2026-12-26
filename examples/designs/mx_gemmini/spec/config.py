"""Profiled MX array and local-memory geometry."""

from dataclasses import dataclass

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
    return {
        "schema": "merlin.design.config",
        "target": "mx_gemmini",
        "parameters": {
            "mesh_dim": cfg.dim, "projection": PROJECTION, "model": MODEL, "scale_block": SCALE_BLOCK,
            "scratchpad_rows": cfg.scratchpad_rows, "row_address_bits": cfg.row_bits,
            "accumulator_rows": cfg.accumulator_rows, "decoder_schedule": decoder_schedule,
            "native_projection": native_projection,
        },
        "constants": {
            "MESH_DIM": cfg.dim, "XLEN": XLEN, "ROCC_OPCODE": ROCC_OPCODE, "SCALE_BLOCK": SCALE_BLOCK,
            "DMA_MAX_BYTES": DMA_MAX_BYTES, "DMA_ALIGNED_TO": DMA_ALIGNED_TO,
            "SCRATCHPAD_BYTES": cfg.scratchpad_bytes, "SCRATCHPAD_BANKS": cfg.scratchpad_banks,
            "SCRATCHPAD_ROWS": cfg.scratchpad_rows, "SCRATCHPAD_BANK_BYTES": cfg.bank_bytes,
            "ROW_ADDRESS_BITS": cfg.row_bits, "VECTOR_LANES": cfg.vector_lanes,
            "SCRATCHPAD_ADDRESS_BITS": cfg.scratchpad_address_bits, "CODEBOOK_TABLES": cfg.codebook_tables,
            "CODEBOOKS_PER_HALF": cfg.codebooks_per_half, "MIXED_PRODUCTS": cfg.mixed_products,
            "SIGNIFICAND_FRAGMENT_BITS": cfg.significand_fragment_bits,
            "ACCUMULATOR_BYTES": cfg.accumulator_bytes, "ACCUMULATOR_ROWS": cfg.accumulator_rows,
            "ACCUMULATOR_ROW_BYTES": cfg.accumulator_row_bytes, "BF16_RESULTS_PER_ROW": cfg.bf16_results_per_row,
            "PROJECTION": PROJECTION, "MODEL": MODEL,
        },
        "domains": {"mesh_dim": {"role": "architectural", "values": [4, 8, 16, 32]}},
        "unresolved": ["Instruction field widths describe this selected snapshot. "
                       "Regenerate and qualify the catalog before selecting another configuration."],
    }


# RTL cut points used to extract independent hardware evidence.
CIRCT = {
  "name": "gemmini-mx",
  "top": "Gemmini",
  "commands": ["Gemmini:io_cmd_bits_*"],
  "packed_inputs": ["Gemmini/mx_requantizer/quantLut:io_lut_write_*"],
  "env_target": "gemmini_mx"
}
