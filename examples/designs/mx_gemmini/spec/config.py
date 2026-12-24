"""Profiled MX array and local-memory geometry."""

from dataclasses import dataclass

# Rocket's RoCC interface: 64-bit source registers and the custom-3 opcode.
XLEN = 64
ROCC_OPCODE = 0x7B
# Elements that share one E8M0 scale.
SCALE_BLOCK = 32
DMA_MAX_BYTES = 64
# Banks of the scale memory. Weights own one half of them, activations the other.
SCALE_MEMORY_BYTES, SCALE_MEMORY_BANKS = 16 * 1024, 8
# The matmul loop holds two loops at a time. Each owns one half of every local memory.
LOOP_BUFFERS = 2
# Counters of the RTL: rows of scales one loop loads per operand (LoopMatmul.scala), and scales of one SPAD_REQUANT
# (SpadRequant.scala).
LOOP_SCALE_ROWS, REQUANTIZE_SCALES = 255, 2048
# The most scratchpad rows in one group of a VPU_EXEC.
VECTOR_GROUP_ROWS = 1024


@dataclass(frozen=True)
class MxGemminiConfig:
    dim: int = 16

    def __post_init__(self):
        if self.dim not in (4, 8, 16, 32):
            raise ValueError("expected a profiled MX mesh dimension")

    @property
    def codebooks_per_half(self):
        """Loop-managed input codebooks available to either ping-pong half."""
        return self.codebook_tables // LOOP_BUFFERS

    @property
    def codebook_tables(self):
        return 0 if self.dim == 32 else 64

    @property
    def mixed_products(self):
        """The E4M3-only array specializes the PE to a single product."""
        return self.dim != 32

    @property
    def operand_pairs(self):
        """The formats (activations, weights) a processing element multiplies: any two with one element per byte, or
        two alike with four-bit elements."""
        if not self.mixed_products:
            return (("mxfp8", "mxfp8"),)
        whole = ("mxfp8", "mxfp6")
        return (*((a, b) for a in whole for b in whole), ("mxfp4", "mxfp4"), ("mxfp6_lut", "mxfp6_lut"))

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
    def operand_scales(self):
        """Scales the scale memory holds for the weights, and as many for the activations."""
        return SCALE_MEMORY_BYTES // 2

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


def constants(cfg):
    """The sizes the hardware is built with. The operations in isa_operations.py name the ones that limit them."""
    return {
        "MESH_DIM": cfg.dim, "XLEN": XLEN, "ROCC_OPCODE": ROCC_OPCODE, "SCALE_BLOCK": SCALE_BLOCK,
        "SCRATCHPAD_BYTES": cfg.scratchpad_bytes, "SCRATCHPAD_BANKS": cfg.scratchpad_banks,
        "SCRATCHPAD_ROWS": cfg.scratchpad_rows, "SCRATCHPAD_BANK_BYTES": cfg.bank_bytes,
        "ROW_ADDRESS_BITS": cfg.row_bits, "VECTOR_LANES": cfg.vector_lanes, "VECTOR_GROUP_ROWS": VECTOR_GROUP_ROWS,
        "SCRATCHPAD_ADDRESS_BITS": cfg.scratchpad_address_bits, "CODEBOOK_TABLES": cfg.codebook_tables,
        "MIXED_PRODUCTS": cfg.mixed_products, "SIGNIFICAND_FRAGMENT_BITS": cfg.significand_fragment_bits,
        "ACCUMULATOR_BYTES": cfg.accumulator_bytes, "ACCUMULATOR_ROWS": cfg.accumulator_rows,
        "ACCUMULATOR_ROW_BYTES": cfg.accumulator_row_bytes, "BF16_RESULTS_PER_ROW": cfg.bf16_results_per_row,
        "SCALE_MEMORY_BYTES": SCALE_MEMORY_BYTES, "SCALE_MEMORY_BANKS": SCALE_MEMORY_BANKS,
        "OPERAND_SCALES": cfg.operand_scales, "DMA_MAX_BYTES": DMA_MAX_BYTES, "REQUANTIZE_SCALES": REQUANTIZE_SCALES,
        # What one matmul loop can use.
        "LOOP_SCRATCHPAD_ROWS": cfg.scratchpad_rows // LOOP_BUFFERS,
        "LOOP_ACCUMULATOR_ROWS": cfg.accumulator_rows // LOOP_BUFFERS,
        "LOOP_OPERAND_SCALES": cfg.operand_scales // LOOP_BUFFERS, "LOOP_SCALE_ROWS": LOOP_SCALE_ROWS,
        "CODEBOOKS_PER_HALF": cfg.codebooks_per_half,
    }


def configuration(cfg, *, native_projection):
    """What the hardware is built with. The formats a program uses are chosen in app.py."""
    return {
        "schema": "merlin.design.config",
        "target": "mx_gemmini",
        "parameters": {
            "mesh_dim": cfg.dim, "scale_block": SCALE_BLOCK,
            "scratchpad_rows": cfg.scratchpad_rows, "row_address_bits": cfg.row_bits,
            "accumulator_rows": cfg.accumulator_rows, "native_projection": native_projection,
            "operand_pairs": [list(pair) for pair in cfg.operand_pairs],
        },
        "constants": constants(cfg),
        "domains": {"mesh_dim": {"role": "architectural", "values": [4, 8, 16, 32]}},
        "unresolved": ["Instruction field widths describe this selected snapshot. "
                       "Regenerate and qualify the catalog before selecting another configuration."],
    }
