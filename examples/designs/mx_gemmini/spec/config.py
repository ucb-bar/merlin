"""Profiled MX array and local-memory geometry."""

from dataclasses import dataclass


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
    def scratchpad_rows(self):
        return (128 if self.dim == 4 else 256) * 1024 // self.dim

    @property
    def row_bits(self):
        return max(14, self.scratchpad_address_bits)

    @property
    def accumulator_rows(self):
        return 64 * 1024 // (8 * self.dim)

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
