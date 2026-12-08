"""Geometry of the INT8 RoCC target."""

from dataclasses import dataclass, replace


DMA_MAX_BYTES = 64
DMA_ADDRESS_BITS = 40
DMA_BEAT_BYTES = 16


@dataclass(frozen=True)
class GemminiConfig:
    mesh_dim: int = 16
    scratchpad_bytes: int = 256 * 1024
    accumulator_bytes: int = 64 * 1024
    scratchpad_banks: int = 4
    accumulator_banks: int = 2
    dma_max_bytes: int = DMA_MAX_BYTES        # useful bytes per contiguous chunk
    dma_address_bits: int = DMA_ADDRESS_BITS
    dma_packet_bytes: int | None = None      # physical TileLink cap; default covers a chunk or one beat

    # Host manager address ranges [start, end) and permissions (read=1, write=2).
    manager_regions: tuple[tuple[int, int, int], ...] = (
        (0, 0x2000, 3), (0x3000, 0x4000, 3), (0x10000, 0x20000, 1),
        (0x100000, 0x101000, 3), (0x110000, 0x111000, 3),
        (0x2000000, 0x2011000, 3), (0x8000000, 0x8010000, 3), (0xc000000, 0x10000000, 3),
        (0x10020000, 0x10021000, 3), (0x80000000, 0x90000000, 3),
    )

    def __post_init__(self):
        if type(self.dma_max_bytes) is not int or self.dma_max_bytes < 1 or not 1 <= self.dma_address_bits <= 64:
            raise ValueError("DMA needs a positive burst size and a 1–64 bit host address")
        if self.dma_packet_bytes is not None and (type(self.dma_packet_bytes) is not int or
                                                  self.dma_packet_bytes < DMA_BEAT_BYTES):
            raise ValueError("a TileLink packet cap must fit one beat")
        if self.mesh_dim not in (8, 16):
            raise ValueError("mesh_dim must be 8 or 16")
        for size, banks, word in ((self.scratchpad_bytes, self.scratchpad_banks, self.mesh_dim),
                                  (self.accumulator_bytes, self.accumulator_banks, self.mesh_dim * 4)):
            if size <= 0 or banks <= 0 or size % (banks * word):
                raise ValueError("each local memory bank must contain whole rows")

    @classmethod
    def from_local(cls, mesh_dim, local, *, config=None, **overrides):
        """Use the bound SRAM geometry and preserve the platform and DMA settings."""
        sp, acc = local.scratchpad, local.accumulator
        if (sp.data_bits, acc.data_bits) != (8 * mesh_dim, 32 * mesh_dim):
            raise ValueError("both local rows must span the mesh")
        return replace(config or cls(), mesh_dim=mesh_dim,
                       scratchpad_bytes=sp.banks * sp.depth * sp.data_bits // 8,
                       accumulator_bytes=acc.banks * acc.depth * acc.data_bits // 8,
                       scratchpad_banks=sp.banks, accumulator_banks=acc.banks, **overrides)

    @property
    def scratchpad_rows(self):
        return self.scratchpad_bytes // self.mesh_dim  # one INT8 per lane

    @property
    def accumulator_rows(self):
        return self.accumulator_bytes // (4 * self.mesh_dim)  # one INT32 per lane

    @property
    def queue_depths(self):
        return {"load": 8, "execute": 8, "store": 2}

    @property
    def reservations(self):
        return {"load": 8, "execute": 16, "store": 4}
