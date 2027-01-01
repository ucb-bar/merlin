"""Single RV32 core. Geometry follows VX_config.toml at 8fe341a36ec1."""

from dataclasses import dataclass, field

from merlin.contracts.hardware.configuration import Dimensions
from merlin.contracts.hardware.storage import KiB
from merlin.contracts.views import Configuration

LINE_BYTES = 64


@dataclass(frozen=True)
class VortexConfig(Dimensions):
    threads: int = 4
    warps: int = 4
    lanes: int | None = None  # SIMD width defaults to one whole warp.
    barrier_slots: int = 8
    # Default sizes. Each operand collector has its own register banks.
    register_banks_per_collector: int = 4
    icache_bytes: int = 16 * KiB
    dcache_bytes: int = 16 * KiB
    # VX_types.toml fixes the RV32 stack and local address map.
    stack_bytes: int = field(default=16 * KiB, init=False)
    shared_base: int = field(default=0xDFF8_0000, init=False)
    shared_bytes: int | None = None  # One 2 KiB bank per LSU lane, at least 16 KiB.
    line_bytes: int = field(default=LINE_BYTES, init=False)
    shared_alignment: int = field(default=LINE_BYTES, init=False)  # One line per allocation unit.

    def __post_init__(self) -> None:
        lanes = self.threads if self.lanes is None else self.lanes
        if type(lanes) is not int or lanes <= 0:
            raise ValueError("lanes must be a positive integer")
        capacity = max(16 * KiB, lanes * 2 * KiB) if self.shared_bytes is None else self.shared_bytes
        object.__setattr__(self, "lanes", lanes)
        object.__setattr__(self, "shared_bytes", capacity)
        super().__post_init__()

        if self.threads.bit_count() != 1 or self.threads > 32 or self.threads % lanes:
            raise ValueError("a power-of-two RV32 warp must consist of whole SIMD packets")
        # VX_frontend_xbar distributes whole warps over a power-of-two number of issue slices.
        slices = 1 << (max(1, self.warps // 16) - 1).bit_length()
        if self.warps > 256 or self.warps % slices:
            raise ValueError("warp IDs must fit the eight-bit barrier context and fill the issue slices")
        # VX_wctl_unit takes one or more slot bits starting at bit 8. Bit 31 selects global scope.
        if self.barrier_slots.bit_count() != 1 or not 2 <= self.barrier_slots <= 1 << 23:
            raise ValueError("the local barrier slot count must be a power of two using bits 8 through 30")
        banks = self.register_banks_per_collector
        if banks.bit_count() != 1 or banks > 32:
            raise ValueError("the low register bits select a bank, the remaining bits select a row")

        if capacity % (lanes * self.line_bytes) or self.shared_base % self.shared_aperture:
            raise ValueError("shared memory requires whole bank rows in an aligned address window")

        # One L0 instruction bank. The data cache groups LSU lanes into coalesced requests.
        channels = 1 << ((lanes.bit_length() - 1) // 2)
        data_banks = min(16, slices * channels)
        for size, count in ((self.icache_bytes, 1), (self.dcache_bytes, data_banks)):
            if size.bit_count() != 1 or size < 4 * self.line_bytes * count:
                raise ValueError("each four-way cache bank needs a power-of-two number of sets")

    @property
    def shared_aperture(self) -> int:
        """VX_lsu_block compares address bits above ceil(log2(capacity))."""
        assert self.shared_bytes is not None
        return 1 << (self.shared_bytes - 1).bit_length()

    @property
    def stack_depth(self) -> int:
        return max(1, self.threads - 1)


CONFIG = VortexConfig()


def configuration(cfg: VortexConfig) -> Configuration:
    return cfg.configuration(
        "vortex", xlen=32,
        unresolved=("Bank selection, enabled cache paths and arbitration require build evidence.",),
    )
