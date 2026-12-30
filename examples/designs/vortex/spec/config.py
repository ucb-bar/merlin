"""Single RV32 core. Geometry follows VX_config.toml at 8fe341a36ec1."""

from dataclasses import dataclass

from merlin.contracts.hardware.configuration import Dimensions
from merlin.contracts.views import Configuration


@dataclass(frozen=True)
class VortexConfig(Dimensions):
    threads: int = 4
    warps: int = 4
    lanes: int = 4
    barrier_slots: int = 8
    # Default sizes. Each operand collector has its own register banks.
    register_banks_per_collector: int = 4
    icache_bytes: int = 16 * 1024
    dcache_bytes: int = 16 * 1024
    stack_bytes: int = 1 << 14
    shared_base: int = 0xDFF80000
    shared_bytes: int = 1 << 14
    line_bytes: int = 64
    shared_alignment: int = 64

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.threads > 32:
            raise ValueError("the active thread mask must fit one RV32 register")

    @property
    def stack_depth(self) -> int:
        return max(1, self.threads - 1)


CONFIG = VortexConfig()


def configuration(cfg: VortexConfig) -> Configuration:
    return cfg.configuration(
        "vortex", xlen=32,
        unresolved=("Bank selection, enabled cache paths and arbitration require build evidence.",),
    )
