"""Single RV32 core. Geometry follows VX_config.toml at 8fe341a36ec1."""

from dataclasses import asdict, dataclass

from merlin.contracts.hardware.configuration import Dimensions, configuration_record
from merlin.contracts.views import Configuration


@dataclass(frozen=True)
class VortexConfig(Dimensions):
    threads: int = 4
    warps: int = 4
    lanes: int = 4
    barrier_slots: int = 8
    stack_bytes: int = 1 << 14
    shared_base: int = 0xDFF80000
    shared_bytes: int = 1 << 14
    line_bytes: int = 64
    shared_alignment: int = 64

    @property
    def stack_depth(self) -> int:
        return max(1, self.threads - 1)


CONFIG = VortexConfig()


def configuration(cfg: VortexConfig) -> Configuration:
    return configuration_record(
        "vortex", parameters=asdict(cfg), xlen=32,
        unresolved=("Register banking and cache capacities require build evidence.",),
    )
