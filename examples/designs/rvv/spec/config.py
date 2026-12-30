"""A common active vector slice, independent of each enclosing chip's VLEN."""

from dataclasses import asdict, dataclass

from merlin.contracts.hardware.configuration import Dimensions, configuration_record
from merlin.contracts.hardware.lanes import ScalableVector
from merlin.contracts.views import Configuration

from .isa_encoding import RvvEncoding


@dataclass(frozen=True)
class RvvConfig(Dimensions):
    vl: int = 8
    sew: int = 8

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sew not in (8, 16, 32, 64):
            raise ValueError("the indexed active slice requires an 8, 16, 32 or 64-bit integer probe")


RVV = ScalableVector(registers=32, control=RvvEncoding.vtype)
CONFIG = RvvConfig()


def configuration(cfg: RvvConfig) -> Configuration:
    return configuration_record("rvv", parameters=asdict(cfg), xlen=64, unresolved=())
