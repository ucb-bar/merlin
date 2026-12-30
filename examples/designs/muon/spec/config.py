"""Isolated core from muon-mlir e728be76b553 profiles/radiance-muon-one-core.json."""

from dataclasses import asdict, dataclass

from merlin.contracts.hardware.configuration import Dimensions, configuration_record
from merlin.contracts.views import Configuration


@dataclass(frozen=True)
class MuonConfig(Dimensions):
    threads: int = 16
    warps: int = 8
    stack_word_stride: int = 16
    registers: int = 128  # Architectural indices, before physical renaming.
    stack_depth: int = 8  # IPDOM entries per warp, including uniform splits.


CONFIG = MuonConfig()


def configuration(cfg: MuonConfig) -> Configuration:
    return configuration_record(
        "muon", parameters=asdict(cfg), xlen=32,
        unresolved=("Physical register banking and local memory capacity need the selected core RTL.",),
    )
