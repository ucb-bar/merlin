"""Isolated core from muon-mlir e728be76b553 profiles/radiance-muon-one-core.json."""

from dataclasses import dataclass

from merlin.contracts.hardware.configuration import Dimensions
from merlin.contracts.views import Configuration


@dataclass(frozen=True)
class MuonConfig(Dimensions):
    threads: int = 16
    warps: int = 8
    stack_word_stride: int = 16
    # RadianceMuonConfig uses the defaults in MuonCoreParams and WithMuonCores.
    registers: int = 128  # Architectural indices, before physical renaming.
    physical_registers: int = 256
    register_banks_per_copy: int = 1  # Collector.scala replicates the file for operand reads.
    issue_queue_entries: int = 8
    stack_depth: int = 8  # IPDOM entries per warp, including uniform splits.

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.threads > 32:
            raise ValueError("the active thread mask must fit one RV32 register")


CONFIG = MuonConfig()


def configuration(cfg: MuonConfig) -> Configuration:
    return cfg.configuration(
        "muon", xlen=32,
        unresolved=("Rename allocation, bank contention and local memory capacity need separate evidence.",),
    )
