"""Isolated core from muon-mlir e728be76b553 profiles/radiance-muon-one-core.json."""

from dataclasses import dataclass

from merlin.contracts.hardware.configuration import Dimensions
from merlin.contracts.hardware.storage import KiB
from merlin.contracts.views import Configuration

# WithExtGPUMem exposes 2 GiB of offsets to each 32-bit lane.
PORT_BITS = 31
# RadianceMuonConfig attaches four banks of 512 rows, each holding sixteen words.
SHARED_BYTES = 128 * KiB
SHARED_BASE = 0x4000_0000


@dataclass(frozen=True)
class MuonConfig(Dimensions):
    threads: int = 16
    warps: int = 8
    stack_word_stride: int = 16  # Compiler ABI, in words.
    # RadianceMuonConfig uses the defaults in MuonCoreParams and WithMuonCores.
    registers: int = 128  # Architectural indices, before physical renaming.
    physical_registers: int = 256
    register_banks_per_copy: int = 1  # Collector.scala replicates the file for operand reads.
    issue_queue_entries: int = 8
    stack_depth: int = 8  # IPDOM entries per warp, including uniform splits.

    @property
    def rename_slots(self) -> int:
        """Rename.scala reserves x0 and signals overflow on the final counter value."""
        return self.physical_registers - 2

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.threads > 32:
            raise ValueError("the active thread mask must fit one RV32 register")
        if self.stack_depth.bit_count() != 1:
            raise ValueError("the reconvergence stack needs a power-of-two depth")

        # WithMuonCores sizes the FP sequencers from the warp. FP16 doubles each FP32 group.
        fp32 = max(1, self.threads // 2)
        divide = max(1, self.threads // 8)
        exp = max(1, self.threads // 4)
        if any(self.threads % group for group in (2 * fp32, 2 * divide, exp)):
            raise ValueError("a warp must fill whole floating-point packets")

        # Decode reconstructs 8-bit fields. Rename concatenates warp and register indices.
        if (self.physical_registers - 1).bit_length() < 8:
            raise ValueError("physical register indices must hold the 8-bit instruction fields")
        if self.registers != min(self.physical_registers // 2, 128):
            raise ValueError("architectural register count disagrees with the core configuration")
        if self.warps > 1 and self.registers.bit_count() != 1:
            raise ValueError("the rename table requires a power-of-two row per warp")

        # Collector selects a bank with high bits and a row with the remaining low bits.
        rows, extra = divmod(self.physical_registers, self.register_banks_per_copy)
        if extra or self.register_banks_per_copy > 1 and rows.bit_count() != 1:
            raise ValueError("collector banks must cover every physical register index")


CONFIG = MuonConfig()


def configuration(cfg: MuonConfig) -> Configuration:
    return cfg.configuration(
        "muon", xlen=32,
        unresolved=("Rename allocation and bank contention require execution evidence.",),
    )
