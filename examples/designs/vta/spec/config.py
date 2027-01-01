"""Xilinx datapath with the tile and buffer geometry of config/vta_config.json."""

from dataclasses import dataclass

from merlin.contracts.hardware.configuration import Dimensions
from merlin.contracts.views import Configuration


@dataclass(frozen=True)
class VtaConfig(Dimensions):
    batch: int = 1
    block: int = 16
    # hardware/xilinx/scripts/vivado.tcl instantiates three command FIFOs and four token FIFOs.
    queue_depth: int = 512
    token_depth: int = 1024
    uop_bytes: int = 1 << 15
    acc_bytes: int = 1 << 17
    input_bytes: int = 1 << 15
    weight_bytes: int = 1 << 18

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.block & (self.block - 1) or self.batch & (self.batch - 1):
            raise ValueError("batch and block must be powers of two")
        if self.batch * self.block < 8 or self.block ** 2 < 8:
            raise ValueError("input and weight tiles must fill at least one 64-bit bus beat")
        _, acc, inputs, weights = self.index_widths()
        if acc + max(acc, inputs) + weights > 32:
            raise ValueError("tile addresses exceed the micro-op width")
        # VTAUop uses max(acc, input) for src. The Xilinx GEMM slices exactly input bits.
        if acc > inputs:
            raise ValueError("host and hardware disagree on the weight index offset")

    def index_widths(self) -> tuple[int, int, int, int]:
        tile = self.batch * self.block
        return (
            self.index_bits(self.uop_bytes, 4),
            self.index_bits(self.acc_bytes, tile * 4),
            self.index_bits(self.input_bytes, tile),
            self.index_bits(self.weight_bytes, self.block ** 2),
        )

    @staticmethod
    def index_bits(capacity: int, tile_bytes: int) -> int:
        rows, leftover = divmod(capacity, tile_bytes)
        if leftover or rows <= 1 or rows & (rows - 1):
            raise ValueError("expected a power-of-two number of local rows")
        return rows.bit_length() - 1


CONFIG = VtaConfig()
UOP, ACC, INPUT, WEIGHT = CONFIG.index_widths()


def configuration(cfg: VtaConfig) -> Configuration:
    return cfg.configuration(
        "vta", xlen=32,
        unresolved=("Internal accumulator and micro-op banking, FIFO implementation and timing require synthesis.",),
    )
