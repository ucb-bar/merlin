"""Xilinx datapath with the tile and buffer geometry of config/vta_config.json."""

from dataclasses import asdict, dataclass

from merlin.contracts.hardware.configuration import Dimensions, configuration_record
from merlin.contracts.views import Configuration


@dataclass(frozen=True)
class VtaConfig(Dimensions):
    batch: int = 1
    block: int = 16
    stream_depth: int = 8  # STREAM_IN_DEPTH, hardware/xilinx/src/vta.h
    uop_bytes: int = 1 << 15
    acc_bytes: int = 1 << 17
    input_bytes: int = 1 << 15
    weight_bytes: int = 1 << 18

    def __post_init__(self) -> None:
        super().__post_init__()
        if sum(self.index_widths()[1:]) > 32:
            raise ValueError("tile addresses exceed the micro-op width")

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
    return configuration_record(
        "vta", parameters=asdict(cfg), xlen=32,
        unresolved=("Physical queue implementation and clock timing require the selected bitstream.",),
    )
