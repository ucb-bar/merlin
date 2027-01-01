"""Gemmini INT8 geometry, command queues and the RTL signals used for verification."""

from dataclasses import dataclass

from merlin.contracts.hardware.configuration import (
    DMA,
    RTL,
    BankedMemory,
    ControllerStream,
    Queue,
    configuration_record,
)
from merlin.contracts.isa.ports import HostPort
from merlin.contracts.views import Configuration

from .nums import Accumulator, Element

TARGET = "gemmini"
XLEN = 64
ROCC_OPCODE = 0x7B
HOST = HostPort(
    port="io_cmd_bits", base=0x80000000, extensions="imafdc",
    logging=("printf", "putchar", "printMatrix", "printhex", "printstr", "sprintf", "vprintfmt"),
    exits=("exit", "abort", "tohost_exit"),
)
POOL_BITS = 2
OFFSET_BITS = 32
MESH_SIZES = (8, 16)
HOST_DMA = DMA(max_bytes=64, address_bits=40, beat_bytes=16, aligned_to=1)


@dataclass(frozen=True)
class GemminiConfig:
    mesh_dim: int = 16
    scratchpad_bytes: int = 256 * 1024
    scratchpad_banks: int = 4
    accumulator_bytes: int = 64 * 1024
    accumulator_banks: int = 2

    dma: DMA = HOST_DMA

    def __post_init__(self) -> None:
        if type(self.mesh_dim) is not int or self.mesh_dim not in MESH_SIZES:
            raise ValueError(f"mesh_dim must be one of {MESH_SIZES}")
        if self.dma.address_bits > XLEN:
            raise ValueError("DMA addresses must fit a host register")
        self.memories()  # Validate whole rows at construction.

    @property
    def scratchpad(self) -> BankedMemory:
        return BankedMemory.from_lanes(
            self.scratchpad_bytes, self.scratchpad_banks, self.mesh_dim, Element.bits, rtl="storage.ScratchpadBank.mem"
        )

    @property
    def accumulator(self) -> BankedMemory:
        return BankedMemory.from_lanes(
            self.accumulator_bytes, self.accumulator_banks, self.mesh_dim, Accumulator.bits, rtl="storage.TwoPortSyncMem.mem"
        )

    def memories(self) -> dict[str, BankedMemory]:
        return {"scratchpad": self.scratchpad, "accumulator": self.accumulator}


CONFIG = GemminiConfig()


def configuration(cfg: GemminiConfig) -> Configuration:
    queues = {
        "load": Queue(depth=8, reservations=8),
        "execute": Queue(depth=8, reservations=16),
        "store": Queue(depth=2, reservations=4),
    }
    # Two tag bits select the engine. The rest index its reservation station.
    slots = max(queue.reservations for queue in queues.values())
    return configuration_record(
        TARGET,
        parameters={"mesh_dim": cfg.mesh_dim},
        domains={"mesh_dim": MESH_SIZES},
        memories=cfg.memories(),
        queues=queues,
        profile="gemmini-int8-local",
        platform="firesim_gemmini_rocket_u250_30mhz",
        xlen=XLEN,
        rocc_opcode=ROCC_OPCODE,
        dma=cfg.dma,
        reservation_tag_bits=2 + (slots - 1).bit_length(),
        counters=8,
        has_external_scratchpad_writer=False,
        mesh_column_bits=(cfg.mesh_dim - 1).bit_length(),
        pool_parameter_bits=POOL_BITS,
        max_pool_window=(1 << POOL_BITS) - 1,
        unresolved=(("Instruction field widths describe this selected snapshot. "
                    "Regenerate and qualify the catalog before selecting another configuration."),),
    )


CIRCT = RTL(
    name="gemmini",
    top="Gemmini",
    commands=("Gemmini:io_cmd_bits_*",),
    controller=ControllerStream(
        modules=("LoopMatmul", "LoopConv"),
        selector=("bits_cmd_inst_funct", 25, 7),
        payload=(("rs1", "bits_cmd_rs1"), ("rs2", "bits_cmd_rs2")),
        completions=(
            ("io_ld_completed", "ld_utilization"),
            ("io_ex_completed", "ex_utilization"),
            ("io_st_completed", "st_utilization"),
        ),
    ),
)
