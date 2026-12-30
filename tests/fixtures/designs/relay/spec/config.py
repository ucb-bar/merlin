"""A small register machine with two writable cells per thread."""

from dataclasses import dataclass

from merlin.contracts.hardware.configuration import Dimensions
from merlin.contracts.views import Configuration


@dataclass(frozen=True)
class RelayConfig(Dimensions):
    threads: int = 5
    bits: int = 16
    registers: int = 2


CONFIG = RelayConfig()


def configuration(cfg: RelayConfig) -> Configuration:
    return cfg.configuration("relay", xlen=32, unresolved=())
