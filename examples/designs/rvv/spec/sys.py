"""The ISA defines scalable registers. Implementations select their widths."""

from merlin.contracts.hardware.components import System
from merlin.contracts.model import Design


def systems(design: Design) -> tuple[System, ...]:
    return (System.single(design, "vector", core="vector"),)
