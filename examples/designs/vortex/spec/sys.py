"""Single-core profile for the pinned RV32 configuration."""

from merlin.contracts.hardware.components import System
from merlin.contracts.model import Design


def systems(design: Design) -> tuple[System, ...]:
    return (System.single(design, "simt"),)
