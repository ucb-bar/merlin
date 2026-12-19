"""Scalar host properties of a target command catalog."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HostMachine:
    """Scalar ISA configuration supplied by the target platform."""

    xlen: int = 64
    pc_unit: str = "byte"  # "byte": RISC-V; "word": the PC counts 32-bit instructions
    delay_slots: int = 0
    extensions: str = "imafdc"  # standard extensions executed besides the base integer set
    reset_zero: bool = False  # registers and storage CSRs hold zero at entry (a program run from reset)
    csr_storage: tuple = ()  # (first, last) CSR numbers that read back what was written

    @property
    def compressed(self) -> bool:
        return "c" in self.extensions

    @property
    def mask(self) -> int:
        return (1 << self.xlen) - 1
