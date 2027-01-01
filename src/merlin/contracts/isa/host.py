"""Scalar host properties of a target command catalog."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HostMachine:
    """Scalar ISA configuration supplied by the target platform."""

    xlen: int = 64
    pc_unit: str = "byte"  # "byte": RISC-V; "word": the PC counts 32-bit instructions
    delay_slots: int = 0
    extensions: str = "imafdc"  # executed besides the base integer set: letters, then longer names after "_" each
    reset_zero: bool = False  # registers and storage CSRs hold zero at entry (a program run from reset)
    csr_storage: tuple = ()  # (first, last) CSR numbers that read back what was written

    @property
    def word_step(self) -> int:
        """Distance between successive 32-bit instructions in program counter units."""
        return 4 if self.pc_unit == "byte" else 1

    @property
    def compressed(self) -> bool:
        return self.has("c")

    @staticmethod
    def memory_fence(word: int) -> bool:
        """RISC-V FENCE with nonempty predecessor and successor sets. Excludes FENCE.I and hints."""
        return (type(word) is int and 0 <= word < 1 << 32 and word & 0x707F == 0x0F
                and bool(word >> 24 & 15) and bool(word >> 20 & 15))

    def has(self, extension: str) -> bool:
        letters, *names = self.extensions.split("_")
        return extension in (letters if len(extension) == 1 else names)

    @staticmethod
    def extended(letters: str, software: dict) -> str:
        """These extensions and the ones that ``SOFTWARE.host`` of a design lists."""
        return "_".join((letters, *software.get("host", {}).get("extensions", ())))

    @property
    def mask(self) -> int:
        return (1 << self.xlen) - 1
