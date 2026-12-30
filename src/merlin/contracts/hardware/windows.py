"""Product controllers that halve local storage and group scales along the reduction."""

from dataclasses import dataclass

from ..formulas import Symbols
from ..views import Record


@dataclass(frozen=True, kw_only=True)
class ProductWindows:
    """Two alternating windows per store with one scale per reduction group.

    Activation rows are packed vertically and weight columns horizontally.
    Logical capacities are explicit, independent of physical bank placement.
    """

    group: int
    scale_elements_per_half: int
    codebook_tables: int
    alignment: int
    result: str
    result_bytes: int

    def __post_init__(self) -> None:
        if not self.result.isidentifier():
            raise ValueError("expected a named result format")
        if any(
            type(n) is not int or n < 1
            for n in (self.group, self.scale_elements_per_half, self.alignment, self.result_bytes)
        ):
            raise ValueError("expected positive window dimensions")
        if type(self.codebook_tables) is not int or self.codebook_tables < 0 or self.codebook_tables % 2:
            raise ValueError("table slots must divide into equal halves")

    @property
    def codebooks_per_half(self) -> int:
        return self.codebook_tables // 2

    def projection(self, lanes: int, elements_per_byte: int, *, multiple_of_eight: bool) -> Record:
        if (
            type(lanes) is not int
            or lanes < 1
            or type(elements_per_byte) is not int
            or elements_per_byte < 1
            or 8 % elements_per_byte
        ):
            raise ValueError("expected positive lanes and an integral number of bits per code")
        if type(multiple_of_eight) is not bool:
            raise TypeError("expected an explicit extent alignment")
        v = Symbols()
        return {
            "contiguous_operands": True,
            "m_and_n_multiple": lanes * elements_per_byte,
            "m_and_n_multiple_of_eight": multiple_of_eight,
            "k_multiple": self.group,
            "scale_layouts": {"a": f"[K/{self.group}][M]", "b": f"[K/{self.group}][N]"},
            "buffer_alignment": {
                "scales_and_luts_bytes": self.alignment,
                f"{self.result}_output_bytes": self.result_bytes,
            },
            "loop_storage": {
                "scratchpad_halves": 2,
                "accumulator_halves": 2,
                "scale_elements_per_half": self.scale_elements_per_half,
                "codebook_tables_per_half": self.codebooks_per_half,
            },
            "row_pitch_bytes": {
                "a": str(v.K),
                "b": str(v.N // v.elements_per_byte),
                "store": str(self.result_bytes * v.elements_per_byte * v.N),
            },
        }
