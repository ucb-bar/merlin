"""Packed operands, optional codebook indices and shared power-of-two scales."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from math import frexp, isfinite, ldexp
from typing import Literal, TypeVar

from ..formulas import Formula
from ..views import Record
from .declarations import BinaryFloat, Codebook


@dataclass(frozen=True, kw_only=True)
class BlockScale:
    """Floor the peak exponent, shift, bias and clamp below a reserved code."""

    elements: int
    bias: int
    minimum_absmax: float
    nonfinite_code: int
    exponent_shift: int = 0

    def __post_init__(self) -> None:
        if not all(type(n) is int for n in (self.elements, self.bias, self.nonfinite_code, self.exponent_shift)):
            raise TypeError("expected integer scale fields")
        if self.elements < 1 or self.nonfinite_code < 1:
            raise ValueError("expected a positive group size and reserved code")
        if not isfinite(self.minimum_absmax) or self.minimum_absmax <= 0:
            raise ValueError("peak floor must be finite and positive")

    @property
    def exponent_codec(self) -> str:
        """An all-ones reserved code identifies the width of an exponent-only scale."""
        width = self.nonfinite_code.bit_length()
        if self.nonfinite_code != (1 << width) - 1:
            raise ValueError("cannot infer scale width without an all-ones reserved code")
        return f"E{width}M0"

    def encode(self, values: Sequence[float]) -> int:
        if len(values) != self.elements:
            raise ValueError(f"expected {self.elements} decoded operand values")
        if any(not isfinite(x) for x in values):
            return self.nonfinite_code
        peak = max(self.minimum_absmax, max(map(abs, values)))
        exponent = frexp(peak)[1] - 1 - self.exponent_shift
        return min(self.nonfinite_code - 1, max(0, exponent + self.bias))

    def decode_finite(self, code: int) -> float:
        if type(code) is not int or not 0 <= code < self.nonfinite_code:
            raise ValueError("expected a finite scale code")
        return ldexp(1.0, code - self.bias)

    def record(self, codec: str) -> Record:
        top = self.nonfinite_code - 1
        return {
            "codec": codec,
            **asdict(self),
            "encode": "floor(log2(max(minimum_absmax, max(abs(values))))) - exponent_shift + bias, "
            f"clamped to [0,{top}]; nonfinite inputs use {self.nonfinite_code}",
            "decode": f"2**(code - bias), for codes 0 through {top}",
        }


Axis = Literal["rows", "columns"]
Index = TypeVar("Index", int, Formula)


def E8M0(*, block: int, minimum_absmax: float) -> BlockScale:
    """Eight exponent bits, bias 127 and a reserved all-ones code."""
    return BlockScale(elements=block, bias=127, minimum_absmax=minimum_absmax, nonfinite_code=255)


@dataclass(frozen=True, kw_only=True)
class PackedLayout:
    """Adjacent elements on each chosen axis share a byte, low bits first."""

    activation: Axis
    weight: Axis

    def __post_init__(self) -> None:
        if any(axis not in ("rows", "columns") for axis in (self.activation, self.weight)):
            raise ValueError("expected row or column packing")

    def _parts(self, role: str, row: Index, column: Index, density: Index) -> tuple[Index, Index, Index]:
        if role not in ("activation", "weight"):
            raise ValueError(f"unknown packed role {role}")
        if (self.activation if role == "activation" else self.weight) == "rows":
            return row // density, column, row % density
        return row, column // density, column % density

    def offset(self, role: str, row: int, column: int, *, pitch: int, density: int) -> tuple[int, int]:
        if not all(type(n) is int and n >= 0 for n in (row, column, pitch, density)):
            raise ValueError("expected nonnegative coordinates and dimensions")
        if not density or 8 % density:
            raise ValueError("packing density must divide one byte")
        y, x, lane = self._parts(role, row, column, density)
        if x >= pitch:
            raise ValueError("column outside the host row")
        return y * pitch + x, lane * (8 // density)

    def storage(self, role: str, rows: int, columns: int, density: int) -> int:
        """Round the packed axis independently for each row or column."""
        if any(type(v) is not int or v < 1 for v in (rows, columns, density)) or 8 % density:
            raise ValueError("expected positive extents and whole codes per byte")
        y, x, _ = self._parts(role, rows - 1, columns - 1, density)
        return (y + 1) * (x + 1)

    def equations(self) -> dict[str, str]:
        result = {}
        for role in ("activation", "weight"):
            y, x, lane = self._parts(
                role, Formula.symbol("row"), Formula.symbol("column"), Formula.symbol("elements_per_byte")
            )
            row = str(y) if str(y) == "row" else f"({y})"
            result[f"{role}_byte_offset"] = f"{row} * row_pitch_bytes + {x}"
            result[f"{role}_bit_offset"] = f"({lane}) * (8 // elements_per_byte)"
        return result


@dataclass(frozen=True)
class PackedFormat:
    """Native or indexed operand and the builds which implement its decoder."""

    name: str
    operand: BinaryFloat
    config_code: int
    elements_per_byte: int
    decoder_meshes: tuple[int, ...]
    packing: PackedLayout
    native: Codebook | None = None
    tile: Codebook | None = None
    alternate: BinaryFloat | None = None  # Reserved until the decoder supports it.

    def __post_init__(self) -> None:
        if (not isinstance(self.name, str) or not self.name.isidentifier()
                or type(self.config_code) is not int or self.config_code < 0
                or not isinstance(self.operand, BinaryFloat) or not isinstance(self.packing, PackedLayout)
                or any(book is not None and not isinstance(book, Codebook) for book in (self.native, self.tile))
                or (self.alternate is not None and not isinstance(self.alternate, BinaryFloat))):
            raise ValueError("expected a named packed format, nonnegative selector and typed layout")
        if (not isinstance(self.decoder_meshes, tuple) or not self.decoder_meshes
                or any(type(m) is not int or m < 1 for m in self.decoder_meshes)
                or len(set(self.decoder_meshes)) != len(self.decoder_meshes)):
            raise ValueError("expected distinct positive decoder meshes")
        if type(self.elements_per_byte) is not int or self.elements_per_byte < 1 or 8 % self.elements_per_byte:
            raise ValueError("packing density must divide one byte")
        if self.native is None and self.operand.bits != 8 // self.elements_per_byte:
            raise ValueError("direct operand width disagrees with packing density")
        if bool(self.native) != bool(self.tile):
            raise ValueError("indexed operands require both native and tile layouts")
        for layout in (self.native, self.tile):
            if layout and (
                layout.entry_bits != self.operand.bits or layout.index_bits != 8 // self.elements_per_byte
            ):
                raise ValueError("codebook disagrees with the operand or index width")

    def storage_offset(self, role: str, row: int, column: int, row_pitch_bytes: int) -> tuple[int, int]:
        """Byte offset and low-bit position in the packed host matrix."""
        return self.packing.offset(role, row, column, pitch=row_pitch_bytes, density=self.elements_per_byte)

    @property
    def codebook_bytes(self) -> int:
        return int(self.tile.table_bytes) if self.tile else 0

    @property
    def codebook_entries(self) -> int:
        return self.tile.entries if self.tile else 0

    def record(self) -> Record:
        row = {
            "name": self.name,
            "operand": {"name": self.operand.name, "bits": self.operand.bits},
            "config_code": self.config_code,
            "elements_per_byte": self.elements_per_byte,
            "decoder_meshes": list(self.decoder_meshes),
            "codebook_entries": self.codebook_entries,
            "codebook_bytes": self.codebook_bytes,
            "stored_bits_per_element": 8 // self.elements_per_byte,
        }
        if self.native:
            row["native_codebook"] = self.native.record()
        if self.alternate is not None:
            row["alternate_operand"] = {
                "name": self.alternate.name,
                "bits": self.alternate.bits,
                "bias": self.alternate.bias,
                "availability": "disabled",
            }
        row["payload_kind"] = "codebook_index" if self.codebook_entries else "encoded_float"
        return row
