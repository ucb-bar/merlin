"""Describe lane equations and reductions evaluated outside the scalar integer model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TypeVar

from ..formulas import Formula
from ..views import Record

Word = TypeVar("Word", int, Formula)


@dataclass(frozen=True)
class BinaryFloat:
    """A signed binary layout. Exceptional values and rounding belong to the operation."""
    name: str
    exponent_bits: int
    fraction_bits: int
    bias: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or type(self.bias) is not int:
            raise ValueError("a floating-point layout requires a name and an integer bias")
        if (type(self.exponent_bits) is not int or type(self.fraction_bits) is not int
                or self.exponent_bits < 1 or self.fraction_bits < 0 or self.bits > 64):
            raise ValueError("invalid floating-point field widths")

    @property
    def bits(self) -> int:
        return 1 + self.exponent_bits + self.fraction_bits

    @property
    def layout(self) -> str:
        """Exponent and stored fraction widths, independent of the format nickname."""
        return f"E{self.exponent_bits}M{self.fraction_bits}"

    def record(self) -> Record:
        return {"kind": "floating", "name": self.name, "bits": self.bits,
                "binary": {"exponent_bits": self.exponent_bits, "fraction_bits": self.fraction_bits, "bias": self.bias}}

    @classmethod
    def from_record(cls, row: Record) -> BinaryFloat:
        """Read an explicit layout. Never infer one from the name."""
        if (not isinstance(row, dict) or row.get("kind") != "floating" or not isinstance(row.get("name"), str)
                or type(row.get("bits")) is not int):
            raise ValueError("expected a floating-point format")
        if "binary" not in row:
            raise ValueError("missing binary floating-point layout")
        binary = row["binary"]
        if not isinstance(binary, dict) or set(binary) != {"exponent_bits", "fraction_bits", "bias"}:
            raise ValueError("invalid binary floating-point layout")
        layout = cls(row["name"], **binary)
        if layout.bits != row["bits"]:
            raise ValueError("binary fields disagree with the declared storage width")
        return layout

    def matches(self, row: Record | BinaryFloat) -> bool:
        """Compare bit layouts independently of display names. Policies still govern exceptional codes."""
        try:
            other = row if isinstance(row, BinaryFloat) else BinaryFloat.from_record(row)
        except ValueError:
            return False
        return (self.exponent_bits, self.fraction_bits, self.bias) == (
            other.exponent_bits, other.fraction_bits, other.bias)

    def exponent(self, word: Word) -> Word:
        """Encoded field, before bias correction or exceptional-value handling."""
        return (word >> self.fraction_bits) & ((1 << self.exponent_bits) - 1)

    def fraction(self, word: Word) -> Word:
        return word & ((1 << self.fraction_bits) - 1)

    def round_significand(self, word: Word, to: BinaryFloat, *, rounding: str) -> Word:
        """Narrow a normal significand, retaining the carry for the caller's exponent policy."""
        drop = self.fraction_bits - to.fraction_bits
        if drop < 1 or rounding not in ("rne", "truncate"):
            raise ValueError("expected a narrower fraction and rne or truncate rounding")
        fraction = self.fraction(word)
        kept = (fraction | (1 << self.fraction_bits)) >> drop
        if rounding == "truncate":
            return kept
        sticky_or_odd = ((fraction & ((1 << (drop - 1)) - 1)) | (kept & 1)) != 0
        return kept + ((fraction >> (drop - 1)) & sticky_or_odd)


# Layouts of the executable reference ABIs.
E4M3 = BinaryFloat("fp8.e4m3.raw", 4, 3, 7)
BF16 = BinaryFloat("bf16.raw", 8, 7, 127)
E3M2 = BinaryFloat("e3m2", 3, 2, 3)
E2M1 = BinaryFloat("e2m1", 2, 1, 1)
STANDARD_FLOATS = {fmt.name: fmt for fmt in (E4M3, BF16, E3M2, E2M1, BinaryFloat("fp32.raw", 8, 23, 127))}


@dataclass(frozen=True)
class ScalarArithmetic:
    format: BinaryFloat
    rounding: str
    operations: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.format, BinaryFloat) or not self.rounding or not self.operations:
            raise ValueError("scalar operations require a format, rounding and named operations")
        if len(set(self.operations)) != len(self.operations):
            raise ValueError("duplicate scalar operation")


def sequential_reduction(*, cadence: str) -> Record:
    """Expose the rounding boundary separately from traversal order."""
    if cadence not in ("per_step", "per_instruction"):
        raise ValueError("unknown sequential reduction cadence")
    return {"reduction_order": "index_sequential", "reduction_cadence": cadence}


@dataclass(frozen=True)
class Codebook:
    """Fit centers per group or broadcast one fit across every physical group.

    A group spans activation rows or weight columns. Each table is packed
    independently, in ascending index order with the low bits first.
    """
    entries: int
    entry_bits: int
    group_size: int
    activation_fit: str
    weight_fit: str
    max_iterations: int

    def __post_init__(self) -> None:
        sizes = self.entries, self.entry_bits, self.group_size, self.max_iterations
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("codebook dimensions and iteration count must be positive integers")
        if self.entries < 2 or self.entries & (self.entries - 1) or self.entries * self.entry_bits % 8:
            raise ValueError("a codebook needs a power-of-two entry count and whole bytes")
        if self.group_size & (self.group_size - 1):
            raise ValueError("codebook group size must be a power of two")
        if any(scope not in ("group", "tensor") for scope in (self.activation_fit, self.weight_fit)):
            raise ValueError("codebook fit must be per group or per tensor")

    @property
    def table_bytes(self) -> int:
        return self.entries * self.entry_bits // 8

    def storage(self, extent: int) -> int:
        if type(extent) is not int or extent < 1 or extent % self.group_size:
            raise ValueError("incomplete codebook groups")
        return extent // self.group_size * self.table_bytes

    def record(self) -> Record:
        return asdict(self)

    @classmethod
    def from_record(cls, record: Record) -> Codebook:
        try:
            return cls(**record)
        except TypeError as error:
            raise ValueError("invalid codebook fields") from error


def external_reduction(*, unsupported: str, policy: Record | None = None, operand: str = "operand", partial_sum: str = "partial_sum",
                       accumulator: str = "accumulator", result: str = "result") -> Record:
    """Keep the arithmetic boundary explicit even when no independent oracle is available."""
    if not isinstance(unsupported, str) or not unsupported.strip():
        raise ValueError("external reduction requires a reason for declining scalar evaluation")
    record: Record = {"operand": operand, "partial_sum": partial_sum, "accumulator": accumulator, "result": result,
                  "mac": None, "add": None, "readout": None, "unsupported": unsupported}
    if policy is not None:
        record["policy"] = policy
    return record


def lane(operation: str, *, format: str = "result", rounding: str = "exact", nan: int | None = None) -> Record:
    """A primitive operation on lanes of the named format."""
    item: Record = {"format": format, "rounding": rounding, "operations": [operation]}
    if nan is not None:
        item["nan"] = nan
    return item


def lane_function(operation: str, function: str, output: str, *, input_format: str = "result", **extra: object) -> Record:
    return dict(lane(operation, format=input_format, rounding="function"),
                function=function, output=output, **extra)


def unary_reference(operation: str, sha256: str, *, format: str = "result") -> Record:
    """Pin the exact output words independently of where an evaluator stores them."""
    return dict(lane(operation, format=format, rounding="table"), sha256=sha256)


def bf16_tables(*, sign_insensitive: tuple[str, ...] = (), **digests: str) -> Record:
    """Pin exhaustive little-endian BF16 output words in input-bit order."""
    if not set(sign_insensitive) <= digests.keys():
        raise ValueError("unknown sign-insensitive BF16 table")
    tables = {name: unary_reference(name, digest) for name, digest in digests.items()}
    for name in sign_insensitive:
        tables[name]["sign_insensitive"] = True
    return tables
