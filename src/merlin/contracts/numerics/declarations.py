"""Describe lane equations and reductions evaluated outside the scalar integer model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Never, TypeVar

from ..formulas import Formula
from ..views import Record

Word = TypeVar("Word", int, Formula)


@dataclass(frozen=True, eq=False)
class Term:
    """An exact arithmetic expression. Only explicit rounding changes precision."""

    op: object
    operands: tuple[Term, ...] = ()

    def __add__(self, other: Term) -> Term:
        return Term("add", (self, other))

    def __mul__(self, other: Term) -> Term:
        return Term("multiply", (self, other))

    def __bool__(self) -> Never:
        raise ValueError("scalar equations cannot branch on symbolic values")

    def __eq__(self, other: object) -> Never:
        raise ValueError("scalar equations require explicit comparison semantics")

    def inputs(self, op: object) -> tuple[Term, ...]:
        if self.op != op:
            raise ValueError(f"expected {op} in the arithmetic equation")
        return self.operands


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
    def sign_mask(self) -> int:
        return 1 << (self.bits - 1)

    @property
    def exponent_mask(self) -> int:
        return (1 << self.exponent_bits) - 1

    @property
    def implicit_bit(self) -> int:
        return 1 << self.fraction_bits

    @property
    def layout(self) -> str:
        """Exponent and stored fraction widths, independent of the format nickname."""
        return f"E{self.exponent_bits}M{self.fraction_bits}"

    def round(self, value: Term | int) -> Term:
        """Round an exact expression to this format, ties to even."""
        if type(value) is int:
            value = Term(value)
        if not isinstance(value, Term):
            raise TypeError("expected an exact arithmetic term")
        return Term(self, (value,))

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
        return (word >> self.fraction_bits) & self.exponent_mask

    def fraction(self, word: Word) -> Word:
        return word & (self.implicit_bit - 1)

    def round_significand(self, word: Word, to: BinaryFloat, *, rounding: str) -> Word:
        """Narrow a normal significand, retaining the carry for the caller's exponent policy."""
        drop = self.fraction_bits - to.fraction_bits
        if drop < 1 or rounding not in ("rne", "truncate"):
            raise ValueError("expected a narrower fraction and rne or truncate rounding")
        fraction = self.fraction(word)
        kept = (fraction | self.implicit_bit) >> drop
        if rounding == "truncate":
            return kept
        sticky_or_odd = ((fraction & ((1 << (drop - 1)) - 1)) | (kept & 1)) != 0
        return kept + ((fraction >> (drop - 1)) & sticky_or_odd)


# Layouts of the executable reference ABIs.
E4M3 = BinaryFloat("fp8.e4m3.raw", 4, 3, 7)
BF16 = BinaryFloat("bf16.raw", 8, 7, 127)
E3M2 = BinaryFloat("e3m2", 3, 2, 3)
E2M1 = BinaryFloat("e2m1", 2, 1, 1)
FP32 = BinaryFloat("fp32.raw", 8, 23, 127)
STANDARD_FLOATS = {fmt.name: fmt for fmt in (E4M3, BF16, E3M2, E2M1, FP32)}


def Float(*, e: int, m: int, name: str | None = None) -> BinaryFloat:
    """A binary format with the conventional excess exponent bias."""
    if type(e) is not int or not 1 <= e <= 63:
        raise ValueError("invalid exponent width")
    return BinaryFloat(f"e{e}m{m}" if name is None else name, e, m, (1 << (e - 1)) - 1)


IMMEDIATE = {"adds": "add", "muls": "multiply"}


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

    @property
    def lanes(self) -> Record:
        """Immediate Tile operators have fixed arithmetic, independent of their mnemonic."""
        operators = {name: op for op, name in IMMEDIATE.items()}
        if set(self.operations) - operators.keys():
            raise ValueError("expected one lane rule for each supported immediate operator")
        return {operators[op]: {"operations": [op], "rounding": self.rounding} for op in self.operations}


def sequential_reduction(*, cadence: str) -> Record:
    """Expose the rounding boundary separately from traversal order."""
    if cadence not in ("per_step", "per_instruction"):
        raise ValueError("unknown sequential reduction cadence")
    return {"reduction_order": "index_sequential", "reduction_cadence": cadence}


@dataclass(frozen=True)
class LUT:
    """A dense, bit-indexed table. Each entry occupies exactly entry_bits bits."""

    entries: int
    entry_bits: int

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 1 for n in (self.entries, self.entry_bits)):
            raise ValueError("LUT dimensions must be positive integers")
        if self.entries < 2 or self.entries & (self.entries - 1):
            raise ValueError("a dense LUT needs a power-of-two entry count")

    @property
    def index_bits(self) -> int:
        return self.entries.bit_length() - 1

    @property
    def table_bytes(self) -> int:
        size, tail = divmod(self.entries * self.entry_bits, 8)
        if tail:
            raise ValueError("packed LUT must occupy whole bytes")
        return size

    def codebook(self, *, group_size: int, activation_fit: str, weight_fit: str, max_iterations: int) -> Codebook:
        """Fit a table to samples for each group or tensor."""
        return Codebook(self.entries, self.entry_bits, group_size, activation_fit, weight_fit, max_iterations)

    def references(
        self, *, format: str = "result", sign_insensitive: tuple[str, ...] = (), **digests: str
    ) -> Record:
        """The unary reference ABI stores one little-endian BF16 word for every input word."""
        if self != BF16_LUT:
            raise ValueError("unary references require exhaustive BF16 input and output words")
        if not set(sign_insensitive) <= digests.keys():
            raise ValueError("unknown sign-insensitive BF16 table")
        tables = {name: unary_reference(name, digest, format=format) for name, digest in digests.items()}
        for name in sign_insensitive:
            tables[name]["sign_insensitive"] = True
        return tables


BF16_LUT = LUT(1 << BF16.bits, BF16.bits)


@dataclass(frozen=True)
class Codebook(LUT):
    """Fit centers across activation rows or weight columns. Pack low bits first."""

    group_size: int
    activation_fit: str
    weight_fit: str
    max_iterations: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.entries * self.entry_bits % 8:
            raise ValueError("a codebook needs whole bytes")
        if any(type(n) is not int or n < 1 for n in (self.group_size, self.max_iterations)):
            raise ValueError("codebook group size and iteration count must be positive integers")
        if self.group_size & (self.group_size - 1):
            raise ValueError("codebook group size must be a power of two")
        if any(scope not in ("group", "tensor") for scope in (self.activation_fit, self.weight_fit)):
            raise ValueError("codebook fit must be per group or per tensor")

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
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid codebook fields: {error}") from error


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


class BF16Lanes:
    """Round binary32 results once. Extrema order the raw words, including NaNs and signed zeros."""

    def __init__(self, *, rounding: str, nan: int, format: str = "result") -> None:
        if (rounding not in ("nearest_even", "truncate") or type(nan) is not int
                or not 0 <= nan <= 0xffff or nan & 0x7fff <= 0x7f80):
            raise ValueError("expected BF16 rounding and a NaN word")
        self.format, self.rounding, self.nan = format, rounding, nan
        self.maximum = lane("maximum", format=format)
        self.minimum = lane("minimum", format=format)
        self.row_max = lane("row_max_total_broadcast", format=format)
        self.row_min = lane("row_min_total_broadcast", format=format)
        self.column_max = lane("column_max_total_broadcast", format=format)
        self.column_min = lane("column_min_total_broadcast", format=format)

    def _rounded(self, operation: str, rounding: str | None = None) -> Record:
        mode = self.rounding if rounding is None else rounding
        if mode not in ("nearest_even", "truncate"):
            raise ValueError("unknown BF16 rounding")
        return lane(operation, format=self.format, rounding=mode, nan=self.nan)

    def add(self, *, rounding: str | None = None) -> Record:
        return self._rounded("add", rounding)

    def subtract(self, *, rounding: str | None = None) -> Record:
        return self._rounded("subtract", rounding)

    def multiply(self, *, rounding: str | None = None) -> Record:
        return self._rounded("multiply", rounding)

    def tree_sum(self, accumulator: BinaryFloat) -> Record:
        """Pair adjacent lanes and broadcast the rounded result along each row."""
        if accumulator != FP32 or self.rounding != "nearest_even":
            raise ValueError("row trees require FP32 sums with nearest-even BF16 readout")
        return self._rounded("row_sum_f32_tree_broadcast")

    def serial_sum(self, accumulator: BinaryFloat, *, initial: int, rounding: str) -> Record:
        """Accumulate down each column from positive zero, then broadcast."""
        if accumulator != FP32 or type(initial) is not int or initial or rounding not in ("nearest_even", "truncate"):
            raise ValueError("serial column sums require FP32, initial zero and a BF16 rounding mode")
        return lane("column_sum_f32_sequential", format=self.format, rounding=rounding)


def unary_reference(operation: str, sha256: str, *, format: str = "result") -> Record:
    """Pin the exact output words independently of where an evaluator stores them."""
    return dict(lane(operation, format=format, rounding="table"), sha256=sha256)
