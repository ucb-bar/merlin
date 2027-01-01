"""Finite floating-point dot products and their instruction-level rounding boundaries."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import ldexp
from typing import Literal

from ..isa.operands import LaneRules
from ..views import Record
from .declarations import E4M3, BinaryFloat, sequential_reduction


def _dtype(fmt: BinaryFloat) -> str:
    """The arithmetic name omits the transport suffix of a raw storage word."""
    return fmt.name.removesuffix(".raw").replace(".", "_")


@dataclass(frozen=True, kw_only=True)
class NarrowDot:
    """Finite normalized operands, wider sum and exponent-only power-of-two scales.

    The upper magnitude code excludes reserved words. The widened readout
    preserves every exponent and fraction bit of the sum. The scale reserves
    its all-ones code and uses a symmetric bias.
    """

    operand: BinaryFloat
    accumulator: BinaryFloat
    readout: BinaryFloat
    max_code: int
    scale_bits: int
    pack_exponents: tuple[int, int]

    def __post_init__(self) -> None:
        src, acc, wide = self.operand, self.accumulator, self.readout
        if type(self.max_code) is not int or not src.implicit_bit <= self.max_code < src.sign_mask:
            raise ValueError("expected a positive normal magnitude code")
        if type(self.scale_bits) is not int or self.scale_bits < 2:
            raise ValueError("expected an exponent scale with a reserved code")
        if acc.bias != self.max_scale // 2:
            raise ValueError("exact packing requires equal accumulator and scale biases")
        if acc.fraction_bits < src.fraction_bits or acc.exponent_bits < 2:
            raise ValueError("accumulator cannot preserve the operand precision")
        if (acc.exponent_bits, acc.bias) != (wide.exponent_bits, wide.bias) or wide.bits <= acc.bits:
            raise ValueError("widening must preserve the exponent encoding")
        low, high = self.pack_exponents
        max_exponent = ((self.max_code + 1) >> src.fraction_bits) - 1
        if not 1 - src.bias <= low <= high <= max_exponent - src.bias:
            raise ValueError("packed exponents exceed the normal operand range")

    @property
    def max_scale(self) -> int:
        return (1 << self.scale_bits) - 2

    @property
    def scale_range(self) -> tuple[int, int]:
        bias = self.max_scale // 2
        return -bias, bias

    @property
    def dropped(self) -> int:
        return self.accumulator.fraction_bits - self.operand.fraction_bits

    def exact_pack(self, word: int, scale: int) -> bool:
        exponent = self.accumulator.exponent(word)
        low, high = self.pack_exponents
        normal = 0 < exponent < self.accumulator.exponent_mask and low <= exponent - scale <= high
        return 0 <= scale <= self.max_scale and (word == 0 or (normal and word & ((1 << self.dropped) - 1) == 0))

    def widen(self, word: int) -> int:
        return word << (self.readout.bits - self.accumulator.bits)

    @property
    def _types(self) -> Record:
        acc = _dtype(self.accumulator)
        source = E4M3 if E4M3.matches(self.operand) else self.operand
        return {"operand_dtype": _dtype(source), "accumulator_dtype": acc, "readout_dtype": acc}

    def rounded_mac(self, *, flush_subnormals: bool, signed_zero: bool) -> Record:
        """Round product and addition to the accumulator precision after every step."""
        acc = self.accumulator
        name, wide = _dtype(acc), _dtype(self.readout)
        hi, lo = self.readout.bits - 1, self.readout.bits - acc.bits
        scale = f"e{self.scale_bits}m0"
        return {
            "model": {"engine": "finite_binary_reference"},
            **self._types,
            "subnormal_operand_flush": flush_subnormals,
            "internal_arithmetic": {
                "operand_domain": {
                    "exponent_range": [1, self.operand.exponent(self.max_code)],
                    "max_magnitude_code": self.max_code,
                    "signed_zero": signed_zero,
                },
                "addend_domain": "finite_normal_or_zero",
                "output_overflow": f"finite_{name}_clamp",
            },
            "product_rounding": "accumulator_format",
            "rounding": "rne",
            **sequential_reduction(cadence="per_step"),
            "conversion_contract": {
                f"{name}_readout": {
                    "result": self.readout.name,
                    "rule": f"preserve {name.upper()} bits in {wide.upper()} bits {hi}:{lo}",
                },
                f"{name}_pack_exact": {
                    "allow_positive_zero": True,
                    f"{name}_exponent": [1, acc.exponent_mask - 1],
                    f"{name}_fraction_low_zero_bits": self.dropped,
                    "packed_exponent": list(self.pack_exponents),
                    f"{scale}_max_finite_code": self.max_scale,
                    "reciprocal_scale_code_sum": self.max_scale,
                },
            },
            "input_domain": {"nonfinite": "forbid"},
            "output_domain": {"nonfinite": "forbid"},
        }

    def anchored_sum(self, *, instruction_k: int, wrap_bits: int, version: int,
                     headroom_bits: int | None = None) -> Record:
        """Truncate aligned magnitudes, wrap the signed sum and round once per instruction.

        The default reserves space for K products, a seed and a guard bit.
        With largest nonzero term exponent E, one integer unit represents
        2**(E + headroom_bits - (wrap_bits - 1)).
        """
        if any(type(n) is not int or n < 1 for n in (instruction_k, wrap_bits, version)):
            raise ValueError("expected positive instruction depth, sum width and model version")
        if headroom_bits is None:
            headroom_bits = (instruction_k + 1).bit_length() + 1
        if type(headroom_bits) is not int or not 0 <= headroom_bits < wrap_bits:
            raise ValueError("headroom must fit the signed accumulation width")
        src, acc = self.operand, self.accumulator
        low, high, sign = src.implicit_bit, self.max_code, src.sign_mask
        maximum = ldexp(low + src.fraction(high), src.exponent(high) - src.bias - src.fraction_bits)
        scale_sum = [1 - acc.bias - acc.fraction_bits, acc.exponent_mask - 1 - acc.bias]
        return {
            "model": {"engine": "anchored_integer_dot", "version": version},
            **self._types,
            "encoding": {
                "admitted_codes": [[0, 0], [low, high], [sign + low, sign + high]],
                "finite_max": int(maximum) if maximum.is_integer() else maximum,
                "rounding": "rne",
                "underflow": "flush_after_rounding",
                "zero": "positive",
            },
            "scale": {
                "kind": "power_of_two",
                "exponent": list(self.scale_range),
                "sum": scale_sum,
                "constant_over": "reduction",
                "restore": "after_last_readout",
                "restored_domain": "finite_normal_or_zero",
                "bias": "after_output_cast",
            },
            **sequential_reduction(cadence="per_instruction"),
            "accumulation": {
                "instruction_k": instruction_k,
                "alignment": "truncating",
                "headroom_bits": headroom_bits,
                "aligned_fraction_bits": wrap_bits - 1,
                "overflow": f"wrap_i{wrap_bits}",
                "normalization": "short_sum",
                "continuation": f"seed_previous_{_dtype(acc)}",
                "readout": f"{_dtype(acc)}_rne",
                "tail": "positive_zero",
            },
        }


@dataclass(frozen=True)
class Vertical:
    """Rotate one or both instruction ports independently of the lane operation."""

    rule: str | Record
    ports: Literal["input", "output", "both"] = "both"


@dataclass(frozen=True)
class LaneSequence:
    """Take the input magnitude, follow a lane result with a table, or also reduce the result."""

    rule: str
    then: str | None = None
    secondary: str | None = None
    magnitude: bool = False

    def bind(self, rules: Mapping[str, Record]) -> Record:
        from .elementwise import ROWS

        if self.rule not in rules:
            raise ValueError(f"unknown lane rule {self.rule}")
        op, = rules[self.rule]["operations"]
        if op in ROWS and (self.then or self.secondary):
            raise ValueError("a row reduction must end the sequence")
        row: Record = {"rule": self.rule}
        if self.magnitude:
            row["magnitude"] = True
        if self.then is not None:
            if rules.get(self.then, {}).get("rounding") != "table":
                raise ValueError("a lane result requires a declared unary table")
            row["then"] = self.then
        if self.secondary is not None:
            fold = rules.get(self.secondary, {}).get("operations", [])
            if len(fold) != 1 or fold[0] not in ROWS:
                raise ValueError("a second result requires a row reduction")
            row["secondary"] = self.secondary
        return row


def direct_lanes(
    rules: Mapping[str, Record], *, composites: tuple[str, ...] = (), **names: str | Record | Vertical | LaneSequence
) -> LaneRules:
    """Bind primitive arithmetic to equations. A composite has no single opcode."""
    from .elementwise import OPERATORS

    result = LaneRules(rules, composites)
    direct = result.direct
    explicit = [item.rule if isinstance(item, Vertical) else item for item in names.values()]
    for key, rule in direct.items():
        if key not in explicit:
            operation, = rule["operations"]
            op = OPERATORS.get(operation, key)
            if op in names:
                raise ValueError(f"duplicate direct lane operation {op}")
            names[op] = key

    for op, binding in names.items():
        if not op.isidentifier() or hasattr(LaneRules, op):
            raise ValueError(f"invalid lane operation name {op}")
        source = binding.rule if isinstance(binding, Vertical) else binding
        if isinstance(source, LaneSequence):
            row = source.bind(direct)
        elif isinstance(source, str):
            if source not in direct:
                raise ValueError(f"unknown lane rule {source}")
            row = {"rule": source}
        else:
            if not source.get("operations") or "rule" in source:
                raise ValueError(f"{op} requires a lane operation")
            row = source.copy()
        math = direct[row["rule"]] if "rule" in row else row
        operation, = math.get("operations", ())
        if op in OPERATORS.values() and (OPERATORS.get(operation) != op or isinstance(source, LaneSequence)):
            raise ValueError(f"{op} requires its own primitive arithmetic")
        if isinstance(binding, Vertical):
            if binding.ports not in ("input", "output", "both"):
                raise ValueError("unknown vertical port")
            if binding.ports != "output":
                row["vertical_input"] = True
            if binding.ports != "input":
                row["vertical_output"] = True
        result[op] = row
    return result
