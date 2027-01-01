"""Mode words for strip-mined vector engines with power-of-two grouping."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from ..isa.encoding import validate_fields
from ..isa.fields import OperandField
from ..views import Record


class IllegalMode(ValueError):
    """The requested mode is outside the selected engine's implemented domain."""


@dataclass(frozen=True)
class StripControl:
    """Unsigned log2 width, signed log2 grouping, and two independent inactive policies.

    The most negative group exponent and unused bits are reserved. Fractional
    groups can hold up to the corresponding fraction of the maximum element width.
    """

    width: OperandField
    group: OperandField
    tails: OperandField
    masked: OperandField
    minimum_bits: int
    maximum_bits: int
    mask_register: int
    restart: bool
    alternate: OperandField | None = None

    def __post_init__(self) -> None:
        fields = self.fields
        if any(not isinstance(f, OperandField) or f.width is None or f.minimum is not None
               or f.maximum is not None or f.step != 1 for f in fields):
            raise ValueError("expected contiguous vector mode fields")
        validate_fields((f.record() for f in fields), 64)
        if (self.tails.width != 1 or self.masked.width != 1 or not 2 <= self.group.bit_width <= 4
                or self.width.bit_width > 4 or (self.alternate and self.alternate.width != 1)):
            raise ValueError("expected one-bit policies and bounded vector exponents")
        if (any(type(n) is not int or n not in (8, 16, 32, 64) for n in (self.minimum_bits, self.maximum_bits))
                or self.maximum_bits < self.minimum_bits
                or self.maximum_bits.bit_length() - self.minimum_bits.bit_length() >= 1 << self.width.bit_width):
            raise ValueError("invalid vector element width interval")
        if max(self.groups) > self.minimum_bits:
            raise ValueError("a full group requires more than one register of predicate bits")
        if type(self.mask_register) is not int or self.mask_register < 0 or type(self.restart) is not bool:
            raise ValueError("expected a mask register and an explicit restart policy")

    @property
    def base_fields(self) -> tuple[OperandField, ...]:
        return self.width, self.group, self.tails, self.masked

    @property
    def fields(self) -> tuple[OperandField, ...]:
        return (*self.base_fields, self.alternate) if self.alternate is not None else self.base_fields

    @property
    def alternate_mask(self) -> int:
        """A format extension can give an otherwise valid base mode another meaning."""
        return 1 << self.alternate.offset if self.alternate else 0

    @property
    def bits(self) -> int:
        return max(field.offset + field.bit_width for field in self.fields)

    @property
    def groups(self) -> tuple[Fraction, ...]:
        limit = 1 << (self.group.bit_width - 1)
        return tuple(Fraction(2) ** n for n in range(1 - limit, limit))

    def check(self, bits: int, ratio: Fraction) -> None:
        if (type(bits) is not int or bits < self.minimum_bits or bits & (bits - 1)
                or not isinstance(ratio, Fraction) or ratio not in self.groups
                or bits > self.maximum_bits * min(Fraction(1), ratio)):
            raise IllegalMode(f"unsupported element width {bits} and register group {ratio}")

    def encode(self, bits: int, ratio: int | Fraction = 1, *, tails: bool = False, masked: bool = False) -> int:
        if type(ratio) not in (int, Fraction) or type(tails) is not bool or type(masked) is not bool:
            raise ValueError("expected an exact group and boolean vector policies")
        group = Fraction(ratio)
        self.check(bits, group)
        sew = bits.bit_length() - self.minimum_bits.bit_length()
        exponent = group.numerator.bit_length() - group.denominator.bit_length()
        code = exponent % (1 << self.group.bit_width)
        return (sew << self.width.offset | code << self.group.offset
                | tails << self.tails.offset | masked << self.masked.offset)

    def decode(self, raw: int) -> tuple[int, Fraction, bool, bool]:
        if type(raw) is not int or raw < 0:
            raise ValueError("expected an unsigned vector mode word")
        width, group, tails, masked = (raw >> f.offset & ((1 << f.bit_width) - 1) for f in self.base_fields)
        sign = 1 << (self.group.bit_width - 1)
        ratio = Fraction(2) ** ((group ^ sign) - sign)
        bits = self.minimum_bits << width
        if self.encode(bits, ratio, tails=bool(tails), masked=bool(masked)) != raw:
            raise IllegalMode(f"reserved bits in vector mode {raw:#x}")
        return bits, ratio, bool(tails), bool(masked)

    def record(self) -> Record:
        return {"width": self.width.record(), "group": self.group.record(), "tails": self.tails.record(),
                "masked": self.masked.record(), "minimum_bits": self.minimum_bits, "maximum_bits": self.maximum_bits,
                "mask_register": self.mask_register, "restart": self.restart,
                **({"alternate": self.alternate.record()} if self.alternate else {})}

    @classmethod
    def read(cls, row: Record) -> StripControl:
        try:
            result = cls(**{key: OperandField(**row[key]) for key in ("width", "group", "tails", "masked")},
                         alternate=OperandField(**row["alternate"]) if "alternate" in row else None,
                         minimum_bits=row["minimum_bits"], maximum_bits=row["maximum_bits"],
                         mask_register=row["mask_register"], restart=row["restart"])
        except (TypeError, KeyError) as error:
            raise ValueError("invalid vector control layout") from error
        if row != result.record():
            raise ValueError("unexpected vector control fields")
        return result
