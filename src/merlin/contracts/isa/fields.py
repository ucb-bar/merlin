"""Bit ranges shared by instruction words and source register payloads."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import ClassVar

from ..formulas import Formula, all_of
from ..formulas import bits as extract
from ..views import Record


@dataclass(frozen=True)
class OperandField:
    """One contiguous field of the instruction word or a source register."""
    name: str
    offset: int
    width: int | None  # None spans a full host register
    unit: str | None = None
    maximum: int | None = None
    minimum: int | None = None
    step: int = 1
    row_store: str | None = None
    exclusive_end: bool = False
    choices: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.choices, list):
            object.__setattr__(self, "choices", tuple(self.choices))
        if self.width is not None and self.maximum is not None and self.maximum >= 1 << self.width:
            raise ValueError(f"{self.name}: {self.width} bits cannot hold {self.maximum}")

    def select(self, **codes: int) -> OperandField:
        """Name a dense selector in hardware order. Higher codes remain reserved."""
        if (not codes or self.choices or self.row_store or self.exclusive_end or self.minimum is not None
                or self.maximum is not None or self.step != 1
                or len(codes) > 1 << self.bit_width or any(not k.isidentifier() for k in codes)
                or any(type(code) is not int or code != index for index, code in enumerate(codes.values()))):
            raise ValueError(f"{self.name}: expected consecutive selector codes starting at zero")
        return replace(self, maximum=len(codes) - 1, choices=tuple(codes))

    @classmethod
    def bits(cls, name: str | int | None = None, high: int | None = None, low: int | None = None, *, unit: str | None = None,
             width: int | None = None, fixed: int | None = None, maximum: int | None = None,
             minimum: int | None = None, step: int = 1) -> OperandField:
        """An inclusive slice, a width at a bit position, or a width for a packed register."""
        if name is None:
            if width is None or high is not None or low is not None:
                raise ValueError("a packed field needs a width without bit positions")
            name = 0
        if isinstance(name, int):
            if low is not None:
                raise ValueError("an unnamed slice has at most two bit positions")
            low, high = high, name
            name = ""
        if width is not None:
            if type(high) is not int or type(width) is not int or width < 1 or low is not None:
                raise ValueError("supply one start bit and a positive width")
            low, high = high, high + width - 1
        low = high if low is None else low
        if type(high) is not int or type(low) is not int or not 0 <= low <= high:
            raise ValueError("expected inclusive high and low bit positions")
        width = high - low + 1
        if fixed is not None:
            if (minimum is not None or maximum is not None or step != 1 or type(fixed) is not int
                    or not 0 <= fixed < 1 << width):
                raise ValueError("expected one fixed value within the field and no other constraints")
            minimum = fixed if fixed else None
            maximum = fixed if fixed < (1 << width) - 1 else None
        return cls(name, low, width, unit, maximum, minimum, step)

    def renamed(self, name: str) -> OperandField:
        return replace(self, name=name)

    @property
    def bit_width(self) -> int:
        """A field in an instruction word must have a fixed size."""
        if self.width is None:
            raise ValueError(f"{self.name}: expected a fixed-width field")
        return self.width

    def domain(self, *, xlen: int) -> range:
        """The unsigned, aligned values in this field, including any declared bounds."""
        if self.step < 1:
            raise ValueError(f"{self.name}: expected a positive step")
        low = max(0, self.minimum or 0)
        high = (1 << (self.width or xlen)) - 1
        if self.maximum is not None:
            high = min(high, self.maximum)
        first = low + (-low % self.step)
        if first > high:
            raise ValueError(f"{self.name}: empty field domain")
        return range(first, high + 1, self.step)

    def accepts(self, value: object, *, xlen: int) -> bool:
        return type(value) is int and value in self.domain(xlen=xlen)

    def fits(self, value: Formula) -> Formula:
        """An asserted assignment must be in range before truncating to the destination field."""
        legal = self.domain(xlen=self.bit_width)
        bounds = (value >= legal.start, value < legal.stop)
        return all_of(*bounds, value % legal.step == 0) if legal.step != 1 else all_of(*bounds)

    def truncate(self, value: Formula) -> Formula:
        """A controller assigning to this field keeps the low bits of the value."""
        return extract(value, 0, self.bit_width)

    def record(self, *, xlen: int | None = None) -> Record:
        if not self.name:
            raise ValueError("bind unnamed bits to a field in a BitLayout")
        width = xlen if self.width is None else self.width
        if width is None:
            raise ValueError(f"{self.name}: a whole register requires a host width")
        limits = ("unit", self.unit), ("minimum", self.minimum), ("maximum", self.maximum)
        extra: Record = {key: value for key, value in limits if value is not None}
        if self.choices:
            extra["choices"] = list(self.choices)
        if self.row_store is not None:
            if self.maximum is None or self.maximum.bit_length() > width:
                raise ValueError("row boundary exceeds field width")
            extra.update(row_store=self.row_store, exclusive_end=self.exclusive_end)
        elif self.exclusive_end:
            raise ValueError("exclusive row boundary has no storage binding")
        return {"name": self.name, "offset": self.offset, "width": width, "step": self.step, **extra}

    def fields(self) -> list[Record]:
        return [self.record()]

    def domains(self) -> list[Record]:
        return []


bits = OperandField.bits


class BitLayout:
    """Field names follow the drawing, in declaration order. Gaps are allowed.

    An operand that a command may omit states its `absent` encoding. `compare` lists what the
    hardware tests to recognize it: the row first, then the flags, and the memory select last.
    """
    absent: ClassVar[int | None] = None
    compare: ClassVar[tuple[OperandField, ...]] = ()

    @classmethod
    def fields(cls) -> tuple[OperandField, ...]:
        result: list[OperandField] = []
        declarations = (
            (name, span) for layout in reversed(cls.__mro__)
            if layout is not BitLayout and issubclass(layout, BitLayout)
            for name, span in vars(layout).items()
            if not name.startswith("_") and (isinstance(span, OperandField) or not hasattr(BitLayout, name))
        )
        for name, span in declarations:
            if not isinstance(span, OperandField) or span.name or hasattr(BitLayout, name):
                raise TypeError(f"{cls.__name__}.{name} requires a bit range")
            for field in result:
                if name == field.name:
                    raise ValueError(f"duplicate field {name}")
                if span.offset < field.offset + field.bit_width and field.offset < span.offset + span.bit_width:
                    raise ValueError(f"overlapping fields {field.name} and {name}")
            result.append(span.renamed(name))
        if not result:
            raise ValueError("a register layout needs at least one field")
        return tuple(result)


def packed(*names: str, width: int | None = None, offset: int = 0,
           word_bits: int | None = None, **widths: int | OperandField) -> tuple[OperandField, ...]:
    """Pack widths and constrained fields from bit zero upward, without straddling a word."""
    if word_bits is not None and (type(word_bits) is not int or word_bits <= 0):
        raise ValueError("expected a positive word size")
    fields = []
    for name, value in [*((name, width) for name in names), *widths.items()]:
        if value is None:
            raise ValueError("provide a width for each packed field")
        span = value if isinstance(value, OperandField) else bits(width=value)
        if span.name or span.offset:
            raise ValueError(f"{name}: a packed field supplies a width, not a name or position")
        size = span.bit_width
        if word_bits is not None:
            if size > word_bits:
                raise ValueError(f"{name} exceeds the word size")
            remaining = word_bits - offset % word_bits
            if size > remaining:
                offset += remaining
        fields.append(replace(span, name=name, offset=offset))
        offset += size
    return tuple(fields)


@dataclass(frozen=True)
class Flags:
    """Name bits of a packed operand once, from least to most significant."""

    field: OperandField
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        if (not self.names or len(self.names) != self.field.bit_width or len(set(self.names)) != len(self.names)
                or any(not name.isidentifier() for name in self.names)):
            raise ValueError("expected a distinct name for every flag bit")

    def mask(self, *names: str) -> int:
        if len(set(names)) != len(names) or set(names) - set(self.names):
            raise ValueError(f"duplicate or unknown flag in {names}")
        return sum(1 << self.names.index(name) for name in names)

    def __getitem__(self, name: str) -> Formula:
        operand = Formula.symbol(self.field.name)
        return Formula(extract(operand, self.names.index(name), 1).node, is_predicate=True)

    def decode(self, *, prefix: str = "") -> dict[str, Formula]:
        return {prefix + name: self[name] for name in self.names}


def field_domain(field: Record) -> range:
    """A step aligns values to zero, even when the first legal value exceeds the lower bound."""
    bits, step = field["width"], field.get("step", 1)
    low, high = field.get("minimum", 0), field.get("maximum", (1 << bits) - 1)
    if (type(low) is not int or type(high) is not int or type(step) is not int
            or not 0 <= low <= high < 1 << bits or step < 1):
        raise ValueError(f"{field['name']}: invalid field bounds")
    return OperandField(field["name"], field["offset"], bits, minimum=low, maximum=high, step=step).domain(xlen=bits)


def validate_fields(fields: Iterable[Record], width: int, *, fixed_mask: int = 0) -> None:
    used, names = fixed_mask, set()
    for field in fields:
        name, offset, bits = field["name"], field["offset"], field["width"]
        if (not isinstance(name, str) or not name or name in names or type(offset) is not int
                or type(bits) is not int or offset < 0 or bits < 1):
            raise ValueError("invalid or duplicate instruction field")
        if offset + bits > width:
            raise ValueError(f"instruction field {name} ends at bit {offset + bits - 1} of a {width}-bit instruction")
        mask = ((1 << bits) - 1) << offset
        if used & mask:
            raise ValueError(f"{name}: overlapping instruction fields")
        used |= mask
        names.add(name)
        if "row_store" in field or "exclusive_end" in field:
            store = field.get("row_store")
            if (not isinstance(store, str) or not store.isidentifier()
                    or type(field.get("exclusive_end")) is not bool or type(field.get("maximum")) is not int):
                raise ValueError(f"{name}: invalid local row binding")
        domain = field_domain(field)
        if "choices" in field:
            choices = field["choices"]
            if (not isinstance(choices, list) or domain != range(len(choices))
                    or any(not isinstance(key, str) or not key.isidentifier() for key in choices)
                    or len(set(choices)) != len(choices)):
                raise ValueError(f"{name}: invalid selector names")


def payload_domain(form: Record, name: str) -> range:
    """Recover a field's legal aligned values from an exported command form."""
    (field,) = (f for r in form["registers"] for f in r["fields"] if f["name"] == name)
    return field_domain(field)
