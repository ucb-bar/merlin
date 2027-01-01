"""Logical participation, physical SIMD width and vector register geometry."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .strips import StripControl


def _positive(value: int, what: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"expected a positive {what}")


@dataclass(frozen=True)
class Activity:
    """One bit per logical element. A preserved lane must keep its old value."""

    width: int
    active: int
    agnostic: int = 0

    def __post_init__(self) -> None:
        _positive(self.width, "logical width")
        if any(type(mask) is not int or mask < 0 or mask.bit_length() > self.width
               for mask in (self.active, self.agnostic)) or self.active & self.agnostic:
            raise ValueError("invalid or overlapping lane masks")

    @property
    def preserved(self) -> int:
        return ((1 << self.width) - 1) ^ (self.active | self.agnostic)

    def partition(self, predicate: int) -> tuple[int, int]:
        if type(predicate) is not int or predicate < 0 or predicate.bit_length() > self.width:
            raise ValueError("invalid lane predicate")
        return self.active & predicate, self.active & ~predicate


@dataclass(frozen=True)
class SIMD:
    """Physical lane count. Splitting a logical mask says nothing about issue or latency."""

    lanes: int

    def __post_init__(self) -> None:
        _positive(self.lanes, "SIMD width")

    def groups(self, activity: Activity) -> tuple[int, ...]:
        """Retain empty groups so their logical positions are unambiguous."""
        mask = (1 << min(self.lanes, activity.width)) - 1
        return tuple((activity.active >> offset) & mask for offset in range(0, activity.width, self.lanes))


@dataclass(frozen=True)
class Vector:
    """A fixed logical row. Physical lanes can be unknown or shared across the row."""

    elements: int
    simd: SIMD | None = None

    def __post_init__(self) -> None:
        _positive(self.elements, "row width")
        if self.simd is not None and not isinstance(self.simd, SIMD):
            raise TypeError("expected a SIMD datapath")

    def activity(self, predicate: int | None = None) -> Activity:
        return Activity(self.elements, (1 << self.elements) - 1 if predicate is None else predicate)


@dataclass(frozen=True)
class ScalableVector:
    """A register vector engine whose instance supplies the register width."""

    registers: int
    simd: SIMD | None = None
    control: StripControl | None = None

    def __post_init__(self) -> None:
        _positive(self.registers, "register count")
        if self.control is not None and (not isinstance(self.control, StripControl)
                or self.control.mask_register >= self.registers or max(self.control.groups) > self.registers):
            raise ValueError("vector mask or group exceeds the register file")
        if self.simd is not None and not isinstance(self.simd, SIMD):
            raise TypeError("expected a SIMD datapath")

    def mode(self, *, register_bits: int, element_bits: int, group: int | Fraction = 1,
             active: int | None = None, dlen: int | None = None, interleaved_banks: int | None = None) -> VectorMode:
        """Bind a selected mode. Availability of the mode is an ISA obligation."""
        if type(group) not in (int, Fraction):
            raise TypeError("expected an exact register group ratio")
        return VectorMode(self, register_bits, element_bits, Fraction(group), active, dlen, interleaved_banks)


@dataclass(frozen=True)
class VectorMode:
    """Aligned groups of whole registers or a fraction of one register."""

    engine: ScalableVector
    register_bits: int
    element_bits: int
    group: Fraction
    active: int | None = None
    dlen: int | None = None
    interleaved_banks: int | None = None

    def __post_init__(self) -> None:
        _positive(self.register_bits, "register width")
        _positive(self.element_bits, "element width")
        if (not isinstance(self.group, Fraction) or self.group <= 0
                or min(self.group.numerator, self.group.denominator) != 1
                or self.group > self.engine.registers):
            raise ValueError("expected whole registers or a unit fraction")
        if control := self.engine.control:
            control.check(self.element_bits, self.group)
            if self.register_bits < control.maximum_bits or self.register_bits & (self.register_bits - 1):
                raise ValueError("strip register capacity must be a power of two and fit the widest element")
        if self.register_bits % self.element_bits or (self.register_bits * self.group) % self.element_bits:
            raise ValueError("register and group must contain whole elements")
        if self.dlen is not None:
            _positive(self.dlen, "datapath width")
            if self.dlen % self.element_bits or self.register_bits % self.dlen:
                raise ValueError("datapath must fit whole elements and evenly divide the register")
            if self.engine.simd and self.engine.simd.lanes * self.element_bits != self.dlen:
                raise ValueError("datapath width disagrees with the selected SIMD lanes")
        if self.interleaved_banks is not None:
            _positive(self.interleaved_banks, "bank count")
            if not self.dlen or (self.engine.registers * self.register_bits // self.dlen) % self.interleaved_banks:
                raise ValueError("interleaved banks must divide the register file into whole datapath rows")
        if self.active is not None and (type(self.active) is not int or not 0 <= self.active <= self.capacity):
            raise ValueError("active slice exceeds vector capacity")

    @property
    def capacity(self) -> int:
        return int(self.register_bits * self.group / self.element_bits)

    @property
    def datapath(self) -> SIMD | None:
        return SIMD(self.dlen // self.element_bits) if self.dlen else self.engine.simd

    def registers(self, base: int) -> range:
        size = self.group.numerator
        if type(base) is not int or base < 0 or base % size or base + size > self.engine.registers:
            raise ValueError("misaligned or out-of-range register group")
        return range(base, base + size)

    def bank_row(self, register: int, beat: int) -> tuple[int, int]:
        """Bank and row of one datapath word in a physically interleaved register file."""
        if self.dlen is None or self.interleaved_banks is None:
            raise ValueError("vector register banking is unspecified")
        words = self.register_bits // self.dlen
        if (type(register) is not int or not 0 <= register < self.engine.registers
                or type(beat) is not int or not 0 <= beat < words):
            raise ValueError("datapath word outside the register file")
        row, bank = divmod(register * words + beat, self.interleaved_banks)
        return bank, row

    def balanced_lengths(self, remaining: int) -> range:
        """Allowed lengths when the final two strips may be balanced."""
        if type(remaining) is not int or remaining < 0:
            raise ValueError("expected a nonnegative work count")
        maximum = min(self.capacity, remaining)
        minimum = maximum if remaining <= self.capacity else min(maximum, (remaining + 1) // 2)
        return range(minimum, maximum + 1)

    def activity(self, length: int, *, start: int = 0, predicate: int | None = None,
                 mask_agnostic: bool = False, tail_agnostic: bool = False) -> Activity:
        """Ordinary data destinations, including the high tail of a fractional register."""
        if (type(length) is not int or not 0 <= length <= self.capacity or type(start) is not int or start < 0
                or type(mask_agnostic) is not bool or type(tail_agnostic) is not bool):
            raise ValueError("invalid vector length, start or policy")
        width = max(self.capacity, self.register_bits // self.element_bits)
        body = ((1 << length) - 1) ^ ((1 << min(length, start)) - 1)
        active, masked = Activity(width, body).partition(body if predicate is None else predicate)
        tail = (1 << width) - (1 << length) if tail_agnostic and body else 0
        return Activity(width, active, tail | (masked if mask_agnostic else 0))
