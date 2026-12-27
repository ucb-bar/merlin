"""Typed authoring primitives. Only the contract boundary produces primitive records."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Self

from ..formulas import Formula
from ..views import Record
from .effects import hardware_loop, region

Scalar = int | Formula


@dataclass(frozen=True)
class Quantity:
    value: Scalar

    def __post_init__(self) -> None:
        if type(self.value) is not int and not isinstance(self.value, Formula):
            raise TypeError("expected a scalar or a symbolic field")
        if isinstance(self.value, int) and self.value < 0:
            raise ValueError("negative extent or address")

    def __add__(self, other: Self) -> Self:
        if type(self) is not type(other):
            raise TypeError("cannot add unlike units")
        return type(self)(self.value + other.value)


class Bytes(Quantity):
    pass


class Rows(Quantity):
    def pitch(self, stride: Bytes) -> Bytes:
        if not isinstance(stride, Bytes):
            raise TypeError("row pitch must be in bytes")
        return Bytes(self.value * stride.value)


class Address(Quantity):
    def offset(self, displacement: Bytes) -> Address:
        if not isinstance(displacement, Bytes):
            raise TypeError("address displacement must be in bytes")
        return Address(self.value + displacement.value)

    def __add__(self, other: Self) -> Self:
        raise TypeError("use offset() to add a byte displacement to an address")


@dataclass(frozen=True)
class Transfer:
    name: str
    address: Address
    width: Bytes
    rows: Rows | None = None
    stride: Bytes | None = None
    repeat: tuple[tuple[Rows, Bytes], ...] = ()

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.address, Address) or not isinstance(self.width, Bytes):
            raise TypeError("expected a named address and a byte width")
        if (self.rows is None) != (self.stride is None):
            raise ValueError("rows and stride must be paired")
        dimensions = list(self.repeat)
        if self.rows is not None and self.stride is not None:
            dimensions.append((self.rows, self.stride))
        for rows, stride in dimensions:
            if not isinstance(rows, Rows) or not isinstance(stride, Bytes):
                raise TypeError("expected a row count and byte stride")
            if type(rows.value) is int and rows.value == 0:
                raise ValueError("empty transfer dimension")
        if type(self.width.value) is int and self.width.value == 0:
            raise ValueError("empty transfer width")

    def record(self, *, when: Formula | None = None, requires: Formula | None = None) -> Record:
        result: Record = region(
            self.name, self.address.value, self.width.value,
            rows=self.rows.value if self.rows else None, row_stride=self.stride.value if self.stride else None,
            repeat=[[n.value, pitch.value] for n, pitch in self.repeat] or None, when=when, requires=requires,
        )
        return result


@dataclass(frozen=True)
class Window:
    """A rectangular slice starting at an address inside a row-major tensor.

    The trailing physical extents determine pitch. The leading allocation
    extent is unnecessary because no step crosses the entire tensor.
    """

    shape: tuple[Scalar, ...]
    inner: tuple[Scalar, ...]
    element: Bytes

    def __post_init__(self) -> None:
        if not self.shape or len(self.inner) + 1 != len(self.shape):
            raise ValueError("expected one physical extent per inner axis")
        if not isinstance(self.element, Bytes):
            raise TypeError("element size must be in bytes")
        for n in (*self.shape, *self.inner, self.element.value):
            if not isinstance(n, Formula) and (type(n) is not int or n <= 0):
                raise ValueError("expected a positive extent or element size")
        for count, available in zip(self.shape[1:], self.inner, strict=True):
            if isinstance(count, int) and isinstance(available, int) and count > available:
                raise ValueError("window exceeds physical extent")

    @staticmethod
    def _scale(index: Scalar, dimensions: tuple[Scalar, ...]) -> Scalar:
        for extent in dimensions:
            index = index * extent
        return index

    @property
    def last(self) -> Bytes:
        """Byte offset to the start of the final element, for address-generator bounds."""
        if not self.inner:
            return Bytes((self.shape[0] - 1) * self.element.value)
        # Linearize complete outer planes in rows, then step to the final column.
        row = self.shape[-2] - 1
        if len(self.shape) > 2:
            planes = self._scale(self.shape[0] - 1, self.inner[:-1])
            for axis, count in enumerate(self.shape[1:-2], 1):
                planes = planes + self._scale(count - 1, self.inner[axis:-1])
            row = planes + self.shape[-2] - 1
        return Bytes((row * self.inner[-1] + self.shape[-1] - 1) * self.element.value)

    def transfer(self, name: str, base: Address) -> Transfer:
        width = Bytes(self.shape[-1] * self.element.value)
        if not self.inner:
            return Transfer(name, base, width)
        steps = tuple((Rows(n), Bytes(self._scale(self.inner[i], self.inner[i + 1:]) * self.element.value))
                      for i, n in enumerate(self.shape[:-1]))
        return Transfer(name, base, width, *steps[-1], repeat=steps[:-1])


@dataclass(frozen=True)
class Axes:
    shape: tuple[Formula | str, ...]
    addresses: tuple[Formula | str, ...] = ()
    strides: tuple[Formula | str, ...] = ()

    def __post_init__(self) -> None:
        if not self.shape:
            raise ValueError("a controller needs a shape")
        for group in (self.shape, self.addresses, self.strides):
            names = set(map(str, group))
            if len(names) != len(group) or not all(n.isidentifier() for n in names):
                raise ValueError("expected distinct named axes")


@dataclass(frozen=True, kw_only=True)
class LoopInputs:
    """Bind each named input once, preserving the order of the hardware ports."""

    shape: Mapping[str, Formula]
    addresses: Mapping[str, Formula] = field(default_factory=dict)
    strides: Mapping[str, Formula] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.values) != len(self.shape) + len(self.addresses) + len(self.strides):
            raise ValueError("a controller input cannot belong to two port groups")
        if not all(isinstance(value, Formula) for value in self.values.values()):
            raise TypeError("expected symbolic controller inputs")
        _ = self.axes  # Validate identifiers before expansion.

    @property
    def axes(self) -> Axes:
        return Axes(tuple(self.shape), tuple(self.addresses), tuple(self.strides))

    @property
    def values(self) -> dict[str, Formula]:
        return {**self.shape, **self.addresses, **self.strides}


@dataclass(frozen=True)
class Controller:
    source: str
    slots: int
    product_order: tuple[str, ...]

    def expand(self, *, axes: Axes, values: Record, when: Formula, counts: dict[str, Scalar],
               overwrites: Record, resets: Record | None = None, configured_by: list[str] | None = None) -> Record:
        for name, count in counts.items():
            if not name.isidentifier() or not (isinstance(count, Formula) or type(count) is int and count >= 0):
                raise ValueError(f"invalid command count for {name}")
        result: Record = hardware_loop(
            source=self.source, slots=self.slots, configured_by=configured_by, shape=list(axes.shape),
            addresses=list(axes.addresses) or None, strides=list(axes.strides) or None,
            values=values, product_order=list(self.product_order), unrolls_when=when,
            unrolls_to=counts, overwrites=overwrites, resets=resets,
        )
        return result


def strided(name: str, base: Formula, *, width: Bytes, shape: tuple[Scalar, ...] = (),
            pitches: tuple[Bytes, ...] = (), when: Formula | None = None,
            requires: Formula | None = None) -> Record:
    """A contiguous run repeated over logical axes, outermost first. Pitches are byte distances."""
    if len(shape) != len(pitches):
        raise ValueError(f"{name}: expected one byte pitch per axis")
    axes = [(Rows(n), pitch) for n, pitch in zip(reversed(shape), reversed(pitches), strict=True)]
    rows, stride = axes[0] if axes else (None, None)
    walk = Transfer(name, Address(base), width, rows, stride, tuple(axes[1:]))
    return walk.record(when=when, requires=requires)
