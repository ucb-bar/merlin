"""Periodic reuse on independent axes of a product traversal, outermost first."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from math import prod

from ..formulas import Formula
from ..views import Record


@dataclass(frozen=True)
class VisitAxis:
    """Repeat a short use-count pattern over an axis. A zero skips the group."""

    extent: Formula
    pattern: tuple[Formula, ...]

    def __post_init__(self) -> None:
        if not self.pattern or any(not isinstance(v, Formula) for v in (self.extent, *self.pattern)):
            raise ValueError("expected a symbolic extent and at least one visit count")

    def total(self, *, active_only: bool = False) -> Formula:
        """Sum full periods and their tail without expanding the axis."""
        period = len(self.pattern)
        total = Formula.constant(0)
        for i, visits in enumerate(self.pattern):
            count = (self.extent + (period - 1 - i)) // period
            total += count * (visits > 0 if active_only else visits)
        return total


@dataclass(frozen=True)
class Visits:
    """A concrete product order. Iteration is lazy, including skipped groups."""

    axes: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if not self.axes or any(len(axis) < 2 or any(type(n) is not int or n < 0 for n in axis)
                                or axis[0] == 0 for axis in self.axes):
            raise ValueError("invalid visit axis")

    @classmethod
    def resolve(cls, axes: tuple[tuple[str, ...], ...], env: Mapping[str, int | None],
                relative: set[str]) -> Visits | None:
        result = []
        for axis in axes:
            values = []
            for name in axis:
                n = env.get(name)
                if name in relative or type(n) is not int or n < 0:
                    return None
                values.append(n)
            if not values[0]:
                return None
            result.append(tuple(values))
        return cls(tuple(result))

    def sequence(self, order: tuple[str, ...]) -> Record:
        if not self.groups:
            raise ValueError("empty product sequence")
        record: Record = {"commands": list(order), "groups": self.groups}
        if self.uniform:
            record["uses"] = self.products // self.groups
        else:
            record.update(visit_axes=[list(axis) for axis in self.axes], products=self.products)
        return record

    @staticmethod
    def _total(axis: Sequence[int], active: bool) -> int:
        extent, *pattern = axis
        cycles, tail = divmod(extent, len(pattern))
        return sum((cycles + (i < tail)) * (int(value > 0) if active else value)
                   for i, value in enumerate(pattern))

    @property
    def products(self) -> int:
        return prod(self._total(a, False) for a in self.axes)

    @property
    def groups(self) -> int:
        return prod(self._total(a, True) for a in self.axes)

    @property
    def uniform(self) -> bool:
        return all(len(set(axis[1:axis[0] + 1]) - {0}) == 1 for axis in self.axes)

    def __iter__(self) -> Iterator[int]:
        def walk(index: int, value: int) -> Iterator[int]:
            if index == len(self.axes):
                yield value
                return
            extent, *pattern = self.axes[index]
            for i in range(extent):
                if uses := pattern[i % len(pattern)]:
                    yield from walk(index + 1, value * uses)

        if self.groups:
            yield from walk(0, 1)
