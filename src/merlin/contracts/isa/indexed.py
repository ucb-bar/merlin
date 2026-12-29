"""Bounded byte-access maps for non-rectangular and swizzled DMA."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from math import prod

from ..formulas import Formula
from ..views import Record
from .effect_expression import EffectError, Expr
from .equations import Address, Bytes, Scalar


@dataclass(frozen=True)
class IndexedTransfer:
    """One contiguous run per enabled coordinate. Offsets are relative to base."""

    name: str
    base: Address
    axes: tuple[tuple[Formula, Scalar], ...]
    offset: Bytes
    width: Bytes
    where: Formula | None = None

    def record(self, *, when: Formula | None = None, requires: Formula | None = None) -> Record:
        if not self.name or not isinstance(self.base, Address) or not all(
            isinstance(x, Bytes) for x in (self.offset, self.width)
        ):
            raise TypeError("expected a named address, byte offset and byte width")
        if type(self.width.value) is int and self.width.value == 0:
            raise ValueError("empty indexed run")
        sizes: dict[str, Scalar] = {}
        for axis, size in self.axes:
            if not str(axis).isidentifier() or str(axis) in sizes:
                raise ValueError("expected distinct named indices")
            if not isinstance(size, Formula) and (type(size) is not int or size <= 0):
                raise ValueError("expected positive or symbolic extent")
            sizes[str(axis)] = size
        if not sizes:
            raise ValueError("indexed access needs an iteration domain")
        index: Record = {"axes": sizes, "offset": self.offset.value}
        if self.where is not None:
            index["where"] = self.where
        fields = {"name": self.name, "address": self.base.value, "row_bytes": self.width.value,
                  "index": index, "when": when, "requires": requires}
        return {key: value for key, value in fields.items() if value is not None}


@dataclass(frozen=True)
class AccessMap:
    axes: dict[str, Expr]
    offset: Expr
    where: Expr | None

    @classmethod
    def compile(cls, index: Record, scope: set[str]) -> AccessMap:
        if not isinstance(index, dict) or not {"axes", "offset"} <= index.keys() <= {"axes", "offset", "where"}:
            raise EffectError("invalid index map")
        axes = index["axes"]
        if not isinstance(axes, dict) or not axes or any(
            not isinstance(key, str) or not key.isidentifier() or key in scope for key in axes
        ):
            raise EffectError("indices must be fresh identifiers")
        local = scope | set(axes)
        return cls({key: Expr(size, scope) for key, size in axes.items()},
                   Expr(index["offset"], local), Expr(index["where"], local) if "where" in index else None)

    @property
    def names(self) -> set[str]:
        inputs = self.offset.names | (self.where.names if self.where else set())
        return inputs.difference(self.axes).union(*(size.names for size in self.axes.values()))

    def runs(self, env: Mapping[str, int | None], width: int, *, max_points: int, max_bytes: int) -> list[tuple[int, int]]:
        sizes = []
        for size in self.axes.values():
            count = size(env)
            if count is None or count < 0:
                raise EffectError("unknown or negative index extent")
            sizes.append(count)
        if prod(sizes) == 0:
            return []
        if width <= 0 or prod(sizes) > max_points or width * prod(sizes) > max_bytes:
            raise EffectError("indexed transfer exceeds footprint budget or has invalid width")
        values = dict(env)
        spans = []
        for point in product(*(range(n) for n in sizes)):
            values.update(zip(self.axes, point, strict=True))
            active = self.where(values) if self.where else 1
            if active is None:
                raise EffectError("unknown index predicate")
            if active:
                start = self.offset(values)
                if start is None or start < 0:
                    raise EffectError("unknown or negative byte offset")
                spans.append((start, start + width))
        return spans
