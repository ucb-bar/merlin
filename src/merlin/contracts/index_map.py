# Migrated from merlin-refactored@2451b8134: src/merlin/compiler/semantic/model.py
"""Shared affine index relation for contracts and compiler semantics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IndexMap:
    """Restricted integer-affine map from logical loop indices to one tensor."""

    loop_rank: int
    coefficients: tuple[tuple[int, ...], ...]
    offsets: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.loop_rank) is not int or self.loop_rank <= 0:
            raise ValueError("index map needs a positive logical loop rank")
        # A rank-zero tensor has an empty result tuple, e.g. a vector sum's
        # accumulator map. The surrounding loop domain still has positive rank.
        if len(self.coefficients) != len(self.offsets):
            raise ValueError("index map needs one offset per result dimension")
        if any(len(row) != self.loop_rank or any(type(value) is not int for value in row) for row in self.coefficients):
            raise ValueError("index map coefficients have invalid rank or type")
        if any(type(value) is not int for value in self.offsets):
            raise ValueError("index map offsets must be integers")

    def apply(self, indices: tuple[int, ...]) -> tuple[int, ...]:
        if len(indices) != self.loop_rank or any(type(value) is not int for value in indices):
            raise ValueError("logical index has wrong rank or type")
        return tuple(
            sum(coefficient * index for coefficient, index in zip(row, indices)) + offset
            for row, offset in zip(self.coefficients, self.offsets)
        )

    def record(self) -> dict[str, Any]:
        return {
            "loop_rank": self.loop_rank,
            "coefficients": [list(row) for row in self.coefficients],
            "offsets": list(self.offsets),
        }

    @classmethod
    def from_record(cls, row: dict[str, Any]) -> IndexMap:
        if set(row) != {"loop_rank", "coefficients", "offsets"}:
            raise ValueError("index map has missing or unknown fields")
        return cls(row["loop_rank"], tuple(tuple(result) for result in row["coefficients"]), tuple(row["offsets"]))
