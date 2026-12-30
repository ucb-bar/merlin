"""Contiguous row constraints for a given live set. No eviction or scheduling policy."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class RowLayout:
    rows: int
    bank_rows: int | None = None

    def __post_init__(self) -> None:
        if type(self.rows) is not int or self.rows <= 0:
            raise ValueError("expected positive row capacity")
        if self.bank_rows is not None and (
            type(self.bank_rows) is not int or self.bank_rows <= 0 or self.rows % self.bank_rows
        ):
            raise ValueError("expected whole banks of contiguous rows")

    def starts(self, count: int, *, live: Iterable[range] = (), alignment: int = 1,
               guard: int = 0, base: int | None = None) -> Iterator[int]:
        """Legal base rows for one extent. Guard rows reserve space outside the actual transfer."""
        if (type(count) is not int or count <= 0 or type(alignment) is not int or alignment <= 0
                or type(guard) is not int or guard < 0):
            raise ValueError("invalid transfer length, alignment or guard")
        spans = list(live)
        if any(not isinstance(s, range) or s.step != 1 or not 0 <= s.start < s.stop <= self.rows for s in spans):
            raise ValueError("expected contiguous live ranges inside the memory")
        if base is not None:
            if type(base) is not int:
                raise ValueError("expected an integer row base")
            if (base % alignment == 0 and base >= guard and base + count + guard <= self.rows
                    and (self.bank_rows is None or base % self.bank_rows + count <= self.bank_rows)
                    and all(base + count + guard <= s.start or s.stop <= base - guard for s in spans)):
                yield base
            return
        first = 0
        for occupied in [*sorted(spans, key=lambda s: s.start), range(self.rows, self.rows)]:
            start = -(-(first + guard) // alignment) * alignment
            for row in range(start, occupied.start - count - guard + 1, alignment):
                if self.bank_rows is None or row % self.bank_rows + count <= self.bank_rows:
                    yield row
            first = max(first, occupied.stop)
