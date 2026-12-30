"""Is one command sequence another one with only independent commands reordered, and repeated ones dropped?

``reorder.lean`` proves both rules: if :func:`check_reordering` or :func:`check_rewrite` accepts, the sequences leave
the machine in the same state, whatever the commands compute, as long as a command touches no more than its footprint
says. The checker knows nothing about the pass that made the change.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass


class ReorderError(ValueError):
    """A command was lost, added or changed, or moved past one it depends on."""


@dataclass(frozen=True)
class Range:
    """``count`` consecutive places of a named memory, configuration field or completion event."""

    place: str
    first: int
    count: int

    def apart(self, other):
        return (self.place != other.place or self.first + self.count <= other.first
                or other.first + other.count <= self.first)


@dataclass(frozen=True)
class Footprint:
    reads: tuple[Range, ...] = ()
    writes: tuple[Range, ...] = ()

    def free(self, other):
        return (all(w.apart(o) for w in self.writes for o in (*other.reads, *other.writes))
                and all(w.apart(o) for w in other.writes for o in self.reads))

    def settles(self):
        """It does not write what it reads, so running it twice in a row is running it once."""
        return all(w.apart(r) for w in self.writes for r in self.reads)


def check_reordering(before, after, footprint):
    """``before`` and ``after`` are command texts with every operand evaluated.

    ``footprint(i)`` is what ``before[i]`` may touch, or ``None`` when that is unknown: then nothing moves past
    it. It is asked only about commands that something moved past. Returns, for every command of ``after``,
    its position in ``before``.
    """
    following = [*range(1, len(before) + 1), 0]  # the commands not yet matched, as a linked list; the end is the head
    end, free, order = len(before), {}, []

    def may_pass(moved, passed):
        a, b = footprint(passed), footprint(moved)
        if a is None or b is None:
            return False
        if (a, b) not in free:
            free[a, b] = a.free(b)
        return free[a, b]

    for text in after:
        passed, previous, at = [], end, following[end]
        while at != end and before[at] != text:
            passed.append(at)
            previous, at = at, following[at]
        if at == end:
            raise ReorderError(f"{text} is not a command of the original, or runs more often than there")
        for other in passed:
            if not may_pass(at, other):
                raise ReorderError(f"{text} moved ahead of {before[other]}, which it may depend on")
        following[previous] = following[at]
        order.append(at)
    if following[end] != end:
        raise ReorderError(f"{before[following[end]]} was dropped")
    return order


class _InEffect:
    """Commands that ran and whose inputs and results nothing has written since, found by the places they touch."""

    def __init__(self):
        self.ranges, self.touching = {}, defaultdict(dict)

    def add(self, text, footprint):
        self.ranges[text] = (*footprint.reads, *footprint.writes)
        for r in self.ranges[text]:
            self.touching[r.place].setdefault(text, []).append(r)

    def written(self, ranges):
        for w in ranges:
            for text in [t for t, touched in self.touching[w.place].items() if not all(map(w.apart, touched))]:
                for r in self.ranges.pop(text):
                    self.touching[r.place].pop(text, None)


def check_rewrite(before, after, footprint):
    """:func:`check_reordering`, but ``after`` may also lack commands that repeat an earlier one still in effect."""
    extra = Counter(before) - Counter(after)
    repeated, in_effect, kept = set(extra), _InEffect(), []
    for i, text in enumerate(before):
        if extra[text] > 0 and text in in_effect.ranges:
            extra[text] -= 1
            continue
        kept.append(i)
        if not in_effect.ranges and text not in repeated:
            continue
        touched = footprint(i)
        if touched is None:
            in_effect = _InEffect()
            continue
        in_effect.written(touched.writes)
        if text in repeated and touched.settles():
            in_effect.add(text, touched)
    return [kept[at] for at in check_reordering([before[i] for i in kept], after, lambda at: footprint(kept[at]))]
