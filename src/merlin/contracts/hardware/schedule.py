"""Feasibility of a proposed schedule. All time and storage intervals are half-open."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .placement import RowLayout


@dataclass(frozen=True)
class Resource:
    name: str
    capacity: int = 1
    initiation_interval: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or any(type(n) is not int or n < 1 for n in (self.capacity, self.initiation_interval)):
            raise ValueError("a resource needs a name, positive capacity and issue interval")


@dataclass(frozen=True)
class Reservation:
    """An additional resource held from issue, possibly for a different duration."""

    resource: str
    cycles: int


@dataclass(frozen=True)
class Issue:
    name: str
    resource: str
    start: int
    occupancy: int
    completion: int
    after: tuple[str, ...] = ()
    uses: tuple[str, ...] = ()
    also: tuple[Reservation, ...] = ()


@dataclass(frozen=True)
class Buffer:
    name: str
    memory: str
    rows: int
    alignment: int = 1
    base: int | None = None
    guard: int = 0


@dataclass(frozen=True)
class Placement:
    bases: dict[str, int]
    lifetimes: dict[str, range]


def _unique(items: Sequence[Resource] | Sequence[Issue] | Sequence[Buffer]) -> None:
    if len({item.name for item in items}) != len(items) or any(not item.name for item in items):
        raise ValueError("expected unique, nonempty declaration names")


def place(memories: Mapping[str, RowLayout], resources: Sequence[Resource], issues: Sequence[Issue],
          buffers: Sequence[Buffer], *, budget: int = 100_000) -> Placement:
    """Find simultaneous contiguous placements for the supplied order, without eviction.

    A resource arbitrates by limiting starts per initiation interval. A shared port
    can be represented by a common resource. Storage is live from the first issue
    through the last user's completion, including time spent waiting for a result.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError("expected positive placement search budget")
    _unique(resources)
    _unique(issues)
    _unique(buffers)
    units = {r.name: r for r in resources}
    by_name = {i.name: i for i in issues}
    users: dict[str, list[Issue]] = {b.name: [] for b in buffers}
    releases: dict[str, list[int]] = {r.name: [] for r in resources}
    for issue in sorted(issues, key=lambda i: i.start):
        if (issue.resource not in units or any(type(t) is not int for t in
                (issue.start, issue.occupancy, issue.completion)) or issue.start < 0
                or issue.occupancy < 1 or issue.completion < issue.start + issue.occupancy):
            raise ValueError(f"{issue.name}: invalid resource, occupancy or completion")
        for predecessor in issue.after:
            if predecessor not in by_name or by_name[predecessor].completion > issue.start:
                raise ValueError(f"{issue.name}: {predecessor} has no preceding completion")
        held: set[str] = set()
        for claim in (Reservation(issue.resource, issue.occupancy), *issue.also):
            if (claim.resource in held or claim.resource not in units or type(claim.cycles) is not int
                    or not 1 <= claim.cycles <= issue.completion - issue.start):
                raise ValueError(f"{issue.name}: invalid reservation for {claim.resource}")
            held.add(claim.resource)
            unit = units[claim.resource]
            active = [end for end in releases[unit.name] if end > issue.start]
            if len(active) >= unit.capacity:
                raise ValueError(f"{issue.name}: {unit.name} is busy")
            active.append(issue.start + max(claim.cycles, unit.initiation_interval))
            releases[unit.name] = active
        for name in issue.uses:
            if name not in users:
                raise ValueError(f"{issue.name}: unknown buffer {name}")
            users[name].append(issue)

    spans: dict[str, range] = {}
    for b in buffers:
        if b.memory not in memories or not users[b.name] or (b.base is not None and type(b.base) is not int):
            raise ValueError(f"{b.name}: invalid memory, lifetime or base")
        spans[b.name] = range(users[b.name][0].start, max(i.completion for i in users[b.name]))
    ordered = sorted((b for b in buffers if b.base is None), key=lambda b: (-b.rows, b.name))
    bases: dict[str, int] = {}
    reserved: dict[str, range] = {}

    # Checking a binary's fixed addresses never consumes the search budget.
    # Sweep in issue order so old, disjoint placements can be retired immediately.
    fixed = sorted((b for b in buffers if b.base is not None), key=lambda b: spans[b.name].start)
    active_fixed: dict[str, list[Buffer]] = {}
    for b in fixed:
        assert b.base is not None
        layout = memories[b.memory]
        if next(layout.starts(b.rows, alignment=b.alignment, guard=b.guard, base=b.base), None) is None:
            raise ValueError(f"{b.name}: invalid fixed placement of {b.rows} rows at {b.base} in {b.memory}")
        span = spans[b.name]
        live_fixed = [p for p in active_fixed.get(b.memory, ()) if spans[p.name].stop > span.start]
        rows = range(b.base - b.guard, b.base + b.rows + b.guard)
        for p in live_fixed:
            other = reserved[p.name]
            if rows.start < other.stop and other.start < rows.stop:
                first, last = max(rows.start, other.start), min(rows.stop, other.stop)
                raise ValueError(f"no simultaneous placement: {p.name} and {b.name} overlap "
                                 f"{b.memory} rows [{first}, {last}) at {span.start}")
        active_fixed[b.memory] = [*live_fixed, b]
        bases[b.name], reserved[b.name] = b.base, rows

    def assign(index: int) -> bool:
        nonlocal budget
        if index == len(ordered):
            return True
        b = ordered[index]
        live = [reserved[p.name] for p in (*fixed, *ordered[:index]) if p.memory == b.memory
                and spans[p.name].start < spans[b.name].stop and spans[b.name].start < spans[p.name].stop]
        for base in memories[b.memory].starts(b.rows, live=live, alignment=b.alignment, guard=b.guard):
            budget -= 1
            if budget < 0:
                raise TimeoutError("placement search incomplete")
            bases[b.name] = base
            reserved[b.name] = range(base - b.guard, base + b.rows + b.guard)
            if assign(index + 1):
                return True
        return False

    if not assign(0):
        raise ValueError("no simultaneous contiguous placement for this schedule")
    return Placement(bases, spans)
