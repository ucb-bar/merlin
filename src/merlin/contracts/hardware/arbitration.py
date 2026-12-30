"""Replay declared FIFO arbitration and observed ready/hold signals for a fixed workload."""

from collections import deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from .schedule import Issue, Reservation, Resource, _unique


@dataclass(frozen=True)
class Delay:
    cycle: int
    issue: str
    reason: str


@dataclass(frozen=True)
class Replay:
    issues: tuple[Issue, ...]
    delays: tuple[Delay, ...]


def _duration(start: int, duration: int, holds: Collection[int]) -> int:
    """A held stage consumes no service cycle and retains its outstanding claims."""
    end = start + duration
    for cycle in sorted(set(holds)):
        if start <= cycle < end:
            end += 1
    return end - start


def arbitrate(resources: Sequence[Resource], queues: Sequence[Sequence[Issue]], *,
              policy: Literal["priority", "round_robin"], blocked: Mapping[str, Collection[int]] | None = None,
              holds: Mapping[str, Collection[int]] | None = None, budget: int = 100_000) -> Replay:
    """Start times are earliest offers. Each FIFO may issue once per cycle.

    A blocked port refuses new issues. A held issue freezes its progress after
    acceptance. All claims are acquired atomically. Arbitration order is explicit.
    """
    if policy not in ("priority", "round_robin") or type(budget) is not int or budget <= 0:
        raise ValueError("expected an arbitration policy and a positive cycle budget")
    items = [issue for queue in queues for issue in queue]
    _unique(resources)
    _unique(items)
    units = {r.name: r for r in resources}
    names = {i.name for i in items}
    blocked, holds = blocked or {}, holds or {}
    if set(blocked) - units.keys() or set(holds) - names or any(
        type(cycle) is not int or cycle < 0 for signals in (blocked, holds)
        for cycles in signals.values() for cycle in cycles
    ):
        raise ValueError("invalid port or in-flight backpressure trace")
    claims = {}
    for issue in items:
        if (type(issue.start) is not int or type(issue.completion) is not int or issue.start < 0
                or not set(issue.after) <= names):
            raise ValueError(f"{issue.name}: invalid offer or predecessor")
        claims[issue.name] = (Reservation(issue.resource, issue.occupancy), *issue.also)
        seen: set[str] = set()
        for claim in claims[issue.name]:
            if (claim.resource not in units or claim.resource in seen or type(claim.cycles) is not int
                    or not 1 <= claim.cycles <= issue.completion - issue.start):
                raise ValueError(f"{issue.name}: invalid reservation")
            seen.add(claim.resource)
    ports: dict[str, list[int]] = {name: [] for name in units}
    pending = [deque(queue) for queue in queues]
    issued: dict[str, Issue] = {}
    delays: list[Delay] = []
    cursor = 0
    for tick in range(budget):
        if len(issued) == len(items):
            break
        first = None
        for distance in range(len(pending)):
            index = (cursor + distance) % len(pending)
            queue = pending[index]
            if not queue or queue[0].start > tick:
                continue
            op = queue[0]
            if any(dep not in issued or issued[dep].completion > tick for dep in op.after):
                delays.append(Delay(tick, op.name, "dependency"))
                continue
            for need in claims[op.name]:
                key = need.resource
                ports[key] = [end for end in ports[key] if end > tick]
                if tick in blocked.get(key, ()):
                    delays.append(Delay(tick, op.name, f"not_ready:{key}"))
                    break
                if len(ports[key]) >= units[key].capacity:
                    delays.append(Delay(tick, op.name, f"busy:{key}"))
                    break
            else:
                if first is None:
                    first = index
                queue.popleft()
                stall = holds.get(op.name, ())
                duration = _duration(tick, op.completion - op.start, stall)
                if any(c < tick or c >= tick + duration for c in stall):
                    raise ValueError(f"{op.name}: hold outside the in-flight interval")
                delays.extend(Delay(c, op.name, "hold") for c in sorted(set(stall)))
                granted = [Reservation(r.resource, _duration(tick, r.cycles, stall)) for r in claims[op.name]]
                for r in granted:
                    ports[r.resource].append(tick + max(r.cycles, units[r.resource].initiation_interval))
                issued[op.name] = replace(op, start=tick, completion=tick + duration,
                                          occupancy=granted[0].cycles, also=tuple(granted[1:]))
        if policy == "round_robin" and first is not None:
            cursor = (first + 1) % len(pending)
    if len(issued) != len(items) or any(op.completion > budget for op in issued.values()):
        raise TimeoutError("arbitration did not finish within the cycle budget")
    return Replay(tuple(issued.values()), tuple(sorted(delays, key=lambda d: d.cycle)))
