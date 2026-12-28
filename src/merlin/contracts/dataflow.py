"""Possible hardware handoffs and independent issue, separate from scheduling decisions."""

from __future__ import annotations

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from itertools import combinations, product

from .views import Record


@dataclass(frozen=True)
class Engine:
    name: str
    mappings: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError("expected an engine name")
        if not isinstance(self.mappings, tuple) or not all(
            isinstance(m, str) for m in self.mappings
        ):
            raise TypeError("expected a tuple of mapping names")
        if not self.mappings or len(set(self.mappings)) != len(self.mappings):
            raise ValueError("expected distinct mappings for the engine")

    def requires(self, producer: Engine) -> Dataflow:
        """A mandatory producer completion precedes this consumer."""
        return Dataflow(prerequisites=((producer, self),))

    def __or__(self, other: Engine) -> Alternatives:
        return Alternatives((self, other))

    def feeds(self, consumer: Engine | Alternatives) -> Route:
        return Alternatives((self,)).feeds(consumer)


@dataclass(frozen=True)
class Alternatives:
    engines: tuple[Engine, ...]

    def __or__(self, other: Engine) -> Alternatives:
        return Alternatives((*self.engines, other))

    def feeds(self, consumer: Engine | Alternatives) -> Route:
        targets = (consumer,) if isinstance(consumer, Engine) else consumer.engines
        return Route(edges=tuple(product(self.engines, targets)), tail=targets)


@dataclass(frozen=True)
class Dataflow:
    edges: tuple[tuple[Engine, Engine], ...] = ()
    parallel: tuple[tuple[Engine, ...], ...] = ()

    exclusive: tuple[tuple[Engine, ...], ...] = ()
    prerequisites: tuple[tuple[Engine, Engine], ...] = ()

    def record(self) -> Record:
        units: dict[str, list[str]] = {}
        for group in (
            *self.edges,
            *self.parallel,
            *self.exclusive,
            *self.prerequisites,
        ):
            for engine in group:
                names = list(engine.mappings)
                if units.setdefault(engine.name, names) != names:
                    raise ValueError(f"conflicting definitions of engine {engine.name}")
        result: Record = {
            "engines": units,
            "edges": [[a.name, b.name] for a, b in self.edges],
            "parallel": [[unit.name for unit in group] for group in self.parallel],
        }
        if self.exclusive:
            result["exclusive"] = [
                [unit.name for unit in group] for group in self.exclusive
            ]
        if self.prerequisites:
            result["prerequisites"] = [[a.name, b.name] for a, b in self.prerequisites]
        validate(result, {name for names in units.values() for name in names})
        return result


@dataclass(frozen=True, kw_only=True)
class Route(Dataflow):
    """Only the last stage feeds a subsequent stage."""

    tail: tuple[Engine, ...]

    def feeds(self, consumer: Engine | Alternatives) -> Route:
        suffix = Alternatives(self.tail).feeds(consumer)
        return Route(
            edges=self.edges + suffix.edges,
            tail=suffix.tail,
            parallel=self.parallel,
            exclusive=self.exclusive,
            prerequisites=self.prerequisites,
        )


def parallel(*units: Engine) -> Dataflow:
    """The engines can issue independent operations concurrently, subject to capacity."""
    return Dataflow(parallel=(units,))


def exclusive(*units: Engine) -> Dataflow:
    """The engines share a resource with capacity one."""
    return Dataflow(exclusive=(units,))


def dataflow(
    *paths: Dataflow, parallel: tuple[tuple[Engine, ...], ...] = ()
) -> Dataflow:
    """Compose paths. Parallel groups allow independent work subject to resource constraints."""
    return Dataflow(
        tuple(edge for path in paths for edge in path.edges),
        (*parallel, *(group for path in paths for group in path.parallel)),
        tuple(group for path in paths for group in path.exclusive),
        tuple(edge for path in paths for edge in path.prerequisites),
    )


def validate(flow: Record, mappings: set[str]) -> None:
    required = {"edges", "engines", "parallel"}
    if not isinstance(flow, dict) or not required <= set(flow) <= required | {
        "exclusive",
        "prerequisites",
    }:
        raise ValueError("expected edges, engines and parallel groups")
    engines, edges, groups = flow["engines"], flow["edges"], flow["parallel"]
    if (
        not isinstance(engines, dict)
        or not engines
        or not isinstance(edges, list)
        or not isinstance(groups, list)
    ):
        raise ValueError("invalid dataflow declaration")
    for unit, names in engines.items():
        if (
            not isinstance(unit, str)
            or not unit.isidentifier()
            or not isinstance(names, list)
            or not names
            or any(not isinstance(name, str) or name not in mappings for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(f"invalid or unknown mappings for engine {unit}: {names}")
    blocked, deps = flow.get("exclusive", []), flow.get("prerequisites", [])
    if not isinstance(blocked, list) or not isinstance(deps, list):
        raise TypeError("expected lists of resource exclusions and prerequisites")
    for edge in [*edges, *deps]:
        if (
            not isinstance(edge, list)
            or len(edge) != 2
            or not all(isinstance(u, str) for u in edge)
        ):
            raise ValueError("expected a producer and consumer")
    if len(set(map(tuple, edges))) != len(edges):
        raise ValueError("duplicate dataflow edge")
    if len(set(map(tuple, deps))) != len(deps):
        raise ValueError("duplicate prerequisite")
    for group in [*groups, *blocked]:
        if (
            not isinstance(group, list)
            or len(group) < 2
            or not all(isinstance(u, str) for u in group)
            or len(set(group)) != len(group)
        ):
            raise ValueError("expected distinct engines in a parallel group")
    used = {unit for group in (*edges, *groups, *blocked, *deps) for unit in group}
    if used != engines.keys():
        raise ValueError(f"unknown or unused engines: {sorted(used ^ engines.keys())}")

    allowed = {frozenset(pair) for group in groups for pair in combinations(group, 2)}
    if any(
        frozenset(pair) in allowed
        for group in blocked
        for pair in combinations(group, 2)
    ):
        raise ValueError("contradictory parallel and exclusive declarations")
    order: TopologicalSorter[str] = TopologicalSorter()
    for before, after in deps:
        order.add(after, before)
    try:
        order.prepare()
    except CycleError as exc:
        raise ValueError("cyclic mandatory engine dependencies") from exc


def check_issue(flow: Record, active: set[str], completed: set[str]) -> None:
    """Check a simultaneous issue against declared hardware, without inferring overlap from edges."""
    if not (active | completed) <= flow["engines"].keys():
        raise ValueError("unknown engine")
    if any(len(active.intersection(group)) > 1 for group in flow.get("exclusive", ())):
        raise ValueError("exclusive resource conflict")
    for before, after in flow.get("prerequisites", ()):
        if after in active and before not in completed:
            raise ValueError(f"{after} requires completion of {before}")
    if len(active) > 1 and not any(active <= set(group) for group in flow["parallel"]):
        raise ValueError("no declared parallel issue for these engines")


def handoffs(flow: Record, producers: set[str], consumers: set[str]) -> list[list[str]]:
    """Join a witnessed dependency to declared engine paths without choosing a mapping."""
    engines = flow["engines"]
    return [
        [a, b]
        for a, b in flow["edges"]
        if producers.intersection(engines[a]) and consumers.intersection(engines[b])
    ]
