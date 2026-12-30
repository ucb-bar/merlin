"""Dependency tokens between engines. Check an observed event order without predicting cycles."""

import itertools
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from typing import Literal


@dataclass(frozen=True)
class Channel:
    source: str
    destination: str
    capacity: int | None = None

    def __post_init__(self) -> None:
        if not self.source or not self.destination or self.source == self.destination:
            raise ValueError("expected distinct named engines")
        if self.capacity is not None and (type(self.capacity) is not int or self.capacity <= 0):
            raise ValueError("expected positive channel depth")


@dataclass(frozen=True)
class Handshake:
    engine: str
    waits: tuple[str, ...] = ()
    signals: tuple[str, ...] = ()


class ChannelTrace:
    """Consume one token per input on issue and publish one per output on retirement."""

    def __init__(self, *channels: Channel, single_issue: bool = False) -> None:
        self.single_issue = single_issue
        self.channels = {(c.source, c.destination): c for c in channels}
        if not channels or len(self.channels) != len(channels):
            raise ValueError("expected unique channels")
        self.engines = {engine for pair in self.channels for engine in pair}
        self.pending: dict[tuple[str, str], list[str]] = {pair: [] for pair in self.channels}
        self.live: dict[str, Handshake] = {}
        self.dependencies: dict[str, tuple[str, ...]] = {}

    def issue(self, token: str, op: Handshake) -> tuple[str, ...]:
        if not token or token in self.dependencies or op.engine not in self.engines:
            raise ValueError("unknown engine or invalid issue token")
        if self.single_issue and any(op.engine == active.engine for active in self.live.values()):
            raise ValueError(f"{op.engine}: prior command has not retired")
        inputs = [(src, op.engine) for src in op.waits]
        outputs = [(op.engine, dst) for dst in op.signals]
        pairs = inputs + outputs
        if len(set(pairs)) != len(pairs) or not set(pairs) <= self.channels.keys():
            raise ValueError("unknown or duplicate dependency channel")
        if any(not self.pending[pair] for pair in inputs):
            raise ValueError(f"{token}: waiting for producer completion")
        self.live[token] = op
        parents = tuple(self.pending[pair].pop(0) for pair in inputs)
        self.dependencies[token] = parents
        return parents

    def retire(self, token: str) -> None:
        if token not in self.live:
            raise ValueError("no such active command")
        op = self.live[token]
        outputs = [(op.engine, dst) for dst in op.signals]
        for pair in outputs:
            capacity = self.channels[pair].capacity
            if capacity is not None and len(self.pending[pair]) >= capacity:
                raise ValueError(f"{token}: full dependency channel")
        for pair in outputs:
            self.pending[pair].append(token)
        del self.live[token]

    def finish(self) -> None:
        if self.live or any(self.pending.values()):
            raise ValueError("unfinished commands or unconsumed dependency tokens")


@dataclass(frozen=True)
class Event:
    packet: int
    phase: Literal["fetch", "dequeue", "issue", "retire"]


@dataclass(frozen=True)
class ChannelPlan:
    """One feasible event order, with data dependencies independent of queue capacity."""

    events: tuple[Event, ...]
    parents: tuple[tuple[int, ...], ...]


def order_channels(channels: tuple[Channel, ...], commands: tuple[Handshake, ...], *,
                   queue_depth: int | None = None) -> ChannelPlan:
    """Check single-issue in-order engines with atomic waits and atomic completion signals.

    On a depth-D channel, signal i+D needs the slot freed by wait i. The
    wait happens at issue. It is safe for the sender to retire before the
    receiver has finished, so this credit never becomes a data dependency.

    With finite command queues one fetcher enqueues in program order.
    Each idle engine can dequeue one command before waiting for its tokens.
    A blocked enqueue can therefore hide a producer on a different engine.
    """
    if queue_depth is not None and (type(queue_depth) is not int or queue_depth < 1):
        raise ValueError("expected positive command FIFO depth")
    depth = {(ch.source, ch.destination): ch.capacity for ch in channels}
    if not depth or len(depth) != len(channels):
        raise ValueError("expected unique channels")
    engines = {engine for edge in depth for engine in edge}
    sends: dict[tuple[str, str], list[int]] = {edge: [] for edge in depth}
    waits: dict[tuple[str, str], list[int]] = {edge: [] for edge in depth}
    previous: dict[str, int] = {}
    parents: list[set[int]] = []
    issue = [Event(i, "issue") for i in range(len(commands))]
    retire = [Event(i, "retire") for i in range(len(commands))]
    graph = {finish: {start} for start, finish in zip(issue, retire, strict=True)}
    for i, op in enumerate(commands):
        if op.engine not in engines:
            raise ValueError(f"unknown engine at packet {i}")
        parents.append({previous[op.engine]} if op.engine in previous else set())
        previous[op.engine] = i
        for table, edges in (
            (sends, [(op.engine, dst) for dst in op.signals]),
            (waits, [(src, op.engine) for src in op.waits]),
        ):
            if len(set(edges)) != len(edges) or not set(edges) <= table.keys():
                raise ValueError(f"unknown or duplicate dependency channel at packet {i}")
            for edge in edges:
                table[edge].append(i)

    for edge, capacity in depth.items():
        producers, consumers = sends[edge], waits[edge]
        if len(producers) != len(consumers):
            raise ValueError(f"unbalanced tokens on {edge}")
        for index, (send, receive) in enumerate(zip(producers, consumers, strict=True)):
            parents[receive].add(send)
            if capacity is not None and index >= capacity:
                graph[retire[send]].add(issue[consumers[index - capacity]])
    for start, deps in zip(issue, parents, strict=True):
        graph[start] = {retire[parent] for parent in deps}
    if queue_depth is not None:
        queues: dict[str, list[Event]] = {engine: [] for engine in engines}
        for i, op in enumerate(commands):
            fetch, take = Event(i, "fetch"), Event(i, "dequeue")
            prior = queues[op.engine]
            graph[fetch] = {Event(i - 1, "fetch")} if i else set()
            if len(prior) >= queue_depth:
                graph[fetch].add(prior[-queue_depth])
            graph[take] = {fetch}
            if prior:
                graph[take].add(retire[prior[-1].packet])
            graph[issue[i]].add(take)
            prior.append(take)
    try:
        events = tuple(TopologicalSorter(graph).static_order())
    except CycleError as error:
        cycle = error.args[1]
        stalled = any(a.phase == "issue" and b.phase == "retire" and a.packet != b.packet
                      for a, b in itertools.pairwise(cycle))
        reason = "FIFO capacity" if stalled else "queue order or tokens"
        if any(event.phase == "fetch" for event in cycle):
            reason = "command FIFO capacity"
        path = " -> ".join(f"{ev.phase}({ev.packet})" for ev in cycle[:12])
        raise ValueError(f"cyclic packet dependencies ({reason}): {path}") from error
    return ChannelPlan(events, tuple(tuple(sorted(deps)) for deps in parents))
