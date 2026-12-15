"""Assemble and execute the ordered SSA regions returned by a backend.

Adapted from atlas-mlir ba211b7d, python/atlas_mlir_native/mixed.py (Apache-2.0).
The backend binds individual regions. Merlin owns order, graph edges and live values.
"""

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import groupby

from .view_map import backing_slot


def _check_edges(rows, returns, inputs, read_key, write_key, aliases):
    """Validate logical SSA edges and their backing buffers in program order."""
    writes = [slot for row in rows for slot in row[write_key]]
    if len(set(writes)) != len(writes):
        raise ValueError("multiple definitions of an SSA slot")
    bases = {backing_slot(slot, aliases) for slot in aliases}
    if set(aliases).intersection((*writes, *returns, *bases)):
        raise ValueError("view aliases must be private and name a direct backing slot")
    targets = {slot: row["target"] for row in rows for slot in row[write_key]}
    if inputs is None:
        used = {backing_slot(slot, aliases) for row in rows for slot in row[read_key]}
        inputs = (used | set(returns)) - set(writes)
    available = set(inputs)
    if any(base not in available and targets.get(base) != "device" for base in bases):
        raise ValueError("a view alias requires a device result or graph input")
    if available.intersection(writes):
        raise ValueError("an SSA result overwrites a graph input")
    if available.intersection(aliases):
        raise ValueError("a view alias overwrites a graph input")
    required = set()
    for index, row in enumerate(rows):
        if row["target"] != "device" and any(slot in aliases for slot in row[read_key]):
            raise ValueError("a view alias requires device readers")
        reads = {backing_slot(slot, aliases) for slot in row[read_key]}
        missing = reads - available
        if missing:
            raise ValueError(f"region or operation {index} reads undefined slots {sorted(missing)}")
        required.update(reads)
        available.update(row[write_key])
    if missing := set(returns) - available:
        raise ValueError(f"undefined graph returns {sorted(missing)}")
    return (required | set(returns)) - set(writes)


def assemble_regions(commands, returns, *, inputs=None, aliases=None):
    """Group host operations and preserve explicitly selected device dispatches."""
    commands, returns = tuple(commands), tuple(returns)
    aliases = aliases or {}
    _check_edges(commands, returns, inputs, "reads", "writes", aliases)
    keys = [command["key"] for command in commands]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate operation identity")
    last = {backing_slot(slot, aliases): i for i, command in enumerate(commands) for slot in command["reads"]}
    last.update(dict.fromkeys(returns, len(commands)))

    def group(item):
        index, command = item
        target = command["target"]
        if target not in ("host", "device"):
            raise ValueError(f"unknown execution placement {target!r}")
        if target == "device" and "dispatch" in command:
            return target, ("dispatch", command["dispatch"])
        return target, index if command.get("intrinsic") or target == "device" else None

    regions = []
    for (target, identity), items in groupby(enumerate(commands), key=group):
        defined = {}
        reads = {}
        operations = []
        for end, row in items:
            operations.append(row["key"])
            reads.update(dict.fromkeys(slot for slot in row["reads"] if slot not in defined))
            defined.update(dict.fromkeys(row["writes"]))
        if isinstance(identity, tuple) and (identity[1] != operations[0] or len(operations) < 2):
            raise ValueError("a selected dispatch must be contiguous and named by its first member")
        regions.append({"target": target, "operations": operations, "inputs": list(reads),
                        "outputs": [slot for slot in defined if last.get(slot, -1) > end]})
    return regions


@dataclass(frozen=True)
class _Step:
    invoke: Callable[[list, object], Iterable]
    target: str
    inputs: tuple
    outputs: tuple
    release: tuple


class LinkedGraph:
    """Reusable bindings and liveness schedule. Each invocation uses its own SSA frame."""

    def __init__(self, regions, returns, bind, inputs, aliases=None):
        regions, returns = tuple(regions), tuple(returns)
        self.aliases = dict(aliases or {})
        self._required = _check_edges(regions, returns, inputs, "inputs", "outputs", self.aliases)
        self.region_counts = dict(Counter(r["target"] for r in regions))
        last = {self.storage(slot): i for i, r in enumerate(regions) for slot in (*r["inputs"], *r["outputs"])}
        keep = set(returns)
        steps = []
        for i, row in enumerate(regions):
            args, results = tuple(row["inputs"]), tuple(row["outputs"])
            storage = dict.fromkeys(self.storage(slot) for slot in args + results)
            release = tuple(slot for slot in storage if last[slot] == i and slot not in keep)
            steps.append(_Step(bind(row), row["target"], args, results, release))
        self.steps = tuple(steps)

    def storage(self, slot):
        """Resolve a logical slot to the frame that backs its bytes."""
        return backing_slot(slot, self.aliases)

    def run(self, frame, runtime):
        """Invoke each bound region in order. Region results must be ready for their next reader."""
        if self.aliases:
            raise ValueError("view alias bindings require the static pointer ABI")
        if missing := self._required.difference(frame):
            raise ValueError(f"missing graph inputs {sorted(missing)}")
        for step in self.steps:
            values = step.invoke([frame[key] for key in step.inputs], runtime)
            # Check arity before installing any part of the result in the live frame.
            frame.update(dict(zip(step.outputs, values, strict=True)))
            for slot in step.release:
                del frame[slot]
        return frame


def link_regions(regions, returns, bind, *, inputs=None, aliases=None):
    """Bind each region once and validate its external edges against the complete program."""
    return LinkedGraph(regions, returns, bind, inputs, aliases)


def link_calls(calls, *, inputs, returns):
    """Assemble already-compiled phases and host state updates into one live graph.

    Each call supplies (identity, input slots, output slots, invoke). The callable has
    the same synchronous ABI as a region binder's result: invoke(values, context).
    """
    regions, functions = [], {}
    for key, reads, writes, invoke in calls:
        if key in functions:
            raise ValueError(f"duplicate phase call {key!r}")
        functions[key] = invoke
        regions.append({"target": "phase", "operations": [key], "inputs": list(reads),
                        "outputs": list(writes)})
    return link_regions(regions, returns, lambda region: functions[region["operations"][0]], inputs=inputs)
