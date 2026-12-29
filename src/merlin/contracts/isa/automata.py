"""Data-only synchronous controllers over command fields and bounded state."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product

from ..views import Record
from .effect_expression import Expr
from .equations import Scalar


@dataclass(frozen=True)
class Transition:
    command: str
    updates: Mapping[str, Scalar]
    when: Scalar = 1

    def record(self) -> Record:
        return {"command": self.command, "when": str(self.when),
                "updates": {k: str(n) for k, n in self.updates.items()}}


def machine(*rules: Transition, registers: Mapping[str, tuple[int, int]]) -> Record:
    """Pairs in registers are (bit width, reset value). Use state.<name> to read old state."""
    return {"kind": "machine", "registers": {k: list(pair) for k, pair in registers.items()},
            "rules": [r.record() for r in rules]}


@dataclass(frozen=True)
class Edge:
    guard: Expr
    updates: dict[str, Expr]


class Automaton:
    """An event either takes one edge atomically or is refused without changing state."""

    def __init__(self, spec: Record, fields: Mapping[str, Record | None]) -> None:
        if (set(spec) != {"kind", "registers", "rules"} or spec["kind"] != "machine"
                or not isinstance(spec["rules"], list) or not spec["rules"]
                or not isinstance(spec["registers"], dict) or not spec["registers"]):
            raise ValueError("expected controller registers and transitions")
        self.limits: dict[str, int] = {}
        self.reset: dict[str, int] = {}
        for name, pair in spec["registers"].items():
            if not isinstance(name, str) or not name.isidentifier() or not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("invalid state register")
            width, value = pair
            if type(width) is not int or not 1 <= width <= 64 or type(value) is not int or not 0 <= value < 1 << width:
                raise ValueError(f"{name}: invalid width or reset")
            self.limits[name] = 1 << width
            self.reset[name] = value
        self.edges: dict[str, list[Edge]] = {}
        self.inputs: dict[str, dict[str, int]] = {}
        state = {f"state.{name}" for name in self.reset}
        for entry in spec["rules"]:
            if not isinstance(entry, dict) or set(entry) != {"command", "when", "updates"}:
                raise ValueError("invalid transition")
            cmd = entry["command"]
            layout = fields.get(cmd) if isinstance(cmd, str) else None
            if layout is None or not isinstance(entry["updates"], dict) or not entry["updates"].keys() <= self.reset.keys():
                raise ValueError(f"{cmd}: unknown command, ambiguous layout or invalid state update")
            scope = set(layout) | state
            guard = Expr(entry["when"], scope)
            updates = {k: Expr(v, scope) for k, v in entry["updates"].items()}
            self.edges.setdefault(cmd, []).append(Edge(guard, updates))
            used = self.inputs.setdefault(cmd, {})
            for expr in (guard, *updates.values()):
                for field in sorted(expr.names - state):
                    width = layout[field]["width"]
                    if type(width) is not int or not 1 <= width <= 64:
                        raise ValueError(f"{cmd}: invalid input width")
                    used[field] = 1 << width
        self.state = self.reset.copy()

    def advance(self, state: dict[str, int], command: str, fields: Mapping[str, int]) -> dict[str, int] | None:
        if command not in self.edges:
            raise ValueError(f"unknown event {command}")
        env = {f"state.{k}": n for k, n in state.items()}
        for key, limit in self.inputs[command].items():
            value = fields.get(key)
            if type(value) is not int or not 0 <= value < limit:
                raise ValueError(f"{command}: missing or invalid {key}")
            env[key] = value
        result = None
        for edge in self.edges[command]:
            active = edge.guard(env)
            if active is None:
                raise ValueError(f"{command}: unresolved guard")
            if not active:
                continue
            if result is not None:
                raise ValueError(f"{command}: overlapping transitions")
            result = state.copy()
            for key, update in edge.updates.items():
                n = update(env)
                if n is None or not 0 <= n < self.limits[key]:
                    raise ValueError(f"{command}: unresolved or overflowing update of {key}")
                result[key] = n
        return result

    def issue(self, command: str, fields: Mapping[str, int]) -> Record:
        before = self.state
        after = self.advance(before, command, fields)
        if after is None:
            raise ValueError(f"{command}: disabled in state {before}")
        self.state = after
        return {"action": "transition", "before": before.copy(), "after": after.copy()}

    def synthesize(self, *, budget: int = 65536) -> list[Record]:
        """Reachable transition table for all referenced input bit patterns, including refusals."""
        if type(budget) is not int or budget <= 0:
            raise ValueError("expected a positive transition budget")
        queue = deque([self.reset])
        seen = {tuple(self.reset.values())}
        table: list[Record] = []
        while queue:
            state = queue.popleft()
            for command, fields in self.inputs.items():
                count = 1
                for limit in fields.values():
                    count *= limit
                if len(table) + count > budget:
                    raise TimeoutError("controller exploration exceeds transition budget")
                for values in product(*(range(n) for n in fields.values())):
                    inputs = dict(zip(fields, values, strict=True))
                    after = self.advance(state, command, inputs)
                    table.append({"before": state.copy(), "command": command, "fields": inputs, "after": after})
                    if after is not None and tuple(after.values()) not in seen:
                        seen.add(tuple(after.values()))
                        queue.append(after)
        return table
