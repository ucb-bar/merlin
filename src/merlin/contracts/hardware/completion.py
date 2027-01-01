"""Release issue resources on observed writebacks, including independent output stalls."""

from __future__ import annotations

from dataclasses import dataclass

from ..isa.operands import TileWrite
from ..isa.rv32 import Commands, Instruction
from ..views import Record


@dataclass(frozen=True)
class Writes:
    """Visible writes after a prefix of accepted responses that update only internal state."""

    count: int
    after: int = 0

    def __post_init__(self) -> None:
        if type(self.count) is not int or self.count < 1 or type(self.after) is not int or self.after < 0:
            raise ValueError("expected positive writes and a nonnegative response prefix")


Outputs = tuple[int | Writes, ...]
Group = Commands | tuple[Commands | TileWrite, ...]


def _counts(outputs: Outputs) -> Record:
    prefix = [out.after if isinstance(out, Writes) else 0 for out in outputs]
    writes = [out.count if isinstance(out, Writes) else out for out in outputs]
    return {"writes": writes, **({"prefix": prefix} if any(prefix) else {})}


@dataclass(frozen=True)
class WritebackPool:
    """Instructions occupy slots and exclusive logic until every output finishes."""

    name: str
    capacity: int
    instructions: tuple[Instruction, ...]
    default_writes: Outputs
    exclusive: Group = ()
    shared_logic: tuple[Group, ...] = ()
    overrides: tuple[tuple[Group, Outputs], ...] = ()

    def record(self) -> Record:
        members = {op.name: op for op in self.instructions}
        if len(members) != len(self.instructions):
            raise ValueError("duplicate instruction in writeback pool")

        def names(group: Group) -> tuple[str, ...]:
            operations = []
            for item in (group,) if isinstance(group, Commands) else group:
                if isinstance(item, TileWrite):
                    operations.append(item.operation)
                else:
                    operations.extend(op.tile.operation for op in item.members(members))
            return tuple(operations)

        exclusive = names(self.exclusive)
        operations = {key: op.tile.operation for key, op in members.items()}
        known = set(operations.values())
        logic: dict[str, str] = {}
        writes: dict[str, Outputs] = {}
        if not known or not set(exclusive) <= known:
            raise ValueError("unknown exclusive operation or empty pool")
        for group in map(names, self.shared_logic):
            if not group or not set(group) <= known or logic.keys() & set(group):
                raise ValueError("unknown or overlapping logic group")
            logic.update(dict.fromkeys(group, group[0]))
        for layouts, counts in self.overrides:
            group = names(layouts)
            if not group or not set(group) <= known or writes.keys() & set(group):
                raise ValueError("unknown or overlapping writeback group")
            writes.update(dict.fromkeys(group, counts))
        return {"capacity": self.capacity, "instructions": {
            key: {"slots": self.capacity if op in exclusive else 1, "logic": logic.get(op, op),
                  **_counts(writes.get(op, self.default_writes))}
            for key, op in operations.items()
        }}


def validate_pools(pools: Record, instructions: set[str] | None) -> None:
    if not isinstance(pools, dict):
        raise ValueError("invalid writeback pools")
    seen: set[str] = set()
    for name, pool in pools.items():
        if (not isinstance(name, str) or not name.isidentifier() or not isinstance(pool, dict)
                or set(pool) != {"capacity", "instructions"} or not isinstance(pool["instructions"], dict)
                or not pool["instructions"]):
            raise ValueError("invalid writeback pool")
        capacity = pool["capacity"]
        if type(capacity) is not int or capacity < 1:
            raise ValueError("invalid writeback pool")
        for command, claim in pool["instructions"].items():
            if not isinstance(command, str) or (instructions is not None and command not in instructions) or command in seen:
                raise ValueError(f"{command}: unknown or ambiguous issue pool")
            seen.add(command)
            if not isinstance(claim, dict):
                raise ValueError(f"{command}: expected writeback counts")
            prefix = claim.get("prefix")
            if (not {"slots", "logic", "writes"} <= claim.keys() <= {"slots", "logic", "writes", "prefix"}
                    or not isinstance(claim["writes"], list)
                    or ("prefix" in claim and (not isinstance(prefix, list) or len(prefix) != len(claim["writes"])
                        or any(type(n) is not int or n < 0 for n in prefix)))):
                raise ValueError(f"{command}: invalid output response prefix")
            if (type(claim["slots"]) is not int or not 1 <= claim["slots"] <= capacity
                    or not isinstance(claim["logic"], str) or not claim["logic"]
                    or not claim["writes"] or any(type(n) is not int or n < 1 for n in claim["writes"])):
                raise ValueError(f"{command}: invalid resource or writeback count")


@dataclass
class _Live:
    pool: Record
    claim: Record
    remaining: list[int]
    prefix: list[int]
    observed: list[str | None]


class CompletionTrace:
    """Consume in-order issue and accepted output events. Only dependencies supplied are checked."""

    def __init__(self, pools: Record) -> None:
        validate_pools(pools, None)
        self.claims = {key: (pool, claim) for pool in pools.values() for key, claim in pool["instructions"].items()}
        self.live: dict[str, _Live] = {}
        self.completed: set[str] = set()

    def issue(self, token: str, instruction: str, *, after: tuple[str, ...] = ()) -> None:
        if instruction not in self.claims:
            raise ValueError(f"{instruction}: missing completion rule")
        if token in self.live or token in self.completed or not set(after) <= self.completed:
            raise ValueError(f"{token}: duplicate issue or unfinished dependency")
        pool, claim = self.claims[instruction]
        active = [item.claim for item in self.live.values() if item.pool is pool]
        if sum(other["slots"] for other in active) + claim["slots"] > pool["capacity"]:
            raise ValueError(f"{instruction}: insufficient issue slots")
        if any(other["logic"] == claim["logic"] for other in active):
            raise ValueError(f"{instruction}: shared logic busy")
        writes = list(claim["writes"])
        self.live[token] = _Live(pool, claim, writes, list(claim.get("prefix", [0] * len(writes))), [None] * len(writes))

    def accept(self, token: str, output: int, count: int = 1) -> bool:
        """Observe visible writes only. Internal progress is not independently established."""
        return self._advance(token, output, count, "writes", None)

    def respond(self, token: str, output: int, count: int = 1, *, writes: int | None = None) -> bool:
        """Observe accepted responses. Optionally verify how many of these reached storage."""
        return self._advance(token, output, count, "responses", writes)

    def _advance(self, token: str, output: int, count: int, kind: str, writes: int | None) -> bool:
        if token not in self.live:
            raise ValueError(f"{token}: no active producer")
        state = self.live[token]
        if (type(output) is not int or not 0 <= output < len(state.remaining)
                or type(count) is not int or count < 1):
            raise ValueError(f"{token}: invalid writeback")
        if state.observed[output] not in (None, kind):
            raise ValueError(f"{token}: cannot mix write and response counts on one output")
        hidden = min(state.prefix[output], count) if kind == "responses" else 0
        visible = count - hidden
        if visible > state.remaining[output]:
            raise ValueError(f"{token}: invalid writeback")
        if writes is not None and (type(writes) is not int or writes != visible):
            raise ValueError(f"{token}: expected {visible} visible writes, observed {writes}")
        state.observed[output] = kind
        state.prefix[output] -= hidden
        state.remaining[output] -= visible
        if any(state.remaining):
            return False
        self.completed.add(token)
        del self.live[token]
        return True

    def finish(self) -> None:
        if self.live:
            raise ValueError(f"unfinished outputs for {sorted(self.live)}")


def obligations(pools: Record) -> dict[str, Record]:
    """Remaining proof obligations for each issued instruction, in hardware port order."""
    result: dict[str, Record] = {}
    for name, pool in pools.items():
        for instruction, claim in pool["instructions"].items():
            writes = claim["writes"]
            prefix = claim.get("prefix", [0] * len(writes))
            result[instruction] = {
                "pool": name, "capacity": pool["capacity"], "slots": claim["slots"],
                "logic": claim["logic"], "writes": list(writes),
                "responses": [n + skipped for n, skipped in zip(writes, prefix, strict=True)],
            }
    return result
