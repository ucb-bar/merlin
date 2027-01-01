"""Instruction-side effects carried by both native and host-issued catalogs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from types import EllipsisType
from typing import TYPE_CHECKING, TypeVar

from ..formulas import Formula
from ..numerics.scaled import BlockProduct
from ..views import Record
from .control import CounterAccess, QueueVacancy, TranslationFlush
from .fields import OperandField
from .operands import Value, record

if TYPE_CHECKING:
    from .rv32 import Instruction

Selectors = TypeVar("Selectors", bound=tuple[int, ...])


@dataclass(frozen=True)
class Disabled:
    reason: str
    effect: str | None


def disabled(reason: str, *, effect: str | None = None) -> Disabled:
    """Keep the mnemonic decodable and explain why software cannot issue it."""
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("a disabled instruction needs a reason")
    return Disabled(reason, effect)


@dataclass(frozen=True)
class ProductMode:
    """A recurrence and the optional conversion and post-operation selected on readout."""

    reduction: str
    readout: str | None = None
    post: str | None = None


@dataclass(frozen=True)
class IssueGap:
    count: str


@dataclass(frozen=True)
class ClearFlag:
    flag: str


@dataclass(frozen=True)
class LoadPort:
    """Loads share one request path. A response owns the destination write ports for one cycle."""

    name: str
    interval: int
    writeback: int

    def __post_init__(self) -> None:
        if (not isinstance(self.name, str) or not self.name.isidentifier()
                or type(self.interval) is not int or self.interval < 1
                or type(self.writeback) is not int or self.writeback < 0):
            raise ValueError("invalid load port, issue interval or writeback offset")


@dataclass(frozen=True, kw_only=True)
class LoadSetting:
    memory: str
    base: str
    offset: str
    alignment: int
    bytes: int
    address_bits: int
    setting: str
    selector: str
    field: str
    latency: int | None = None
    interval: int | None = None


@dataclass(frozen=True, kw_only=True)
class Acquire:
    setting: str
    enabled: str
    wait: str = "wait"
    selectors: tuple[str, ...]
    resident: tuple[str | None, ...]
    unsupported: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class LoadPlane:
    planes: tuple[str, ...]
    selector: str
    base: str
    address_bits: int
    width: str
    pitch: str = "pitch"
    rows: str = "rows"
    start: str
    capacity: int
    alignment: int
    gated: str = "gated"
    banks: int
    acquire: Acquire


Effect = CounterAccess | QueueVacancy | TranslationFlush | IssueGap | ClearFlag | LoadSetting | LoadPlane


def _record(effect: Effect) -> Record:
    kinds = {CounterAccess: "counter_access", QueueVacancy: "queue_vacancy", TranslationFlush: "translation_flush",
             IssueGap: "issue_gap", ClearFlag: "clear_flag", LoadSetting: "load_setting", LoadPlane: "load_plane"}

    def fields(items: list[tuple[str, object]]) -> Record:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in items}

    return {"kind": kinds[type(effect)], **asdict(effect, dict_factory=fields)}


@dataclass(frozen=True)
class Wait:
    """The named transfers share one completion channel and an optional ring of issue slots."""

    command: Instruction
    issues: tuple[str, ...]
    channel: str
    initial: dict[str, int]
    ring_slots: int | None = None

    def record(self) -> Record:
        return {"kind": "wait", "issues": list(self.issues), "channel": self.channel, "initial": dict(self.initial),
                **({"ring_slots": self.ring_slots} if self.ring_slots is not None else {})}


class IssueRules:
    """Bind issue facts before export. Ambiguous forms need an explicit payload name."""

    def __init__(self) -> None:
        self.entries: dict[tuple[str, str | None], Record] = {}
        self.waits: dict[str, Wait] = {}
        self.block_products: dict[str, tuple[BlockProduct, ...]] = {}

    def wait(self, command: Instruction, issues: Iterable[str], *, channel: str,
             initial: Mapping[str, int] | None = None, ring_slots: int | None = None) -> Wait:
        if command.name in self.waits:
            raise ValueError(f"{command.name}: duplicate controller")
        ports = [port for port in command.operands if isinstance(port, OperandField) and port.name == channel]
        if ring_slots is not None and not any(ring_slots <= 1 << port.bit_width for port in ports):
            raise ValueError(f"{command.name}: {channel} cannot name {ring_slots} slots")
        wait = Wait(command, tuple(issues), channel, dict(initial or {}), ring_slots)
        self.waits[command.name] = wait
        return wait

    @property
    def controllers(self) -> dict[str, Record]:
        return {name: wait.record() for name, wait in self.waits.items()}

    def on(self, command: str, effect: Effect | None = None, *, form: str | None = None,
           enables: str | None = None, bank: str | None = None) -> None:
        if effect is not None:
            if not isinstance(effect, Effect):
                raise TypeError("expected a typed instruction effect")
            self._add(command, form, "issue_effect", effect)
        for key, field in (("enables", enables), ("bank", bank)):
            if field is not None:
                if not field.isidentifier():
                    raise ValueError(f"invalid {key} identifier")
                self._add(command, form, key, field)

    def effect(self, command: str, form: str | None = None) -> Effect | None:
        """Resolve the typed effect before exporting a catalog."""
        effect = self.entries.get((command, None), {}).get("issue_effect")
        if form is not None and "issue_effect" in (entry := self.entries.get((command, form), {})):
            if effect is not None:
                raise ValueError(f"{command}: conflicting issue declarations")
            effect = entry["issue_effect"]
        return effect

    def reductions(self, *commands: str, select: tuple[Value, ...] = (),
                   cases: Mapping[Selectors, ProductMode | BlockProduct],
                   formats: tuple[Value, ...] = (), table: Value | None | EllipsisType = ...,
                   readout: tuple[Value, Mapping[int, str | None]] | None = None) -> None:
        """An independent readout selector applies to every product. Omitted codes remain unknown.

        A block product names the selectors of its operand formats and of its lookup table, or None without a table.
        """
        if any(len(key) != len(select) for key in cases):
            raise ValueError("expected one code for each product selector")
        rows: list[Record] = []
        fields = [record(field) for field in select]
        for key, mode in cases.items():
            if isinstance(mode, BlockProduct):
                roles = [record(field) for field in (*formats, *([] if table is None else [table]))]
                if not formats or table is ... or any(role not in fields or roles.count(role) > 1 for role in roles):
                    raise ValueError("a block product names distinct selectors of its formats and its table, or table=None")
                codes = [mode.format.config_code] * len(formats) + [int(mode.format.native is not None)]
                if any(key[fields.index(role)] != code for role, code in zip(roles, codes)):
                    raise ValueError(f"{mode.name}: selector {key} disagrees with its formats or its table")
                mode = ProductMode(mode.name)
            rows.append({"values": list(key), **asdict(mode)})
        if readout is not None:
            field, outputs = readout
            if not outputs or any(row["readout"] is not None for row in rows):
                raise ValueError("expected independent readouts on products without a fixed readout")
            select = (*select, field)
            rows = [
                {**row, "values": [*row["values"], code], "readout": name}
                for row in rows for code, name in outputs.items()
            ]
        binding = {"select": [record(field) for field in select], "cases": rows}
        products = tuple(mode for mode in cases.values() if isinstance(mode, BlockProduct))
        for command in commands:
            self._add(command, None, "reductions", binding)
            if products and len(products) == len(cases):
                self.block_products[command] = products

    def emits(self, launch: str, *forms: str) -> None:
        """Constrain a counted child with multiple payloads to its issued form."""
        self._add(launch, None, "emits", list(forms))

    def isolate(self, command: str, *, when: Formula) -> None:
        """Require a fence between this issue and any other command when its interlock can miss."""
        if not isinstance(when, Formula):
            raise TypeError("command isolation requires a field equation")
        self._add(command, None, "isolate_when", str(when))

    def unavailable(self, driver: str, *commands: str) -> None:
        if not driver or not commands:
            raise ValueError("expected a driver and commands")
        for command in commands:
            entry = self.entries.setdefault((command, None), {})
            drivers = entry.setdefault("unavailable_drivers", [])
            if driver in drivers:
                raise ValueError(f"{command}: duplicate unavailable driver")
            drivers.append(driver)

    def load_port(self, commands: Iterable[str], port: LoadPort) -> None:
        """All destination files on this bus are reserved while a response writes back."""
        names = tuple(commands)
        if not names:
            raise ValueError("a load port needs at least one instruction")
        for name in names:
            self._add(name, None, "load_port", asdict(port))

    def riscv(self, commands: Iterable[str]) -> None:
        for name in commands:
            self._add(name, None, "scalar", {"isa": "riscv", "operation": name.lower()})

    def _add(self, name: str, form: str | None, key: str, value: object) -> None:
        entry = self.entries.setdefault((name, form), {})
        if key in entry:
            raise ValueError(f"{name}: duplicate {key}")
        entry[key] = value

    def apply(self, rows: list[Record]) -> None:
        by_name = {op["id"]: op for op in rows}
        for (name, form), updates in self.entries.items():
            if name not in by_name:
                raise ValueError(f"unknown instruction {name}")
            op = by_name[name]
            options = [p for p in op.get("payloads") or [op] if form is None or p.get("name") == form]
            if len(options) != 1:
                raise ValueError(f"{name}: expected one matching form")
            target = options[0]
            if any(target.get(key) is not None for key in updates):
                raise ValueError(f"{name}: conflicting issue declarations")
            # Scalar semantics follow any load port in the instruction record.
            for key in sorted(updates, key=lambda k: k == "scalar"):
                value = updates[key]
                target[key] = _record(value) if key == "issue_effect" else deepcopy(value)
            rule = target.get("issue_effect", {})
            if "load_port" in target and rule.get("kind") == "load_setting":
                port = target["load_port"]
                for key, required in (("latency", port["writeback"] + 1), ("interval", port["interval"])):
                    if rule.get(key) not in (None, required):
                        raise ValueError(f"{name}: {key} disagrees with the shared load port")
                    rule[key] = required
