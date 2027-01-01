"""Instruction-side effects carried by both native and host-issued catalogs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import TypeVar

from ..formulas import Formula
from ..views import Record
from .control import CounterAccess, QueueVacancy, TranslationFlush
from .lane_ops import LaneEquation
from .operands import Value, record

Selectors = TypeVar("Selectors", bound=tuple[int, ...])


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
    result = {"kind": kinds[type(effect)], **asdict(effect)}
    if isinstance(effect, CounterAccess):
        result["after_update_drivers"] = list(effect.after_update_drivers)
    if isinstance(effect, LoadPlane):
        result["planes"] = list(effect.planes)
        for key in ("selectors", "resident", "unsupported"):
            result["acquire"][key] = list(result["acquire"][key])
    return result


class IssueRules:
    """Bind issue facts before export. Ambiguous forms need an explicit payload name."""

    def __init__(self) -> None:
        self.entries: dict[tuple[str, str | None], Record] = {}
        self.controllers: dict[str, Record] = {}

    def controller(self, command: str, protocol: Record) -> None:
        """Attach a protocol to its launch, wait or primary transition."""
        if command in self.controllers:
            raise ValueError(f"{command}: duplicate controller")
        self.controllers[command] = protocol

    def on(self, command: str, effect: Effect | None = None, *, form: str | None = None,
           enables: str | None = None, bank: str | None = None) -> None:
        if effect is not None:
            self._add(command, form, "issue_effect", _record(effect))
        for key, field in (("enables", enables), ("bank", bank)):
            if field is not None:
                if not field.isidentifier():
                    raise ValueError(f"invalid {key} identifier")
                self._add(command, form, key, field)

    def reductions(self, *commands: str, select: tuple[Value, ...] = (),
                   cases: Mapping[Selectors, ProductMode],
                   readout: tuple[Value, Mapping[int, str | None]] | None = None) -> None:
        """An independent readout selector applies to every product. Omitted codes remain unknown."""
        if any(len(key) != len(select) for key in cases):
            raise ValueError("expected one code for each product selector")
        rows: list[Record] = [{"values": list(key), **asdict(mode)} for key, mode in cases.items()]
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
        for command in commands:
            self._add(command, None, "reductions", binding)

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

    def lanes(self, command: str, equation: LaneEquation) -> None:
        """Bind a register operation independently of the encoding or issue width."""
        self._add(command, None, "lane_operation", equation.record())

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
            target.update(deepcopy(updates))
            rule = target.get("issue_effect", {})
            if "load_port" in target and rule.get("kind") == "load_setting":
                port = target["load_port"]
                for key, required in (("latency", port["writeback"] + 1), ("interval", port["interval"])):
                    if rule.get(key) not in (None, required):
                        raise ValueError(f"{name}: {key} disagrees with the shared load port")
                    rule[key] = required
