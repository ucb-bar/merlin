"""Instruction-side effects carried by both native and host-issued catalogs."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import asdict, dataclass

from ..views import Record


@dataclass(frozen=True)
class IssueGap:
    count: str


@dataclass(frozen=True)
class ClearFlag:
    flag: str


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
    latency: int
    interval: int


@dataclass(frozen=True, kw_only=True)
class Acquire:
    setting: str
    enabled: str
    wait: str
    selectors: tuple[str, ...]
    resident: tuple[str | None, ...]
    unsupported: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class LoadPlane:
    planes: tuple[str, ...]
    selector: str
    base: str
    width: str
    pitch: str
    rows: str
    start: str
    capacity: int
    alignment: int
    gated: str
    banks: int
    acquire: Acquire


Effect = IssueGap | ClearFlag | LoadSetting | LoadPlane


def _record(effect: Effect) -> Record:
    kinds = {IssueGap: "issue_gap", ClearFlag: "clear_flag", LoadSetting: "load_setting", LoadPlane: "load_plane"}
    result = {"kind": kinds[type(effect)], **asdict(effect)}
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

    def unavailable(self, driver: str, *commands: str) -> None:
        if not driver or not commands:
            raise ValueError("expected a driver and commands")
        for command in commands:
            entry = self.entries.setdefault((command, None), {})
            drivers = entry.setdefault("unavailable_drivers", [])
            if driver in drivers:
                raise ValueError(f"{command}: duplicate unavailable driver")
            drivers.append(driver)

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
