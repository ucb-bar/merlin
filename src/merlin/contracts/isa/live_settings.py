"""Command isolation and register fields that remain live until a fence."""

from collections import defaultdict
from collections.abc import Mapping

from ..views import Record
from .effect_expression import Expr
from .fields import OperandField
from .operands import commands


def validate_settings(isa: Record, launch: str, settings: Record) -> None:
    forms = {key: form for key, _, _, form in commands(isa)
             if "registers" in form and form.get("availability") not in ("reserved", "disabled")}
    if not isinstance(settings, dict) or not settings:
        raise ValueError(f"{launch}: expected live settings")
    for key, rule in settings.items():
        if (key not in forms or not isinstance(rule, dict) or set(rule) != {"when", "fields"}
                or key.partition(".")[0] == launch):
            raise ValueError(f"{launch}: invalid live setting {key}")
        layout = {f["name"]: f for r in forms[key]["registers"] for f in r["fields"]}
        fields, when = rule["fields"], rule["when"]
        if (not isinstance(fields, list) or not all(isinstance(k, str) and k in layout for k in fields)
                or len(set(fields)) != len(fields) or not isinstance(when, dict) or set(fields) & when.keys()
                or any(k not in layout or not OperandField(**layout[k]).accepts(v, xlen=layout[k]["width"])
                       for k, v in when.items())):
            raise ValueError(f"{launch}: invalid live fields for {key}")


def issue_forms(isa: Record) -> Record:
    return {m["id"]: m.get("payloads") or [m] for m in isa.get("instructions", ())}


def isolation_guards(forms: Record) -> dict[str, Expr]:
    """Bind each condition to the fields of a single, unambiguous payload."""
    guards = {}
    for name, variants in forms.items():
        for form in variants:
            if "isolate_when" not in form:
                continue
            names = [f["name"] for r in form.get("registers") or () for f in r["fields"]]
            guard = Expr(form["isolate_when"], set(names))
            if len(variants) != 1 or len(set(names)) != len(names) or not guard.names:
                raise ValueError(f"{name}: expected isolation to depend on a single payload")
            guards[name] = guard
    return guards


class LiveSettings:
    """Retain the last full setting across fences. Clear only the outstanding readers."""

    @classmethod
    def from_isa(cls, isa: Record) -> "LiveSettings":
        return cls(isa.get("controllers", {}), issue_forms(isa))

    def __init__(self, controllers: Record, forms: Record | None = None) -> None:
        self.isolation = isolation_guards(forms or {})
        self.pending: str | None = None
        self.isolated = False
        self.readers = {name for name, rule in controllers.items() if "hold_until_fence" in rule}
        self.writers: defaultdict[str, list[tuple[str, str, Record]]] = defaultdict(list)
        for name, rule in controllers.items():
            for key, setting in rule.get("hold_until_fence", {}).items():
                command, _, form = key.partition(".")
                self.writers[command].append((name, form, setting))
        self.active: set[str] = set()
        self.last: dict[tuple[str, str, str], tuple[int | None, ...]] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.readers or self.isolation)

    def fence(self) -> None:
        self.active.clear()
        self.pending = None
        self.isolated = False

    def observe(self, command: str, form: str | None, fields: Mapping[str, int | None]) -> None:
        # Unknown operands cannot establish that the interlock will fire.
        guard = self.isolation.get(command)
        isolate = guard is not None and guard(fields) != 0
        if self.pending and (self.isolated or isolate):
            raise ValueError(f"fence required between {self.pending} and {command}")
        changes = {}
        for reader, selected, rule in self.writers.get(command, ()):
            if form is not None and form != selected:
                continue
            when = rule["when"]
            if any(fields.get(k) is not None and fields[k] != v for k, v in when.items()):
                continue
            key = reader, command, selected
            values = tuple(fields.get(k) for k in rule["fields"])
            known = form is not None and all(fields.get(k) == v for k, v in when.items())
            known = known and bool(values) and None not in values
            if reader in self.active and (not known or values != self.last.get(key)):
                raise ValueError(f"{reader}: fence before changing {command}.{selected}")
            changes[key] = values if known else None
        for key, update in changes.items():
            if update is None:
                self.last.pop(key, None)
            else:
                self.last[key] = update
        if command in self.readers:
            self.active.add(command)
        self.pending = command
        self.isolated = isolate
