"""Controller state at command boundaries. Rotation models reuse, not physical completion time."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping

from ..formulas import Formula
from ..views import Record
from .automata import Automaton
from .effect_expression import Expr
from .encoding import decode, decode_payload
from .fields import OperandField
from .live_settings import (
    LiveSettings,
    isolation_guards,
    issue_forms,
    validate_settings,
)
from .operands import commands, references
from .rotations import Partitioning, Rotation

State = dict[str, tuple[int, int | None]]
Fields = dict[str, int]


class NoProgress(ValueError):
    """A decodable launch cannot make the transition to running."""


class InvalidSettings(ValueError):
    """The sampled configuration does not meet a launch requirement."""


def launch(configured_by: list[str] | tuple[str, ...], *, slots: int, resets: Fields | None = None,
           progress: Formula | None = None, rotation: Rotation | None = None) -> Record:
    """A launch samples a slot. Before its next use only the named fields are reset."""
    if progress is not None and not isinstance(progress, Formula):
        raise TypeError("launch progress requires a field equation")
    return {"kind": "launch", "configured_by": list(configured_by), "slots": slots, "resets": dict(resets or {}),
            **({"progress": str(progress)} if progress is not None else {}),
            **({"rotation": rotation.record()} if rotation is not None else {})}


def wait(issues: list[str] | tuple[str, ...], *, channel: str, initial: Fields | None = None,
         ring_slots: int | None = None) -> Record:
    """A channel drains on wait. A tagged ring has one busy bit per channel and a rotating issue slot."""
    return {"kind": "wait", "issues": list(issues), "channel": channel, "initial": dict(initial or {}),
            **({"ring_slots": ring_slots} if ring_slots is not None else {})}


class ChannelRing:
    """A wait releases its channel and the slot assigned at issue. Only issues move the cursor."""

    def __init__(self, wait: str, channel: str, slots: int) -> None:
        if type(slots) is not int or slots < 1:
            raise ValueError(f"{wait}: expected a positive number of ring slots")
        self.wait = wait
        self.channel = channel
        self.slots = slots
        self.cursor = 0
        self.live: dict[int, int] = {}

    def distances(self) -> dict[int, int]:
        """Issues remaining before each occupied slot reaches the cursor."""
        return {tag: (slot - self.cursor) % self.slots for tag, slot in self.live.items()}

    def observe(self, command: str, fields: Mapping[str, int]) -> None:
        tag = fields.get(self.channel)
        if type(tag) is not int or tag < 0:
            raise ValueError(f"{command}: expected a constant {self.channel}")
        if command == self.wait:
            self.live.pop(tag, None)
            return
        if tag in self.live:
            raise ValueError(f"{command}: channel {tag} still awaits {self.wait}")
        if self.cursor in self.live.values():
            raise ValueError(f"{command}: ring slot {self.cursor} still awaits {self.wait}")
        self.live[tag] = self.cursor
        self.cursor = (self.cursor + 1) % self.slots


def channel_rings(controllers: Record) -> dict[str, ChannelRing]:
    """Index the same ring by every instruction that advances or drains it."""
    rings = {}
    for name, rule in controllers.items():
        if rule["kind"] == "wait" and "ring_slots" in rule:
            ring = ChannelRing(name, rule["channel"], rule["ring_slots"])
            rings.update(dict.fromkeys([name, *rule["issues"]], ring))
    return rings


def _layouts(isa: Record) -> dict[str, Record | None]:
    layouts: dict[str, Record | None] = {}
    for key, _, _, form in commands(isa):
        if form.get("availability") in ("reserved", "disabled"):
            continue
        fields = (form["operands"] if "registers" not in form
                  else [f for reg in form["registers"] for f in reg["fields"]])
        name = key.partition(".")[0]
        unique = {f["name"]: f for f in fields}
        layouts[name] = None if name in layouts or len(unique) != len(fields) else unique
    return layouts


def _reads(form: Record) -> set[str]:
    refs = [r for r in references(form.get("cases", ())) if r[0] == "last"]
    if any(len(r) != 3 for r in refs):
        raise ValueError("channel controller cannot resolve a banked setting")
    return {f"{r[1]}.{r[2]}" for r in refs}


def _requirement(rule: Record, name: str, layouts: Mapping[str, Record | None]) -> Expr:
    scope = {f"{cmd}.{key}" for cmd in rule["configured_by"] for key in (layouts[cmd] or {})}
    if set(layouts[name] or {}) & set(rule["configured_by"]):
        raise ValueError(f"{name}: launch field shadows a setting")
    scope.update(layouts[name] or {})
    scope.update(rule["configured_by"])
    guard = Expr(rule["requires"], scope)
    if not guard.names:
        raise ValueError("expected a launch requirement on sampled settings")
    return guard


def _partition(rule: Record, name: str, layouts: Mapping[str, Record | None]) -> Partitioning:
    scope = set(layouts[name] or {})
    scope.update(f"{cmd}.{key}" for cmd in rule["configured_by"] for key in (layouts[cmd] or {}))
    return Partitioning.bind(rule["rotation"], rule["slots"], scope)


def validate(isa: Record, memories: Record | None = None) -> None:
    rules = isa.get("controllers", {})
    if not isinstance(rules, dict):
        raise ValueError("expected controller declarations keyed by command")
    isolation_guards(issue_forms(isa))
    if not rules:
        return
    layouts = _layouts(isa)
    taken: set[str] = set()
    settings: set[str] = set()
    settings_defaults: Fields = {}
    native = {row["id"]: row for row in isa["instructions"]}
    for command, rule in rules.items():
        kind = rule.get("kind") if isinstance(rule, dict) else None
        if kind == "machine":
            events = Automaton(rule, layouts).edges.keys()
            if command not in events or taken.intersection(events):
                raise ValueError(f"{command}: machine must own its key and exclusive commands")
            taken.update(events)
            continue
        if kind == "launch":
            optional = {"progress", "rotation", "requires", "hold_until_fence"}
            if (set(rule) - optional != {"kind", "configured_by", "slots", "resets"}
                    or type(rule["slots"]) is not int or rule["slots"] <= 0):
                raise ValueError(f"{command}: invalid launch controller")
            if "hold_until_fence" in rule:
                validate_settings(isa, command, rule["hold_until_fence"])
                settings.update(key.partition(".")[0] for key in rule["hold_until_fence"])
            if "progress" in rule:
                guard = Expr(rule["progress"], set(layouts.get(command) or {}))
                if not guard.names:
                    raise ValueError(f"{command}: expected progress to depend on launch fields")
            inputs, defaults = rule["configured_by"], rule["resets"]
        elif kind == "wait":
            if set(rule) - {"ring_slots"} != {"kind", "issues", "channel", "initial"} or not isinstance(rule["channel"], str):
                raise ValueError(f"{command}: invalid channel controller")
            if "ring_slots" in rule:
                ChannelRing(command, rule["channel"], rule["ring_slots"])
            inputs, defaults = rule["issues"], rule["initial"]
        else:
            raise ValueError(f"{command}: unknown controller kind")
        if not isinstance(inputs, list) or not inputs or not isinstance(defaults, dict):
            raise ValueError(f"{command}: expected input commands and reset values")
        for name in [command, *inputs]:
            if not isinstance(name, str) or layouts.get(name) is None or name in taken:
                raise ValueError(f"{command}: unknown, ambiguous or shared controller command {name}")
            taken.add(name)
        if "requires" in rule:
            _requirement(rule, command, layouts)
        if "rotation" in rule:
            partition = _partition(rule, command, layouts)
            if memories is not None:
                partition.check_capacity(memories)
        if kind == "wait":
            channel = rule["channel"]
            if any(channel not in (layouts[name] or {}) for name in [command, *inputs]):
                raise ValueError(f"{command}: missing channel field")
            if len({(layouts[name] or {})[channel]["width"] for name in [command, *inputs]}) != 1:
                raise ValueError(f"{command}: inconsistent channel widths")
            if any(native[name].get("payloads") for name in [command, *inputs]):
                raise ValueError(f"{command}: channel issues require word operands")
            reads = set().union(*(_reads(native[name]) for name in inputs))
            for ref in reads:
                source, _, field = ref.partition(".")
                if field not in (layouts.get(source) or {}) or native[source].get("payloads"):
                    raise ValueError(f"{command}: unknown or ambiguous setting {ref}")
                settings.add(source)
            if not defaults.keys() <= reads:
                raise ValueError(f"{command}: initial value does not name an issue's setting")
        for key, value in defaults.items():
            if not isinstance(key, str) or key.endswith("."):
                raise ValueError(f"{command}: invalid reset key")
            name, _, field = key.partition(".")
            if kind == "launch" and name not in inputs:
                raise ValueError(f"{command}: reset outside the controller")
            if kind == "wait" and key in settings_defaults and settings_defaults[key] != value:
                raise ValueError(f"{command}: conflicting initial value for {key}")
            if kind == "wait":
                settings_defaults[key] = value
            layout = (layouts.get(name) or {}).get(field)
            if (type(value) is not int or (not field and value != 0)
                    or field and (layout is None or not 0 <= value < 1 << layout["width"])):
                raise ValueError(f"{command}: invalid reset for {key}")
    if settings & taken:
        raise ValueError("controller setting also has an issue or launch role")


class Controllers:
    """Replay resolved operands. Each snapshot retains the issuing step for every field."""

    def __init__(self, isa: Record) -> None:
        validate(isa)
        self.rules = isa.get("controllers", {})
        self.modes = {m["id"]: m for m in isa["instructions"]}
        layouts = _layouts(isa)
        self.layouts = {name: row for name, row in layouts.items() if row is not None}
        self.owner: dict[str, str] = {}
        self.cursor: defaultdict[str, int] = defaultdict(int)
        self.banks: dict[tuple[str, int], State] = {}
        self.pending: defaultdict[tuple[str, int], list[int]] = defaultdict(list)
        self.rings = channel_rings(self.rules)
        self.live = LiveSettings.from_isa(isa)
        self.current: State = {}
        self.reads: dict[str, list[str]] = {}
        self.writes: defaultdict[str, set[str]] = defaultdict(set)
        self.machines: dict[str, Automaton] = {}
        self.partition: dict[str, Partitioning] = {}
        self.positions: dict[str, dict[str, int | None]] = {}
        self.requirements: dict[str, Expr] = {}
        self.progress: dict[str, Expr] = {}
        self.domains: dict[str, dict[str, range]] = {}
        for name, rule in self.rules.items():
            if rule["kind"] == "machine":
                machine = self.machines[name] = Automaton(rule, layouts)
                self.owner.update(dict.fromkeys(machine.edges, name))
            elif rule["kind"] == "launch":
                self.owner.update(dict.fromkeys(rule["configured_by"], name))
                if "requires" in rule:
                    self.requirements[name] = _requirement(rule, name, layouts)
                if "rotation" in rule:
                    self.partition[name] = _partition(rule, name, layouts)
                    self.positions[name] = {}
                if "progress" in rule:
                    layout = self.layouts[name]
                    guard = self.progress[name] = Expr(rule["progress"], set(layout))
                    self.domains[name] = {k: OperandField(**layout[k]).domain(xlen=isa.get("xlen", layout[k]["width"]))
                                          for k in sorted(guard.names)}
            else:
                self.owner.update(dict.fromkeys(rule["issues"], name))
                for issue in rule["issues"]:
                    self.reads[issue] = sorted(_reads(self.modes[issue]))
                    for key in self.reads[issue]:
                        self.writes[key.partition(".")[0]].add(key)
                self.current.update({k: (v, None) for k, v in rule["initial"].items()})

    def resolve(self, word: int, *, registers: Mapping[str, int] | None = None,
                scalar: Mapping[int, int] | None = None) -> tuple[str, Fields, str | None, Fields]:
        """Decode payloads. Resolve native register reads from the supplied pre-issue values."""
        command, fields = decode(self.modes.values(), word)
        mode = self.modes[command]
        if mode.get("payloads"):
            payload = dict(registers or {})
            for reg in mode.get("register_operands", ()):
                if reg["access"] != "read":
                    continue
                key = reg["field"]
                disabled = reg.get("enable") and not fields[reg["enable"]["field"]]
                if disabled or (reg.get("hardwired_zero") and not fields[key]):
                    payload[key] = 0
            form, operands = decode_payload(mode, payload)
            fields = {k: v for values in operands.values() for k, v in values.items()}
            return command, fields, form, payload
        if command in self.writes:
            for reg in mode.get("register_operands", ()):
                key = reg["field"]
                if f"{command}.{key}" not in self.writes[command]:
                    continue
                index = fields[key]
                if index == 0 and reg.get("hardwired_zero"):
                    fields[key] = 0
                elif scalar is None or type(scalar.get(index)) is not int:
                    raise ValueError(f"{command}: missing register value for {key}")
                else:
                    fields[key] = scalar[index]
        return command, fields, None, {}

    def issue_word(self, step: int, word: int, *, registers: Mapping[str, int] | None = None,
                   scalar: Mapping[int, int] | None = None) -> Record | None:
        command, fields, form, _ = self.resolve(word, registers=registers, scalar=scalar)
        return self.issue(step, command, fields, form=form)

    def check_progress(self, command: str, fields: Mapping[str, int]) -> None:
        """Check the launch without selecting, resetting or advancing a slot."""
        if command in self.progress:
            for key, domain in self.domains[command].items():
                if type(fields.get(key)) is not int or fields[key] not in domain:
                    raise ValueError(f"{command}: missing or invalid progress input {key}")
            guard = self.progress[command]
            ready = guard(fields)
            if ready == 0:
                raise NoProgress(f"{command}: launch cannot start ({guard.text})")
            if ready != 1:
                raise ValueError(f"{command}: indeterminate launch progress ({guard.text})")

    def issue(self, step: int, command: str, fields: Mapping[str, int], *, form: str | None = None) -> Record | None:
        """Fields are resolved command operands, including the values read from scalar registers."""
        if command not in self.modes:
            raise ValueError(f"unknown instruction {command}")
        if command in self.writes:
            if any(type(fields.get(key.partition(".")[2])) is not int for key in self.writes[command]):
                raise ValueError(f"{command}: incomplete setting")
            updates = {key: (fields[key.partition(".")[2]], step) for key in self.writes[command]}
            self.live.observe(command, form, fields)
            self.current.update(updates)
            return {"action": "configure", "fields": sorted(updates)}
        owner = self.owner.get(command, command)
        rule = self.rules.get(owner)
        if rule is None:
            self.live.observe(command, form, fields)
            return None
        if rule["kind"] == "machine":
            self.live.observe(command, form, fields)
            return self.machines[owner].issue(command, fields)
        if rule["kind"] == "wait":
            channel = fields.get(rule["channel"])
            layout = self.layouts[command][rule["channel"]]
            if type(channel) is not int or not 0 <= channel < 1 << layout["width"]:
                raise ValueError(f"{command}: invalid channel")
            port = owner, channel
            self.live.observe(command, form, fields)
            if command in self.rings:
                self.rings[command].observe(command, fields)
            if command == owner:
                return {"action": "complete", "channel": channel, "issues": self.pending.pop(port, [])}
            self.pending[port].append(step)
            return {"action": "issue", "channel": channel, **_snapshot(self.current, self.reads[command])}
        self.check_progress(command, fields)
        slot = self.cursor[owner]
        if owner != command and fields.keys() != self.layouts[command].keys():
            raise ValueError(f"{command}: incomplete configuration payload")
        for key, value in fields.items():
            layout = self.layouts[command].get(key)
            if layout is None or not OperandField(**layout).accepts(value, xlen=layout["width"]):
                raise ValueError(f"{command}: invalid configuration field {key}")
        if (owner, slot) not in self.banks:
            self.banks[owner, slot] = {k: (v, None) for k, v in rule["resets"].items()}
        bank = self.banks[owner, slot]
        if owner != command:
            self.live.observe(command, form, fields)
            bank[command] = (1, step)
            bank.update({f"{command}.{k}": (value, step) for k, value in fields.items()})
            return {"action": "configure", "slot": slot}
        snapshot = _snapshot(bank, [*rule["configured_by"], *bank])
        if command in self.requirements and self.requirements[command]({**snapshot["values"], **fields}) != 1:
            raise InvalidSettings(f"{command}: slot {slot} does not establish {self.requirements[command].text}")
        self.live.observe(command, form, fields)
        if command in self.partition:
            snapshot["rotation"] = self.partition[command].sample(
                self.positions[command], {**snapshot["values"], **fields},
            )
        bank.update({k: (v, None) for k, v in rule["resets"].items()})
        self.cursor[owner] = (slot + 1) % rule["slots"]
        return {"action": "launch", "slot": slot, "arguments": dict(fields), **snapshot}


def _snapshot(state: State, keys: list[str]) -> Record:
    return {"values": {k: state[k][0] for k in keys if k in state},
            "writers": {k: state[k][1] for k in keys if k in state},
            "unset": [k for k in keys if k not in state]}
