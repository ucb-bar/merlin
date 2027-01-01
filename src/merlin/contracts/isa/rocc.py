"""How a RoCC accelerator declares its commands: the instruction word, the fields in rs1 and rs2, and the catalog."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypedDict, Unpack, overload

from ..formulas import Formula, all_of, any_of
from ..views import Record
from .effect_expression import Expr
from .encoding import Padding, encode_payload, validate_modes
from .fields import OperandField, bits, packed
from .issue_rules import IssueRules
from .operands import behavior, selector_cases

if TYPE_CHECKING:
    from ..programming import Step
    from .operands import Setting
    from .rocc_binding import Fields
    from .rotations import Rotation
    from .sequence import Registers

__all__ = [
    "XLEN", "BehaviorOptions", "Body", "Command", "CommandOptions", "ConfiguredEncoding",
    "Decorator", "Encoding", "Form", "HostRegister", "Instruction", "InstructionCatalog",
    "InstructionFamily", "InstructionForm", "Layout", "Limits", "OperandField", "RoCCCommand",
    "Sequencer", "SourceRegisters", "TileRegisters", "bits", "command", "family", "fields_only",
    "flags", "halfwords", "limit", "packed", "prefixed", "sequencer", "whole", "word", "words",
]

Layout = tuple[OperandField, ...]
Body = Callable[..., None]
Decorator = Callable[[Body], None]

XLEN = 64  # bits in a source register


def prefixed(prefix: str, layout: tuple[OperandField, ...]) -> tuple[OperandField, ...]:
    return tuple(field.renamed(f"{prefix}_{field.name}") for field in layout)


class Limits(TypedDict, total=False):
    minimum: int
    maximum: int
    step: int


def limit(layout: tuple[OperandField, ...], *names: str, **bound: Unpack[Limits]) -> tuple[OperandField, ...]:
    """The layout with a minimum, a maximum or a step on the named fields."""
    if missing := set(names) - {field.name for field in layout}:
        raise ValueError(f"no field named {sorted(missing)}")
    return tuple(replace(field, **bound) if field.name in names else field for field in layout)


def whole(name: str, *, step: int = 1) -> tuple[OperandField]:
    """Defer the width until the word binds this layout to an XLEN."""
    return (OperandField(name, 0, None, step=step),)


@dataclass(frozen=True)
class SourceRegisters:
    """The fields a command reads from rs1 and rs2. A register left as None is not read.

    A command with several forms tells them apart by a `selector` field of rs1.
    """
    rs1: Layout | None = None
    rs2: Layout | None = None
    selector: tuple[str, int] | None = None
    all_ones: int | None = None
    aliases: tuple[tuple[str, str], ...] = ()

    @property
    def fields(self) -> Layout:
        """Fields in register order, including an explicitly empty payload."""
        return (self.rs1 or ()) + (self.rs2 or ())

    def register(self, field: str) -> str:
        """The word containing this field. Resolve aliases and reject ambiguous names first."""
        return "rs1" if self[field] in (self.rs1 or ()) else "rs2"

    def _exported(self, names: Mapping[str, str]) -> SourceRegisters:
        """Keep the published field names while using common port names in the spec."""
        fields = {f.name for f in self.fields}
        if self.aliases or self.selector or names.keys() - fields:
            raise ValueError("expected field names of a fixed register pair")
        if (not all(v.isidentifier() for v in names.values()) or set(names.values()) & fields
                or len(set(names.values())) != len(names)):
            raise ValueError("expected distinct exported field names")

        def rename(layout: Layout | None) -> Layout | None:
            if layout is None:
                return None
            return tuple(f.renamed(names[f.name]) if f.name in names else f for f in layout)

        return replace(self, rs1=rename(self.rs1), rs2=rename(self.rs2), aliases=tuple(names.items()))

    def __getitem__(self, name: str) -> OperandField:
        """Select an unambiguous field for reuse in controller equations."""
        name = dict(self.aliases).get(name, name)
        matches = [f for f in self.fields if f.name == name]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one source field {name}")
        return matches[0]

    @classmethod
    def selected(cls, field: OperandField, value: int, *, rs1: Layout, rs2: Layout | None) -> SourceRegisters:
        return cls((field, *rs1), rs2, (field.name, value))

    def extend(self, *, rs1: Layout = (), rs2: Layout = ()) -> SourceRegisters:
        """Fill unused bits without changing the base form or its selector."""
        def merge(base: Layout | None, extra: Layout) -> Layout | None:
            if not extra:
                return base
            fields = sorted((base or ()) + extra, key=lambda field: field.offset)
            if len({field.name for field in fields}) != len(fields):
                raise ValueError("duplicate source field")
            for left, right in pairwise(fields):
                if left.width is None or left.offset + left.width > right.offset:
                    raise ValueError(f"overlapping fields {left.name} and {right.name}")
            return tuple(fields)

        return replace(self, rs1=merge(self.rs1, rs1), rs2=merge(self.rs2, rs2))

    def records(self, xlen: int = XLEN) -> list[Record]:
        return [
            {"register": name, "fields": [field.record(xlen=xlen) for field in layout], "width": xlen}
            for name, layout in (("rs1", self.rs1), ("rs2", self.rs2)) if layout is not None
        ]

    def selector_record(self) -> Record | None:
        return None if self.selector is None else {"register": "rs1", "field": self.selector[0],
                                                   "value": self.selector[1]}


@dataclass(frozen=True, kw_only=True)
class TileRegisters:
    """Register pairs for a preloaded matrix product with host transfers.

    A transfer carries a host pointer and a local rectangle. The array
    accepts two local descriptors, each sized for a single mesh tile.
    """
    host: Layout
    move: Layout
    mesh: Layout
    absent: int | None = None

    @property
    def move_in(self) -> SourceRegisters:
        return SourceRegisters(self.host, prefixed("destination", self.move))

    @property
    def move_out(self) -> SourceRegisters:
        return SourceRegisters(self.host, prefixed("source", self.move))

    @property
    def compute(self) -> SourceRegisters:
        return SourceRegisters(prefixed("a", self.mesh), prefixed("b", self.mesh), all_ones=self.absent)

    @property
    def preload(self) -> SourceRegisters:
        return SourceRegisters(
            prefixed("preload", self.mesh), prefixed("destination", self.mesh), all_ones=self.absent,
        )


@dataclass(frozen=True)
class HostRegister:
    """A host register named by the word, read or written when its enable bit is set."""
    field: OperandField
    access: str
    enable: OperandField

    def record(self) -> Record:
        return {"field": self.field.name, "register_file": "host_gpr", "offset": self.field.offset,
                "width": self.field.width, "access": self.access, "span": 1, "hardwired_zero": True,
                "wait_for_readers": True, "enable": {"field": self.enable.name, "offset": self.enable.offset}}


@dataclass(frozen=True)
class InstructionForm:
    """A RoCC word: the opcode, the funct selector, and the host registers it names."""
    opcode: int
    selector: OperandField
    registers: tuple[HostRegister, ...]
    xlen: int = XLEN

    def operands(self) -> list[OperandField]:
        fields = [field for register in self.registers for field in (register.field, register.enable)]
        return sorted(fields, key=lambda field: field.offset)

    def word(self, funct: int) -> tuple[int, int]:
        """Mask and match for one funct value."""
        field = self.selector
        if not 0 <= funct < 1 << field.bit_width:
            raise ValueError(f"funct {funct} does not fit its field")
        return ((1 << field.bit_width) - 1) << field.offset | 0x7F, funct << field.offset | self.opcode


def word(opcode: int, *, xlen: int = XLEN) -> InstructionForm:
    """The RISC-V custom word: funct, and rs1, rs2 and rd with the bits that enable them."""
    if type(opcode) is not int or not 0 <= opcode < 128:
        raise ValueError("a RoCC opcode must fit seven bits")
    if xlen not in (32, 64) or type(xlen) is not int:
        raise ValueError("RoCC source registers must be 32 or 64 bits")
    return InstructionForm(opcode, bits("funct", 31, 25), (
        HostRegister(bits("rd", 11, 7), "write", bits("xd", 14)),
        HostRegister(bits("rs1", 19, 15), "read", bits("xs1", 13)),
        HostRegister(bits("rs2", 24, 20), "read", bits("xs2", 12)),
    ), xlen=xlen)


def flags(*names: str) -> tuple[OperandField, ...]:
    return packed(*names, width=1)


def halfwords(*names: str) -> tuple[OperandField, ...]:
    return packed(*names, width=16)


def words(*names: str) -> tuple[OperandField, ...]:
    return packed(*names, width=32)


@dataclass(frozen=True)
class Form:
    """One interpretation of the source registers."""
    name: str
    effect: str
    registers: SourceRegisters
    behavior: Record
    availability: str | None = None
    requirement: str | None = None

    def record(self, xlen: int = XLEN) -> Record:
        row = {"name": self.name, "effect": self.effect, "registers": self.registers.records(xlen),
               "selector": self.registers.selector_record(), "requirement": self.requirement, **self.behavior}
        if self.availability:
            row["availability"] = self.availability
        if any("block" in case for case in row.get("cases", ())):
            from .blocks import bind_steps

            row["cases"] = [bind_steps(case, self.registers) for case in row["cases"]]
        return row


@dataclass(frozen=True)
class Instruction:
    name: str
    form: InstructionForm
    funct: int
    payloads: list[Form]
    hw_ctrl: bool = False

    def selected_cases(self, selector: str) -> dict[int, Record]:
        """Index a single-form operation table by its positive selector tests."""
        form, = self.payloads
        variants = form.behavior.get("cases")
        if not variants or form.availability in ("disabled", "reserved"):
            raise ValueError(f"{self.name} has no available equations")
        return selector_cases(variants, selector)

    def reads(self, address: str, *, selector: str) -> Formula:
        """Which selectors use this field as a source address?"""
        field = Formula.symbol(selector)
        tests = [field == code for code, case in self.selected_cases(selector).items()
                 if any(isinstance(r, dict) and r["at"] == ["this", address] for r in case["reads"])]
        if not tests:
            raise ValueError(f"{self.name} has no read at {address}")
        return tests[0] if len(tests) == 1 else any_of(*tests)

    def fields(self, name: str, effect: str, registers: SourceRegisters, **options: str | None) -> None:
        """Add a form whose fields are all that is described."""
        self.payloads.append(Form(name, effect, registers, {}, **options))

    def __call__(self, registers: SourceRegisters, *, name: str | None = None, requirement: str | None = None,
                 bank: str | None = None, setting: Setting | None = None, then: tuple[str, ...] = ()) -> Decorator:
        """Add a form. The function below it says what it does, and names it too."""
        def add(function: Body) -> None:
            if not function.__doc__:
                raise ValueError(f"{self.name}: describe the instruction effect")
            effects = behavior(function, bank=bank, setting=setting, then=then)
            self.payloads.append(Form(name or function.__name__, function.__doc__, registers, effects,
                                      requirement=requirement))
        return add

    def record(self, priority: int) -> Record:
        mask, match = self.form.word(self.funct)
        row = {
            "id": self.name, "priority": priority, "encoding": "word", "width": 32, "mask": mask, "match": match,
            "operands": [field.record() for field in self.form.operands()], "operand_domains": [],
            "register_operands": [register.record() for register in self.form.registers],
            "payloads": [payload.record(self.form.xlen) for payload in self.payloads],
        }
        if self.hw_ctrl:
            row["hw_ctrl"] = True
        return row


class Command:
    """A named function code and its two register layouts, declared on an encoding class.

    The attribute name supplies the mnemonic. Omit the registers for a command
    with several selected forms. Pass SourceRegisters() for an empty payload.
    Specify rtl only when the physical decoder spells this instruction differently.
    """

    def __init__(self, funct: int, registers: SourceRegisters | None = None, *, rs1: Layout | None = None,
                 rs2: Layout | None = None, description: str | None = None, reserved: str | None = None,
                 rtl: str | None = None, port: str | None = None, exported: Mapping[str, str] | None = None) -> None:
        if type(funct) is not int or funct < 0:
            raise ValueError("expected a nonnegative function code")
        if rs1 is not None or rs2 is not None:
            if registers is not None:
                raise ValueError("supply either a layout or named source registers")
            registers = SourceRegisters(rs1, rs2)
        if rtl is not None and not rtl.isidentifier():
            raise ValueError("expected an RTL command identifier")
        if exported:
            if registers is None or port is None:
                raise ValueError("only a setup port can relabel exported fields")
            registers = registers._exported(exported)
        self.rtl = rtl
        self.port = port
        self.description = description
        self.reserved = reserved
        self.funct = funct
        self.registers = registers
        self.name: str | None = None

    @classmethod
    def pair(cls, funct: int, first: str, second: str, *, step: int = 1, port: str | None = None,
             exported: tuple[str, str] | None = None) -> Command:
        """A settings command that assigns two full-width registers."""
        left, right = exported or (first, second)
        names = {first: left, second: right} if exported else None
        return cls(funct, rs1=whole(first, step=step), rs2=whole(second, step=step), port=port,
                   description=f"Set {left} and {right}.", exported=names)

    def __set_name__(self, owner: type, name: str) -> None:
        if self.name is not None or not name.isupper():
            raise ValueError("each command needs one uppercase mnemonic")
        self.name = name


class Encoding(Protocol):
    rocc: InstructionForm


class ConfiguredEncoding:
    """Instance fields have the same mnemonic rules as class-level command descriptors."""
    rocc: InstructionForm

    def __setattr__(self, name: str, value: object) -> None:
        if name in vars(self) and isinstance(vars(self)[name], Command):
            raise ValueError(f"duplicate command {name}")
        if isinstance(value, Command):
            value.__set_name__(type(self), name)
        super().__setattr__(name, value)


@dataclass(frozen=True)
class Sequencer:
    """One hardware-owned family. Only active settings participate in slot rotation."""

    launch: Command
    slots: int
    clear: tuple[Command | tuple[Command, tuple[str, ...]], ...] = ()
    progress: Formula | None = None
    rotation: Rotation | None = None

    def bind(self, group: InstructionFamily) -> Record:
        from .transitions import launch

        if type(self.slots) is not int or self.slots < 1:
            raise ValueError("expected a positive slot count")
        active = {op.name: op for op in group.members
                  if any(form.availability not in ("reserved", "disabled") for form in op.payloads)}
        name = self.launch.name
        if not name or name not in active or group.commands.get(name) is not self.launch:
            raise ValueError("sequencer needs an active launch in its own family")
        trigger = active.pop(name)
        if set(group.ports.values()) - active.keys():
            raise ValueError("sequencer ports must name active setup commands")
        resets: dict[str, int] = {}
        for entry in self.clear:
            cmd, selected = entry if isinstance(entry, tuple) else (entry, None)
            key = cmd.name
            if not key or key not in active or key in resets or group.commands.get(key) is not cmd:
                raise ValueError(f"{key}: expected a distinct live configuration command")
            payload, = active[key].payloads
            fields = [f.name for f in payload.registers.fields]
            chosen = fields if selected is None else selected
            if len(set(chosen)) != len(chosen) or not set(chosen) <= set(fields):
                raise ValueError(f"{key}: invalid reset fields")
            resets[key] = 0
            resets.update({f"{key}.{field}": 0 for field in chosen})
        rule: Record = launch(list(active), slots=self.slots, resets=resets, progress=self.progress,
                              rotation=self.rotation)
        if group.live_settings:
            rule["hold_until_fence"] = group.live_settings
        if group.launch_guard is not None:
            # Issue snapshots use mnemonics. Expanded equations use the RTL signal names.
            names = {key: group.commands[key].rtl or key if key in group.commands else key for key in active}
            aliases = {physical: key for key, physical in names.items()}
            if len(aliases) != len(active):
                raise ValueError("ambiguous sequencer settings")
            scope = set(aliases) | {
                f"{names[key]}.{item.name}"
                for key, op in active.items() for form in op.payloads
                for item in form.registers.fields
            }
            inputs = {item.name for form in trigger.payloads for item in form.registers.fields}
            if inputs & scope:
                raise ValueError("launch field shadows a setting")
            guard = Expr(str(group.launch_guard), scope | inputs)
            for node in ast.walk(guard.tree):
                if isinstance(node, ast.Name) and node.id in aliases:
                    node.id = aliases[node.id]
            rule["requires"] = ast.unparse(guard.tree)
        return rule


class BehaviorOptions(TypedDict, total=False):
    name: str
    bank: str
    setting: Setting
    then: tuple[str | Command, ...]
    requirement: str | None


class CommandOptions(BehaviorOptions, total=False):
    port: str
    funct: int
    operands: SourceRegisters
    hw_ctrl: bool
    availability: str


def _bind_port(ports: dict[str, str], role: str, name: str) -> None:
    if not role.isidentifier() or role.startswith("_") or not name.isidentifier():
        raise ValueError("expected named setup ports and commands")
    if role in ports or name in ports.values():
        raise ValueError(f"duplicate sequencer port or command {role}={name}")
    ports[role] = name


class InstructionFamily:
    """Commands sharing one word layout. Calling the family declares the next one."""

    def __init__(self, form: InstructionForm, *, catalog: list[Instruction], hw_ctrl: bool = False,
                 sequenced: bool = False) -> None:
        self.form, self.catalog, self.hw_ctrl = form, catalog, hw_ctrl
        self.members: list[Instruction] = []
        self.commands: dict[str, Command] = {}
        self._ports: dict[str, str] = {}
        self.launch_guard: Formula | None = None
        self.live_settings: Record = {}
        self.sequenced = sequenced

    def hold_until_fence(self, writer: Step, *fields: str) -> None:
        """A launch still reads these fields after issue. Without fields, defer the writer itself."""
        op = writer.instruction
        if not self.sequenced or not any(op is item for item in self.catalog):
            raise ValueError("expected a setting in this sequencer's catalog")
        key = f"{op.name}.{writer.form}"
        if key in self.live_settings:
            raise ValueError(f"{key}: duplicate live setting")
        self.live_settings[key] = {"when": dict(writer.controls), "fields": list(fields)}

    @property
    def ports(self) -> Mapping[str, str]:
        return MappingProxyType(self._ports)

    def latch(self, **ports: Command) -> dict[str, Instruction]:
        """Bind a group of setup commands in decode order and expose them to the engine."""
        for role, command in ports.items():
            self.setting(command, port=role)
        return self.settings(*ports)

    def settings(self, *ports: str) -> dict[str, Instruction]:
        """Select named setup operations exposed to an engine."""
        if len(ports) != len(set(ports)) or set(ports) - self.ports.keys():
            raise ValueError("expected distinct declared setup ports")
        members = {op.name: op for op in self.members}
        return {key: members[self.ports[key]] for key in ports}

    def _port(self, role: str, name: str) -> None:
        if not self.hw_ctrl:
            raise ValueError("expected a named sequencer port")
        _bind_port(self._ports, role, name)

    def setting(self, command: Command, effect: str | None = None, *, port: str | None = None,
                requirement: str | None = None) -> Fields:
        """Latch the whole payload and return the fields sampled at launch."""
        from .rocc_binding import Fields

        if not isinstance(command, Command) or command.registers is None:
            raise ValueError("a setting needs one command with a register layout")

        def latch() -> None:
            pass

        if command.name is None:
            raise ValueError("a setting requires a named command")
        if port is not None:
            self._port(port, command.name)
            effect = effect or f"Latch the payload on the {port} port."
        if not effect:
            raise ValueError("a setting needs an effect or a named port")
        latch.__doc__ = effect
        self(command, latch, requirement=requirement)
        return Fields(command, scope=command.rtl or command.name)

    def configured(self, command: Command) -> Formula:
        """Did this slot receive the setting since its last reset?"""
        if not self.hw_ctrl or not command.name or self.commands.get(command.name) is not command:
            raise ValueError("expected a setting of this sequencer")
        return Formula.symbol(command.rtl or command.name)

    def require(self, condition: Formula) -> None:
        """Check launch operands against the sampled settings, independent of setup order."""
        if not self.sequenced or not isinstance(condition, Formula):
            raise ValueError("expected a symbolic sequencer condition")
        self.launch_guard = condition if self.launch_guard is None else all_of(self.launch_guard, condition)

    def variants(self, *variants: tuple[Command, Setting]) -> Callable[[Callable[..., None]], None]:
        """Bind a shared behavior to (command, setting) pairs in decode order."""
        if not variants:
            raise ValueError("expected at least one command variant")

        for command, setting in variants:
            if not isinstance(command, Command) or command.registers is None or setting is None:
                raise ValueError("each variant needs a fixed layout and a setting")
            if command.registers != variants[0][0].registers:
                raise ValueError("command variants must share a register layout")

        def register(function: Body) -> None:
            for command, setting in variants:
                self(command, function, name=function.__name__, setting=setting)

        return register

    def forms(self, command: Command) -> Instruction:
        if command.registers is not None:
            raise ValueError("multiple forms require a command without a fixed payload")
        result = self(command)
        if not isinstance(result, Instruction):
            raise TypeError("expected a multi-form instruction")
        return result

    def instruction(self, encoding: object, **options: Unpack[BehaviorOptions]) -> Decorator:
        """Bind a stateful body by its mnemonic, with a lowercase form unless specified."""
        def register(function: Body) -> None:
            mnemonic = function.__name__
            command = getattr(encoding, mnemonic, None)
            if not isinstance(command, Command) or command.name != mnemonic:
                raise ValueError(f"no command named {mnemonic} in this encoding")
            self(command, function, **options)

        return register

    def behavior(self, command: Command, **options: Unpack[BehaviorOptions]) -> Decorator:
        if command.registers is None:
            raise ValueError("a single behavior needs a register layout")
        result = self(command, None, **options)
        if isinstance(result, Instruction):
            raise TypeError("expected a command decorator")
        return result

    @overload
    def __call__(self, mnemonic: Command, effect: None = None, **options: Unpack[CommandOptions]
                 ) -> Callable[[Callable[..., None]], None] | Instruction: ...

    @overload
    def __call__(self, mnemonic: str | Command, effect: str, **options: Unpack[CommandOptions]) -> Instruction: ...

    @overload
    def __call__(self, mnemonic: Command, effect: Body, **options: Unpack[BehaviorOptions]) -> None: ...

    def __call__(self, mnemonic: str | Command, effect: str | Body | None = None,
                 **options: Unpack[CommandOptions]) -> Instruction | Decorator | None:
        """Bind a shared body, describe fields only, or return a decorator for a new body.

        A command without a fixed layout collects the forms selected by its payload.
        """
        body = None
        if callable(effect):
            if not isinstance(mnemonic, Command) or not mnemonic.name or mnemonic.registers is None:
                raise ValueError("a shared behavior needs a named command with a fixed layout")
            options.setdefault("name", mnemonic.name.lower())
            body, effect = effect, None
        funct = options.get("funct")
        operands = options.get("operands")
        hw_ctrl = options.get("hw_ctrl")
        if isinstance(mnemonic, Command):
            if funct is not None or operands is not None or not mnemonic.name:
                raise ValueError("use the named command without overriding its encoding")
            if mnemonic.reserved:
                if not effect:
                    raise ValueError(f"{mnemonic.name}: a reserved command cannot define behavior")
                options["availability"] = "reserved"
                options["requirement"] = mnemonic.reserved
            self.commands[mnemonic.name] = mnemonic
            funct, operands = mnemonic.funct, mnemonic.registers
            mnemonic = mnemonic.name
        if type(funct) is not int:
            raise ValueError(f"{mnemonic}: missing function code")
        if effect is not None and (not effect or operands is None):
            raise ValueError(f"{mnemonic}: missing source register layout")
        if self.hw_ctrl and hw_ctrl is False:
            raise ValueError("a command cannot opt out of its hardware-controlled family")
        controlled = self.hw_ctrl if hw_ctrl is None else hw_ctrl
        if type(controlled) is not bool:
            raise ValueError("hw_ctrl must be a boolean")
        if "port" in options:
            if not effect or options.get("availability") in ("reserved", "disabled"):
                raise ValueError("a port needs an active setup command")
            self._port(options["port"], mnemonic)
        instruction = Instruction(mnemonic, self.form, funct, [], controlled)
        self.catalog.append(instruction)
        self.members.append(instruction)
        if effect and operands is not None:
            if options.keys() & {"setting", "then", "name", "bank"}:
                raise ValueError(f"{mnemonic}: behavior options require an instruction body")
            instruction.fields(mnemonic.lower(), effect, operands, availability=options.get("availability"),
                               requirement=options.get("requirement"))
        elif operands:
            if "availability" in options:
                raise ValueError(f"{mnemonic}: availability belongs on a field declaration")
            successors = []
            for entry in options.get("then", ()):
                key = entry.name if isinstance(entry, Command) else entry
                if not key:
                    raise ValueError(f"{mnemonic}: unnamed successor")
                successors.append(key)
            register = instruction(operands, name=options.get("name"), requirement=options.get("requirement"),
                                   bank=options.get("bank"), setting=options.get("setting"), then=tuple(successors))
            return register(body) if body is not None else register
        return instruction


@dataclass(frozen=True)
class _Family:
    layout: type
    declare: Callable[..., None]
    forms: Command | None
    hw_ctrl: bool
    sequencer: Sequencer | None = None


def family(layout: type, *, forms: Command | None = None,
           hw_ctrl: bool = False) -> Callable[[Callable[..., None]], _Family]:
    """Register a family in class definition order, separately for each catalog instance.

    A family declares whole commands, or selected forms of one command.
    """
    if not isinstance(layout, type):
        raise TypeError("expected a class declaring register layouts")
    if forms is not None and (not isinstance(forms, Command) or forms.registers is not None):
        raise ValueError("forms requires a command with no fixed register layout")
    if type(hw_ctrl) is not bool:
        raise ValueError("hw_ctrl must be a boolean")
    return lambda declare: _Family(layout, declare, forms, hw_ctrl)


def _ports(layout: object, explicit: dict[str, Command]) -> dict[str, Command]:
    """A register bank can name each port beside its bit layout or when binding the controller."""
    ports = dict(explicit)
    for entry in vars(layout).values():
        if isinstance(entry, Command) and entry.port is not None:
            if entry.port in ports or entry in ports.values():
                raise ValueError(f"duplicate setup port or command {entry.port}")
            ports[entry.port] = entry
    return ports


def fields_only(layout: type, *, hw_ctrl: bool = False, **ports: Command) -> _Family:
    """Register commands with known encodings but no modeled behavior."""
    def declare(command: InstructionFamily, group: type) -> None:
        roles = {entry: role for role, entry in ports.items()}
        if len(roles) != len(ports):
            raise ValueError("duplicate setup command")
        for entry in vars(group).values():
            if not isinstance(entry, Command):
                continue
            if not entry.description:
                raise ValueError(f"{entry.name}: missing command description")
            if entry in roles:
                command(entry, entry.description, port=roles.pop(entry))
            else:
                command(entry, entry.description)
        if roles:
            raise ValueError(f"setup ports outside the declared family: {sorted(roles.values())}")

    return family(layout, hw_ctrl=hw_ctrl)(declare)


def sequencer(layout: type, *, launch: Command, slots: int, progress: Formula | None = None,
              rotation: Rotation | None = None,
              clear: tuple[Command | tuple[Command, tuple[str, ...]], ...] = (),
              **ports: Command) -> _Family:
    """Declare a controller whose commands all have descriptions in the encoding."""
    spec = Sequencer(launch, slots, clear, progress, rotation)
    return replace(fields_only(layout, hw_ctrl=True, **_ports(layout, ports)), sequencer=spec)


class InstructionCatalog:
    """Instructions in first-match decode order."""

    encoding: Encoding | None = None

    def __init__(self, *, encoding: Encoding | None = None) -> None:
        self.issue = IssueRules()
        self.instructions: list[Instruction] = []
        self.sequencers: list[tuple[Sequencer, InstructionFamily]] = []
        if encoding is not None:
            self.encoding = encoding
        for group in vars(type(self)).values():
            if isinstance(group, _Family):
                if self.encoding is None:
                    raise ValueError("a decorated family needs a catalog encoding")
                commands = InstructionFamily(self.encoding.rocc, catalog=self.instructions, hw_ctrl=group.hw_ctrl,
                                             sequenced=group.sequencer is not None)
                if group.sequencer is not None:
                    self.sequencers.append((group.sequencer, commands))
                register = commands.forms(group.forms) if group.forms is not None else commands
                group.declare(register, group.layout)
        self.issue_rules()

    def issue_rules(self) -> None:
        """Bind cross-family effects after registering the declarative instruction families."""

    def family(self, form: InstructionForm, *, hw_ctrl: bool = False) -> InstructionFamily:
        """A controller family includes its setup commands as well as its launches."""
        return InstructionFamily(form, catalog=self.instructions, hw_ctrl=hw_ctrl)

    def sequencer(self, layout: object | None = None, *, launch: Command, slots: int, progress: Formula | None = None,
                  rotation: Rotation | None = None,
                  clear: tuple[Command | tuple[Command, tuple[str, ...]], ...] = (),
                  **ports: Command) -> InstructionFamily:
        """Configured encodings use the same declaration, allowing interleaved decode order."""
        if self.encoding is None:
            raise ValueError("a sequencer needs a catalog encoding")
        if layout is not None:
            ports = _ports(layout, ports)
        commands = InstructionFamily(self.encoding.rocc, catalog=self.instructions, hw_ctrl=True, sequenced=True)
        self.sequencers.append((Sequencer(launch, slots, clear, progress, rotation), commands))
        if ports:
            if not launch.description:
                raise ValueError("a sequencer with setup ports needs a launch description")
            commands(launch, launch.description)
            for role, command in ports.items():
                commands.setting(command, command.description, port=role)
        return commands

    @property
    def controllers(self) -> dict[str, Record]:
        rules = dict(self.issue.controllers)
        for spec, group in self.sequencers:
            rule = spec.bind(group)
            name = spec.launch.name
            if name is None or name in rules:
                raise ValueError("expected distinct controller launches")
            rules[name] = rule
        return rules

    def __getitem__(self, name: str) -> Instruction:
        """The instruction a mapping binds."""
        return {instruction.name: instruction for instruction in self.instructions}[name]

    def registers(self, launch: str) -> Registers:
        """The named settings sampled by this sequencer, independent of decode order."""
        from .sequence import Registers

        return Registers(self, launch)

    def launch_inputs(self, launch: str, *, state: dict[str, str], **settings: str) -> tuple[tuple[str, Step], ...]:
        """Bind input roles to persistent state and sequencer settings. No software issue times."""
        from ..programming import Step

        rule = self.controllers.get(launch)
        if not rule or rule["kind"] != "launch":
            raise ValueError(f"{launch} is not a sequencer launch")
        members = set(rule["configured_by"])
        if invalid := set(settings.values()) - members:
            raise ValueError(f"{launch} has no settings {sorted(invalid)}")
        if (state.keys() & settings.keys() or "compute" in state or "compute" in settings
                or (members | {launch}).intersection(state.values())):
            raise ValueError("expected separate state, setting and compute roles")
        for name in state.values():
            op = self[name]
            if op.hw_ctrl or not any(f.availability not in ("disabled", "reserved") for f in op.payloads):
                raise ValueError(f"{name} is not an available external state input")
        ports = {**state, **settings, "compute": launch}
        return tuple((role, Step(self[command])) for role, command in ports.items())

    def step(self, name: str, form: str | None = None, **controls: int | str) -> Step:
        """Bind a programming step. A command with several forms needs an explicit selection."""
        from ..programming import Step

        op = self[name]
        if form is None and len(op.payloads) == 1:
            form = op.payloads[0].name
        if not any(payload.name == form for payload in op.payloads):
            raise ValueError(f"{name}: select one of {[p.name for p in op.payloads]}")
        return Step(op, form, **controls)

    @property
    def aliases(self) -> dict[str, str]:
        """Map physical decoder names to ISA names, with one owner for each spelling."""
        if self.encoding is None:
            return {}
        commands = self._commands()
        names = {op.name for op in commands}
        aliases: dict[str, str] = {}
        for op in commands:
            if op.rtl is None or op.rtl == op.name:
                continue
            if op.name is None or op.rtl in aliases or op.rtl in names:
                raise ValueError(f"ambiguous RTL command {op.rtl}")
            aliases[op.rtl] = op.name
        return aliases

    def _commands(self) -> list[Command]:
        def commands(group: type | Encoding) -> Iterator[Command]:
            for item in vars(group).values():
                if isinstance(item, Command):
                    yield item
                elif isinstance(item, ConfiguredEncoding):
                    yield from (c for c in vars(item).values() if isinstance(c, Command))
                elif isinstance(item, type) and item.__qualname__.startswith(getattr(group, "__qualname__", "") + "."):
                    yield from commands(item)

        if self.encoding is None:
            raise ValueError("expected a catalog encoding")
        if isinstance(self.encoding, type):
            return list(commands(self.encoding))
        return [*commands(type(self.encoding)), *commands(self.encoding)]

    def _check_encoding(self) -> None:
        """Every named encoding must be declared once and have a reachable decoder."""
        if self.encoding is None:
            raise ValueError("expected a catalog encoding")
        declared = self._commands()
        _ = self.aliases
        expected = {command.name: command for command in declared if command.name is not None}
        if len(declared) != len(expected):
            raise ValueError("duplicate mnemonic in encoding")
        if missing := set(expected) - {op.name for op in self.instructions}:
            raise ValueError(f"unbound commands in encoding: {sorted(missing)}")
        for command in declared:
            if command.port is not None and not any(
                family.ports.get(command.port) == command.name for _, family in self.sequencers
            ):
                raise ValueError(f"{command.name}: unbound setup port {command.port}")
        words = set()
        for op in self.instructions:
            layout = expected.get(op.name)
            if layout is None or layout.funct != op.funct or op.form != self.encoding.rocc:
                raise ValueError(f"{op.name}: command disagrees with encoding")
            code = op.form.word(op.funct)
            if code in words:
                raise ValueError(f"{op.name}: duplicate function code {op.funct}")
            words.add(code)
            if layout.registers is not None:
                if [p.registers for p in op.payloads] != [layout.registers]:
                    raise ValueError(f"{op.name}: register layout disagrees with encoding")
                continue
            selectors = [p.registers.selector for p in op.payloads]
            if not selectors or None in selectors or len(set(selectors)) != len(selectors):
                raise ValueError(f"{op.name}: each form needs a distinct selector")
            if not all(p.registers.rs1 for p in op.payloads):
                raise ValueError(f"{op.name}: missing selector field")
            fields = {p.registers.rs1[0] for p in op.payloads if p.registers.rs1}
            if len(fields) != 1:
                raise ValueError(f"{op.name}: all forms must use the same selector field")

    padding: Padding | None = None

    def build(self) -> list[Record]:
        if self.encoding is not None:
            self._check_encoding()
        rows = [instruction.record(priority) for priority, instruction in enumerate(self.instructions)]
        self.issue.apply(rows)
        aliases = {
            (op.name, form.name, name): mask
            for op in self.instructions for form in op.payloads
            if (mask := form.registers.all_ones) is not None
            for name in ("rs1", "rs2")
        }
        if self.padding is not None:
            if aliases.keys() & self.padding.all_ones.keys():
                raise ValueError("duplicate register sentinel")
            replace(self.padding, all_ones=self.padding.all_ones | aliases).apply(rows)
        elif aliases:
            raise ValueError("register sentinels require a padding policy")
        validate_modes(rows)
        if self.sequencers or self.issue.controllers:
            from .policy import validate
            from .transitions import validate as validate_controllers

            validate(rows)
            validate_controllers({"instructions": rows, "controllers": self.controllers})
        return rows


@dataclass(frozen=True)
class RoCCCommand:
    instruction: Record
    rs1: int
    rs2: int

    @property
    def mnemonic(self) -> str:
        name: str = self.instruction["id"]
        return name


def command(catalog: Iterable[Record], mnemonic: str, *, form: str | None = None,
            rs1: dict[str, int] | None = None, rs2: dict[str, int] | None = None) -> RoCCCommand:
    """Pack fields with the architectural catalog. Unspecified control bits are zero."""
    instruction = next((row for row in catalog if row["id"] == mnemonic), None)
    if instruction is None:
        raise ValueError(f"unknown RoCC instruction {mnemonic!r}")
    forms = instruction["payloads"]
    if form is None and len(forms) != 1:
        raise ValueError(f"{mnemonic} requires a payload form")
    payload = next((row for row in forms if row["name"] == form), None) if form else forms[0]
    if payload is None:
        raise ValueError(f"{mnemonic}: unknown form {form!r}")
    if payload.get("availability") in ("disabled", "reserved", "unresolved"):
        raise ValueError(f"{mnemonic}: {payload.get('requirement') or payload['availability']}")
    supplied = {name: value for name, value in (("rs1", rs1), ("rs2", rs2)) if value is not None}
    operands = {}
    for register in payload["registers"]:
        name = register["register"]
        values = {field["name"]: 0 for field in register["fields"]}
        selector = payload.get("selector")
        if selector and selector["register"] == name:
            values.pop(selector["field"])
        operands[name] = values | supplied.pop(name, {})
    if supplied:
        raise ValueError(f"{mnemonic} does not consume {', '.join(supplied)}")
    values = encode_payload(instruction, payload["name"], operands)
    return RoCCCommand(instruction, values.get("rs1", 0), values.get("rs2", 0))
