"""How a RoCC accelerator declares its commands: the instruction word, the fields in rs1 and rs2, and the catalog."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import KW_ONLY, dataclass, field, replace
from functools import reduce
from itertools import pairwise
from math import lcm
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict, Unpack, cast

from ..formulas import Formula, all_of, any_of, implies, maximum
from ..views import Record
from .effect_expression import Expr
from .encoding import Padding, encode_payload, validate_modes
from .fields import BitLayout, OperandField, bits, packed
from .issue_rules import Disabled, Effect, IssueRules
from .operands import (
    FormBody,
    InstructionCase,
    Operand,
    OperandMatch,
    Payload,
    Tile,
    Value,
    bind_families,
    family,
    selector_code,
    trace,
)

if TYPE_CHECKING:
    from ..programming import Step
    from .rocc_binding import Fields
    from .rotations import Rotation

__all__ = [
    "XLEN", "BehaviorOptions", "Body", "Command", "Decorator", "Form", "HostRegister", "Instruction", "InstructionCatalog",
    "InstructionFamily", "InstructionForm", "Layout", "OperandField", "RoCC", "RoCCCommand",
    "Sequencer", "SourceRegisters", "bits", "command", "family", "packed",
    "registers", "whole", "word",
]

Layout = tuple[OperandField, ...]
Body = Callable[..., None]
Decorator = Callable[[Body], None]

XLEN = 64  # bits in a source register


def whole(name: str, *, step: int = 1, minimum: int | None = None,
          store: str | None = None, rows: int | None = None, exclusive_end: bool = False) -> tuple[OperandField]:
    """A source register, optionally bounded by the local rows in the selected system."""
    if store is None and rows is None and exclusive_end is False:
        return (OperandField(name, 0, None, minimum=minimum, step=step),)
    if (not isinstance(store, str) or not store.isidentifier() or type(rows) is not int
            or rows < 1 or type(exclusive_end) is not bool):
        raise ValueError("invalid row boundary")
    return (OperandField(name, 0, None, minimum=minimum, step=step, maximum=rows if exclusive_end else rows - 1,
                         row_store=store, exclusive_end=exclusive_end),)


class FieldOrigin(NamedTuple):
    """The register and encoded slice sampled by an unmodified field reference."""

    layout: SourceRegisters
    register: str
    encoding: OperandField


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
        return self.locate(field).register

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
        return self.locate(name).encoding

    def locate(self, name: str) -> FieldOrigin:
        name = dict(self.aliases).get(name, name)
        words = ("rs1", self.rs1), ("rs2", self.rs2)
        matches = [FieldOrigin(self, word, f) for word, layout in words for f in layout or () if f.name == name]
        if len(matches) != 1:
            reason = "ambiguous" if matches else "no such field"
            raise ValueError(f"expected exactly one source field {name} ({reason})")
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

    def fits(self, **values: Formula) -> Formula:
        """Check a set of assignments before the hardware truncates the fields."""
        tests = [self[name].fits(value) for name, value in values.items()]
        return tests[0] if len(tests) == 1 else all_of(*tests)

    def selector_record(self) -> Record | None:
        return None if self.selector is None else {"register": "rs1", "field": self.selector[0],
                                                   "value": self.selector[1]}


@dataclass(frozen=True)
class LocalAddress:
    """Only these fields participate in the mesh's absent-operand comparison."""
    row: str
    select: str
    compare: tuple[tuple[str, int], ...]

    @classmethod
    def of(cls, layout: type[BitLayout]) -> LocalAddress:
        names = {field.renamed(""): field.name for field in layout.fields()}
        values = {}
        for span in layout.compare:
            name, ones = names.get(span), (1 << span.bit_width) - 1
            if name is None or name in values or layout.absent is None or (layout.absent >> span.offset) & ones != ones:
                raise ValueError(f"{name or span}: expected a distinct field covered by the absent address")
            values[name] = ones
        if len(values) < 2:
            raise ValueError("compare the row first and the memory select last")
        return cls(next(iter(values)), next(reversed(values)), tuple(values.items()))

    def absent(self, operand: Operand) -> Value:
        return OperandMatch(operand, **dict(self.compare))

    def bind(self, memories: Mapping[str, str]) -> Record:
        return {
            "row": "_" + self.row, "select": "_" + self.select,
            "garbage": {"_" + key: value for key, value in self.compare},
            "memories": [[name, path] for name, path in memories.items()],
        }


def registers(**operands: type[BitLayout] | Layout | Callable[[str], Layout]) -> SourceRegisters:
    """Name the operands of rs1, then rs2. Each name prefixes its fields, and `whole` takes the full register."""
    if not 1 <= len(operands) <= 2:
        raise ValueError("a command reads one or two source registers")
    layouts: list[Layout] = []
    for name, operand in operands.items():
        if operand is whole:
            layouts.append(whole(name))
            continue
        fields = operand if isinstance(operand, tuple) else cast(type[BitLayout], operand).fields()
        layouts.append(tuple(f.renamed(f"{name}_{f.name}") for f in sorted(fields, key=lambda f: f.offset)))
    absent = {getattr(operand, "absent", None) for operand in operands.values()}
    if len(absent) != 1:
        raise ValueError("both operands need the same absent address")
    rs1, rs2 = (*layouts, None)[:2]
    return SourceRegisters(rs1, rs2, all_ones=absent.pop())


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
    _local: LocalAddress | None = None

    @property
    def local(self) -> LocalAddress:
        if self._local is None:
            raise ValueError("expected a local address layout for row transfers")
        return self._local

    def operands(self) -> list[OperandField]:
        fields = [field for register in self.registers for field in (register.field, register.enable)]
        return sorted(fields, key=lambda field: field.offset)

    def word(self, funct: int) -> tuple[int, int]:
        """Mask and match for one funct value."""
        field = self.selector
        if not 0 <= funct < 1 << field.bit_width:
            raise ValueError(f"funct {funct} does not fit its field")
        return ((1 << field.bit_width) - 1) << field.offset | 0x7F, funct << field.offset | self.opcode


def word(opcode: int, *, xlen: int = XLEN, local: type[BitLayout] | None = None) -> InstructionForm:
    """The RISC-V custom word: funct, and rs1, rs2 and rd with the bits that enable them."""
    if type(opcode) is not int or not 0 <= opcode < 128:
        raise ValueError("a RoCC opcode must fit seven bits")
    if xlen not in (32, 64) or type(xlen) is not int:
        raise ValueError("RoCC source registers must be 32 or 64 bits")
    return InstructionForm(opcode, bits("funct", 31, 25), (
        HostRegister(bits("rd", 11, 7), "write", bits("xd", 14)),
        HostRegister(bits("rs1", 19, 15), "read", bits("xs1", 13)),
        HostRegister(bits("rs2", 24, 20), "read", bits("xs2", 12)),
    ), xlen=xlen, _local=None if local is None else LocalAddress.of(local))


@dataclass(frozen=True)
class Form:
    """One interpretation of the source registers."""
    name: str
    effect: str
    registers: SourceRegisters
    _: KW_ONLY
    availability: str | None = None
    requirement: str | None = None
    cases: tuple[InstructionCase, ...] = ()
    forbidden: tuple[Record, ...] = ()
    bank: str | None = None
    then: tuple[str, ...] = ()

    def record(self, xlen: int = XLEN) -> Record:
        row: Record = {"name": self.name, "effect": self.effect, "registers": self.registers.records(xlen),
                       "selector": self.registers.selector_record(), "requirement": self.requirement}
        if self.cases:
            row.update(cases=[case.record() for case in self.cases], forbidden=list(self.forbidden),
                       bank=self.bank, then=list(self.then))
        if self.availability:
            row["availability"] = self.availability
        return row


@dataclass(frozen=True)
class Instruction:
    name: str
    form: InstructionForm
    funct: int
    payloads: list[Form]
    hw_ctrl: bool = False

    @property
    def available(self) -> dict[str, Form]:
        """Enabled forms can include settings without executable equations."""
        return {f.name: f for f in self.payloads if f.availability not in ("disabled", "reserved")}

    def payload(self, name: str | None = None) -> Form:
        """Resolve a software-visible form before accessing its fields or controls."""
        choices = [form for form in self.payloads if name is None or name == form.name]
        if len(choices) != 1:
            raise ValueError(f"{self.name}: select one of {[p.name for p in self.payloads]}")
        form, = choices
        if form.availability in ("reserved", "disabled"):
            raise ValueError(f"{self.name}.{form.name} is unavailable ({form.availability})")
        return form

    @property
    def active_form(self) -> Form:
        """A single available payload with executable equations."""
        form = self.payload()
        if not form.cases:
            raise ValueError(f"{self.name} has no available equations")
        return form

    @property
    def selector(self) -> str:
        """The field that selects the arithmetic equation inside this command."""
        selectors = {case.selector for case in self.active_form.cases}
        if len(selectors) != 1 or (field := selectors.pop()) is None:
            raise ValueError(f"{self.name} needs one named selector")
        return field.name

    def selected_cases(self, selector: str) -> dict[int, InstructionCase]:
        """Index the actual paths through the body, including their typed reads and writes."""
        form = self.active_form
        cases = {selector_code(case.tests, selector): case for case in form.cases}
        if len(cases) != len(form.cases):
            raise ValueError(f"{self.name} has ambiguous selectors")
        return cases

    def ends_at(self, row: int) -> Formula:
        """Does an access of the selected equation end at this row? The equations name every contiguous range."""
        selector, accesses = self.selector, dict[str, list[int]]()
        cases, lengths = self.selected_cases(selector), set()
        for code, case in cases.items():
            for tile in (t for _, reads, dest in case.writes for t in (*reads, dest) if isinstance(t, Tile)):
                if not isinstance(tile.at, Value) or not isinstance(tile.rows, Value) or tile.stride is not None:
                    raise ValueError(f"{self.name}: expected contiguous rows named by fields")
                lengths.add(tile.rows.field())
                codes = accesses.setdefault(tile.at.field(), [])
                if code not in codes:
                    codes.append(code)
        count, = map(Formula.symbol, lengths)
        # Legal ranges stay inside the memory, so the farthest of the unconditional ones decides.
        always = [Formula.symbol(at) for at, codes in accesses.items() if len(codes) == len(cases)]
        ends = [reduce(maximum, always) + count == row] if always else []
        for at, codes in accesses.items():
            if len(codes) < len(cases):
                tests = [Formula.symbol(selector) == code for code in codes]
                ends.append((tests[0] if len(tests) == 1 else any_of(*tests)) & (Formula.symbol(at) + count == row))
        return ends[0] if len(ends) == 1 else any_of(*ends)

    def define(self, effect: str | Disabled | Body | FormBody, registers: SourceRegisters, *, name: str | None = None,
               reserved: str | None = None, requirement: str | None = None,
               bank: str | None = None, setting: Payload | None = None) -> None:
        """Bind a selected payload and a single-layout command through the same checks."""
        name = name or self.name.lower()
        if isinstance(effect, FormBody):
            bank, requirement, effect = effect.bank, effect.requirement, effect.body
        if isinstance(effect, str | Disabled):
            if bank is not None or setting is not None:
                raise ValueError(f"{name}: behavior options require an instruction body")
            if isinstance(effect, Disabled):
                if reserved or requirement:
                    raise ValueError(f"{name}: conflicting availability conditions")
                form = Form(name, effect.effect or effect.reason, registers, availability="disabled", requirement=effect.reason)
            else:
                form = Form(name, effect, registers, availability="reserved" if reserved else None, requirement=reserved or requirement)
        else:
            if not callable(effect) or not effect.__doc__:
                raise ValueError(f"{self.name}: describe the instruction effect")
            cases, forbidden = trace(effect, setting=setting, layout=registers)
            if not cases:
                raise ValueError(f"{self.name}: no case is described")
            for case in cases:
                if block := case.block:
                    rows, columns = (registers[block[key].field()] for key in ("rows", "columns"))
                    block.update(row_step=rows.step, column_step=lcm(block["elements"], columns.step))
                if case.selector and registers[case.selector.name] != case.selector:
                    raise ValueError(f"{self.name} selector disagrees with the encoded field")
            form = Form(name, effect.__doc__, registers, requirement=requirement, cases=tuple(cases),
                        forbidden=tuple(forbidden), bank=bank)
        self.payloads.append(form)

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

    def __init__(self, funct: int, registers: SourceRegisters | type | None = None, *, rs1: Layout | None = None,
                 rs2: Layout | None = None, description: str | None = None, reserved: str | None = None,
                 rtl: str | None = None, port: str | None = None, exported: Mapping[str, str] | None = None) -> None:
        if type(funct) is not int or funct < 0:
            raise ValueError("expected a nonnegative function code")
        forms, registers = (registers, None) if isinstance(registers, type) else (None, registers)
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
        if forms is not None and (registers is not None or port or reserved):
            raise ValueError("selected forms require a dedicated register layout")
        self.forms = forms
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

    @property
    def state(self) -> Formula:
        """Root of the retained settings in a controller equation."""
        if not self.name:
            raise ValueError("expected a named command")
        return Formula.symbol(self.rtl or self.name)

    def __set_name__(self, owner: type, name: str) -> None:
        if self.name is not None or not name.isupper():
            raise ValueError("each command needs one uppercase mnemonic")
        self.name = name


class RoCC:
    """Base of an encoding built for one configuration. Its attributes are the commands, in decode order."""
    rocc: InstructionForm

    if TYPE_CHECKING:
        def __getattr__(self, name: str) -> Any: ...


class BehaviorOptions(TypedDict, total=False):
    name: str | None
    bank: str
    setting: Payload
    requirement: str | None


@dataclass(eq=False)
class InstructionFamily:
    """Commands sharing one word layout. Calling the family declares the next one."""

    form: InstructionForm
    _: KW_ONLY
    catalog: InstructionCatalog
    hw_ctrl: bool = False
    encoding: object | None = None
    commands: dict[str, Command] = field(default_factory=dict, init=False)
    _ports: dict[str, str] = field(default_factory=dict, init=False)

    @property
    def ports(self) -> Mapping[str, str]:
        return MappingProxyType(self._ports)

    def latch(self, command: Command, effect: str | None = None, *,
              requirement: str | None = None, then: tuple[Command, ...] = ()) -> Fields:
        """Retain a whole payload. The named successors consume the latched values."""
        from .rocc_binding import Fields

        if not isinstance(command, Command) or not command.name or command.registers is None or command.reserved:
            raise ValueError("a latch needs a named active command with a register layout")
        if not effect and command.port is not None:
            effect = f"Latch the payload on the {command.port} port."
        if not effect:
            raise ValueError("a latch needs an effect or a named port")
        successors = tuple(op.name for op in then if isinstance(op, Command) and op.name)
        if len(set(successors)) != len(then) or any(
                getattr(self.encoding, name, None) is not op for name, op in zip(successors, then, strict=True)):
            raise ValueError(f"{command.name}: expected distinct successors from the selected encoding")
        op = self(command, effect, requirement=requirement)
        form, = op.payloads
        op.payloads[0] = replace(form, cases=(InstructionCase([]),), then=successors)
        return Fields(command, scope=command.rtl or command.name)

    def variants(self, *commands: Command, bank: Payload, name: str | None = None) -> Decorator:
        """Bind one behavior to consecutive configuration banks, starting at zero."""
        if not commands or not isinstance(bank, Payload) or len(set(commands)) != len(commands):
            raise ValueError("expected distinct commands and a retained configuration bank")
        for command in commands:
            if not isinstance(command, Command) or command.registers is None:
                raise ValueError("each variant needs a fixed layout")
            if command.registers != commands[0].registers:
                raise ValueError("command variants must share a register layout")

        def register(body: Body) -> None:
            group = tuple(self(cmd, body, name=name, setting=bank[i]) for i, cmd in enumerate(commands))
            for op in group:
                self.catalog.banked[op.name] = group

        return register

    def fields(self, layout: object, *, fields_only: bool = True) -> None:
        """Bind one group in declaration order. Only confirmed latches write whole payloads."""
        if type(fields_only) is not bool:
            raise TypeError("fields_only must be a boolean")
        for command in vars(layout).values():
            if not isinstance(command, Command):
                continue
            if not fields_only and command.port is not None:
                self.latch(command, command.description)
            elif command.description:
                self(command, command.description)
            else:
                raise ValueError(f"{command.name}: missing command description")

    def _named(self, key: str, layout: object | None = None) -> Command:
        command = getattr(self.encoding if layout is None else layout, key, None)
        if not isinstance(command, Command) or command.name != key:
            raise ValueError(f"no command named {key} in this encoding")
        return command

    def instruction(self, layout: object | None = None, *, issue: Effect | None = None,
                    enables: str | None = None, **options: Unpack[BehaviorOptions]) -> Decorator:
        """Bind a stateful body by its hardware mnemonic."""
        def register(body: Body) -> None:
            self(self._named(body.__name__, layout), body, issue=issue, enables=enables, **options)

        return register

    def __call__(self, command: Command, effect: str | Disabled | Body | None = None, *,
                 issue: Effect | None = None, enables: str | None = None,
                 hw_ctrl: bool | None = None, **options: Unpack[BehaviorOptions]) -> Instruction:
        """Bind one encoded command. A bare command collects its selected forms."""
        registers, key, port = command.registers, command.name, command.port
        if effect is None and (registers is not None or options or port):
            raise ValueError("multiple forms require a command without a fixed payload")
        if not key:
            raise ValueError("expected a named command")
        if command.reserved and not isinstance(effect, str):
            raise ValueError(f"{key}: a reserved command cannot define behavior")
        if self.hw_ctrl and hw_ctrl is False:
            raise ValueError("a command cannot opt out of its hardware-controlled family")
        controlled = self.hw_ctrl if hw_ctrl is None else hw_ctrl
        if type(controlled) is not bool:
            raise ValueError("hw_ctrl must be a boolean")
        op = Instruction(key, self.form, command.funct, [], controlled)
        if effect is not None:
            if not effect or registers is None:
                raise ValueError(f"{key}: a single form needs an effect and a fixed layout")
            if isinstance(effect, str | Disabled) and options.keys() - {"requirement"}:
                raise ValueError(f"{key}: behavior options require an instruction body")
            op.define(effect, registers, reserved=command.reserved, **options)
        if port is not None:
            if not isinstance(effect, str) or command.reserved or isinstance(self, Sequencer) and command is self.launch:
                raise ValueError("a port needs an active setup command")
            if not self.hw_ctrl:
                raise ValueError("expected a named sequencer port")
            if command not in self.catalog._commands():
                raise ValueError(f"{key}: setup port outside the declared encoding")
            if not port.isidentifier() or port.startswith("_") or not key.isidentifier():
                raise ValueError("expected named setup ports and commands")
            if port in vars(self) or hasattr(type(self), port):
                raise ValueError(f"setup port shadows a register method or field: {port}")
            if port in self._ports or key in self._ports.values():
                raise ValueError(f"duplicate sequencer port or command {port}={key}")
        if issue is not None or enables is not None:
            if effect is None or isinstance(effect, Disabled) or command.reserved:
                raise ValueError(f"{key}: issue effects need one active payload")
            self.catalog.issue.on(key, issue, enables=enables)
        if port is not None:
            self._ports[port] = key
        self.commands[key] = command
        self.catalog.instructions.append(op)
        return op


@dataclass(eq=False, kw_only=True)
class Sequencer(InstructionFamily):
    """One hardware-owned family. Only active settings participate in slot rotation."""

    launch: Command
    slots: int
    clear: tuple[Command | tuple[Command, tuple[str, ...]], ...] = ()
    progress: Formula | None = None
    rotation: Rotation | None = None

    hw_ctrl: bool = field(default=True, init=False)
    launch_guard: Formula | None = field(default=None, init=False)
    live_settings: Record = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if type(self.slots) is not int or self.slots < 1:
            raise ValueError("expected a positive slot count")

    @property
    def command(self) -> Fields:
        """Current launch operands have no retained register prefix."""
        from .rocc_binding import Fields

        return Fields(self.launch)

    def __getattr__(self, role: str) -> Fields:
        from .rocc_binding import Fields

        if role.startswith("_") or role not in self._ports:
            raise AttributeError(f"unknown setup port {role}")
        key = self._ports[role]
        command = self.commands[key]
        return Fields(command, scope=command.rtl or key)

    def rows_per_slot(self, rows: int) -> int:
        """Capacity when the controller evenly divides a store among its in-flight launches."""
        if type(rows) is not int or rows <= 0 or rows % self.slots:
            raise ValueError("expected a positive whole number of rows in each launch slot")
        return rows // self.slots

    def settings(self, *ports: str) -> dict[str, Instruction]:
        """Select named setup operations exposed to an engine. Default to the current ports."""
        ports = ports or tuple(self.ports)
        if len(ports) != len(set(ports)) or set(ports) - self.ports.keys():
            raise ValueError("expected distinct declared setup ports")
        return {key: self.catalog[self.ports[key]] for key in ports}

    def launch_inputs(self, state: dict[str, Instruction], settings: dict[str, Instruction]) -> tuple[tuple[str, Step], ...]:
        """Bind the selected settings and external writers to this launch in software order."""
        from ..programming import Step

        trigger, active = self.active()
        if any(active.get(op.name) is not op for op in settings.values()):
            raise ValueError(f"{trigger.name} has no settings matching the selected catalog and commands")
        if state.keys() & settings.keys() or "compute" in state or "compute" in settings:
            raise ValueError("expected separate state, setting and compute roles")
        for op in state.values():
            if op.hw_ctrl or not op.available or self.catalog[op.name] is not op:
                raise ValueError(f"{op.name} is not an available external state input in this catalog")
        ports = {**state, **settings, "compute": trigger}
        return tuple((role, Step(op)) for role, op in ports.items())

    def hold_until_fence(self, writer: Step, *fields: str) -> None:
        """A launch still reads these fields after issue. Without fields, defer the writer itself."""
        op = writer.instruction
        if not any(op is item for item in self.catalog.instructions):
            raise ValueError("expected a setting in this sequencer's catalog")
        key = f"{op.name}.{writer.form}"
        if key in self.live_settings:
            raise ValueError(f"{key}: duplicate live setting")
        self.live_settings[key] = {"when": dict(writer.controls), "fields": list(fields)}

    def configured(self, command: Command) -> Formula:
        """Did this slot receive the setting since its last reset?"""
        if not command.name or self.commands.get(command.name) is not command:
            raise ValueError("expected a setting of this sequencer")
        return Formula.symbol(command.rtl or command.name, flag=True)

    def require(self, condition: Formula, consequence: Formula | None = None) -> None:
        """Require a predicate, or require a second predicate when the first holds."""
        if not isinstance(condition, Formula) or not condition.is_predicate:
            raise ValueError("expected a symbolic sequencer condition")
        if consequence is not None:
            if not isinstance(consequence, Formula) or not consequence.is_predicate:
                raise TypeError("expected a predicate for the guarded requirement")
            condition = implies(condition, consequence)
        self.launch_guard = condition if self.launch_guard is None else all_of(self.launch_guard, condition)

    def active(self) -> tuple[Instruction, dict[str, Instruction]]:
        """The unique launch and its active settings, checked before binding any fields."""
        active = {name: op for name in self.commands if (op := self.catalog[name]).available}
        name = self.launch.name
        if not name or name not in active or self.commands.get(name) is not self.launch:
            raise ValueError("sequencer needs an active launch in its own family")
        trigger = active.pop(name)
        if set(self.ports.values()) - active.keys():
            raise ValueError("sequencer ports must name active setup commands")
        return trigger, active

    def bind(self) -> Record:
        from .transitions import launch

        trigger, active = self.active()
        resets: dict[str, int] = {}
        for entry in self.clear:
            cmd, selected = entry if isinstance(entry, tuple) else (entry, None)
            key = cmd.name
            if not key or key not in active or key in resets or self.commands.get(key) is not cmd:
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
        if self.live_settings:
            rule["hold_until_fence"] = self.live_settings
        if self.launch_guard is not None:
            # Issue snapshots use mnemonics. Expanded equations use the RTL signal names.
            names = {key: self.commands[key].rtl or key for key in active}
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
            guard = Expr(str(self.launch_guard), scope | inputs)
            for node in ast.walk(guard.tree):
                if isinstance(node, ast.Name) and node.id in aliases:
                    node.id = aliases[node.id]
            rule["requires"] = ast.unparse(guard.tree)
        return rule


class InstructionCatalog:
    """Instructions in first-match decode order."""

    encoding: RoCC | None = None
    _layout: Callable[..., Any] | None = None

    def __init_subclass__(cls, *, encoding: Callable[..., object] | None = None) -> None:
        """An encoding is a class, or a function that returns one for the selected configuration."""
        cls._layout = encoding

    def __init__(self, cfg: object | None = None, *, encoding: RoCC | None = None) -> None:
        self.issue = IssueRules()
        self.instructions: list[Instruction] = []
        self.sequencers: dict[str, Sequencer] = {}
        self.banked: dict[str, tuple[Instruction, ...]] = {}
        layout = type(self)._layout
        if layout is None:
            if cfg is not None:
                raise ValueError("a configuration requires a declared encoding")
            self.encoding = encoding if encoding is not None else self.encoding
            return
        if encoding is not None:
            raise ValueError("cannot override a declared encoding")
        if isinstance(layout, type):
            if cfg is not None:
                raise ValueError("cannot override a fixed encoding")
            selected: RoCC = layout()
        else:
            if cfg is not None:
                self.configuration = cfg
            selected = layout(self.configuration)
        self.encoding = selected
        self.command = self.family(selected.rocc)
        for name, effect in vars(type(self)).items():
            if isinstance(effect, Disabled):
                self.command(self.command._named(name), effect)
            elif isinstance(effect, type) and issubclass(effect, Payload):
                self._forms(self.command._named(name), effect)
        bind_families(self, self.encoding)
        # A shared body can list configuration banks in a different order from the decoder.
        priority = {command.name: i for i, command in enumerate(self._commands())}
        self.instructions.sort(key=lambda op: priority.get(op.name, len(priority)))

    def _forms(self, command: Command, group: type[Payload]) -> None:
        if command.forms is None:
            raise ValueError(f"{command.name}: expected selected register layouts")
        selected = {k: v for k, v in vars(command.forms).items() if isinstance(v, SourceRegisters)}
        if any(v.selector is None for v in selected.values()):
            raise ValueError(f"{command.name}: expected a selector for every payload")
        bodies = {k: v for k, v in vars(group).items() if not k.startswith("_")}
        if not selected or selected.keys() != bodies.keys():
            raise ValueError(f"{command.name}: unmatched payloads {sorted(selected.keys() ^ bodies.keys())}")
        op = self.command(command)
        for key, body in bodies.items():
            op.define(body, selected[key], name=key)

    def family(self, form: InstructionForm, *, hw_ctrl: bool = False) -> InstructionFamily:
        """A controller family includes its setup commands as well as its launches."""
        return InstructionFamily(form, catalog=self, hw_ctrl=hw_ctrl, encoding=self.encoding)

    def sequencer(self, layout: object | None = None, *, launch: Command, slots: int, progress: Formula | None = None,
                  rotation: Rotation | None = None,
                  clear: tuple[Command | tuple[Command, tuple[str, ...]], ...] = (),
                  fields_only: bool = False) -> Sequencer:
        """Bind a launch and its setup commands, or return an open group for individual bindings."""
        if self.encoding is None:
            raise ValueError("a sequencer needs a catalog encoding")
        commands = Sequencer(self.encoding.rocc, catalog=self, encoding=layout, launch=launch,
                             slots=slots, clear=clear, progress=progress, rotation=rotation)
        if layout is not None:
            commands.fields(layout, fields_only=fields_only)
        if launch.name is None or launch.name in self.sequencers:
            raise ValueError("expected distinct named controller launches")
        self.sequencers[launch.name] = commands
        return commands

    @property
    def controllers(self) -> dict[str, Record]:
        if self.issue.waits.keys() & self.sequencers.keys():
            raise ValueError("expected distinct controller launches")
        return self.issue.controllers | {name: loop.bind() for name, loop in self.sequencers.items()}

    def __getitem__(self, name: str) -> Instruction:
        """The instruction a mapping binds."""
        return {instruction.name: instruction for instruction in self.instructions}[name]

    def registers(self, launch: str) -> Sequencer:
        """Return the unique launch and its named setup registers, independent of decode order."""
        if (loop := self.sequencers.get(launch)) is None:
            raise ValueError(f"{launch}: expected a sequencer launch")
        loop.active()
        if not loop.ports:
            raise ValueError("expected named setup ports")
        return loop

    def product_setting(self, launch: str) -> Instruction:
        """The one instruction whose last payload selects this launch's product."""
        rule = self.issue.entries.get((launch, None), {}).get("reductions") or {"select": []}
        sources = {tuple(field[:2]) for field in rule["select"]}
        writers = [op for op in self.instructions if any(("last", name) in sources for name in op.available)]
        if len(sources) != 1 or len(writers) != 1:
            raise ValueError(f"{launch}: expected one setting to select the product")
        return writers[0]

    def step(self, name: str, form: str | None = None, **controls: int | str) -> Step:
        """Bind a programming step. A command with several forms needs an explicit selection."""
        from ..programming import Step

        op = self[name]
        return Step(op, op.payload(form).name, **controls)

    @property
    def signals(self) -> dict[str, str]:
        """Each bound mnemonic has one name in the controller equations."""
        aliases = self.aliases
        names = {name: rtl for rtl, name in aliases.items()}
        if len(names) != len(aliases):
            raise ValueError("ambiguous instruction aliases")
        return {op.name: names.get(op.name, op.name) for op in self.instructions}

    def issued(self, *commands: str) -> tuple[str, ...]:
        """Resolve an ordered list of software mnemonics for the controller."""
        signals = self.signals
        return tuple(signals[name] for name in commands)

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
        """Commands in decode order. A nested class groups the commands of one controller."""
        def commands(group: type) -> Iterator[Command]:
            for name, item in vars(group).items():
                if isinstance(item, Command):
                    yield item
                elif isinstance(item, type) and not name.startswith("_"):
                    yield from commands(item)

        if self.encoding is None:
            raise ValueError("expected a catalog encoding")
        return list(commands(self.encoding if isinstance(self.encoding, type) else type(self.encoding)))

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
                family.ports.get(command.port) == command.name for family in self.sequencers.values()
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
        if self.sequencers or self.issue.waits:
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
