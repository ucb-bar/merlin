"""How a RoCC accelerator declares its commands: the instruction word, the fields in rs1 and rs2, and the catalog."""

from collections.abc import Callable
from dataclasses import dataclass, replace

from .encoding import encode_payload, validate_modes
from .fields import OperandField, bits
from .operands import behavior

XLEN = 64  # bits in a source register


def packed(*names, width=None, offset=0, **widths):
    """Adjacent fields from low to high bits: equal-width names, then named widths."""
    fields = []
    for name, size in [*((name, width) for name in names), *widths.items()]:
        fields.append(OperandField(name, offset, size))
        offset += size
    return tuple(fields)


def prefixed(prefix, layout):
    return tuple(field.renamed(f"{prefix}_{field.name}") for field in layout)


def limit(layout, *names, **bound):
    """The layout with a minimum, a maximum or a step on the named fields."""
    if missing := set(names) - {field.name for field in layout}:
        raise ValueError(f"no field named {sorted(missing)}")
    return tuple(replace(field, **bound) if field.name in names else field for field in layout)


def whole(name):
    """Defer the width until the word binds this layout to an XLEN."""
    return (OperandField(name, 0, None),)


@dataclass(frozen=True)
class SourceRegisters:
    """The fields a command reads from rs1 and rs2. A register left as None is not read.

    A command with several forms tells them apart by a `selector` field of rs1.
    """
    rs1: tuple | None = None
    rs2: tuple | None = None
    selector: tuple | None = None

    @classmethod
    def selected(cls, field, value, *, rs1, rs2):
        return cls((field, *rs1), rs2, (field.name, value))

    def records(self, xlen=XLEN):
        return [
            {"register": name, "fields": [field.record(xlen=xlen) for field in layout], "width": xlen}
            for name, layout in (("rs1", self.rs1), ("rs2", self.rs2)) if layout is not None
        ]

    def selector_record(self):
        return None if self.selector is None else {"register": "rs1", "field": self.selector[0],
                                                   "value": self.selector[1]}


@dataclass(frozen=True)
class HostRegister:
    """A host register named by the word, read or written when its enable bit is set."""
    field: OperandField
    access: str
    enable: OperandField

    def record(self):
        return {"field": self.field.name, "register_file": "host_gpr", "offset": self.field.offset,
                "width": self.field.width, "access": self.access, "span": 1, "hardwired_zero": True,
                "wait_for_readers": True, "enable": {"field": self.enable.name, "offset": self.enable.offset}}


@dataclass(frozen=True)
class InstructionForm:
    """A RoCC word: the opcode, the funct selector, and the host registers it names."""
    opcode: int
    selector: OperandField
    registers: tuple
    xlen: int = XLEN

    def operands(self):
        fields = [field for register in self.registers for field in (register.field, register.enable)]
        return sorted(fields, key=lambda field: field.offset)

    def word(self, funct):
        """Mask and match for one funct value."""
        field = self.selector
        if not 0 <= funct < 1 << field.width:
            raise ValueError(f"funct {funct} does not fit its field")
        return ((1 << field.width) - 1) << field.offset | 0x7F, funct << field.offset | self.opcode


def word(opcode, *, xlen=XLEN):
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


def flags(*names):
    return packed(*names, width=1)


def halfwords(*names):
    return packed(*names, width=16)


def words(*names):
    return packed(*names, width=32)


@dataclass(frozen=True)
class Form:
    """One interpretation of the source registers."""
    name: str
    effect: str
    registers: SourceRegisters
    behavior: dict
    availability: str | None = None
    requirement: str | None = None

    def record(self, xlen=XLEN):
        row = {"name": self.name, "effect": self.effect, "registers": self.registers.records(xlen),
               "selector": self.registers.selector_record(), "requirement": self.requirement, **self.behavior}
        if self.availability:
            row["availability"] = self.availability
        return row


@dataclass(frozen=True)
class Instruction:
    name: str
    form: object
    funct: int
    payloads: list
    hw_ctrl: bool = False

    def fields(self, name, effect, registers, **options):
        """Add a form whose fields are all that is described."""
        self.payloads.append(Form(name, effect, registers, {}, **options))

    def __call__(self, registers, *, name=None, requirement=None, **options):
        """Add a form. The function below it says what it does, and names it too."""
        def add(function):
            self.payloads.append(Form(name or function.__name__, function.__doc__, registers, behavior(function, **options),
                                      requirement=requirement))
        return add

    def record(self, priority, compiler_use=None):
        mask, match = self.form.word(self.funct)
        row = {
            "id": self.name, "priority": priority, "encoding": "word", "width": 32, "mask": mask, "match": match,
            "operands": [field.record() for field in self.form.operands()], "operand_domains": [],
            "register_operands": [register.record() for register in self.form.registers],
            "payloads": [payload.record(self.form.xlen) for payload in self.payloads],
        }
        if self.hw_ctrl:
            row["hw_ctrl"] = True
        if compiler_use is not None:
            row["compiler_use"] = dict(compiler_use)
        return row


class Command:
    """A named function code and its two register layouts, declared on an encoding class.

    The attribute name supplies the mnemonic. Omit the registers for a command
    with several selected forms. Pass SourceRegisters() for an empty payload.
    """

    def __init__(self, funct, registers=None, *, rs1=None, rs2=None, description=None, reserved=None):
        if type(funct) is not int or funct < 0:
            raise ValueError("expected a nonnegative function code")
        if rs1 is not None or rs2 is not None:
            if registers is not None:
                raise ValueError("supply either a layout or named source registers")
            registers = SourceRegisters(rs1, rs2)
        self.description = description
        self.reserved = reserved
        self.funct = funct
        self.registers = registers
        self.name = None

    @classmethod
    def pair(cls, funct, first, second):
        """A settings command that assigns two full-width registers."""
        return cls(funct, rs1=whole(first), rs2=whole(second),
                   description=f"Set {first} and {second}.")

    def __set_name__(self, owner, name):
        if self.name is not None or not name.isupper():
            raise ValueError("each command needs one uppercase mnemonic")
        self.name = name


class InstructionFamily:
    """Commands sharing one word layout. Calling the family declares the next one."""

    def __init__(self, form, *, catalog, hw_ctrl=False):
        self.form, self.catalog, self.hw_ctrl = form, catalog, hw_ctrl

    def setting(self, command, effect, *, requirement=None):
        """Latch the entire payload until the next write, with no bank or conditional updates."""
        if not isinstance(command, Command) or command.registers is None:
            raise ValueError("a setting needs one command with a register layout")

        def latch():
            pass

        latch.__doc__ = effect
        self(command, name=command.name.lower(), requirement=requirement)(latch)

    def variants(self, *variants):
        """Bind a shared behavior to (command, setting) pairs in decode order."""
        if not variants:
            raise ValueError("expected at least one command variant")

        for command, setting in variants:
            if not isinstance(command, Command) or command.registers is None or setting is None:
                raise ValueError("each variant needs a fixed layout and a setting")
            if command.registers != variants[0][0].registers:
                raise ValueError("command variants must share a register layout")

        def register(function):
            for command, setting in variants:
                self(command, setting=setting)(function)

        return register

    def __call__(self, mnemonic, effect=None, *, funct=None, operands=None, hw_ctrl=None, **options):
        """Declare a command. With an effect it has fields only; else a function below it says what it does.

        Without operands it has several forms, told apart by a selector field, which the result adds.
        """
        if isinstance(mnemonic, Command):
            if funct is not None or operands is not None or not mnemonic.name:
                raise ValueError("use the named command without overriding its encoding")
            if mnemonic.reserved:
                if not effect:
                    raise ValueError(f"{mnemonic.name}: a reserved command cannot define behavior")
                options.update(availability="reserved", requirement=mnemonic.reserved)
            mnemonic, funct, operands = mnemonic.name, mnemonic.funct, mnemonic.registers
        if type(funct) is not int:
            raise ValueError(f"{mnemonic}: missing function code")
        if effect and operands is None:
            raise ValueError(f"{mnemonic}: missing source register layout")
        if self.hw_ctrl and hw_ctrl is False:
            raise ValueError("a command cannot opt out of its hardware-controlled family")
        controlled = self.hw_ctrl if hw_ctrl is None else hw_ctrl
        if type(controlled) is not bool:
            raise ValueError("hw_ctrl must be a boolean")
        instruction = Instruction(mnemonic, self.form, funct, [], controlled)
        self.catalog.append(instruction)
        if effect:
            instruction.fields(mnemonic.lower(), effect, operands, **options)
        elif operands:
            return instruction(operands, **options)
        return instruction


@dataclass(frozen=True)
class _Family:
    layout: type
    declare: Callable
    forms: Command | None
    hw_ctrl: bool


def family(layout, *, forms=None, hw_ctrl=False):
    """Register a family in class definition order, separately for each catalog instance.

    A family declares whole commands, or selected forms of one command.
    """
    if not isinstance(layout, type):
        raise ValueError("expected a class declaring register layouts")
    if forms is not None and (not isinstance(forms, Command) or forms.registers is not None):
        raise ValueError("forms requires a command with no fixed register layout")
    if type(hw_ctrl) is not bool:
        raise ValueError("hw_ctrl must be a boolean")
    return lambda declare: _Family(layout, declare, forms, hw_ctrl)


def fields_only(layout, *, hw_ctrl=False):
    """Register commands with known encodings but no modeled behavior."""
    def declare(command, group):
        for entry in vars(group).values():
            if not isinstance(entry, Command):
                continue
            if not entry.description:
                raise ValueError(f"{entry.name}: missing command description")
            command(entry, entry.description)

    return family(layout, hw_ctrl=hw_ctrl)(declare)


class InstructionCatalog:
    """Instructions in first-match decode order."""

    encoding = None
    hardware_control = None

    def __init__(self, *, hardware_control=None, encoding=None):
        self.instructions = []
        if hardware_control is not None:
            self.hardware_control = hardware_control
        if encoding is not None:
            self.encoding = encoding
        for group in vars(type(self)).values():
            if isinstance(group, _Family):
                if self.encoding is None:
                    raise ValueError("a decorated family needs a catalog encoding")
                commands = self.family(self.encoding.rocc, hw_ctrl=group.hw_ctrl)
                register = commands(group.forms) if group.forms is not None else commands
                group.declare(register, group.layout)

    def family(self, form, *, hw_ctrl=False):
        """A controller family includes its setup commands as well as its launches."""
        return InstructionFamily(form, catalog=self.instructions, hw_ctrl=hw_ctrl)

    def __getitem__(self, name):
        """The instruction a mapping binds."""
        return {instruction.name: instruction for instruction in self.instructions}[name]

    def step(self, name, form=None, **controls):
        """Bind a programming step. A command with several forms needs an explicit selection."""
        from ..programming import Step

        op = self[name]
        if form is None and len(op.payloads) == 1:
            form = op.payloads[0].name
        if not any(payload.name == form for payload in op.payloads):
            raise ValueError(f"{name}: select one of {[p.name for p in op.payloads]}")
        return Step(op, form, **controls)

    def _check_encoding(self):
        """Every named encoding must be declared once and have a reachable decoder."""
        def commands(group):
            for item in vars(group).values():
                if isinstance(item, Command):
                    yield item
                elif isinstance(item, type) and item.__qualname__.startswith(group.__qualname__ + "."):
                    yield from commands(item)

        declared = list(commands(self.encoding))
        expected = {command.name: command for command in declared}
        if len(declared) != len(expected):
            raise ValueError("duplicate mnemonic in encoding")
        if missing := set(expected) - {op.name for op in self.instructions}:
            raise ValueError(f"unbound commands in encoding: {sorted(missing)}")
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
            fields = {p.registers.rs1[0] for p in op.payloads}
            if len(fields) != 1:
                raise ValueError(f"{op.name}: all forms must use the same selector field")

    def build(self):
        if self.encoding is not None:
            self._check_encoding()
        rows = [instruction.record(priority, self.hardware_control if instruction.hw_ctrl else None)
                for priority, instruction in enumerate(self.instructions)]
        validate_modes(rows)
        return rows


@dataclass(frozen=True)
class RoCCCommand:
    instruction: dict
    rs1: int
    rs2: int

    @property
    def mnemonic(self):
        return self.instruction["id"]


def command(catalog, mnemonic, *, form=None, rs1=None, rs2=None):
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
