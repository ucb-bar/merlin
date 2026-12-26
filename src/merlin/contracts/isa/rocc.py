"""How a RoCC accelerator declares its commands: the instruction word, the fields in rs1 and rs2, and the catalog."""

from dataclasses import dataclass, replace

from .encoding import validate_modes
from .operands import behavior

XLEN = 64  # bits in a source register


@dataclass(frozen=True)
class OperandField:
    """One contiguous field of the instruction word or a source register."""
    name: str
    offset: int
    width: int
    unit: str | None = None
    maximum: int | None = None
    minimum: int | None = None
    step: int = 1

    @classmethod
    def bits(cls, name, high, low=None, *, unit=None, maximum=None, minimum=None):
        """Inclusive (high, low) bits. A single bit omits low."""
        low = high if low is None else low
        return cls(name, low, high - low + 1, unit, maximum, minimum)

    def renamed(self, name):
        return replace(self, name=name)

    def record(self):
        extra = {key: value for key, value in (("unit", self.unit), ("minimum", self.minimum),
                                               ("maximum", self.maximum)) if value is not None}
        return {"name": self.name, "offset": self.offset, "width": self.width, "step": self.step, **extra}


bits = OperandField.bits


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
    """A field spanning the whole source register."""
    return (OperandField(name, 0, XLEN),)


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

    def records(self):
        return [{"register": name, "fields": [field.record() for field in layout], "width": XLEN}
                for name, layout in (("rs1", self.rs1), ("rs2", self.rs2)) if layout is not None]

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

    def operands(self):
        fields = [field for register in self.registers for field in (register.field, register.enable)]
        return sorted(fields, key=lambda field: field.offset)

    def word(self, funct):
        """Mask and match for one funct value."""
        field = self.selector
        if not 0 <= funct < 1 << field.width:
            raise ValueError(f"funct {funct} does not fit its field")
        return ((1 << field.width) - 1) << field.offset | 0x7F, funct << field.offset | self.opcode



def word(opcode):
    """The RISC-V custom word: funct, and rs1, rs2 and rd with the bits that enable them."""
    return InstructionForm(opcode, bits("funct", 31, 25), (
        HostRegister(bits("rd", 11, 7), "write", bits("xd", 14)),
        HostRegister(bits("rs1", 19, 15), "read", bits("xs1", 13)),
        HostRegister(bits("rs2", 24, 20), "read", bits("xs2", 12)),
    ))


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

    def record(self):
        row = {"name": self.name, "effect": self.effect, "registers": self.registers.records(),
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
            "payloads": [payload.record() for payload in self.payloads],
        }
        if compiler_use is not None:
            row["compiler_use"] = dict(compiler_use)
        return row


class InstructionFamily:
    """Commands sharing one word layout. Calling the family declares the next one."""

    def __init__(self, form, *, catalog):
        self.form, self.catalog = form, catalog

    def __call__(self, mnemonic, effect=None, *, funct, operands=None, **options):
        """Declare a command. With an effect it has fields only; else a function below it says what it does.

        Without operands it has several forms, told apart by a selector field, which the result adds.
        """
        instruction = Instruction(mnemonic, self.form, funct, [])
        self.catalog.append(instruction)
        if effect:
            instruction.fields(mnemonic.lower(), effect, operands, **options)
        elif operands:
            return instruction(operands, **options)
        return instruction


class InstructionCatalog:
    """Instructions in first-match decode order."""

    def __init__(self):
        self.instructions, self.compiler_use = [], {}

    def family(self, form):
        return InstructionFamily(form, catalog=self.instructions)

    def compiler_policy(self, policy, *mnemonics):
        """Whether compilers may emit these instructions. They stay decodable either way."""
        for mnemonic in mnemonics:
            self.compiler_use[mnemonic] = policy

    def __getitem__(self, name):
        """The instruction a mapping binds."""
        return {instruction.name: instruction for instruction in self.instructions}[name]

    def build(self):
        rows = [instruction.record(priority, self.compiler_use.get(instruction.name))
                for priority, instruction in enumerate(self.instructions)]
        validate_modes(rows)
        return rows
