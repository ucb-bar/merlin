"""RV32 instruction families with register effects and custom selector layouts."""

from dataclasses import dataclass, replace

from .encoding import validate_modes
from .fields import OperandField, bits
from .operands import Registers, behavior

XLEN = 32


@dataclass(frozen=True)
class SignedOperand:
    """A two's-complement value split across fields, listed from low to high bits."""
    name: str
    parts: tuple
    unit: str = "integer"
    step: int = 1

    @classmethod
    def concat(cls, name, *parts, unit="integer", step=1):
        return cls(name, parts, unit, step)

    def fields(self):
        return [field for part in self.parts for field in part.fields()]

    def domains(self):
        half = 1 << (sum(part.width for part in self.parts) - 1)
        return [{"name": self.name, "fields": [part.name for part in self.parts], "unit": self.unit,
                 "minimum": -half * self.step, "maximum": (half - 1) * self.step, "step": self.step, "signed": True}]


signed = SignedOperand.concat


@dataclass(frozen=True)
class RegisterOperand:
    """A field that names a register, with how the instruction uses it."""
    field: OperandField
    register_file: str
    access: str
    span: int = 1
    hardwired_zero: bool = False
    wait_for_readers: bool = True

    @property
    def name(self):
        return self.field.name

    def renamed(self, name):
        return replace(self, field=self.field.renamed(name))

    def read_as(self, name):
        return replace(self.renamed(name), access="read")

    def group(self, span, *, alignment=1):
        """Name `span` consecutive registers starting at an `alignment` multiple."""
        return replace(self, span=span, field=replace(self.field, step=alignment))

    def fields(self):
        return self.field.fields()

    def domains(self):
        return []

    def record(self):
        return {"field": self.name, "register_file": self.register_file, "offset": self.field.offset,
                "width": self.field.width, "access": self.access, "span": self.span,
                "hardwired_zero": self.hardwired_zero, "wait_for_readers": self.wait_for_readers}


@dataclass(frozen=True)
class RegisterBankEncoding:
    register_file: str
    name: str | None = None
    hardwired_zero: bool = False
    holds: Registers | None = None

    def _operand(self, access, high, low, name):
        field = bits(name or self.name or self.register_file, high, low, unit=self.register_file)
        return RegisterOperand(field, self.register_file, access, hardwired_zero=self.hardwired_zero)

    def read(self, high, low=None, *, name=None):
        return self._operand("read", high, low, name)

    def write(self, high, low=None, *, name=None):
        return self._operand("write", high, low, name)

    def update(self, high, low=None, *, name=None):
        return self._operand("read_write", high, low, name)


@dataclass(frozen=True)
class InstructionForm:
    """A 32-bit instruction with a seven-bit opcode, selector fields and operands."""
    opcode: int
    operands: tuple = ()
    selectors: tuple = ()
    fixed: tuple = ()

    def with_operands(self, *operands):
        return replace(self, operands=operands)

    def word(self, values):
        """Mask and match for the given selector values, plus the opcode and fixed selectors.

        `word` fixes all 32 bits. `opcode` replaces the form's opcode for one instruction.
        """
        values = dict(values)
        if "word" in values:
            if len(values) != 1 or self.fixed or self.operands:
                raise ValueError("a complete word cannot also specify fields")
            return 0xFFFFFFFF, values["word"]
        known = {field.name: field for field in self.selectors}
        mask, match = 0x7F, values.pop("opcode", self.opcode)
        if not 0 <= match <= mask:
            raise ValueError("expected a seven-bit opcode")
        for name, value in (*self.fixed, *values.items()):
            if name not in known:
                raise ValueError(f"unknown selector {name}")
            field = known[name]
            if mask & (((1 << field.width) - 1) << field.offset):
                raise ValueError(f"overlapping selector {name}")
            if not 0 <= value < 1 << field.width:
                raise ValueError(f"{name}={value} does not fit its field")
            mask |= ((1 << field.width) - 1) << field.offset
            match |= value << field.offset
        return mask, match


class RV32I:
    """Base integer word fields, shared by the scalar core and the accelerator commands."""
    funct3, funct7 = bits("funct3", 14, 12), bits("funct7", 31, 25)
    rd = RegisterBankEncoding("scalar_register", hardwired_zero=True).write(11, 7, name="rd")
    rs1 = RegisterBankEncoding("scalar_register", hardwired_zero=True).read(19, 15, name="rs1")
    rs2 = RegisterBankEncoding("scalar_register", hardwired_zero=True).read(24, 20, name="rs2")
    imm = bits("immediate", 31, 20)
    shamt = bits("shift", 24, 20, unit="shift_bit")
    csr = bits("csr", 31, 20, unit="csr_index")

    branch_bits = (bits("immediate_4_1", 11, 8), bits("immediate_10_5", 30, 25),
                   bits("immediate_11", 7), bits("immediate_12", 31))
    jump_bits = (bits("immediate_10_1", 30, 21), bits("immediate_11", 20),
                 bits("immediate_19_12", 19, 12), bits("immediate_20", 31))
    store_bits = (bits("immediate_low", 11, 7), bits("immediate_high", 31, 25))

    @staticmethod
    def custom(opcode, *operands, selectors=(), function=None, fixed=None):
        """A word with this opcode. `function` names an (high, low) selector field."""
        if function is not None:
            selectors = (*selectors, bits("function", *function))
        return InstructionForm(opcode, operands, selectors, tuple((fixed or {}).items()))

    alu = InstructionForm(0x33, (rd, rs1, rs2), (funct3, funct7))
    immediate_alu = InstructionForm(0x13, (rd, rs1, signed("immediate", imm)), (funct3,))
    shift = InstructionForm(0x13, (rd, rs1, shamt), (funct3, funct7))
    branch_word = InstructionForm(0x63, (), (funct3,))
    load_word = InstructionForm(0x03, (), (funct3,))
    store_word = InstructionForm(0x23, (), (funct3,))
    upper = InstructionForm(0x37, (rd, bits("upper_immediate", 31, 12, unit="raw_bits")))
    system = InstructionForm(0x73)
    fence = InstructionForm(0x0F, (), (funct3,))


@dataclass(frozen=True)
class Commands:
    """One word layout and the selector values fixed by each mnemonic."""
    form: InstructionForm
    selectors: dict[str, dict[str, int]]

    @classmethod
    def by(cls, form, selector, **values):
        """A single field selects the instruction."""
        return cls(form, {name: {selector: value} for name, value in values.items()})

    def derive(self, form, *fields, **names):
        """Copy the selected fields from each base word to its immediate form."""
        return Commands(form, {name: {key: self.selectors[source][key] for key in fields}
                               for name, source in names.items()}), names


@dataclass(frozen=True)
class Instruction:
    name: str
    effect: str
    form: InstructionForm
    operands: tuple
    selectors: dict[str, int]
    body: object = None  # the function that says what it does

    def record(self, priority, bypass=()):
        mask, match = self.form.word(self.selectors)
        row = {
            "id": self.name, "priority": priority, "encoding": "word", "width": XLEN, "mask": mask, "match": match,
            "operands": [field for operand in self.operands for field in operand.fields()],
            "operand_domains": [domain for operand in self.operands for domain in operand.domains()],
            "effect": self.effect,
        }
        row |= behavior(self.body)
        row["fixed"] = self.selectors
        parts = [part for operand in self.operands for part in getattr(operand, "parts", (operand,))]
        registers = [part.record() for part in parts if isinstance(part, RegisterOperand)]
        for register in registers:
            if register["register_file"] in bypass:
                register["wait_for_readers"] = False
        if registers:
            row["register_operands"] = registers
        return row


class InstructionFamily:
    """Instructions sharing one word layout. Calling the family declares the next one."""

    def __init__(self, encoding, *, note=None, catalog=None):
        self.encoding, self.note, self.catalog = encoding, note, catalog
        self.instructions = []

    def __call__(self, mnemonic, effect=None, *, body=None, operands=None):
        """Declare an instruction. Without an effect, the function below it says what it does."""
        if effect is None:
            return lambda body: self(mnemonic, body.__doc__, body=body, operands=operands)
        effect = f"{effect} {self.note}" if self.note else effect
        form = self.encoding.form
        instruction = Instruction(mnemonic, effect, form, form.operands if operands is None else operands,
                                  self.encoding.selectors[mnemonic].copy(), body)
        self.instructions.append(instruction)
        if self.catalog is not None:
            self.catalog.append(instruction)
        return instruction


class InstructionCatalog:
    """Instructions in first-match decode order."""

    def __init__(self):
        self.instructions, self.bypass = [], {}

    def family(self, encoding, *, note=None):
        return InstructionFamily(encoding, note=note, catalog=self.instructions)

    def derive(self, encoding, family):
        """Immediate forms reuse their register form's effect."""
        commands, names = encoding
        base = {instruction.name: instruction for instruction in family.instructions}
        derived = self.family(commands)
        for name, source in names.items():
            derived(name, base[source].effect)
        return derived.instructions

    def variants(self, family, selector, **suffixes):
        """Repeat a family once per selector value, appending the suffix to every mnemonic."""
        declared = []
        for suffix, value in suffixes.items():
            for instruction in family.instructions:
                variant = Instruction(instruction.name + suffix, instruction.effect, instruction.form,
                                      instruction.operands, {**instruction.selectors, selector.name: value},
                                      instruction.body)
                self.instructions.append(variant)
                declared.append(variant)
        return declared

    def bypass_pending_readers(self, register_file, *mnemonics):
        """These writes may overwrite registers that earlier instructions are still reading."""
        for mnemonic in mnemonics:
            self.bypass.setdefault(mnemonic, set()).add(register_file)

    def __getitem__(self, name):
        """The instruction a mapping binds."""
        return {instruction.name: instruction for instruction in self.instructions}[name]

    def build(self):
        rows = [instruction.record(priority, self.bypass.get(instruction.name, ()))
                for priority, instruction in enumerate(self.instructions)]
        validate_modes(rows)
        return rows
