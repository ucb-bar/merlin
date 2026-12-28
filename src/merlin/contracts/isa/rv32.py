"""RV32 instruction families with register effects and custom selector layouts."""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from typing import overload

from ..views import Record
from .encoding import Padding, validate_modes
from .fields import OperandField, bits
from .issue_rules import IssueRules
from .operands import Registers, behavior

XLEN = 32


@dataclass(frozen=True)
class SignedOperand:
    """A two's-complement value split across fields, listed from low to high bits."""
    name: str
    parts: tuple[OperandField, ...]
    unit: str = "integer"
    step: int = 1

    @classmethod
    def concat(cls, name: str, *parts: OperandField, unit: str = "integer", step: int = 1) -> SignedOperand:
        return cls(name, parts, unit, step)

    def fields(self) -> list[Record]:
        return [field for part in self.parts for field in part.fields()]

    def domains(self) -> list[Record]:
        half = 1 << (sum(part.bit_width for part in self.parts) - 1)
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
    def name(self) -> str:
        return self.field.name

    def renamed(self, name: str) -> RegisterOperand:
        return replace(self, field=self.field.renamed(name))

    def read_as(self, name: str) -> RegisterOperand:
        return replace(self.renamed(name), access="read")

    def group(self, span: int, *, alignment: int = 1) -> RegisterOperand:
        """Name `span` consecutive registers starting at an `alignment` multiple."""
        return replace(self, span=span, field=replace(self.field, step=alignment))

    def fields(self) -> list[Record]:
        return self.field.fields()

    def domains(self) -> list[Record]:
        return []

    def record(self) -> Record:
        return {"field": self.name, "register_file": self.register_file, "offset": self.field.offset,
                "width": self.field.width, "access": self.access, "span": self.span,
                "hardwired_zero": self.hardwired_zero, "wait_for_readers": self.wait_for_readers}


@dataclass(frozen=True)
class RegisterBankEncoding:
    register_file: str
    name: str | None = None
    hardwired_zero: bool = False
    holds: Registers | None = None

    @property
    def storage(self) -> Registers:
        if self.holds is None:
            raise ValueError(f"{self.register_file} has no declared storage")
        return self.holds

    def _operand(self, access: str, high: int, low: int | None, name: str | None) -> RegisterOperand:
        field = bits(name or self.name or self.register_file, high, low, unit=self.register_file)
        return RegisterOperand(field, self.register_file, access, hardwired_zero=self.hardwired_zero)

    def read(self, high: int, low: int | None = None, *, name: str | None = None) -> RegisterOperand:
        return self._operand("read", high, low, name)

    def write(self, high: int, low: int | None = None, *, name: str | None = None) -> RegisterOperand:
        return self._operand("write", high, low, name)

    def update(self, high: int, low: int | None = None, *, name: str | None = None) -> RegisterOperand:
        return self._operand("read_write", high, low, name)


Operand = OperandField | SignedOperand | RegisterOperand


@dataclass(frozen=True)
class InstructionForm:
    """A 32-bit instruction with a seven-bit opcode, selector fields and operands."""
    opcode: int
    operands: tuple[Operand, ...] = ()
    selectors: tuple[OperandField, ...] = ()
    fixed: tuple[tuple[str, int], ...] = ()

    def with_operands(self, *operands: Operand) -> InstructionForm:
        return replace(self, operands=operands)

    def word(self, values: dict[str, int]) -> tuple[int, int]:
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
            if mask & (((1 << field.bit_width) - 1) << field.offset):
                raise ValueError(f"overlapping selector {name}")
            if not 0 <= value < 1 << field.bit_width:
                raise ValueError(f"{name}={value} does not fit its field")
            mask |= ((1 << field.bit_width) - 1) << field.offset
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
    def custom(opcode: int, *operands: Operand, selectors: tuple[OperandField, ...] = (), function: tuple[int, int] | None = None,
               fixed: dict[str, int] | None = None) -> InstructionForm:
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


class Match:
    """Fixed selector values for one instruction with a nonuniform encoding."""

    def __init__(self, **values: int) -> None:
        if not values or any(type(value) is not int for value in values.values()):
            raise ValueError("expected explicit integer selectors")
        self.values = values


@dataclass(frozen=True)
class Commands:
    """One word layout and the selector values fixed by each mnemonic."""
    form: InstructionForm
    selectors: dict[str, dict[str, int]]

    @classmethod
    def cases(cls, form: InstructionForm, **commands: Match) -> Commands:
        """Check selector widths and reject overlapping instruction words in this group."""
        words: list[tuple[int, int]] = []
        for name, case in commands.items():
            mask, word = form.word(case.values)
            if word < 0 or word >= 1 << XLEN or not name.isidentifier():
                raise ValueError(f"invalid instruction {name}")
            if any((word ^ other) & mask & bits == 0 for bits, other in words):
                raise ValueError(f"overlapping instruction {name}")
            words.append((mask, word))
        if not commands:
            raise ValueError("expected at least one instruction")
        return cls(form, {key: dict(case.values) for key, case in commands.items()})

    @classmethod
    def by(cls, form: InstructionForm, selector: str, **values: int) -> Commands:
        """A single field selects the instruction."""
        return cls(form, {name: {selector: value} for name, value in values.items()})

    def derive(self, form: InstructionForm, *fields: str, **names: str) -> tuple[Commands, dict[str, str]]:
        """Copy the selected fields from each base word to its immediate form."""
        return Commands(form, {name: {key: self.selectors[source][key] for key in fields}
                               for name, source in names.items()}), names


class RV32Arithmetic:
    """Standard register and immediate integer operations in decode order."""
    alu = Commands(RV32I.alu, {
        name: {"funct3": f3, "funct7": f7} for name, f3, f7 in (
            ("ADD", 0, 0x00), ("SUB", 0, 0x20), ("SLL", 1, 0x00), ("SLT", 2, 0x00),
            ("SLTU", 3, 0x00), ("XOR", 4, 0x00), ("SRL", 5, 0x00), ("SRA", 5, 0x20),
            ("OR", 6, 0x00), ("AND", 7, 0x00),
        )
    })
    immediate = alu.derive(RV32I.immediate_alu, "funct3", ADDI="ADD", SLTI="SLT", SLTIU="SLTU",
                           XORI="XOR", ORI="OR", ANDI="AND")
    shift = alu.derive(RV32I.shift, "funct3", "funct7", SLLI="SLL", SRLI="SRL", SRAI="SRA")

class RV32Core(RV32Arithmetic):
    """Standard RV32 integer, upper immediate, fence, trap and Zicsr words."""

    upper = Commands.by(RV32I.upper, "opcode", LUI=0x37, AUIPC=0x17)
    trap = Commands.by(RV32I.system, "word", ECALL=0x00000073, EBREAK=0x00100073)
    fence = Commands.by(RV32I.fence, "funct3", FENCE=0)

    # Bit 14 selects the five-bit literal in place of rs1.
    csr_action = (bits("literal", 14), bits("action", 13, 12))
    csr_reg = InstructionForm(0x73, (RV32I.rd, RV32I.rs1, RV32I.csr), csr_action, (("literal", 0),))
    csr_imm = InstructionForm(
        0x73, (RV32I.rd, bits("immediate", 19, 15, unit="raw_bits"), RV32I.csr),
        csr_action, (("literal", 1),),
    )
    csr_register = Commands.by(csr_reg, "action", CSRRW=1, CSRRS=2, CSRRC=3)
    csr_literal = csr_register.derive(csr_imm, "action", CSRRWI="CSRRW", CSRRSI="CSRRS", CSRRCI="CSRRC")


@dataclass(frozen=True)
class Instruction:
    name: str
    effect: str
    form: InstructionForm
    operands: tuple[Operand, ...]
    selectors: dict[str, int]
    body: Callable[..., None] | None = None  # the function that says what it does

    def record(self, priority: int, bypass: Collection[str] = ()) -> Record:
        mask, match = self.form.word(self.selectors)
        row: Record = {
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

    def __init__(self, encoding: Commands, *, note: str | None = None, catalog: list[Instruction] | None = None) -> None:
        self.encoding, self.note, self.catalog = encoding, note, catalog
        self.instructions: list[Instruction] = []

    @overload
    def __call__(self, mnemonic: str, effect: None = None, *, operands: tuple[Operand, ...] | None = None
                 ) -> Callable[[Callable[..., None]], Instruction]: ...

    @overload
    def __call__(self, mnemonic: str, effect: str, *, body: Callable[..., None] | None = None,
                 operands: tuple[Operand, ...] | None = None) -> Instruction: ...

    def __call__(self, mnemonic: str, effect: str | None = None, *, body: Callable[..., None] | None = None,
                 operands: tuple[Operand, ...] | None = None) -> Instruction | Callable[[Callable[..., None]], Instruction]:
        """Declare an instruction. Without an effect, the function below it says what it does."""
        if effect is None:
            def declare(function: Callable[..., None]) -> Instruction:
                if not function.__doc__:
                    raise ValueError(f"{mnemonic}: describe the instruction effect")
                return self(mnemonic, function.__doc__, body=function, operands=operands)
            return declare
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

    def __init__(self) -> None:
        self.issue = IssueRules()
        self.instructions: list[Instruction] = []
        self.bypass: dict[str, set[str]] = {}

    def family(self, encoding: Commands, *, note: str | None = None) -> InstructionFamily:
        return InstructionFamily(encoding, note=note, catalog=self.instructions)

    def integer_arithmetic(self, encoding: type[RV32Arithmetic]) -> None:
        """Expand the standard arithmetic subset without assuming a PC or a memory model."""
        alu = self.family(encoding.alu)
        alu("ADD", "Add modulo 2^32.")
        alu("SUB", "Subtract modulo 2^32.")
        alu("SLL", "Shift left by the low five bits.")
        alu("SLT", "Compare signed operands.")
        alu("SLTU", "Compare unsigned operands.")
        alu("XOR", "Bitwise exclusive or.")
        alu("SRL", "Logical shift right by the low five bits.")
        alu("SRA", "Arithmetic shift right by the low five bits.")
        alu("OR", "Bitwise or.")
        alu("AND", "Bitwise and.")

        self.register_arithmetic = alu.instructions
        self.immediate_arithmetic = self.derive(encoding.immediate, alu)
        self.immediate_shifts = self.derive(encoding.shift, alu)

    def derive(self, encoding: tuple[Commands, dict[str, str]], family: InstructionFamily) -> list[Instruction]:
        """Immediate forms reuse their register form's effect."""
        commands, names = encoding
        base = {instruction.name: instruction for instruction in family.instructions}
        derived = self.family(commands)
        for name, source in names.items():
            derived(name, base[source].effect)
        return derived.instructions

    def variants(self, family: InstructionFamily, selector: OperandField, **suffixes: int) -> list[Instruction]:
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

    def bypass_pending_readers(self, register_file: str, *mnemonics: str) -> None:
        """These writes may overwrite registers that earlier instructions are still reading."""
        for mnemonic in mnemonics:
            self.bypass.setdefault(mnemonic, set()).add(register_file)

    def __getitem__(self, name: str) -> Instruction:
        """The instruction a mapping binds."""
        return {instruction.name: instruction for instruction in self.instructions}[name]

    padding: Padding | None = None

    @property
    def controllers(self) -> dict[str, Record]:
        return dict(self.issue.controllers)

    def build(self) -> list[Record]:
        rows = [instruction.record(priority, self.bypass.get(instruction.name, ()))
                for priority, instruction in enumerate(self.instructions)]
        self.issue.apply(rows)
        if self.padding is not None:
            self.padding.apply(rows)
        validate_modes(rows)
        if self.controllers:
            from .transitions import validate
            validate({"instructions": rows, "controllers": self.controllers})
        return rows
