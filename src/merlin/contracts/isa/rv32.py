"""RV32 instruction families with register effects and custom selector layouts."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import overload

from ..indexed import Equation
from ..numerics.words import WordOp
from ..views import Record
from .collective import LocalBarrier
from .encoding import Padding, validate_modes
from .exchange import Exchange, LaneRead
from .fields import OperandField, bits
from .issue_rules import IssueRules
from .lane_memory import LaneAddress, LaneFence, LaneLoad, LaneTransfer
from .lane_ops import LaneEquation, MaskOp, PortEffect, RegisterPorts, WarpOp
from .operands import Registers, Tile, TileWrite, Value, behavior
from .vector_memory import StripTransfer
from .vector_ops import LaneWrite, MapLanes, Operation, SetLength

XLEN = 32
ParallelEffect = SetLength | MapLanes | StripTransfer | LaneTransfer | LaneFence | LocalBarrier | WarpOp | Exchange | Equation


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

    def slot(self, name: str | None = None) -> OperandField:
        """Reuse the bit range for a non-register field, without the register file's index limits."""
        return OperandField(self.name if name is None else name, self.field.offset, self.field.bit_width)

    def __add__(self, offset: SignedOperand) -> LaneAddress:
        """A lane address uses a base register and a signed displacement."""
        if self.access != "read" or not isinstance(offset, SignedOperand) or offset.step != 1:
            raise ValueError("expected a readable base and signed byte displacement")
        return LaneAddress(self, offset)

    def write(self, value: LaneLoad | LaneRead) -> PortEffect:
        if self.access != "write":
            raise ValueError("expected a writable destination")
        if isinstance(value, LaneRead):
            return PortEffect(value.bind(), (self, *value.sources))
        return PortEffect(value.transfer, (self, value.address.base, value.address.offset))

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
    count: int | None = None

    def __post_init__(self) -> None:
        if self.count is not None and (type(self.count) is not int or self.count < 1):
            raise ValueError("expected a positive architectural register count")

    @property
    def storage(self) -> Registers:
        if self.holds is None:
            raise ValueError(f"{self.register_file} has no declared storage")
        return self.holds

    def lockstep_reads(self, commands: Commands, *, banks: int, broadcast: bool = False) -> Record:
        """One read per interleaved bank per beat. Each source advances one register per beat."""
        return {"file": self.register_file, "commands": list(commands.selectors),
                "banks": banks, "broadcast": broadcast}

    def _operand(self, access: str, high: int, low: int | None, name: str | None) -> RegisterOperand:
        field = bits(name or self.name or self.register_file, high, low, unit=self.register_file)
        if self.count is not None:
            if self.count > 1 << field.bit_width:
                raise ValueError(f"{field.name}: register bank exceeds the index field")
            field = replace(field, maximum=self.count - 1)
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
    """A RISC-V opcode and operand layout. Instruction width is independent of register width."""
    opcode: int
    operands: tuple[Operand, ...] = ()
    selectors: tuple[OperandField, ...] = ()
    fixed: tuple[tuple[str, int], ...] = ()
    width: int = XLEN

    def __post_init__(self) -> None:
        if type(self.width) is not int or not 8 <= self.width <= 128 or self.width % 8:
            raise ValueError("expected a byte-aligned instruction width")

    def with_operands(self, *operands: Operand) -> InstructionForm:
        return replace(self, operands=operands)

    def table(self, **rows: tuple[int, ...]) -> Commands:
        """Each row supplies all free selectors in field order, including repeated values."""
        fixed = dict(self.fixed)
        names = [field.name for field in self.selectors if field.name not in fixed]
        if not names or len(set(names)) != len(names):
            raise ValueError("expected distinct selectors for the table")
        cases = {name: Match(**dict(zip(names, values, strict=True))) for name, values in rows.items()}
        return Commands.cases(self, **cases)

    def select(self, **values: int) -> Commands:
        """Fix any common selectors and use the remaining field for the mnemonics."""
        fixed = dict(self.fixed)
        if len(fixed) != len(self.fixed) or fixed.keys() & values.keys():
            raise ValueError("cannot override a fixed selector")
        for field in self.selectors:
            if field.name in values:
                fixed[field.name] = values.pop(field.name)
        remaining = [field.name for field in self.selectors if field.name not in fixed]
        if len(remaining) != 1 or not values:
            raise ValueError("leave one selector and supply at least one instruction")
        selector, = remaining
        form = replace(self, fixed=tuple(fixed.items()))
        return Commands.cases(form, **{name: Match(**{selector: code}) for name, code in values.items()})

    def word(self, values: dict[str, int]) -> tuple[int, int]:
        """Mask and match for the given selector values, plus the opcode and fixed selectors.

        `word` fixes the entire encoding. `opcode` replaces the form's opcode for one instruction.
        """
        values = dict(values)
        if "word" in values:
            if len(values) != 1 or self.fixed or self.operands:
                raise ValueError("a complete word cannot also specify fields")
            return (1 << self.width) - 1, values["word"]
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
            if word < 0 or word >= 1 << form.width or not name.isidentifier():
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


class Format:
    """An instruction layout with one variable selector after fixing a subfamily."""

    def __init__(self, opcode: int, operands: tuple[Operand, ...], **selectors: OperandField) -> None:
        if not selectors or any(key != field.name for key, field in selectors.items()):
            raise ValueError("selector names must match their fields")
        self.word = InstructionForm(opcode, operands, tuple(selectors.values()))

    def select(self, **values: int) -> Commands:
        return self.word.select(**values)


class RV32Arithmetic:
    """Standard register and immediate integer operations in decode order."""
    alu = Commands(RV32I.alu, {
        name: {"funct3": f3, "funct7": f7} for name, f3, f7 in (
            ("ADD", 0, 0x00), ("SUB", 0, 0x20), ("SLL", 1, 0x00), ("SLT", 2, 0x00),
            ("SLTU", 3, 0x00), ("XOR", 4, 0x00), ("SRL", 5, 0x00), ("SRA", 5, 0x20),
            ("OR", 6, 0x00), ("AND", 7, 0x00),
        )
    })
    immediate_ops = MappingProxyType({
        "ADDI": "ADD", "SLTI": "SLT", "SLTIU": "SLTU", "XORI": "XOR", "ORI": "OR", "ANDI": "AND",
    })
    shift_ops = MappingProxyType({"SLLI": "SLL", "SRLI": "SRL", "SRAI": "SRA"})
    immediate = alu.derive(RV32I.immediate_alu, "funct3", **immediate_ops)
    shift = alu.derive(RV32I.shift, "funct3", "funct7", **shift_ops)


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
    mask_op: MaskOp | None = None
    parallel: ParallelEffect | None = None

    def record(self, priority: int, bypass: Collection[str] = ()) -> Record:
        mask, match = self.form.word(self.selectors)
        row: Record = {
            "id": self.name, "priority": priority, "encoding": "word", "width": self.form.width, "mask": mask, "match": match,
            "operands": [field for operand in self.operands for field in operand.fields()],
            "operand_domains": [domain for operand in self.operands for domain in operand.domains()],
            "effect": self.effect,
        }
        if self.mask_op is not None:
            row["mask_control"] = self.mask_op.name.lower()
        if isinstance(self.parallel, LocalBarrier):
            row["local_barrier"] = self.parallel.record()
        elif isinstance(self.parallel, WarpOp):
            row["warp_operation"] = self.parallel.name.lower()
        elif isinstance(self.parallel, LaneFence):
            row["lane_fence"] = self.parallel.record()
        elif isinstance(self.parallel, LaneTransfer):
            row["lane_transfer"] = self.parallel.record()
        elif isinstance(self.parallel, Exchange):
            row["lane_exchange"] = self.parallel.record()
        elif isinstance(self.parallel, Equation):
            row["register_equation"] = self.parallel.record()
        elif isinstance(self.parallel, StripTransfer):
            row["vector_transfer"] = self.parallel.record()
        elif self.parallel is not None:
            row["vector_operation"] = self.parallel.record()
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

    def instruction(self, operands: tuple[Operand, ...] | None = None) -> Callable[[Callable[..., None]], Instruction]:
        """Use the function name as the mnemonic for a stateful instruction."""
        def declare(body: Callable[..., None]) -> Instruction:
            if body.__name__ not in self.encoding.selectors:
                raise ValueError(f"no instruction named {body.__name__} in this encoding")
            return self(body.__name__, operands=operands)(body)

        return declare

    @overload
    def __call__(self, mnemonic: str, effect: None = None, *, operands: tuple[Operand, ...] | None = None
                 ) -> Callable[[Callable[..., None]], Instruction]: ...

    @overload
    def __call__(self, mnemonic: str, effect: str | MaskOp | ParallelEffect, *, body: Callable[..., None] | None = None,
                 operands: tuple[Operand, ...] | None = None) -> Instruction: ...

    def __call__(self, mnemonic: str, effect: str | MaskOp | ParallelEffect | None = None, *, body: Callable[..., None] | None = None,
                 operands: tuple[Operand, ...] | None = None) -> Instruction | Callable[[Callable[..., None]], Instruction]:
        """Declare an instruction. Without an effect, the function below it says what it does."""
        if effect is None:
            def declare(function: Callable[..., None]) -> Instruction:
                if not function.__doc__:
                    raise ValueError(f"{mnemonic}: describe the instruction effect")
                return self(mnemonic, function.__doc__, body=function, operands=operands)
            return declare
        mask_op = effect if isinstance(effect, MaskOp) else None
        if isinstance(effect, ParallelEffect):
            parallel = effect
            if isinstance(effect, Equation):
                args = ", ".join(t.name for t in effect.inputs)
                dest = effect.output.tensor
                description = f"{dest.name} = {effect.op}({args}) [{dest.dtype}, {effect.numerical_policy}]"
            else:
                description = effect.description
        else:
            parallel = None
            description = effect.value if isinstance(effect, MaskOp) else effect
        description = f"{description} {self.note}" if self.note else description
        form = self.encoding.form
        instruction = Instruction(mnemonic, description, form, form.operands if operands is None else operands,
                                  self.encoding.selectors[mnemonic].copy(), body, mask_op, parallel)
        self.instructions.append(instruction)
        if self.catalog is not None:
            self.catalog.append(instruction)
        return instruction


def _equations(table: type, layouts: tuple[Commands, ...]) -> Iterator[tuple[str, object, Commands]]:
    entries = {key: value for key, value in vars(table).items() if not key.startswith("_")}
    codes = {name: layout for layout in layouts for name in layout.selectors}
    if len(codes) != sum(len(layout.selectors) for layout in layouts):
        raise ValueError("duplicate mnemonic across layouts")
    if not entries or entries.keys() != codes.keys():
        raise ValueError(f"unmatched equations or encodings: {sorted(entries.keys() ^ codes.keys())}")
    for name, value in entries.items():
        yield name, value, codes[name]


def _tile_ports(name: str, write: TileWrite, ports: tuple[Operand, ...]) -> None:
    """Check direct register order, including immediates and retained settings indexed by a port."""
    fields = {port.name: port for port in ports}
    direct = []
    indirect = set()
    for source in write.value.reads:
        if isinstance(source, Tile):
            direct.append(source)
            continue
        if not isinstance(source, Value):
            raise TypeError(f"{name}: expected a tile, immediate or retained setting")
        match source.node:
            case ["this", str(key)] if isinstance(fields.get(key), OperandField):
                indirect.add(key)
            case ["last", _, str(key), _] if isinstance((port := fields.get(key)), RegisterOperand) and port.access == "read":
                indirect.add(key)
            case _:
                raise ValueError(f"{name}: unknown scalar operand")
    tiles = (write.destination, *direct)
    registers = [p for p in ports if p.name not in indirect]
    if len(tiles) != len(registers) or len(fields) != len(ports):
        raise ValueError(f"{name}: tile operands disagree with the encoding")
    for index, (tile, port) in enumerate(zip(tiles, registers, strict=True)):
        access = "write" if index == 0 else "read"
        if (not isinstance(port, RegisterOperand) or port.access != access or tile.memory != port.register_file
                or not isinstance(tile.at, Value) or tile.at.node != ["this", port.name]):
            raise ValueError(f"{name}: wrong tile register or operand order")


class InstructionCatalog:
    """Instructions in first-match decode order."""

    def __init__(self) -> None:
        self.issue = IssueRules()
        self.instructions: list[Instruction] = []
        self.bypass: dict[str, set[str]] = {}

    def family(self, encoding: Commands, *, note: str | None = None, **effects: str) -> InstructionFamily:
        """Bind a complete list of descriptions in decode order, or return a registrar for bodies."""
        if effects and effects.keys() != encoding.selectors.keys():
            missing = sorted(effects.keys() ^ encoding.selectors.keys())
            raise ValueError(f"unmatched effects or encodings: {missing}")
        family = InstructionFamily(encoding, note=note, catalog=self.instructions)
        for name, description in effects.items():
            family(name, description)
        return family

    def vector_arithmetic(self, encoding: Commands, *, bypass: OperandField,
                          **functions: Operation | LaneWrite) -> None:
        """Require one explicit function per encoded vector operation."""
        if functions.keys() != encoding.selectors.keys():
            missing = sorted(functions.keys() ^ encoding.selectors.keys())
            raise ValueError(f"unmatched vector functions or encodings: {missing}")
        if bypass not in encoding.form.operands or bypass.width != 1:
            raise ValueError("expected a predicate bypass bit in the encoded operands")
        registers = tuple(port for port in encoding.form.operands if isinstance(port, RegisterOperand))
        operations = {
            name: value.bind(registers) if isinstance(value, LaneWrite) else value
            for name, value in functions.items()
        }
        family = self.family(encoding)
        for name, operation in operations.items():
            family(name, MapLanes(operation, bypass.name))

    def equations(self, table: type, *layouts: Commands, bypass: OperandField | None = None) -> None:
        """Bind a class of equations in declaration order. Each selector must occur once."""
        pending: list[Instruction] = []
        for name, value, layout in _equations(table, layouts):
            ports = layout.form.operands
            family = InstructionFamily(layout, catalog=pending)
            if isinstance(value, LaneWrite):
                if bypass is None or bypass not in ports or bypass.width != 1:
                    raise ValueError(f"{name}: expected an encoded predicate bypass bit")
                registers = tuple(p for p in ports if isinstance(p, RegisterOperand))
                family(name, MapLanes(value.bind(registers), bypass.name))
            elif isinstance(value, Equation):
                if bypass is not None:
                    raise ValueError(f"{name}: register equations have no predicate bypass")
                op = family(name, value)
                RegisterPorts.read(op.record(0)).check(value)
            elif isinstance(value, PortEffect):
                # A mask instruction may encode unused slots for an internal stack.
                expected = ports
                if isinstance(value.effect, MaskOp):
                    expected = tuple(p for p in ports if not isinstance(p, OperandField))
                if bypass is not None or (ports and expected != value.ports):
                    raise ValueError(f"{name}: equation disagrees with encoded operands")
                op = family(name, value.effect, operands=ports or value.ports)
                if isinstance(value.effect, WarpOp):
                    value.effect.read(op.record(0))
            elif isinstance(value, (LaneFence, WarpOp)):
                if bypass is not None:
                    raise ValueError(f"{name}: control instructions cannot bypass a predicate")
                priority = len(self.instructions) + len(pending)
                instruction = family(name, value)
                value.read(instruction.record(priority))
            else:
                raise TypeError(f"{name}: expected a register equation, port effect or control instruction")
        self.instructions.extend(pending)

    def tile_equations(
        self, table: type, *layouts: Commands, numerics: Mapping[str, Record],
        operands: Mapping[str, tuple[Operand, ...]] | None = None,
    ) -> dict[str, str]:
        """Bind typed writes in decode order and expose the operations for scheduling."""
        overrides = operands or {}
        pending: list[Instruction] = []
        operations: dict[str, str] = {}
        for name, value, layout in _equations(table, layouts):
            if not isinstance(value, TileWrite):
                raise TypeError(f"{name}: expected a tile write")
            ports = overrides.get(name, layout.form.operands)
            _tile_ports(name, value, ports)
            family = InstructionFamily(layout, catalog=pending)
            body = value.body(numerics.get(value.operation))
            family(name, value.description, body=body, operands=ports)
            operations[name] = value.operation
        if overrides.keys() - operations.keys():
            raise ValueError("operand override has no matching tile equation")
        self.instructions.extend(pending)
        return operations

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

    def lane_arithmetic(self, encoding: type[RV32Arithmetic], *, multiply: Commands | None = None) -> None:
        """Use the RV32 equations on each active thread, even in a wider instruction word."""
        self.integer_arithmetic(encoding)
        base = list(self.register_arithmetic)
        if multiply is not None:
            base.append(self.family(multiply)("MUL", "Low word of the integer product."))
        for family, names in ((base, {}), (self.immediate_arithmetic, encoding.immediate[1]),
                              (self.immediate_shifts, encoding.shift[1])):
            for inst in family:
                dst, lhs, rhs = (operand.name for operand in inst.operands)
                operation = WordOp(names.get(inst.name, inst.name).lower())
                self.issue.lanes(inst.name, LaneEquation(operation, dst, lhs, rhs))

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
                variant = replace(instruction, name=instruction.name + suffix,
                                  selectors={**instruction.selectors, selector.name: value})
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
