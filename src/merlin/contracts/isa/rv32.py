"""RV32 instruction families with register effects and custom selector layouts."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType

from ..indexed import Equation
from ..numerics.words import WordOp
from ..views import Record
from .collective import LocalBarrier
from .encoding import EFFECT_KEY, Padding, validate_modes
from .exchange import Exchange, LaneRead
from .fields import OperandField, bits
from .issue_rules import IssueRules, Wait
from .lane_memory import AccessBinding, LaneAddress, LaneFence, LaneLoad, LaneTransfer
from .lane_ops import LaneEquation, MaskOp, PortEffect, RegisterPorts, WarpOp
from .operands import Behavior, Registers, Tile, TileWrite, Value, bind_families, trace
from .vector_memory import StripTransfer
from .vector_ops import LaneExpression, MapLanes, SetLength

XLEN = 32
ParallelEffect = (SetLength | MapLanes | StripTransfer | LaneTransfer | LaneFence | LocalBarrier
                  | WarpOp | MaskOp | Exchange | Equation | LaneEquation)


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
Selector = int | tuple[int, *tuple[Operand, ...]]
Row = tuple[int, ...] | dict[str, int] | tuple[dict[str, int], *tuple[Operand, ...]]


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

    def table(self, **rows: Row) -> Commands:
        """Rows supply selectors in field order, or by name when the fields vary by instruction."""
        fixed = dict(self.fixed)
        names = [field.name for field in self.selectors if field.name not in fixed]
        if len(set(names)) != len(names):
            raise ValueError("expected distinct selectors for the table")
        codes, ports = {}, {}
        for name, row in rows.items():
            if isinstance(row, dict):
                codes[name] = row
            elif row and isinstance(row[0], dict):
                codes[name] = row[0]
                ports[name] = row[1:]
            else:
                codes[name] = dict(zip(names, row, strict=True))
        return Commands(self, codes, ports)

    def select(self, **values: Selector | dict[str, int]) -> Commands:
        """Fix any common selectors and use the remaining field for the mnemonics.

        A selector given as {suffix: value} repeats every instruction on another register bank.
        """
        fixed, variants = dict(self.fixed), None
        if len(fixed) != len(self.fixed) or fixed.keys() & values.keys():
            raise ValueError("cannot override a fixed selector")
        for selector in self.selectors:
            if selector.name in values:
                code = values.pop(selector.name)
                if isinstance(code, dict) and variants is None:
                    variants = selector, code
                elif type(code) is int:
                    fixed[selector.name] = code
                else:
                    raise ValueError("expected an integer fixed selector or one set of variants")
        remaining = [f.name for f in self.selectors if f.name not in fixed and (variants is None or f != variants[0])]
        codes = {name: code for name, code in values.items() if not isinstance(code, dict)}
        if len(remaining) != 1 or not codes or len(codes) != len(values):
            raise ValueError("leave one selector and supply at least one instruction")
        table = Commands.by(replace(self, fixed=tuple(fixed.items())), remaining[0], **codes)
        return replace(table, variants=variants)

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
    branches = MappingProxyType({"BEQ": 0, "BNE": 1, "BLT": 4, "BGE": 5, "BLTU": 6, "BGEU": 7})
    upper = InstructionForm(0x37, (rd, bits("upper_immediate", 31, 12, unit="raw_bits")))
    system = InstructionForm(0x73)
    fence = InstructionForm(0x0F, (), (funct3,))

    effects = MappingProxyType({
        "ADD": "Add modulo 2^32.", "SUB": "Subtract modulo 2^32.", "MUL": "Low word of the integer product.",
        "SLL": "Shift left by the low five bits.", "SLT": "Compare signed operands.", "SLTU": "Compare unsigned operands.",
        "XOR": "Bitwise exclusive or.", "OR": "Bitwise or.", "AND": "Bitwise and.",
        "SRL": "Logical shift right by the low five bits.", "SRA": "Arithmetic shift right by the low five bits.",
        "BEQ": "Branch if equal.", "BNE": "Branch if unequal.",
        "BLT": "Signed less than.", "BGE": "Signed greater than or equal.",
        "BLTU": "Unsigned less than.", "BGEU": "Unsigned greater than or equal.",
        "JAL": "Jump relative and link.", "JALR": "Jump indirect and link.",
        "LUI": "Load the upper immediate.", "AUIPC": "Add the upper immediate to the word PC.",
        "CSRRW": "Read then replace.", "CSRRS": "Read then set bits.", "CSRRC": "Read then clear bits.",
        "LB": "Load signed byte.", "LH": "Load signed halfword.", "LW": "Load word.",
        "LBU": "Load unsigned byte.", "LHU": "Load unsigned halfword.",
        "SB": "Store byte.", "SH": "Store halfword.", "SW": "Store word.",
    })

    @classmethod
    def loads(cls, offset: SignedOperand, **extra: Selector) -> Commands:
        """RV32I loads with the declared displacement units and optional additional selectors."""
        form = InstructionForm(0x03, (cls.rd, cls.rs1, offset), (cls.funct3,))
        return form.select(LB=0, LH=1, LW=2, LBU=4, LHU=5, **extra)

    @classmethod
    def stores(cls, offset: SignedOperand) -> Commands:
        form = InstructionForm(0x23, (cls.rs1, cls.rs2, offset), (cls.funct3,))
        return form.select(SB=0, SH=1, SW=2)


@dataclass(frozen=True)
class Commands:
    """One word layout and the selector values fixed by each mnemonic."""
    form: InstructionForm
    selectors: dict[str, dict[str, int]]
    operands: dict[str, tuple[Operand, ...]] = field(default_factory=dict)
    derived: dict[str, str] = field(default_factory=dict)
    variants: tuple[OperandField, dict[str, int]] | None = None

    def ports(self, name: str) -> tuple[Operand, ...]:
        return self.operands.get(name, self.form.operands)

    def members(self, instructions: Mapping[str, Instruction]) -> Iterator[Instruction]:
        """Resolve this exact layout against an issued group, including per-word operand order."""
        for name, codes in self.selectors.items():
            op = instructions.get(name)
            if op is None or op.form != self.form or op.selectors != codes or op.operands != self.ports(name):
                raise ValueError(f"{name}: instruction does not match this encoding")
            yield op

    def __post_init__(self) -> None:
        """Check widths and disjoint encodings for every table, including derived layouts."""
        if not self.selectors:
            raise ValueError("expected at least one instruction")
        for name, ports in self.operands.items():
            if name not in self.selectors or not all(isinstance(p, Operand) for p in ports):
                raise ValueError(f"{name}: expected a matching encoding and typed operands")
        if self.variants is not None:
            selector, suffixes = self.variants
            if (selector not in self.form.selectors or selector.name in dict(self.form.fixed)
                    or any(selector.name in codes for codes in self.selectors.values())):
                raise ValueError("expected a free variant selector")
            if (not suffixes or len(set(suffixes.values())) != len(suffixes)
                    or any(not selector.accepts(i, xlen=self.form.width) for i in suffixes.values())):
                raise ValueError("expected distinct instruction variants within the selector width")
        words: list[tuple[int, int]] = []
        for name, values in self.selectors.items():
            if not values or any(type(value) is not int for value in values.values()):
                raise ValueError("expected explicit integer selectors")
            mask, word = self.form.word(values)
            if word < 0 or word >= 1 << self.form.width or not name.isidentifier():
                raise ValueError(f"invalid instruction {name}")
            if any((word ^ other) & mask & bits == 0 for bits, other in words):
                raise ValueError(f"overlapping instruction {name}")
            words.append((mask, word))

    @classmethod
    def by(cls, form: InstructionForm, selector: str, **values: Selector) -> Commands:
        """Each mnemonic gives its code and, when needed, its own operands in assembly order."""
        codes = {k: {selector: v[0] if isinstance(v, tuple) else v} for k, v in values.items()}
        return cls(form, codes, {k: v[1:] for k, v in values.items() if isinstance(v, tuple)})

    def derive(self, form: InstructionForm, *fields: str, **names: str) -> Commands:
        """Copy the selected fields from each base word to its immediate form."""
        return Commands(form, {name: {key: self.selectors[source][key] for key in fields}
                               for name, source in names.items()}, derived=names)


class RV32Arithmetic:
    """Standard register and immediate integer operations in decode order."""
    multiply: Commands | None = None
    alu = RV32I.alu.table(
        ADD=(0, 0), SUB=(0, 0x20), SLL=(1, 0), SLT=(2, 0), SLTU=(3, 0),
        XOR=(4, 0), SRL=(5, 0), SRA=(5, 0x20), OR=(6, 0), AND=(7, 0),
    )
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
    immediate_sources = MappingProxyType(RV32Arithmetic.immediate_ops | RV32Arithmetic.shift_ops | csr_literal.derived)


@dataclass(frozen=True)
class Instruction:
    name: str
    effect: str
    form: InstructionForm
    operands: tuple[Operand, ...]
    selectors: dict[str, int]
    body: Callable[..., None] | None = None  # the function that says what it does
    parallel: ParallelEffect | None = None

    @property
    def tile(self) -> TileWrite:
        if not isinstance(self.body, TileWrite):
            raise TypeError(f"{self.name} needs a single unconditional tile equation")
        return self.body

    @cached_property
    def behavior(self) -> Behavior:
        return trace(self.body) if self.body is not None else Behavior([], [])

    @property
    def move(self) -> tuple[Tile, Tile]:
        (case,) = self.behavior.cases
        op, reads, destination = case.result
        if op != "move" or case.tests or self.behavior.forbidden or len(reads) != 1 or not isinstance(reads[0], Tile):
            raise ValueError(f"{self.name} must be an unconditional move between tiles")
        return reads[0], destination

    @property
    def registers(self) -> tuple[RegisterOperand, ...]:
        return tuple(op for op in self.operands if isinstance(op, RegisterOperand))

    @property
    def lane_ports(self) -> RegisterPorts:
        """Bind the ordered register inputs and single result of a pointwise operation."""
        rule, ports = self.parallel, self.registers
        binding = RegisterPorts.bind(ports)
        if not binding.sources:
            raise ValueError(f"{self.name}: expected register inputs")
        others = tuple(p for p in self.operands if not isinstance(p, RegisterOperand))
        if isinstance(rule, MapLanes):
            if len(others) != 1 or not isinstance(others[0], OperandField):
                raise ValueError(f"{self.name}: expected a predicate bypass bit")
            rule.check(binding, others[0])
        elif others or (isinstance(rule, LaneEquation) and
                        (rule.left, rule.right, rule.destination) != (*binding.sources, binding.destination)):
            raise ValueError(f"{self.name}: expected only registers in source order")
        return binding

    def _displaced(self) -> tuple[tuple[RegisterOperand, ...], tuple[OperandField, ...]]:
        ports = self.registers
        parts: tuple[OperandField, ...] = ()
        if len(ports) != len(self.operands):
            offset, = (op for op in self.operands if not isinstance(op, RegisterOperand))
            if not isinstance(offset, SignedOperand) or not offset.parts or type(offset.step) is not int or offset.step != 1:
                raise ValueError(f"{self.name}: expected a signed byte displacement")
            parts = offset.parts
        names = [p.name for p in ports] + [f.name for f in parts]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}: expected distinct register and displacement fields")
        return ports, parts

    @property
    def lane_access(self) -> AccessBinding | None:
        return AccessBinding.bind(self.parallel, *self._displaced()) if isinstance(self.parallel, LaneTransfer) else None

    def record(self, priority: int, bypass: Collection[str] = ()) -> Record:
        mask, match = self.form.word(self.selectors)
        row: Record = {
            "id": self.name, "priority": priority, "encoding": "word", "width": self.form.width, "mask": mask, "match": match,
            "operands": [field for operand in self.operands for field in operand.fields()],
            "operand_domains": [domain for operand in self.operands for domain in operand.domains()],
            "effect": self.effect,
        }
        effect = self.parallel
        if isinstance(effect, Equation):
            row["register_equation"] = effect.record()
        elif effect is not None and not isinstance(effect, LaneEquation):
            row[EFFECT_KEY[type(effect)]] = effect.name.lower() if isinstance(effect, MaskOp | WarpOp) else effect.record()
        if self.body is not None:
            row |= self.behavior.record()
        row["fixed"] = self.selectors.copy()
        registers = [op.record() for op in self.registers]
        for register in registers:
            if register["register_file"] in bypass:
                register["wait_for_readers"] = False
        if registers:
            row["register_operands"] = registers
        # The word ABI lists fixed-width lane arithmetic after its register operands.
        if isinstance(effect, LaneEquation):
            row[EFFECT_KEY[LaneEquation]] = effect.record()
        return row


class InstructionFamily:
    """Instructions sharing one word layout. Calling the family declares the next one."""

    def __init__(self, encoding: Commands, *, note: str | None = None, catalog: list[Instruction] | None = None) -> None:
        self.encoding, self.note, self.catalog = encoding, note, catalog
        self.instructions: list[Instruction] = []

    def instruction(self, body: Callable[..., None]) -> Instruction:
        """Use the function name as the mnemonic for a stateful instruction."""
        if body.__name__ not in self.encoding.selectors:
            raise ValueError(f"no instruction named {body.__name__} in this encoding")
        if not body.__doc__:
            raise ValueError(f"{body.__name__}: describe the instruction effect")
        return self(body.__name__, body.__doc__, body=body)

    def __call__(self, mnemonic: str, effect: str | ParallelEffect, *, body: Callable[..., None] | None = None,
                 operands: tuple[Operand, ...] | None = None, lane: LaneEquation | None = None) -> Instruction:
        if isinstance(effect, Equation):
            args = ", ".join(t.name for t in effect.inputs)
            dest = effect.output.tensor
            description = f"{dest.name} = {effect.op}({args}) [{dest.dtype}, {effect.numerical_policy}]"
        elif isinstance(effect, MaskOp):
            description = effect.value
        else:
            description = effect if isinstance(effect, str) else effect.description
        if lane is not None and not isinstance(effect, str):
            raise ValueError("duplicate lane effect")
        parallel = lane if isinstance(effect, str) else effect
        description = f"{description} {self.note}" if self.note else description
        form = self.encoding.form
        instruction = Instruction(mnemonic, description, form, self.encoding.ports(mnemonic) if operands is None else operands,
                                  self.encoding.selectors[mnemonic].copy(), body, parallel)
        if isinstance(parallel, WarpOp | LaneFence):
            form.word(instruction.selectors)
            if isinstance(parallel, WarpOp):
                parallel.check(form.width, *instruction._displaced())
            else:
                parallel.check({p.name for p in instruction.operands}, bool(instruction.registers))
        self.instructions.append(instruction)
        if self.catalog is not None:
            self.catalog.append(instruction)
        return instruction


def _equations(tables: tuple[type, ...], layouts: tuple[Commands, ...]) -> Iterator[tuple[str, object, Commands]]:
    entries = {}
    for table in tables:
        for key, value in vars(table).items():
            if key.startswith("_"):
                continue
            if key in entries:
                raise ValueError(f"duplicate equation for {key}")
            entries[key] = value
    codes = {name: layout for layout in layouts for name in layout.selectors}
    if len(codes) != sum(len(layout.selectors) for layout in layouts):
        raise ValueError("duplicate mnemonic across layouts")
    if not entries or entries.keys() != codes.keys():
        raise ValueError(f"unmatched equations or encodings: {sorted(entries.keys() ^ codes.keys())}")
    for name, value in entries.items():
        yield name, value, codes[name]


def _tile_ports(name: str, write: TileWrite, ports: tuple[Operand, ...], selector: OperandField | None) -> str:
    """Check direct register order, including immediates and retained settings indexed by a port."""
    fields = {port.name: port for port in ports}
    direct = []
    indirect = set()
    for source in write.value.reads:
        if isinstance(source, Tile):
            direct.append(source)
            continue
        if type(source) is int:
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
    # Assembly may place the destination between the ordered sources.
    registers = [p for p in ports if p.name not in indirect and isinstance(p, RegisterOperand)]
    outputs = [p for p in registers if p.access != "read"]
    if (len(registers) + len(indirect) != len(ports) or len(fields) != len(ports)
            or len(outputs) != 1 or len(registers) != len(direct) + 1):
        raise ValueError(f"{name}: tile operands disagree with the encoding")
    if outputs[0].access != ("read_write" if write.destination.accumulate else "write"):
        raise ValueError(f"{name}: wrong destination access")
    sources = [p for p in registers if p.access == "read"]
    for tile, port in zip((write.destination, *direct), (*outputs, *sources), strict=True):
        if tile.memory != port.register_file or not isinstance(tile.at, Value) or tile.at.field() != port.name:
            raise ValueError(f"{name}: wrong tile register or operand order")
        if tile.copy is not None and (selector is None or not isinstance(tile.copy, Value) or tile.copy.field() != selector.name):
            raise ValueError(f"{name}: wrong register bank selector")
    if write.description is not None:
        return write.description
    if len(sources) != len(write.value.reads):
        return write.operation.replace("_", " ")
    args = ", ".join(port.name for port in sources)
    return f"{outputs[0].name} = {write.operation}({args})"


class InstructionCatalog:
    """Instructions in first-match decode order."""

    _encoding: type | None = None
    configuration: object
    mask: OperandField | None = None
    lane_bits: int | None = None

    def __init_subclass__(cls, *, encoding: type | None = None) -> None:
        super().__init_subclass__()
        if encoding is not None:
            cls._encoding = encoding

    def groups(self) -> tuple[type, ...]:
        """A configurable ISA can use the selected geometry to build its equation groups."""
        return tuple(v for k, v in vars(type(self)).items() if not k.startswith("_") and isinstance(v, type))

    def __init__(self, cfg: object | None = None) -> None:
        self.issue = IssueRules()
        self.instructions: list[Instruction] = []
        self.bypass: dict[str, set[str]] = {}
        enc = self._encoding
        self._declared: set[str] = set()
        if cfg is not None:
            default = getattr(self, "configuration", None)
            if enc is None or type(self).groups is InstructionCatalog.groups or not isinstance(cfg, type(default)):
                raise ValueError("expected the configuration of a parameterized instruction catalog")
            self.configuration = cfg
        if enc is None:
            return
        if bind_families(self, enc):
            if type(self).groups is not InstructionCatalog.groups:
                raise ValueError("instruction families and automatic equation groups cannot both own the same catalog")
            if not self.instructions:
                raise ValueError("expected at least one instruction")
            if missing := self._declared.difference(op.name for op in self.instructions):
                raise ValueError(f"missing instruction bodies for {sorted(missing)}")
            return

        # Bind every layout exactly once. Equations set decode priority, even
        # when several instruction groups share a selector word.
        fields = {k: v for base in reversed(enc.__mro__) for k, v in vars(base).items()}
        layouts = [v for v in fields.values() if isinstance(v, Commands)]
        if issubclass(enc, RV32Arithmetic):
            self.integer_arithmetic(enc, per_lane=True)
            for group in (enc.alu, enc.immediate, enc.shift):
                layouts.remove(group)
            if enc.multiply is not None:
                layouts.remove(enc.multiply)
        self.equations(self.groups(), *layouts)

    def family(self, encoding: Commands, *, note: str | None = None, **effects: str) -> InstructionFamily:
        """Bind a complete list of descriptions in decode order, or return a registrar for bodies."""
        if effects and effects.keys() != encoding.selectors.keys():
            missing = sorted(effects.keys() ^ encoding.selectors.keys())
            raise ValueError(f"unmatched effects or encodings: {missing}")
        self._declared.update(encoding.selectors)
        family = InstructionFamily(encoding, note=note, catalog=self.instructions)
        for name, description in effects.items():
            family(name, description)
        return family

    def equations(
        self, table: type | tuple[type, ...], *layouts: Commands, numerics: Mapping[str, Record] | None = None,
    ) -> tuple[Instruction, ...]:
        """Return the issued instructions in equation order, including expanded variants."""
        start = len(self.instructions)
        tables = table if isinstance(table, tuple) else (table,)
        pending: list[Instruction] = []
        variants = layouts[0].variants if layouts else None
        if any(layout.variants != variants for layout in layouts):
            raise ValueError("group equations by their variant selector")
        for name, value, layout in _equations(tables, layouts):
            ports = layout.ports(name)
            family = InstructionFamily(layout, catalog=pending)
            if isinstance(value, TileWrite):
                description = _tile_ports(name, value, ports, variants[0] if variants else None)
                body = value.bind((numerics or {}).get(value.operation))
                family(name, description, body=body)
            elif isinstance(value, Equation):
                op = family(name, value)
                op.lane_ports.check(value)
            elif isinstance(value, PortEffect):
                expected = ports
                expr = value.effect
                effect: str | ParallelEffect
                if isinstance(expr, LaneExpression) and self.lane_bits is not None:
                    if self.mask is not None or not isinstance(expr.operation, WordOp):
                        raise ValueError(f"{name}: expected fixed-width integer lanes without a vector mask")
                    dst, lhs, rhs = value.ports
                    effect = LaneEquation(expr.operation, dst.name, lhs.name, rhs.name, self.lane_bits)
                    # The destination can sit between the two sources in the word.
                    expected = tuple(sorted(ports, key=lambda port: port != dst))
                elif isinstance(expr, LaneExpression):
                    mask = self.mask
                    if mask is None or mask not in ports or mask.width != 1:
                        raise ValueError(f"{name}: expected an encoded predicate bypass bit")
                    expected = tuple(p for p in ports if p != mask)
                    effect = MapLanes(expr.operation, mask.name)
                else:
                    effect = expr
                    if isinstance(effect, MaskOp):
                        # A mask instruction may encode unused slots for an internal stack.
                        expected = tuple(p for p in ports if not isinstance(p, OperandField))
                if ports and expected != value.ports:
                    raise ValueError(f"{name}: equation disagrees with encoded operands or source order")
                family(name, effect, operands=ports or value.ports)
            elif isinstance(value, (LaneFence, WarpOp)):
                family(name, value)
            else:
                raise TypeError(f"{name}: expected a register equation, port effect or control instruction")
        if variants is None:
            self.instructions.extend(pending)
        else:
            selector, suffixes = variants
            for suffix, value in suffixes.items():
                for op in pending:
                    codes = {**op.selectors, selector.name: value}
                    self.instructions.append(replace(op, name=op.name + suffix, selectors=codes))
        return tuple(self.instructions[start:])

    def integer_arithmetic(self, encoding: type[RV32Arithmetic], *, per_lane: bool = False) -> None:
        """Apply the same RV32 arithmetic to each thread or to the scalar core."""
        for group in (encoding.alu, encoding.immediate, encoding.shift):
            self.riscv(group, per_lane=per_lane)
        if per_lane and encoding.multiply is not None:
            self.riscv(encoding.multiply, per_lane=True)

    def riscv(self, layout: Commands, *, note: str | None = None,
              per_lane: bool = False, extensions: Mapping[str, str] | None = None, **effects: str) -> list[Instruction]:
        """Use RV32 semantics for a group, excluding explicitly declared custom words."""
        custom = extensions or {}
        if custom.keys() & effects.keys() or (custom.keys() | effects.keys()) - layout.selectors.keys():
            raise ValueError("expected distinct encoded operations and extensions")
        group = self.family(layout, note=note)
        for name in layout.selectors:
            if name in custom:
                group(name, custom[name])
                continue
            op = layout.derived.get(name, name)
            if name != op and RV32Core.immediate_sources.get(name) != op:
                raise ValueError(f"{name}: invalid RV32 immediate operation")
            description = effects.get(name, RV32I.effects.get(op))
            if not description or op not in RV32I.effects and op not in ("FENCE", "ECALL", "EBREAK"):
                raise ValueError(f"{name}: expected a standard RV32 operation or an explicit extension")
            rule = None
            if per_lane:
                dst, lhs, rhs = (operand.name for operand in layout.ports(name))
                rule = LaneEquation(WordOp(op.lower()), dst, lhs, rhs)
            group(name, description, lane=rule)
        if not per_lane:
            self.issue.riscv(name for name in layout.selectors if name not in custom)
        return group.instructions

    def bypass_pending_readers(self, register_file: str, *mnemonics: str) -> None:
        """These writes may overwrite registers that earlier instructions are still reading."""
        for mnemonic in mnemonics:
            self.bypass.setdefault(mnemonic, set()).add(register_file)

    def __getitem__(self, name: str) -> Instruction:
        """The instruction a mapping binds."""
        return {instruction.name: instruction for instruction in self.instructions}[name]

    padding = Padding()

    def channel_wait(self, command: Instruction) -> Wait:
        rule = self.issue.waits.get(command.name)
        if rule is None or rule.command is not command or self[command.name] is not command:
            raise ValueError("expected a channel wait controller from the selected catalog")
        return rule

    @property
    def controllers(self) -> dict[str, Record]:
        return {name: self.channel_wait(wait.command).record() for name, wait in self.issue.waits.items()}

    def build(self) -> list[Record]:
        rows = [instruction.record(priority, self.bypass.get(instruction.name, ()))
                for priority, instruction in enumerate(self.instructions)]
        self.issue.apply(rows)
        self.padding.apply(rows)
        validate_modes(rows)
        if self.issue.waits:
            from .transitions import validate
            validate({"instructions": rows, "controllers": self.controllers})
        return rows
