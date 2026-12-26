"""Atlas instruction layouts grouped by the commands that use them."""

from dataclasses import dataclass, replace

from merlin.contracts.isa.operands import Registers

from .config import AtlasConfig

XLEN = 32
cfg = AtlasConfig()


@dataclass(frozen=True)
class OperandField:
    """One contiguous field of the instruction word."""
    name: str
    offset: int
    width: int
    unit: str | None = None
    step: int = 1

    @classmethod
    def bits(cls, name, high, low=None, *, unit=None):
        """Inclusive (high, low) bits. A single bit omits low."""
        low = high if low is None else low
        return cls(name, low, high - low + 1, unit)

    def renamed(self, name):
        return replace(self, name=name)

    def fields(self):
        extra = {"unit": self.unit} if self.unit else {}
        return [{"name": self.name, "offset": self.offset, "width": self.width, "step": self.step, **extra}]

    def domains(self):
        return []


bits = OperandField.bits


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
        """Name `span` consecutive registers starting at an `alignment` multiple. They hold one BF16 tile."""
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
    """A word layout: the opcode, the selector fields that tell its instructions apart, and the operands."""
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
            return 0xFFFFFFFF, values.pop("word")
        known = {field.name: field for field in self.selectors}
        mask, match = 0x7F, values.pop("opcode", self.opcode)
        for name, value in (*self.fixed, *values.items()):
            field = known[name]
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

    # Effects are shared by the register and immediate forms.
    register_arithmetic = (
        ("ADD", "Add modulo 2^32.", 0, 0x00), ("SUB", "Subtract modulo 2^32.", 0, 0x20),
        ("SLL", "Shift left by the low five bits.", 1, 0x00), ("SLT", "Compare signed operands.", 2, 0x00),
        ("SLTU", "Compare unsigned operands.", 3, 0x00), ("XOR", "Bitwise exclusive or.", 4, 0x00),
        ("SRL", "Logical shift right by the low five bits.", 5, 0x00),
        ("SRA", "Arithmetic shift right by the low five bits.", 5, 0x20),
        ("OR", "Bitwise or.", 6, 0x00), ("AND", "Bitwise and.", 7, 0x00),
    )
    immediate_alu_names = {"ADDI": "ADD", "SLTI": "SLT", "SLTIU": "SLTU", "XORI": "XOR", "ORI": "OR", "ANDI": "AND"}
    immediate_shift_names = {"SLLI": "SLL", "SRLI": "SRL", "SRAI": "SRA"}
    branches = (
        ("BEQ", "Branch if equal.", 0), ("BNE", "Branch if unequal.", 1),
        ("BLT", "Signed less than.", 4), ("BGE", "Signed greater than or equal.", 5),
        ("BLTU", "Unsigned less than.", 6), ("BGEU", "Unsigned greater than or equal.", 7),
    )


class MReg:
    """The vector LSU, MXUs and VPU address the same six-bit register fields."""
    bank = RegisterBankEncoding("mreg", holds=Registers(cfg.matrix_registers, cfg.tile, cfg.tile, "operand", wraps=True))
    destination = bank.write(12, 7, name="destination")
    source = bank.read(18, 13, name="source")
    second_source = bank.read(24, 19, name="source")


scale_register = RegisterBankEncoding("e8m0_scale_register", "scale_register")
scale_source = scale_register.read(17, 13)


class AtlasEncoding:
    class Scalar:
        alu, immediate, shift = RV32I.alu, RV32I.immediate_alu, RV32I.shift
        # Branch and jump offsets count instruction words on Atlas.
        branch_offset = signed("offset", *RV32I.branch_bits, unit="instruction_word")
        branch = RV32I.branch_word.with_operands(RV32I.rs1, RV32I.rs2, branch_offset)
        jump_relative = (RV32I.rd, signed("offset", *RV32I.jump_bits, unit="instruction_word"))
        jump_register = (RV32I.rd, RV32I.rs1, signed("offset", RV32I.imm, unit="instruction_word"))
        delay = (bits("cycles", 31, 20, unit="cycle"),)
        jump = RV32I.custom(0x6F, selectors=(RV32I.funct3,))
        upper = RV32I.upper
        # Bit 14 selects the five-bit literal source in place of rs1.
        csr_action = (bits("literal", 14), bits("action", 13, 12))
        csr_register = InstructionForm(0x73, (RV32I.rd, RV32I.rs1, RV32I.csr), csr_action, (("literal", 0),))
        csr_literal = InstructionForm(0x73, (RV32I.rd, bits("immediate", 19, 15, unit="raw_bits"), RV32I.csr),
                                      csr_action, (("literal", 1),))
        trap = RV32I.system
        fence = RV32I.fence

    class Memory:
        byte_offset = signed("offset", RV32I.imm, unit="vmem_byte")
        load = RV32I.load_word.with_operands(RV32I.rd, RV32I.rs1, byte_offset)
        store_offset = signed("offset", *RV32I.store_bits, unit="vmem_byte")
        store = RV32I.store_word.with_operands(RV32I.rs1, RV32I.rs2, store_offset)

        scale_dst = scale_register.write(11, 7)
        load_scale = (scale_dst, RV32I.rs1, byte_offset)
        scale_immediate = RV32I.load_word.with_operands(scale_dst, bits("scale_bits", 27, 20, unit="e8m0_bits"))

        vector_word = RV32I.custom(0x07, function=(14, 13))
        vector_offset = signed("offset", RV32I.imm, unit="vmem_word", step=32)
        load_vector = (MReg.destination, RV32I.rs1, vector_offset)
        store_vector = (MReg.destination.read_as("source"), RV32I.rs1, vector_offset)

    class DMA:
        # Bits 14:12 carry the channel, so funct3 never selects a transfer.
        transfer = RV32I.custom(0x7B, selectors=(RV32I.funct7,))
        control = RV32I.custom(0x7F, selectors=(RV32I.rd.field, RV32I.rs1.field, RV32I.imm), fixed={"rd": 0})
        channel = bits("channel", 14, 12, unit="dma_channel")
        size = RV32I.rs2.renamed("size_register")
        load = (RV32I.rd.read_as("local_address_register"), channel, RV32I.rs1.renamed("host_address_register"), size)
        store = (RV32I.rd.read_as("host_address_register"), channel, RV32I.rs1.renamed("local_address_register"), size)
        # The channel bits are ignored here. They stay a field so older words that set them still decode.
        set_base = (channel, RV32I.rs1.renamed("host_base_register"))
        wait = (channel,)

    class MXU:
        OP_PUSH_WEIGHT, OP_PUSH_FP8, OP_PUSH_BF16, OP_POP_FP8, OP_POP_BF16, OP_MATMUL, OP_MATMUL_ACC = range(7)
        engine = bits("engine", 25)
        command = RV32I.custom(0x77, selectors=(engine,), function=(31, 26))
        weights = RegisterBankEncoding("mxu_weight_slot", "weight_slot",
                                       holds=Registers(cfg.weight_slots, cfg.tile, cfg.tile, "operand"))
        accumulators = RegisterBankEncoding("mxu_accumulator_slot", "accumulator",
                                            holds=Registers(cfg.accumulators, cfg.tile, cfg.tile, "accumulator"))
        write_acc, read_acc = accumulators.write(7), accumulators.read(19)

        push_weight = (MReg.source, weights.write(7))
        push_fp8 = (MReg.source, write_acc)
        push_bf16 = (MReg.source.group(2), write_acc)  # MREG 63 pairs with 0
        pop_fp8 = (MReg.destination, scale_source, read_acc)
        pop_bf16 = (MReg.destination.group(2), read_acc)
        activation, weight = MReg.source.renamed("activation"), weights.read(19)
        matmul = (activation, write_acc, weight)
        matmul_accumulate = (activation, accumulators.update(7), weight)

    class VPU:
        command = RV32I.custom(0x57, selectors=(RV32I.funct7,))
        destination_pair = MReg.destination.group(2, alignment=2)
        source_pair = MReg.source.group(2, alignment=2)
        second_pair = MReg.second_source.group(2, alignment=2)
        unary = command.with_operands(destination_pair, source_pair)
        binary = command.with_operands(destination_pair, source_pair.renamed("lhs"), second_pair.renamed("rhs"))
        pack = (MReg.destination, scale_source, second_pair)
        unpack = (destination_pair, scale_source, MReg.second_source)

        immediate = bits("immediate", 31, 16, unit="bf16_bits")
        fill = RV32I.custom(0x5F, destination_pair, immediate, function=(15, 13))
        fill_single = (MReg.destination, immediate)

    transpose = RV32I.custom(0x6B, MReg.destination, MReg.source, selectors=(RV32I.funct7,))

# The register files that hold matrices.
STATE = {bank.register_file: bank.holds for bank in (MReg.bank, AtlasEncoding.MXU.weights, AtlasEncoding.MXU.accumulators)}
