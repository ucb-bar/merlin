"""Atlas instruction encodings, operand domains and decode order.

Each family gives its fixed bits and default operands. Each row supplies
the varying selectors, effect, and any operand or equation overrides.
Operand fields give the low bit and width. The catalog below the families
defines first-match decode order. Each implementing block declares its guarded
state changes with @instruction.
"""

from dataclasses import replace

from spec import Bool, UInt, functional
from spec.intent.formats import InstructionFormat, OperandField
from spec.intent.isa import (
    RegisterOperand,
    InstructionForm,
    InstructionSet,
    InstructionVariants,
    SignedOperand,
    VariantEquation,
    instruction_names,
)
from spec.intent.isa import InstructionRow as Row

from .config import ByteAddress, WordAddress
from .nums import I32, U32, sign_extend, signed32

# region 1. Scalar word fields

# Opcode [6:0], funct3 [14:12], and funct7 [31:25].
OPCODE = OperandField("opcode", 0, 7)
FUNCT3 = OperandField("funct3", 12, 3)
FUNCT7 = OperandField("funct7", 25, 7)
SCALAR_WORD = InstructionFormat(32, (OPCODE, FUNCT3, FUNCT7))
RD = RegisterOperand("rd", 7, 5, unit="scalar_register", access="write", hardwired_zero=True)
RS1 = RegisterOperand("rs1", 15, 5, unit="scalar_register", access="read", hardwired_zero=True)
RS2 = RegisterOperand("rs2", 20, 5, unit="scalar_register", access="read", hardwired_zero=True)
I_IMMEDIATE = OperandField("immediate", 20, 12)
RD_SHIFT, RS1_SHIFT, RS2_SHIFT = RD.offset, RS1.offset, RS2.offset
SCALAR_REGISTERS = 1 << RD.width
SCALAR_REGISTER_MASK = SCALAR_REGISTERS - 1
ZERO_REGISTER = 0
FUNCT3_SHIFT, FUNCT3_MASK = FUNCT3.offset, (1 << FUNCT3.width) - 1
FUNCT7_SHIFT, FUNCT7_MASK = FUNCT7.offset, (1 << FUNCT7.width) - 1
IMM_I, IMM_S, IMM_B, IMM_U, IMM_J, IMM_Z, IMM_VLS = range(7)
ImmediateFormat = UInt(3)

# endregion

# region 2. Scalar arithmetic

SCALAR_ALU_VALUE = "atlas.scalar.alu"
_SCALAR_ALU = InstructionForm(SCALAR_WORD, equations=(SCALAR_ALU_VALUE,))

# Results are 32 bits. Writes to x0 are discarded.
REGISTER_ARITHMETIC = replace(_SCALAR_ALU, fixed={"opcode": 0x33}, operands=(RD, RS1, RS2)).table(
    ("funct3", "funct7"),
    Row("ADD", (0b000, 0x00), "Add the operands modulo 2^32 and write rd."),
    Row("SUB", (0b000, 0x20), "Subtract rs2 from rs1 modulo 2^32 and write rd."),
    Row("SLL", (0b001, 0x00), "Shift rs1 left by the low five bits of the shift operand and write rd."),
    Row("SLT", (0b010, 0x00),
        "Compare the operands as signed integers and write 1 if lhs < rhs, otherwise 0.",
    ),
    Row("SLTU", (0b011, 0x00),
        "Compare the operands as unsigned integers and write 1 if lhs < rhs, otherwise 0.",
    ),
    Row("XOR", (0b100, 0x00), "Write the bitwise XOR of the operands to rd."),
    Row("SRL", (0b101, 0x00), "Shift rs1 right with zero fill by the low five shift bits and write rd."),
    Row("SRA", (0b101, 0x20), "Shift rs1 right with sign fill by the low five shift bits and write rd."),
    Row("OR", (0b110, 0x00), "Write the bitwise OR of the operands to rd."),
    Row("AND", (0b111, 0x00), "Write the bitwise AND of the operands to rd."),
)

# Immediate forms use their own opcode and inherit the register forms' function bits.
IMMEDIATE_ARITHMETIC = replace(
    _SCALAR_ALU, fixed={"opcode": 0x13},
    operands=(RD, RS1, SignedOperand("immediate", (I_IMMEDIATE,), "integer")),
).variants_of(
    REGISTER_ARITHMETIC, inherit=("funct3",),
    ADDI="ADD", SLTI="SLT", SLTIU="SLTU", XORI="XOR", ORI="OR", ANDI="AND",
)

IMMEDIATE_SHIFTS = replace(
    _SCALAR_ALU, fixed={"opcode": 0x13},
    operands=(RD, RS1, OperandField("shift", 20, 5, unit="shift_bit")),
).variants_of(
    REGISTER_ARITHMETIC, inherit=("funct3", "funct7"),
    SLLI="SLL", SRLI="SRL", SRAI="SRA",
)

UPPER_IMMEDIATES = replace(
    _SCALAR_ALU, immediate_format=IMM_U,
    operands=(RD, OperandField("upper_immediate", 12, 20, unit="raw_bits")),
).table(
    "opcode",
    Row("LUI", 0x37, "Write the expanded upper immediate to rd."),
    Row("AUIPC", 0x17, "Add the expanded upper immediate to the instruction word address and write rd."),
)

# endregion

# region 3. Branches, jumps, and delay

BRANCH_PREDICATE = "atlas.control.branch_taken"
CONTROL_TARGET = "atlas.control.target"
JUMP_LINK = "atlas.control.jump_link"
CONTROL_DELAY_COUNT = "atlas.control.delay_count"
CONTROL_DELAY_NEXT = "atlas.control.delay_next"
CONTROL_CAN_ISSUE = "atlas.control.can_issue"
CONTROL_TERMINATE = "atlas.control.terminates_on_decode"
CONTROL_HALT_REASON = "atlas.control.halt_reason_after"

# Taken redirects execute one delay slot. A branch or jump there is illegal.
# Split offset slices are listed from least to most significant.
_BRANCH_OFFSET = SignedOperand("offset", (
    OperandField("immediate_4_1", 8, 4),
    OperandField("immediate_10_5", 25, 6),
    OperandField("immediate_11", 7, 1),
    OperandField("immediate_12", 31, 1),
), "instruction_word")
_JUMP_OFFSET = SignedOperand("offset", (
    OperandField("immediate_10_1", 21, 10),
    OperandField("immediate_11", 20, 1),
    OperandField("immediate_19_12", 12, 8),
    OperandField("immediate_20", 31, 1),
), "instruction_word")

BRANCHES = InstructionForm(
    SCALAR_WORD, fixed={"opcode": 0x63},
    operands=(RS1, RS2, _BRANCH_OFFSET),
    immediate_format=IMM_B,
    equations=(BRANCH_PREDICATE, CONTROL_TARGET),
    effect_prefix="Redirect to the relative target if ",
).table(
    "funct3",
    Row("BEQ", 0b000, "rs1 equals rs2."),
    Row("BNE", 0b001, "rs1 differs from rs2."),
    Row("BLT", 0b100, "signed rs1 is less than signed rs2."),
    Row("BGE", 0b101, "signed rs1 is at least signed rs2."),
    Row("BLTU", 0b110, "unsigned rs1 is less than unsigned rs2."),
    Row("BGEU", 0b111, "unsigned rs1 is at least unsigned rs2."),
)

JUMPS_AND_DELAY = InstructionForm(SCALAR_WORD).table(
    ("opcode", "funct3"),
    Row("JAL", (0x6f, None),
        "Redirect to the relative target and write the current word PC plus one to rd.",
        equations=(CONTROL_TARGET, JUMP_LINK),
        operands=(RD, _JUMP_OFFSET),
        immediate_format=IMM_J,
    ),
    Row("JALR", (0x67, 0),
        "Redirect to rs1 plus the signed word offset and write the current word PC plus one to rd.",
        equations=(CONTROL_TARGET, JUMP_LINK),
        operands=(RD, RS1, SignedOperand("offset", (I_IMMEDIATE,), "instruction_word")),
    ),
    Row("DELAY", (0x67, 1),
        "Load the unsigned 12-bit delay counter and pause subsequent scalar issue while it counts down. "
        "A halt or host restart clears the counter.",
        equations=(CONTROL_DELAY_COUNT, CONTROL_DELAY_NEXT, CONTROL_CAN_ISSUE),
        operands=(OperandField("cycles", 20, 12, unit="cycle"),),
    ),
)

# endregion

# region 4. Control and status registers, halt, and fence

CSR = OperandField("csr", 20, 12, unit="csr_index")
CSR_SHIFT, CSR_MASK = CSR.offset, (1 << CSR.width) - 1
CSR_BYTE_OFFSET = "atlas.csr.byte_offset"
CSR_STATUS_WORD = "atlas.csr.status_word"
CSR_IMMEDIATE = "atlas.csr.immediate_operand"
CSR_WRITABLE = "atlas.csr.writable"
CSR_REPLACE = "atlas.csr.replace"
CSR_SET = "atlas.csr.set_bits"
CSR_CLEAR = "atlas.csr.clear_bits"
_CSR_READ_WRITE = (CSR_BYTE_OFFSET, CSR_WRITABLE, CSR_STATUS_WORD)
_CSR_EFFECT = (
    " Read the old value into rd unless rd is x0. Status and illegal PC are "
    "read-only. Unrecognized CSR numbers alias the cycle counter. "
    "Immediate forms zero-extend the 5-bit operand."
)
_CSR_IMMEDIATE_FIELD = OperandField("immediate", 15, 5, unit="raw_bits")

# Opcode 0x73. Bits [13:12] select the action and bit 14 selects a literal.
_CSR_WORD = InstructionFormat(32, (
    OPCODE, OperandField("action", 12, 2), OperandField("literal", 14, 1),
))
CSR_REGISTER = InstructionForm(
    _CSR_WORD, (RD, RS1, CSR), fixed={"opcode": 0x73, "literal": 0},
    equations=_CSR_READ_WRITE, effect_suffix=_CSR_EFFECT,
).table(
    "action",
    Row("CSRRW", 1, "Replace the addressed writable CSR with the operand.", equations=CSR_REPLACE),
    Row("CSRRS", 2,
        "Set writable CSR bits selected by the operand. A zero operand still writes the old value back.",
        equations=CSR_SET,
    ),
    Row("CSRRC", 3,
        "Clear writable CSR bits selected by the operand. A zero operand still writes the old value "
        "back.",
        equations=CSR_CLEAR,
    ),
)

CSR_IMMEDIATE_OPERAND = InstructionForm(
    _CSR_WORD, (RD, _CSR_IMMEDIATE_FIELD, CSR), fixed={"opcode": 0x73, "literal": 1},
    immediate_format=IMM_Z, equations=(*_CSR_READ_WRITE, CSR_IMMEDIATE),
).variants_of(
    CSR_REGISTER, inherit=("action",), CSRRWI="CSRRW", CSRRSI="CSRRS", CSRRCI="CSRRC",
)

# Trap encodings fix all 32 bits. Fence fixes opcode and funct3.
_TRAP_WORD = InstructionFormat(32, (OperandField("word", 0, 32),))
TRAPS = InstructionForm(
    _TRAP_WORD, equations=(CONTROL_TERMINATE, CONTROL_HALT_REASON, CSR_STATUS_WORD),
).table(
    "word",
    Row("ECALL", 0x00000073, "Halt on decode and report reason 2 to the host without retiring."),
    Row("EBREAK", 0x00100073, "Halt on decode and report reason 3 to the host without retiring."),
)
FENCES = InstructionForm(
    SCALAR_WORD, fixed={"opcode": 0x0f}, equations=(CONTROL_CAN_ISSUE,),
).table("funct3", Row("FENCE", 0, "Retire as a scalar instruction without draining other engines."))

# endregion

# region 5. Vector memory loads and stores

SCALAR_VMEM_ADDRESS = "atlas.vmem.scalar_byte_address"
SCALAR_VMEM_IN_RANGE = "atlas.vmem.scalar_address_in_range"
LOAD_SIGNED_BYTE = "atlas.vmem.signed_byte"
LOAD_SIGNED_HALFWORD = "atlas.vmem.signed_halfword"
LOAD_WORD = "atlas.vmem.word"
LOAD_UNSIGNED_BYTE = "atlas.vmem.unsigned_byte"
LOAD_UNSIGNED_HALFWORD = "atlas.vmem.unsigned_halfword"
STORE_BYTE = "atlas.vmem.store_byte"
STORE_HALFWORD = "atlas.vmem.store_halfword"
STORE_WORD = "atlas.vmem.store_word"
SCALE_BYTE = "atlas.scale.byte"
_SCALAR_VMEM_EFFECT = (
    " Add the signed byte displacement to rs1 and use the low 21 bits "
    "of that sum. The address must be below the implemented VMEM capacity."
)
_SCALAR_VMEM_EQUATIONS = (SCALAR_VMEM_ADDRESS, SCALAR_VMEM_IN_RANGE)
_SCALAR_LOAD_OFFSET = SignedOperand("offset", (I_IMMEDIATE,), "vmem_byte")

# Scalar VMEM addresses and displacements count bytes.
_SCALAR_LOAD = InstructionForm(
    SCALAR_WORD, (RD, RS1, _SCALAR_LOAD_OFFSET), fixed={"opcode": 0x03},
    equations=_SCALAR_VMEM_EQUATIONS, effect_suffix=_SCALAR_VMEM_EFFECT,
)
_SCALE_DESTINATION = RegisterOperand("scale_register", 7, 5, unit="e8m0_scale_register", access="write")
SCALE_REGISTERS = 1 << _SCALE_DESTINATION.width

SCALAR_LOADS = _SCALAR_LOAD.table(
    "funct3",
    Row("LB", 0, "Read the addressed byte and sign-extend it into rd.", equations=LOAD_SIGNED_BYTE),
    Row("LH", 1,
        "Read the aligned halfword containing the addressed byte and sign-extend it into rd.",
        equations=LOAD_SIGNED_HALFWORD,
    ),
    Row("LW", 2, "Read the word containing the addressed byte into rd.", equations=LOAD_WORD),
    Row("LBU", 4, "Read the addressed byte and zero-extend it into rd.", equations=LOAD_UNSIGNED_BYTE),
    Row("LHU", 5,
        "Read the aligned halfword containing the addressed byte and zero-extend it into rd.",
        equations=LOAD_UNSIGNED_HALFWORD,
    ),
    Row("SELD", 6,
        "Read the word containing the addressed byte and write its low eight bits to the scale "
        "register.",
        equations=(LOAD_WORD, SCALE_BYTE),
        operands=(_SCALE_DESTINATION, RS1, _SCALAR_LOAD_OFFSET),
    ),
)

IMMEDIATE_SCALES = InstructionForm(
    SCALAR_WORD, fixed={"opcode": 0x03}, equations=(SCALE_BYTE,),
    operands=(_SCALE_DESTINATION, OperandField("scale_bits", 20, 8, unit="e8m0_bits")),
).table(
    "funct3",
    Row("SELI", 7, "Write the low eight bits of the immediate to the scale register."),
)

_SCALAR_STORE_OFFSET = SignedOperand("offset", (
    OperandField("immediate_low", 7, 5),
    OperandField("immediate_high", 25, 7),
), "vmem_byte")
SCALAR_STORES = InstructionForm(
    SCALAR_WORD, fixed={"opcode": 0x23},
    operands=(RS1, RS2, _SCALAR_STORE_OFFSET),
    immediate_format=IMM_S,
    equations=_SCALAR_VMEM_EQUATIONS,
    effect_suffix=_SCALAR_VMEM_EFFECT,
).table(
    "funct3",
    Row("SB", 0, "Replace the addressed byte with the low byte of rs2.", equations=STORE_BYTE),
    Row("SH", 1,
        "Replace the aligned halfword containing the addressed byte with the low halfword of rs2.",
        equations=STORE_HALFWORD,
    ),
    Row("SW", 2, "Replace the word containing the addressed byte with rs2.", equations=STORE_WORD),
)

# Matrix register indices are six bits. Vector memory uses one matrix register.
VD_SHIFT, VS1_SHIFT, VS2_SHIFT = 7, 13, 19
REGISTER_BITS = 6
REGISTER_MASK = (1 << REGISTER_BITS) - 1
DESTINATION = RegisterOperand("destination", VD_SHIFT, REGISTER_BITS, unit="mreg", access="write")
SOURCE = RegisterOperand("source", VS1_SHIFT, REGISTER_BITS, unit="mreg", access="read")

# A vector displacement is a signed 12-bit count of 32-word blocks.
VECTOR_MEMORY_WORD = InstructionFormat(
    32, (OPCODE, OperandField("function", 13, 2))
)
VECTOR_OFFSET_SHIFT = 5
_VECTOR_OFFSET = SignedOperand("offset", (I_IMMEDIATE,), "vmem_word", step=1 << VECTOR_OFFSET_SHIFT)
VECTOR_VMEM_OFFSET = "atlas.vmem.vector_word_offset"
VECTOR_VMEM_LINE = "atlas.vmem.vector_base_line"
VECTOR_VMEM_IN_RANGE = "atlas.vmem.vector_line_in_range"
VECTOR_VMEM_ROW_LINE = "atlas.vmem.vector_row_line"
_VECTOR_VMEM_EQUATIONS = (
    VECTOR_VMEM_OFFSET,
    VECTOR_VMEM_LINE,
    VECTOR_VMEM_IN_RANGE,
    VECTOR_VMEM_ROW_LINE,
)
_VECTOR_VMEM_EFFECT = (
    " Add the signed displacement in units of 32 VMEM words to rs1. "
    "Use bits 18:3 of the sum as the starting line. The 32 lines must "
    "start on a 1 KiB boundary and lie within one VMEM bank."
)

VECTOR_MEMORY = InstructionForm(
    VECTOR_MEMORY_WORD, fixed={"opcode": 0x07}, immediate_format=IMM_VLS,
    equations=_VECTOR_VMEM_EQUATIONS,
    effect_suffix=_VECTOR_VMEM_EFFECT,
).table(
    "function",
    Row("VLOAD", 0,
        "Copy 32 consecutive VMEM lines into rows 0 through 31 of the destination matrix register.",
        operands=(replace(DESTINATION, wait_for_readers=False), RS1, _VECTOR_OFFSET),
    ),
    Row("VSTORE", 1,
        "Copy rows 0 through 31 of the source matrix register into 32 consecutive VMEM lines.",
        operands=(replace(DESTINATION, name="source", access="read"), RS1, _VECTOR_OFFSET),
    ),
)

# endregion

# region 6. Host DMA

DMA_CHANNEL = OperandField("channel", 12, 3, unit="dma_channel")
DMA_HOST_ADDRESS = "atlas.dma.host_address"
DMA_TRANSFER_COMMAND = "atlas.dma.transfer_command"
DMA_TRANSFER_BEATS = "atlas.dma.transfer_beats"
DMA_TRANSFER_IN_RANGE = "atlas.dma.transfer_in_range"
DMA_HOST_BEAT_ADDRESS = "atlas.dma.host_beat_address"
_DMA_TRANSFER_EFFECT = (
    " Use bits 18:3 of the VMEM word address as the starting line. "
    "The low 13 bits of rs2 specify the size in bytes. Each complete "
    "32-byte beat advances one VMEM line and one aligned host beat. "
    "Retire after all responses and, for loads, their VMEM writes."
)
_DMA_TRANSFER_EQUATIONS = (
    DMA_TRANSFER_COMMAND,
    DMA_HOST_ADDRESS,
    DMA_TRANSFER_BEATS,
    DMA_TRANSFER_IN_RANGE,
    DMA_HOST_BEAT_ADDRESS,
)

DMA_TRANSFERS = InstructionForm(
    SCALAR_WORD, fixed={"opcode": 0x7b},
    equations=_DMA_TRANSFER_EQUATIONS, effect_suffix=_DMA_TRANSFER_EFFECT,
).table(
    "funct7",
    Row("DMA_LOAD_ANY", 0,
        "Start a host-to-VMEM transfer on the selected channel. Form the host byte address from the "
        "shared DMA base and rs1. Use rd for the VMEM word address.",
        operands=(
            replace(RD, name="local_address_register", access="read"),
            DMA_CHANNEL,
            RS1.renamed("host_address_register"),
            RS2.renamed("size_register"),
        ),
    ),
    Row("DMA_STORE_ANY", 1,
        "Start a VMEM-to-host transfer on the selected channel. Form the host byte address from the "
        "shared DMA base and rd. Use rs1 for the VMEM word address.",
        operands=(
            replace(RD, name="host_address_register", access="read"),
            DMA_CHANNEL,
            RS1.renamed("local_address_register"),
            RS2.renamed("size_register"),
        ),
    ),
)

# Opcode 0x7f, rd = 0. The channel selector in bits [14:12] remains free.
_DMA_CONTROL_WORD = InstructionFormat(32, (OPCODE, RD, RS1, I_IMMEDIATE))

DMA_CONTROL = InstructionForm(_DMA_CONTROL_WORD, fixed={"opcode": 0x7f, "rd": 0}).table(
    ("immediate", "rs1"),
    Row("DMA_CONFIG_ANY", (0, None),
        "Set the shared upper 32 bits of subsequent DMA host addresses from rs1. Encoding bits 14:12 "
        "are ignored. A host restart resets the shared base.",
        equations="atlas.dma.base_after",
        operands=(RS1.renamed("host_base_register"),),
    ),
    Row("DMA_WAIT_ANY", (0x020, 0),
        "Hold issue until the selected DMA channel is no longer pending or busy.",
        equations="atlas.dma.channel_ready",
        operands=(DMA_CHANNEL,),
    ),
)

# endregion

# region 7. Matrix engines

# Opcode 0x77. Bit 25 selects MXU0 or MXU1. Bits [31:26] select the operation.
MATRIX_ENGINE = OperandField("engine", 25, 1)
MATRIX_WORD = InstructionFormat(32, (OPCODE, MATRIX_ENGINE, OperandField("function", 26, 6)))
WEIGHT_DESTINATION = RegisterOperand("weight_slot", VD_SHIFT, 1, unit="mxu_weight_slot", access="write")
WEIGHT_SOURCE = RegisterOperand("weight_slot", VS2_SHIFT, 1, unit="mxu_weight_slot", access="read")
ACCUMULATOR_DESTINATION = RegisterOperand("accumulator", VD_SHIFT, 1, unit="mxu_accumulator_slot", access="write")
ACCUMULATOR_SOURCE = RegisterOperand("accumulator", VS2_SHIFT, 1, unit="mxu_accumulator_slot", access="read")
SCALE = RegisterOperand("scale_register", VS1_SHIFT, 5, unit="e8m0_scale_register", access="read")

MXU_BF16_PAIR_REGISTER = "atlas.mxu.bf16_pair_register"
MXU_BF16_SEED_ROW = "atlas.mxu.bf16_seed_row"
MXU_BF16_READOUT_HALF = "atlas.mxu.bf16_readout_half"

# BF16 MXU transfers use the base matrix register and its successor modulo 64.
MATRIX_ACCUMULATES = {"VMATMUL": False, "VMATMUL_ACC": True}

_MATRIX = InstructionForm(MATRIX_WORD, fixed={"opcode": 0x77})
_MXU_SEED_OPERANDS = (SOURCE, ACCUMULATOR_DESTINATION)
_MXU_PRODUCT_OPERANDS = (
    SOURCE.renamed("activation"),
    ACCUMULATOR_DESTINATION,
    WEIGHT_SOURCE,
)
_MXU_LANE_EQUATION = VariantEquation(("atlas.mxu0.accumulator_lane", "atlas.dot.mxu1"))

_MATRIX_OPERATIONS = _MATRIX.table(
    "function",
    Row("VMATPUSH_W", 0x00,
        "Copy source MREG row c into output column c of the selected weight slot. Each source byte "
        "selects one reduction term in lane order.",
        equations="atlas.mxu.fp8_row",
        operands=(SOURCE, WEIGHT_DESTINATION),
    ),
    Row("VMATPUSH_AFP8", 0x01,
        "Convert the source FP8 tile to BF16 and seed the selected accumulator.",
        equations="atlas.mxu.fp8_accumulator_seed",
        operands=_MXU_SEED_OPERANDS,
    ),
    Row("VMATPUSH_ABF16", 0x02,
        "Seed each accumulator row with lanes 0 through 15 from the base source register and lanes 16 "
        "through 31 from its successor modulo 64.",
        equations=(MXU_BF16_PAIR_REGISTER, MXU_BF16_SEED_ROW),
        operands=(replace(SOURCE, span=2), ACCUMULATOR_DESTINATION),
    ),
    Row("VMATPOP_FP8", 0x03,
        "Multiply the accumulator values by the selected power of two and narrow to FP8.",
        equations="atlas.mxu.fp8_readout",
        operands=(DESTINATION, SCALE, ACCUMULATOR_SOURCE),
    ),
    Row("VMATPOP_BF16", 0x04,
        "Write lanes 0 through 15 of each accumulator row to the destination base register and lanes 16 "
        "through 31 to its successor modulo 64.",
        equations=(MXU_BF16_PAIR_REGISTER, MXU_BF16_READOUT_HALF),
        operands=(replace(DESTINATION, span=2), ACCUMULATOR_SOURCE),
    ),
    Row("VMATMUL", 0x05,
        "Replace the selected accumulator with the MXU tile product.",
        equations=_MXU_LANE_EQUATION,
        operands=_MXU_PRODUCT_OPERANDS,
    ),
    Row("VMATMUL_ACC", 0x06,
        "Include the previous accumulator in the MXU reduction and replace it with the result.",
        equations=_MXU_LANE_EQUATION,
        operands=(SOURCE.renamed("activation"), replace(ACCUMULATOR_DESTINATION, access="read_write"), WEIGHT_SOURCE),
    ),
)

MATRIX_INSTRUCTIONS = InstructionVariants(
    MATRIX_ENGINE, (("_MXU0", 0), ("_MXU1", 1)), _MATRIX_OPERATIONS,
)

# endregion

# region 8. Vector arithmetic, fills, and transpose

# Opcode 0x57. Bits [31:25] select the operation.
# BF16 pair operands name an even base register followed by its successor.
VECTOR_WORD = InstructionFormat(32, (OPCODE, FUNCT7))
_VECTOR_FUNCTION = InstructionForm(VECTOR_WORD, fixed={"opcode": 0x57})
PAIR_DESTINATION = RegisterOperand("destination", VD_SHIFT, REGISTER_BITS, step=2, unit="mreg", access="write", span=2)
PAIR_SOURCE = RegisterOperand("source", VS1_SHIFT, REGISTER_BITS, step=2, unit="mreg", access="read", span=2)
RELU = "VRELU"
RESIDUAL_ADD = "VADD_BF16"

_VECTOR_SOURCE2 = RegisterOperand("source", VS2_SHIFT, REGISTER_BITS, unit="mreg", access="read")
_PAIR_SOURCE2 = replace(_VECTOR_SOURCE2, step=2, span=2)
VECTOR_BINARY = replace(
    _VECTOR_FUNCTION, effect_prefix="Write the lane-wise BF16 ",
    operands=(PAIR_DESTINATION, PAIR_SOURCE.renamed("lhs"), _PAIR_SOURCE2.renamed("rhs")),
).table(
    "funct7",
    Row("VADD_BF16", 0x00, "sum of lhs and rhs.", equations="atlas.add.bf16"),
    Row("VSUB_BF16", 0x02, "difference lhs minus rhs.", equations="atlas.sub.bf16"),
    Row("VMUL_BF16", 0x03, "product of lhs and rhs.", equations="atlas.mul.bf16"),
    Row("VMIN_BF16", 0x04, "minimum of lhs and rhs.", equations="atlas.min.bf16"),
    Row("VMAX_BF16", 0x06, "maximum of lhs and rhs.", equations="atlas.max.bf16"),
)

_VECTOR_PAIR = replace(_VECTOR_FUNCTION, operands=(PAIR_DESTINATION, PAIR_SOURCE))

VECTOR_COLUMN_REDUCTIONS = _VECTOR_PAIR.table(
    "funct7",
    Row("VREDSUM_BF16", 0x01,
        "For each lane position, add the 64 source values in register then row order, starting from "
        "positive zero. Keep FP32 precision for the sum and truncate the final value to BF16.",
        equations="atlas.reduce.column_sum.bf16",
    ),
    Row("VREDMIN_BF16", 0x05,
        "For each lane position, take the hardware BF16 minimum over the 64 source values.",
        equations="atlas.reduce.column_min.bf16",
    ),
    Row("VREDMAX_BF16", 0x07,
        "For each lane position, take the hardware BF16 maximum over the 64 source values.",
        equations="atlas.reduce.column_max.bf16",
    ),
    effect_suffix=" Write the resulting 16 lanes into every row of both destination registers.",
)

VECTOR_ROW_REDUCTIONS = _VECTOR_PAIR.table(
    "funct7",
    Row("VREDSUM_ROW_BF16", 0x21,
        "Sum the 32 lanes of each source row in an adjacent-pair FP32 tree, then round the result to "
        "BF16 with ties to even.",
        equations="atlas.reduce.row_sum.bf16",
    ),
    Row("VREDMIN_ROW_BF16", 0x24,
        "Take the hardware BF16 minimum of the 32 lanes of each source row.",
        equations="atlas.reduce.row_min.bf16",
    ),
    Row("VREDMAX_ROW_BF16", 0x26,
        "Take the hardware BF16 maximum of the 32 lanes of each source row.",
        equations="atlas.reduce.row_max.bf16",
    ),
    effect_suffix=" Broadcast the result across both halves of that destination row.",
)

VECTOR_MOVE = _VECTOR_PAIR.table(
    "funct7",
    Row("VMOV", 0x40,
        "Copy all rows from the source register pair to the destination pair, preserving every BF16 "
        "lane encoding.",
        equations="atlas.vpu.move_bf16_row",
    ),
)

VECTOR_APPROXIMATIONS = _VECTOR_PAIR.table(
    "funct7",
    Row("VRECIP_BF16", 0x41, "reciprocal.", equations="atlas.reciprocal.bf16"),
    Row("VEXP", 0x42, "exponential.", equations="atlas.exp.bf16"),
    Row("VEXP2", 0x43, "base-two exponential.", equations="atlas.exp2.bf16"),
    effect_prefix="Write the lane-wise hardware BF16 ",
)

VECTOR_POWERS = _VECTOR_PAIR.table(
    "funct7",
    Row("VSQUARE_BF16", 0x46, "square.", equations="atlas.square.bf16"),
    Row("VCUBE_BF16", 0x47, "cube.", equations="atlas.cube.bf16"),
    effect_prefix="Write the lane-wise BF16 ",
)

VECTOR_CONVERSIONS = _VECTOR_FUNCTION.table(
    "funct7",
    Row("VFP8PACK", 0x44,
        "Pack two consecutive BF16 stream rows per FP8 row, dividing by the selected power of two.",
        equations="atlas.vpu.fp8_pack",
        operands=(DESTINATION, SCALE, _PAIR_SOURCE2),
    ),
    Row("VFP8UNPACK", 0x45,
        "Widen and scale each FP8 row, writing its low and high halves as successive BF16 stream rows.",
        equations="atlas.vpu.fp8_unpack",
        operands=(PAIR_DESTINATION, SCALE, _VECTOR_SOURCE2),
    ),
)

VECTOR_RELU = _VECTOR_PAIR.table(
    "funct7",
    Row("VRELU", 0x48,
        "Write positive zero for BF16 lanes with the sign bit set and copy the other lanes.",
        equations="atlas.relu.bf16",
    ),
)

VECTOR_ELEMENTWISE_FUNCTIONS = _VECTOR_PAIR.table(
    "funct7",
    Row("VSIN", 0x49, "sine.", equations="atlas.sin.bf16"),
    Row("VCOS", 0x4a, "cosine.", equations="atlas.cos.bf16"),
    Row("VTANH", 0x4b, "hyperbolic tangent.", equations="atlas.tanh.bf16"),
    Row("VLOG2", 0x4c, "base-two logarithm.", equations="atlas.log2.bf16"),
    Row("VSQRT", 0x4d, "square root.", equations="atlas.sqrt.bf16"),
    effect_prefix="Write the lane-wise hardware BF16 ",
)

# Opcode 0x5f. Bits [15:13] select where the raw BF16 bits are written.
VECTOR_IMMEDIATE_WORD = InstructionFormat(
    32, (OPCODE, OperandField("function", 13, 3))
)
VECTOR_IMMEDIATE = OperandField("immediate", 16, 16, unit="bf16_bits")
VECTOR_IMMEDIATE_SHIFT = VECTOR_IMMEDIATE.offset
VECTOR_IMMEDIATE_MASK = (1 << VECTOR_IMMEDIATE.width) - 1

VECTOR_FILLS = InstructionForm(
    VECTOR_IMMEDIATE_WORD, fixed={"opcode": 0x5F},
    operands=(PAIR_DESTINATION, VECTOR_IMMEDIATE),
).table(
    "function",
    Row("VLI_ALL", 0, "to every lane of the destination pair.", equations="atlas.vpu.fill_bf16_row"),
    Row("VLI_ROW", 1,
        "into row zero of both destination registers and positive zero into their remaining rows.",
        equations="atlas.vpu.fill_first_bf16_row",
    ),
    Row("VLI_COL", 2,
        "into lane zero of every row of the single destination register and positive zero into its "
        "remaining lanes.",
        equations="atlas.vpu.fill_first_bf16_lane",
        operands=(DESTINATION, VECTOR_IMMEDIATE),
    ),
    Row("VLI_ONE", 3,
        "into lane zero of row zero and positive zero into all other positions of the single "
        "destination register.",
        equations="atlas.vpu.fill_first_bf16_element",
        operands=(DESTINATION, VECTOR_IMMEDIATE),
    ),
    effect_prefix="Write the raw BF16 immediate ",
)

VECTOR_TRANSPOSE = InstructionForm(
    VECTOR_WORD, (DESTINATION, SOURCE), fixed={"opcode": 0x6b}, equations=("atlas.xlu.transpose_fp8_row",),
).table(
    "funct7",
    Row("VTRPOSE_XLU", 0x00,
        "Read the 32 by 32 FP8 source tile before writing the destination. Copy source lane r of row c "
        "to destination lane c of row r as raw bits.",
    ),
)

# endregion

# region 9. Decoder and compiler catalog

# Decode order follows the physical control ROM.
_FAMILIES = (
    REGISTER_ARITHMETIC, IMMEDIATE_ARITHMETIC, IMMEDIATE_SHIFTS, BRANCHES,
    JUMPS_AND_DELAY, UPPER_IMMEDIATES, CSR_REGISTER, CSR_IMMEDIATE_OPERAND,
    TRAPS, FENCES, SCALAR_LOADS, IMMEDIATE_SCALES, SCALAR_STORES, VECTOR_MEMORY,
    DMA_TRANSFERS, DMA_CONTROL, MATRIX_INSTRUCTIONS, VECTOR_BINARY, VECTOR_COLUMN_REDUCTIONS,
    VECTOR_ROW_REDUCTIONS, VECTOR_MOVE, VECTOR_APPROXIMATIONS, VECTOR_POWERS,
    VECTOR_CONVERSIONS, VECTOR_RELU, VECTOR_ELEMENTWISE_FUNCTIONS, VECTOR_FILLS, VECTOR_TRANSPOSE,
)


def _effect_owners():
    from .block import dma, host, lsu, sequencer, transpose
    from .block.control import scalar
    from .block.mxu import mxu0_systolic, mxu1_adder_tree
    from .block.vpu import arithmetic

    return scalar, sequencer, host, lsu, dma, mxu0_systolic, mxu1_adder_tree, arithmetic, transpose


ISA = InstructionSet(*_FAMILIES, effect_owners=_effect_owners)

SCALAR_ALU_MODES = instruction_names(
    *REGISTER_ARITHMETIC, *IMMEDIATE_ARITHMETIC, *IMMEDIATE_SHIFTS, *UPPER_IMMEDIATES,
)
BRANCH_MODES = instruction_names(*BRANCHES)
JUMP_MODES = ("JAL", "JALR")
INSTRUCTIONS = ISA.instructions

# The decoder visits MXU0 first. The public listing keeps each MXU pair together.
ROM_PATTERNS = ISA.decode_patterns
INSTRUCTION_PATTERNS = ISA.patterns
immediate_format = ISA.immediate_format

_, ECALL_WORD = ISA["ECALL"].mask_match
_, EBREAK_WORD = ISA["EBREAK"].mask_match
SELI_MASK, SELI_WORD = ISA["SELI"].mask_match
DELAY_MASK, DELAY_WORD = ISA["DELAY"].mask_match

# endregion

# region 10. Immediate decoding, addresses, and control equations

@functional
def decode_immediate(word: U32, form: ImmediateFormat) -> I32:
    value = sign_extend(word >> 20, 12)
    if form == IMM_S:
        value = sign_extend(((word >> 25) << 5) | ((word >> 7) & 31), 12)
    elif form == IMM_B:
        raw = (
            ((word >> 31) << 12)
            | (((word >> 7) & 1) << 11)
            | (((word >> 25) & 63) << 5)
            | (((word >> 8) & 15) << 1)
        )
        value = sign_extend(raw, 13)
    elif form == IMM_U:
        value = word & 0xFFFFF000
    elif form == IMM_J:
        raw = (
            ((word >> 31) << 20)
            | (((word >> 12) & 255) << 12)
            | (((word >> 20) & 1) << 11)
            | (((word >> 21) & 1023) << 1)
        )
        value = sign_extend(raw, 21)
    elif form == IMM_Z:
        value = (word >> 15) & 31
    elif form == IMM_VLS:
        # A vector displacement counts 32 VMEM words per encoded unit.
        value = (sign_extend(word >> 20, 12) << VECTOR_OFFSET_SHIFT) & 0xFFFFFFFF
    return signed32(value)


@functional
def vector_word_offset(word: U32) -> I32:
    return decode_immediate(word, IMM_VLS)


@functional
def dma_host_address(base: U32, rd: U32, rs1: U32, load: Bool) -> ByteAddress:
    """Use rs1 as the low host address for loads and rd for stores."""
    return (base << 32) | (rs1 if load else rd)

@functional
def csr_immediate(word: U32) -> U32:
    return decode_immediate(word, IMM_Z) & 31


@functional
def status_word(halted: Bool, reason: UInt(2)) -> U32:
    """Pack halt and reason (0 none, 1 illegal, 2 ECALL, 3 EBREAK)."""
    return (reason << 1) | halted


@functional
def control_target(
    pc: WordAddress, rs1: WordAddress, immediate: U32, indirect: Bool
) -> WordAddress:
    return (
        (rs1 + signed32(immediate)) if indirect else (pc + (signed32(immediate) >> 1))
    ) & 0xFFFFFFFF


@functional
def jump_link(pc: WordAddress) -> WordAddress:
    return (pc + 1) & 0xFFFFFFFF


@functional
def branch_taken(kind: UInt(3), a: U32, b: U32) -> Bool:
    if kind == 1:
        return a == b
    if kind == 2:
        return a != b
    if kind == 3:
        return signed32(a) < signed32(b)
    if kind == 4:
        return signed32(a) >= signed32(b)
    if kind == 5:
        return a < b
    return a >= b if kind == 6 else False

# endregion
