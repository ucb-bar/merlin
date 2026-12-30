"""Native fixed instruction layout.

Immediate bits 31:24 reuse the vacant register slot. All displacements are already in bytes.
Only the canonical zero-padded forms of the selected profile are admitted.
"""

from merlin.contracts.isa.fields import OperandField, bits
from merlin.contracts.isa.rv32 import (
    Commands,
    InstructionForm,
    Match,
    Operand,
    RegisterBankEncoding,
    RV32Arithmetic,
    signed,
)

from .config import CONFIG

gpr = RegisterBankEncoding("scalar_register", hardwired_zero=True, count=CONFIG.registers)
rd = gpr.write(16, 9, name="rd")
rs1 = gpr.read(27, 20, name="rs1")
rs2 = gpr.read(35, 28, name="rs2")
rs3 = gpr.read(43, 36, name="rs3")
f3, f7 = bits("funct3", 19, 17), bits("funct7", 58, 52)
space = bits("space", 8, 7)
low = bits("imm_low", 59, 36)
imm = signed("immediate", low, bits("imm_high", 35, 28))
offset = signed("offset", low, bits("imm_high", 16, 9))


def word(opcode: int, *operands: Operand, selectors: tuple[OperandField, ...] = ()) -> InstructionForm:
    """A native word has wider register indices and the same ALU selectors as RV32."""
    return InstructionForm(opcode, operands, selectors, width=64)


class MuonEncoding(RV32Arithmetic):
    alu = Commands(word(0x33, rd, rs1, rs2, selectors=(f3, f7)), RV32Arithmetic.alu.selectors)
    immediate = alu.derive(
        word(0x13, rd, rs1, imm, selectors=(f3,)), "funct3",
        ADDI="ADD", SLTI="SLT", SLTIU="SLTU", XORI="XOR", ORI="OR", ANDI="AND",
    )
    shift = alu.derive(
        word(0x13, rd, rs1, bits("shift", 40, 36), selectors=(f3, f7)),
        "funct3", "funct7", SLLI="SLL", SRLI="SRL", SRAI="SRA",
    )
    multiply = alu.form.table(MUL=(0, 1))

    FP  = word(0x53, rd, rs1, rs2, selectors=(f3, f7))
    FMA = word(0x43, rd, rs1, rs2, rs3, selectors=(f3, f7))
    fp    = FP.table(FADD_S=(0, 0), FSUB_S=(0, 4), FMUL_S=(0, 8))
    fused = FMA.table(FMADD_S=(0, 0), FMADD_S_DYN=(7, 0))

    # Two address spaces share the word displacement and width.
    I_TYPE = word(0x03, rd, rs1, imm, selectors=(f3, space))
    S_TYPE = word(0x23, rs1, rs2, offset, selectors=(f3, space))
    load  = I_TYPE.table(LW=(2, 0), LW_SHARED=(2, 1))
    store = S_TYPE.table(SW=(2, 0), SW_SHARED=(2, 1))

    B_TYPE = word(0x63, rs1, rs2, offset, selectors=(f3,))
    branch = B_TYPE.select(BEQ=0, BNE=1, BLT=4, BGE=5, BLTU=6, BGEU=7)
    relative = Commands.by(word(0, rd, imm), "opcode", AUIPC=0x17)
    jump = word(0x6F, rd, imm, selectors=(f3,)).select(JAL=0)
    indirect = word(0x67, rd, rs1, imm, selectors=(f3,)).select(JALR=0)

    WARP = word(0x0B, selectors=(f3, f7))
    control = WARP.select(funct7=0, TMC=0, WSPAWN=1)

    # Split and join use the internal stack. Their unused slots stay in the word.
    join = word(0x0B, bits("rs1", 27, 20), selectors=(f3, f7)).select(funct7=0, WARP_JOIN=3)
    SPLIT = word(0x0B, bits("rd", 16, 9), rs1, selectors=(f3, f7, bits("invert", 35, 28)))
    PREDICATE = word(0x0B, rs1, rs2, selectors=(f3, f7, bits("invert", 16, 9)))
    split = SPLIT.select(funct3=2, funct7=0, WARP_SPLIT=0, WARP_SPLIT_NOT=1)
    pred = PREDICATE.select(funct3=5, funct7=0, PRED=0, PRED_NOT=1)

    # Synchronous invoke, immediate completion, warp participants, discarded job ID.
    sync = word(0x5B, rs1, rs2, selectors=(f3, f7)).table(NU_SYNC_WARPS=(1, 1))

    fences = Commands.cases(
        word(0x0F),
        FENCE_RW=Match(word=0x000003300000000F),
        FENCE_I=Match(word=0x000000000002000F),
        FENCE_SHARED=Match(word=0x000000000004000F),
    )
    CSR = word(0x73, rd, selectors=(f3, bits("csr", 47, 36)))
    status = CSR.select(funct3=2, READ_TMASK=0xCC4)
