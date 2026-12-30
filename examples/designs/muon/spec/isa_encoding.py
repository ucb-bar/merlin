"""Native fixed instruction layout.

Immediate bits 31:24 reuse the vacant register slot. All displacements are already in bytes.
Only the canonical zero-padded forms of the selected profile are admitted.
"""

from merlin.contracts.isa.fields import bits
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
a = gpr.read(27, 20, name="rs1")
b = gpr.read(35, 28, name="rs2")
c = gpr.read(43, 36, name="rs3")
f3, f7 = bits("funct3", 19, 17), bits("funct7", 58, 52)
space = bits("space", 8, 7)
low = bits("imm_low", 59, 36)
imm = signed("immediate", low, bits("imm_high", 35, 28))
offset = signed("offset", low, bits("imm_high", 16, 9))


def register(opcode: int, *operands: Operand) -> InstructionForm:
    return InstructionForm(opcode, operands, (f3, f7), width=64)


class MuonEncoding(RV32Arithmetic):
    alu = Commands(register(0x33, rd, a, b), RV32Arithmetic.alu.selectors)
    immediate = alu.derive(
        InstructionForm(0x13, (rd, a, imm), (f3,), width=64), "funct3",
        ADDI="ADD", SLTI="SLT", SLTIU="SLTU", XORI="XOR", ORI="OR", ANDI="AND",
    )
    shift = alu.derive(
        InstructionForm(0x13, (rd, a, bits("shift", 40, 36)), (f3, f7), width=64),
        "funct3", "funct7", SLLI="SLL", SRLI="SRL", SRAI="SRA",
    )
    multiply = Commands.cases(alu.form, MUL=Match(funct3=0, funct7=1))
    fp = Commands.cases(
        register(0x53, rd, a, b), FADD_S=Match(funct3=0, funct7=0),
        FSUB_S=Match(funct3=0, funct7=4), FMUL_S=Match(funct3=0, funct7=8),
    )
    fused = Commands.cases(
        register(0x43, rd, a, b, c), FMADD_S=Match(funct3=0, funct7=0),
        FMADD_S_DYN=Match(funct3=7, funct7=0),
    )
    load = Commands.cases(
        InstructionForm(0x03, (rd, a, imm), (f3, space), width=64),
        LW=Match(funct3=2, space=0), LW_SHARED=Match(funct3=2, space=1),
    )
    store = Commands.cases(
        InstructionForm(0x23, (a, b, offset), (f3, space), width=64),
        SW=Match(funct3=2, space=0), SW_SHARED=Match(funct3=2, space=1),
    )
    branch = Commands.by(InstructionForm(0x63, (a, b, offset), (f3,), width=64), "funct3",
                         BEQ=0, BNE=1, BLT=4, BGE=5, BLTU=6, BGEU=7)
    relative = Commands.by(InstructionForm(0, (rd, imm), width=64), "opcode", AUIPC=0x17)
    jump = Commands.by(InstructionForm(0x6F, (rd, imm), (f3,), width=64), "funct3", JAL=0)
    indirect = Commands.by(InstructionForm(0x67, (rd, a, imm), (f3,), width=64), "funct3", JALR=0)
    control = Commands.by(InstructionForm(0x0B, (), (f3, f7), (("funct7", 0),), width=64), "funct3",
                          TMC=0, WSPAWN=1, WARP_JOIN=3)
    # Split and join use the internal IPDOM stack. Retain the unconsumed
    # register slots in native words without creating register effects.
    join = (bits("rs1", 27, 20),)
    split = Commands.by(
        InstructionForm(0x0B, (bits("rd", 16, 9), a), (f3, f7, bits("invert", 35, 28)),
                        (("funct3", 2), ("funct7", 0)), width=64),
        "invert", WARP_SPLIT=0, WARP_SPLIT_NOT=1,
    )
    pred = Commands.by(
        InstructionForm(0x0B, (a, b), (f3, f7, bits("invert", 16, 9)), (("funct3", 5), ("funct7", 0)), width=64),
        "invert", PRED=0, PRED_NOT=1,
    )
    # Synchronous invoke, immediate completion, warp participants, discarded job ID.
    sync = Commands.cases(register(0x5B, a, b), NU_SYNC_WARPS=Match(funct3=1, funct7=1))
    fences = Commands.cases(
        InstructionForm(0x0F, width=64),
        FENCE_RW=Match(word=0x000003300000000F),
        FENCE_I=Match(word=0x000000000002000F),
        FENCE_SHARED=Match(word=0x000000000004000F),
    )
    status = Commands.by(
        InstructionForm(0x73, (rd,), (f3, bits("csr", 47, 36)), (("funct3", 2),), width=64),
        "csr", READ_TMASK=0xCC4,
    )
    one = (a,)
    two = (a, b)
