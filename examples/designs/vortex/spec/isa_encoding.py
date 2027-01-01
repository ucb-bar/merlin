"""RV32 integer words with the Vortex warp-control extension."""

from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.rv32 import RV32I, InstructionForm, RV32Arithmetic, signed

rd, rs1, rs2 = RV32I.rd, RV32I.rs1, RV32I.rs2
imm = signed("offset", RV32I.imm)
offset = signed("offset", *RV32I.store_bits)

CUSTOM_0 = 0x0B
f3, f7 = RV32I.funct3, RV32I.funct7


class VortexEncoding(RV32Arithmetic):
    # Register and immediate ALU instructions use the standard RV32I layout.
    multiply = RV32I.alu.table(MUL=(0, 1))

    # Loads and stores use the I and S displacements respectively.
    I_TYPE = RV32I.load_word.with_operands(rd, rs1, imm)
    S_TYPE = RV32I.store_word.with_operands(rs1, rs2, offset)
    load  = I_TYPE.select(LB=0, LH=1, LW=2, LBU=4, LHU=5)
    store = S_TYPE.select(SB=0, SH=1, SW=2)

    predecessor = bits("predecessor", 27, 24)
    successor = bits("successor", 23, 20)
    ORDER = RV32I.fence.with_operands(predecessor, successor)
    fence = ORDER.select(FENCE=0)

    # VX_decode.sv selects warp operations with funct3 and requires funct7 = 0.
    WARP = InstructionForm(CUSTOM_0, selectors=(f3, f7))
    control = WARP.select(
        funct7=0,
        TMC       = 0,
        WSPAWN    = 1,
        WARP_JOIN = 3,
        BAR       = 4,
        WSYNC     = 7,
    )

    # Inversion occupies the unused rs2 slot for split and the rd slot for predication.
    SPLIT     = InstructionForm(CUSTOM_0, (rd, rs1),  (f3, f7, rs2.slot("invert")))
    PREDICATE = InstructionForm(CUSTOM_0, (rs1, rs2), (f3, f7, rd.slot("invert")))
    split = SPLIT.select(funct3=2, funct7=0, WARP_SPLIT=0, WARP_SPLIT_NOT=1)
    pred = PREDICATE.select(funct3=5, funct7=0, PRED=0, PRED_NOT=1)

    # A vote reads only rs1. Its canonical word leaves the unused rs2 field zero.
    vote = WARP.with_operands(rd, rs1).select(funct7=1, VOTE_ALL=0, VOTE_ANY=1, VOTE_UNI=2, VOTE_BAL=3)
    shuffle = WARP.with_operands(rd, rs1, rs2).select(
        funct7=1, SHFL_UP=4, SHFL_DOWN=5, SHFL_BFLY=6, SHFL_IDX=7,
    )
