"""Canonical RV32 warp-control forms from vx_intrinsics.h and VX_decode.sv."""

from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.rv32 import RV32I, Commands, Match, RV32Arithmetic, signed


class VortexEncoding(RV32Arithmetic):
    predecessor = bits("predecessor", 27, 24)
    successor = bits("successor", 23, 20)
    fence = Commands.by(RV32I.custom(0x0F, predecessor, successor, selectors=(RV32I.funct3,)), "funct3", FENCE=0)
    multiply = Commands.cases(RV32I.alu, MUL=Match(funct3=0, funct7=1))
    load = Commands.by(
        RV32I.load_word.with_operands(RV32I.rd, RV32I.rs1, signed("offset", RV32I.imm)),
        "funct3", LB=0, LH=1, LW=2, LBU=4, LHU=5,
    )
    store = Commands.by(
        RV32I.store_word.with_operands(RV32I.rs1, RV32I.rs2, signed("offset", *RV32I.store_bits)),
        "funct3", SB=0, SH=1, SW=2,
    )
    control = Commands.by(RV32I.custom(0x0B, selectors=(RV32I.funct3, RV32I.funct7), fixed={"funct7": 0}),
                          "funct3", TMC=0, WSPAWN=1, WARP_JOIN=3, BAR=4)
    one = (RV32I.rs1,)
    two = (RV32I.rs1, RV32I.rs2)

    # Inversion occupies a vacant register field. It never reads register x1.
    split = Commands.by(RV32I.custom(
        0x0B, RV32I.rd, RV32I.rs1, selectors=(RV32I.funct3, RV32I.funct7, bits("invert", 24, 20)),
        fixed={"funct3": 2, "funct7": 0},
    ), "invert", WARP_SPLIT=0, WARP_SPLIT_NOT=1)
    pred = Commands.by(RV32I.custom(
        0x0B, RV32I.rs1, RV32I.rs2, selectors=(RV32I.funct3, RV32I.funct7, bits("invert", 11, 7)),
        fixed={"funct3": 5, "funct7": 0},
    ), "invert", PRED=0, PRED_NOT=1)
