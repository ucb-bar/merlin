"""Atlas 32-bit instruction words.

bits(name, high, low) includes both endpoints. Each table lists selector
values in decoder order. Register operands describe reads, writes and groups.
"""

from typing import ClassVar

from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.operands import Registers
from merlin.contracts.isa.rv32 import (
    RV32I,
    Commands,
    Match,
    RegisterBankEncoding,
    RV32Core,
    signed,
)

from .config import CONFIG as cfg
from .config import MATRIX_ENGINES
from .config import REGISTERS_PER_BF16_ROW as PAIR


class MReg:
    """The vector LSU, MXUs and VPU address the same six-bit register fields."""
    bank = RegisterBankEncoding(
        "mreg", holds=Registers(cfg.matrix_registers, cfg.tile, cfg.tile, "operand", wraps=True),
    )
    destination = bank.write(12, 7, name="destination")
    source = bank.read(18, 13, name="source")
    second_source = bank.read(24, 19, name="source")


scale_register = RegisterBankEncoding("e8m0_scale_register", "scale_register")
scale_source = scale_register.read(17, 13)


class AtlasEncoding:
    """The opcode selects the unit. Each unit defines its own function bits."""

    class Scalar(RV32Core):
        # Branch and jump offsets count instruction words on Atlas.
        branch_offset = signed("offset", *RV32I.branch_bits, unit="instruction_word")
        B_TYPE = RV32I.branch_word.with_operands(RV32I.rs1, RV32I.rs2, branch_offset)
        branch = B_TYPE.select(BEQ=0, BNE=1, BLT=4, BGE=5, BLTU=6, BGEU=7)

        jump_relative = (RV32I.rd, signed("offset", *RV32I.jump_bits, unit="instruction_word"))
        jump_register = (RV32I.rd, RV32I.rs1, signed("offset", RV32I.imm, unit="instruction_word"))
        delay = (bits("cycles", 31, 20, unit="cycle"),)
        jump = Commands.cases(
            RV32I.custom(0x6F, selectors=(RV32I.funct3,)),
            JAL=Match(opcode=0x6F),
            JALR=Match(opcode=0x67, funct3=0),
            DELAY=Match(opcode=0x67, funct3=1),
        )

    class Memory:
        """Scalar offsets count bytes. Vector offsets count VMEM words."""

        byte_offset = signed("offset", RV32I.imm, unit="vmem_byte")
        store_offset = signed("offset", *RV32I.store_bits, unit="vmem_byte")
        I_TYPE = RV32I.load_word.with_operands(RV32I.rd, RV32I.rs1, byte_offset)
        S_TYPE = RV32I.store_word.with_operands(RV32I.rs1, RV32I.rs2, store_offset)
        load  = I_TYPE.select(LB=0, LH=1, LW=2, LBU=4, LHU=5, SELD=6)
        store = S_TYPE.select(SB=0, SH=1, SW=2)

        # SELD uses the ordinary byte offset but writes the same scale file as SELI.
        scale_dst = scale_register.write(11, 7)
        scale_bits = bits("scale_bits", 27, 20, unit="e8m0_bits")
        load_scale = (scale_dst, RV32I.rs1, byte_offset)
        scale_immediate = RV32I.load_word.with_operands(scale_dst, scale_bits).select(SELI=7)

        vector_word = RV32I.custom(0x07, function=(14, 13)).select(VLOAD=0, VSTORE=1)
        vector_offset = signed("offset", RV32I.imm, unit="vmem_word", step=32)
        load_vector = (MReg.destination, RV32I.rs1, vector_offset)
        store_vector = (MReg.destination.read_as("source"), RV32I.rs1, vector_offset)

    class DMA:
        """Bits 14 through 12 carry the channel. The transfer selector lives in funct7."""

        # rd and rs1 both address scalar sources. The destination address comes first.
        channel = bits("channel", 14, 12, unit="dma_channel")
        size = RV32I.rs2.renamed("size_register")
        transfer_word = RV32I.custom(0x7B, selectors=(RV32I.funct7,))
        transfer = transfer_word.select(DMA_LOAD_ANY=0, DMA_STORE_ANY=1)
        load  = (RV32I.rd.read_as("local_address_register"), channel, RV32I.rs1.renamed("host_address_register"), size)
        store = (RV32I.rd.read_as("host_address_register"), channel, RV32I.rs1.renamed("local_address_register"), size)

        # CONFIG sets one shared base. WAIT tests the selected channel (ScalarCore.scala:227,497).
        control_word = RV32I.custom(0x7F, selectors=(RV32I.rd.field, RV32I.rs1.field, RV32I.imm), fixed={"rd": 0})
        control = Commands.cases(
            control_word,
            DMA_CONFIG_ANY=Match(immediate=0),
            DMA_WAIT_ANY=Match(immediate=0x20, rs1=0),
        )
        set_base = (channel, RV32I.rs1.renamed("host_base_register"))
        wait = (channel,)

    class MXU:
        """Bit 25 chooses a matrix engine. Bits 31 through 26 select its operation."""

        engine = bits("engine", 25)
        engines: ClassVar[dict[str, int]] = {f"_MXU{i}": i for i in MATRIX_ENGINES}
        command = Commands.by(
            RV32I.custom(0x77, selectors=(engine,), function=(31, 26)), "function",
            VMATPUSH_W     = 0,
            VMATPUSH_AFP8  = 1,
            VMATPUSH_ABF16 = 2,
            VMATPOP_FP8    = 3,
            VMATPOP_BF16   = 4,
            VMATMUL        = 5,
            VMATMUL_ACC    = 6,
        )
        weights = RegisterBankEncoding(
            "mxu_weight_slot", "weight_slot", holds=Registers(cfg.weight_slots, cfg.tile, cfg.tile, "operand"),
        )
        accumulators = RegisterBankEncoding(
            "mxu_accumulator_slot", "accumulator", holds=Registers(cfg.accumulators, cfg.tile, cfg.tile, "accumulator"),
        )

        # ScalarCore.scala at 0079c054 checks only VPU pair alignment. MXU register 63 pairs with 0.
        write_acc, read_acc = accumulators.write(7), accumulators.read(19)
        push_weight = (MReg.source, weights.write(7))
        push_fp8    = (MReg.source, write_acc)
        push_bf16   = (MReg.source.group(PAIR), write_acc)
        pop_fp8     = (MReg.destination, scale_source, read_acc)
        pop_bf16    = (MReg.destination.group(PAIR), read_acc)

        activation, weight = MReg.source.renamed("activation"), weights.read(19)
        matmul            = (activation, write_acc, weight)
        matmul_accumulate = (activation, accumulators.update(7), weight)

    class VPU:
        """BF16 arithmetic uses aligned register pairs. Conversion also takes a scale."""

        vector_word = RV32I.custom(0x57, selectors=(RV32I.funct7,))
        destination_pair = MReg.destination.group(PAIR, alignment=PAIR)
        source_pair = MReg.source.group(PAIR, alignment=PAIR)
        second_pair = MReg.second_source.group(PAIR, alignment=PAIR)

        lhs, rhs = source_pair.renamed("lhs"), second_pair.renamed("rhs")
        binary = vector_word.with_operands(destination_pair, lhs, rhs).select(
            VADD_BF16 = 0x00,
            VSUB_BF16 = 0x02,
            VMUL_BF16 = 0x03,
            VMIN_BF16 = 0x04,
            VMAX_BF16 = 0x06,
        )

        pair = vector_word.with_operands(destination_pair, source_pair)
        column_reduce = pair.select(
            VREDSUM_BF16 = 0x01,
            VREDMIN_BF16 = 0x05,
            VREDMAX_BF16 = 0x07,
        )
        row_reduce = pair.select(
            VREDSUM_ROW_BF16 = 0x21,
            VREDMIN_ROW_BF16 = 0x24,
            VREDMAX_ROW_BF16 = 0x26,
        )

        unary = pair.select(
            VMOV         = 0x40,
            VRECIP_BF16  = 0x41,
            VEXP         = 0x42,
            VEXP2        = 0x43,
            VSQUARE_BF16 = 0x46,
            VCUBE_BF16   = 0x47,

            VRELU = 0x48,
            VSIN  = 0x49,
            VCOS  = 0x4A,
            VTANH = 0x4B,
            VLOG2 = 0x4C,
            VSQRT = 0x4D,
        )

        # Conversions replace the first source with a scale. Only the BF16 side spans a pair.
        pack   = vector_word.with_operands(MReg.destination, scale_source, second_pair).select(VFP8PACK=0x44)
        unpack = vector_word.with_operands(destination_pair, scale_source, MReg.second_source).select(VFP8UNPACK=0x45)

        immediate = bits("immediate", 31, 16, unit="bf16_bits")
        fill_word = RV32I.custom(0x5F, function=(15, 13))
        fill_pair   = fill_word.with_operands(destination_pair, immediate).select(VLI_ALL=0, VLI_ROW=1)
        fill_single = fill_word.with_operands(MReg.destination, immediate).select(VLI_COL=2, VLI_ONE=3)

        unary_words = column_reduce, row_reduce, unary, pack, unpack
        fills = fill_pair, fill_single
        layouts = binary, *unary_words, *fills

    transpose_word = RV32I.custom(0x6B, MReg.destination, MReg.source, selectors=(RV32I.funct7,))
    transpose = transpose_word.select(VTRPOSE_XLU=0)
