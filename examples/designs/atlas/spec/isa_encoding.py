"""Atlas instruction layouts grouped by the commands that use them."""

from lib.riscv import RV32I, Zicsr
from spec.dsl.intent.formats import OperandField
from spec.dsl.intent.isa import RegisterBankEncoding, SignedOperand

bits, signed = OperandField.bits, SignedOperand.concat


class MReg:
    """The vector LSU, MXUs and VPU address the same six-bit register fields."""
    bank = RegisterBankEncoding("mreg")
    destination = bank.write(12, 7, name="destination")
    source = bank.read(18, 13, name="source")
    second_source = bank.read(24, 19, name="source")


scale_register = RegisterBankEncoding("e8m0_scale_register", "scale_register")
scale_source = scale_register.read(17, 13)


class AtlasEncoding:
    class Scalar(RV32I, Zicsr):
        # Branch and jump offsets count instruction words on Atlas.
        branch_offset = signed("offset", unit="instruction_word", **RV32I.branch_bits)
        branch = RV32I.branch_word.with_operands(RV32I.rs1, RV32I.rs2, branch_offset)
        jump_relative = (RV32I.rd, signed("offset", unit="instruction_word", **RV32I.jump_bits))
        jump_register = (RV32I.rd, RV32I.rs1, signed("offset", RV32I.imm, unit="instruction_word"))
        delay = (bits("cycles", 31, 20, unit="cycle"),)

    class Memory:
        byte_offset = signed("offset", RV32I.imm, unit="vmem_byte")
        load = RV32I.load_word.with_operands(RV32I.rd, RV32I.rs1, byte_offset)
        store_offset = signed("offset", unit="vmem_byte", **RV32I.store_bits)
        store = RV32I.store_word.with_operands(RV32I.rs1, RV32I.rs2, store_offset)

        scale_dst = scale_register.write(11, 7)
        load_scale = (scale_dst, RV32I.rs1, byte_offset)
        scale_immediate = RV32I.load_word.with_operands(scale_dst, bits("scale_bits", 27, 20, unit="e8m0_bits"))

        vector_word = RV32I.custom(0x07, function=(14, 13))
        vector_offset = signed("offset", RV32I.imm, unit="vmem_word", step=32)
        load_vector = (MReg.destination, RV32I.rs1, vector_offset)
        store_vector = (MReg.destination.read_as("source"), RV32I.rs1, vector_offset)

    class DMA:
        transfer = RV32I.custom(0x7b, selectors=(RV32I.funct3, RV32I.funct7))
        control = RV32I.custom(0x7f, selectors=(RV32I.rd, RV32I.rs1, RV32I.imm), fixed={"rd": 0})
        channel = bits("channel", 14, 12, unit="dma_channel")
        size = RV32I.rs2.renamed("size_register")
        load = (RV32I.rd.read_as("local_address_register"), channel, RV32I.rs1.renamed("host_address_register"), size)
        store = (RV32I.rd.read_as("host_address_register"), channel, RV32I.rs1.renamed("local_address_register"), size)
        set_base = (RV32I.rs1.renamed("host_base_register"),)
        wait = (channel,)

    class MXU:
        engine = bits("engine", 25)
        command = RV32I.custom(0x77, selectors=(engine,), function=(31, 26))
        weights = RegisterBankEncoding("mxu_weight_slot", "weight_slot")
        accumulators = RegisterBankEncoding("mxu_accumulator_slot", "accumulator")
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
        fill = RV32I.custom(0x5f, destination_pair, immediate, function=(15, 13))
        fill_single = (MReg.destination, immediate)

    transpose = RV32I.custom(0x6b, MReg.destination, MReg.source, selectors=(RV32I.funct7,))
