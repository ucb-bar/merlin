"""Atlas instruction layouts grouped by the commands that use them."""

from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.operands import Registers
from merlin.contracts.isa.rv32 import Commands, InstructionForm, RegisterBankEncoding, RV32I, signed

from .config import AtlasConfig

cfg = AtlasConfig()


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
        alu = Commands(RV32I.alu, {
            name: dict(funct3=f3, funct7=f7) for name, f3, f7 in (
                ("ADD", 0, 0x00), ("SUB", 0, 0x20), ("SLL", 1, 0x00), ("SLT", 2, 0x00),
                ("SLTU", 3, 0x00), ("XOR", 4, 0x00), ("SRL", 5, 0x00), ("SRA", 5, 0x20),
                ("OR", 6, 0x00), ("AND", 7, 0x00),
            )
        })
        immediate = alu.derive(RV32I.immediate_alu, "funct3", ADDI="ADD", SLTI="SLT", SLTIU="SLTU",
                               XORI="XOR", ORI="OR", ANDI="AND")
        shift = alu.derive(RV32I.shift, "funct3", "funct7", SLLI="SLL", SRLI="SRL", SRAI="SRA")

        # Branch and jump offsets count instruction words on Atlas.
        branch_offset = signed("offset", *RV32I.branch_bits, unit="instruction_word")
        branch = Commands.by(RV32I.branch_word.with_operands(RV32I.rs1, RV32I.rs2, branch_offset),
                             "funct3", BEQ=0, BNE=1, BLT=4, BGE=5, BLTU=6, BGEU=7)
        jump_relative = (RV32I.rd, signed("offset", *RV32I.jump_bits, unit="instruction_word"))
        jump_register = (RV32I.rd, RV32I.rs1, signed("offset", RV32I.imm, unit="instruction_word"))
        delay = (bits("cycles", 31, 20, unit="cycle"),)
        jump = Commands(RV32I.custom(0x6F, selectors=(RV32I.funct3,)), {
            "JAL": dict(opcode=0x6F), "JALR": dict(opcode=0x67, funct3=0), "DELAY": dict(opcode=0x67, funct3=1),
        })
        upper = Commands.by(RV32I.upper, "opcode", LUI=0x37, AUIPC=0x17)
        # Bit 14 selects the five-bit literal source in place of rs1.
        csr_action = (bits("literal", 14), bits("action", 13, 12))
        csr_reg = InstructionForm(0x73, (RV32I.rd, RV32I.rs1, RV32I.csr), csr_action, (("literal", 0),))
        csr_imm = InstructionForm(0x73, (RV32I.rd, bits("immediate", 19, 15, unit="raw_bits"), RV32I.csr),
                                  csr_action, (("literal", 1),))
        csr_register = Commands.by(csr_reg, "action", CSRRW=1, CSRRS=2, CSRRC=3)
        csr_literal = csr_register.derive(csr_imm, "action", CSRRWI="CSRRW", CSRRSI="CSRRS", CSRRCI="CSRRC")
        trap = Commands.by(RV32I.system, "word", ECALL=0x00000073, EBREAK=0x00100073)
        fence = Commands.by(RV32I.fence, "funct3", FENCE=0)

    class Memory:
        byte_offset = signed("offset", RV32I.imm, unit="vmem_byte")
        load = Commands.by(RV32I.load_word.with_operands(RV32I.rd, RV32I.rs1, byte_offset),
                           "funct3", LB=0, LH=1, LW=2, LBU=4, LHU=5, SELD=6)
        store_offset = signed("offset", *RV32I.store_bits, unit="vmem_byte")
        store = Commands.by(RV32I.store_word.with_operands(RV32I.rs1, RV32I.rs2, store_offset),
                            "funct3", SB=0, SH=1, SW=2)

        scale_dst = scale_register.write(11, 7)
        load_scale = (scale_dst, RV32I.rs1, byte_offset)
        scale_word = RV32I.load_word.with_operands(scale_dst, bits("scale_bits", 27, 20, unit="e8m0_bits"))
        scale_immediate = Commands.by(scale_word, "funct3", SELI=7)

        vector_word = Commands.by(RV32I.custom(0x07, function=(14, 13)), "function", VLOAD=0, VSTORE=1)
        vector_offset = signed("offset", RV32I.imm, unit="vmem_word", step=32)
        load_vector = (MReg.destination, RV32I.rs1, vector_offset)
        store_vector = (MReg.destination.read_as("source"), RV32I.rs1, vector_offset)

    class DMA:
        # Bits 14:12 carry the channel, so funct3 never selects a transfer.
        transfer = Commands.by(RV32I.custom(0x7B, selectors=(RV32I.funct7,)), "funct7",
                               DMA_LOAD_ANY=0, DMA_STORE_ANY=1)
        control_word = RV32I.custom(0x7F, selectors=(RV32I.rd.field, RV32I.rs1.field, RV32I.imm), fixed={"rd": 0})
        control = Commands(control_word, {
            "DMA_CONFIG_ANY": dict(immediate=0), "DMA_WAIT_ANY": dict(immediate=0x20, rs1=0),
        })
        channel = bits("channel", 14, 12, unit="dma_channel")
        size = RV32I.rs2.renamed("size_register")
        load = (RV32I.rd.read_as("local_address_register"), channel, RV32I.rs1.renamed("host_address_register"), size)
        store = (RV32I.rd.read_as("host_address_register"), channel, RV32I.rs1.renamed("local_address_register"), size)
        # The channel bits are ignored here. They stay a field so older words that set them still decode.
        set_base = (channel, RV32I.rs1.renamed("host_base_register"))
        wait = (channel,)

    class MXU:
        engine = bits("engine", 25)
        engines = {"_MXU0": 0, "_MXU1": 1}
        command = Commands.by(RV32I.custom(0x77, selectors=(engine,), function=(31, 26)), "function",
                              VMATPUSH_W=0, VMATPUSH_AFP8=1, VMATPUSH_ABF16=2, VMATPOP_FP8=3,
                              VMATPOP_BF16=4, VMATMUL=5, VMATMUL_ACC=6)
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
        vector_word = RV32I.custom(0x57, selectors=(RV32I.funct7,))
        destination_pair = MReg.destination.group(2, alignment=2)
        source_pair = MReg.source.group(2, alignment=2)
        second_pair = MReg.second_source.group(2, alignment=2)
        unary = Commands.by(
            vector_word.with_operands(destination_pair, source_pair), "funct7",
            VREDSUM_BF16=0x01, VREDMIN_BF16=0x05, VREDMAX_BF16=0x07,
            VREDSUM_ROW_BF16=0x21, VREDMIN_ROW_BF16=0x24, VREDMAX_ROW_BF16=0x26,
            VMOV=0x40, VRECIP_BF16=0x41, VEXP=0x42, VEXP2=0x43, VSQUARE_BF16=0x46, VCUBE_BF16=0x47,
            VRELU=0x48, VSIN=0x49, VCOS=0x4A, VTANH=0x4B, VLOG2=0x4C, VSQRT=0x4D,
        )
        binary = Commands.by(
            vector_word.with_operands(destination_pair, source_pair.renamed("lhs"), second_pair.renamed("rhs")),
            "funct7", VADD_BF16=0x00, VSUB_BF16=0x02, VMUL_BF16=0x03, VMIN_BF16=0x04, VMAX_BF16=0x06,
        )
        convert = Commands.by(vector_word, "funct7", VFP8PACK=0x44, VFP8UNPACK=0x45)
        pack = (MReg.destination, scale_source, second_pair)
        unpack = (destination_pair, scale_source, MReg.second_source)

        immediate = bits("immediate", 31, 16, unit="bf16_bits")
        fill = Commands.by(RV32I.custom(0x5F, destination_pair, immediate, function=(15, 13)),
                           "function", VLI_ALL=0, VLI_ROW=1, VLI_COL=2, VLI_ONE=3)
        fill_single = (MReg.destination, immediate)

    transpose = Commands.by(RV32I.custom(0x6B, MReg.destination, MReg.source, selectors=(RV32I.funct7,)),
                            "funct7", VTRPOSE_XLU=0)

# The register files that hold matrices.
STATE = {bank.register_file: bank.holds for bank in (MReg.bank, AtlasEncoding.MXU.weights, AtlasEncoding.MXU.accumulators)}
