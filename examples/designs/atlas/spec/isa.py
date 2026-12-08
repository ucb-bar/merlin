"""Atlas instructions in decode order. Each declaration adds one word to its family."""

from spec.dsl.intent.isa import Branch, InstructionCatalog, InstructionFamily, VariantEquation
from lib.riscv import RV32I
from .isa_encoding import AtlasEncoding


CONTROL_TARGET = "atlas.control.target"


class AtlasISA(InstructionCatalog):
    """Software-visible instructions in first-match decode order."""

    def __init__(self):
        super().__init__()
        self.scalar_instructions()
        self.memory_instructions()
        self.dma_commands()
        self.matrix_commands()
        self.vector_instructions()

    def scalar_instructions(self):
        encoding = AtlasEncoding.Scalar
        alu = self.family(encoding.alu, semantics="atlas.scalar.alu")
        RV32I.register_arithmetic(alu)

        self.register_arithmetic = alu.instructions
        self.immediate_arithmetic = self.derive(encoding.immediate, alu, inherit=("funct3",), **RV32I.immediate_alu_names)
        self.immediate_shifts = self.derive(encoding.shift, alu, inherit=("funct3", "funct7"), **RV32I.immediate_shift_names)

        # Branches have one delay slot. Offsets count instruction words.
        branch_rule = Branch(condition="atlas.control.branch_taken", target=CONTROL_TARGET)
        branch = self.family(encoding.branch, semantics=branch_rule)
        RV32I.branches(branch)

        link = (CONTROL_TARGET, "atlas.control.jump_link")
        jump = self.family(encoding.jump)
        jump("JAL", "Jump relative and link.", opcode=0x6f, operands=encoding.jump_relative, semantics=link)
        jump("JALR", "Jump indirect and link.", opcode=0x67, funct3=0,
            operands=encoding.jump_register, semantics=link)
        jump("DELAY", "Delay the next scalar instruction by the encoded cycle count.", opcode=0x67, funct3=1,
            operands=encoding.delay, semantics="atlas.control.delay_cycles")
        upper = self.family(encoding.upper, semantics="atlas.scalar.alu")
        upper("LUI", "Load the upper immediate.", opcode=0x37)
        upper("AUIPC", "Add the upper immediate to the word PC.", opcode=0x17)

        # Control and status registers
        csr_rules = ("atlas.csr.byte_offset", "atlas.csr.writable", "atlas.csr.status_word")
        csr = self.family(encoding.csr_register, semantics=csr_rules,
                           note="Return the old value in rd. Status and illegal PC are read-only. Unknown CSRs read the cycle counter.")
        csr("CSRRW", "Read then replace.", action=1, semantics="atlas.csr.replace")
        csr("CSRRS", "Read then set bits.", action=2, semantics="atlas.csr.set_bits")
        csr("CSRRC", "Read then clear bits.", action=3, semantics="atlas.csr.clear_bits")

        self.derive(encoding.csr_literal, csr, inherit=("action",),
            semantics=(*csr_rules, "atlas.csr.immediate_operand"), CSRRWI="CSRRW", CSRRSI="CSRRS", CSRRCI="CSRRC")
        trap = self.family(encoding.trap, semantics=("atlas.control.halt_reason", "atlas.csr.status_word"))
        trap("ECALL", "Halt without retiring this instruction, reason 2.", word=0x00000073)
        trap("EBREAK", "Halt without retiring this instruction, reason 3.", word=0x00100073)
        fence = self.family(encoding.fence, semantics="atlas.control.scalar_fence")
        fence("FENCE", "Advance scalar execution without waiting for accelerator completion.", funct3=0)

    def memory_instructions(self):
        encoding = AtlasEncoding.Memory
        address = ("atlas.vmem.scalar_byte_address", "atlas.vmem.scalar_address_in_range")
        byte_range = "Use the low 21 bits of (rs1 + signed byte displacement). The address must be within VMEM."
        load = self.family(encoding.load, semantics=address, note=byte_range)
        load("LB", "Load signed byte.", funct3=0, semantics="atlas.vmem.signed_byte")
        load("LH", "Load signed halfword.", funct3=1, semantics="atlas.vmem.signed_halfword")
        load("LW", "Load word.", funct3=2, semantics="atlas.vmem.word")
        load("LBU", "Load unsigned byte.", funct3=4, semantics="atlas.vmem.unsigned_byte")
        load("LHU", "Load unsigned halfword.", funct3=5, semantics="atlas.vmem.unsigned_halfword")
        load("SELD", "Load the low byte into a scale register.", funct3=6,
            operands=encoding.load_scale, semantics=("atlas.vmem.word", "atlas.scale.byte"))
        scale = self.family(encoding.scale_immediate, semantics="atlas.scale.byte")
        scale("SELI", "Write the low byte to a scale register.", funct3=7)
        store = self.family(encoding.store, semantics=address, note=byte_range)
        store("SB", "Store byte.", funct3=0, semantics="atlas.vmem.store_byte")
        store("SH", "Store halfword.", funct3=1, semantics="atlas.vmem.store_halfword")
        store("SW", "Store word.", funct3=2, semantics="atlas.vmem.store_word")
        self.loads, self.stores = load.instructions, store.instructions

        vector_address = ("atlas.vmem.vector_word_offset", "atlas.vmem.vector_base_line",
                          "atlas.vmem.vector_line_in_range", "atlas.vmem.vector_row_line")
        vector_move = self.family(encoding.vector_word, semantics=vector_address,
                                   note="Start at bits 18:3 of the VMEM word address. Stay within one aligned 256 KiB VMEM window.")
        vector_move("VLOAD", "Load VMEM lines into MREG rows.", function=0, operands=encoding.load_vector)
        vector_move("VSTORE", "Store MREG rows into VMEM lines.", function=1, operands=encoding.store_vector)

    def dma_commands(self):
        encoding = AtlasEncoding.DMA
        transfer = ("atlas.dma.transfer_command", "atlas.dma.host_address", "atlas.dma.transfer_in_range")
        dma = self.family(encoding.transfer, semantics=transfer,
                           note="The low 13 bits of rs2 give the byte count. Completion covers the entire destination range.")
        dma("DMA_LOAD_ANY", "Transfer host bytes to VMEM.", funct7=0, operands=encoding.load)
        dma("DMA_STORE_ANY", "Transfer VMEM bytes to the host.", funct7=1, operands=encoding.store)
        dma_control = self.family(encoding.control)
        dma_control("DMA_CONFIG_ANY", "Set the shared upper host address.", immediate=0,
            operands=encoding.set_base, semantics="atlas.dma.base_after")
        dma_control("DMA_WAIT_ANY", "Wait for all earlier transfers on the selected channel to complete.", immediate=0x20, rs1=0,
            operands=encoding.wait, semantics="atlas.dma.channel_complete")

    def matrix_commands(self):
        encoding = AtlasEncoding.MXU
        # VMATMUL starts at zero. VMATMUL_ACC includes the resident accumulator.
        dot = VariantEquation(("atlas.mxu0.accumulator_lane", "atlas.dot.mxu1"))
        matrix = InstructionFamily(encoding.command)
        matrix("VMATPUSH_W", "Load a resident column of weights.", function=0,
            operands=encoding.push_weight, semantics="atlas.mxu.fp8_row")
        matrix("VMATPUSH_AFP8", "Seed from FP8.", function=1,
            operands=encoding.push_fp8, semantics="atlas.mxu.fp8_accumulator_seed")
        matrix("VMATPUSH_ABF16", "Seed from a wrapped MREG pair.", function=2,
            operands=encoding.push_bf16, semantics=("atlas.mxu.bf16_pair_register", "atlas.mxu.bf16_seed_row"))
        matrix("VMATPOP_FP8", "Scale and narrow the accumulator.", function=3,
            operands=encoding.pop_fp8, semantics="atlas.mxu.fp8_readout")
        matrix("VMATPOP_BF16", "Write a wrapped MREG pair.", function=4,
            operands=encoding.pop_bf16, semantics=("atlas.mxu.bf16_pair_register", "atlas.mxu.bf16_readout_half"))
        matrix("VMATMUL", "Replace the accumulator.", function=5, operands=encoding.matmul, semantics=dot)
        matrix("VMATMUL_ACC", "Include the resident accumulator.", function=6,
            operands=encoding.matmul_accumulate, semantics=dot)
        self.matrix_instructions = self.variants(matrix, encoding.engine, _MXU0=0, _MXU1=1)

    def vector_family(self, layout, *, suffix=""):
        """Associate the encoded mnemonic with its architectural operation."""
        family = self.family(layout)

        def declare(op, effect, *, mnemonic=None, semantics=None, **encoding):
            name = mnemonic or f"V{op.upper()}{suffix}"
            instruction = family(name, effect, semantics=semantics or f"atlas.{op}.bf16", **encoding)
            self.vector_operations[instruction.name] = op

        return declare

    def vector_instructions(self):
        self.vector_operations = {}
        encoding = AtlasEncoding.VPU
        binary = self.vector_family(encoding.binary, suffix="_BF16")
        binary("add", "Lane sum.", funct7=0x00)
        binary("sub", "Lane difference.", funct7=0x02)
        binary("mul", "Lane product.", funct7=0x03)
        binary("minimum", "Lane minimum.", funct7=0x04, mnemonic="VMIN_BF16", semantics="atlas.min.bf16")
        binary("maximum", "Lane maximum.", funct7=0x06, mnemonic="VMAX_BF16", semantics="atlas.max.bf16")

        unary = self.vector_family(encoding.unary)

        def reduction(axis, op, function, effect):
            name = f"{axis}_{op}"
            suffix = "_ROW_BF16" if axis == "row" else "_BF16"
            unary(name, effect, funct7=function, mnemonic=f"VRED{op.upper()}{suffix}", semantics=f"atlas.reduce.{name}.bf16")

        reduction("column", "sum", 0x01, "Sum down columns in FP32, truncate to BF16.")
        reduction("column", "min", 0x05, "Column minimum.")
        reduction("column", "max", 0x07, "Column maximum.")
        reduction("row", "sum", 0x21, "Pairwise FP32 sum rounded to BF16.")
        reduction("row", "min", 0x24, "Row minimum.")
        reduction("row", "max", 0x26, "Row maximum.")
        unary("move", "Copy every BF16 encoding.", mnemonic="VMOV", funct7=0x40, semantics="atlas.vpu.move_bf16_row")
        unary("reciprocal", "Reciprocal.", mnemonic="VRECIP_BF16", funct7=0x41)
        unary("exp", "Exponential.", funct7=0x42)
        unary("exp2", "Base-two exponential.", funct7=0x43)
        unary("square", "Square.", mnemonic="VSQUARE_BF16", funct7=0x46)
        unary("cube", "Cube.", mnemonic="VCUBE_BF16", funct7=0x47)

        convert = self.vector_family(encoding.command)
        convert("fp8_pack", "Scale and pack BF16 to FP8.", mnemonic="VFP8PACK", funct7=0x44,
            operands=encoding.pack, semantics="atlas.vpu.fp8_pack")
        convert("fp8_unpack", "Widen and scale FP8.", mnemonic="VFP8UNPACK", funct7=0x45,
            operands=encoding.unpack, semantics="atlas.vpu.fp8_unpack")

        activation = self.vector_family(encoding.unary)
        activation("relu", "Clear sign-set BF16 lanes.", funct7=0x48)
        activation("sin", "Sine.", funct7=0x49)
        activation("cos", "Cosine.", funct7=0x4a)
        activation("tanh", "Hyperbolic tangent.", funct7=0x4b)
        activation("log2", "Base-two logarithm.", funct7=0x4c)
        activation("sqrt", "Square root.", funct7=0x4d)

        fill = self.vector_family(encoding.fill)
        fill("fill_all", "Fill both registers.", mnemonic="VLI_ALL", function=0, semantics="atlas.vpu.fill_bf16_row")
        fill("fill_row", "Fill row zero of both registers.", mnemonic="VLI_ROW", function=1, semantics="atlas.vpu.fill_first_bf16_row")
        fill("fill_col", "Fill lane zero in each row.", mnemonic="VLI_COL", function=2,
            operands=encoding.fill_single, semantics="atlas.vpu.fill_first_bf16_lane")
        fill("fill_one", "Fill lane zero in row zero.", mnemonic="VLI_ONE", function=3,
            operands=encoding.fill_single, semantics="atlas.vpu.fill_first_bf16_element")
        transpose = self.family(AtlasEncoding.transpose)
        transpose("VTRPOSE_XLU", "Transpose an FP8 tile.", funct7=0x00, semantics="atlas.xlu.transpose_fp8_row")


atlas = AtlasISA()
ISA = atlas.build()

# Instruction families consumed by the issue unit.
REGISTER_ARITHMETIC = atlas.register_arithmetic
IMMEDIATE_ARITHMETIC = atlas.immediate_arithmetic
IMMEDIATE_SHIFTS = atlas.immediate_shifts
SCALAR_LOADS, SCALAR_STORES = atlas.loads, atlas.stores
MATRIX_INSTRUCTIONS = atlas.matrix_instructions
VECTOR_OPERATIONS = atlas.vector_operations
CONTROL_TRANSFERS = tuple(insn.name for insn in ISA.instructions if CONTROL_TARGET in insn.semantics)
