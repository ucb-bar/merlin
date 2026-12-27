"""Atlas instructions in decode order. Each declaration adds one word to its family."""

from merlin.contracts.isa.operands import OPS, Result, Tile, last, own, record, undescribed
from merlin.contracts.isa.rv32 import XLEN, InstructionCatalog, InstructionFamily

from .isa_encoding import STATE as REGISTERS
from .isa_encoding import AtlasEncoding


def mreg(register):
    return Tile("mreg", register)


def pair(register):
    """Two registers in a row, which hold one BF16 tile."""
    return Tile("mreg", register, format="accumulator")


def weights(slot, engine, **view):
    return Tile("mxu_weight_slot", slot, copy=engine, **view)


def sums(slot, engine):
    return Tile("mxu_accumulator_slot", slot, copy=engine)


def lanewise(op, destination, **sources):
    """The same operation on every lane. Each operand is one register or a pair."""
    def body():
        destination(own.destination)[:] = Result(op if op in OPS else None, *(shape(getattr(own, name)) for name, shape in sources.items()))
    return body


class AtlasISA(InstructionCatalog):
    """Software-visible instructions in first-match decode order."""

    def __init__(self):
        super().__init__()
        self.scalar_instructions()
        self.memory_instructions()
        self.dma_commands()
        self.matrix_commands()
        self.vector_instructions()
        # A VLOAD write to an MREG does not wait for pending readers of that register.
        self.bypass_pending_readers("mreg", "VLOAD")

    def scalar_instructions(self):
        encoding = AtlasEncoding.Scalar
        alu = self.family(encoding.alu)
        alu("ADD", "Add modulo 2^32.")
        alu("SUB", "Subtract modulo 2^32.")
        alu("SLL", "Shift left by the low five bits.")
        alu("SLT", "Compare signed operands.")
        alu("SLTU", "Compare unsigned operands.")
        alu("XOR", "Bitwise exclusive or.")
        alu("SRL", "Logical shift right by the low five bits.")
        alu("SRA", "Arithmetic shift right by the low five bits.")
        alu("OR", "Bitwise or.")
        alu("AND", "Bitwise and.")

        self.register_arithmetic = alu.instructions
        self.immediate_arithmetic = self.derive(encoding.immediate, alu)
        self.immediate_shifts = self.derive(encoding.shift, alu)

        # Branches have one delay slot. Offsets count instruction words.
        branch = self.family(encoding.branch)
        branch("BEQ", "Branch if equal.")
        branch("BNE", "Branch if unequal.")
        branch("BLT", "Signed less than.")
        branch("BGE", "Signed greater than or equal.")
        branch("BLTU", "Unsigned less than.")
        branch("BGEU", "Unsigned greater than or equal.")

        jump = self.family(encoding.jump)
        jump("JAL", "Jump relative and link.", operands=encoding.jump_relative)
        jump("JALR", "Jump indirect and link.", operands=encoding.jump_register)
        jump("DELAY", "Delay the next scalar instruction by the encoded cycle count.", operands=encoding.delay)
        upper = self.family(encoding.upper)
        upper("LUI", "Load the upper immediate.")
        upper("AUIPC", "Add the upper immediate to the word PC.")

        # Control and status registers
        csr = self.family(encoding.csr_register,
                          note="Return the old value in rd. Status and illegal PC are read-only. Unknown CSRs read the cycle counter.")
        csr("CSRRW", "Read then replace.")
        csr("CSRRS", "Read then set bits.")
        csr("CSRRC", "Read then clear bits.")
        self.derive(encoding.csr_literal, csr)

        trap = self.family(encoding.trap)
        trap("ECALL", "Halt without retiring this instruction, reason 2.")
        trap("EBREAK", "Halt without retiring this instruction, reason 3.")
        fence = self.family(encoding.fence)
        fence("FENCE", "Advance scalar execution without waiting for accelerator completion.")

    def memory_instructions(self):
        encoding = AtlasEncoding.Memory
        byte_range = "Use the low 21 bits of (rs1 + signed byte displacement). The address must be within VMEM."
        load = self.family(encoding.load, note=byte_range)
        load("LB", "Load signed byte.")
        load("LH", "Load signed halfword.")
        load("LW", "Load word.")
        load("LBU", "Load unsigned byte.")
        load("LHU", "Load unsigned halfword.")
        load("SELD", "Load the low byte into a scale register.", operands=encoding.load_scale)
        scale = self.family(encoding.scale_immediate)
        scale("SELI", "Write the low byte to a scale register.")
        store = self.family(encoding.store, note=byte_range)
        store("SB", "Store byte.")
        store("SH", "Store halfword.")
        store("SW", "Store word.")
        self.loads, self.stores = load.instructions, store.instructions

        vector_move = self.family(encoding.vector_word,
                                  note="Start at bits 18:3 of the VMEM word address. Stay within one aligned 256 KiB VMEM window.")

        @vector_move("VLOAD", operands=encoding.load_vector)
        def vload(destination, rs1, offset):
            "Load VMEM lines into MREG rows."
            mreg(destination)[:] = Tile("vmem", rs1 + offset)

        @vector_move("VSTORE", operands=encoding.store_vector)
        def vstore(source, rs1, offset):
            "Store MREG rows into VMEM lines."
            Tile("vmem", rs1 + offset)[:] = mreg(source)

    def dma_commands(self):
        encoding = AtlasEncoding.DMA
        dma = self.family(encoding.transfer,
                          note="The low 13 bits of rs2 give the byte count. Completion covers the entire destination range.")

        def host(low, size):
            high = last.DMA_CONFIG_ANY.host_base_register
            return Tile("host", (high << 32) + low, rows=1, columns=size.low(13))

        @dma("DMA_LOAD_ANY", operands=encoding.load)
        def dma_load(local_address_register, host_address_register, size_register):
            "Transfer host bytes to VMEM."
            Tile("vmem", local_address_register)[:] = host(host_address_register, size_register)

        @dma("DMA_STORE_ANY", operands=encoding.store)
        def dma_store(local_address_register, host_address_register, size_register):
            "Transfer VMEM bytes to the host."
            host(host_address_register, size_register)[:] = Tile("vmem", local_address_register)

        dma_control = self.family(encoding.control)

        @dma_control("DMA_CONFIG_ANY", operands=encoding.set_base)
        def dma_config():
            "Set the shared upper host address."

        @dma_control("DMA_WAIT_ANY", operands=encoding.wait)
        def dma_wait():
            "Wait for all earlier transfers on the selected channel to complete."

    def matrix_commands(self):
        encoding = AtlasEncoding.MXU
        matrix = InstructionFamily(encoding.command)

        @matrix("VMATPUSH_W", operands=encoding.push_weight)
        def push_weights(source, weight_slot, engine):
            "Load a resident column of weights."
            weights(weight_slot, engine)[:] = mreg(source)

        @matrix("VMATPUSH_AFP8", operands=encoding.push_fp8)
        def push_fp8(source, accumulator, engine):
            "Seed from FP8."
            sums(accumulator, engine)[:] = undescribed(mreg(source))

        @matrix("VMATPUSH_ABF16", operands=encoding.push_bf16)
        def push_bf16(source, accumulator, engine):
            "Seed from a wrapped MREG pair."
            sums(accumulator, engine)[:] = pair(source)

        @matrix("VMATPOP_FP8", operands=encoding.pop_fp8)
        def pop_fp8(destination, accumulator, engine):
            "Scale and narrow the accumulator."
            mreg(destination)[:] = undescribed(sums(accumulator, engine))

        @matrix("VMATPOP_BF16", operands=encoding.pop_bf16)
        def pop_bf16(destination, accumulator, engine):
            "Write a wrapped MREG pair."
            pair(destination)[:] = sums(accumulator, engine)

        @matrix("VMATMUL", operands=encoding.matmul)
        def multiply(activation, weight_slot, accumulator, engine):
            "Replace the accumulator."
            sums(accumulator, engine)[:] = mreg(activation) @ weights(weight_slot, engine, transposed=True)

        @matrix("VMATMUL_ACC", operands=encoding.matmul_accumulate)
        def multiply_accumulate(activation, weight_slot, accumulator, engine):
            "Include the resident accumulator."
            result = sums(accumulator, engine)
            result += mreg(activation) @ weights(weight_slot, engine, transposed=True)

        self.matrix_instructions = self.variants(matrix, encoding.engine, **encoding.engines)

    def vector_family(self, layout, **shapes):
        """Associate the encoded mnemonic with its architectural operation."""
        family = self.family(layout)

        def declare(mnemonic, op, effect, *, operands=None, shapes=shapes):
            family(mnemonic, effect, body=lanewise(op, **shapes), operands=operands)
            self.vector_operations[mnemonic] = op

        return declare

    def vector_instructions(self):
        self.vector_operations = {}
        encoding = AtlasEncoding.VPU
        binary = self.vector_family(encoding.binary, destination=pair, lhs=pair, rhs=pair)
        binary("VADD_BF16", "add", "Lane sum.")
        binary("VSUB_BF16", "sub", "Lane difference.")
        binary("VMUL_BF16", "mul", "Lane product.")
        binary("VMIN_BF16", "minimum", "Lane minimum.")
        binary("VMAX_BF16", "maximum", "Lane maximum.")

        unary = self.vector_family(encoding.unary, destination=pair, source=pair)
        unary("VREDSUM_BF16", "column_sum", "Sum down columns in FP32, truncate to BF16.")
        unary("VREDMIN_BF16", "column_min", "Column minimum.")
        unary("VREDMAX_BF16", "column_max", "Column maximum.")
        unary("VREDSUM_ROW_BF16", "row_sum", "Pairwise FP32 sum rounded to BF16.")
        unary("VREDMIN_ROW_BF16", "row_min", "Row minimum.")
        unary("VREDMAX_ROW_BF16", "row_max", "Row maximum.")
        unary("VMOV", "move", "Copy every BF16 encoding.")
        unary("VRECIP_BF16", "reciprocal", "Reciprocal.")
        unary("VEXP", "exp", "Exponential.")
        unary("VEXP2", "exp2", "Base-two exponential.")
        unary("VSQUARE_BF16", "square", "Square.")
        unary("VCUBE_BF16", "cube", "Cube.")

        convert = self.vector_family(encoding.convert)
        convert("VFP8PACK", "fp8_pack", "Scale and pack BF16 to FP8.", operands=encoding.pack,
                shapes=dict(destination=mreg, source=pair))
        convert("VFP8UNPACK", "fp8_unpack", "Widen and scale FP8.", operands=encoding.unpack,
                shapes=dict(destination=pair, source=mreg))

        unary("VRELU", "relu", "Clear sign-set BF16 lanes.")
        unary("VSIN", "sin", "Sine.")
        unary("VCOS", "cos", "Cosine.")
        unary("VTANH", "tanh", "Hyperbolic tangent.")
        unary("VLOG2", "log2", "Base-two logarithm.")
        unary("VSQRT", "sqrt", "Square root.")

        fill = self.vector_family(encoding.fill, destination=pair)
        one = dict(destination=mreg)
        fill("VLI_ALL", "fill_all", "Fill both registers.")
        fill("VLI_ROW", "fill_row", "Fill row zero of both registers.")
        fill("VLI_COL", "fill_col", "Fill lane zero in each row.", operands=encoding.fill_single, shapes=one)
        fill("VLI_ONE", "fill_one", "Fill lane zero in row zero.", operands=encoding.fill_single, shapes=one)
        transpose = self.family(AtlasEncoding.transpose)
        transpose("VTRPOSE_XLU", "Transpose an FP8 tile.", body=lanewise("transpose", mreg, source=mreg))


# Redirects take effect after one delay slot. Offsets count words, and MREG pairs stay aligned.
STREAM = {
    "delay_slots": 1, "redirect_offset_unit": "instruction_word",
    "aligned_register_files": ["mreg"],
    "register_access": {
        "index_unit": "csr_index",
        "writable": [0xC00, 0xC01, 0xC10, 0xC11], "read_only": [0xC02, 0xC03],
        "zero_source_reads": {"CSRRS": "rs1", "CSRRC": "rs1", "CSRRSI": "immediate", "CSRRCI": "immediate"},
    },
}

STATE = record(REGISTERS)
atlas = AtlasISA()
ISA = atlas.build()
