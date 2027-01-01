"""Atlas instructions in decode order. Each declaration adds one word to its family."""

from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.issue_rules import IssueGap, LoadPort, LoadSetting
from merlin.contracts.isa.operands import Result, Tile, Value, lanes, last, own, record
from merlin.contracts.isa.rv32 import InstructionCatalog, InstructionFamily
from merlin.contracts.isa.transitions import wait

from .config import CONFIG
from .isa_encoding import STATE as REGISTERS
from .isa_encoding import AtlasEncoding, MReg
from .nums import DIRECT, E8M0_ONE


class AtlasISA(InstructionCatalog):
    """Software-visible instructions in first-match decode order."""

    # Canonical output uses zero in every unnamed bit. No hardware tolerance is assumed.
    configuration = CONFIG
    encoding = AtlasEncoding
    padding = Padding()

    def __init__(self) -> None:
        super().__init__()
        self.scalar_instructions()
        self.issue.riscv(i.name for i in self.instructions if i.name != "DELAY")
        self.memory_instructions()
        self.issue.riscv(i.name for i in (*self.loads, *self.stores) if i.name != "SELD")
        self.dma_commands()
        self.matrix_commands()
        self.vector_instructions()
        # A VLOAD write to an MREG does not wait for pending readers of that register.
        self.bypass_pending_readers("mreg", "VLOAD")

    def scalar_instructions(self) -> None:
        encoding = self.encoding.Scalar
        self.integer_arithmetic(encoding)

        # Branches have one delay slot. Offsets count instruction words.
        self.family(
            encoding.branch,
            BEQ="Branch if equal.",     BNE="Branch if unequal.",
            BLT="Signed less than.",    BGE="Signed greater than or equal.",
            BLTU="Unsigned less than.", BGEU="Unsigned greater than or equal.",
        )

        jump = self.family(encoding.jump)
        jump("JAL", "Jump relative and link.", operands=encoding.jump_relative)
        jump("JALR", "Jump indirect and link.", operands=encoding.jump_register)
        jump("DELAY", "Delay the next scalar instruction by the encoded cycle count.", operands=encoding.delay)
        self.issue.on("DELAY", IssueGap("cycles"))

        self.family(encoding.upper, LUI="Load the upper immediate.", AUIPC="Add the upper immediate to the word PC.")

        csr = self.family(
            encoding.csr_register,
            note="Return the old value in rd. Status and illegal PC are read-only. Unknown CSRs read the cycle counter.",
            CSRRW="Read then replace.", CSRRS="Read then set bits.", CSRRC="Read then clear bits.",
        )
        self.derive(encoding.csr_literal, csr)

        self.family(
            encoding.trap,
            ECALL="Halt without retiring this instruction, reason 2.",
            EBREAK="Halt without retiring this instruction, reason 3.",
        )
        self.family(encoding.fence, FENCE="Advance scalar execution without waiting for accelerator completion.")

    def memory_instructions(self) -> None:
        encoding = self.encoding.Memory
        byte_range = "Use the low 21 bits of (rs1 + signed byte displacement). The address must be within VMEM."
        load = self.family(encoding.load, note=byte_range)
        load("LB", "Load signed byte.")
        load("LH", "Load signed halfword.")
        load("LW", "Load word.")
        load("LBU", "Load unsigned byte.")
        load("LHU", "Load unsigned halfword.")
        load("SELD", "Load the low byte into a scale register.", operands=encoding.load_scale)
        scale = self.family(encoding.scale_immediate)

        @scale.instruction()
        def SELI(scale_register: Value, scale_bits: Value) -> None:
            "Write the low byte to a scale register."

        self.issue.on("SELI", bank="scale_register")
        self.issue.on("SELD", LoadSetting(
            memory="vmem", base="rs1", offset="offset", alignment=4, bytes=1,
            address_bits=(CONFIG.vmem.size - 1).bit_length(), setting="SELI",
            selector="scale_register", field="scale_bits",
        ))
        store = self.family(encoding.store, note=byte_range, SB="Store byte.", SH="Store halfword.", SW="Store word.")
        self.loads, self.stores = load.instructions, store.instructions
        self.issue.load_port((op.name for op in self.loads), LoadPort("scalar", interval=3, writeback=3))

        vector_move = self.family(
            encoding.vector_word,
            note="Bits 18:3 of the word address select the first VMEM line. Align to one register "
                 "and keep the entire transfer inside one VMEM bank.",
        )

        @vector_move.instruction(encoding.load_vector)
        def VLOAD(destination: Value, rs1: Value, offset: Value) -> None:
            "Load VMEM lines into MREG rows."
            mreg(destination)[:] = Tile("vmem", rs1 + offset)

        @vector_move.instruction(encoding.store_vector)
        def VSTORE(source: Value, rs1: Value, offset: Value) -> None:
            "Store MREG rows into VMEM lines."
            Tile("vmem", rs1 + offset)[:] = mreg(source)

    def dma_commands(self) -> None:
        encoding = self.encoding.DMA
        dma = self.family(encoding.transfer,
                          note="The low 13 bits of rs2 give the byte count. Completion covers the entire destination range.")

        def host(low: Value, size: Value) -> Tile:
            high = last.DMA_CONFIG_ANY.host_base_register
            return Tile("host", (high << 32) + low, rows=1, columns=size.low(13))

        @dma.instruction(encoding.load)
        def DMA_LOAD_ANY(
            local_address_register: Value, channel: Value, host_address_register: Value, size_register: Value,
        ) -> None:
            "Transfer host bytes to VMEM."
            Tile("vmem", local_address_register)[:] = host(host_address_register, size_register)

        @dma.instruction(encoding.store)
        def DMA_STORE_ANY(
            host_address_register: Value, channel: Value, local_address_register: Value, size_register: Value,
        ) -> None:
            "Transfer VMEM bytes to the host."
            host(host_address_register, size_register)[:] = Tile("vmem", local_address_register)

        dma_control = self.family(encoding.control)

        @dma_control.instruction(encoding.set_base)
        def DMA_CONFIG_ANY(channel: Value, host_base_register: Value) -> None:
            "Set the shared upper host address."

        @dma_control.instruction(encoding.wait)
        def DMA_WAIT_ANY(channel: Value) -> None:
            "Wait for the channel's transfer. An idle channel returns immediately."

        # DMA.scala advances enqueueIdx on every launch. Wait before reusing either the tag or its slot.
        self.issue.controller("DMA_WAIT_ANY", wait(
            ["DMA_LOAD_ANY", "DMA_STORE_ANY"], channel="channel", ring_slots=self.configuration.dma_channels,
            initial={"DMA_CONFIG_ANY.host_base_register": 0},
        ))

    def matrix_commands(self) -> None:
        encoding = self.encoding.MXU
        matrix = InstructionFamily(encoding.command)

        @matrix.instruction(encoding.push_weight)
        def VMATPUSH_W(source: Value, weight_slot: Value, engine: Value) -> None:
            "Load a resident column of weights."
            weights(weight_slot, engine)[:] = mreg(source)

        @matrix.instruction(encoding.push_fp8)
        def VMATPUSH_AFP8(source: Value, accumulator: Value, engine: Value) -> None:
            "Seed from FP8."
            sums(accumulator, engine)[:] = convert("seed_fp8", mreg(source), E8M0_ONE)

        @matrix.instruction(encoding.push_bf16)
        def VMATPUSH_ABF16(source: Value, accumulator: Value, engine: Value) -> None:
            "Seed from a wrapped MREG pair."
            sums(accumulator, engine)[:] = pair(source)

        @matrix.instruction(encoding.pop_fp8)
        def VMATPOP_FP8(destination: Value, scale_register: Value, accumulator: Value, engine: Value) -> None:
            "Scale and narrow the accumulator."
            scale = last.SELI["scale_register"].scale_bits
            mreg(destination)[:] = convert("narrow_fp8", sums(accumulator, engine), scale)

        @matrix.instruction(encoding.pop_bf16)
        def VMATPOP_BF16(destination: Value, accumulator: Value, engine: Value) -> None:
            "Write a wrapped MREG pair."
            pair(destination)[:] = sums(accumulator, engine)

        @matrix.instruction(encoding.matmul)
        def VMATMUL(activation: Value, accumulator: Value, weight_slot: Value, engine: Value) -> None:
            "Replace the accumulator."
            sums(accumulator, engine)[:] = mreg(activation) @ weights(weight_slot, engine, transposed=True)

        @matrix.instruction(encoding.matmul_accumulate)
        def VMATMUL_ACC(activation: Value, accumulator: Value, weight_slot: Value, engine: Value) -> None:
            "Include the resident accumulator."
            result = sums(accumulator, engine)
            result += mreg(activation) @ weights(weight_slot, engine, transposed=True)

        self.matrix_instructions = self.variants(matrix, encoding.engine, **encoding.engines)

    def vector_instructions(self) -> None:
        enc = self.encoding.VPU
        dst, src = pair(own.destination), pair(own.source)
        lhs, rhs = pair(own.lhs), pair(own.rhs)
        packed_dst, packed_src = mreg(own.destination), mreg(own.source)
        single = half(own.destination)
        scale = last.SELI["scale_register"].scale_bits
        imm = own.immediate

        class Vector:
            VADD_BF16 = dst.write(lhs + rhs, "Lane sum.")
            VSUB_BF16 = dst.write(lhs - rhs, "Lane difference.")
            VMUL_BF16 = dst.write(lhs * rhs, "Lane product.")
            VMIN_BF16 = dst.write(lanes("minimum", lhs, rhs), "Lane minimum.")
            VMAX_BF16 = dst.write(lanes("maximum", lhs, rhs), "Lane maximum.")

            VREDSUM_BF16 = dst.write(lanes("column_sum", src), "Add rows to +0 in FP32, then truncate to BF16.")
            VREDMIN_BF16 = dst.write(lanes("column_min", src), "Column minimum.")
            VREDMAX_BF16 = dst.write(lanes("column_max", src), "Column maximum.")

            VREDSUM_ROW_BF16 = dst.write(lanes("row_sum", src), "Pairwise FP32 sum rounded to BF16.")
            VREDMIN_ROW_BF16 = dst.write(lanes("row_min", src), "Row minimum.")
            VREDMAX_ROW_BF16 = dst.write(lanes("row_max", src), "Row maximum.")

            VMOV         = dst.write(src, "Copy every BF16 encoding.")
            VRECIP_BF16  = dst.write(lanes("reciprocal", src), "Reciprocal.")
            VEXP         = dst.write(lanes("exp", src), "Exponential.")
            VEXP2        = dst.write(lanes("exp2", src), "Base-two exponential.")
            VSQUARE_BF16 = dst.write(lanes("square", src), "Square.")
            VCUBE_BF16   = dst.write(lanes("cube", src), "Cube.")

            VFP8PACK   = packed_dst.write(lanes("fp8_pack", src, scale), "Scale and pack BF16 to FP8.")
            VFP8UNPACK = dst.write(lanes("fp8_unpack", packed_src, scale), "Widen and scale FP8.")

            VRELU = dst.write(lanes("relu", src), "Clear sign-set BF16 lanes.")
            VSIN  = dst.write(lanes("sin", src), "Sine.")
            VCOS  = dst.write(lanes("cos", src), "Cosine.")
            VTANH = dst.write(lanes("tanh", src), "Hyperbolic tangent.")
            VLOG2 = dst.write(lanes("log2", src), "Base-two logarithm.")
            VSQRT = dst.write(lanes("sqrt", src), "Square root.")

            VLI_ALL = dst.write(lanes("fill_all", imm), "Fill both registers.")
            VLI_ROW = dst.write(lanes("fill_row", imm), "Fill row zero of both registers and clear the remaining rows.")
            VLI_COL = single.write(lanes("fill_col", imm), "Fill lane zero in each row and clear all other lanes.")
            VLI_ONE = single.write(lanes("fill_one", imm), "Fill lane zero in row zero and clear all other lanes.")

        class Permutations:
            VTRPOSE_XLU = packed_dst.write(lanes("transpose", packed_src), "Transpose an FP8 tile.")

        self.vector_operations = self.tile_equations(
            Vector, enc.binary, enc.unary, enc.pack, enc.unpack, enc.fill_pair, enc.fill_single, numerics=DIRECT,
        )
        self.permutations = self.tile_equations(Permutations, self.encoding.transpose, numerics=DIRECT)


def convert(operation: str, source: Tile, scale: Value | int) -> Result:
    """Bind a matrix transfer to its named conversion rule in nums.py."""
    return Result(None, source, scale, identity=operation, numerical=DIRECT[operation])


def mreg(register: Value) -> Tile:
    return Tile("mreg", register)


def pair(register: Value) -> Tile:
    """Two registers in a row, which hold one BF16 tile."""
    return Tile("mreg", register, format="accumulator")


def half(register: Value) -> Tile:
    return Tile("mreg", register, columns=MReg.bank.storage.lanes // 2, format="accumulator")


def weights(slot: Value, engine: Value, *, transposed: bool = False) -> Tile:
    return Tile("mxu_weight_slot", slot, copy=engine, transposed=transposed)


def sums(slot: Value, engine: Value) -> Tile:
    return Tile("mxu_accumulator_slot", slot, copy=engine)


# ScalarCore.scala at 0079c054 checks alignment on VPU pairs only (see AtlasEncoding.VPU).
STREAM = {
    "delay_slots": 1, "redirect_offset_unit": "instruction_word",
    # The two vector sources advance together. Identical sources share a read.
    "lockstep_reads": [
        MReg.bank.lockstep_reads(AtlasEncoding.VPU.binary, banks=CONFIG.mreg_banks, broadcast=True),
    ],
    "register_access": {
        "index_unit": "csr_index",
        "writable": [0xC00, 0xC01, 0xC10, 0xC11], "read_only": [0xC02, 0xC03],
        "zero_source_reads": {"CSRRS": "rs1", "CSRRC": "rs1", "CSRRSI": "immediate", "CSRRCI": "immediate"},
    },
}

CATALOG = AtlasISA()
STATE = record(REGISTERS)
ISA = CATALOG.build()
UNRESOLVED = (
    "Controller transitions do not bound physical completion times or internal command effects. Encoding checks do not prove legal scheduling.",
)
