"""Atlas instructions in decode order. Each declaration adds one word to its family."""

from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.issue_rules import IssueGap, LoadPort, LoadSetting
from merlin.contracts.isa.operands import Tile, Value, family, last, own
from merlin.contracts.isa.rv32 import InstructionCatalog

from .config import CONFIG, WORD_BYTES
from .isa_encoding import AtlasEncoding, MReg
from .nums import E8M0_ONE, VPU

ops = VPU.ops
MREG = MReg.bank.register_file
MXU = AtlasEncoding.MXU


def mreg(register: Value) -> Tile:
    return Tile(MREG, register)


def pair(register: Value) -> Tile:
    """Consecutive registers hold the two BF16 halves of every row."""
    return Tile(MREG, register, format="accumulator")


# Each matrix engine has private weights and sums. The activation comes from MREG.
resident = Tile(MXU.weights.register_file, own.weight_slot, copy=own.engine)
A = mreg(own.activation)
B = resident.T
C = Tile(MXU.accumulators.register_file, own.accumulator, copy=own.engine)

# BF16 and FP8 views of the same instruction fields.
dst, src = pair(own.destination), pair(own.source)
lhs, rhs = pair(own.lhs), pair(own.rhs)
packed_dst, packed_src = mreg(own.destination), mreg(own.source)
single = Tile(MREG, own.destination, columns=CONFIG.bf16_lanes, format="accumulator")
imm = own.immediate
scale = last.SELI["scale_register"].scale_bits


class AtlasISA(InstructionCatalog, encoding=AtlasEncoding):
    """Software-visible instructions in first-match decode order."""

    # Canonical output uses zero in every unnamed bit. No hardware tolerance is assumed.
    configuration = CONFIG
    mreg, weights, accumulators = MReg.bank, MXU.weights, MXU.accumulators
    padding = Padding()

    @family
    def scalar_instructions(self, op: type[AtlasEncoding]) -> None:
        encoding = op.Scalar
        self.integer_arithmetic(encoding)

        # Branches have one delay slot. Offsets count instruction words.
        self.riscv(encoding.branch)
        self.riscv(encoding.jump, extensions={"DELAY": "Delay the next scalar instruction by the encoded cycle count."})
        self.issue.on("DELAY", IssueGap("cycles"))
        self.riscv(encoding.upper)
        csr = "Return the old value in rd. Status and illegal PC are read-only. Unknown CSRs read the cycle counter."
        self.riscv(encoding.csr_register, note=csr)
        self.riscv(encoding.csr_literal, note=csr)

        self.riscv(
            encoding.trap,
            ECALL="Halt without retiring this instruction, reason 2.",
            EBREAK="Halt without retiring this instruction, reason 3.",
        )
        self.riscv(encoding.fence, FENCE="Advance scalar execution without waiting for accelerator completion.")

    @family
    def memory_instructions(self, op: type[AtlasEncoding]) -> None:
        encoding = op.Memory
        byte_bits = (CONFIG.vmem.size - 1).bit_length()
        byte_range = f"Use the low {byte_bits} bits of (rs1 + signed byte displacement). The address must be within VMEM."
        self.loads = self.riscv(encoding.load, note=byte_range, extensions={"SELD": "Load the low byte into a scale register."})

        @self.family(encoding.scale_immediate).instruction
        def SELI(scale_register: Value, scale_bits: Value) -> None:
            "Write the low byte to a scale register."

        self.issue.on(SELI.name, bank=encoding.scale_dst.name)
        self.issue.on("SELD", LoadSetting(
            memory="vmem", base="rs1", offset="offset", alignment=WORD_BYTES, bytes=1,
            address_bits=byte_bits, setting=SELI.name,
            selector=encoding.scale_dst.name, field=encoding.scale_bits.name,
        ))

        self.stores = self.riscv(encoding.store, note=byte_range)
        self.issue.load_port(encoding.load.selectors, LoadPort("scalar", interval=3, writeback=3))

        low, width = CONFIG.vmem.row_slice(unit_bytes=WORD_BYTES)
        vector_move = self.family(
            encoding.vector_word,
            note=f"Bits {low + width - 1}:{low} of the word address select the first VMEM line. Align to one register "
                 "and keep the entire transfer inside one VMEM bank.",
        )

        @vector_move.instruction
        def VLOAD(destination: Value, rs1: Value, offset: Value) -> None:
            "Load VMEM lines into MREG rows."
            mreg(destination)[:] = Tile("vmem", rs1 + offset)

        # A VLOAD write does not wait for pending readers of that register.
        self.bypass_pending_readers(MREG, VLOAD.name)

        @vector_move.instruction
        def VSTORE(source: Value, rs1: Value, offset: Value) -> None:
            "Store MREG rows into VMEM lines."
            Tile("vmem", rs1 + offset)[:] = mreg(source)

    @family
    def dma_commands(self, op: type[AtlasEncoding]) -> None:
        encoding = op.DMA
        dma = self.family(encoding.transfer,
                          note="The low 13 bits of rs2 give the byte count. Completion covers the entire destination range.")

        def host(low: Value, size: Value) -> Tile:
            high = last.DMA_CONFIG_ANY.host_base_register
            return Tile("host", (high << 32) + low, rows=1, columns=size.low(13))

        @dma.instruction
        def DMA_LOAD_ANY(
            local_address_register: Value, channel: Value, host_address_register: Value, size_register: Value,
        ) -> None:
            "Transfer host bytes to VMEM."
            Tile("vmem", local_address_register)[:] = host(host_address_register, size_register)

        @dma.instruction
        def DMA_STORE_ANY(
            host_address_register: Value, channel: Value, local_address_register: Value, size_register: Value,
        ) -> None:
            "Transfer VMEM bytes to the host."
            host(host_address_register, size_register)[:] = Tile("vmem", local_address_register)

        dma_control = self.family(encoding.control)

        @dma_control.instruction
        def DMA_CONFIG_ANY(channel: Value, host_base_register: Value) -> None:
            "Set the shared upper host address."

        @dma_control.instruction
        def DMA_WAIT_ANY(channel: Value) -> None:
            "Wait for the channel's transfer. An idle channel returns immediately."

        # DMA.scala advances enqueueIdx on every launch. Wait before reusing either the tag or its slot.
        self.dma = self.issue.wait(
            DMA_WAIT_ANY, encoding.transfer.selectors, channel=encoding.channel.name,
            ring_slots=self.configuration.dma_channels, initial={"DMA_CONFIG_ANY.host_base_register": 0},
        )

    @family
    def tiles(self, op: type[AtlasEncoding]) -> None:
        self.equations(self.Matrix, MXU.command, numerics=ops)
        layouts = (word for group in op.VPU.groups for word in group)
        self.vector_operations = self.equations(self.Vector, *layouts, numerics=ops)
        self.permutations = self.equations(self.Permutations, op.transpose, numerics=ops)

    class Matrix:
        VMATPUSH_W     = resident.write(packed_src, "Load a resident column of weights.")
        VMATPUSH_AFP8  = C.write(ops.seed_fp8(packed_src, E8M0_ONE), "Seed from FP8.")
        VMATPUSH_ABF16 = C.write(src, "Seed from a wrapped MREG pair.")
        VMATPOP_FP8    = packed_dst.write(ops.narrow_fp8(C, scale), "Scale and narrow the accumulator.")
        VMATPOP_BF16   = dst.write(C, "Write a wrapped MREG pair.")

        VMATMUL     = C.write(A @ B)
        VMATMUL_ACC = C.write(C + A @ B)

    class Vector:
        VADD_BF16 = dst.write(lhs + rhs)
        VSUB_BF16 = dst.write(lhs - rhs)
        VMUL_BF16 = dst.write(lhs * rhs)
        VMIN_BF16 = dst.write(ops.minimum(lhs, rhs))
        VMAX_BF16 = dst.write(ops.maximum(lhs, rhs))

        VREDSUM_BF16 = dst.write(ops.column_sum(src), "Add rows to +0 in FP32, then truncate to BF16.")
        VREDMIN_BF16 = dst.write(ops.column_min(src))
        VREDMAX_BF16 = dst.write(ops.column_max(src))

        VREDSUM_ROW_BF16 = dst.write(ops.row_sum(src), "Pairwise FP32 sum rounded to BF16.")
        VREDMIN_ROW_BF16 = dst.write(ops.row_min(src))
        VREDMAX_ROW_BF16 = dst.write(ops.row_max(src))

        VMOV         = dst.write(src, "Copy every BF16 encoding.")
        VRECIP_BF16  = dst.write(ops.reciprocal(src))
        VEXP         = dst.write(ops.exp(src))
        VEXP2        = dst.write(ops.exp2(src))
        VSQUARE_BF16 = dst.write(ops.square(src))
        VCUBE_BF16   = dst.write(ops.cube(src))

        VFP8PACK   = packed_dst.write(ops.fp8_pack(src, scale), "Scale and pack BF16 to FP8.")
        VFP8UNPACK = dst.write(ops.fp8_unpack(packed_src, scale), "Widen and scale FP8.")

        VRELU = dst.write(ops.relu(src), "Clear sign-set BF16 lanes.")
        VSIN  = dst.write(ops.sin(src))
        VCOS  = dst.write(ops.cos(src))
        VTANH = dst.write(ops.tanh(src))
        VLOG2 = dst.write(ops.log2(src))
        VSQRT = dst.write(ops.sqrt(src))

        VLI_ALL = dst.write(ops.fill_all(imm), "Fill both registers.")
        VLI_ROW = dst.write(ops.fill_row(imm), "Fill row zero of both registers and clear the remaining rows.")
        VLI_COL = single.write(ops.fill_col(imm), "Fill lane zero in each row and clear all other lanes.")
        VLI_ONE = single.write(ops.fill_one(imm), "Fill lane zero in row zero and clear all other lanes.")

    class Permutations:
        VTRPOSE_XLU = packed_dst.write(ops.transpose(packed_src), "Transpose an FP8 tile.")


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

UNRESOLVED = (
    "Controller transitions do not bound physical completion times or internal command effects. Encoding checks do not prove legal scheduling.",
)
