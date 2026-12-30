"""Atlas instructions in decode order. Each declaration adds one word to its family."""

from collections.abc import Callable

from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.issue_rules import IssueGap, LoadPort, LoadSetting
from merlin.contracts.isa.operands import OPS, Result, Tile, Value, last, own, record
from merlin.contracts.isa.rv32 import Commands, InstructionCatalog, InstructionFamily, Operand as WordOperand
from merlin.contracts.isa.transitions import wait

from .config import CONFIG
from .isa_encoding import STATE as REGISTERS
from .isa_encoding import AtlasEncoding, MReg
from .nums import DIRECT

Shape = Callable[[Value], Tile]


def mreg(register: Value) -> Tile:
    return Tile("mreg", register)


def pair(register: Value) -> Tile:
    """Two registers in a row, which hold one BF16 tile."""
    return Tile("mreg", register, format="accumulator")


def weights(slot: Value, engine: Value, *, transposed: bool = False) -> Tile:
    return Tile("mxu_weight_slot", slot, copy=engine, transposed=transposed)


def sums(slot: Value, engine: Value) -> Tile:
    return Tile("mxu_accumulator_slot", slot, copy=engine)


def lanewise(op: str, destination: Shape, **sources: Shape) -> Callable[[], None]:
    """The same operation on every lane. Each operand is one register or a pair."""
    def body() -> None:
        args: list[Tile | Value] = [shape(getattr(own, name)) for name, shape in sources.items()]
        if op.startswith("fill_"):
            args.append(own.immediate)
        if op in ("fp8_pack", "fp8_unpack"):
            args.append(last.SELI["scale_register"].scale_bits)
        destination(own.destination)[:] = Result(op if op in OPS else None, *args,
                                               identity=op if op not in OPS else None, numerical=DIRECT.get(op))
    return body


class AtlasISA(InstructionCatalog):
    """Software-visible instructions in first-match decode order."""

    # Canonical output uses zero in every unnamed bit. No hardware tolerance is assumed.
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
        self.issue.on("DELAY", IssueGap("cycles"))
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
        @scale("SELI")
        def set_scale() -> None:
            "Write the low byte to a scale register."
        self.issue.on("SELI", bank="scale_register")
        self.issue.on("SELD", LoadSetting(
            memory="vmem", base="rs1", offset="offset", alignment=4, bytes=1,
            address_bits=(CONFIG.vmem.size - 1).bit_length(), setting="SELI",
            selector="scale_register", field="scale_bits",
        ))
        store = self.family(encoding.store, note=byte_range)
        store("SB", "Store byte.")
        store("SH", "Store halfword.")
        store("SW", "Store word.")
        self.loads, self.stores = load.instructions, store.instructions
        self.issue.load_port((op.name for op in self.loads), LoadPort("scalar", interval=3, writeback=3))

        vector_move = self.family(
            encoding.vector_word,
            note="Bits 18:3 of the word address select the first VMEM line. Align to one register "
                 "and keep the entire transfer inside one VMEM bank.",
        )

        @vector_move("VLOAD", operands=encoding.load_vector)
        def vload(destination: Value, rs1: Value, offset: Value) -> None:
            "Load VMEM lines into MREG rows."
            mreg(destination)[:] = Tile("vmem", rs1 + offset)

        @vector_move("VSTORE", operands=encoding.store_vector)
        def vstore(source: Value, rs1: Value, offset: Value) -> None:
            "Store MREG rows into VMEM lines."
            Tile("vmem", rs1 + offset)[:] = mreg(source)

    def dma_commands(self) -> None:
        encoding = self.encoding.DMA
        dma = self.family(encoding.transfer,
                          note="The low 13 bits of rs2 give the byte count. Completion covers the entire destination range.")

        def host(low: Value, size: Value) -> Tile:
            high = last.DMA_CONFIG_ANY.host_base_register
            return Tile("host", (high << 32) + low, rows=1, columns=size.low(13))

        @dma("DMA_LOAD_ANY", operands=encoding.load)
        def dma_load(local_address_register: Value, host_address_register: Value, size_register: Value) -> None:
            "Transfer host bytes to VMEM."
            Tile("vmem", local_address_register)[:] = host(host_address_register, size_register)

        @dma("DMA_STORE_ANY", operands=encoding.store)
        def dma_store(local_address_register: Value, host_address_register: Value, size_register: Value) -> None:
            "Transfer VMEM bytes to the host."
            host(host_address_register, size_register)[:] = Tile("vmem", local_address_register)

        dma_control = self.family(encoding.control)

        @dma_control("DMA_CONFIG_ANY", operands=encoding.set_base)
        def dma_config() -> None:
            "Set the shared upper host address."

        @dma_control("DMA_WAIT_ANY", operands=encoding.wait)
        def dma_wait() -> None:
            "Wait for all earlier transfers on the selected channel to complete."

        self.issue.controller("DMA_WAIT_ANY", wait(
            # DMA.scala:149,224–228 wraps enqueueIdx regardless of the channel being issued.
            ["DMA_LOAD_ANY", "DMA_STORE_ANY"], channel="channel", ring_slots=CONFIG.dma_channels,
            initial={"DMA_CONFIG_ANY.host_base_register": 0},
        ))

    def matrix_commands(self) -> None:
        encoding = self.encoding.MXU
        matrix = InstructionFamily(encoding.command)

        @matrix("VMATPUSH_W", operands=encoding.push_weight)
        def push_weights(source: Value, weight_slot: Value, engine: Value) -> None:
            "Load a resident column of weights."
            weights(weight_slot, engine)[:] = mreg(source)

        @matrix("VMATPUSH_AFP8", operands=encoding.push_fp8)
        def push_fp8(source: Value, accumulator: Value, engine: Value) -> None:
            "Seed from FP8."
            sums(accumulator, engine)[:] = Result(None, mreg(source), 127, identity="seed_fp8",
                                                numerical=DIRECT["seed_fp8"])

        @matrix("VMATPUSH_ABF16", operands=encoding.push_bf16)
        def push_bf16(source: Value, accumulator: Value, engine: Value) -> None:
            "Seed from a wrapped MREG pair."
            sums(accumulator, engine)[:] = pair(source)

        @matrix("VMATPOP_FP8", operands=encoding.pop_fp8)
        def pop_fp8(destination: Value, accumulator: Value, engine: Value) -> None:
            "Scale and narrow the accumulator."
            mreg(destination)[:] = Result(None, sums(accumulator, engine), last.SELI["scale_register"].scale_bits,
                                         identity="narrow_fp8", numerical=DIRECT["narrow_fp8"])

        @matrix("VMATPOP_BF16", operands=encoding.pop_bf16)
        def pop_bf16(destination: Value, accumulator: Value, engine: Value) -> None:
            "Write a wrapped MREG pair."
            pair(destination)[:] = sums(accumulator, engine)

        @matrix("VMATMUL", operands=encoding.matmul)
        def multiply(activation: Value, weight_slot: Value, accumulator: Value, engine: Value) -> None:
            "Replace the accumulator."
            sums(accumulator, engine)[:] = mreg(activation) @ weights(weight_slot, engine, transposed=True)

        @matrix("VMATMUL_ACC", operands=encoding.matmul_accumulate)
        def multiply_accumulate(activation: Value, weight_slot: Value, accumulator: Value, engine: Value) -> None:
            "Include the resident accumulator."
            result = sums(accumulator, engine)
            result += mreg(activation) @ weights(weight_slot, engine, transposed=True)

        self.matrix_instructions = self.variants(matrix, encoding.engine, **encoding.engines)

    def vector_family(self, layout: Commands, *, operands: tuple[WordOperand, ...] | None = None,
                      **shapes: Shape) -> Callable[[str, str, str], None]:
        """Bind the layout and register shapes once for the whole family."""
        family = self.family(layout)

        def declare(mnemonic: str, op: str, effect: str) -> None:
            family(mnemonic, effect, body=lanewise(op, **shapes), operands=operands)
            self.vector_operations[mnemonic] = op

        return declare

    def vector_instructions(self) -> None:
        self.vector_operations: dict[str, str] = {}
        encoding = self.encoding.VPU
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

        pack = self.vector_family(encoding.convert, operands=encoding.pack, destination=mreg, source=pair)
        unpack = self.vector_family(encoding.convert, operands=encoding.unpack, destination=pair, source=mreg)
        pack("VFP8PACK", "fp8_pack", "Scale and pack BF16 to FP8.")
        unpack("VFP8UNPACK", "fp8_unpack", "Widen and scale FP8.")

        unary("VRELU", "relu", "Clear sign-set BF16 lanes.")
        unary("VSIN", "sin", "Sine.")
        unary("VCOS", "cos", "Cosine.")
        unary("VTANH", "tanh", "Hyperbolic tangent.")
        unary("VLOG2", "log2", "Base-two logarithm.")
        unary("VSQRT", "sqrt", "Square root.")

        def half(register: Value) -> Tile:
            return Tile("mreg", register, columns=MReg.bank.storage.lanes // 2, format="accumulator")

        fill = self.vector_family(encoding.fill, destination=pair)
        single = self.vector_family(encoding.fill, operands=encoding.fill_single, destination=half)
        fill("VLI_ALL", "fill_all", "Fill both registers.")
        fill("VLI_ROW", "fill_row", "Fill row zero of both registers and clear the remaining rows.")
        single("VLI_COL", "fill_col", "Fill lane zero in each row and clear all other lanes.")
        single("VLI_ONE", "fill_one", "Fill lane zero in row zero and clear all other lanes.")
        transpose = self.family(self.encoding.transpose)
        transpose("VTRPOSE_XLU", "Transpose an FP8 tile.", body=lanewise("transpose", mreg, source=mreg))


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
