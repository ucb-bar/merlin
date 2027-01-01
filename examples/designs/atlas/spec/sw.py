"""Two matrix engines share a register interface and can feed the vector unit."""

from merlin.contracts.architecture import (
    Architecture,
    Compute,
    Execution,
    Halt,
    Interface,
    Storage,
    Transfers,
    VectorUnit,
    result,
)
from merlin.contracts.dataflow import Dataflow
from merlin.contracts.formulas import Symbols
from merlin.contracts.hardware.bank_ports import BankPort, Occupancy
from merlin.contracts.hardware.completion import WritebackPool, Writes
from merlin.contracts.hardware.families import InnerProductTree, SystolicArray
from merlin.contracts.hardware.lanes import SIMD
from merlin.contracts.hardware.ports import RowPorts
from merlin.contracts.isa.registers import RegisterProducts
from merlin.contracts.isa.word_stream import (
    LinePort,
    RegisterSpace,
    TaggedChannel,
    WordStream,
    ordered_commands,
)
from merlin.contracts.numerics.lanes import LaneOps
from merlin.contracts.programming import (
    AddressSpace,
    IssueTiming,
    Memory,
    Move,
    Mover,
    TransferLimit,
)

from . import config, nums
from .config import PLATFORM, WORD_BYTES, AtlasConfig
from .isa import AtlasISA
from .isa_encoding import AtlasEncoding, MReg, scale_register

MXU = AtlasEncoding.MXU
v = Symbols()
REGISTERS = (
    RegisterSpace(MReg.bank, "mreg", v.sw.tile),
    # ScalarCore.scala at 0079c054 writes scales through SELI and SELD.
    # CSRFile.scala leaves the reserved 0x860–0x87f range undecoded.
    RegisterSpace(scale_register, "scale_registers", 1),
    RegisterSpace(MXU.weights, "mxu{engine}_weights", v.sw.tile),
    RegisterSpace(MXU.accumulators, "mxu{engine}_accumulator", v.sw.tile),
)
ARRAY = RegisterProducts(
    activation=MReg.bank, weights=MXU.weights, sums=MXU.accumulators, transpose_weights=True,
    push="VMATPUSH_W", seed="VMATPUSH_ABF16", first="VMATMUL", accumulate="VMATMUL_ACC", pop="VMATPOP_BF16",
)
RESULT = result(nums.BF16, nums.FP32, conversion="widen_bf16")

# The software view lists unary and conversion words in funct7 order.
# PACK and UNPACK occupy 0x44 and 0x45, before SQUARE and CUBE.
VPU = AtlasEncoding.VPU
VECTOR_WORDS = (
    *VPU.binary.selectors,
    *ordered_commands(VPU.unary, VPU.pack, VPU.unpack),
    *ordered_commands(VPU.fill_pair, VPU.fill_single),
)

# A product spends one cycle in the command register and one reading its activation row.
PRODUCT_START_CYCLES = 2
# A VLOAD or VSTORE adds its command register, the memory read and the response register.
VECTOR_TRANSFER_OVERHEAD_CYCLES = 3


class AtlasSoftware(Architecture[AtlasConfig, AtlasISA]):
    name = config.IMAGE.namespace
    unresolved = ("Bind platform memory visibility before claiming completed device execution.",)

    def storage(self) -> Storage:
        vmem = Memory.view(
            "vmem", self.cfg.vmem, element=nums.E4M3, format="operand", unit="word", unit_bytes=WORD_BYTES,
        )
        return Storage((vmem,), spaces={
            "instruction": AddressSpace("word", WORD_BYTES),
            "scalar": AddressSpace("byte", 1),
            "vmem_word": AddressSpace(vmem.unit, vmem.address_unit),
            "vector": AddressSpace("line", vmem.row_bytes),
        })

    def compute(self) -> Compute:
        cfg = self.cfg
        mxu0 = SystolicArray(tile=cfg.tile, arithmetic=nums.SYSTOLIC)
        mxu1 = InnerProductTree(tile=cfg.tile, arithmetic=nums.TREE)
        systolic = ARRAY.unit(
            self.isa, "mxu0_matmul", suffix="_MXU0", product=mxu0, result=RESULT, timing=systolic_timing(cfg),
        )
        tree = ARRAY.unit(
            self.isa, "mxu1_matmul", suffix="_MXU1", product=mxu1, result=RESULT, timing=inner_product_timing(cfg),
        )
        return Compute((systolic, tree), self.vector())

    def dataflow(self) -> Dataflow:
        systolic, tree = self.engines.matrix
        mxu0 = systolic.engine("systolic")
        mxu1 = tree.engine("tree")
        vpu = self.engines.vector.engine("vpu")
        return (mxu0 | mxu1).feeds(vpu)

    def transfers(self) -> Transfers:
        cfg, isa = self.cfg, self.isa
        if cfg.vmem.row_bytes != PLATFORM.system_bytes:
            raise ValueError("DMA needs exactly one transfer beat per VMEM line")
        limit = TransferLimit(cfg.dma_max_bytes, PLATFORM.system_bytes, PLATFORM.system_bytes)
        dma = Mover("dma", limit, limit, channels=cfg.dma_channels)
        gather = Move("operand", (cfg.tile, cfg.tile), (isa["LBU"], isa["SB"]))
        cycles = cfg.tile + VECTOR_TRANSFER_OVERHEAD_CYCLES
        return Transfers((dma,), moves={"gather": gather}, cycles={"VLOAD": cycles, "VSTORE": cycles})

    def execution(self) -> Execution:
        # The scalar halt and a DMA channel wait are distinct events.
        cfg = self.cfg
        ports = RowPorts(
            MReg.bank.register_file, banks=cfg.mreg_banks, load_write=VECTOR_TRANSFER_OVERHEAD_CYCLES,
            store_read=1, operand_read=0, result_write=1, shared_accumulator_read=True,
        )
        tile_bytes = cfg.tile * cfg.tile * (nums.BF16.bits // 8)
        # XLU accepts the next transpose only after the last destination row.
        transpose = WritebackPool("xlu", 1, self.isa.permutations, default_writes=(cfg.tile,))
        return Execution.tagged(
            self.isa, period=1, ingress="host_run_csr", wait=self.isa["DMA_WAIT_ANY"], ready="dma.transfer",
            halt=Halt(byte_offset=8, mask=1, read="host.csr_read"),
            visibility=(
                "Bind the DRAM aperture, cache visibility and bus response guarantees or error "
                "recovery. Drain DMA before reset or isolate all pre-reset responses, including "
                "on the reset edge."
            ),
            slot_bytes=tile_bytes, imem_bytes=cfg.imem_bytes,
            frame_bytes=cfg.frame_bytes, frame_guard_bytes=cfg.frame_guard_bytes,
            bank_port=self.bank_port(), row_ports=ports,
            writeback=(self.vector_slots(), transpose), separate_ports=("i32",), headroom=nums.SCALED_PACK_HEADROOM,
        )

    def interface(self) -> Interface:
        cfg, isa = self.cfg, self.isa
        dma = TaggedChannel.from_wait(isa, beat_bytes=v.sw.system_bytes, address_bits=PLATFORM.system_address_bits)
        return WordStream(
            port=config.INSTRUCTIONS, image=config.IMAGE, capacity=cfg.imem_bytes, tile=cfg.tile,
            dma=dma, lines=self.line_port(), registers=REGISTERS, scalar="scalar_register", fence=isa["FENCE"],
            array=ARRAY, selector=MXU.engine.name, engines=MXU.engines, variants=MXU.command,
            conversions=("seed_fp8", "narrow_fp8"), permutations=tuple(isa[name] for name in isa.permutations),
            vector=VECTOR_WORDS,
            storage=config.physical_storage(cfg, MXU.engines), sources=config.EFFECT_SOURCES,
        )

    def line_port(self) -> LinePort:
        cfg, isa = self.cfg, self.isa
        line = v.sw.vmem_line_bytes
        return LinePort(
            load=isa["VLOAD"], store=isa["VSTORE"], row_bytes=line, rows=v.sw.tile,
            # DMA accepts VMEM word offsets both with and without the mapped base.
            line_slice=cfg.vmem.row_slice(unit_bytes=WORD_BYTES), dma_alias=config.VMEM_BASE,
            byte_mask=v.config.VMEM_BYTE_MASK,
            capacity=v.config.VMEM_LINES, bank_rows=v.sw.vmem_bank_bytes // line,
        )

    def vector(self) -> VectorUnit:
        cfg, isa = self.cfg, self.isa
        lanes = LaneOps.select(isa, (*isa.vector_operations, *isa.permutations))
        return VectorUnit.lanes(
            lanes, width=cfg.tile, rows=cfg.tile, simd=SIMD(cfg.bf16_lanes),
            math=nums.ELEMENTWISE, equations=nums.ROW_EQUATIONS,
            internal=("exp2", "cube", "log2"), auxiliary=("transpose",),
            composites=("peak_exponent", "pack_scaled", "power_of_two"),
        )

    def bank_port(self) -> BankPort:
        cfg = self.cfg
        # In the issue model a DMA books one bank cycle. Its data stays live until completion.
        return BankPort.contiguous(
            "vmem", cfg.vmem, wrap_scalar=True, align_scalar_down=True,
            VLOAD=Occupancy(after=1, cycles=cfg.tile),
            VSTORE=Occupancy(after=VECTOR_TRANSFER_OVERHEAD_CYCLES, cycles=cfg.tile),
            **{op.name: Occupancy(after=1) for op in (*self.isa.loads, *self.isa.stores)},
            **{op: Occupancy(after=1) for op in self.isa.controllers["DMA_WAIT_ANY"]["issues"]},
        )

    def vector_slots(self) -> WritebackPool:
        """Column reductions consume a full pair internally before writing the next pair."""
        rows = self.cfg.tile
        row_reduce = ("row_sum", "row_min", "row_max")
        return WritebackPool(
            "vpu", 2, self.isa.vector_operations, default_writes=(2 * rows,),
            exclusive=("add", "sub", "mul", "minimum", "maximum", *row_reduce),
            shared_logic=(("exp", "exp2"), ("sin", "cos"), ("square", "cube"),
                          ("fill_all", "fill_row", "fill_col", "fill_one")),
            overrides=(
                (row_reduce, (rows, rows)),
                (("column_sum", "column_min", "column_max"), (Writes(2 * rows, after=2 * rows),)),
                (("fp8_pack", "fill_col", "fill_one"), (rows,)),
            ),
        )


def systolic_timing(cfg: AtlasConfig) -> IssueTiming:
    """MXU0. Activations travel across the columns while sums travel down the PE stages."""
    last_stage = cfg.tile - 1  # PEMesh registers every vertical hop.
    first_result = PRODUCT_START_CYCLES + last_stage + cfg.tile - 1
    return IssueTiming(
        rows=cfg.tile, first_result_cycles=first_result, weight_read_cycles=cfg.tile + last_stage,
        tracker_depth=cfg.systolic_trackers, read_ports=2,
        serialize_weight_fill=False, serialize_accumulator_fill=False,
    )


def inner_product_timing(cfg: AtlasConfig) -> IssueTiming:
    """MXU1. Each cut of the adder tree adds one pipeline stage."""
    first_result = PRODUCT_START_CYCLES + 1 + len(cfg.inner_product_cuts)
    return IssueTiming(
        rows=cfg.tile, first_result_cycles=first_result, weight_read_cycles=cfg.tile,
        tracker_depth=cfg.inner_product_trackers, read_ports=2,
        serialize_weight_fill=True, serialize_accumulator_fill=True,
    )
