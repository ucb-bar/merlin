"""Two matrix engines share a register interface and can feed the vector unit."""

from merlin.contracts import architecture as hw
from merlin.contracts import programming as sw
from merlin.contracts.dataflow import Dataflow
from merlin.contracts.formulas import Symbols
from merlin.contracts.hardware.completion import WritebackPool, Writes
from merlin.contracts.hardware.families import InnerProductTree, SystolicArray
from merlin.contracts.hardware.lanes import SIMD
from merlin.contracts.hardware.ports import RowPorts
from merlin.contracts.isa import word_stream as stream
from merlin.contracts.isa.registers import RegisterProducts
from merlin.contracts.isa.word_stream import RegisterSpace, ordered_commands
from merlin.contracts.numerics.lanes import LaneOps

from . import config, nums
from .config import PLATFORM, WORD_BYTES, AtlasConfig
from .isa import AtlasISA
from .isa_encoding import AtlasEncoding, MReg, scale_register

MXU, VPU = AtlasEncoding.MXU, AtlasEncoding.VPU
v = Symbols()
REGISTERS = (
    RegisterSpace(MReg.bank, "mreg", v.sw.tile),
    # SELI and SELD write the scale file. CSRFile leaves 0x860–0x87f undecoded.
    RegisterSpace(scale_register, "scale_registers", 1),
    RegisterSpace(MXU.weights, "mxu{engine}_weights", v.sw.tile),
    RegisterSpace(MXU.accumulators, "mxu{engine}_accumulator", v.sw.tile),
)
ARRAY = RegisterProducts(
    activation=MReg.bank, weights=MXU.weights, sums=MXU.accumulators, transpose_weights=True,
    push="VMATPUSH_W", seed="VMATPUSH_ABF16", first="VMATMUL", accumulate="VMATMUL_ACC", pop="VMATPOP_BF16",
)
RESULT = hw.result(nums.BF16, nums.FP32, conversion="widen_bf16")

STARTUP = 2     # Command register and activation read.
LINE_DELAY = 3  # Command, memory read and response register.


class AtlasSoftware(hw.Architecture[AtlasConfig, AtlasISA]):
    name = config.IMAGE.namespace
    unresolved = ("Bind platform memory visibility before claiming completed device execution.",)

    def storage(self) -> hw.Storage:
        vmem = sw.Memory.view(
            "vmem", self.cfg.vmem, element=nums.E4M3, format="operand", unit="word", unit_bytes=WORD_BYTES,
        )
        return hw.Storage((vmem,), spaces={
            "instruction": sw.AddressSpace("word", WORD_BYTES),
            "scalar": sw.AddressSpace("byte", 1),
            "vmem_word": sw.AddressSpace(vmem.unit, vmem.address_unit),
            "vector": sw.AddressSpace("line", vmem.row_bytes),
        })

    def compute(self) -> hw.Compute:
        cfg, n = self.cfg, self.cfg.tile
        # The array registers every hop in both dimensions. The tree registers each cut.
        mesh = sw.IssueTiming.pipeline(
            n, startup=STARTUP, stages=n - 1, skew=n - 1,
            trackers=cfg.systolic_trackers, read_ports=2, overlap_fills=True,
        )
        tree = sw.IssueTiming.pipeline(
            n, startup=STARTUP, stages=1 + len(cfg.inner_product_cuts),
            trackers=cfg.inner_product_trackers, read_ports=2, overlap_fills=False,
        )
        mxu0 = ARRAY.unit(
            self.isa, "mxu0_matmul", suffix="_MXU0", result=RESULT, timing=mesh,
            product=SystolicArray(tile=n, arithmetic=nums.SYSTOLIC),
        )
        mxu1 = ARRAY.unit(
            self.isa, "mxu1_matmul", suffix="_MXU1", result=RESULT, timing=tree,
            product=InnerProductTree(tile=n, arithmetic=nums.TREE),
        )
        return hw.Compute((mxu0, mxu1), self.vector())

    def dataflow(self) -> Dataflow:
        systolic, tree = self.engines.matrix
        return (systolic.engine("systolic") | tree.engine("tree")).feeds(self.engines.vector.engine("vpu"))

    def transfers(self) -> hw.Transfers:
        cfg, isa = self.cfg, self.isa
        limit = sw.TransferLimit(cfg.dma_max_bytes, PLATFORM.system_bytes, PLATFORM.system_bytes)
        dma = sw.Mover("dma", limit, limit, channels=cfg.dma_channels)
        gather = sw.Move("operand", (cfg.tile, cfg.tile), (isa["LBU"], isa["SB"]))
        cycles = self.line_port().cycles(cfg.tile, latency=LINE_DELAY)
        return hw.Transfers((dma,), moves={"gather": gather}, cycles=cycles)

    def execution(self) -> hw.Execution:
        # The scalar halt and a DMA channel wait are distinct events.
        cfg = self.cfg
        ports = RowPorts(
            MReg.bank.register_file, banks=cfg.mreg_banks, load_write=LINE_DELAY,
            store_read=1, operand_read=0, result_write=1, shared_accumulator_read=True,
        )
        banks = self.channel().shared_bank(
            "vmem", cfg.vmem, lines=self.line_port(), rows=cfg.tile, scalar=(*self.isa.loads, *self.isa.stores),
            after=1, write_after=LINE_DELAY, wrap_scalar=True, align_scalar_down=True,
        )
        tile_bytes = cfg.tile * cfg.tile * (nums.BF16.bits // 8)
        # XLU accepts the next transpose only after the last destination row.
        transpose = WritebackPool("xlu", 1, self.isa.permutations, default_writes=(cfg.tile,))
        return hw.Execution.tagged(
            self.isa, period=1, ingress="host_run_csr", wait=self.channel().wait, ready="dma.transfer",
            halt=hw.Halt(byte_offset=8, mask=1, read="host.csr_read"),
            visibility=PLATFORM.visibility, slot_bytes=tile_bytes, imem_bytes=cfg.imem_bytes,
            frame_bytes=cfg.frame_bytes, frame_guard_bytes=cfg.frame_guard_bytes,
            bank_port=banks, row_ports=ports,
            writeback=(self.vector_slots(), transpose), separate_ports=("i32",), headroom=nums.SCALED_PACK_HEADROOM,
        )

    def interface(self) -> hw.Interface:
        cfg, isa = self.cfg, self.isa
        vector = (*VPU.binary.selectors, *ordered_commands(*VPU.unary_words), *ordered_commands(*VPU.fills))
        return stream.WordStream(
            port=config.INSTRUCTIONS, image=config.IMAGE, capacity=cfg.imem_bytes, tile=cfg.tile,
            dma=self.channel(), lines=self.line_port(), registers=REGISTERS, fence=isa["FENCE"],
            array=ARRAY, selector=MXU.engine.name, engines=MXU.engines, variants=MXU.command,
            conversions=("seed_fp8", "narrow_fp8"), permutations=tuple(isa[name] for name in isa.permutations),
            vector=vector, storage=config.physical_storage(cfg, MXU.engines), sources=config.EFFECT_SOURCES,
        )

    def channel(self) -> stream.TaggedChannel:
        return stream.TaggedChannel.from_wait(self.isa, beat_bytes=v.sw.system_bytes, address_bits=PLATFORM.system_address_bits)

    def line_port(self) -> stream.LinePort:
        cfg, isa = self.cfg, self.isa
        line = v.sw.vmem_line_bytes
        return stream.LinePort(
            load=isa["VLOAD"], store=isa["VSTORE"], row_bytes=line, rows=v.sw.tile,
            # DMA accepts VMEM word offsets both with and without the mapped base.
            line_slice=cfg.vmem.row_slice(unit_bytes=WORD_BYTES), dma_alias=config.VMEM_BASE,
            byte_mask=v.config.VMEM_BYTE_MASK, capacity=v.config.VMEM_LINES, bank_rows=v.sw.vmem_bank_bytes // line,
        )

    def vector(self) -> hw.VectorUnit:
        cfg, isa = self.cfg, self.isa
        lanes = LaneOps.select(isa, (*isa.vector_operations, *isa.permutations))
        return hw.VectorUnit.lanes(
            lanes, width=cfg.tile, rows=cfg.tile, simd=SIMD(cfg.bf16_lanes),
            math=nums.ELEMENTWISE, equations=nums.ROW_EQUATIONS,
            internal=("exp2", "cube", "log2"), auxiliary=("transpose",),
            composites=("peak_exponent", "pack_scaled", "power_of_two"),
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
