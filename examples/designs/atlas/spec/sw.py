"""Two matrix engines share a register interface and can feed the vector unit."""

from functools import cached_property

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

from . import config, nums
from .config import PLATFORM, WORD_BYTES, AtlasConfig
from .isa import AtlasISA
from .isa_encoding import AtlasEncoding, MReg, scale_register

MXU, VPU = AtlasEncoding.MXU, AtlasEncoding.VPU
v = Symbols()
REGISTERS = (
    stream.RegisterSpace(MReg.bank, "mreg", v.sw.tile),
    # SELI and SELD write the scale file. CSRFile leaves 0x860–0x87f undecoded.
    stream.RegisterSpace(scale_register, "scale_registers", 1),
    stream.RegisterSpace(MXU.weights, "mxu{engine}_weights", v.sw.tile),
    stream.RegisterSpace(MXU.accumulators, "mxu{engine}_accumulator", v.sw.tile),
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
        matrix = self.bus.array
        # The array registers every hop in both dimensions. The tree registers each cut.
        mesh = sw.IssueTiming.pipeline(
            n, startup=STARTUP, stages=n - 1, skew=n - 1,
            trackers=cfg.systolic_trackers, read_ports=2, overlap_fills=True,
        )
        tree = sw.IssueTiming.pipeline(
            n, startup=STARTUP, stages=1 + len(cfg.inner_product_cuts),
            trackers=cfg.inner_product_trackers, read_ports=2, overlap_fills=False,
        )
        mxu0 = matrix.unit(
            "mxu0_matmul", suffix="_MXU0", result=RESULT, timing=mesh,
            product=SystolicArray(tile=n, arithmetic=nums.SYSTOLIC),
        )
        mxu1 = matrix.unit(
            "mxu1_matmul", suffix="_MXU1", result=RESULT, timing=tree,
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
        cycles = self.bus.line_cycles(latency=LINE_DELAY)
        return hw.Transfers((dma,), moves={"gather": gather}, cycles=cycles)

    def execution(self) -> hw.Execution:
        # The scalar halt and a DMA channel wait are distinct events.
        cfg = self.cfg
        ports = RowPorts(
            MReg.bank.register_file, banks=cfg.mreg_banks, load_write=LINE_DELAY,
            store_read=1, operand_read=0, result_write=1, shared_accumulator_read=True,
        )
        banks = self.bus.shared_bank(
            "vmem", cfg.vmem, scalar=(*self.isa.loads, *self.isa.stores),
            after=1, write_after=LINE_DELAY, wrap_scalar=True, align_scalar_down=True,
        )
        tile_bytes = cfg.tile * cfg.tile * (nums.BF16.bits // 8)
        # XLU accepts the next transpose only after the last destination row.
        transpose = WritebackPool("xlu", 1, self.isa.permutations, default_writes=(cfg.tile,))
        return hw.Execution.tagged(
            self.isa, period=1, ingress="host_run_csr", wait=self.isa.dma.command, ready="dma.transfer",
            halt=hw.Halt(byte_offset=8, mask=1, read="host.csr_read"),
            visibility=PLATFORM.visibility, slot_bytes=tile_bytes, imem_bytes=cfg.imem_bytes,
            frame_bytes=cfg.frame_bytes, frame_guard_bytes=cfg.frame_guard_bytes,
            bank_port=banks, row_ports=ports,
            writeback=(self.vector_slots(), transpose), separate_ports=("i32",), headroom=nums.SCALED_PACK_HEADROOM,
        )

    def interface(self) -> hw.Interface:
        return self.bus

    @cached_property
    def bus(self) -> stream.WordStream:
        cfg, isa = self.cfg, self.isa
        matrix = RegisterProducts(isa, MXU.command, conversions=("seed_fp8", "narrow_fp8"))
        line = v.sw.vmem_line_bytes
        lines = stream.LinePort(
            load=isa["VLOAD"], store=isa["VSTORE"], row_bytes=line,
            # DMA accepts VMEM word offsets both with and without the mapped base.
            line_slice=cfg.vmem.row_slice(unit_bytes=WORD_BYTES), dma_alias=config.VMEM_BASE,
            byte_mask=v.config.VMEM_BYTE_MASK, capacity=v.config.VMEM_LINES, bank_rows=v.sw.vmem_bank_bytes // line,
        )
        return stream.WordStream(
            port=config.INSTRUCTIONS, image=config.IMAGE, capacity=cfg.imem_bytes, tile=cfg.tile,
            dma=isa.dma, beat_bytes=v.sw.system_bytes, address_bits=PLATFORM.system_address_bits,
            lines=lines, registers=REGISTERS, fence=isa["FENCE"],
            array=matrix, permutations=isa.permutations,
            vector=VPU.groups, storage=config.physical_storage(cfg, matrix.engines), sources=config.EFFECT_SOURCES,
        )

    def vector(self) -> hw.VectorUnit:
        cfg, isa = self.cfg, self.isa
        return hw.VectorUnit.lanes(
            isa, isa.vector_operations + isa.permutations,
            width=cfg.tile, rows=cfg.tile, simd=SIMD(cfg.bf16_lanes),
            arithmetic=nums.VPU.ops, equations=nums.ROW_EQUATIONS,
            internal=("exp2", "cube", "log2"), auxiliary=("transpose",),
        )

    def vector_slots(self) -> WritebackPool:
        """Column reductions consume a full pair internally before writing the next pair."""
        rows, beats = self.cfg.tile, self.cfg.bf16_tile_beats
        op = self.isa.Vector
        return WritebackPool(
            "vpu", 2, self.isa.vector_operations, default_writes=(beats,),
            exclusive=(VPU.binary, VPU.row_reduce),
            shared_logic=(
                (op.VEXP, op.VEXP2), (op.VSIN, op.VCOS), (op.VSQUARE_BF16, op.VCUBE_BF16), VPU.fills,
            ),
            overrides=(
                (VPU.row_reduce, (rows, rows)),
                (VPU.column_reduce, (Writes(beats, after=beats),)),
                ((VPU.pack, VPU.fill_single), (rows,)),
            ),
        )
