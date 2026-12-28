"""Two matrix engines share a register interface and can feed the vector unit."""

from merlin.contracts.architecture import Architecture, Compute, Execution, Halt, Interface, Storage, Transfers, VectorUnit, result
from merlin.contracts.dataflow import Dataflow
from merlin.contracts.formulas import Symbols
from merlin.contracts.isa.registers import RegisterProducts
from merlin.contracts.isa.word_stream import LinePort, RegisterSpace, TaggedChannel, WordStream, ordered_commands
from merlin.contracts.numerics.lanes import LaneOps
from merlin.contracts.programming import AddressSpace, IssueTiming, Memory, Move, Mover, TransferLimit

from . import config, nums
from .config import PLATFORM, WORD_BYTES, AtlasConfig
from .isa import AtlasISA
from .isa_encoding import AtlasEncoding, MReg, scale_register


MXU, VPU = AtlasEncoding.MXU, AtlasEncoding.VPU
ARRAY = RegisterProducts(
    activation=MReg.bank, weights=MXU.weights, sums=MXU.accumulators, transpose_weights=True,
    push="VMATPUSH_W", seed="VMATPUSH_ABF16", first="VMATMUL", accumulate="VMATMUL_ACC", pop="VMATPOP_BF16",
)
RESULT = result(nums.BF16, nums.FP32, conversion="widen_bf16")

# A product spends one cycle in the command register and one reading its activation row.
PRODUCT_START_CYCLES = 2
# A VLOAD or VSTORE adds its command register, the memory read and the response register.
VECTOR_TRANSFER_OVERHEAD_CYCLES = 3


class AtlasSoftware(Architecture[AtlasConfig, AtlasISA]):
    name = config.IMAGE.namespace
    unresolved = ("Bind platform memory visibility before claiming completed device execution.",)

    def storage(self) -> Storage:
        vmem = Memory.view("vmem", self.cfg.vmem, format="operand", bits=nums.E4M3.bits, unit="word", unit_bytes=WORD_BYTES)
        return Storage((vmem,), spaces={
            "instruction": AddressSpace("word", WORD_BYTES),
            "scalar": AddressSpace("byte", 1),
            "vmem_word": AddressSpace(vmem.unit, vmem.address_unit),
            "vector": AddressSpace("line", vmem.row_bytes),
        })

    def compute(self) -> Compute:
        cfg, isa = self.cfg, self.isa
        shape = (cfg.tile,) * 3
        systolic = ARRAY.unit(isa, "mxu0_matmul", suffix="_MXU0", tile=shape, result=RESULT,
                              equation=nums.SYSTOLIC, timing=systolic_timing(cfg))
        tree = ARRAY.unit(isa, "mxu1_matmul", suffix="_MXU1", tile=shape, result=RESULT,
                          equation=nums.TREE, timing=inner_product_timing(cfg))
        lanes = LaneOps.select(isa, isa.vector_operations)
        vector = VectorUnit.lanes(
            lanes, width=cfg.tile, rows=cfg.tile, math=nums.ELEMENTWISE, equations=nums.ROW_EQUATIONS,
            internal=("exp2", "cube", "log2"), auxiliary=("transpose", "power_of_two"),
            transpose=isa["VTRPOSE_XLU"], peak_exponent=isa["VREDMAX_BF16"],
            pack_scaled=isa[lanes.rules["pack_fp8"]], power_of_two=isa["VREDMAX_BF16"],
        )
        return Compute((systolic, tree), vector)

    def dataflow(self) -> Dataflow:
        systolic, tree = self.engines.matrix
        vpu = self.engines.vector.engine("vpu")
        return (systolic.engine("systolic") | tree.engine("tree")).feeds(vpu)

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
        return Execution.tagged(
            self.isa, period=1, ingress="host_run_csr", wait=self.isa["DMA_WAIT_ANY"], ready="dma.transfer",
            halt=Halt(byte_offset=8, mask=1, read="host.csr_read"),
            visibility=(
                "Bind the DRAM aperture, cache visibility and bus response guarantees or error "
                "recovery. Drain DMA before reset or isolate all pre-reset responses, including "
                "on the reset edge."
            ),
            slot_bytes=cfg.tile * cfg.tile * (nums.BF16.bits // 8), imem_bytes=cfg.imem_bytes,
            frame_bytes=cfg.frame_bytes, frame_guard_bytes=cfg.frame_guard_bytes,
            separate_ports=("i32",), headroom=nums.SCALED_PACK_HEADROOM,
        )

    def interface(self) -> Interface:
        cfg, isa = self.cfg, self.isa
        v = Symbols()
        line = v.sw.vmem_line_bytes
        return WordStream(
            port=config.INSTRUCTIONS, image=config.IMAGE, capacity=cfg.imem_bytes, tile=cfg.tile,
            dma=TaggedChannel.from_wait(isa, beat_bytes=v.sw.system_bytes, address_bits=PLATFORM.address_bits),
            lines=LinePort(load=isa["VLOAD"], store=isa["VSTORE"], row_bytes=line, rows=v.sw.tile,
                           line_slice=cfg.vmem.row_slice(unit_bytes=WORD_BYTES), byte_mask=v.config.VMEM_BYTE_MASK,
                           capacity=v.config.VMEM_LINES, bank_rows=v.sw.vmem_bank_bytes // line),
            array=ARRAY, selector=MXU.engine.name, engines=MXU.engines, variants=MXU.command,
            conversions=("seed_fp8", "narrow_fp8"),
            vector=(*VPU.binary.selectors, *ordered_commands(VPU.unary, VPU.convert), *VPU.fill.selectors),
            permutations=(isa["VTRPOSE_XLU"],), fence=isa["FENCE"], scalar="scalar_register",
            registers=(
                RegisterSpace(MReg.bank, "mreg", v.sw.tile),
                # ScalarCore.scala at 0079c054 writes the scale file only through SELI and SELD.
                # CSRFile.scala does not decode ScalarISA's reserved 0x860–0x87f range.
                RegisterSpace(scale_register, "scale_registers", 1),
                RegisterSpace(MXU.weights, "mxu{engine}_weights", v.sw.tile),
                RegisterSpace(MXU.accumulators, "mxu{engine}_accumulator", v.sw.tile),
            ),
            storage=config.physical_storage(cfg, MXU.engines), sources=config.EFFECT_SOURCES,
        )


def systolic_timing(cfg: AtlasConfig) -> IssueTiming:
    """MXU0. Activations travel across the columns while sums travel down the PE stages."""
    last_stage = (cfg.tile - 1) // cfg.pe_rows_per_stage
    return IssueTiming(rows=cfg.tile, first_result_cycles=PRODUCT_START_CYCLES + last_stage + cfg.tile - 1,
                       weight_read_cycles=cfg.tile + last_stage, tracker_depth=cfg.systolic_trackers,
                       serialize_weight_fill=False, serialize_accumulator_fill=False, read_ports=2)


def inner_product_timing(cfg: AtlasConfig) -> IssueTiming:
    """MXU1. Each cut of the adder tree adds one pipeline stage."""
    return IssueTiming(rows=cfg.tile, first_result_cycles=PRODUCT_START_CYCLES + 1 + len(cfg.inner_product_cuts),
                       weight_read_cycles=cfg.tile, tracker_depth=cfg.inner_product_trackers,
                       serialize_weight_fill=True, serialize_accumulator_fill=True, read_ports=2)
