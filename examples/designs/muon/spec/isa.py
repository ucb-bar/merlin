"""Native register operations. Callback arguments and scheduler calls are software ABI events."""

from dataclasses import replace

from merlin.contracts.isa.collective import LocalBarrier
from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.lane_memory import LaneFence, LaneSpace
from merlin.contracts.isa.lane_ops import MaskOp, WarpOp
from merlin.contracts.isa.rv32 import InstructionCatalog

from .isa_encoding import MuonEncoding


class MuonISA(InstructionCatalog):
    encoding = MuonEncoding
    padding = Padding()

    def __init__(self) -> None:
        super().__init__()
        self.arithmetic()
        self.memory()
        self.branches()
        self.warp_control()
        self.fences()

    def arithmetic(self) -> None:
        enc = self.encoding
        self.lane_arithmetic(enc, multiply=enc.multiply)
        fp = self.family(enc.fp, note="Binary32, round to nearest even, integer registers.")
        fp("FADD_S", "Add.")
        fp("FSUB_S", "Subtract.")
        fp("FMUL_S", "Multiply.")
        fused = self.family(enc.fused)
        fused("FMADD_S", "Binary32 product plus addend, rounded once to nearest even.")
        fused("FMADD_S_DYN", "Binary32 fused multiply-add with rounding selected by frm.")

    def memory(self) -> None:
        enc = self.encoding
        load, store = self.family(enc.load), self.family(enc.store)
        external = LaneSpace("global", base="rs1", bits=32)
        shared = LaneSpace("shared", base="rs1", bits=32)
        load("LW", external.load(4))
        load("LW_SHARED", shared.load(4))
        store("SW", external.store(4))
        store("SW_SHARED", shared.store(4))

    def branches(self) -> None:
        enc = self.encoding
        branch = self.family(enc.branch)
        branch("BEQ", WarpOp.EQ)
        branch("BNE", WarpOp.NE)
        branch("BLT", WarpOp.LT)
        branch("BGE", WarpOp.GE)
        branch("BLTU", WarpOp.LTU)
        branch("BGEU", WarpOp.GEU)
        self.family(enc.relative)("AUIPC", WarpOp.PC_RELATIVE)
        self.family(enc.jump)("JAL", WarpOp.JUMP)
        self.family(enc.indirect)("JALR", WarpOp.INDIRECT)

    def warp_control(self) -> None:
        enc = self.encoding
        control = self.family(enc.control)
        control("TMC", MaskOp.SET, operands=enc.one)
        control("WSPAWN", "Spawn warps at the supplied entry.", operands=enc.two)
        split = self.family(enc.split)
        split("WARP_SPLIT", MaskOp.SPLIT)
        split("WARP_SPLIT_NOT", MaskOp.SPLIT_NOT)
        control("WARP_JOIN", MaskOp.JOIN, operands=enc.join)
        pred = self.family(enc.pred)
        pred("PRED", MaskOp.FILTER)
        pred("PRED_NOT", MaskOp.FILTER_NOT)
        # Cyclotron uses tasks 0..7 as barriers. Higher IDs use dependency operands.
        self.family(enc.sync)("NU_SYNC_WARPS", LocalBarrier("rs1", "rs2", id_shift=0, slots=8))
        self.family(enc.status)("READ_TMASK", WarpOp.ACTIVE)

    def fences(self) -> None:
        enc = self.encoding
        fence = self.family(enc.fences)
        # SFUPipe snapshots pending warps. The L0 data cache sweeps all valid
        # lines with M_FLUSH, writing back dirty data and invalidating clean hits.
        sweep = LaneFence(("global", "shared"), flush=("global",), acquire=("global",), coalesce=True)
        fence("FENCE_RW", sweep)
        fence("FENCE_I", replace(sweep, invalidate_fetch=True))
        fence("FENCE_SHARED", LaneFence(("shared",)))


CATALOG = MuonISA()
ISA = CATALOG.build()
UNRESOLVED = (
    "The data sweep assumes the hardware L0 cache. Cyclotron memory only acknowledges the request.",
    "Legacy BAR is unavailable. Only synchronous warp tasks with a discarded job ID are modeled.",
    "Dynamic rounding, floating flags, other precision modes and optional instruction families remain open.",
)
