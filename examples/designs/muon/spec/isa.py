"""Native register operations. Callback arguments and scheduler calls are software ABI events."""

from dataclasses import replace

from merlin.contracts.isa import lane_memory as mem
from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.lane_memory import LaneFence
from merlin.contracts.isa.lane_ops import WarpControl, WarpOp
from merlin.contracts.isa.rv32 import InstructionCatalog

from .config import CONFIG, PORT_BITS, SHARED_BASE, SHARED_BYTES
from .isa_encoding import MuonEncoding, imm, offset, rd, rs1, rs2, rs3
from .nums import Binary32, fp32

global_space = mem.LaneSpace("global", rs1.name, bits=32, port_bits=PORT_BITS)
external = mem.LaneMemory(global_space)
shared = mem.LaneMemory(replace(global_space, name="shared", ram_bytes=SHARED_BYTES, prefix=SHARED_BASE))
load_address = rs1 + imm
store_address = rs1 + offset
I32 = mem.AccessType.I32
warp = WarpControl()
fd = Binary32(rd)
fs1, fs2, fs3 = fp32(rs1), fp32(rs2), fp32(rs3)

# SFUPipe drains pending warps before the L0 cache writes back dirty lines and invalidates clean hits.
sweep = LaneFence(("global", "shared"), flush=("global",), acquire=("global",), coalesce=True)


class MuonISA(InstructionCatalog):
    configuration = CONFIG
    encoding = MuonEncoding
    padding = Padding()

    class Floating:
        FADD_S      = fd.write(fs1 + fs2)
        FSUB_S      = fd.write(fs1 - fs2)
        FMUL_S      = fd.write(fs1 * fs2)
        FMADD_S     = fd.fma(fs1, fs2, fs3)
        FMADD_S_DYN = fd.fma(fs1, fs2, fs3, dynamic=True)

    class Memory:
        LW        = rd.write(external.load(load_address, I32))
        LW_SHARED = rd.write(shared.load(load_address, I32))
        SW        = external.store(store_address, rs2, I32)
        SW_SHARED = shared.store(store_address, rs2, I32)

    class Branches:
        BEQ   = WarpOp.EQ(rs1, rs2, offset)
        BNE   = WarpOp.NE(rs1, rs2, offset)
        BLT   = WarpOp.LT(rs1, rs2, offset)
        BGE   = WarpOp.GE(rs1, rs2, offset)
        BLTU  = WarpOp.LTU(rs1, rs2, offset)
        BGEU  = WarpOp.GEU(rs1, rs2, offset)

        AUIPC = WarpOp.PC_RELATIVE(rd, imm)
        JAL   = WarpOp.JUMP(rd, imm)
        JALR  = WarpOp.INDIRECT(rd, rs1, imm)

    class Warps:
        TMC    = warp.activate(rs1)
        WSPAWN = warp.spawn(rs1, rs2, lanes="all")

        # Split and join use an internal stack. The encoded slots are unused.
        WARP_SPLIT     = warp.split(rs1)
        WARP_SPLIT_NOT = warp.split(rs1, invert=True)
        WARP_JOIN      = warp.join()
        PRED           = warp.filter(rs1, rs2)
        PRED_NOT       = warp.filter(rs1, rs2, invert=True)

        # Cyclotron uses tasks 0..7 as barriers. Higher IDs use dependency operands.
        NU_SYNC_WARPS = warp.barrier(rs1, rs2, id_shift=0, slots=8)
        READ_TMASK    = WarpOp.ACTIVE(rd)

    class Fences:
        FENCE_RW     = sweep
        FENCE_I      = replace(sweep, invalidate_fetch=True)
        FENCE_SHARED = LaneFence(("shared",))

    def __init__(self) -> None:
        super().__init__()
        enc = self.encoding
        self.lane_arithmetic(enc, multiply=enc.multiply)
        self.equations(self.Floating, enc.fp, enc.fused)
        self.equations(self.Memory, enc.load, enc.store)
        self.equations(self.Branches, enc.branch, enc.relative, enc.jump, enc.indirect)
        self.equations(self.Warps, enc.control, enc.split, enc.join, enc.pred, enc.sync, enc.status)
        self.equations(self.Fences, enc.fences)


CATALOG = MuonISA()
ISA = CATALOG.build()
UNRESOLVED = (
    "The data sweep assumes the hardware L0 cache. Cyclotron memory only acknowledges the request.",
    "WSPAWN covers a fresh prefix from warp zero. Warp reuse and concurrent launches remain open.",
    "Legacy BAR is unavailable. Only synchronous warp tasks with a discarded job ID are modeled.",
    "Dynamic rounding, floating flags, other precision modes and optional instruction families remain open.",
)
