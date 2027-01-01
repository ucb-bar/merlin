"""Native register operations. Callback arguments and scheduler calls are software ABI events."""

from dataclasses import replace

from merlin.contracts.isa import lane_memory as mem
from merlin.contracts.isa.lane_memory import LaneFence
from merlin.contracts.isa.lane_ops import WarpControl
from merlin.contracts.isa.rv32 import InstructionCatalog

from .config import CONFIG, PORT_BITS, SHARED_BASE, SHARED_BYTES
from .isa_encoding import MuonEncoding, imm, offset, rd, rs1, rs2, rs3
from .nums import RNE, fp32, fused

global_space = mem.LaneSpace("global", rs1.name, bits=32, port_bits=PORT_BITS)
external = mem.LaneMemory(global_space)
shared = mem.LaneMemory(replace(global_space, name="shared", ram_bytes=SHARED_BYTES, prefix=SHARED_BASE))
load_address = rs1 + imm
store_address = rs1 + offset
I32 = mem.AccessType.I32
warp = WarpControl()
fd, fs1, fs2, fs3 = (fp32(reg) for reg in (rd, rs1, rs2, rs3))

# SFUPipe drains pending warps before the L0 cache writes back dirty lines and invalidates clean hits.
sweep = LaneFence(("global", "shared"), flush=("global",), acquire=("global",), coalesce=True)


class MuonISA(InstructionCatalog, encoding=MuonEncoding):
    configuration = CONFIG

    class Floating:
        FADD_S      = fd.write(fs1 + fs2, RNE)
        FSUB_S      = fd.write(fs1 - fs2, RNE)
        FMUL_S      = fd.write(fs1 * fs2, RNE)
        FMADD_S     = fused(fd, fs1, fs2, fs3)
        FMADD_S_DYN = fused(fd, fs1, fs2, fs3, dynamic=True)

    class Memory:
        LW        = rd.write(external.load(load_address, I32))
        LW_SHARED = rd.write(shared.load(load_address, I32))
        SW        = external.store(store_address, rs2, I32)
        SW_SHARED = shared.store(store_address, rs2, I32)

    class Branches:
        BEQ   = warp.branch("eq", rs1, rs2, offset)
        BNE   = warp.branch("ne", rs1, rs2, offset)
        BLT   = warp.branch("lt", rs1, rs2, offset)
        BGE   = warp.branch("ge", rs1, rs2, offset)
        BLTU  = warp.branch("ltu", rs1, rs2, offset)
        BGEU  = warp.branch("geu", rs1, rs2, offset)

        AUIPC = warp.pc_relative(rd, imm)
        JAL   = warp.jump(rd, imm)
        JALR  = warp.jump(rd, imm, base=rs1)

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
        # Synchronizer.scala only counts arrivals. Software fences memory before the barrier.
        NU_SYNC_WARPS = warp.barrier(rs1, rs2, id_shift=0, contexts=1, slots=8, drains=())
        READ_TMASK    = warp.active_mask(rd)

    class Fences:
        FENCE_RW     = sweep
        FENCE_I      = replace(sweep, invalidate_fetch=True)
        FENCE_SHARED = LaneFence(("shared",))


UNRESOLVED = (
    "The data sweep assumes the hardware L0 cache. Cyclotron memory only acknowledges the request.",
    "WSPAWN covers a fresh prefix from warp zero. Warp reuse and concurrent launches remain open.",
    "Legacy BAR is unavailable. Only synchronous warp tasks with a discarded job ID are modeled.",
    "Dynamic rounding, floating flags, other precision modes and optional instruction families remain open.",
)
