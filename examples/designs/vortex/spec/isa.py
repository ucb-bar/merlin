"""RV32 instructions run on active threads. Warp control selects the next active set."""

from merlin.contracts.formulas import Formula, all_of, any_of
from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.exchange import Shuffle, Vote
from merlin.contracts.isa.lane_memory import (
    AccessType,
    Interleave,
    LaneFence,
    LaneMemory,
    LaneSpace,
    Window,
)
from merlin.contracts.isa.lane_ops import WarpControl
from merlin.contracts.isa.rv32 import InstructionCatalog

from .config import CONFIG, VortexConfig
from .isa_encoding import VortexEncoding, imm, offset, rd, rs1, rs2

I8, I16, I32 = AccessType.I8, AccessType.I16, AccessType.I32
U8, U16 = AccessType.U8, AccessType.U16
vote = Vote(bit=0)
shuffle = Shuffle(delta=0, clamp=6, segment=12)


class VortexISA(InstructionCatalog):
    encoding = VortexEncoding
    padding = Padding()

    def __init__(self, cfg: VortexConfig = CONFIG) -> None:
        self.configuration = cfg
        super().__init__()
        enc = self.encoding

        # RV32 register, immediate and shift operations, plus the low word of MUL.
        self.lane_arithmetic(enc, multiply=enc.multiply)

        memory = LaneMemory(address_space(cfg))
        load_address = rs1 + imm
        store_address = rs1 + offset

        class Memory:
            LB  = rd.write(memory.load(load_address, I8))
            LH  = rd.write(memory.load(load_address, I16))
            LW  = rd.write(memory.load(load_address, I32))
            LBU = rd.write(memory.load(load_address, U8))
            LHU = rd.write(memory.load(load_address, U16))

            SB = memory.store(store_address, rs2, I8)
            SH = memory.store(store_address, rs2, I16)
            SW = memory.store(store_address, rs2, I32)

            FENCE = memory_order()

        warp = WarpControl()

        class Warps:
            TMC       = warp.activate(rs1)
            WSPAWN    = warp.spawn(rs1, rs2, lanes="first")
            WARP_JOIN = warp.join(rs1)
            BAR       = warp.barrier(
                rs1, rs2, id_shift=8, contexts=cfg.warps,
                drains=("pending", "requests", "stores", "mmu0", "mmu1"),
            )
            WSYNC     = LaneFence(warp_pending="pending")

            WARP_SPLIT     = warp.split(rs1, token=rd)
            WARP_SPLIT_NOT = warp.split(rs1, token=rd, invert=True)
            PRED           = warp.filter(rs1, rs2)
            PRED_NOT       = warp.filter(rs1, rs2, invert=True)

        class Exchange:
            VOTE_ALL  = rd.write(vote.all(rs1))
            VOTE_ANY  = rd.write(vote.any(rs1))
            VOTE_UNI  = rd.write(vote.uniform(rs1))
            VOTE_BAL  = rd.write(vote.ballot(rs1))

            SHFL_UP   = rd.write(shuffle.up(rs1, rs2))
            SHFL_DOWN = rd.write(shuffle.down(rs1, rs2))
            SHFL_BFLY = rd.write(shuffle.xor(rs1, rs2))
            SHFL_IDX  = rd.write(shuffle.index(rs1, rs2))

        self.equations(Memory, enc.load, enc.store, enc.fence)
        self.equations(Warps, enc.control, enc.split, enc.pred)
        self.equations(Exchange, enc.vote, enc.shuffle)


def address_space(cfg: VortexConfig) -> LaneSpace:
    """Each warp stripes stack words across consecutive threads below shared memory."""
    stack = cfg.shared_base - cfg.threads * cfg.warps * cfg.stack_bytes
    word_bytes = 4
    rows = max(1, cfg.line_bytes // (cfg.threads * word_bytes))
    stripe = Interleave(cfg.threads, cfg.stack_bytes, word_bytes=word_bytes, skew=rows)
    assert cfg.shared_bytes is not None
    end = cfg.shared_base + cfg.shared_bytes
    windows: tuple[Window, ...] = (
        Window("io", 0x40, 0x10000, volatile=True),
        Window("global", stack, cfg.shared_base, layout=stripe if cfg.threads > 1 else None),
        Window("shared", cfg.shared_base, end),
    )
    # The decoder still routes the unused tail locally. Exclude it from ordinary RAM.
    if cfg.shared_bytes < cfg.shared_aperture:
        windows += (Window("unbacked", end, cfg.shared_base + cfg.shared_aperture, volatile=True),)
    return LaneSpace("global", base=rs1.name, bits=32, windows=windows)


def memory_order() -> LaneFence:
    """VX_decode.sv selects cache operations from the predecessor and successor IORW masks."""
    before = Formula.symbol(VortexEncoding.predecessor.name)
    after = Formula.symbol(VortexEncoding.successor.name)
    read, write, device = 0b0010, 0b0001, 0b1100
    memory = ((before | after) & (read | write)) != 0
    io_before = (before & device) != 0
    writes_before = (before & write) != 0
    reads_after = (after & read) != 0
    return LaneFence.ordered(
        "global",
        release=all_of(memory, any_of(io_before, writes_before, (after & read) == 0)),
        acquire=all_of(memory, any_of(io_before, reads_after)),
    )


CATALOG = VortexISA()
ISA = CATALOG.build()
UNRESOLVED = (
    "Only canonical operands, structured branches and distinct local blocking arrivals are qualified.",
    "WSPAWN covers a fresh prefix from warp zero. Warp reuse and concurrent launches remain open.",
    "Nonblocking and global synchronization, IO, FP and tensor instructions remain unqualified.",
)
