"""RV32 arithmetic and structured warp control. See VX_wctl_unit.sv and VX_split_join.sv."""

from merlin.contracts.formulas import Formula, all_of, any_of
from merlin.contracts.isa.collective import LocalBarrier
from merlin.contracts.isa.encoding import Padding
from merlin.contracts.isa.lane_memory import Interleave, LaneFence, LaneSpace, Window
from merlin.contracts.isa.lane_ops import MaskOp
from merlin.contracts.isa.rv32 import InstructionCatalog

from .config import CONFIG
from .isa_encoding import VortexEncoding


class VortexISA(InstructionCatalog):
    encoding = VortexEncoding
    padding = Padding()

    def __init__(self) -> None:
        super().__init__()
        enc = self.encoding
        self.lane_arithmetic(enc, multiply=enc.multiply)
        self.memory()
        self.ordering()
        self.warp_control()

    def memory(self) -> None:
        # One core. Each warp stripes its stacks by word across consecutive threads.
        cfg = CONFIG
        stack = cfg.shared_base - cfg.threads * cfg.warps * cfg.stack_bytes
        rows = max(1, cfg.line_bytes // (cfg.threads * 4))
        stripe = Interleave(cfg.threads, cfg.stack_bytes, word_bytes=4, skew=rows)
        space = LaneSpace("global", base="rs1", bits=32, windows=(
            Window("io", 0x40, 0x10000, volatile=True),
            Window("global", stack, cfg.shared_base, layout=stripe if cfg.threads > 1 else None),
            Window("shared", cfg.shared_base, cfg.shared_base + cfg.shared_bytes),
        ))
        load, store = self.family(self.encoding.load), self.family(self.encoding.store)
        load("LB", space.load(1, signed=True))
        load("LH", space.load(2, signed=True))
        load("LW", space.load(4))
        load("LBU", space.load(1))
        load("LHU", space.load(2))
        store("SB", space.store(1))
        store("SH", space.store(2))
        store("SW", space.store(4))

    def ordering(self) -> None:
        # VX_decode.sv uses the predecessor and successor IORW masks.
        enc = self.encoding
        before, after = Formula.symbol(enc.predecessor.name), Formula.symbol(enc.successor.name)
        read, write, device = 2, 1, 12
        memory = ((before | after) & (read | write)) != 0
        both = (before & device) != 0
        self.family(enc.fence)("FENCE", LaneFence.ordered(
            "global",
            release=all_of(memory, any_of(both, (before & write) != 0, (after & read) == 0)),
            acquire=all_of(memory, any_of(both, (after & read) != 0)),
        ))

    def warp_control(self) -> None:
        enc = self.encoding
        control = self.family(enc.control)
        control("TMC", MaskOp.SET, operands=enc.one)
        control("WSPAWN", "Spawn warps at the requested PC.", operands=enc.two)
        control("WARP_JOIN", MaskOp.JOIN, operands=enc.one)
        # A local barrier reaches the arrival counter only after the selected LSU path drains.
        sync = LocalBarrier("rs1", "rs2", id_shift=8, contexts=CONFIG.warps,
                            drains=("pending", "requests", "stores", "mmu0", "mmu1"))
        control("BAR", sync, operands=enc.two)
        split = self.family(enc.split)
        split("WARP_SPLIT", MaskOp.SPLIT)
        split("WARP_SPLIT_NOT", MaskOp.SPLIT_NOT)
        pred = self.family(enc.pred)
        pred("PRED", MaskOp.FILTER)
        pred("PRED_NOT", MaskOp.FILTER_NOT)


CATALOG = VortexISA()
ISA = CATALOG.build()
UNRESOLVED = (
    "Only canonical operands, structured branches and distinct local blocking arrivals are qualified.",
    "Spawn, nonblocking and global synchronization, IO, FP and tensor instructions remain unqualified.",
)
