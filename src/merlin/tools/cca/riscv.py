"""Execute RISC-V scalar code with exact values and record where every value came from.

Registers and memory hold either an integer or ``None`` (unknown: a CSR read, a floating-point
result, an accelerator result, an uninitialised location). Every register or memory write gets
an id in a log entry naming the instruction and the earlier writes it read. Following those ids
backwards gives the exact instructions that produced a value.

The scalar machine is parameterised rather than fixed to RISC-V's byte-addressed program counter:
``pc_unit="word"`` counts instructions (branch offsets are halved, links add one) and
``delay_slots=1`` executes the instruction after a taken branch before redirecting.
Words this module does not execute are returned to the caller, which decides whether they are
accelerator commands.
"""

from __future__ import annotations

from array import array
from collections.abc import Callable
from dataclasses import dataclass, field

from merlin.contracts.isa.host import HostMachine as Machine
from merlin.contracts.numerics.words import WORD_OPS
from merlin.tools.cca import fp

REG_NAMES = ["zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
             "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6"]
CALLER_SAVED = (1, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31)
FP_CALLER_SAVED = (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31)
_FP_INT_RESULTS = ("fcmp", "fcvt.x.f", "fmv.x.f")


def written_registers(inst: Inst) -> tuple[set[int], set[int]]:
    """Integer and floating-point registers an instruction may write."""
    if inst.kind == "fp_load" or (inst.kind == "fp" and inst.name not in _FP_INT_RESULTS):
        return set(), {inst.rd}
    if inst.kind in ("store", "fp_store", "branch", "fence", "system"):
        return set(), set()
    return ({inst.rd} - {0}), set()


def sext(value: int, bits: int) -> int:
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def field_of(word: int, low: int, width: int) -> int:
    return (word >> low) & ((1 << width) - 1)


@dataclass(frozen=True)
class Write:
    """One register or memory write: the instruction and the writes whose values it read.

    ``relative`` marks a value computed from a base the emulator chose (the initial stack pointer):
    the emulator uses its concrete value, but a real run would not produce the same number.
    """

    pc: int
    sources: tuple[int, ...]
    value: int | None
    note: str = ""
    relative: bool = False


# ---- decoding --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Inst:
    kind: str  # op, op_imm, lui, auipc, jal, jalr, branch, load, store, system, fence, other, fp_*
    name: str
    rd: int = 0
    rs1: int = 0
    rs2: int = 0
    imm: int = 0
    size: int = 4
    word: int = 0


_OP = {(0, 0): "add", (0, 0x20): "sub", (1, 0): "sll", (2, 0): "slt", (3, 0): "sltu", (4, 0): "xor",
       (5, 0): "srl", (5, 0x20): "sra", (6, 0): "or", (7, 0): "and",
       (0, 1): "mul", (1, 1): "mulh", (2, 1): "mulhsu", (3, 1): "mulhu", (4, 1): "div", (5, 1): "divu",
       (6, 1): "rem", (7, 1): "remu"}
_OPI = {0: "addi", 2: "slti", 3: "sltiu", 4: "xori", 6: "ori", 7: "andi", 1: "slli", 5: "srli"}
#: Zba, Zbb and Zbs without counts, rotations and byte orders: {major opcode: {(funct3, funct7): (name, extension)}}.
_BITS = {
    0x33: {(2, 0x10): ("sh1add", "zba"), (4, 0x10): ("sh2add", "zba"), (6, 0x10): ("sh3add", "zba"),
           (7, 0x20): ("andn", "zbb"), (6, 0x20): ("orn", "zbb"), (4, 0x20): ("xnor", "zbb"),
           (4, 5): ("min", "zbb"), (5, 5): ("minu", "zbb"), (6, 5): ("max", "zbb"), (7, 5): ("maxu", "zbb"),
           (1, 0x24): ("bclr", "zbs"), (5, 0x24): ("bext", "zbs"), (1, 0x34): ("binv", "zbs"), (1, 0x14): ("bset", "zbs")},
    0x3B: {(0, 4): ("add.uw", "zba"), (2, 0x10): ("sh1add.uw", "zba"), (4, 0x10): ("sh2add.uw", "zba"),
           (6, 0x10): ("sh3add.uw", "zba"), (4, 4): ("zext.h", "zbb")},
    0x13: {(1, 0x24): ("bclri", "zbs"), (5, 0x24): ("bexti", "zbs"), (1, 0x34): ("binvi", "zbs"), (1, 0x14): ("bseti", "zbs"),
           (1, 0x30): ("sext", "zbb")},
    0x1B: {(1, 4): ("slli.uw", "zba")},
}
#: What each does with a and b, in base instructions that ``f`` computes.
BITS = {
    **{f"sh{k}add": lambda f, a, b, k=k: f("add", f("sll", a, k), b) for k in (1, 2, 3)},
    **{f"sh{k}add.uw": lambda f, a, b, k=k: f("add", f("sll", f("and", a, 0xFFFFFFFF), k), b) for k in (1, 2, 3)},
    "add.uw": lambda f, a, b: f("add", f("and", a, 0xFFFFFFFF), b),
    "sll.uw": lambda f, a, b: f("sll", f("and", a, 0xFFFFFFFF), b),
    "andn": lambda f, a, b: f("and", a, f("xor", b, -1)),
    "orn": lambda f, a, b: f("or", a, f("xor", b, -1)),
    "xnor": lambda f, a, b: f("xor", f("xor", a, b), -1),
    "sext": lambda f, a, b: f("sra", f("sll", a, 64 - b), 64 - b),
    "zext.h": lambda f, a, b: f("and", a, 0xFFFF),
    "bset": lambda f, a, b: f("or", a, f("sll", 1, b)),
    "bclr": lambda f, a, b: f("and", a, f("xor", f("sll", 1, b), -1)),
    "binv": lambda f, a, b: f("xor", a, f("sll", 1, b)),
    "bext": lambda f, a, b: f("and", f("srl", a, b), 1),
}
_BRANCH = {0: "beq", 1: "bne", 4: "blt", 5: "bge", 6: "bltu", 7: "bgeu"}
_LOAD = {0: ("lb", 1, True), 1: ("lh", 2, True), 2: ("lw", 4, True), 3: ("ld", 8, True),
         4: ("lbu", 1, False), 5: ("lhu", 2, False), 6: ("lwu", 4, False)}
_STORE = {0: ("sb", 1), 1: ("sh", 2), 2: ("sw", 4), 3: ("sd", 8)}


def decode(word: int, machine: Machine) -> Inst | None:
    """A 32-bit scalar instruction, or ``None`` when the word is not one this module executes."""
    op, rd, f3, rs1, rs2, f7 = word & 0x7F, (word >> 7) & 31, (word >> 12) & 7, (word >> 15) & 31, (word >> 20) & 31, word >> 25
    imm_i = sext(word >> 20, 12)
    rv64 = machine.xlen == 64
    if rv64 and (found := _BITS.get(op, {}).get((f3, f7 if op in (0x33, 0x3B) else f7 & ~1))) and machine.has(found[1]):
        return _bits(found[0], op, rd, rs1, rs2, word)
    if op == 0x37:
        return Inst("lui", "lui", rd, imm=sext(word & 0xFFFFF000, 32), word=word)
    if op == 0x17:
        return Inst("auipc", "auipc", rd, imm=sext(word & 0xFFFFF000, 32), word=word)
    if op == 0x6F:
        imm = (field_of(word, 31, 1) << 20) | (field_of(word, 12, 8) << 12) | (field_of(word, 20, 1) << 11) | (field_of(word, 21, 10) << 1)
        return Inst("jal", "jal", rd, imm=sext(imm, 21), word=word)
    if op == 0x67 and f3 == 0:
        return Inst("jalr", "jalr", rd, rs1, imm=imm_i, word=word)
    if op == 0x63 and f3 in _BRANCH:
        imm = (field_of(word, 31, 1) << 12) | (field_of(word, 7, 1) << 11) | (field_of(word, 25, 6) << 5) | (field_of(word, 8, 4) << 1)
        return Inst("branch", _BRANCH[f3], 0, rs1, rs2, sext(imm, 13), word=word)
    if op == 0x03 and f3 in _LOAD and (rv64 or f3 in (0, 1, 2, 4, 5)):
        return Inst("load", _LOAD[f3][0], rd, rs1, imm=imm_i, word=word)
    if op == 0x23 and f3 in _STORE and (rv64 or f3 < 3):
        imm = sext((f7 << 5) | rd, 12)
        return Inst("store", _STORE[f3][0], 0, rs1, rs2, imm, word=word)
    if op == 0x13:
        if f3 in (1, 5):
            shamt = (word >> 20) & (0x3F if rv64 else 0x1F)
            upper = word >> (26 if rv64 else 25)
            if upper not in ((0, 0x10 if rv64 else 0x20) if f3 == 5 else (0,)):
                return None
            name = "slli" if f3 == 1 else ("srai" if upper else "srli")
            return Inst("op_imm", name, rd, rs1, imm=shamt, word=word)
        return Inst("op_imm", _OPI[f3], rd, rs1, imm=imm_i, word=word)
    if op == 0x33 and (f3, f7) in _OP and (f7 != 1 or machine.has("m")):
        return Inst("op", _OP[(f3, f7)], rd, rs1, rs2, word=word)
    if rv64 and op == 0x1B:
        if f3 == 0:
            return Inst("op_imm", "addiw", rd, rs1, imm=imm_i, word=word)
        if (f3, f7) in ((1, 0), (5, 0), (5, 0x20)):
            return Inst("op_imm", {1: "slliw", 5: "sraiw" if f7 else "srliw"}[f3], rd, rs1, imm=rs2, word=word)
        return None
    if rv64 and op == 0x3B:
        names = {(0, 0): "addw", (0, 0x20): "subw", (1, 0): "sllw", (5, 0): "srlw", (5, 0x20): "sraw",
                 (0, 1): "mulw", (4, 1): "divw", (5, 1): "divuw", (6, 1): "remw", (7, 1): "remuw"}
        return Inst("op", names[(f3, f7)], rd, rs1, rs2, word=word) if (f3, f7) in names else None
    if op == 0x0F and f3 < 2:
        return Inst("fence", "fence.i" if f3 == 1 else "fence", word=word)
    if op == 0x73:
        if word == 0x00000073:
            return Inst("system", "ecall", word=word)
        if word == 0x00100073:
            return Inst("system", "ebreak", word=word)
        if f3 in (1, 2, 3, 5, 6, 7):
            name = ["", "csrrw", "csrrs", "csrrc", "", "csrrwi", "csrrsi", "csrrci"][f3]
            return Inst("csr", name, rd, rs1, imm=word >> 20, word=word)
        return Inst("system", "system", word=word)  # wfi, mret, ...
    if op == 0x2F and machine.has("a"):
        return Inst("amo", "amo", rd, rs1, rs2, word=word)
    if op in (0x07, 0x27, 0x43, 0x47, 0x4B, 0x4F, 0x53) and machine.has("f"):
        return _float(word, op, rd, rs1, rs2, f3, f7, imm_i)
    return None


def _bits(name, op, rd, rs1, rs2, word) -> Inst | None:
    if op in (0x33, 0x3B):
        return Inst("op", name, rd, rs1, rs2, word=word) if name != "zext.h" or not rs2 else None
    if name != "sext":
        return Inst("op_imm", name, rd, rs1, imm=(word >> 20) & 63, word=word)
    shape = {0x604: ("sext.b", 8), 0x605: ("sext.h", 16)}.get(word >> 20)
    return shape and Inst("op_imm", shape[0], rd, rs1, imm=shape[1], word=word)


_FP_OPS = {0x00: "fadd", 0x01: "fsub", 0x02: "fmul", 0x03: "fdiv", 0x0B: "fsqrt", 0x04: "fsgnj", 0x05: "fminmax",
           0x08: "fcvt.f.f", 0x14: "fcmp", 0x18: "fcvt.x.f", 0x1A: "fcvt.f.x", 0x1C: "fmv.x.f", 0x1E: "fmv.f.x"}
_FMA = {0x43: "fmadd", 0x47: "fmsub", 0x4B: "fnmsub", 0x4F: "fnmadd"}


def _float(word, op, rd, rs1, rs2, f3, f7, imm_i) -> Inst | None:
    """Floating-point instructions. ``imm`` carries the S-type offset, or rs3 for fused forms."""
    if op == 0x07 and f3 in (2, 3):
        return Inst("fp_load", "flw" if f3 == 2 else "fld", rd, rs1, imm=imm_i, word=word)
    if op == 0x27 and f3 in (2, 3):
        return Inst("fp_store", "fsw" if f3 == 2 else "fsd", 0, rs1, rs2, sext(((word >> 25) << 5) | rd, 12), word=word)
    if op in _FMA and (word >> 25) & 3 in (0, 1):
        return Inst("fp", _FMA[op], rd, rs1, rs2, imm=word >> 27, word=word)
    if op == 0x53 and (f7 >> 2) in _FP_OPS and f7 & 3 in (0, 1):
        return Inst("fp", _FP_OPS[f7 >> 2], rd, rs1, rs2, word=word)
    return None


def expand_compressed(half: int, machine: Machine) -> int | None:
    """The 32-bit equivalent of a compressed instruction (RV32C/RV64C integer subset)."""
    rv64 = machine.xlen == 64
    op, f3 = half & 3, half >> 13
    r = lambda n: 8 + n  # noqa: E731 - the compressed register numbering
    rd_ = r((half >> 2) & 7)
    rs1_ = r((half >> 7) & 7)
    full_rd = (half >> 7) & 31
    full_rs2 = (half >> 2) & 31

    def itype(imm, rs1, f3_, rd, opc):
        return ((imm & 0xFFF) << 20) | (rs1 << 15) | (f3_ << 12) | (rd << 7) | opc

    def rtype(f7, rs2, rs1, f3_, rd, opc):
        return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3_ << 12) | (rd << 7) | opc

    def stype(imm, rs2, rs1, f3_, opc):
        return ((imm >> 5 & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3_ << 12) | ((imm & 31) << 7) | opc

    def btype(imm, rs2, rs1, f3_):
        imm &= 0x1FFF
        return ((imm >> 12 & 1) << 31) | ((imm >> 5 & 0x3F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3_ << 12) | ((imm >> 1 & 0xF) << 8) | ((imm >> 11 & 1) << 7) | 0x63

    def jtype(imm, rd):
        imm &= 0x1FFFFF
        return ((imm >> 20 & 1) << 31) | ((imm >> 1 & 0x3FF) << 21) | ((imm >> 11 & 1) << 20) | ((imm >> 12 & 0xFF) << 12) | (rd << 7) | 0x6F

    b = lambda hi, lo: (half >> lo) & ((1 << (hi - lo + 1)) - 1)  # noqa: E731
    if op == 0:
        if f3 == 0:  # c.addi4spn
            imm = (b(10, 7) << 6) | (b(12, 11) << 4) | (b(5, 5) << 3) | (b(6, 6) << 2)
            return itype(imm, 2, 0, rd_, 0x13) if imm else None
        if f3 in (2, 3, 6, 7):
            if f3 in (3, 7) and not rv64:
                return None  # c.flw / c.fsw on RV32: not integer
            wide = f3 in (3, 7)
            imm = (b(12, 10) << 3) | (b(6, 5) << 6) if wide else (b(12, 10) << 3) | (b(6, 6) << 2) | (b(5, 5) << 6)
            if f3 < 4:
                return itype(imm, rs1_, 3 if wide else 2, rd_, 0x03)
            return stype(imm, rd_, rs1_, 3 if wide else 2, 0x23)
        if f3 in (1, 5):  # c.fld / c.fsd
            imm = (b(12, 10) << 3) | (b(6, 5) << 6)
            return itype(imm, rs1_, 3, rd_, 0x07) if f3 == 1 else stype(imm, rd_, rs1_, 3, 0x27)
        return None
    if op == 1:
        imm6 = sext((b(12, 12) << 5) | b(6, 2), 6)
        if f3 == 0:
            return itype(imm6, full_rd, 0, full_rd, 0x13)
        if f3 == 1:
            if rv64:
                return itype(imm6, full_rd, 0, full_rd, 0x1B) if full_rd else None
            imm = (b(12, 12) << 11) | (b(8, 8) << 10) | (b(10, 9) << 8) | (b(6, 6) << 7) | (b(7, 7) << 6) | (b(2, 2) << 5) | (b(11, 11) << 4) | (b(5, 3) << 1)
            return jtype(sext(imm, 12), 1)
        if f3 == 2:
            return itype(imm6, 0, 0, full_rd, 0x13)
        if f3 == 3:
            if full_rd == 2:
                imm = (b(12, 12) << 9) | (b(4, 3) << 7) | (b(5, 5) << 6) | (b(2, 2) << 5) | (b(6, 6) << 4)
                return itype(sext(imm, 10), 2, 0, 2, 0x13) if imm else None
            return ((imm6 & 0xFFFFF) << 12) | (full_rd << 7) | 0x37 if imm6 else None
        if f3 == 4:
            sub = b(11, 10)
            if sub in (0, 1):
                shamt = (b(12, 12) << 5) | b(6, 2)
                return itype(shamt | (0x400 if sub else 0), rs1_, 5, rs1_, 0x13)
            if sub == 2:
                return itype(imm6, rs1_, 7, rs1_, 0x13)
            rs2_ = r(b(4, 2))
            kind = (b(12, 12) << 2) | b(6, 5)
            table = {0: (0x20, 0, 0x33), 1: (0, 4, 0x33), 2: (0, 6, 0x33), 3: (0, 7, 0x33), 4: (0x20, 0, 0x3B), 5: (0, 0, 0x3B)}
            if kind not in table:
                return None
            f7_, f3_, opc = table[kind]
            return rtype(f7_, rs2_, rs1_, f3_, rs1_, opc)
        if f3 == 5:
            imm = (b(12, 12) << 11) | (b(8, 8) << 10) | (b(10, 9) << 8) | (b(6, 6) << 7) | (b(7, 7) << 6) | (b(2, 2) << 5) | (b(11, 11) << 4) | (b(5, 3) << 1)
            return jtype(sext(imm, 12), 0)
        imm = (b(12, 12) << 8) | (b(6, 5) << 6) | (b(2, 2) << 5) | (b(11, 10) << 3) | (b(4, 3) << 1)
        return btype(sext(imm, 9), 0, rs1_, 0 if f3 == 6 else 1)
    if op == 2:
        if f3 == 0:
            shamt = (b(12, 12) << 5) | b(6, 2)
            return itype(shamt, full_rd, 1, full_rd, 0x13)
        if f3 in (2, 3):
            imm = (b(12, 12) << 5) | (b(6, 4) << 2) | (b(3, 2) << 6) if f3 == 2 else (b(12, 12) << 5) | (b(6, 5) << 3) | (b(4, 2) << 6)
            return itype(imm, 2, f3, full_rd, 0x03) if (rv64 or f3 == 2) and full_rd else None
        if f3 == 1:
            imm = (b(12, 12) << 5) | (b(6, 5) << 3) | (b(4, 2) << 6)
            return itype(imm, 2, 3, full_rd, 0x07)
        if f3 == 4:
            if b(12, 12) == 0:
                if full_rs2 == 0:
                    return itype(0, full_rd, 0, 0, 0x67) if full_rd else None
                return rtype(0, full_rs2, 0, 0, full_rd, 0x33)
            if full_rd == 0 and full_rs2 == 0:
                return 0x00100073
            if full_rs2 == 0:
                return itype(0, full_rd, 0, 1, 0x67)
            return rtype(0, full_rs2, full_rd, 0, full_rd, 0x33)
        if f3 in (6, 7):
            imm = (b(12, 9) << 2) | (b(8, 7) << 6) if f3 == 6 else (b(12, 10) << 3) | (b(9, 7) << 6)
            if f3 == 7 and not rv64:
                return None
            return stype(imm, full_rs2, 2, 2 if f3 == 6 else 3, 0x23)
        if f3 == 5:
            imm = (b(12, 10) << 3) | (b(9, 7) << 6)
            return stype(imm, full_rs2, 2, 3, 0x27)
    return None


def text(inst: Inst, machine: Machine) -> str:
    rn = lambda i: REG_NAMES[i] if machine.xlen == 64 else f"x{i}"  # noqa: E731
    k = inst.kind
    if k in ("op",):
        return f"{inst.name} {rn(inst.rd)}, {rn(inst.rs1)}, {rn(inst.rs2)}"
    if k == "op_imm":
        return f"{inst.name} {rn(inst.rd)}, {rn(inst.rs1)}, {inst.imm}"
    if k in ("lui", "auipc"):
        return f"{inst.name} {rn(inst.rd)}, 0x{(inst.imm >> 12) & 0xFFFFF:x}"
    if k == "jal":
        return f"jal {rn(inst.rd)}, {inst.imm:+d}"
    if k == "jalr":
        return f"jalr {rn(inst.rd)}, {inst.imm}({rn(inst.rs1)})"
    if k == "branch":
        return f"{inst.name} {rn(inst.rs1)}, {rn(inst.rs2)}, {inst.imm:+d}"
    if k in ("load", "fp_load"):
        return f"{inst.name} {rn(inst.rd)}, {inst.imm}({rn(inst.rs1)})"
    if k in ("store", "fp_store"):
        return f"{inst.name} {rn(inst.rs2)}, {inst.imm}({rn(inst.rs1)})"
    if k == "csr":
        return f"{inst.name} {rn(inst.rd)}, 0x{inst.imm:x}, {rn(inst.rs1)}"
    return inst.name


# ---- execution -------------------------------------------------------------------------------

PAGE = 4096
MAX_HISTORY = 48


class Memory:
    """Byte memory in pages: value, whether it is known, and the write that produced it.

    After ``forget``, every byte outside the kept ranges reads as unknown, attributed to one write,
    until the program writes it again.
    """

    def __init__(self, image):
        self.image = image  # (base, bytes, label)
        self.pages: dict[int, tuple[bytearray, bytearray, array]] = {}
        self.image_ids: dict[str, int] = {}
        self.lost: tuple[int, tuple] | None = None  # (write id, kept (first, end) ranges)

    def _image_byte(self, address: int):
        for base, data, label in self.image:
            if base <= address < base + len(data):
                return data[address - base], label
        return None, None

    def _initial(self, address: int, state: State):
        """A byte the program has not written: the image, or unknown after ``forget``."""
        if self.lost is not None and not any(lo <= address < hi for lo, hi in self.lost[1]):
            return None, self.lost[0]
        byte, label = self._image_byte(address)
        return (byte, state.image_id(label, address)) if label is not None else (None, 0)

    def _page(self, number: int, state: State):
        page = self.pages.get(number)
        if page is None:
            values, known, ids = bytearray(PAGE), bytearray(PAGE), array("Q", bytes(8 * PAGE))
            for k in range(PAGE):
                byte, wid = self._initial(number * PAGE + k, state)
                values[k], known[k], ids[k] = byte or 0, byte is not None, wid
            page = self.pages[number] = (values, known, ids)
        return page

    def read(self, address: int, state: State):
        page = self.pages.get(address // PAGE)
        if page is None:
            return self._initial(address, state)
        values, known, ids = page
        k = address % PAGE
        return (values[k] if known[k] else None), ids[k]

    def write(self, address: int, byte, wid: int, state: State) -> None:
        values, known, ids = self._page(address // PAGE, state)
        k = address % PAGE
        values[k], known[k], ids[k] = (byte or 0), byte is not None, wid

    def live_ids(self):
        for _, _, ids in self.pages.values():
            yield from set(ids)
        if self.lost is not None:
            yield self.lost[0]

    def forget(self, keep, wid: int) -> None:
        """Make every byte outside the ``keep`` ranges unknown, attributed to write ``wid``."""
        self.lost = (wid, tuple(keep))
        for number, (_, known, ids) in self.pages.items():
            first, end = number * PAGE, (number + 1) * PAGE
            kept = [(max(lo, first) - first, min(hi, end) - first) for lo, hi in keep if lo < end and hi > first]
            if not kept:
                known[:] = bytearray(PAGE)
                ids[:] = array("Q", [wid]) * PAGE
                continue
            for k in range(PAGE):
                if not any(lo <= k < hi for lo, hi in kept):
                    known[k], ids[k] = 0, wid


@dataclass
class State:
    machine: Machine
    regs: list = field(default_factory=lambda: [0] * 32)
    reg_ids: list = field(default_factory=lambda: [0] * 32)  # write id of each register's value
    reg_identities: list[int] | None = None  # dynamic identity for symbolic branch exploration
    fregs: list = field(default_factory=lambda: [None] * 32)  # raw bits; binary32 values are NaN-boxed
    freg_ids: list = field(default_factory=lambda: [0] * 32)
    frm: int = 0  # dynamic rounding mode: round to nearest, ties to even
    csrs: dict = field(default_factory=dict)  # storage CSR number -> (value, write id)
    image: list = field(default_factory=list)
    log: dict = field(default_factory=dict)  # id -> Write
    pinned: set = field(default_factory=set)  # ids that must survive collection
    depth: dict = field(default_factory=dict)  # id -> length of its longest recorded history
    _collect_at: int = 400_000
    _interned: dict = field(default_factory=dict)  # Write -> id
    _image_ids: dict = field(default_factory=dict)
    _next: int = 1
    _next_reg_identity: int = 32
    _memory: Memory | None = None

    @property
    def memory(self) -> Memory:
        if self._memory is None:
            self._memory = Memory(self.image)
        return self._memory

    def new_write(self, pc: int, sources, value, note: str = "", relative: bool = False) -> int:
        """The id of a write; identical writes (same instruction, inputs and value) share one.

        A write is ``relative`` when it is given as such or reads a relative write; that survives the
        cut of a history longer than ``MAX_HISTORY`` writes, which keeps values carried around a loop
        (a counter, a random seed) from keeping every earlier iteration alive.
        """
        sources = tuple(sorted({s for s in sources if s}))
        relative = relative or any(self.log[s].relative for s in sources if s in self.log)
        depth = 1 + max((self.depth.get(s, 0) for s in sources), default=0)
        if depth > MAX_HISTORY:
            sources, depth, note = (), 1, note or f"history cut after {MAX_HISTORY} writes"
        entry = Write(pc, sources, value, note, relative)
        wid = self._interned.get(entry)
        if wid is None:
            wid = self._next
            self._next += 1
            self.log[wid] = entry
            self.depth[wid] = depth
            self._interned[entry] = wid
            if len(self.log) > self._collect_at:
                self.collect()
        return wid

    def image_id(self, label: str, address: int) -> int:
        if label not in self._image_ids:
            self._image_ids[label] = self.new_write(address, (), None, f"initial contents of {label}")
            self.pinned.add(self._image_ids[label])
        return self._image_ids[label]

    def collect(self) -> None:
        """Drop writes no register, memory byte or pinned record depends on."""
        live, todo = set(), [*self.reg_ids, *self.freg_ids, *self.pinned]
        if self._memory is not None:
            todo.extend(self._memory.live_ids())
        while todo:
            wid = todo.pop()
            if wid and wid not in live and wid in self.log:
                live.add(wid)
                todo.extend(self.log[wid].sources)
        self.log = {w: e for w, e in self.log.items() if w in live}
        self.depth = {w: self.depth[w] for w in self.log}
        self._interned = {e: w for w, e in self.log.items()}
        self._collect_at = max(400_000, 2 * len(self.log))

    def relative(self, wid: int) -> bool:
        """Whether write ``wid`` holds a value computed from a base the emulator chose."""
        entry = self.log.get(wid)
        return entry is not None and entry.relative

    def set_reg(self, r: int, value, wid: int, *, copy_from: int | None = None) -> None:
        if r:
            self.regs[r] = None if value is None else value & self.machine.mask
            self.reg_ids[r] = wid
            if self.reg_identities is not None:
                if copy_from is None:
                    self.reg_identities[r] = self._next_reg_identity
                    self._next_reg_identity += 1
                else:
                    self.reg_identities[r] = self.reg_identities[copy_from]

    def read_byte(self, address: int):
        return self.memory.read(address, self)

    def load(self, address: int, size: int):
        value, ids = 0, set()
        for k in range(size):
            byte, wid = self.memory.read(address + k, self)
            ids.add(wid)
            value = None if byte is None or value is None else value | (byte << (8 * k))
        return value, ids

    def store(self, address: int, size: int, value, wid: int) -> None:
        for k in range(size):
            self.memory.write(address + k, None if value is None else (value >> (8 * k)) & 0xFF, wid, self)

    def forget_bytes(self, ranges, wid: int) -> None:
        """Make the bytes of each ``(first, end)`` range unknown, attributed to write ``wid``."""
        for lo, hi in ranges:
            for address in range(lo, hi):
                self.memory.write(address, None, wid, self)

    def forget(self, pc: int, why: str, registers, fregisters) -> None:
        """Make the given registers unknown, as a call that was not executed may have written them."""
        wid = self.new_write(pc, (), None, why)
        for r in registers:
            self.set_reg(r, None, wid)
        for r in fregisters:
            self.fregs[r], self.freg_ids[r] = None, wid


@dataclass
class Step:
    """What one executed instruction did to control flow."""

    next_pc: int
    taken: bool = False  # a branch or jump redirected
    halt: str | None = None
    unknown_branch: bool = False
    unknown_jump: bool = False  # an indirect jump through an unknown register; ``halt`` says which
    call: bool = False
    ret: bool = False
    memory_write: tuple[int | None, int] | None = None


def _alu(name: str, a: int, b: int, xlen: int) -> int | None:
    mask = (1 << xlen) - 1
    if name in BITS:
        return BITS[name](lambda op, x, y: _alu(op, x, y & mask, xlen), a, b)
    if op := WORD_OPS.get(name):
        return op.evaluate(a, b, xlen)
    if name.endswith("w"):
        base = name[:-1]
        if base not in {"add", "sub", "sll", "srl", "sra", "mul", "div", "divu", "rem", "remu"}:
            return None
        value = _alu(base, a & 0xFFFFFFFF, b & 0xFFFFFFFF, 32)
        return None if value is None else sext(value, 32) & mask
    sa, sb = sext(a, xlen), sext(b, xlen)
    if name in ("div", "rem"):
        if not sb:
            return mask if name == "div" else a
        # Truncate toward zero without rounding a 64-bit quotient through binary64.
        quotient = abs(sa) // abs(sb)
        if (sa < 0) != (sb < 0):
            quotient = -quotient
        return (quotient if name == "div" else sa - sb * quotient) & mask
    res = {
        "mulh": (sa * sb) >> xlen, "mulhsu": (sa * b) >> xlen, "mulhu": (a * b) >> xlen,
        "divu": a // b if b else mask, "remu": a % b if b else a,
    }.get(name)
    return None if res is None else res & mask


IMMEDIATE = {"addi": "add", "slti": "slt", "sltiu": "sltu", "xori": "xor", "ori": "or", "andi": "and",
             "slli": "sll", "srli": "srl", "srai": "sra", "addiw": "addw", "slliw": "sllw", "srliw": "srlw",
             "sraiw": "sraw", "slli.uw": "sll.uw", "sext.b": "sext", "sext.h": "sext", "bseti": "bset", "bclri": "bclr",
             "binvi": "binv", "bexti": "bext"}


def execute(state: State, pc: int, inst: Inst, *,
            local_address: Callable[[int, int, int, bool], int] | None = None) -> Step:
    m = state.machine
    regs, ids = state.regs, state.reg_ids
    step_bytes = inst.size if m.pc_unit == "byte" else 1
    nxt = pc + step_bytes
    offset = (lambda imm: imm) if m.pc_unit == "byte" else (lambda imm: imm >> 1)

    def write(value, *sources, note="", copy_from=None):
        state.set_reg(inst.rd, value, state.new_write(pc, sources, value, note), copy_from=copy_from)

    k = inst.kind
    if k == "op":
        a, b = regs[inst.rs1], regs[inst.rs2]
        copied = None
        if inst.name == "add" and 0 in (inst.rs1, inst.rs2):
            # This also covers c.mv after expansion.
            copied = inst.rs1 or inst.rs2
        write(None if a is None or b is None else _alu(inst.name, a, b, m.xlen),
              ids[inst.rs1], ids[inst.rs2], copy_from=copied)
    elif k == "op_imm":
        a = regs[inst.rs1]
        b = inst.imm & m.mask
        # A register move preserves the value even when its bits are unknown.
        copied = inst.rs1 if inst.name == "addi" and inst.imm == 0 else None
        write(None if a is None else _alu(IMMEDIATE[inst.name], a, b, m.xlen), ids[inst.rs1], copy_from=copied)
    elif k == "lui":
        write(inst.imm & m.mask)
    elif k == "auipc":
        write((pc + (inst.imm if m.pc_unit == "byte" else inst.imm)) & m.mask)
    elif k == "jal":
        write(nxt)
        return Step(pc + offset(inst.imm), taken=True, call=inst.rd != 0)
    elif k == "jalr":
        base = regs[inst.rs1]
        source = ids[inst.rs1]
        is_ret = inst.rd == 0 and inst.rs1 == 1 and inst.imm == 0
        write(nxt)
        if base is None:
            return Step(nxt, halt=f"indirect jump through unknown {REG_NAMES[inst.rs1]} (write {source})",
                        unknown_jump=True)
        target = (base + inst.imm) & ~1 & m.mask if m.pc_unit == "byte" else (base + inst.imm) & m.mask
        return Step(target, taken=True, call=inst.rd != 0, ret=is_ret)
    elif k == "branch":
        a, b = regs[inst.rs1], regs[inst.rs2]
        if a is None or b is None:
            return Step(nxt, unknown_branch=True)
        sa, sb = sext(a, m.xlen), sext(b, m.xlen)
        taken = {"beq": a == b, "bne": a != b, "blt": sa < sb, "bge": sa >= sb, "bltu": a < b, "bgeu": a >= b}[inst.name]
        return Step(pc + offset(inst.imm) if taken else nxt, taken=taken)
    elif k == "fp_load":
        base = regs[inst.rs1]
        size = 4 if inst.name == "flw" else 8
        value, sources = (None, []) if base is None else state.load((base + inst.imm) & m.mask, size)
        if value is not None and size == 4:
            value = fp.box(0, value)
        state.fregs[inst.rd], state.freg_ids[inst.rd] = value, state.new_write(pc, sources, value)
    elif k == "fp":
        _execute_fp(state, pc, inst, write)
    elif k == "load":
        base = regs[inst.rs1]
        name, size, signed = _LOAD[{"lb": 0, "lh": 1, "lw": 2, "ld": 3, "lbu": 4, "lhu": 5, "lwu": 6}[inst.name]]
        if base is None:
            write(None, ids[inst.rs1], note="load from an unknown address")
        else:
            address = (base + inst.imm) & m.mask
            if local_address:
                address = local_address(pc, address, size, False)
            value, sources = state.load(address, size)
            if value is not None and signed:
                value = sext(value, 8 * size)
            write(value, *sources, note="" if value is not None or any(sources) else "memory the program did not write")
    elif k in ("store", "fp_store", "amo"):
        base = regs[inst.rs1]
        size = {"sb": 1, "sh": 2, "sw": 4, "sd": 8, "fsw": 4, "fsd": 8}.get(inst.name, 8)
        if k == "store":
            value, source = regs[inst.rs2], ids[inst.rs2]
        elif k == "fp_store":
            value, source = state.fregs[inst.rs2], state.freg_ids[inst.rs2]
        else:
            value, source = None, 0
            write(None, ids[inst.rs1], note="atomic memory operation")
        address = None if base is None else (base + (inst.imm if k != "amo" else 0)) & m.mask
        if address is not None:  # memory keeps the provenance of the stored value
            if local_address and k == "store":
                address = local_address(pc, address, size, True)
            wid = state.new_write(pc, (source,), value, "store") if source else state.new_write(pc, (), value, "store")
            state.store(address, size, value, wid)
        return Step(nxt, memory_write=(address, size))
    elif k == "csr":
        _execute_csr(state, pc, inst, write)
    elif k == "system":
        if inst.name in ("ecall", "ebreak"):
            return Step(nxt, halt=inst.name)
    return Step(nxt)


def _execute_fp(state: State, pc: int, inst: Inst, write_int) -> None:
    """One F/D arithmetic, conversion, compare or move instruction."""
    word = inst.word
    fmt = (word >> 25) & 3
    rm = (word >> 12) & 7
    rm = state.frm if rm == 7 else rm
    fr, fids, xr, xids = state.fregs, state.freg_ids, state.regs, state.reg_ids
    name = inst.name
    a, b = fr[inst.rs1], fr[inst.rs2]
    sources = (fids[inst.rs1], fids[inst.rs2])

    def write_f(value, *srcs):
        fr[inst.rd], fids[inst.rd] = value, state.new_write(pc, srcs, value)

    def known(*values):
        return all(v is not None for v in values)

    if name in ("fmadd", "fmsub", "fnmsub", "fnmadd"):
        c = fr[inst.imm]
        op = {"fmadd": "madd", "fmsub": "msub", "fnmsub": "nmsub", "fnmadd": "nmadd"}[name]
        value = fp.box(fmt, fp.arith(op, fmt, fp.unbox(fmt, a), fp.unbox(fmt, b), rm, fp.unbox(fmt, c))) if known(a, b, c) else None
        write_f(value, *sources, fids[inst.imm])
    elif name in ("fadd", "fsub", "fmul", "fdiv"):
        value = fp.box(fmt, fp.arith(name[1:], fmt, fp.unbox(fmt, a), fp.unbox(fmt, b), rm)) if known(a, b) else None
        write_f(value, *sources)
    elif name == "fsqrt":
        write_f(fp.box(fmt, fp.arith("sqrt", fmt, fp.unbox(fmt, a), 0, rm)) if known(a) else None, sources[0])
    elif name == "fsgnj":
        f3 = (word >> 12) & 7
        write_f(fp.box(fmt, fp.sign_inject(f3, fmt, fp.unbox(fmt, a), fp.unbox(fmt, b))) if known(a, b) else None, *sources)
    elif name == "fminmax":
        op = "fmin" if (word >> 12) & 7 == 0 else "fmax"
        write_f(fp.box(fmt, fp.minmax(op, fmt, fp.unbox(fmt, a), fp.unbox(fmt, b))) if known(a, b) else None, *sources)
    elif name == "fcvt.f.f":
        src = inst.rs2
        write_f(fp.box(fmt, fp.convert(fmt, src, fp.unbox(src, a), rm)) if known(a) else None, sources[0])
    elif name == "fcmp":
        op = {2: "feq", 1: "flt", 0: "fle"}.get((word >> 12) & 7)
        write_int(fp.compare(op, fmt, fp.unbox(fmt, a), fp.unbox(fmt, b)) if known(a, b) and op else None, *sources)
    elif name == "fcvt.x.f":
        signed, bits = inst.rs2 in (0, 2), 32 if inst.rs2 < 2 else 64
        value = fp.to_int(fmt, fp.unbox(fmt, a), signed, bits, rm) if known(a) else None
        write_int(None if value is None else sext(value, bits) if bits == 32 else value, sources[0])
    elif name == "fcvt.f.x":
        x = xr[inst.rs1]
        signed, bits = inst.rs2 in (0, 2), 32 if inst.rs2 < 2 else 64
        value = None
        if x is not None:
            value = fp.box(fmt, fp.from_int(fmt, sext(x, bits) if signed else x & ((1 << bits) - 1), rm))
        write_f(value, xids[inst.rs1])
    elif name == "fmv.x.f":
        if (word >> 12) & 7 == 1:
            write_int(fp.classify(fmt, fp.unbox(fmt, a)) if known(a) else None, sources[0])
        else:
            raw = None if a is None else (sext(a & 0xFFFFFFFF, 32) if fmt == 0 else a)
            write_int(raw, sources[0])
    elif name == "fmv.f.x":
        x = xr[inst.rs1]
        write_f(None if x is None else (fp.box(0, x & 0xFFFFFFFF) if fmt == 0 else x), xids[inst.rs1])


def _execute_csr(state: State, pc: int, inst: Inst, write_int) -> None:
    """CSR read-modify-write. Only declared storage CSRs keep values; others read as unknown."""
    m = state.machine
    number, f3 = inst.imm & 0xFFF, (inst.word >> 12) & 7
    storage = any(lo <= number <= hi for lo, hi in m.csr_storage)
    if storage and number not in state.csrs:
        state.csrs[number] = (0 if m.reset_zero else None, 0)
    old, old_id = state.csrs.get(number, (None, 0)) if storage else (None, 0)
    if f3 >= 5:
        operand, operand_id = inst.rs1, 0  # zero-extended 5-bit immediate
    else:
        operand, operand_id = state.regs[inst.rs1], state.reg_ids[inst.rs1]
    write_int(old, old_id, note="" if storage else "control and status register")
    if not storage:
        return
    action = f3 & 3
    if operand is None or (old is None and action != 1):
        new = None
    else:
        new = {1: operand, 2: (old or 0) | operand, 3: (old or 0) & ~operand}[action] & m.mask
    state.csrs[number] = (new, state.new_write(pc, (old_id, operand_id), new, "csr"))
