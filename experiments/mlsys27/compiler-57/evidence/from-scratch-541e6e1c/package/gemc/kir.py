"""Kernel IR: loop nests of RoCC commands with affine operands, printed as LLVM-dialect MLIR.

Every address is `base + constant + sum(coefficient * induction variable)`; loop bounds are literals. The
host therefore only counts, adds and issues.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

from . import isa


class Expr:
    """constant + sum(coef * iv) + at most one pointer base."""
    __slots__ = ("const", "terms", "base")

    def __init__(self, const=0, terms=None, base=None):
        self.const, self.terms, self.base = const, terms or {}, base

    @staticmethod
    def of(x):
        return x if isinstance(x, Expr) else Expr(int(x))

    def __add__(self, other):
        o = Expr.of(other)
        if self.base is not None and o.base is not None:
            raise ValueError("sum of two pointers")
        t = dict(self.terms)
        for k, v in o.terms.items():
            t[k] = t.get(k, 0) + v
        return Expr(self.const + o.const, {k: v for k, v in t.items() if v}, self.base if o.base is None else o.base)

    __radd__ = __add__

    def __mul__(self, c):
        if self.base is not None and c != 1:
            raise ValueError("scaled pointer")
        return Expr(self.const * c, {k: v * c for k, v in self.terms.items() if v * c}, self.base)

    __rmul__ = __mul__

    def __sub__(self, other):
        return self + Expr.of(other) * -1


@dataclass
class Loop:
    iv: int
    count: int
    body: list


@dataclass
class Rocc:
    funct: int
    rs1: Expr
    rs2: Expr


@dataclass
class Fence:
    pass


@dataclass
class Task:
    """Everything up to the next marker belongs to this task of a mixed program; lane is mesh or host_scalar."""
    index: int
    lane: str


@dataclass
class LoadScalar:
    """One scalar configuration word (a live readout scale), read once from a caller pointer."""
    name: str
    addr: Expr
    bits: int


@dataclass
class Global:
    name: str
    size: int
    data: bytes | None  # None: writable internal storage


@dataclass
class Kernel:
    nargs: int
    body: list = field(default_factory=list)
    globals: dict = field(default_factory=dict)

    def __post_init__(self):
        self._cur = self.body
        self._niv = 0
        self._const = {}

    # ---- values -------------------------------------------------------------------------------------------
    def arg(self, i):
        return Expr(base=("arg", i))

    def constant(self, data: bytes) -> Expr:
        data = bytes(data)
        if data not in self._const:
            name = f"lit{len(self._const)}"
            self._const[data] = name
            self.globals[name] = Global(name, len(data), data)
        return Expr(base=("glob", self._const[data]))

    def temp(self, size: int, tag="tmp") -> Expr:
        """Kernel-owned writable storage; the 64 spare bytes keep byte-shifted reads in bounds."""
        name = f"{tag}{len(self.globals)}"
        self.globals[name] = Global(name, max(1, size) + 64, None)
        return Expr(base=("glob", name))

    # ---- structure ----------------------------------------------------------------------------------------
    @contextmanager
    def loop(self, count):
        if count == 1:
            yield Expr(0)
            return
        iv = self._niv
        self._niv += 1
        node = Loop(iv, count, [])
        outer, self._cur = self._cur, node.body
        try:
            yield Expr(0, {iv: 1})
        finally:
            self._cur = outer
        if node.body and count > 0:
            outer.append(node)

    def tiles(self, total, step):
        """(offset, size) of each tile of `total`: one loop over the full tiles, then the tail."""
        full, tail = divmod(total, step)
        if full:
            with self.loop(full) as i:
                yield i * step, step
        if tail:
            yield Expr(full * step), tail

    def emit(self, funct, rs1=0, rs2=0):
        self._cur.append(Rocc(funct, Expr.of(rs1), Expr.of(rs2)))

    def fence(self):
        if not (self._cur and isinstance(self._cur[-1], Fence)):
            self._cur.append(Fence())

    def scalar(self, addr, bits=32):
        name = f"s{sum(isinstance(x, LoadScalar) for x in self.body)}"
        self.body.append(LoadScalar(name, Expr.of(addr), bits))
        return Expr(base=("scalar", name))

    # ---- commands -----------------------------------------------------------------------------------------
    def prologue(self):
        self.fence()
        self.emit(isa.FLUSH)
        self.config_ex()

    def config_ex(self, **kw):
        a, b = isa.config_ex(**kw)
        self.emit(isa.CONFIG, a, b)

    def config_ld(self, stride, state=0, shrink=0, scale_bits=isa.ONE, block_stride=isa.DIM):
        self.emit(isa.CONFIG, isa.config_ld(state, shrink, scale_bits, block_stride), stride)

    def config_st(self, stride, scale_bits=isa.ONE, act=0, pool=None):
        """scale_bits: an integer, or an Expr already holding the f32 bits in its upper word."""
        rs2 = scale_bits + stride if isinstance(scale_bits, Expr) else (scale_bits << 32) | stride
        self.emit(isa.CONFIG, isa.config_st(act, pool), rs2)

    def mvin(self, dram, local, rows, cols, state=0):
        self.emit(isa.LOAD_FUNCT[state], dram, local + isa.local(0, rows, cols))

    def mvout(self, dram, local, rows, cols):
        self.emit(isa.MVOUT, dram, local + isa.local(0, rows, cols))

    def preload(self, bd, c, bd_rows, bd_cols, c_rows, c_cols):
        self.emit(isa.PRELOAD, bd + isa.local(0, bd_rows, bd_cols), c + isa.local(0, c_rows, c_cols))

    def compute(self, a, a_rows, a_cols, bd=isa.GARBAGE, bd_rows=isa.DIM, bd_cols=isa.DIM, accumulate=False):
        self.emit(isa.COMPUTE_ACCUMULATE if accumulate else isa.COMPUTE_PRELOADED,
                  a + isa.local(0, a_rows, a_cols), bd + isa.local(0, bd_rows, bd_cols))

    def unroll(self, budget=256):
        """Expand every loop when the whole kernel then has at most `budget` commands.

        A short straight-line kernel gives each command literal operands (caller pointer + constant), so the
        load and store identities are readable from the emitted code. The bound is a constant: kernels that
        would exceed it keep all their loops, so code size never follows the tensor extents.
        """
        def size(body):
            return sum(x.count * size(x.body) if isinstance(x, Loop) else 1 for x in body)

        def bind(e, iv, v):
            return Expr(e.const + e.terms[iv] * v, {k: c for k, c in e.terms.items() if k != iv}, e.base) \
                if iv in e.terms else e

        def expand(body, env):
            out = []
            for x in body:
                if isinstance(x, Loop):
                    for v in range(x.count):
                        out += expand(x.body, {**env, x.iv: v})
                elif isinstance(x, Rocc):
                    a, b = x.rs1, x.rs2
                    for iv, v in env.items():
                        a, b = bind(a, iv, v), bind(b, iv, v)
                    out.append(Rocc(x.funct, a, b))
                else:
                    out.append(x)
            return out
        if size(self.body) <= budget:
            self.body = self._cur = expand(self.body, {})

    # ---- LLVM ---------------------------------------------------------------------------------------------
    def instruction_count(self, body=None):
        """Scheduled instructions; a scalar host nest states its own count."""
        def n(body):
            return sum(n(x.body) if isinstance(x, Loop) else getattr(x, "instructions", None) or isinstance(x, (Rocc, Fence))
                       for x in body)
        return n(self.body if body is None else body)

    def to_llvm(self, symbol="kernel_entry", tag=None) -> str:
        return _Printer(self, tag).module(symbol)


def _wrap64(v):
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >> 63 else v


class _Printer:
    def __init__(self, k, tag):
        self.k, self.out, self.n, self.nb = k, [], 0, 0
        self.tag = self.tagged(tag)
        self.consts, self.bases = {}, {}

    @staticmethod
    def tagged(task):
        return f" {{merlin.global_task = {task} : i64}}" if task is not None else ""

    def v(self):
        self.n += 1
        return f"%{self.n}"

    def line(self, s):
        self.out.append("    " + s)

    def const(self, c):
        c = _wrap64(c)
        r = self.consts.get(c)
        if r is None:
            r = self.consts[c] = self.v()
        return r

    def expr(self, e, ivs):
        parts = []
        if e.base is not None:
            parts.append(self.bases[e.base])
        for iv, coef in e.terms.items():
            r = ivs[iv]
            if coef != 1:
                p = self.v()
                self.line(f'{p} = "llvm.mul"({r}, {self.const(coef)})'
                          f"{self.tag} : (i64, i64) -> i64")
                r = p
            parts.append(r)
        if e.const or not parts:
            parts.append(self.const(e.const))
        acc = parts[0]
        for p in parts[1:]:
            r = self.v()
            self.line(f'{r} = "llvm.add"({acc}, {p})'
                      f"{self.tag} : (i64, i64) -> i64")
            acc = r
        return acc

    def asm(self, text, args):
        cons = ",".join(["r"] * len(args) + ["~{memory}"])
        types = ", ".join(["i64"] * len(args))
        self.line(f'"llvm.inline_asm"({", ".join(args)}) <{{asm_string = "{text}", constraints = "{cons}", '
                  f"has_side_effects}}>{self.tag} : ({types}) -> ()")

    def block(self, body, ivs):
        for x in body:
            if hasattr(x, "print_llvm"):
                x.print_llvm(self, ivs)
            elif isinstance(x, Task):
                self.tag = self.tagged(x.index)
            elif isinstance(x, Rocc):
                a, b = self.expr(x.rs1, ivs), self.expr(x.rs2, ivs)
                self.asm(f".insn r 0x7b, 0x3, {x.funct}, x0, $0, $1", [a, b])
            elif isinstance(x, Fence):
                self.asm("fence", [])
            elif isinstance(x, LoadScalar):
                addr, ptr, raw, wide, up = self.expr(x.addr, ivs), self.v(), self.v(), self.v(), self.v()
                self.line(f'{ptr} = "llvm.inttoptr"({addr}){self.tag} : (i64) -> !llvm.ptr')
                self.line(f'{raw} = "llvm.load"({ptr}) <{{alignment = {x.bits // 8} : i64, ordering = 0 : i64}}>'
                          f"{self.tag} : (!llvm.ptr) -> i{x.bits}")
                self.line(f'{wide} = "llvm.zext"({raw}){self.tag} : (i{x.bits}) -> i64')
                self.line(f'{up} = "llvm.shl"({wide}, {self.const(32)})'
                          f"{self.tag} : (i64, i64) -> i64")
                self.bases[("scalar", x.name)] = up
            else:
                self.nb += 1
                n = self.nb
                head, body, exit_ = f"^head{n}", f"^body{n}", f"^exit{n}"
                iv, nxt, c = f"%iv{n}", self.v(), self.v()
                self.line(f'"llvm.br"({self.const(0)}) [{head}]{self.tag} : (i64) -> ()')
                self.out.append(f"  {head}({iv}: i64):")
                self.line(f'{c} = "llvm.icmp"({iv}, {self.const(x.count)}) <{{predicate = 6 : i64}}>'
                          f"{self.tag} : (i64, i64) -> i1")
                self.line(f'"llvm.cond_br"({c}) [{body}, {exit_}] '
                          f"<{{operandSegmentSizes = array<i32: 1, 0, 0>}}>{self.tag} : (i1) -> ()")
                self.out.append(f"  {body}:")
                self.block(x.body, {**ivs, x.iv: iv})
                self.line(f'{nxt} = "llvm.add"({iv}, {self.const(1)}){self.tag} : (i64, i64) -> i64')
                self.line(f'"llvm.br"({nxt}) [{head}]{self.tag} : (i64) -> ()')
                self.out.append(f"  {exit_}:")

    def module(self, symbol):
        k = self.k
        head = []
        for g in k.globals.values():
            ty = f"!llvm.array<{g.size} x i8>"
            if g.data is None:
                init = ""
                body = f'({{\n    %0 = "llvm.mlir.zero"() : () -> {ty}\n    "llvm.return"(%0) : ({ty}) -> ()\n  }})'
                const = ""
            else:
                raw = g.data
                val = (f"dense<{raw[0] - 256 if raw[0] > 127 else raw[0]}>" if len(set(raw)) == 1
                       else f'dense<"0x{raw.hex().upper()}">')
                init, body, const = f"value = {val} : tensor<{g.size}xi8>", "({\n  })", "constant, "
            props = ", ".join(p for p in (f"addr_space = 0 : i32, alignment = 64 : i64, {const}global_type = {ty}, "
                                          f'linkage = #llvm.linkage<internal>, sym_name = "{g.name}"', init) if p)
            head.append(f'  "llvm.mlir.global"() <{{{props}, visibility_ = 0 : i64}}> {body} : () -> ()')
        for i in range(k.nargs):
            self.bases[("arg", i)] = f"%p{i}"
        for g in k.globals:
            self.bases[("glob", g)] = f"%g_{g}"
        entry_tag = self.tag  # the entry block's address plumbing belongs to the wrapper, not to a task
        self.block(k.body, {})
        self.tag = entry_tag
        args = ", ".join(f"%a{i}: !llvm.ptr" for i in range(k.nargs))
        types = ", ".join(["!llvm.ptr"] * k.nargs)
        entry = []
        for i in range(k.nargs):
            entry.append(f'    %p{i} = "llvm.ptrtoint"(%a{i}){self.tag} : (!llvm.ptr) -> i64')
        for g in k.globals:
            entry.append(f'    %q_{g} = "llvm.mlir.addressof"() <{{global_name = @{g}}}>{self.tag} : () -> !llvm.ptr')
            entry.append(f'    %g_{g} = "llvm.ptrtoint"(%q_{g}){self.tag} : (!llvm.ptr) -> i64')
        for c, r in self.consts.items():
            entry.append(f'    {r} = "llvm.mlir.constant"() <{{value = {c} : i64}}>{self.tag} : () -> i64')
        fn = (f'  "llvm.func"() <{{CConv = #llvm.cconv<ccc>, function_type = !llvm.func<void ({types})>, '
              f'linkage = #llvm.linkage<external>, sym_name = "{symbol}", visibility_ = 0 : i64}}> ({{\n'
              f"  ^entry({args}):" if k.nargs else
              f'  "llvm.func"() <{{CConv = #llvm.cconv<ccc>, function_type = !llvm.func<void ()>, '
              f'linkage = #llvm.linkage<external>, sym_name = "{symbol}", visibility_ = 0 : i64}}> ({{')
        # The harness completes the kernel through this fence-only symbol.
        complete = ('  "llvm.func"() <{CConv = #llvm.cconv<ccc>, function_type = !llvm.func<void ()>, '
                    'linkage = #llvm.linkage<external>, sym_name = "kernel_complete", visibility_ = 0 : i64}> ({\n'
                    '    "llvm.inline_asm"() <{asm_string = "fence", constraints = "~{memory}", has_side_effects}>'
                    ' : () -> ()\n    "llvm.return"() : () -> ()\n  }) : () -> ()')
        return "\n".join(["builtin.module {", *head, fn, *entry, *self.out,
                          '    "llvm.return"() : () -> ()', "  }) : () -> ()", complete, "}", ""])
