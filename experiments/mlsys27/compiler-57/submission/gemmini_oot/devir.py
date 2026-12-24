"""Device-loop IR: structured loops around RoCC commands with affine operands.

A `Kernel` is built by a lowering through small methods which mirror the ISA (`mvin`, `mvout`,
`preload`, `compute`, `config_*`, `fence`).  Every operand is an `Aff`: an integer constant plus
integer multiples of enclosing loop variables plus at most one buffer base pointer.  Nothing else
can reach a command, so tensor payloads can never flow through host registers.  The only exception
is `ScalarWord`: one declared f32/i32 *configuration* word read from a scalar argument.

Units: DRAM addresses and strides are BYTES.  Local addresses are ROWS (16 int8 or 16 int32 lanes).
"""
from __future__ import annotations

import struct
from contextlib import contextmanager
from dataclasses import dataclass, field

DIM = 16
SP_ROWS = 16384
ACC_ROWS = 1024
MAX_BLOCK_LEN = 4  # an mvin of at most 4 blocks = 64 lanes of 16 rows
DMA_BYTES = 64     # bytes one load row may transfer: the reader's progress counter has six bits (DMA.scala bytesRequested)

F_CONFIG, F_MVIN2, F_MVIN, F_MVOUT, F_COMPUTE_PRE, F_COMPUTE_ACC, F_PRELOAD, F_FLUSH = range(8)
F_MVIN3 = 14
ACC_BIT, ACCUMULATE_BIT, FULL_BIT = 1 << 31, 1 << 30, 1 << 29
GARBAGE = 0xFFFFFFFF


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def scale_bits(scale: float) -> int:
    """Word of a literal load or readout scale.  The unit rounds an integer times the scale and saturates to int8, so
    beyond 2**7 every scale acts alike: a nonzero integer saturates.  RTL saturates any product, but Spike rounds
    through int64, which 2**31 * 2**30 fits."""
    return f32_bits(max(-2.0**30, min(scale, 2.0**30)))


@dataclass(frozen=True)
class Buf:
    """A DRAM buffer. kind: arg (kernel pointer), temp (module scratch storage), const (read-only)."""
    name: str
    kind: str
    nbytes: int

    def at(self, off=0) -> "Aff":
        a = aff(off)
        if a.base is not None:
            raise ValueError("offset already has a base")
        return Aff(a.const, a.terms, self)


@dataclass(frozen=True)
class Var:
    id: int
    count: int

    def __mul__(self, k):
        return aff(self) * k
    __rmul__ = __mul__

    def __add__(self, o):
        return aff(self) + o
    __radd__ = __add__


@dataclass(frozen=True)
class Aff:
    const: int = 0
    terms: tuple = ()  # sorted ((Var, coef), ...), coef != 0
    base: Buf | None = None

    def __add__(self, o):
        o = aff(o)
        if self.base is not None and o.base is not None:
            raise ValueError("sum of two pointers")
        t = dict(self.terms)
        for v, c in o.terms:
            t[v] = t.get(v, 0) + c
        terms = tuple(sorted(((v, c) for v, c in t.items() if c), key=lambda p: p[0].id))
        return Aff(self.const + o.const, terms, self.base or o.base)
    __radd__ = __add__

    def __sub__(self, o):
        return self + aff(o) * -1

    def __mul__(self, k: int):
        if self.base is not None:
            raise ValueError("scaled pointer")
        k = int(k)
        return Aff(self.const * k, tuple((v, c * k) for v, c in self.terms) if k else (), None)
    __rmul__ = __mul__


def aff(x) -> Aff:
    if isinstance(x, Aff):
        return x
    if isinstance(x, Var):
        return Aff(0, ((x, 1),), None) if x.count > 1 else Aff(0)
    return Aff(int(x))


@dataclass(frozen=True)
class ScalarWord:
    """(zext(load u32 from ptr) << 32) | low : scalar configuration delivered at run time."""
    ptr: Aff
    low: int


@dataclass
class Cmd:
    funct: int
    rs1: object
    rs2: object
    note: str = ""


@dataclass
class Fence:
    pass


@dataclass
class Loop:
    var: Var
    body: list = field(default_factory=list)


@dataclass
class Mark:
    """Following commands belong to whole-program task `task` (emitted as merlin.global_task)."""
    task: int


@dataclass
class HostCode:
    """Scalar host code of a declared host task; `emit(emitter)` appends LLVM operations."""
    emit: object


def sp(row) -> Aff:
    return aff(row)


def acc(row, accumulate=False, full=False) -> Aff:
    return aff(row) + (ACC_BIT | (ACCUMULATE_BIT if accumulate else 0) | (FULL_BIT if full else 0))


def _is_zero(a: Aff) -> bool:
    """DRAM address 0: the load writes zeros without reading memory."""
    return a.base is None and not a.terms and a.const == 0


class Kernel:
    """Builder for one device program."""

    def __init__(self):
        self.args: list[Buf] = []
        self.temps: list[Buf] = []
        self.consts: dict[str, tuple[Buf, bytes]] = {}
        self._const_by_data: dict[bytes, Buf] = {}
        self.body: list = []
        self._stack = [self.body]
        self._nvar = 0
        self._lanes: dict = {}      # load lane -> (shrink, block stride) of its latest configuration
        self.regions: list = []     # (first, end, outputs): top-level nodes producing that many elements

    # ---- buffers -------------------------------------------------------------------------------
    def arg(self, name: str, nbytes: int) -> Buf:
        b = Buf(name, "arg", int(nbytes))
        self.args.append(b)
        return b

    def temp(self, nbytes: int, hint="tmp") -> Buf:
        b = Buf(f"{hint}_t{len(self.temps)}", "temp", int(nbytes))
        self.temps.append(b)
        return b

    def const(self, data: bytes, hint="lit") -> Buf:
        """Immutable module data usable as a DMA source. Identical bytes share one symbol."""
        data = bytes(data)
        if data not in self._const_by_data:
            b = Buf(f"{hint}_c{len(self.consts)}", "const", len(data))
            self.consts[b.name] = (b, data)
            self._const_by_data[data] = b
        return self._const_by_data[data]

    # ---- control -------------------------------------------------------------------------------
    @contextmanager
    def loop(self, count: int):
        """`with k.loop(n) as i:`  i runs 0..n-1.  A single-trip loop leaves no loop behind."""
        count = int(count)
        if count < 1:
            raise ValueError("empty loop")
        v = Var(self._nvar, count)
        self._nvar += 1
        if count == 1:
            yield v
            return
        node = Loop(v)
        self._stack[-1].append(node)
        self._stack.append(node.body)
        try:
            yield v
        finally:
            self._stack.pop()

    def cmd(self, funct, rs1, rs2, note=""):
        w = lambda x: x if isinstance(x, ScalarWord) else aff(x)
        self._stack[-1].append(Cmd(funct, w(rs1), w(rs2), note))

    def fence(self):
        cur = self._stack[-1]
        if not (cur and isinstance(cur[-1], Fence)):
            cur.append(Fence())

    # ---- commands ------------------------------------------------------------------------------
    def flush(self):
        self.cmd(F_FLUSH, 0, 0, "flush")

    def config_ex(self, act=0, a_stride=1, c_stride=1, a_transpose=0, b_transpose=0, dataflow=1):
        """dataflow 1 = weight stationary."""
        rs1 = (f32_bits(1.0) << 32) | (a_stride << 16) | (b_transpose << 9) | (a_transpose << 8) | (act << 3) | (dataflow << 2)
        self.cmd(F_CONFIG, rs1, c_stride << 48, "config_ex")

    def config_ld(self, stride, scale=1.0, shrink=False, block_stride=DIM, pixel_repeats=1, id=0):
        """stride: bytes between DRAM rows. shrink: int8 data into the int32 accumulator."""
        if not 0 <= stride < 1 << 32:
            raise ValueError(f"load stride {stride} outside the unsigned register")
        rs1 = (scale_bits(scale) << 32) | (block_stride << 16) | (pixel_repeats << 8) | (id << 3) | (int(shrink) << 2) | 1
        self._lanes[id] = (bool(shrink), block_stride)
        self.cmd(F_CONFIG, rs1, stride, "config_ld")

    def config_st(self, stride, act=0, scale=1.0, pool_stride=0, pool_size=0, pool_out_dim=0,
                  porows=0, pocols=0, orows=0, ocols=0, upad=0, lpad=0):
        """act: 0 none, 1 relu. scale: float, or a ScalarWord-compatible pointer Aff to a live f32."""
        if not 0 <= stride < 1 << 32:
            raise ValueError(f"store stride {stride} outside the unsigned register")
        rs1 = ((ocols << 56) | (orows << 48) | (pocols << 40) | (porows << 32) | (pool_out_dim << 24)
               | (lpad << 10) | (upad << 8) | (pool_size << 6) | (pool_stride << 4) | (act << 2) | 2)
        rs2 = ScalarWord(scale, stride) if isinstance(scale, Aff) else (scale_bits(scale) << 32) | stride
        self.cmd(F_CONFIG, rs1, rs2, "config_st")

    def mvin(self, dram, laddr, cols, rows, id=0):
        """dram may be 0 (an Aff without base) for a zero fill.

        A row of 32-bit accumulator words fills the DMA's transfer limit with one block, so a wider load is issued
        block by block, each where the wide form would have placed it."""
        assert 1 <= cols <= DIM * MAX_BLOCK_LEN and 1 <= rows <= DIM, (cols, rows)
        dram, laddr = aff(dram), aff(laddr)
        shrink, pitch = self._lanes.get(id, (False, DIM))
        step = DIM if laddr.const & ACC_BIT and not shrink else cols
        for j, at in enumerate(range(0, cols, step)):
            src = dram if _is_zero(dram) else dram + 4 * at
            self.cmd((F_MVIN, F_MVIN2, F_MVIN3)[id], src,
                     laddr + j * pitch + ((rows << 48) | (min(step, cols - at) << 32)), "mvin")

    def mvout(self, dram, laddr, cols, rows):
        assert 1 <= cols <= DIM and 0 <= rows <= DIM, (cols, rows)
        self.cmd(F_MVOUT, dram, aff(laddr) + ((rows << 48) | (cols << 32)), "mvout")

    def preload(self, b, c, b_cols, b_rows, c_cols, c_rows):
        self.cmd(F_PRELOAD, aff(b) + ((b_rows << 48) | (b_cols << 32)),
                 aff(c) + ((c_rows << 48) | (c_cols << 32)), "preload")

    def compute(self, a, a_cols, a_rows, d=GARBAGE, d_cols=DIM, d_rows=DIM, reuse=False):
        """reuse=False consumes the just-preloaded weights; True keeps the resident ones."""
        self.cmd(F_COMPUTE_ACC if reuse else F_COMPUTE_PRE, aff(a) + ((a_rows << 48) | (a_cols << 32)),
                 aff(d) + ((d_rows << 48) | (d_cols << 32)), "compute")

    # ---- inspection ----------------------------------------------------------------------------
    def walk(self, nodes=None):
        for n in self.body if nodes is None else nodes:
            yield n
            if isinstance(n, Loop):
                yield from self.walk(n.body)

    def illegal_load(self) -> str | None:
        """Why some load of the finished program violates the load controller's byte accounting, else None.

        The controller expects rows * cols * width bytes and asserts that no more come back.  A row of more than
        DMA_BYTES wraps the reader's progress counter and is requested forever.  A zero fill of accumulator rows is
        always answered as 32-bit words, so the lane must not be in its shrinking int8 state."""
        lanes: dict = {}

        def visit(nodes):
            for n in nodes:
                if isinstance(n, Loop):
                    before = dict(lanes)
                    why = visit(n.body)
                    if not why and lanes != before:       # later iterations enter in the state the body leaves
                        why = visit(n.body)
                    if why:
                        return why
                elif isinstance(n, Cmd) and n.funct == F_CONFIG and n.rs1.const & 3 == 1:
                    lanes[n.rs1.const >> 3 & 3] = bool(n.rs1.const >> 2 & 1)
                elif isinstance(n, Cmd) and n.funct in (F_MVIN, F_MVIN2, F_MVIN3):
                    cols, wide = n.rs2.const >> 32 & 0xFFFF, bool(n.rs2.const & ACC_BIT)
                    shrink = lanes.get((F_MVIN, F_MVIN2, F_MVIN3).index(n.funct), False)
                    size = cols * (4 if wide and not shrink else 1)
                    if size > DMA_BYTES:
                        return f"a load row of {size} bytes exceeds the {DMA_BYTES}-byte DMA transfer"
                    if wide and shrink and _is_zero(n.rs1):
                        return "a zero fill of the accumulator through a shrinking load state"
            return None
        return visit(self.body)

    def dynamic_count(self, nodes=None) -> int:
        return sum(n.var.count * self.dynamic_count(n.body) if isinstance(n, Loop) else 1
                   for n in (self.body if nodes is None else nodes))


def tiles(n: int, t: int):
    """Uniform part then tail: [(start, count_of_tiles, size), ...] with at most two entries."""
    out = []
    if n // t:
        out.append((0, n // t, t))
    if n % t:
        out.append((n - n % t, 1, n % t))
    return out
