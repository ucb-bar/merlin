"""Slices at offsets that are read at run time, in mixed programs.

A device task may address but not compute on values loaded from a tensor buffer, so the work is split. A host_scalar
task owns the index operations: one `AddressTable` node loads the index scalars, evaluates the source's arithmetic
and stores the complete byte address of every device command that touches the slice. The device task loops over
those tables with static trip counts and passes each loaded address, unchanged, to its load or store; the address of
a table entry is a base plus induction variables. The elements move through MVIN / MVOUT only.

Index operations emit nothing when they are visited. The first slice that needs them opens the host task, which takes
over their source operations; later slices of the same indices add their tables to that task.

An offset outside the source is undefined behaviour in MLIR and is not checked; clamps written in the program are
computed. A program without an integer contraction has no mixed route, hence no host task, and is declined.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod

from . import isa
from .hostlane import INTS, _Body, _Code, _type
from .kir import Expr, Fence, Loop, Rocc, Task, _Printer

DYNAMIC = -(1 << 63)
DRAM = (*isa.LOAD_FUNCT.values(), isa.MVOUT)
RULE = ("a slice offset read at run time needs an explicit host_scalar task: arithmetic on a value loaded from a tensor "
        "buffer is not allowed in an accepted device task (accepted_region_does_not_compute_on_the_host), and only a "
        "mixed program, one with an integer contraction, has host tasks")
REASON = ("addresses of slices at run-time offsets: their index arithmetic depends on values loaded from a tensor, which "
          "a device task may not compute on")


@dataclass
class Runtime:
    """An integer scalar known at run time; the operations that define it are evaluated in a host task."""
    dtype: str
    shape: tuple = ()


# ---- kernel nodes ---------------------------------------------------------------------------------------------
class AddressTable:
    """Host: evaluates index operations and stores the addresses of `entries`."""

    def __init__(self, position):
        self.position = position        # source operations before this one can be evaluated here
        self.ops, self.captured = [], {}
        self.entries = []               # (loops ((iv, count), ..), table slot, static address, ((offset, bytes), ..))
        self.refs, self.instructions = [], 1

    def add(self, k, ops, captured, entries, refs):
        self.ops = list(dict.fromkeys([*self.ops, *ops]))
        self.captured.update(captured)
        self.entries += entries
        self.refs = list(dict.fromkeys([*self.refs, *refs]))
        self.check(k)

    def check(self, k):
        """Print once for the typed declines and the size."""
        class Names(dict):
            __missing__ = lambda self, key: "%base"
        trial = _Printer(k, 0)
        trial.bases = Names()
        self.print_llvm(trial, {})

    def print_llvm(self, p, ivs):
        code, start = _Code(p), len(p.out)
        const = lambda v: (p.const(v), "i64")
        body = _Body(code, {}, {}, self.captured, {})
        for op in self.ops:
            if _name(op) == "arith.index_castui":    # not registered in this xDSL
                a, t = body.value(op.operands[0]), _type(op.results[0].type)
                body.env[op.results[0]] = code.cast("trunc" if INTS[t] < INTS[a[1]] else "zext", a, t)
            else:
                body.env[op.results[0]] = body.step(op)
        totals, groups = {}, {}
        for loops, slot, address, offsets in self.entries:
            if offsets not in totals:
                total = None
                for v, scale in offsets:
                    x = code.i("mul", (body.value(v)[0], "i64"), const(scale))
                    total = x if total is None else code.i("add", total, x)
                totals[offsets] = total
            groups.setdefault(loops, []).append((slot, address, totals[offsets]))

        def nest(loops, env, rows):
            if not loops:
                for slot, address, total in rows:
                    code.store(code.i("add", (p.expr(address, env), "i64"), total), (p.expr(slot, env), "i64"))
                return []
            (iv, count), *rest = loops
            return code.loop(const(0), const(count), const(1), [], lambda i, _: nest(rest, {**env, iv: i[0]}, rows))
        for loops, rows in groups.items():
            nest(loops, {}, rows)
        p.out[start:start] = code.literal_lines()
        self.instructions = max(code.size, 1)


class _Command:
    """One device command whose DRAM address is an entry of a table."""

    def __init__(self, funct, slot, rs2):
        self.funct, self.slot, self.rs2 = funct, slot, rs2

    def print_llvm(self, p, ivs):
        slot, ptr, address = p.expr(self.slot, ivs), p.v(), p.v()
        p.line(f'{ptr} = "llvm.inttoptr"({slot}){p.tag} : (i64) -> !llvm.ptr')
        p.line(f'{address} = "llvm.load"({ptr}) <{{alignment = 8 : i64, ordering = 0 : i64}}>{p.tag} : (!llvm.ptr) -> i64')
        p.asm(f".insn r 0x7b, 0x3, {self.funct}, x0, $0, $1", [address, p.expr(self.rs2, ivs)])


class TableCommands:
    """Device: commands and loops of which some take their address from a table. The tree is made of tuples and
    `Expr`s, so storage planning can move the buffers in it; `refs` names the data behind the loaded addresses."""

    def __init__(self, tree, refs):
        self.tree, self.refs = tuple(tree), list(dict.fromkeys(refs))

        def count(tree):
            return sum(count(x[3]) if x[0] == "loop" else 1 for x in tree)
        self.instructions = count(self.tree)

    def print_llvm(self, p, ivs):
        def node(x):
            kind, *rest = x
            if kind == "loop":
                iv, count, body = rest
                return Loop(iv, count, [node(y) for y in body])
            return Fence() if kind == "fence" else _Command(*rest) if kind == "table" else Rocc(*rest)
        p.block([node(x) for x in self.tree], ivs)


# ---- index operations -----------------------------------------------------------------------------------------
def _name(op):
    return op.op_name.data if op.name == "builtin.unregistered" else op.name


def _signed(v, bits):
    return int(v) & 1 if bits == 1 else (int(v) + (1 << (bits - 1))) % (1 << bits) - (1 << (bits - 1))


def _fold(op, args, given, bits):
    """The value of an operation on constants, or None."""
    n, wide = _name(op), [v % (1 << given) for v in args]
    if n == "arith.cmpi":
        a, b = wide if op.predicate.value.data > 5 else args
        return int([a == b, a != b, a < b, a <= b, a > b, a >= b, a < b, a <= b, a > b, a >= b][op.predicate.value.data])
    if n == "arith.select":
        return args[1] if args[0] else args[2]
    f = {"arith.addi": lambda a, b: a + b, "arith.subi": lambda a, b: a - b, "arith.muli": lambda a, b: a * b,
         "arith.maxsi": max, "arith.minsi": min}.get(n)
    if f is None and n in ("arith.maxui", "arith.minui"):
        f, args = max if n == "arith.maxui" else min, wide
    if f is None and n in ("arith.index_castui", "arith.extui"):
        f, args = int, wide
    if f is None and n in ("arith.index_cast", "arith.extsi", "arith.trunci"):
        f = int
    return None if f is None else _signed(f(*args), bits)


def scalar(low, op):
    """The value of integer arithmetic on scalars, or None when `op` is not that. Nothing is emitted."""
    from .lower_linalg import Access, Splat
    if not _name(op).startswith("arith.") or len(op.results) != 1 or not op.operands or op.regions \
            or any(str(v.type) not in INTS for v in (*op.operands, *op.results)):
        return None
    args, dt = [low.env.get(v) for v in op.operands], str(op.results[0].type)
    if all(isinstance(x, Splat) for x in args):
        bits = [INTS[str(v.type)] for v in op.operands]
        v = _fold(op, [_signed(x.value, b) for x, b in zip(args, bits)], bits[0], INTS[dt])
        return None if v is None else Splat(v, (), dt)
    if not all(isinstance(x, (Splat, Runtime)) or isinstance(x, Access) and not x.shape for x in args):
        return None
    _state(low).seen.append(op)
    return Runtime(dt)


def extract(low, op):
    """tensor.extract at indices that are not all constant: a lookup in an integer tensor."""
    from .lower_linalg import Splat
    if str(op.results[0].type) not in INTS or not all(isinstance(low.env.get(v), (Splat, Runtime)) for v in op.operands[1:]):
        low.fail(op, "an element at a runtime index that is not itself an index")
    _state(low).seen.append(op)
    return Runtime(str(op.results[0].type))


def _definition(low, op, values):
    """The operations that compute `values`, constants aside, in source order."""
    from .lower_linalg import Splat
    found, todo = set(), list(values)
    while todo:
        v = todo.pop()
        d = v.owner
        if isinstance(low.env.get(v), Splat) and getattr(d, "name", "") == "arith.constant" or d in found:
            continue
        if d not in _state(low).where or str(v.type) not in INTS or not _name(d).startswith("arith.") and d.name != "tensor.extract":
            low.fail(op, "a slice offset that is not index arithmetic")
        found.add(d)
        todo += d.operands[1:] if d.name == "tensor.extract" else d.operands
    return sorted(found, key=_state(low).where.get)


# ---- tasks ----------------------------------------------------------------------------------------------------
class _State:
    def __init__(self, low):
        self.where = {o: i for i, o in enumerate(low.block.ops)}
        self.node, self.seen = None, []     # the newest table node; index operations visited since
        self.owned = set()                  # positions of the operations that belong to table nodes


def _state(low):
    if not hasattr(low, "_dynslice"):
        low._dynslice = _State(low)
    return low._dynslice


def _host(low, op, values):
    """The table node that can evaluate `values`, with their operations; afterwards a mesh task is open."""
    from .mixed import Mixed
    if not isinstance(low, Mixed):
        low.fail(op, RULE)
    s, need = _state(low), _definition(low, op, values)
    if s.node is None or s.where[need[-1]] > s.node.position:
        s.node = _open(low, op, {*need, *(d for o in s.seen for d in _definition(low, o, o.results))})
        s.seen = []
    captured = {}
    for d in need:
        if d.name == "tensor.extract":
            x = low.env[d.operands[0]]
            if hasattr(x, "tensor") and x.tensor.dtype == "index":
                x = replace(x, tensor=replace(x.tensor, dtype="i64"))
            if not hasattr(x, "tensor") and not hasattr(x, "value"):
                low.fail(op, "an index tensor without storage")
            captured[d.operands[0]] = x
    return s.node, need, captured


def _open(low, op, index):
    """Give the index operations to a host task that ends here and continue in a mesh task after it."""
    k, s, tasks = low.k, _state(low), low.tasks
    # Mixed.place has opened a mesh task for the slice: while it only holds its configuration it is no task yet
    at = next(i for i in reversed(range(len(k.body))) if isinstance(k.body[i], Task))
    fresh = k.body[at + 1:]
    if tasks[-1]["lane"] == "mesh" and all(isinstance(x, Fence) or isinstance(x, Rocc) and x.funct in (isa.CONFIG, isa.FLUSH)
                                           for x in fresh):
        low.ready = low.ready and not any(isinstance(x, Rocc) and x.funct == isa.FLUSH for x in fresh)
        del k.body[at:]
        low.pending = tasks.pop()["ops"] + low.pending
    order, held = list(low.block.ops), set(low.pending)
    placed = {i for t in tasks for i in t["ops"]}
    own = {s.where[o] for o in index} - s.owned
    todo, live = list(own), low._live()
    while todo:    # a producer may not belong to a later task, a consumer not to an earlier one
        o = order[todo.pop()]
        near = {s.where[v.owner] for v in o.operands if v.owner in s.where} & held
        near |= {s.where[u.operation] for r in o.results for u in r.uses if u.operation in s.where
                 and u.operation not in live} & (placed | held)
        todo += near - own
        own |= near
    while True:    # an operation that an earlier task uses stays there
        kept = {i for i in own if all(s.where.get(u.operation) not in placed - own
                                      for r in order[i].results for u in r.uses)}
        if kept == own:
            break
        own = kept
    if not own:
        low.fail(op, "index operations that an earlier task already uses")
    rest = [i for i in low.pending if i not in own]
    low.pending = []
    low.open("host_scalar", REASON)
    host = tasks[-1]
    if REASON not in host["reason"]:
        host["reason"] += "; " + REASON
    for t in tasks:
        t["ops"] = [i for i in t["ops"] if i not in own]
    host["ops"] = sorted({*host["ops"], *own})
    s.owned |= own
    node = AddressTable(s.where[op])
    k.body.append(node)
    low.pending = rest
    low.open("mesh")
    return node


# ---- device commands ------------------------------------------------------------------------------------------
def _tabulate(low, start, mark, node, need, captured, offsets):
    """Replace the addresses with the term `mark` in the commands from body[start] on by entries of a table."""
    k = low.k
    assert k._cur is k.body, "slices are emitted outside every loop"
    nodes = k.body[start:]
    del k.body[start:]
    entries, size = [], 0

    def visit(x, loops):
        """(tuple form, whether it holds a table command, buffers)."""
        nonlocal size
        if isinstance(x, Loop):
            parts = [visit(y, {**loops, x.iv: x.count}) for y in x.body]
            return ("loop", x.iv, x.count, tuple(p[0] for p in parts)), any(p[1] for p in parts), [r for p in parts for r in p[2]]
        if isinstance(x, Fence):
            return ("fence",), False, []
        assert type(x) is Rocc and mark not in x.rs2.terms, x
        refs = [(x.rs1.base, "w" if x.funct == isa.MVOUT else "r")] if x.funct in DRAM else []
        if mark not in x.rs1.terms:
            return ("rocc", x.funct, x.rs1, x.rs2), False, refs
        assert x.funct in DRAM and x.rs1.terms[mark] == 1, x
        # one entry per value of the loops that move the address
        address = Expr(x.rs1.const, {i: c for i, c in x.rs1.terms.items() if i != mark}, x.rs1.base)
        used = tuple((i, n) for i, n in loops.items() if i in address.terms)
        slot, unit = Expr(8 * size), 8
        for i, n in reversed(used):
            slot = slot + Expr(0, {i: unit})
            unit *= n
        size += unit // 8
        entries.append((used, slot, address))
        return ("table", x.funct, slot, x.rs2), True, refs
    forms = [visit(x, {}) for x in nodes]
    table = k.temp(8 * size, "addresses")

    def based(x):
        if x[0] == "loop":
            return (*x[:3], tuple(based(y) for y in x[3]))
        return (x[0], x[1], table + x[2], x[3]) if x[0] == "table" else x
    group, refs = [], []
    for x, (form, held, touched) in zip([*nodes, None], [*forms, (None, False, [])]):
        if held:
            group.append(based(form))
            refs += touched
            continue
        if group:
            k.body.append(TableCommands(group, [(table.base, "r"), *refs]))
            group, refs = [], []
        if x is not None:
            k.body.append(x)
    node.add(k, need, captured, [(used, table + slot, address, offsets) for used, slot, address in entries],
             [*((x.tensor.base.base, "r") for x in captured.values() if hasattr(x, "tensor")),
              *((a.base, "address") for _, _, a in entries), (table.base, "w")])


def _mark(low):
    """A term that stands for the runtime byte offset until the addresses are tabulated."""
    iv = low.ctx.k._niv
    low.ctx.k._niv += 1
    return iv


# ---- slices ---------------------------------------------------------------------------------------------------
def _slice(low, op, first):
    """(static offsets with 0 at runtime ones, {dimension: offset value}, sizes, strides); offset operands start at
    operand `first`."""
    from .lower_linalg import Splat
    off, size, stride = low._static(op)
    if DYNAMIC in size or DYNAMIC in stride:
        low.fail(op, "runtime slice sizes or strides")
    given = iter(op.operands[first:])
    fixed, moving = list(off), {}
    for i, o in enumerate(off):
        if o == DYNAMIC:
            v = next(given)
            x = low.env.get(v)
            fixed[i] = _signed(x.value, 64) if isinstance(x, Splat) else 0
            if not isinstance(x, Splat):
                moving[i] = v
    return tuple(fixed), moving if prod(size) else {}, size, stride


def extract_slice(low, op):
    """tensor.extract_slice, copied by the device to a fixed address when an offset is read at run time."""
    from .lower_linalg import Deferred, Splat
    off, moving, size, stride = _slice(low, op, 1)
    shape = tuple(op.results[0].type.get_shape())
    v = low.env[op.operands[0]]
    if isinstance(v, Splat):
        return replace(v, shape=shape)
    at = _host(low, op, list(moving.values())) if moving else None
    a = low.access(v)
    # at runtime offset 0 the slice is checked to fit: a size that never fits has no valid offset
    r = low.through(a, [(o, {i: s}) for i, (o, s) in enumerate(zip(off, stride))], size)
    if shape != size:
        r = low._drop(r, shape)
    if at is None:
        return r
    offsets = tuple((x, a.strides[d] * a.tensor.esize) for d, x in moving.items())

    def emit(out):
        mark, start = _mark(low), len(low.k.body)
        low.store(replace(r, tensor=replace(r.tensor, base=r.tensor.base + Expr(0, {mark: 1}))), out)
        _tabulate(low, start, mark, *at, offsets)
    return Deferred(r.shape, r.dtype, emit)


def insert_slice(low, op):
    """tensor.insert_slice: a copy of the destination in the result's own storage, then the source over it."""
    from . import movement
    from .lower_linalg import Access, Deferred, Splat, Undefined, _ttype, dense_strides
    off, moving, size, stride = _slice(low, op, 2)
    src, dst = low.env[op.operands[0]], low.env[op.operands[1]]
    shape, dt = _ttype(op.results[0].type)
    if prod(size) and any(o < 0 or o + (n - 1) * s >= d for o, n, s, d in zip(off, size, stride, shape)):
        low.fail(op, "a slice that does not fit its destination")
    at = _host(low, op, list(moving.values())) if moving else None
    ds = dense_strides(shape)
    steps, base = tuple(a * b for a, b in zip(stride, ds)), sum(o * s for o, s in zip(off, ds))

    def emit(out):
        if not isinstance(dst, Undefined) and size != shape:
            low.store(dst, out)
            low.ctx.k.fence()    # the slice overwrites elements just stored
            low.ctx.p._dirty = False
        if not prod(size):
            return
        to = out
        if at:
            mark, start = _mark(low), len(low.k.body)
            to = replace(out, base=out.base + Expr(0, {mark: 1}))
        if isinstance(src, Splat):
            movement.fill(low.ctx, to, low.storage(src), base, steps, size)
        else:
            a = low.access(src)
            strides = a.strides if len(a.shape) == len(size) else low._drop(
                Access(a.tensor, 0, a.strides, a.shape), size).strides
            movement.move(low.ctx, to, base, steps, a.tensor, a.offset, strides, size)
        if at:
            _tabulate(low, start, mark, *at, tuple((x, ds[d] * out.esize) for d, x in moving.items()))
    return Deferred(shape, dt, emit)
