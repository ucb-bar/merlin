"""Device-loop IR -> LLVM-dialect MLIR text (raw RoCC `.insn` on stock LLVM)."""
from __future__ import annotations

import re

from .devir import Aff, Cmd, Fence, HostCode, Kernel, Loop, Mark, ScalarWord

UNROLL_LIMIT = 256  # commands in a completely unrolled loop nest
COMPACT_SITES = 320  # a region this small keeps every nest of up to UNROLL_LIMIT commands written out
HOST_TARGET = 0.4    # otherwise loops are written out only until host integer operations per output reach this
SITE_CAP = 900       # or this many command sites; past it only while the ratio exceeds HOST_LIMIT, up to SITE_MAX
HOST_LIMIT = 0.8
SITE_MAX = 2400


_ASM = re.compile(r'llvm\.inline_asm has_side_effects ("[^"]*"), ("[^"]*")(.*?) : (\(.*)')


_INT_OP = re.compile(r"= \"?llvm\.(add|sub|mul|icmp|shl|or|zext|trunc|lshr|and|udiv|urem)\b")


def _bytes_literal(data: bytes) -> str:
    return '"' + "".join(f"\\{b:02X}" for b in data) + '"'


class _Emitter:
    def __init__(self, kernel: Kernel, unroll_limit: int, written=None):
        self.k, self.limit = kernel, unroll_limit
        self.written = written            # ids of the loops to write out; None: by unroll_limit
        self.owner: list = []             # enclosing emitted loops
        self.loop_ops: dict = {}          # id(loop) -> executed host operations directly inside it
        self.sites = 0                    # command sites emitted
        self.lines: list[str] = []
        self.entry: list[str] = []       # constants and buffer bases, hoisted out of every loop
        self.n = 0
        self.scopes: list[dict] = [{}]   # value numbering, one dict per dominating region
        self.nblock = 0
        self.task: int | None = None      # owning whole-program task of the operations being emitted
        self.env: dict[int, object] = {}  # Var.id -> int (unrolled) | ssa name
        self.mult = 1                     # executions of the block being emitted
        self.host_int_ops = 0             # executed host integer operations (addresses and loop control)

    def new(self) -> str:
        self.n += 1
        return f"%v{self.n}"

    def op(self, text: str):
        if _INT_OP.search(text):
            self.charge()
        if self.task is not None and text.startswith("llvm.inline_asm "):
            # The two readers place a custom-syntax attribute dictionary differently; use the generic form.
            m = _ASM.fullmatch(text)
            text = (f'"llvm.inline_asm"({m[3].strip()}) <{{asm_string = {m[1]}, constraints = {m[2]}, has_side_effects}}> '
                    f'{{merlin.global_task = {self.task} : i64}} : {m[4]}')
        elif self.task is not None:
            tag = f"{{merlin.global_task = {self.task} : i64}}"
            head, sep, sig = text.rpartition(" : ")
            branch = "llvm.br " in text or "llvm.cond_br " in text
            text = f"{text} {tag}" if branch else f"{head.rstrip()} {tag}{sep}{sig}"
        self.lines.append("    " + text)

    def charge(self):
        self.host_int_ops += self.mult
        if self.owner:
            self.loop_ops[self.owner[-1]] = self.loop_ops.get(self.owner[-1], 0) + self.mult

    def value(self, key, make) -> str:
        for s in reversed(self.scopes):
            if key in s:
                return s[key]
        name = self.new()
        self.op(make(name))
        self.scopes[-1][key] = name
        return name

    def hoisted(self, key, make) -> str:
        if key not in self.scopes[0]:
            name = self.new()
            text = make(name)
            if self.task is not None:   # entry-block operations execute first, inside task 0
                head, sep, sig = text.rpartition(" : ")
                text = f"{head} {{merlin.global_task = 0 : i64}}{sep}{sig}"
            self.entry.append("    " + text)
            self.scopes[0][key] = name
        return self.scopes[0][key]

    def const(self, c: int) -> str:
        c &= (1 << 64) - 1
        s = c - (1 << 64) if c >> 63 else c
        return self.hoisted(("c", s), lambda r: f'{r} = "llvm.mlir.constant"() <{{value = {s} : i64}}> : () -> i64')

    def base(self, b) -> str:
        if b.kind == "arg":
            ptr = f"%arg{[a.name for a in self.k.args].index(b.name)}"
        else:
            ptr = self.hoisted(("g", b.name), lambda r: f"{r} = llvm.mlir.addressof @{b.name} : !llvm.ptr")
        return self.hoisted(("p", b.kind, b.name), lambda r: f"{r} = llvm.ptrtoint {ptr} : !llvm.ptr to i64")

    def add(self, a: str, b: str) -> str:
        return self.value(("+", a, b), lambda r: f"{r} = llvm.add {a}, {b} : i64")

    def field(self, b, offset: int) -> str:
        """Address of a constant byte offset in a buffer, as pointer arithmetic: the object it points into stays
        visible to a reader of the module (one host add, like the integer form)."""
        self.base(b)
        ptr = f"%arg{[x.name for x in self.k.args].index(b.name)}" if b.kind == "arg" else self.scopes[0][("g", b.name)]
        def make(r):
            self.charge()
            return f"{r} = llvm.getelementptr {ptr}[{offset}] : (!llvm.ptr) -> !llvm.ptr, i8"
        if getattr(self.k, "hoist_fields", False) and b.kind != "arg" and len(self.scopes) > 1:
            # Module storage at a fixed offset is the same address in every iteration: compute it once, at entry.
            if ("gep", ptr, offset) not in self.scopes[0]:
                self.host_int_ops += 1
            p = self.hoisted(("gep", ptr, offset),
                             lambda r: f"{r} = llvm.getelementptr {ptr}[{offset}] : (!llvm.ptr) -> !llvm.ptr, i8")
            return self.hoisted(("p2i", p), lambda r: f"{r} = llvm.ptrtoint {p} : !llvm.ptr to i64")
        p = self.value(("gep", ptr, offset), make)
        return self.value(("p2i", p), lambda r: f"{r} = llvm.ptrtoint {p} : !llvm.ptr to i64")

    def aff(self, a: Aff) -> str:
        const, live = a.const, []
        for v, c in a.terms:
            x = self.env[v.id]
            if isinstance(x, int):
                const += x * c
            else:
                live.append((x, c))
        if a.base is not None and not live and 0 < const < 1 << 31:
            return self.field(a.base, const)
        acc = self.base(a.base) if a.base is not None else None
        for x, c in live:
            if c != 1:
                k = self.const(c)
                x = self.value(("*", x, c), lambda r, x=x: f"{r} = llvm.mul {x}, {k} : i64")
            acc = x if acc is None else self.add(acc, x)
        if acc is None:
            return self.const(const)
        return self.add(acc, self.const(const)) if const else acc

    def operand(self, x) -> str:
        if isinstance(x, ScalarWord):
            a = self.aff(x.ptr)
            p = self.value(("ip", a), lambda r: f"{r} = llvm.inttoptr {a} : i64 to !llvm.ptr")
            w = self.value(("ld", p), lambda r: f"{r} = llvm.load {p} : !llvm.ptr -> i32")
            z = self.value(("zx", w), lambda r: f"{r} = llvm.zext {w} : i32 to i64")
            c32 = self.const(32)
            s = self.value(("sh", z), lambda r: f"{r} = llvm.shl {z}, {c32} : i64")
            low = self.const(x.low)
            return self.value(("or", s, low), lambda r: f"{r} = llvm.or {s}, {low} : i64")
        return self.aff(x)

    def nodes(self, nodes):
        for n in nodes:
            if isinstance(n, Cmd):
                a, b = self.operand(n.rs1), self.operand(n.rs2)
                self.sites += 1
                self.op(f'llvm.inline_asm has_side_effects ".insn r 0x7b, 0x3, {n.funct}, x0, $0, $1", '
                        f'"r,r,~{{memory}}" {a}, {b} : (i64, i64) -> ()')
            elif isinstance(n, Mark):
                self.task = n.task
            elif isinstance(n, HostCode):
                n.emit(self)
            elif isinstance(n, Fence):
                self.op('llvm.inline_asm has_side_effects "fence", "~{memory}"  : () -> ()')
            elif id(n) in self.written if self.written is not None else self.k.dynamic_count([n]) <= self.limit:
                for i in range(n.var.count):
                    self.env[n.var.id] = i
                    self.nodes(n.body)
            else:
                self.loop(n)

    def loop(self, n: Loop):
        self.nblock += 1
        head, done = f"^bb{self.nblock}", f"^bb{self.nblock}_done"
        zero, one, end = self.const(0), self.const(1), self.const(n.var.count)
        self.op(f"llvm.br {head}({zero} : i64)")
        iv, nxt, go = self.new(), self.new(), self.new()
        self.lines.append(f"  {head}({iv}: i64):")
        self.scopes.append({})
        self.env[n.var.id] = iv
        self.mult *= n.var.count
        self.owner.append(id(n))
        self.nodes(n.body)
        self.op(f"{nxt} = llvm.add {iv}, {one} : i64")
        self.op(f'{go} = llvm.icmp "ult" {nxt}, {end} : i64')
        self.op(f"llvm.cond_br {go}, {head}({nxt} : i64), {done}")
        self.mult //= n.var.count
        self.owner.pop()
        self.scopes.pop()
        self.lines.append(f"  {done}:")


def _nests(nodes, counts, out) -> set:
    """Every loop of the maximal nests of at most UNROLL_LIMIT dynamic commands."""
    def measure(nodes):
        total = 0
        for n in nodes:
            if isinstance(n, Loop):
                counts[id(n)] = c = n.var.count * measure(n.body)
                total += c
            else:
                total += 1
        return total

    def visit(nodes, flat):
        for n in nodes:
            if isinstance(n, Loop):
                inside = flat or counts[id(n)] <= UNROLL_LIMIT
                if inside:
                    out.add(id(n))
                visit(n.body, inside)
    measure(nodes)
    visit(nodes, False)
    return out


def _sites(nodes, written) -> int:
    return sum(_sites(n.body, written) * (n.var.count if id(n) in written else 1) if isinstance(n, Loop)
               else isinstance(n, Cmd) for n in nodes)


def _leaves(nodes, written, out) -> bool:
    """(loop, sites added by writing it out) for loops with no emitted loop inside. True if any loop is emitted."""
    found = False
    for n in nodes:
        if isinstance(n, Loop):
            inner = _leaves(n.body, written, out)
            if not inner and id(n) not in written:
                out.append((n, (n.var.count - 1) * _sites(n.body, written)))
            found |= inner or id(n) not in written
    return found


def plan_region(kernel: Kernel, region: list, outputs: int):
    """(ids of the loops to write out, command sites, host integer operations). Small regions keep every nest of up
    to UNROLL_LIMIT commands flat. A larger region starts as loops; the innermost loop with the most executed host
    operations per added command site is then written out, repeatedly, until the host budget holds or the region
    reaches its site cap."""
    def host(written):
        e = _Emitter(kernel, 0, written)
        e.nodes(region)
        return e

    near = _nests(region, {}, set())
    small = _sites(region, near) <= COMPACT_SITES
    chosen = set(near) if small else set()
    size = _sites(region, chosen)
    while True:
        e = host(chosen)
        excess = e.host_int_ops - HOST_TARGET * outputs
        if excess <= 0:
            break
        cap, found = SITE_MAX if e.host_int_ops > HOST_LIMIT * outputs else SITE_CAP, []
        _leaves(region, chosen, found)
        found = [(e.loop_ops.get(id(n), 0) / max(add, 1), add, n) for n, add in found if size + add <= cap]
        found.sort(key=lambda t: -t[0])
        if not found:
            break
        best, gain = found[0][0], 0
        for score, add, n in found:     # everything nearly as good in one round, but no more than needed
            if score < best / 4 or gain > excess or size + add > cap:
                break
            chosen.add(id(n))
            size, gain = size + add, gain + score * max(add, 1)
    if excess <= 0 and not small:       # give back what later choices made unnecessary
        loops = [n for n in kernel.walk(region) if isinstance(n, Loop) and id(n) in chosen]
        saving = {id(n): size - _sites(region, chosen - {id(n)}) for n in loops}
        for n in sorted(loops, key=lambda n: -saving[id(n)])[:24]:
            fewer = host(chosen - {id(n)})
            if fewer.host_int_ops <= HOST_TARGET * outputs:
                chosen, e = chosen - {id(n)}, fewer
    elif excess > 0 and not small and _sites(region, near) <= SITE_MAX:
        flat = host(near)
        if flat.host_int_ops < e.host_int_ops:
            chosen, e = near, flat
    return chosen, _sites(region, chosen), e.host_int_ops


def _plan(kernel: Kernel) -> set:
    """Loops to write out in the whole kernel, each region against its own outputs."""
    written, at = set(), 0
    for start, end, outputs in kernel.regions:
        _nests(kernel.body[at:start], {}, written)
        written |= plan_region(kernel, kernel.body[start:end], outputs)[0]
        at = end
    return _nests(kernel.body[at:], {}, written)


def emit_body(kernel: Kernel, unroll_limit=None) -> _Emitter:
    """The emitted function body with its statistics. An explicit unroll_limit replaces the plan."""
    if unroll_limit is None and kernel.regions:
        e = _Emitter(kernel, UNROLL_LIMIT, _plan(kernel))
    else:
        e = _Emitter(kernel, UNROLL_LIMIT if unroll_limit is None else unroll_limit)
    e.nodes(kernel.body)
    return e


def emit_llvm(kernel: Kernel, symbol="kernel_entry", unroll_limit=None) -> str:
    e = emit_body(kernel, unroll_limit)
    out = ["builtin.module {"]
    for b in kernel.temps:
        out.append(f"  llvm.mlir.global internal @{b.name}() {{addr_space = 0 : i32, alignment = 64 : i64}} : "
                   f"!llvm.array<{b.nbytes} x i8> {{\n    %z = llvm.mlir.zero : !llvm.array<{b.nbytes} x i8>\n"
                   f"    llvm.return %z : !llvm.array<{b.nbytes} x i8>\n  }}")
    for b, data in kernel.consts.values():
        out.append(f"  llvm.mlir.global internal constant @{b.name}({_bytes_literal(data)}) "
                   f"{{addr_space = 0 : i32, alignment = 64 : i64}} : !llvm.array<{b.nbytes} x i8>")
    args = ", ".join(f"%arg{i}: !llvm.ptr" for i in range(len(kernel.args)))
    # Host loops must stay loops: nothing guarantees the memset/memcpy that idiom recognition would call.
    host = " attributes {nobuiltins = []}" if any(isinstance(n, HostCode) for n in kernel.body) else ""
    out.append(f"  llvm.func @{symbol}({args}){host} {{")
    out += e.entry + e.lines
    out += ["    llvm.return", "  }",
            "  llvm.func @kernel_complete() {",
            '    llvm.inline_asm has_side_effects "fence", "~{memory}"  : () -> ()',
            "    llvm.return", "  }", "}", ""]
    return "\n".join(out)
