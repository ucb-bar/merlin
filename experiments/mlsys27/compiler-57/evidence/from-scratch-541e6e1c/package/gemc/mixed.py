"""Whole programs whose float islands run in explicit host tasks.

The accelerator computes on int8 storage; arithmetic on f32 values is not one of its operations. A program that
contains admitted integer contractions together with such arithmetic becomes a linear sequence of tasks. Source
operations are lowered eagerly in source order: whatever has an exact device lowering stays on the mesh, only the
remaining arithmetic on f32 or 64-bit integer storage, neither of which the device has, goes to a host task, and
consecutive operations of one lane share a task. A program without device work is not accepted this way: its decline
stands.
"""
from __future__ import annotations

from . import arena, cmdbuf, named
from .errors import Decline, Refusal
from .kir import Task
from .lower_linalg import Access, Deferred, Lowering, Splat, Undefined, _maps

FLOAT = ("f16", "bf16", "f32", "f64")
QUANT = "quant_ext."


def _name(op):
    return op.op_name.data if op.name == "builtin.unregistered" else op.name


def _wide(op):
    """An integer body wider than any storage: the exact rational readout of an accumulator."""
    return op.name == "linalg.generic" and any(
        str(r.type).startswith("i") and str(r.type)[1:].isdigit() and int(str(r.type)[1:]) > 64
        for o in op.regions[0].block.ops for r in o.results)


def contracts(func):
    """Whether the function has an integer contraction: products of integer storage summed over a reduction loop."""
    def one(o):
        if not o.operands or not str(getattr(o.operands[0].type, "element_type", "")).startswith("i"):
            return False
        if o.name == "linalg.generic":
            return "reduction" in str(o.iterator_types) and any(x.name == "arith.muli" for x in o.regions[0].block.ops)
        return o.name.startswith("linalg.") and any(k in o.name for k in ("matmul", "matvec", "vecmat", "conv", "mmt4d", ".dot"))
    return any(one(o) for o in func.body.block.ops)


def prefers(func):
    """Whether the program states its own quantization boundary around integer contractions.

    software-spec conversion_order places quantize, the exact rational multiply and the rounding of the readout at
    `site: host`. Beside a contraction they are host work: exact mesh routes exist, but cost thousands of commands.
    """
    return contracts(func) and any(_name(o).startswith(QUANT) or _wide(o) for o in func.body.block.ops)


class Mixed(Lowering):
    def lower(self, raw):
        """Returns (kernel, command buffer)."""
        self.ctx, args, results = self.make_ctx()
        self.k = self.ctx.k
        self.tasks, self.pending, self.ready = [], [], False
        self.uses = {}
        names = {a: t.name for a, t in zip(self.block.args, args)}
        for a, t in zip(self.block.args, args):
            self.env[a] = self.whole(t)
        if len(set(self.ret.operands)) != len(self.ret.operands) or any(v in names for v in self.ret.operands):
            raise Decline("no mixed-program lowering for a repeated or forwarded result")
        slot = dict(zip(self.ret.operands, results))
        live = self._live()
        ops = [o for o in self.block.ops if o is not self.ret]
        for i, op in enumerate(ops):
            if op in live:
                self.place(op, slot)
            (self.tasks[-1]["ops"] if self.tasks else self.pending).append(i)
        if not any(t["lane"] == "mesh" for t in self.tasks) or not self.contractions:
            raise Decline("no device contraction in this program")
        self.k.fence()
        self.k.unroll()
        arena.plan(self.k)
        self.account(ops, names, {v: t.name for v, t in slot.items()})
        return self.k, cmdbuf.whole_program_buffer(raw, self.func, self.args, self.results, self.k, self.tasks)

    # ---- tasks ----------------------------------------------------------------------------------------------
    def open(self, lane, reason=None):
        """Continue the current task of this lane, or complete it and start the next one."""
        if self.tasks and self.tasks[-1]["lane"] == lane:
            return
        if self.tasks:
            self.k.fence()  # device stores become visible to the host, host stores to the device
        self.ctx.p._dirty = False
        self.k.body.append(Task(len(self.tasks), lane))
        self.tasks.append(dict(lane=lane, reason=reason, ops=self.pending))
        self.pending = []
        if lane == "mesh" and not self.ready:
            self.k.prologue()
            self.ready = True
        elif lane == "mesh":
            self.k.fence()

    def place(self, op, slot):
        if (_name(op).startswith(QUANT) or _wide(op)) and self.boundary(op, slot):
            return
        body, p = self.k.body, self.ctx.p
        n, dirty, tasks, pending, ready = len(body), p._dirty, len(self.tasks), self.pending, self.ready
        env, contractions = dict(self.env), self.contractions

        def undo():
            del body[n:], self.tasks[tasks:]
            p._dirty, self.pending, self.ready, self.contractions = dirty, pending, ready, contractions
        try:
            self.open("mesh")
            start = len(body)
            self.visit(op)
            for r in op.results:
                self.settle(r, slot)
            if len(body) == start:  # a constant or a view: no work, no task
                undo()
            return
        except Refusal:
            raise
        except Decline as why:
            undo()
            self.env = env
            self.host(op, slot, str(why))

    def settle(self, r, slot):
        """Compute a deferred value now, into the caller's buffer when it is a result."""
        v = self.env.get(r)
        if v is None:
            return
        out = slot.get(r)
        if isinstance(v, Deferred) and v.done is None:
            t = out or self.ctx.temp(v.shape, v.dtype)
            v.emit(t)
            v.done = t
        elif out is not None:
            self.store(v, out)
            self.env[r] = self.whole(out)
        if isinstance(self.env[r], Deferred):
            self.env[r] = self.whole(self.env[r].done)

    def boundary(self, op, slot):
        """Quantize, dequantize or an exact readout as a host nest; False leaves it to the general route."""
        from . import hostlane
        r, = op.results
        shape, dt = tuple(r.type.get_shape()), str(r.type.element_type)
        out = slot.get(r) or self.ctx.temp(shape, dt)
        if _name(op).startswith(QUANT):
            src = self.env[op.operands[0]]
            scale, zp, a = self._qparams(op)
            if not isinstance(src, Access):
                return False
            if "dequantize" in _name(op):
                work, args = hostlane.emit_dequantize, (src, scale, zp)
            else:
                work, args = hostlane.emit_quantize, (src, scale, zp, *(a[k].value.data for k in ("quant_min", "quant_max")))
        else:
            maps, n = _maps(op), len(op.operands) - 1
            values = [self.env[v] for v in op.operands[:n]]
            live = [i for i, v in enumerate(values) if isinstance(v, Access) and v.tensor.name not in self.literals]
            ident = [(0, {d: 1}) for d in range(len(shape))]
            if dt != "f32" or len(live) != 1 or maps[live[0]] != ident or maps[-1] != ident:
                return False
            columns = {j: self.literals[v.tensor.name].tolist() for j, v in enumerate(values)
                       if j != live[0] and isinstance(v, Access) and maps[j] == ident[-1:]}
            lits = {j: v.value for j, v in enumerate(values) if isinstance(v, Splat)}
            if len(columns) + len(lits) + 1 != n:
                return False
            scales = hostlane.readout_scales(op.regions[0].block, live[0], lits, columns or None)
            if scales is None:
                return False
            work, args = hostlane.emit_readout, (values[live[0]], scales)
        n, tasks, pending, dirty = len(self.k.body), len(self.tasks), self.pending, self.ctx.p._dirty
        self.open("host_scalar", "quantization boundary: the software specification places this conversion at site host")
        try:
            work(self.ctx, out, *args)
        except Decline:
            del self.k.body[n:], self.tasks[tasks:]
            self.pending, self.ctx.p._dirty = pending, dirty
            return False
        self.env[r] = self.whole(out)
        return True

    def hosted(self, op):
        """What makes `op` host work ("f32" or "i64"), or None.

        Only arithmetic on data in floating or 64-bit integer storage belongs to the host: i8 / i32 work, movement and
        the readout of an accumulator have device routes, and a missing one stays a decline.
        """
        body, stored = list(op.regions[0].walk()), lambda v: isinstance(self.env.get(v), Access)
        own = {self.env[v].dtype for v, a in zip(op.operands, op.regions[0].block.args) if list(a.uses) and stored(v)}
        inner = {self.env[v].dtype for o in body for v in o.operands if stored(v)}
        if any(t in FLOAT for t in own | inner):
            return "f32"
        names = {o.name for o in body} - {"arith.constant", "linalg.index", "linalg.yield"}
        results = {str(r.type.element_type) for r in op.results}
        if not names or "tensor.extract" in names:
            return None   # movement and lookup
        if "i64" in own | results:
            its = structure(op)
            summed = its and "reduction" in its[1] and "arith.muli" in names
            return None if summed and "i64" not in own else "i64"   # products of narrow storage belong to the mesh
        return "f32" if own <= {"i1"} and results <= set(FLOAT) else None

    def host(self, op, slot, why):
        from . import hostlane
        shaped = structure(op)
        kind = shaped and self.hosted(op)
        if not kind:
            raise Decline(why)
        nin = len(op.operands) - len(op.results)
        values = [self.env[v] for v in op.operands]
        captured = {}
        for inner in op.regions[0].block.walk():
            for v in inner.operands:
                if v in self.env and v not in captured:
                    x = self.env[v]
                    if not isinstance(x, (Access, Splat)):
                        raise Decline(why)
                    captured[v] = x
        outs = [slot.get(r) or self.ctx.temp(tuple(r.type.get_shape()), str(r.type.element_type)) for r in op.results]
        arith = sorted({o.name for o in op.walk() if o.name.startswith(("arith.", "math.")) and o.name[-1] == "f"
                        or o.name in ("math.fma", "math.sqrt", "math.exp") or kind == "i64" and o.name.startswith("arith.")
                        and o.name != "arith.constant"})
        n, tasks, pending = len(self.k.body), len(self.tasks), self.pending
        self.open("host_scalar", f"{', '.join(arith) or 'float selection'} on f32 values: the mesh and the accumulator hold "
                                 "integers, and no int8 readout stage computes it" if kind == "f32" else
                  f"{', '.join(arith) or 'selection'} on i64 values: the mesh and the accumulator hold 8- and 32-bit integers")
        try:
            hostlane.emit(self.ctx, op, values[:nin], values[nin:], outs, captured, *shaped)
        except Decline:
            del self.k.body[n:], self.tasks[tasks:]
            self.pending = pending
            raise
        for r, t in zip(op.results, outs):
            self.env[r] = self.whole(t)

    # ---- accounting -------------------------------------------------------------------------------------------
    def account(self, ops, args, results):
        """Instruction counts from the markers; caller tensors each task reads and writes."""
        marks = [i for i, x in enumerate(self.k.body) if isinstance(x, Task)]
        assert marks and marks[0] == 0 and len(marks) == len(self.tasks)
        for t, a, b in zip(self.tasks, marks, marks[1:] + [len(self.k.body)]):
            t["count"] = max(1, self.k.instruction_count(self.k.body[a:b]))
            inner = [v for i in t["ops"] for o in ops[i].walk() for v in o.operands]
            t["reads"] = sorted({args[v] for v in inner if v in args})
            t["writes"] = sorted({results[r] for i in t["ops"] for r in ops[i].results if r in results})


def structure(op):
    """(indexing maps, iterator types) of a structured operation with a scalar body, or None."""
    if op.name == "linalg.generic":
        return _maps(op), [str(getattr(i.data, "value", i.data)) for i in op.iterator_types.data]
    if op.name == "linalg.reduce":
        rank, drop = len(op.operands[0].type.get_shape()), set(op.dimensions.get_values())
        full, n = [(0, {d: 1}) for d in range(rank)], len(op.results)
        return ([full] * (len(op.operands) - n) + [[m for d, m in enumerate(full) if d not in drop]] * n,
                ["reduction" if d in drop else "parallel" for d in range(rank)])
    return named.structure(op)


def lower(func, raw):
    return Mixed(func).lower(raw)


__all__ = ["lower", "Undefined"]
