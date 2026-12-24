"""Whole models: device groups on the unit (partition.py), everything else in declared scalar host tasks."""
from __future__ import annotations

from ..devir import Buf
from ..hostgen import Host, View, supported, ty, virtual
from ..program import DTYPE_BYTES, Decline, Program, Task, prod, row_major
from . import ir
from .components import result_names
from .partition import Group, Partitioner, inline, inputs

PRIORITY = 95  # after every matcher which places the complete program on the device
MODEL_OPS = 400  # direct operations from which a function is partitioned before any whole-function matcher runs


def has_float_step(func) -> bool:
    """An operation other than a literal computes or moves a floating tensor."""
    return any("f" in ty(x.type) and ir.shape(x.type) for o in ir.body_ops(func) for x in o.results
               if ir.op_name(o) not in ("arith.constant", "tensor.empty", "tensor.splat", "linalg.fill"))


def match(func, text) -> Program | None:
    """A model of which at least one computation, not only movement, has a device form.  An integer program is
    taken only when device groups cover it: `host_route` states the reason for any integer host work."""
    if not ir.returned(func):
        return None
    q = Partitioner(func, lambda hard: _soft(func, hard))
    steps = q.run()
    floats = any("f" in ty(x.type) for o in ir.body_ops(func) for x in o.results)
    if not any(q.kind[i] != "move" for g in steps if isinstance(g, Group) for i in g.ops):
        return None
    if not floats and any(not isinstance(g, Group) for g in steps):
        return None
    return _assemble(func, text, q, steps, "host_scalar_float_island")


def host_route(func, text, reason: str) -> Program | None:
    """The explicit host route for integer work the device declaration excludes (comparators, live products,
    nonlinear maps).  `reason` states why no device form exists; every operation which has one runs on the unit."""
    try:
        return build(func, text, f"host_scalar: {reason}"[:400])
    except Decline:
        return None


def build(func, text, host_kind: str) -> Program:
    q = Partitioner(func, lambda hard: _soft(func, hard))
    return _assemble(func, text, q, q.run(), host_kind)


def _dense(buf, t) -> View:
    return View(buf, ty(t), ir.shape(t), tuple(row_major(ir.shape(t))))


def _soft(func, hard) -> set:
    """Operations outside `hard` which need no computation: constants and strided views of other storage."""
    env = {a: _dense(Buf(f"a{i}", "slot", 0), a.type) for i, a in enumerate(func.body.block.args)}
    out = set()
    for i, o in enumerate(ir.body_ops(func)):
        if i not in hard and virtual(o, env, lambda a, d: Buf("literal", "slot", 0)):
            out.add(i)
        else:
            env.update({r: _dense(Buf(f"t{i}", "slot", 0), r.type) for r in o.results})
    return out


def _assemble(func, text, q: Partitioner, steps: list, host_kind: str) -> Program:
    """One task per device group and per run of host operations, over declared buffers for every value which
    crosses tasks; values of one host task stay in module storage."""
    ops, args, rets = q.ops, func.body.block.args, ir.returned(func)
    task_of = {i: t for t, s in enumerate(steps) for i in (s.ops if isinstance(s, Group) else s)}
    device = {i for s in steps if isinstance(s, Group) for i in s.ops}
    for i in sorted(set(task_of) - device):
        bad = supported(ops[i])
        if bad:
            raise Decline(f"whole-model host island contains unsupported operation {bad}", bad)
    if not steps:
        raise Decline("the program computes nothing", "func.return")
    p = Program("linalg", source_text=text, tasks=[])
    for a in args:
        p.entry_bindings.append(p.add(ir.arg_name(a), ir.shape(a.type), ty(a.type), "input").name)
    out_names = {}
    for r, n in zip(rets, result_names(func)):
        if r in out_names or q.producer(r) is None:
            raise Decline("a whole-program result must be one distinct computed value", "func.return")
        while n in p.tensors or n in out_names.values():
            n += "_"
        out_names[r] = n

    # Every hard value owns a buffer, soft ones view it.  A value which never leaves its device group has none.
    env = {a: _dense(Buf(p.entry_bindings[i], "slot", 0), a.type) for i, a in enumerate(args)}
    literals: dict = {}      # placeholder name -> bytes of a nonuniform dense constant

    def literal(attr, dtype):
        n = f"literal{len(literals)}"
        t, vals = attr.get_element_type(), attr.get_values()
        literals[n] = b"".join((int(v) & 1).to_bytes(1, "little") for v in vals) if dtype == "i1" else t.pack(list(vals))
        return Buf(n, "slot", len(literals[n]))

    visible = {r for s in steps if isinstance(s, Group) for r in s.results}
    owned, copies = {}, {}   # buffer name -> (op, result number, value);  host op -> the view it writes out
    for i, o in enumerate(ops):
        if i not in task_of:
            virtual(o, env, literal)
            continue
        if i not in device and virtual(o, env, literal):
            copies[i] = env[o.results[0]]
        for k, r in enumerate(o.results):
            if i in device and r not in visible:
                env[r] = None
                continue
            n = out_names.get(r) or f"T{i}_{k}"
            env[r] = _dense(Buf(n, "slot", 0), r.type)
            owned[n] = (i, k, r)

    reads = [set() for _ in steps]
    for t, s in enumerate(steps):
        for v in s.args if isinstance(s, Group) else [x for i in s for x in inputs(ops[i])]:
            if isinstance(env.get(v), View):
                reads[t].add(env[v].buf.name)
    writer = {n: task_of[i] for n, (i, _, _) in owned.items()}
    crossing = {n for t, names in enumerate(reads) for n in names if n in writer and writer[n] != t}
    results = set(out_names.values())
    for n, (i, k, r) in owned.items():
        if n not in results and (n in crossing or i in device):
            p.add(n, ir.shape(r.type), ty(r.type), "intermediate")
            p.source_values.append((i, k, n))
    for r, n in out_names.items():
        p.add(n, ir.shape(r.type), ty(r.type), "output")
        p.outputs.append(n)
        p.source_values.append((*owned[n][:2], n))

    # A soft operation belongs to its first reader, a dead one to the last task.
    owner = dict(task_of)
    for i in reversed(range(len(ops))):
        if i not in owner:
            owner[i] = min((owner[j] for r in ops[i].results for j in q.direct.get(r, ())), default=len(steps) - 1)
    source = [[] for _ in steps]
    for i in range(len(ops)):
        source[owner[i]].append(i)

    storage = {"literals": literals}
    for t, s in enumerate(steps):
        writes = sorted(n for n, w in writer.items() if w == t and n in p.tensors)
        rd = sorted(n for n in reads[t] if n in p.tensors and n not in writes)
        if isinstance(s, Group):
            done = inline(p, s, t, {v: env[v].buf.name for v in [*s.args, *s.results]})
            p.tasks.append(Task("accel_mesh", source[t], done, rd, writes))
        else:
            p.tasks.append(Task(host_kind, source[t], [], rd, writes, _host(ops, s, env, owned, storage, copies)))
    return p


def _host(ops, idx, env, owned, storage, copies):
    def emit(e):
        def bind(v):
            if not isinstance(v, View):
                return v
            n = v.buf.name
            if n in storage["literals"]:
                return View(e.k.const(storage["literals"][n], "table"), v.dtype, v.shape, v.strides, v.offset)
            if n not in storage:
                args = {b.name: b for b in e.k.args}
                r = owned[n][2] if n in owned else None
                storage[n] = args.get(n) or e.k.temp(prod(ir.shape(r.type)) * DTYPE_BYTES[ty(r.type)], "isl")
            return View(storage[n], v.dtype, v.shape, v.strides, v.offset)
        used = {x for i in idx for x in [*inputs(ops[i]), *ops[i].results]}
        h = Host(e, {k: bind(v) for k, v in env.items() if k in used or not isinstance(v, View)})
        for i in idx:
            h.compute(ops[i], [h.env[r] for r in ops[i].results], bind(copies[i]) if i in copies else None)
    return emit
