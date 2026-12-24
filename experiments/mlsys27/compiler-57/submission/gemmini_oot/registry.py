"""Lowering registry and the per-kernel context handed to every lowering.

A lowering is registered per operation kind:

    @lowers("movement")
    def lower_movement(cx: Context, op: Op) -> None: ...

It must emit commands through `cx.k` which read `cx.buf(name)` and write `cx.buf(op.dst)`, or raise
`Decline(reason)` BEFORE emitting anything. The context flushes/configures the unit once and fences
between operations, so a lowering may use the whole scratchpad and accumulator and must (re)issue every
config it relies on.
"""
from __future__ import annotations

from .devir import HostCode, Kernel, Mark
from .program import INPUT_ROLES, Decline, Op, Program

LOWERINGS: dict = {}


def lowers(*kinds):
    def deco(fn):
        for k in kinds:
            if k in LOWERINGS:
                raise ValueError(f"two lowerings for {k}")
            LOWERINGS[k] = fn
        return fn
    return deco


class Context:
    def __init__(self, program: Program):
        self.p = program
        self.k = Kernel()
        self.bufs: dict = {}
        self.skip: set[int] = set()     # indices of ops already implemented by a fused predecessor
        for name in self.arg_names():
            t = program.tensors[name]
            self.bufs[name] = self.k.arg(name, t.nbytes)

    def arg_names(self) -> list[str]:
        """Kernel ABI v2 order: logical inputs in declaration order, then outputs in result order.
        A whole program also passes every declared intermediate, between the two."""
        ins = [t.name for t in self.p.tensors.values() if t.role in INPUT_ROLES and t.data is None]
        mid = [t.name for t in self.p.tensors.values() if t.role == "intermediate"] if self.p.tasks is not None else []
        return ins + mid + list(self.p.outputs)

    def tensor(self, name):
        return self.p.tensors[name]

    def buf(self, name):
        """DRAM storage of a tensor: argument, literal module data, or internal scratch."""
        while name in self.p.storage:
            name = self.p.storage[name]
        if name not in self.bufs:
            t = self.p.tensors[name]
            self.bufs[name] = self.k.const(t.data, "lit") if t.data is not None else self.k.temp(t.nbytes, "tmp")
        return self.bufs[name]

    def consumers(self, name) -> list[int]:
        return [i for i, o in enumerate(self.p.ops) if name in [v for k, v in o.operands.items() if k != "dst"]]


def _lower_op(cx: Context, i: int) -> None:
    if i in cx.skip:
        return
    op = cx.p.ops[i]
    if op.kind == "movement" and op.operands["src"] != op.dst and cx.buf(op.operands["src"]) is cx.buf(op.dst):
        return  # a row-major view: source and destination already share these bytes
    fn = LOWERINGS.get(op.kind)
    if op.kind in ("softmax", "rope", "rmsnorm"):
        raise Decline(f"the command-buffer ABI defines no attributes or arithmetic for {op.kind.upper()}", op.kind)
    if fn is None:
        raise Decline(f"no lowering for operation {op.kind!r} on this target yet", op.kind)
    cx.index = i
    start, skipped = len(cx.k.body), set(cx.skip)
    fn(cx, op)
    done = {i} | (cx.skip - skipped)
    made = {cx.p.ops[j].operands["dst"] for j in done if "dst" in cx.p.ops[j].operands}
    size = sum(cx.p.tensors[n].size for n in made if n in cx.p.tensors)
    if cx.p.tasks is None:          # a kernel is measured by its results, not by its intermediates
        size = min(size, sum(cx.p.tensors[n].size for n in cx.p.outputs))
    cx.k.regions.append((start, len(cx.k.body), size))
    cx.k.fence()


def lower_program(program: Program) -> Context:
    """Lower every operation.  Both artifacts are written from the returned kernel, so its loads are checked here."""
    cx = _lower_program(program)
    why = cx.k.illegal_load()
    if why:
        raise Decline(f"the lowered program holds an illegal load: {why}")
    return cx


def _lower_program(program: Program) -> Context:
    cx = Context(program)
    k = cx.k
    if program.tasks is not None:
        k.body.append(Mark(0))
    if program.tasks is None or any(t.ops for t in program.tasks):   # a host-lane program issues no command
        k.fence()
        k.flush()
        k.config_ex()
    if program.tasks is None:
        for i in range(len(program.ops)):
            _lower_op(cx, i)
        return cx
    for t, task in enumerate(program.tasks):
        k.body.append(Mark(t))
        if task.host is not None:
            k.body.append(HostCode(task.host))
        elif task.ops and t and program.tasks[t - 1].host is not None:
            k.fence()                    # orders scalar stores of the host step before the unit's loads
        elif t and program.tasks[t - 1].host is not None:
            k.fence()          # the DMA is not ordered after the scalar core's outstanding stores
        for i in task.ops:
            _lower_op(cx, i)
    return cx
