"""Partition of a whole model into device groups and host operations.

A device group is a small set of source operations which one registered device matcher places completely on the
unit.  Groups grow from anchors (contractions and windows first, then sums, integer maps and movement) forwards
through int32 values up to an int8 readout, and backwards through operations only the group reads.  Constants,
fills and storage-free views are "soft": every reader sees through them, so they never separate or join groups.

The graph of groups and remaining operations stays acyclic: a group is accepted only when no path leaves it and
returns, also through the groups already formed.  Each anchor costs a bounded number of matcher runs, and
structurally equal groups share one run.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, fields, is_dataclass, replace

from xdsl.dialects.builtin import TensorType
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.ir import Block, BlockArgument, Operation, Region

from ..program import DTYPE_BYTES, INPUT_ROLES, Decline, Op, Program
from . import ir
from .match_util import tensor_literal

GROW = 6              # forward extensions tried per anchor
MISSES = 2            # consecutive refusals after which an anchor stops growing
GROUP_OPS = 24        # operations of one group
RETURN = -1           # reader index of the function's results
FAULTS: list = []      # matcher errors on extracted groups, for the tests
INTS = ("i8", "ui8", "i16", "i32", "i64")


@dataclass
class Group:
    ops: list                 # source operation indices, ascending
    args: list                # SSA values read, in the sub-program's argument order
    results: list             # SSA values written, in the sub-program's result order
    program: Program          # template over its own names


def captured(op):
    """Values a region of `op` reads from outside of it."""
    out = []
    for r in op.regions:
        inside, todo = set(), list(r.blocks)
        while todo:
            b = todo.pop()
            inside |= set(b.args)
            todo += [x for o in b.ops for q in o.regions for x in q.blocks]
        made = {x for o in r.walk() for x in o.results}
        out += [x for o in r.walk() for x in o.operands if x not in inside and x not in made]
    return out


def inputs(op):
    return list(dict.fromkeys([*op.operands, *captured(op)]))


def _tensors(op):
    return [v.type for v in [*op.operands, *op.results] if isinstance(v.type, TensorType)]


# ---- device acceptance -----------------------------------------------------------------------------
def _attr_key(op):
    items = {**op.attributes, **op.properties}
    return tuple(sorted(((k, v) for k, v in items.items() if not k.startswith("prov.")), key=lambda kv: kv[0]))


def _op_key(op, ids):
    def number(v):
        return ids.setdefault(v, len(ids))
    head = (ir.op_name(op), _attr_key(op), tuple(number(v) for v in op.operands), tuple(v.type for v in op.results))
    regions = tuple(tuple((tuple((number(a), a.type) for a in b.args), tuple(_op_key(o, ids) for o in b.ops)) for b in r.blocks)
                    for r in op.regions)
    for v in op.results:
        number(v)
    return head, regions


def _standalone(ops, args, results) -> FuncOp:
    block = Block(arg_types=[a.type for a in args])
    env = {}
    for i, (a, b) in enumerate(zip(args, block.args)):
        env[a], b.name_hint = b, f"in{i}"
    for o in ops:
        c = o.clone(value_mapper=env)
        for r in c.results:
            r.name_hint = None
        block.add_op(c)
    block.add_op(ReturnOp(*[env[r] for r in results]))
    return FuncOp("forward", ([a.type for a in args], [r.type for r in results]), Region(block))


def _on_device(func, count) -> Program | None:
    """The all-device program of the first matcher which claims the function, proven to lower; else None."""
    from .. import lower  # noqa: F401  (registers the lowerings; they import the matchers)
    from ..registry import lower_program
    from . import MATCHERS
    for m in MATCHERS:
        if m.__name__.rsplit(".", 1)[-1].startswith(("floating", "mixed")):
            continue        # calibrated float arithmetic and whole models are not exact forms of a part
        try:
            p = m.match(func, "")
            if p is None:
                continue
            if any(t.host is not None for t in p.tasks or []) or p.temporaries:
                return None
            if len([t for t in p.tensors.values() if t.role in INPUT_ROLES and t.data is None]) != count:
                return None
            lower_program(p)
            return p
        except Decline:
            return None
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, NotImplementedError, AssertionError) as e:
            FAULTS.append(f"{m.__name__}: {type(e).__name__}: {e}")   # an unforeseen form is host work, not a crash
            return None
    return None


class Partitioner:
    def __init__(self, func, soften):
        """`soften(hard)`: indices of the operations which need no computation (their readers see through them)
        when the operations in `hard` write storage of their own."""
        self.ops = ir.body_ops(func)
        self.index = {o: i for i, o in enumerate(self.ops)}
        self.rets = ir.returned(func)
        self.cache: dict = {}
        self.owner: dict = {}                    # hard operation -> group number
        self.groups: list[Group | None] = []
        self.spans: list = []                    # (first, last) operation of groups with several
        self.soften = soften
        self.written = {self.producer(v) for v in self.rets} - {None}     # a result needs storage of its own
        self.soft = set(soften(self.written))
        self.reads = [inputs(o) for o in self.ops]
        self.direct = {}                         # SSA value -> operations which name it
        for i, vs in enumerate(self.reads):
            for v in vs:
                self.direct.setdefault(v, set()).add(i)
        self.readers = {}                        # SSA value -> hard readers, through soft operations
        for i in reversed(range(len(self.ops))):
            via = {i} if i not in self.soft else set().union(*(self.readers.get(r, set()) for r in self.ops[i].results))
            for v in self.reads[i]:
                self.readers.setdefault(v, set()).update(via)
        for v in self.rets:
            self.readers.setdefault(v, set()).add(RETURN)
        self.kind = [None if i in self.soft else self.classify(o) for i, o in enumerate(self.ops)]

    # ---- graph ---------------------------------------------------------------------------------
    def producer(self, v):
        return None if isinstance(v, BlockArgument) else self.index.get(v.owner)

    def roots(self, i):
        """Hard operations whose results operation i reads, through soft ones."""
        out, todo, seen = [], list(self.reads[i]), set()
        while todo:
            j = self.producer(todo.pop())
            if j is None or j in seen:
                continue
            seen.add(j)
            if j in self.soft:
                todo += self.reads[j]
            else:
                out.append(j)
        return sorted(out)

    def after(self, i) -> set:
        return set().union(*(self.readers.get(r, set()) for r in self.ops[i].results)) - {RETURN}

    def convex(self, s: set) -> bool:
        """No path leaves s and returns to it, through single operations or complete groups."""
        last, seen, moved = max(s), set(), True
        while moved:                            # past `last`, only a group which spans it leads back
            moved = False
            for lo, hi in self.spans:
                if lo <= last < hi:
                    last, moved = hi, True
        todo = [j for i in s for j in self.after(i) if j not in s]
        while todo:
            i = todo.pop()
            if i in s:
                return False
            if i in seen:
                continue
            g = self.owner.get(i)
            node = [i] if g is None else self.groups[g].ops
            seen.update(node)
            if min(node) <= last:
                todo += [k for j in node for k in self.after(j) if k not in seen]
        return True

    # ---- candidates ----------------------------------------------------------------------------
    def classify(self, o):
        """"heavy" | "sum" | "map" | "move" for operations a device matcher may accept, None for host work."""
        from .compositions import _is_contraction
        from .convolution import is_window
        from .movement import is_movement
        n, types = ir.op_name(o), _tensors(o)
        if not o.results or any(not isinstance(r.type, TensorType) for r in o.results) or n.startswith("quant_ext"):
            return None
        if any(ir.dtype(t) not in DTYPE_BYTES for t in types):
            return None
        if is_movement(o) or n in ("arith.constant", "tensor.splat", "linalg.fill"):
            return "move"
        if any(ir.dtype(r.type) not in INTS for r in o.results):
            return None
        for v in inputs(o):
            t = ir.dtype(v.type)
            if not isinstance(v.type, TensorType) or t in INTS:
                continue
            if t != "f32" or (len(ir.shape(v.type)) > 1 and tensor_literal(v) is None):
                return None
        if _is_contraction(o) or is_window(o):
            return "heavy"
        ins = [v for v in o.operands[:-1] if ir.dtype(v.type) in INTS and tensor_literal(v) is None]
        return "sum" if len(ins) > 1 else "map"

    def feeders(self, i, s: set) -> set:
        """Unowned light operations which only s and i read, transitively: they join together with i."""
        out, todo = set(), [i]
        while todo and len(out) + len(s) < GROUP_OPS:
            for j in self.roots(todo.pop()):
                if (j not in s and j not in out and j not in self.owner and self.kind[j] in ("map", "move")
                        and RETURN not in set().union(*(self.readers.get(r, set()) for r in self.ops[j].results))
                        and self.after(j) <= s | out | {i}):
                    out.add(j)
                    todo.append(j)
        return out

    # ---- groups --------------------------------------------------------------------------------
    def extract(self, s: set, through_views: bool):
        """(operations to clone, arguments, results) of the group's standalone function."""
        clone, args, todo = set(s), {}, [v for i in sorted(s) for v in self.reads[i]]
        seen = set()
        while todo:
            v = todo.pop(0)
            if v in seen:
                continue
            seen.add(v)
            j = self.producer(v)
            if j in s:
                continue
            if j is not None and j in self.soft and (through_views or self.uniform(v) or s & set(self.roots(j))):
                clone.add(j)
                todo += self.reads[j]
            else:
                args[v] = None
        results = [r for i in sorted(s) for r in self.ops[i].results if self.readers.get(r, set()) - s]
        return sorted(clone), list(args), results

    def uniform(self, v) -> bool:
        """v is a constant or a storage-free expression of constants."""
        j = self.producer(v)
        return j is not None and j in self.soft and all(self.uniform(x) for x in self.reads[j])

    def accept(self, s: set) -> Group | None:
        if len(s) > GROUP_OPS or not self.convex(s):
            return None
        tried = None
        for through in (True, False):
            clone, args, results = self.extract(s, through)
            if clone == tried or not results or any(not isinstance(v.type, TensorType) for v in args):
                continue
            tried, ids = clone, {a: n for n, a in enumerate(args)}
            key = (tuple(a.type for a in args), tuple(_op_key(self.ops[i], ids) for i in clone), tuple(ids[r] for r in results))
            if key not in self.cache:
                self.cache[key] = _on_device(_standalone([self.ops[i] for i in clone], args, results), len(args))
            p = self.cache[key]
            if p is not None:
                return Group(sorted(s), args, results, p)
        return None

    def grow(self, anchor: int):
        s = {anchor}
        full = s | self.feeders(anchor, s)
        best = self.accept(full) if full != s else None
        s = full if best else s
        best = best or self.accept(s)
        misses, tried = 0 if best else 1, set()
        for _ in range(GROW):
            nxt = None
            for i in sorted(s):
                wide = [r for r in self.ops[i].results if ir.dtype(r.type) not in ("i8", "ui8")]
                users = sorted(set().union(*(self.readers.get(r, set()) for r in wide)) - s - tried - {RETURN})
                nxt = next((u for u in users if u not in self.owner and self.kind[u] in ("sum", "map", "move")), None)
                if nxt is not None:
                    break
            if nxt is None:
                break
            tried.add(nxt)
            with_feeders = s | {nxt} | self.feeders(nxt, s)
            got = self.accept(with_feeders)
            if got is None and with_feeders != s | {nxt}:
                with_feeders = s | {nxt}
                got = self.accept(with_feeders)
            if got is not None:
                best, s, misses = got, with_feeders, 0
                continue
            misses += 1
            if misses > MISSES:
                break
            if self.convex(with_feeders) and self.linear(s, nxt):
                s = with_feeders                # a later stage may complete a form which this prefix is not
        if best is not None:
            self.form(best)

    def form(self, best: Group):
        g = len(self.groups)
        self.groups.append(best)
        for i in best.ops:
            self.owner[i] = g
        if len(best.ops) > 1:
            self.spans.append((best.ops[0], best.ops[-1]))
        for v in best.args:                     # a view the matcher could not read is written by its own step
            j = self.producer(v)
            if j is not None and j in self.soft:
                self.harden(j)

    def linear(self, s, nxt) -> bool:
        return all(self.after(i) <= s | {nxt} for i in s)

    def harden(self, j):
        """Give view j storage and a step of its own."""
        self.soft.discard(j)
        self.written.add(j)
        self.kind[j] = self.classify(self.ops[j])
        self.pending.append(j)
        todo = list(self.reads[j])
        while todo:
            v = todo.pop()
            self.readers.setdefault(v, set()).add(j)
            k = self.producer(v)
            if k is not None and k in self.soft:
                todo += self.reads[k]
        # A group which looks through j at its own value now surrounds a separate step: j joins it, or it splits.
        around = {self.owner[i] for i in self.roots(j) if i in self.owner} & {self.owner[i] for i in self.after(j) if i in self.owner}
        for g in sorted(around):
            old = self.groups[g].ops
            for i in old:
                del self.owner[i]
            self.groups[g] = None
            new = self.accept({*old, j}) if j not in self.owner else None
            if new is not None:
                self.form(new)
            else:
                self.pending += old

    def run(self) -> list:
        """[Group | list of host operation indices] in execution order."""
        self.pending = []
        for kinds in (("heavy",), ("sum",), ("map", "move")):
            for i in range(len(self.ops)):
                if i not in self.owner and self.kind[i] in kinds:
                    self.grow(i)
        checked = None
        while self.pending or checked != self.written:
            while self.pending:
                j = self.pending.pop(0)
                if j not in self.owner and self.kind[j] is not None:
                    self.grow(j)
            checked = set(self.written)          # storage of its own may end a chain of views further down
            for j in sorted(self.soft - self.soften(checked)):
                self.harden(j)
        return self.schedule()

    # ---- order ---------------------------------------------------------------------------------
    def schedule(self) -> list:
        """Topological order which alternates between as few host steps as the dependencies allow."""
        node = lambda i: ("g", self.owner[i]) if i in self.owner else ("h", i)
        hard = [i for i in range(len(self.ops)) if i not in self.soft]
        waits, users = {}, {}
        for i in hard:
            n = node(i)
            need = {node(j) for j in self.roots(i)} - {n}
            waits.setdefault(n, set()).update(need)
            for m in need:
                users.setdefault(m, set()).add(n)
        place = lambda n: self.groups[n[1]].ops[0] if n[0] == "g" else n[1]
        ready = {"g": [], "h": []}
        for n, w in waits.items():
            if not w:
                heapq.heappush(ready[n[0]], (place(n), n))
        out, done, mode = [], 0, "h"
        while ready["g"] or ready["h"]:
            if not ready[mode]:
                mode = "g" if mode == "h" else "h"
            if mode == "h":
                out.append([])
            while ready[mode]:
                _, n = heapq.heappop(ready[mode])
                done += 1
                out.append(self.groups[n[1]]) if mode == "g" else out[-1].append(n[1])
                for u in users.get(n, ()):
                    waits[u].discard(n)
                    if not waits[u]:
                        heapq.heappush(ready[u[0]], (place(u), u))
        if done != len(waits):
            raise ValueError("the partition has a cyclic dependency")
        return out


# ---- inlining --------------------------------------------------------------------------------------
def _renamed(x, names):
    """x with every tensor name replaced, through containers and dataclasses."""
    if isinstance(x, str):
        return names.get(x, x)
    if isinstance(x, dict):
        return {k: _renamed(v, names) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_renamed(v, names) for v in x)
    if is_dataclass(x) and not isinstance(x, type):
        return replace(x, **{f.name: _renamed(getattr(x, f.name), names) for f in fields(x) if f.init})
    return x


def inline(p: Program, g: Group, number: int, bound: dict) -> list[int]:
    """Append g's operations to p. `bound`: SSA value -> declared tensor name. Returns the new op indices.

    Every tensor gets a name of its own, the group's operands and results as aliases of the declared buffers: a
    lowering which looks for other readers of a tensor then never reaches into another task."""
    sub = g.program
    params = [n for n, t in sub.tensors.items() if t.role in INPUT_ROLES and t.data is None]
    real = {n: bound[v] for n, v in zip(params, g.args, strict=True)}
    real.update({n: bound[v] for n, v in zip(sub.outputs, g.results, strict=True)})
    names = {n: f"g{number}__{n}" for n in sub.tensors}
    handles = {o.operands["dst"] for o in sub.ops if o.kind in ("matmul", "matmul_resident", "res_pack")
               and o.operands["dst"] not in sub.tensors}
    names.update({h: f"g{number}__{h}" for h in handles})
    for n, t in sub.tensors.items():
        if n in real and (p.tensors[real[n]].shape, p.tensors[real[n]].dtype) != (t.shape, t.dtype):
            raise ValueError(f"group tensor {n} differs from its model tensor {real[n]}")
        p.add(names[n], t.shape, t.dtype, "scratch", t.data)
        if n in real:
            p.storage[names[n]] = real[n]
    for a, b in sub.storage.items():
        p.storage[names[a]] = names[b]
    records = []
    for o in sub.ops:
        records.append(o.persist if o.persist is not None else
                       [{"opcode": o.kind.upper(), "operands": o.operands, "attributes": o.attrs}])
    made = {r["operands"]["dst"] for rows in records for r in rows if "dst" in r["operands"]} - set(sub.tensors)
    named = {n for rows in records for r in rows for n in [*r["operands"].values(), r.get("attributes", {}).get("bias")] if n}
    # Commands persist only when they state the whole group over tensors the buffer declares.
    stated = sub.tasks is None and named <= set(real) | made
    public = {**real, **{n: f"g{number}__{n}" for n in made}}
    at = len(p.ops)
    for o, rows in zip(sub.ops, records):
        p.ops.append(Op(o.kind, _renamed(o.operands, names), _renamed(o.attrs, names), (), _renamed(rows, public) if stated else []))
    return list(range(at, len(p.ops)))

