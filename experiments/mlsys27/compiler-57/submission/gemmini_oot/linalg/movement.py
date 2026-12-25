"""Programs made only of value movement: linalg-on-tensors -> MOVEMENT / FILL / CONCAT / INSERT_SLICE.

For other matchers:

    movement_op(p, op, names, dst=None, index=None) -> bool

appends to `p.ops` the ABI operations computing the single result of ONE movement op.  `names` maps SSA values to
tensor names of `p` and receives the result.  `dst` (an already declared tensor) receives the value; otherwise an
intermediate is declared.  False means "not a movement op" with `p` and `names` untouched; `Decline` means a movement
which the ABI cannot state.  Uniform literals need no entry in `names`: they are materialized by FILL where used.
"""
from __future__ import annotations

import struct

from xdsl.dialects.builtin import AffineMapAttr, DenseIntOrFPElementsAttr, FloatAttr, IntegerAttr
from xdsl.ir import BlockArgument, Operation
from xdsl.ir.affine import AffineBinaryOpExpr, AffineBinaryOpKind, AffineConstantExpr, AffineDimExpr

from ..program import DTYPE_BYTES, Decline, Op, Program, prod, row_major
from ..spelling import publish_in_order
from . import ir

PRIORITY = 20
_DYNAMIC = -(1 << 63)
_MAX_CONCAT = 8


class _No(Exception):
    """Not a movement op."""


# ---- scalars and uniform tensors ------------------------------------------------------------------------------------
def _owner(v):
    return v.owner if isinstance(v.owner, Operation) else None


def _code(attr, t: str):
    """Integer code of a scalar attribute; floats only when their bit pattern is all zero."""
    if isinstance(attr, IntegerAttr):
        x = int(attr.value.data)
        return x & 1 if t == "i1" else x
    if isinstance(attr, FloatAttr):
        x = float(attr.value.data)
        if struct.pack("<d", x) == bytes(8):
            return 0
        raise Decline(f"FILL states integer codes, not the {t} value {x}", "arith.constant")
    raise _No


def _scalar(v):
    o = _owner(v)
    if o is None or ir.op_name(o) != "arith.constant":
        raise _No
    return _code(ir.attr(o, "value"), ir.dtype(v.type))


def _is_const(v):
    o = _owner(v)
    return o is not None and ir.op_name(o) == "arith.constant"


def uniform(v):
    """Integer code of a tensor known to be uniform (dense splat, fill, splat), else None."""
    o = _owner(v)
    if o is None:
        return None
    n = ir.op_name(o)
    if n == "arith.constant":
        a = ir.attr(o, "value")
        if not isinstance(a, DenseIntOrFPElementsAttr):
            return None
        vals = list(a.get_values())
        if not vals or any(x != vals[0] for x in vals):
            return None
        t = ir.dtype(v.type)
        if t.startswith(("i", "ui")):
            return int(vals[0]) & 1 if t == "i1" else int(vals[0])
        if any(struct.pack("<d", float(x)) != bytes(8) for x in vals):
            raise Decline(f"FILL states integer codes, not the {t} value {vals[0]}", n)
        return 0
    if n in ("linalg.fill", "tensor.splat") and _is_const(o.operands[0]):
        return _scalar(o.operands[0])
    return None


def _empty(v):
    o = _owner(v)
    return o is not None and ir.op_name(o) == "tensor.empty"


# ---- affine indices ---------------------------------------------------------------------------------------------------
def _add(a, b, k=1):
    return a[0] + k * b[0], tuple(x + k * y for x, y in zip(a[1], b[1]))


def _times(a, b):
    if any(a[1]) and any(b[1]):
        raise _No
    if any(a[1]):
        a, b = b, a
    return a[0] * b[0], tuple(a[0] * y for y in b[1])


def _affine(e, n):
    """AffineExpr -> (constant, coefficient per loop dim)."""
    if isinstance(e, AffineDimExpr):
        return 0, tuple(int(i == e.position) for i in range(n))
    if isinstance(e, AffineConstantExpr):
        return e.value, (0,) * n
    if isinstance(e, AffineBinaryOpExpr) and e.kind == AffineBinaryOpKind.Add:
        return _add(_affine(e.lhs, n), _affine(e.rhs, n))
    if isinstance(e, AffineBinaryOpExpr) and e.kind == AffineBinaryOpKind.Mul:
        return _times(_affine(e.lhs, n), _affine(e.rhs, n))
    raise _No


def _index(v, n):
    """An index SSA value inside a generic body -> affine form in the loop dims."""
    o = _owner(v)
    if o is None:
        raise _No
    name = ir.op_name(o)
    if name == "linalg.index":
        d = int(ir.attr(o, "dim").value.data)
        return 0, tuple(int(i == d) for i in range(n))
    if name == "arith.constant":
        a = ir.attr(o, "value")
        if isinstance(a, IntegerAttr):
            return int(a.value.data), (0,) * n
        raise _No
    if name in ("arith.addi", "arith.subi", "arith.muli") and ir.dtype(v.type) == "index":
        a, b = (_index(x, n) for x in o.operands)
        return _times(a, b) if name == "arith.muli" else _add(a, b, 1 if name == "arith.addi" else -1)
    raise _No


# ---- emission ---------------------------------------------------------------------------------------------------------
class _Out:
    """Collects ABI ops for one source op; nothing reaches the program before `commit`."""

    def __init__(self, p, names, index):
        self.p, self.names, self.index = p, names, index
        self.new, self.ops, self.made = [], [], {}

    def temp(self, shape, dtype):
        i = 0
        taken = {n for n, *_ in self.new}
        while f"mv_{i}" in self.p.tensors or f"mv_{i}" in taken:
            i += 1
        self.new.append((f"mv_{i}", tuple(shape), dtype))
        return f"mv_{i}"

    def op(self, kind, operands, dst, dtype, **attrs):
        self.ops.append(Op(kind, dict(operands, dst=dst), dict(attrs, output_dtype=dtype),
                           () if self.index is None else (self.index,)))
        return dst

    def move(self, src, dst, dtype, form, **attrs):
        return self.op("movement", {"src": src}, dst, dtype, form=form, **attrs)

    def fill(self, code, dst, dtype):
        return self.op("fill", {}, dst, dtype, value_code=code)

    def value(self, v):
        """Tensor name holding `v`; uniform literals are filled into a fresh intermediate."""
        if v in self.names:
            return self.names[v]
        if v in self.made:
            return self.made[v]
        if _is_const(v) and not hasattr(v.type, "get_shape"):
            t = ir.dtype(v.type)
            self.made[v] = self.fill(_scalar(v), self.temp((), t), t)
            return self.made[v]
        c = 0 if _empty(v) else uniform(v)  # any value refines an undefined one
        if c is None:
            raise _No
        t = ir.dtype(v.type)
        self.made[v] = self.fill(c, self.temp(ir.shape(v.type), t), t)
        return self.made[v]

    def commit(self, result, dst):
        for n, s, t in self.new:
            self.p.add(n, s, t, "intermediate")
        self.p.ops += self.ops
        self.names[result] = dst


def _view(out, src, sshape, dtype, dst, shape, index):
    """dst[i] = src[index(i)], index = one (constant, coefficients over dst dims) per source dim."""
    for (c, co), ext in zip(index, sshape):
        lo = c + sum(min(0, k * (n - 1)) for k, n in zip(co, shape))
        hi = c + sum(max(0, k * (n - 1)) for k, n in zip(co, shape))
        if lo < 0 or hi >= ext:
            raise Decline("a movement reads outside its source", "linalg.generic")
    ss, r = row_major(sshape), len(shape)
    off = sum(c * s for (c, _), s in zip(index, ss))
    st = [sum(co[d] * s for (_, co), s in zip(index, ss)) if shape[d] > 1 else 0 for d in range(r)]
    live = [(n, s) for n, s in zip(shape, st) if n > 1]
    dense = [(n, s) for n, s in zip(shape, row_major(shape)) if n > 1]
    if off == 0 and live == dense and prod(shape) == prod(sshape):
        return out.move(src, dst, dtype, "identity" if tuple(shape) == tuple(sshape) else "reshape")
    if off == 0 and r == len(sshape) and all(sum(map(abs, co)) == 1 and sum(co) == 1 and c == 0 for c, co in index):
        dims = [co.index(1) for _, co in index]          # source dim k is read by result dim dims[k]
        if sorted(dims) == list(range(r)) and all(shape[d] == n for d, n in zip(dims, sshape)):
            return out.move(src, dst, dtype, "permute", perm=[dims.index(d) for d in range(r)])
    if r == len(sshape) and all(k == 0 for d, (_, co) in enumerate(index) for e, k in enumerate(co) if e != d and shape[e] > 1) \
            and all(index[d][1][d] != 0 or shape[d] == 1 for d in range(r)):
        return out.move(src, dst, dtype, "slice", offsets=[c for c, _ in index], sizes=list(shape),
                        strides=[index[d][1][d] if shape[d] > 1 else 1 for d in range(r)])
    lead = r - len(sshape)
    if off == 0 and lead > 0 and not any(st[:lead]) and tuple(shape[lead:]) == tuple(sshape) \
            and [s for s in st[lead:]] == [s if n > 1 else 0 for n, s in zip(sshape, ss)]:
        return out.move(src, dst, dtype, "broadcast")
    # General: gather with positive strides, then reverse, then replicate.
    core = [1 if s == 0 else n for n, s in zip(shape, st)]
    base = off + sum(s * (n - 1) for n, s in zip(core, st) if s < 0)
    flip, rep = any(s < 0 for s in st), core != list(shape)
    cur = out.move(src, out.temp(core, dtype) if flip or rep else dst, dtype, "as_strided", sizes=core,
                   strides=[abs(s) or 1 for s in st], storage_offset=base)
    if flip:
        cur = out.move(cur, out.temp(core, dtype) if rep else dst, dtype, "slice", sizes=core,
                       offsets=[n - 1 if s < 0 else 0 for n, s in zip(core, st)], strides=[-1 if s < 0 else 1 for s in st])
    if rep:
        cur = out.move(cur, dst, dtype, "upsample", scales=[n if s == 0 else 1 for n, s in zip(shape, st)])
    return cur


def _ints(op, key):
    a = ir.attr(op, key)
    if a is None:
        raise _No
    if isinstance(a, IntegerAttr):
        return [int(a.value.data)]
    vals = [int(x) for x in a.get_values()] if hasattr(a, "get_values") else [int(x.value.data) for x in a.data]
    if any(x == _DYNAMIC for x in vals):
        raise Decline(f"dynamic {key} has no static movement", ir.op_name(op))
    return vals


def _reshape(out, src, a, b, dtype, dst):
    return out.move(src, dst, dtype, "identity" if tuple(a) == tuple(b) else "reshape")


def _unreduce(offsets, sizes, strides, small):
    """Check that `small` is `sizes` without some unit dims."""
    if [n for n in sizes if n != 1] != [n for n in small if n != 1]:
        raise _No


def _generic(out, op, dst, shape, dtype):
    maps = [m.data for m in ir.attr(op, "indexing_maps").data if isinstance(m, AffineMapAttr)]
    ins, outs = list(op.inputs), list(op.outputs)
    if len(op.results) != 1 or len(outs) != 1 or len(maps) != len(ins) + 1 or len(op.regions[0].blocks) != 1:
        raise _No
    n = maps[-1].num_dims
    om = [_affine(e, n) for e in maps[-1].results]
    # The result map must be a permutation of all loops: one write per element and no reduction.
    where = [co.index(1) if c == 0 and sorted(co) == [0] * (n - 1) + [1] else -1 for c, co in om]
    if sorted(where) != list(range(n)):
        raise _No
    block = op.regions[0].block
    y = block.last_op.operands[0]
    to_result = lambda f: (f[0], tuple(f[1][d] for d in where))
    if isinstance(y, BlockArgument) and y.owner is block:
        if y.index < len(ins):
            v, m = ins[y.index], maps[y.index]
        else:
            v, m = outs[0], maps[-1]
        if not ir.shape(v.type) and not hasattr(v.type, "get_shape"):   # a captured scalar
            return out.fill(_scalar(v), dst, dtype)
        idx = [_affine(e, n) for e in m.results]
    else:
        o = _owner(y)
        if o is None:
            raise _No
        if ir.op_name(o) == "arith.constant":
            return out.fill(_scalar(y), dst, dtype)
        if ir.op_name(o) != "tensor.extract":
            raise _No
        v, idx = o.operands[0], [_index(x, n) for x in o.operands[1:]]
    if v not in out.names:
        c = 0 if _empty(v) else uniform(v)
        if c is None:
            raise _No
        return out.fill(c, dst, dtype)
    return _view(out, out.value(v), ir.shape(v.type), dtype, dst, shape, [to_result(f) for f in idx])


def _pad(out, op, dst, shape, dtype):
    if len(op.operands) != 1:
        raise Decline("a pad with dynamic extents or no static amounts", "tensor.pad")
    low, high = _ints(op, "static_low"), _ints(op, "static_high")
    if min(low + high, default=0) < 0:
        raise Decline("a pad with negative amounts", "tensor.pad")
    return out.move(out.value(op.operands[0]), dst, dtype, "pad", low=low, high=high, mode="constant",
                    value_code=_scalar(op.regions[0].block.last_op.operands[0]))


def _insert(out, op, dst, shape, dtype):
    if len(op.operands) != 2:
        raise Decline("insert_slice with dynamic geometry", "tensor.insert_slice")
    src, dest = op.operands
    off, sizes, st = (_ints(op, f"static_{k}") for k in ("offsets", "sizes", "strides"))
    if any(o < 0 or o + (n - 1) * s >= d for o, n, s, d in zip(off, sizes, st, shape)) or min(st, default=1) < 1:
        raise Decline("insert_slice leaves its destination", "tensor.insert_slice")
    small = ir.shape(src.type)
    _unreduce(off, sizes, st, small)
    if tuple(sizes) == tuple(shape):
        return _reshape(out, out.value(src), small, shape, dtype, dst)
    s = out.value(src)
    if tuple(small) != tuple(sizes):
        s = _reshape(out, s, small, sizes, dtype, out.temp(sizes, dtype))
    if dest not in out.names and all(k == 1 or n == 1 for k, n in zip(st, sizes)):
        c = 0 if _empty(dest) else uniform(dest)
        if c is not None:
            return out.move(s, dst, dtype, "pad", low=off, high=[d - o - n for d, o, n in zip(shape, off, sizes)],
                            mode="constant", value_code=c)
    return out.op("insert_slice", {"dest": out.value(dest), "src": s}, dst, dtype, offsets=off, strides=st)


def _concat(out, parts, axis, dst, dtype):
    """parts: (tensor name, shape) in order along `axis`."""
    while len(parts) > _MAX_CONCAT:
        merged = []
        for i in range(0, len(parts), _MAX_CONCAT):
            g = parts[i:i + _MAX_CONCAT]
            if len(g) > 1:
                s = list(g[0][1])
                s[axis] = sum(x[1][axis] for x in g)
                g = [(out.op("concat", {f"src{j}": x[0] for j, x in enumerate(g)}, out.temp(s, dtype), dtype, axis=axis), s)]
            merged += g
        parts = merged
    if len(parts) == 1:
        return out.move(parts[0][0], dst, dtype, "identity")
    return out.op("concat", {f"src{j}": x[0] for j, x in enumerate(parts)}, dst, dtype, axis=axis)


def _lower(out, op, dst, shape, dtype):
    n = ir.op_name(op)
    if n in ("arith.constant", "linalg.fill", "tensor.splat"):
        c = uniform(op.results[0])
        if c is None and n != "arith.constant":
            return _view(out, out.value(op.operands[0]), (), dtype, dst, shape, [])
        if c is None:
            raise _No
        return out.fill(c, dst, dtype)
    if n == "linalg.generic":
        return _generic(out, op, dst, shape, dtype)
    if n == "linalg.transpose":
        perm = _ints(op, "permutation")
        return out.move(out.value(op.operands[0]), dst, dtype, "permute", perm=perm)
    if n == "linalg.broadcast":
        new, v = set(_ints(op, "dimensions")), op.operands[0]
        keep = [d for d in range(len(shape)) if d not in new]
        return _view(out, out.value(v), ir.shape(v.type), dtype, dst, shape,
                     [(0, tuple(int(e == d) for e in range(len(shape)))) for d in keep])
    if n in ("linalg.copy", "tensor.cast"):
        v = op.operands[0]
        if ir.shape(v.type) != shape:
            raise _No
        return out.move(out.value(v), dst, dtype, "identity")
    if n in ("tensor.collapse_shape", "tensor.expand_shape", "tensor.reshape"):
        v = op.operands[0]
        return _reshape(out, out.value(v), ir.shape(v.type), shape, dtype, dst)
    if n == "tensor.extract_slice":
        if len(op.operands) != 1:
            raise Decline("extract_slice with dynamic geometry", n)
        v = op.operands[0]
        off, sizes, st = (_ints(op, f"static_{k}") for k in ("offsets", "sizes", "strides"))
        _unreduce(off, sizes, st, shape)
        if tuple(sizes) == tuple(shape):
            return _view(out, out.value(v), ir.shape(v.type), dtype, dst, shape,
                         [(o, tuple(s if e == d else 0 for e in range(len(shape)))) for d, (o, s) in enumerate(zip(off, st))])
        # Rank-reducing: result dims are the kept source dims in order (dropped ones have extent 1).
        index, pos = [], 0
        live = [d for d, m in enumerate(shape) if m > 1]
        for o, m, s in zip(off, sizes, st):
            d = None
            if m > 1:
                d, pos = live[pos], pos + 1
            index.append((o, tuple(s if e == d else 0 for e in range(len(shape)))))
        return _view(out, out.value(v), ir.shape(v.type), dtype, dst, shape, index)
    if n == "tensor.insert_slice":
        return _insert(out, op, dst, shape, dtype)
    if n == "tensor.concat":
        return _concat(out, [(out.value(v), ir.shape(v.type)) for v in op.operands], _ints(op, "dim")[0], dst, dtype)
    if n == "tensor.extract":                 # a scalar is a tensor of rank 0
        v, index = op.operands[0], [_index(x, 0) for x in op.operands[1:]]
        return _view(out, out.value(v), ir.shape(v.type), dtype, dst, shape, index)
    if n == "tensor.from_elements":
        if len(op.operands) == 1:
            return _reshape(out, out.value(op.operands[0]), (), shape, dtype, dst)
        parts = [(_reshape(out, out.value(v), (), (1,), dtype, out.temp((1,), dtype)), (1,)) for v in op.operands]
        flat = len(shape) == 1
        cat = _concat(out, parts, 0, dst if flat else out.temp((len(parts),), dtype), dtype)
        return cat if flat else _reshape(out, cat, (len(parts),), shape, dtype, dst)
    if n == "tensor.pad":
        return _pad(out, op, dst, shape, dtype)
    raise _No


def movement_op(p: Program, op: Operation, names: dict, dst: str | None = None, index: int | None = None) -> bool:
    """See the module docstring."""
    if len(op.results) != 1:
        return False
    r = op.results[0]
    shape, dtype = ir.shape(r.type), ir.dtype(r.type)
    if not hasattr(r.type, "get_shape") and ir.op_name(op) != "tensor.extract" or any(d < 1 for d in shape) or dtype not in DTYPE_BYTES:
        return False
    if any(hasattr(v.type, "get_shape") and ir.dtype(v.type) != dtype for v in _data_operands(op)):
        return False
    out = _Out(p, names, index)
    try:
        name = dst if dst is not None else out.temp(shape, dtype)
        _lower(out, op, name, shape, dtype)
    except _No:
        return False
    out.commit(r, name)
    return True


def _data_operands(op):
    """Tensor operands whose values move (an unread generic input may have any type)."""
    n = ir.op_name(op)
    if n in ("tensor.reshape", "tensor.extract"):
        return op.operands[:1]
    if n != "linalg.generic":
        return op.operands
    y = op.regions[0].block.last_op.operands[0]
    if isinstance(y, BlockArgument) and y.owner is op.regions[0].block:
        return [op.operands[y.index]]
    o = _owner(y)
    return [o.operands[0]] if o is not None and ir.op_name(o) == "tensor.extract" else []


_NAMED = {"tensor.empty", "arith.constant", "linalg.fill", "tensor.splat", "linalg.transpose", "linalg.broadcast",
          "linalg.copy", "tensor.cast", "tensor.collapse_shape", "tensor.expand_shape", "tensor.reshape",
          "tensor.extract_slice", "tensor.insert_slice", "tensor.concat"}


def is_movement(op: Operation) -> bool:
    """Structure only, never raises: `op` yields values it reads, or literals, unchanged.

    Whether the ABI can state the movement (literal bits, bounds, geometry) is decided later by `movement_op`."""
    n = ir.op_name(op)
    if n in _NAMED:
        return all(ir.dtype(v.type) == ir.dtype(op.results[0].type) for v in _data_operands(op)
                   if hasattr(v.type, "get_shape")) if op.results else False
    if n not in ("linalg.generic", "tensor.pad") or len(op.results) != 1 or len(op.regions[0].blocks) != 1:
        return False
    block = op.regions[0].block
    if len(block.last_op.operands) != 1:
        return False
    y = block.last_op.operands[0]
    if n == "tensor.pad":
        return _is_const(y)
    if n == "linalg.generic" and any("reduction" in str(i) for i in ir.attr(op, "iterator_types").data):
        return False
    if (isinstance(y, BlockArgument) and y.owner is block) or _is_const(y):
        return all(ir.dtype(v.type) == ir.dtype(op.results[0].type) for v in _data_operands(op))
    o = _owner(y)
    return o is not None and ir.op_name(o) == "tensor.extract"


def match(func, text) -> Program | None:
    """The complete program moves values. Every direct op is classified before anything is converted, so a program
    with arithmetic returns None (another matcher owns it) and only pure movement can raise Decline."""
    ops, rets = ir.body_ops(func), ir.returned(func)
    if not all(is_movement(o) or ir.op_name(o) in ("tensor.extract", "tensor.from_elements") for o in ops):
        return None
    if not rets or any(not hasattr(v.type, "get_shape") for v in rets):
        return None
    args = list(func.body.block.args)
    if any(ir.dtype(v.type) not in DTYPE_BYTES for v in args + list(rets)):
        return None
    live, todo = set(), list(rets)
    while todo:
        o = _owner(todo.pop())
        if o is None or o in live:
            continue
        live.add(o)
        todo += list(o.operands) + [x for g in o.regions for i in g.walk() for x in i.operands if _owner(x) in ops]
    p, names = Program("linalg", source_text=text), {}
    for a in args:
        names[a] = p.add(ir.arg_name(a), ir.shape(a.type), ir.dtype(a.type), "input").name
    results = []
    for j, v in enumerate(rets):
        n = f"Y{j}"
        while n in p.tensors:
            n += "_"
        results.append(p.add(n, ir.shape(v.type), ir.dtype(v.type), "output").name)
    direct = {}   # a value returned once and read by nobody else is written straight to its result
    for v, n in zip(rets, results):
        if _owner(v) is not None and len(list(v.uses)) == 1:
            direct[v] = n
    for i, o in enumerate(ops):
        if o not in live or ir.op_name(o) == "tensor.empty":
            continue
        # Literals are filled where they are used, unless they are results themselves.
        if len(o.results) == 1 and hasattr(o.results[0].type, "get_shape"):
            if o.results[0] not in direct and ir.op_name(o) in ("arith.constant", "linalg.fill", "tensor.splat") \
                    and uniform(o.results[0]) is not None:
                continue
        elif ir.op_name(o) == "arith.constant":
            continue
        if not movement_op(p, o, names, direct.get(o.results[0]) if o.results else None, i):
            return None
    for v, n in zip(rets, results):
        if v in direct:
            continue
        if v in names:
            p.ops.append(Op("movement", {"src": names[v], "dst": n}, {"form": "identity", "output_dtype": ir.dtype(v.type)}))
            continue
        c = 0 if _empty(v) else uniform(v)
        if c is None:
            return None
        p.ops.append(Op("fill", {"dst": n}, {"value_code": c, "output_dtype": ir.dtype(v.type)}))
    p.outputs = results
    publish_in_order(p)
    return p
