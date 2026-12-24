"""Matrix contractions: resident/plain matmul + commit, batched, attention and the reusable emitter."""
from __future__ import annotations

from ..mesh_engine import Engine, matmul_job
from ..program import Decline, prod
from ..readout import Readout, Seed, parse_epilogue
from ..registry import lowers


def emit_matmul(cx, A, a_stride, W, w_stride, m, k, n, seed=None, exits=(), w_transposed=False,
                batch=1, a_batch=0):
    """Emit  Y[m,n] = seed + A[m,k] @ W[k,n]  for int8 A and W, then every Exit of the result.

    A, W          Aff DRAM addresses (`buf.at(off)`; off may hold enclosing loop variables).
    a_stride      bytes between rows of A (0 replays one row); w_stride: bytes between rows of W as stored.
    w_transposed  W is stored as [n, k] (its rows are columns of the contraction).
    seed          readout.Seed: i32, one [n] row for every m (stride 0) or a whole [m, n] tensor; or None.
    exits         readout.Exit list, all stores of the same finished accumulator (a pooled one must be alone).
    batch         repeats with the same W: A advances by a_batch bytes, seed and exits by m rows.
    The call issues every config it needs, may use the whole local memory and leaves config_ex at its default.
    It does not fence: `cx.k.fence()` first if it reads DRAM written by an earlier store of the same op.
    Raises Decline before emitting anything.
    """
    Engine(cx, W, w_stride, k, n, [matmul_job(A, a_stride, m, k, seed, exits, batch, a_batch)], w_transposed).run()


def bias_seed(cx, name, points: int, n: int) -> Seed:
    """The ABI's bias operand ([N], repeated over the points) or a whole [points, N] i32 seed."""
    t = cx.tensor(name)
    if t.dtype != "i32":
        raise Decline(f"bias of type {t.dtype} is not in the accumulator's type", "bias_add")
    if t.size == n:
        return Seed(cx.buf(name).at(0), 0)
    if t.size == points * n and t.shape[-1] == n:
        return Seed(cx.buf(name).at(0), n * 4)
    raise Decline(f"bias shape {t.shape} does not match {n} output columns", "bias_add")


def need_i8(cx, *names):
    for name in names:
        if cx.tensor(name).dtype != "i8":
            raise Decline(f"mesh operand {name} is {cx.tensor(name).dtype}, not i8", "matmul")


def check_result(cx, name, r: Readout, points: int, n: int):
    t = cx.tensor(name)
    if r.pool:
        points = points // prod(r.pool.dims) * prod(r.pool.out)
    if t.dtype != r.dtype or t.size != points * n or t.shape[-1] != n:
        raise Decline(f"result {name}: {t.shape} {t.dtype} is not [{points}, {n}] {r.dtype}", "commit")


def resolve(cx, name: str) -> str:
    """Resident handle -> the packed tensor."""
    packed = {o.dst: o.operands["src"] for o in cx.p.ops if o.kind == "res_pack"}
    while name in packed:
        name = packed[name]
    return name


@lowers("res_pack", "evict", "fence")
def _bookkeeping(cx, op):
    pass  # residency is realized inside the contractions which consume the handle


@lowers("matmul", "matmul_resident")
def _matmul(cx, op):
    """Accumulation is emitted with its commits, where the bias and every readout are known."""
    users = cx.consumers(op.dst)
    if not users or any(cx.p.ops[u].kind != "commit" for u in users):
        raise Decline("an accumulator handle must be read by commits only", op.kind)


@lowers("commit")
def _commit(cx, op):
    """Lower this commit, together with every later one that can share its accumulator or its resident weights."""
    ops, producer = cx.p.ops, {o.operands["dst"]: i for i, o in enumerate(cx.p.ops) if "dst" in o.operands}
    mats = {o.dst: o for o in ops if o.kind in ("matmul", "matmul_resident")}
    if op.operands["src"] not in mats:
        raise Decline("commit of a value that is not a contraction", "commit")
    weight = resolve(cx, mats[op.operands["src"]].operands["rhs"])
    ready = lambda name: producer.get(name, -1) < cx.index
    jobs = {}
    for i in range(cx.index, len(ops)):
        c = ops[i]
        if i in cx.skip or c.kind != "commit" or c.operands["src"] not in mats:
            continue
        mat, bias = mats[c.operands["src"]], c.operands.get("bias")
        if resolve(cx, mat.operands["rhs"]) != weight:
            continue
        if i != cx.index and not (ready(mat.operands["lhs"]) and (bias is None or ready(bias))):
            continue
        a = mat.operands["lhs"]
        need_i8(cx, a, weight)
        if len(cx.tensor(a).shape) != 2 or len(cx.tensor(weight).shape) != 2:
            raise Decline("matmul operands must be matrices", "matmul")
        (m, kk), (kw, n) = cx.tensor(a).shape, cx.tensor(weight).shape
        if kk != kw:
            raise Decline(f"contraction extents differ: {kk} and {kw}", "matmul")
        r = parse_epilogue(c.attrs, m, n)
        if r.bias != (bias is not None):
            raise Decline("bias operand and bias stage disagree", "bias_add")
        check_result(cx, c.dst, r, m, n)
        key = (a, bias if r.bias else None, i if r.pool else None)
        job = jobs.setdefault(key, (m, kk, n, bias_seed(cx, bias, m, n) if r.bias else None, []))
        job[4].append(r.exit(cx.buf(c.dst).at(0), n * (4 if r.dtype == "i32" else 1)))
        cx.skip.add(i)
    built = [matmul_job(cx.buf(a).at(0), kk, m, kk, seed, exits) for (a, _, _), (m, kk, n, seed, exits) in jobs.items()]
    Engine(cx, cx.buf(weight).at(0), n, kk, n, built).run()


def _whole(cx, op, a, w, transposed=False):
    """A contraction with its own destination and no accumulator handle."""
    need_i8(cx, a, w)
    (m, kk), ws = cx.tensor(a).shape, cx.tensor(w).shape
    kw, n = ws[::-1] if transposed else ws
    if kk != kw:
        raise Decline(f"contraction extents differ: {kk} and {kw}", op.kind)
    r = parse_epilogue(op.attrs, m, n)
    check_result(cx, op.dst, r, m, n)
    seed = bias_seed(cx, op.operands["bias"], m, n) if r.bias else None
    emit_matmul(cx, cx.buf(a).at(0), kk, cx.buf(w).at(0), ws[1], m, kk, n, seed,
                [r.exit(cx.buf(op.dst).at(0), n * (4 if r.dtype == "i32" else 1))], w_transposed=transposed)


@lowers("attention_qk")
def _attention_qk(cx, op):
    _whole(cx, op, op.operands["q"], op.operands["k"], transposed=True)


@lowers("attention_pv")
def _attention_pv(cx, op):
    _whole(cx, op, op.operands["p"], op.operands["v"])


@lowers("batched_matmul")
def _batched(cx, op):
    a, w = op.operands["a"], op.operands["w"]
    need_i8(cx, a, w)
    sa, sw, sy = cx.tensor(a).shape, cx.tensor(w).shape, cx.tensor(op.dst).shape
    if not (len(sa) == len(sw) == len(sy) >= 3 and sa[:-2] == sw[:-2] == sy[:-2]) or sa[-1] != sw[-2]:
        raise Decline("batched operands need one identical batch prefix", op.kind)
    b, (m, kk), n = prod(sa[:-2]), sa[-2:], sw[-1]
    r = parse_epilogue(op.attrs, m, n)
    if r.bias or r.pool:
        raise Decline("a batched contraction has no bias or pooling operand", op.kind)
    check_result(cx, op.dst, r, b * m, n)
    width = 4 if r.dtype == "i32" else 1
    with cx.k.loop(b) as i:
        cx.k.fence()
        emit_matmul(cx, cx.buf(a).at(i * (m * kk)), kk, cx.buf(w).at(i * (kk * n)), n, m, kk, n, None,
                    [r.exit(cx.buf(op.dst).at(i * (m * n * width)), n * width)])


@lowers("k_chain")
def _k_chain(cx, op):
    raise Decline("the chained operand is a 32-bit accumulator value and mesh operands are 8-bit", "k_chain")
