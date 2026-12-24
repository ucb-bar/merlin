"""Storage planning: kernel temporaries that are never live together share the bytes of one arena.

Time is the sequence of top-level nodes of the kernel, cut into epochs by the top-level fences. A temporary is live
from the epoch of its first reference to the epoch of its last one. The device orders none of its DRAM accesses
between queues, so two temporaries may share bytes only when a fence completes every access of the first tenant
before any access of the second: exactly when their epoch intervals are disjoint. Where one more fence separates
enough storage it is inserted; no other command is added or removed.

A temporary whose first reference reads it takes its contents from outside this call and keeps its own storage.
"""
from __future__ import annotations

from bisect import bisect_left
import bisect
import heapq
from collections import namedtuple
from dataclasses import dataclass, field, replace

from . import isa
from .ctx import Tensor
from .kir import Expr, Fence, Global, Kernel, LoadScalar, Loop, Rocc, Task, _Printer

ALIGN = 64
LOADS = tuple(isa.LOAD_FUNCT.values())
Span = namedtuple("Span", "name size first last")   # inclusive; top-level node indices, or epochs
WORTH = 2048            # bytes one inserted fence has to save
MOST = 16               # inserted fences per kernel, beyond one for each fence the schedule already has


@dataclass
class Plan:
    before: int                                     # writable bytes
    after: int
    bound: int                                      # largest sum of simultaneously live sizes, plus what is kept
    offsets: dict = field(default_factory=dict)     # temporary -> byte offset in the arena
    kept: dict = field(default_factory=dict)        # temporary -> why it has its own storage
    unused: list = field(default_factory=list)      # temporaries nothing references, dropped
    fences: int = 0                                 # inserted fences


# ---- references ------------------------------------------------------------------------------------------------
def _name(e):
    base = getattr(e, "base", None)
    return base[1] if base is not None and base[0] == "glob" else None


class _Seen(dict):
    """Printer bases that remember which globals were asked for."""

    def __init__(self):
        super().__init__()
        self.names = set()

    def __missing__(self, key):
        if key[0] == "glob":
            self.names.add(key[1])
        return "%base"


class _Any(dict):
    def __missing__(self, key):
        return "%outer"


def _printed(kernel, node):
    """Globals the text of a host node addresses."""
    trial = _Printer(kernel, 0)
    trial.bases = _Seen()
    node.print_llvm(trial, _Any())
    return trial.bases.names


def _rebased(x, move, found=None):
    """x with every tensor address inside passed through `move`; containers and lazy accesses are rebuilt."""
    if isinstance(x, Expr):
        if found is not None and _name(x) is not None:
            found.add(_name(x))
        return move(x)
    if isinstance(x, Tensor):
        return replace(x, base=_rebased(x.base, move, found))
    if isinstance(getattr(x, "tensor", None), Tensor):
        return replace(x, tensor=_rebased(x.tensor, move, found))
    if type(x) in (list, tuple):
        return type(x)(_rebased(y, move, found) for y in x)
    if type(x) is dict:
        return {k: _rebased(y, move, found) for k, y in x.items()}
    return x


def _host_fields(node, move, found=None):
    return {k: _rebased(v, move, found) for k, v in vars(node).items()}


def _references(kernel, body, everything, stuck):
    """(global, reads, writes) in program order; one pass over a loop body is its first iteration."""
    for x in body:
        if isinstance(x, Loop):
            yield from _references(kernel, x.body, everything, stuck)
        elif isinstance(x, Rocc):
            a, b = _name(x.rs1), _name(x.rs2)
            if a is not None and x.funct in LOADS:
                yield a, True, False
            elif a is not None and x.funct == isa.MVOUT:
                yield a, False, True
            elif a is not None:
                stuck[a] = f"address used by command {x.funct}"
            if b is not None:
                stuck[b] = f"address used by command {x.funct}"
        elif isinstance(x, LoadScalar):
            if _name(x.addr) is not None:
                yield _name(x.addr), True, False
        elif hasattr(x, "print_llvm"):
            reach, text = set(), _printed(kernel, x)
            _host_fields(x, lambda e: e, reach)
            for n in text - reach:
                stuck[n] = f"address inside {type(x).__name__} that cannot be rewritten"
            refs = getattr(x, "refs", None)
            if refs is None:    # unknown: it may touch every temporary, in any order
                for n in everything:
                    yield n, n in text, n in text
                continue
            modes = {}
            for key, mode in refs:
                if key is not None and key[0] == "glob":
                    modes.setdefault(key[1], []).append(mode)
            for n in text - set(modes):
                modes[n] = ["r", "w"]
            for n, m in modes.items():
                yield n, "r" in m, "w" in m
        elif not isinstance(x, (Fence, Task)):
            for n in everything:
                stuck[n] = f"unknown node {type(x).__name__}"


# ---- placement -------------------------------------------------------------------------------------------------
def _place(spans, key):
    """First fit at aligned offsets in the given order: ({name: offset}, bytes)."""
    placed, top = [], 0
    offsets = {}
    for s in sorted(spans, key=key):
        busy = sorted((o, e) for o, e, t in placed if t.first <= s.last and s.first <= t.last)
        at = 0
        for o, e in busy:
            if at + s.size <= o:
                break
            at = max(at, -(-e // ALIGN) * ALIGN)
        placed.append((at, at + s.size, s))
        offsets[s.name] = at
        top = max(top, at + s.size)
    return offsets, top


def _bound(spans):
    """The largest total size live in one epoch."""
    steps = {}
    for s in spans:
        steps[s.first] = steps.get(s.first, 0) + s.size
        steps[s.last + 1] = steps.get(s.last + 1, 0) - s.size
    live = most = 0
    for t in sorted(steps):
        live += steps[t]
        most = max(most, live)
    return most


ORDERS = (lambda s: (-s.size, s.first), lambda s: (s.first, -s.size), lambda s: (s.first - s.last, -s.size),
          lambda s: (-s.size * (s.last - s.first + 1), s.first))


def spans_of(kernel: Kernel):
    """(first and last top-level node of every temporary, {temporary: why it must not share})."""
    sizes = {g.name: g.size for g in kernel.globals.values() if g.data is None}
    first, last, stuck, touched = {}, {}, {}, set()
    for i, node in enumerate(kernel.body):
        for n, reads, writes in _references(kernel, [node], sizes, stuck):
            if n not in sizes:
                continue
            first.setdefault(n, i)
            last[n] = i
            if (reads or writes) and n not in touched:
                touched.add(n)
                if reads:
                    stuck.setdefault(n, "read before it is written")
    return [Span(n, sizes[n], first[n], last[n]) for n in sizes if n in first], stuck


def _epochs(spans, fences):
    """The spans in epochs; a fence at position p completes everything before node p."""
    return [s._replace(first=bisect_left(fences, s.first + 1), last=bisect_left(fences, s.last + 1)) for s in spans]


def _more_fences(kernel, spans, fences):
    """Positions of inserted fences: split the fullest epoch where that helps most, while the fences are worth it.

    An epoch is a pair of fence positions; a cut changes only the epoch it falls in.
    """
    ends = sorted({s.last + 1 for s in spans})
    # a preload completes with its compute: a fence between the two would never finish
    ends = [p for p in ends if p < len(kernel.body) and not (isinstance(kernel.body[p - 1], Rocc)
                                                             and kernel.body[p - 1].funct == isa.PRELOAD)]
    if not spans:
        return []

    def epoch(low, high, among):
        inside = [s for s in among if s.first < high and s.last >= low]
        return -sum(s.size for s in inside), low, high, inside
    walls = [0, *fences, len(kernel.body)]
    order = sorted(spans, key=lambda s: s.first)
    heap, live, at = [], [], 0
    for low, high in zip(walls, walls[1:]):
        while at < len(order) and order[at].first < high:
            live.append(order[at])
            at += 1
        live = [s for s in live if s.last >= low]
        heap.append(epoch(low, high, live))
    heapq.heapify(heap)
    start = -heap[0][0]
    new, best = [], (0, 0, start)
    free = len(fences)  # equal blocks of a long program must all be split before the peak drops: do not charge each
    while len(new) < MOST + free:
        full, low, high, inside = heap[0]
        cuts = ends[bisect.bisect_right(ends, low):bisect.bisect_left(ends, high)]
        if not cuts:
            break

        def fuller(p):
            return max(sum(s.size for s in inside if s.first < p), sum(s.size for s in inside if s.last >= p))
        cut = min(cuts, key=fuller)
        if fuller(cut) >= -full:
            break
        heapq.heapreplace(heap, epoch(low, cut, inside))
        heapq.heappush(heap, epoch(cut, high, inside))
        new.append(cut)
        saved = start + heap[0][0]
        gain = saved - WORTH * max(0, len(new) - free) if saved >= WORTH else 0
        if gain > best[0]:
            best = gain, len(new), -heap[0][0]
    chosen, peak = sorted(new[:best[1]]), best[2]
    for p in list(chosen):      # a cut that later cuts made useless: the epochs it separates fit together
        now = sorted(set(walls + chosen))
        i = now.index(p)
        if sum(s.size for s in spans if s.first < now[i + 1] and s.last >= now[i - 1]) <= peak:
            chosen.remove(p)
    return chosen


def plan(kernel: Kernel, insert=True) -> Plan:
    """Move the temporaries of a finished kernel into one arena. Call once, after Kernel.unroll and before
    anything counts or prints the kernel's instructions; no temporary may be created afterwards.

    insert: whether a few top-level fences may be added where they save storage."""
    sizes = {g.name: g.size for g in kernel.globals.values() if g.data is None}
    before = sum(sizes.values())
    spans, stuck = spans_of(kernel)
    used = {s.name for s in spans} | set(stuck)
    free = [s for s in spans if s.name not in stuck]
    fences = [i for i, x in enumerate(kernel.body) if isinstance(x, Fence)]
    extra = _more_fences(kernel, free, fences) if insert else []
    free = _epochs(free, sorted(fences + extra))
    offsets, top = min((_place(free, o) for o in ORDERS), key=lambda r: r[1]) if free else ({}, 0)
    own = sum(sizes[n] for n in stuck if n in sizes)
    if len(free) < 2 or top >= sum(s.size for s in free):       # nothing to share: keep the program as it is
        offsets, top, extra = {}, sum(s.size for s in free), []
    result = Plan(before, top + own, _bound(free) + own, offsets, {n: w for n, w in stuck.items() if n in sizes},
                  [n for n in sizes if n not in used], len(extra))
    for p in reversed(extra):
        kernel.body.insert(p, Fence())
    for n in [*offsets, *result.unused]:
        del kernel.globals[n]
    if not offsets:
        return result
    arena = "arena"
    while arena in kernel.globals:
        arena += "_"
    kernel.globals[arena] = Global(arena, top, None)

    def move(e):
        at = offsets.get(_name(e))
        return e if at is None else Expr(e.const + at, e.terms, ("glob", arena))
    done = set()

    def rewrite(body):
        for x in body:
            if id(x) in done:
                continue
            done.add(id(x))
            if isinstance(x, Loop):
                rewrite(x.body)
            elif isinstance(x, Rocc):
                x.rs1 = move(x.rs1)
            elif isinstance(x, LoadScalar):
                x.addr = move(x.addr)
            elif hasattr(x, "print_llvm"):
                for k, v in _host_fields(x, move).items():
                    setattr(x, k, v)
                if getattr(x, "refs", None):
                    x.refs = [(("glob", arena) if key and key[0] == "glob" and key[1] in offsets else key, how)
                              for key, how in x.refs]
    rewrite(kernel.body)
    return result
