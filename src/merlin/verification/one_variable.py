"""Functions of one number, such as rounding, clipping or a rescale, compared by trying every number that they can get.

Compilers write these in many ways, and no list of rules covers them all. But between two sums, a program usually
computes each value from a single number. So every such part of a graph is cut out as a function, evaluated on its whole
range (all 2**32 floats if need be), and named after the first function that gave the same results. The Lean judge
checks that the graph really contains the function, and that its argument stays in the range that was tried.
"""

import fcntl
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from inspect import getsource
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from merlin.verification import terms
from merlin.verification.terms import MEANING, Term, signed

PLAIN = ("add", "mul", "wrap", "low")  # the judge has rules of its own for these
LOWEST = (*PLAIN, "and", "or", "xor", "ite")  # right in 64 bits, whatever bits were lost before
CHUNK, SMALL, LARGE, HALF = 1 << 15, 1 << 24, 1 << 32, 1 << 31  # numbers in one step, in one process, at most
WORKERS = 8
FEW, FLOATS = 1 << 14, (0, 0x3F000000, 0x42FE0000, 0x4B000000, 0x7F800000)  # a few numbers around these floats, to compare first


@dataclass(frozen=True)
class Seen:
    """What a function gave: a digest of its results, its bounds, and ``a, b`` if every result is ``a * x + b``."""

    digest: str
    least: int
    most: int
    line: tuple | None


def bound(op, args, limits):
    """The least and the most that a node can be, from the ``limits`` of what it reads."""
    r = [limits[a.at] if isinstance(a, Term) else (a, a) for a in args if isinstance(a, (Term, int))]
    half = 1 << args[0] - 1 if op in ("input", "wrap", "low", "call") else 0
    if op == "add":
        return r[0][0] + r[1][0], r[0][1] + r[1][1]
    if op == "mul":
        ends = [x * y for x in r[0] for y in r[1]]
        return min(ends), max(ends)
    if op == "wrap":
        return r[1] if -half <= r[1][0] and r[1][1] < half else (-half, half - 1)
    if op == "low":
        return r[1] if 0 <= r[1][0] and r[1][1] < 2 * half else (0, 2 * half - 1)
    if op == "shr":
        return r[1][0] >> args[0], r[1][1] >> args[0]
    if op in ("max", "min"):
        pick = max if op == "max" else min
        return pick(r[0][0], r[1][0]), pick(r[0][1], r[1][1])
    if op == "ite":
        return min(r[1][0], r[2][0]), max(r[1][1], r[2][1])
    return (0, 1) if op in ("lt", "eq", "test") else (-half, half - 1) if half else (-(1 << 63), (1 << 63) - 1)


def bounds(graph):
    """The least and the most that each node can be."""
    limits = []
    for op, args in graph.nodes:
        limits.append(bound(op, args, limits))
    return limits


class Functions:
    """What functions gave, by their text. The large ones are also kept in a file, for the next time."""

    def __init__(self, file=None):
        self.file, self.store = file and Path(file), {}
        if self.file:
            self.file.parent.mkdir(parents=True, exist_ok=True)

    def cut(self, graph, outputs, far=False):
        """{node: (function, leaf node, the function's nodes)} and the list of functions [(text, lo, hi, Seen, name)].

        A function with many inputs is tried on a few first, and on all of them if another function gave the same.
        Functions start at the nearest product, so that the same ones appear in many programs. ``far`` makes them as large
        as possible, up to the sum or wrap that follows."""
        few = self._cut(graph, outputs, far, lambda *f: self.tried(*f) if f[2] - f[1] < SMALL else self.few(*f))[1]
        alike = Counter((seen.digest, low, high) for _, low, high, seen, _ in few if seen)
        worth = {(text, low, high) for text, low, high, seen, _ in few if seen and (high - low < SMALL or alike[seen.digest, low, high] > 1)}
        return self._cut(graph, outputs, far, lambda *f: self.tried(*f) if f[:3] in worth or f[2] - f[1] < SMALL else None)

    def _cut(self, graph, outputs, far, tried):
        nodes, needed, limits = graph.nodes, graph.under(outputs), bounds(graph)
        up, depth, inner = {}, {}, set()  # each node's only way in: the nearest node that all its inputs pass through
        for at in needed:
            above = [a.at for a in nodes[at][1] if isinstance(a, Term)]
            here = above[0] if above else None
            for other in above[1:]:
                while here != other and here is not None and other is not None:
                    if depth[here] >= depth[other]:
                        here = up[here]
                    else:
                        other = up[other]
                here = here if here == other else None
            up[at], depth[at] = here, 0 if here is None else depth[here] + 1
        found, functions, names, texts = {}, [], {}, {}
        todo = [t.at for t in outputs if isinstance(t, Term)] + [a.at for at in needed if up[at] is None for a in nodes[at][1] if isinstance(a, Term)]
        while todo:
            at = todo.pop()
            if at in inner or up[at] is None:
                continue
            inner.add(at)
            plain = nodes[at][0] in PLAIN
            if not plain or far:
                leaf = self.leaf(nodes, up, limits, at, far)
                body = self.body(nodes, leaf, at)
                plain = plain and (limits[leaf][1] - limits[leaf][0] >= SMALL or all(nodes[n][0] in PLAIN for n in body))
            if plain:
                todo += [a.at for a in nodes[at][1] if isinstance(a, Term)]
                continue
            place = {leaf: 0, **{n: i for i, n in enumerate(body, 1)}}
            text = "\n".join(" ".join([nodes[n][0], *(f"#{place[a.at]}" if isinstance(a, Term) else str(a) for a in nodes[n][1])]) for n in body)
            low, high = limits[leaf]
            low, high = -(1 << max(-low - 1, 0).bit_length()) if low < 0 else 0, (1 << max(high, 0).bit_length()) - 1
            if (text, low, high) not in texts:
                inside = {leaf: (low, high)}  # the result is kept for this range, so it may not rest on a smaller one
                for n in body:
                    inside[n] = bound(*nodes[n], inside)
                steps = [(nodes[n][0], [place[a.at] if isinstance(a, Term) else (a,) for a in nodes[n][1]], self.fits(nodes[n], inside)) for n in body]
                able = high - low < LARGE and in_64(inside[at]) and all(self.able(nodes, inside, nodes[n]) for n in body)
                seen = tried(text, low, high, steps) if able else None
                texts[text, low, high] = None if seen is None else len(functions)
                if seen:
                    name = names.setdefault((seen.digest, low, high), len(functions))
                    functions.append((text, low, high, seen, name))
            if texts[text, low, high] is None:  # too large to try: the judge goes on by itself
                todo += [a.at for a in nodes[at][1] if isinstance(a, Term)]
            else:
                found[at] = texts[text, low, high], leaf, body
                todo.append(leaf)
        return found, functions

    @staticmethod
    def leaf(nodes, up, limits, at, far):
        """The number to see the node as a function of: the farthest one if it has few values, otherwise the nearest product,
        or for ``far`` the farthest one that can be tried on all its values."""
        way = [up[at]]
        while up[way[-1]] is not None:
            way.append(up[way[-1]])
        size = lambda n: limits[n][1] - limits[n][0]  # noqa: E731
        if far or size(way[-1]) < SMALL:
            return next((n for n in reversed(way) if size(n) < LARGE), way[-1])
        return next((n for n in way if nodes[n][0] == "call" and nodes[n][1][1] in ("mul", "div")), way[-1])

    @staticmethod
    def fits(node, limits):
        """Whether a wrap changes nothing, or whether everything that another operation reads has 32 bits."""
        op, args = node
        read = [limits[a.at] if isinstance(a, Term) else (a, a) for a in (args[1:] if op in ("wrap", "low", "shr") else args) if isinstance(a, (Term, int))]
        half = (1 << args[0]) if op == "low" else (1 << args[0] - 1) if op == "wrap" else HALF
        return all((0 if op == "low" else -half) <= r[0] and r[1] < half for r in read)

    @staticmethod
    def able(nodes, limits, node):
        """Whether 64 bits are enough to evaluate a node: it reads numbers that fit, or their lowest bits are all it needs."""
        op, args = node
        unsigned = lambda n: op in ("lt", "eq", "shr") and nodes[n][0] == "low" and nodes[n][1][0] == 64  # noqa: E731
        above = [unsigned(a.at) for a in args if isinstance(a, Term)]
        return op in LOWEST or all(in_64(limits[a.at]) or unsigned(a.at) if isinstance(a, Term) else in_64((a, a)) or any(above) for a in args if isinstance(a, (Term, int)))

    @staticmethod
    def body(nodes, leaf, at):
        todo, seen = [at], {leaf}
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo += [a.at for a in nodes[n][1] if isinstance(a, Term)]
        return sorted(seen - {leaf})

    def few(self, text, low, high, steps):
        starts = [max(low, min(high + 1 - 2 * FEW, sign + at - FEW)) for sign in (0, -HALF) for at in FLOATS]
        parts = [evaluate(steps, start, start + 2 * FEW) for start in starts]
        return Seen(join(parts).digest, 0, 0, None)

    def tried(self, text, low, high, steps):
        key = hashlib.sha256(f"{RULES}\n{low} {high}\n{text}".encode()).hexdigest()
        if key in self.store:
            return self.store[key]
        parts = [(steps, start, min(start + SMALL, high + 1)) for start in range(low, high + 1, SMALL)]
        if len(parts) == 1 or not self.file:
            self.store[key] = join([evaluate(*part) for part in parts])
            return self.store[key]
        with open(self.file, "a+") as kept:
            fcntl.flock(kept, fcntl.LOCK_EX)  # another process may be trying the same function
            kept.seek(0)
            self.store |= {k: Seen(digest, least, most, line and tuple(line)) for k, digest, least, most, line in map(json.loads, kept)}
            if key not in self.store:
                with ProcessPoolExecutor(WORKERS, get_context("spawn")) as pool:
                    seen = self.store[key] = join(list(pool.map(evaluate, *zip(*parts))))
                kept.write(json.dumps([key, seen.digest, seen.least, seen.most, seen.line]) + "\n")
        return self.store[key]


def in_64(limits):
    return -HALF * LARGE <= limits[0] and limits[1] < HALF * LARGE


def join(parts):
    digest = hashlib.sha256("".join(p.digest for p in parts).encode()).hexdigest()
    return Seen(digest, min(p.least for p in parts), max(p.most for p in parts), parts[0].line if len({p.line for p in parts}) == 1 else None)


def evaluate(steps, start, stop):
    """What a function gives for the numbers from ``start`` to ``stop``."""
    last, digest, least, most, line = {}, hashlib.blake2b(), [], [], None
    for i, (_, args, _) in enumerate(steps, 1):
        last |= {a: i for a in args if isinstance(a, int)}
    for at in range(start, stop, CHUNK):
        x = np.arange(at, min(at + CHUNK, stop))
        y = results(steps, last, x)
        least.append(int(y.min()))
        most.append(int(y.max()))
        y = y.astype(np.min_scalar_type(min(least[-1], -most[-1] - 1)))
        digest.update(y.dtype.str.encode())
        digest.update(y)
        if at == start:
            slope = int(y[1]) - int(y[0]) if len(y) > 1 else 0
            line = slope, int(y[0]) - slope * start
        ends = [n * line[0] + line[1] for n in (at, int(x[-1]))] if line else [LARGE * LARGE]
        line = line if all(in_64((n, n)) for n in ends) and np.array_equal(y, x * line[0] + line[1]) else None  # y holds the same numbers in fewer bits
    return Seen(digest.hexdigest(), min(least), max(most), line)


def results(steps, last, x):
    values = [x.astype(np.int32) if -HALF <= x[0] and x[-1] < HALF else x]
    for i, (op, args, fits) in enumerate(steps, 1):
        given = [values[a] if isinstance(a, int) else a[0] for a in args]
        if op in LOWEST:
            given = [signed(g, 64) if not isinstance(g, np.ndarray) else g.view(np.int64) if g.dtype == np.uint64 else g for g in given]
        if op in ("wrap", "low") and fits:  # the number is in range already
            found = given[1]
        elif op == "low" and args[0] == (64,):
            found = given[1].astype(np.int64).view(np.uint64)
        else:
            if op not in ("call", "test"):  # numbers of 32 bits are only for speed
                given = [g.astype(np.int64) if isinstance(g, np.ndarray) and g.dtype != np.uint64 and (op not in ("ite", "lt", "eq") or not fits) else g for g in given]
            found = MEANING[op](*given)
        if op == "shr":
            found = found.astype(np.int64)
        values.append(found)
        for a in {a for a in args if isinstance(a, int) and last[a] == i}:
            values[a] = None
    return np.broadcast_to(values[-1], x.shape).astype(np.int64)


RULES = Path(terms.__file__).read_text().partition("class Term")[0] + "".join(map(getsource, (bound, Functions.fits, join, evaluate, results))) + f"{CHUNK} {SMALL}"  # what a stored result rests on
