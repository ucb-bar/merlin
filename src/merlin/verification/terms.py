"""What a program computes, as one graph of operations on integers.

A value is a plain ``int`` when it is known, and a :class:`Term` when it depends on the inputs. The source program and
the binary are recorded in the same graph (:mod:`.source_program`, :mod:`.binary`), and a program proved correct in Lean
(``whole_program.lean``) decides whether two terms are equal for every input. This module only records.

A term is an integer of any size, and each operation means what :data:`MEANING` computes. A register or a byte in memory
holds the lowest bits of its term. A float is the integer with the same 32 bits, so a sign test on a float and one on an
integer are the same operation. Float arithmetic is a named function on those integers, and means what RISC-V computes.
"""

import random

import numpy as np

NAN = 0x7FC00000
ROUND = ("rne", "rtz", "rdn", "rup", "rmm")
WHOLE = {"rne": np.rint, "rtz": np.trunc, "rdn": np.floor, "rup": np.ceil}
ARITHMETIC = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "sqrt": np.sqrt}
COMPARE = {"eq": np.equal, "lt": np.less, "le": np.less_equal}


def signed(value, bits):
    """The number that the lowest ``bits`` of ``value`` stand for in two's complement."""
    half = 1 << bits - 1
    if isinstance(value, np.ndarray) and 8 * value.itemsize <= bits:
        return value.view(f"i{value.itemsize}")
    return (value + half & 2 * half - 1) - half


def binary32(number):
    """The bits of a float, as a signed integer."""
    return int(np.float32(number).view(np.int32))


def floats(name, *a):
    """A named float operation, on numbers or arrays of them."""
    op, _, how = name.partition(".")
    if op == "from":
        x = np.asarray(a[0], np.uint64 if isinstance(a[0], int) and a[0] >> 63 > 0 else np.int64)
        return x.astype(np.float32).view(np.int32)
    with np.errstate(all="ignore"):
        bits = [np.asarray(v).astype(np.int32, copy=False) for v in a]
        x = [v.view(np.float32) for v in bits]
        if op in COMPARE:
            return COMPARE[op](*x)
        if op == "to":  # what does not fit gives the nearest number that does, and a NaN the largest
            size, rounding = how.split(".")
            whole, kind = WHOLE[rounding](x[0]), np.dtype(size.replace("i", "int").replace("u", "uint"))
            least, most = np.iinfo(kind).min, np.iinfo(kind).max
            low, fits = whole < np.float32(least), whole < np.float32(most)  # the second is most + 1, and false for a NaN
            return np.where(fits, np.where(low, kind.type(least), np.where(fits & ~low, whole, 0).astype(kind)), kind.type(most))
        if op in ("min", "max"):  # one NaN gives the other number, and -0.0 is less than 0.0
            (p, q), (i, j) = x, bits
            found = np.where(np.isnan(p) | (q < p if op == "min" else q > p), j, i)
            found = np.where(p == q, i | j if op == "min" else i & j, found)
            return np.where(np.isnan(p) & np.isnan(q), np.int32(NAN), found)
        found = ARITHMETIC[op](*x)
        return np.where(np.isnan(found), np.int32(NAN), found.view(np.int32))


def _bits(op):
    return lambda a, b: signed(op(a, b), 64)


MEANING = {
    "add": lambda a, b: a + b,
    "mul": lambda a, b: a * b,
    "wrap": lambda n, a: signed(a, n),                  # the lowest n bits, as a signed number
    "low": lambda n, a: a & (1 << n) - 1,               # the lowest n bits, as an unsigned number
    "shr": lambda n, a: a >> n,                         # divided by 2**n and rounded down
    "max": np.maximum,
    "min": np.minimum,
    "lt": lambda a, b: a < b,
    "eq": lambda a, b: a == b,
    "ite": lambda c, a, b: np.where(np.asarray(c) != 0, a, b),
    "and": _bits(lambda a, b: a & b),
    "or": _bits(lambda a, b: a | b),
    "xor": _bits(lambda a, b: a ^ b),
    "call": lambda n, name, *a: signed(floats(name, *a), n),  # a float operation, whose result has n bits
    "test": floats,                                     # a float comparison: 0 or 1
}
SIMPLE = {"max": max, "min": min, "ite": lambda c, a, b: a if c else b}  # the same on Python numbers, which have any size


class Term:
    __slots__ = ("at",)

    def __init__(self, at):
        self.at = at

    def __repr__(self):
        return f"#{self.at}"


def ordered(*terms):
    """Two operands whose order does not matter, always in the same order."""
    return terms if not all(isinstance(t, Term) for t in terms) or terms[0].at <= terms[1].at else terms[::-1]


class Graph:
    def __init__(self):
        self.nodes, self.known = [], {}

    def make(self, op, *args):
        """The term for an operation. The same operation on the same arguments is the same term."""
        if op != "input" and not any(isinstance(a, Term) for a in args):
            return int(SIMPLE.get(op, MEANING[op])(*args))
        found = self.known.get((op, args))
        if found is None:
            found = self.known[op, args] = Term(len(self.nodes))
            self.nodes.append((op, args))
        return found

    def input(self, bits, name):
        """A number of ``bits`` bits that can be anything."""
        return self.make("input", bits, name)

    def unknown(self, why):
        """A value that nothing describes. It equals no other one."""
        return self.make("input", 64, ("unknown", why, len(self.nodes)))

    def add(self, a, b):
        return b if a == 0 else a if b == 0 else self.make("add", *ordered(a, b))

    def mul(self, a, b):
        return 0 if a == 0 or b == 0 else b if a == 1 else a if b == 1 else self.make("mul", *ordered(a, b))

    def sub(self, a, b):
        return self.add(a, self.mul(-1, b))

    def wrap(self, bits, a):
        op, args = self.nodes[a.at] if isinstance(a, Term) else ("", (0,))
        while op == "low" and args[0] >= bits:  # the bits that it cut off are cut off here too (SameBits.low, SameBits.bmod)
            a = args[1]
            op, args = self.nodes[a.at]
        return a if op in ("input", "wrap", "call") and args[0] <= bits else self.make("wrap", bits, a)

    def ite(self, c, a, b):
        op, args = self.nodes[c.at] if isinstance(c, Term) else ("", ())
        if op == "mul" and args[0] == -1:
            return self.ite(args[1], a, b)
        if (a, b) == (1, 0) and op in ("lt", "eq", "test"):  # it is 1 or 0 already
            return c
        return (a if c else b) if isinstance(c, int) else a if a is b or a == b else self.make("ite", c, a, b)

    def call(self, name, *args):
        return self.make("call", 64 if name[:5] in ("to.i6", "to.u6") else 32, name, *args)

    def __getattr__(self, op):
        if op.strip("_") not in MEANING:
            raise AttributeError(op)
        return lambda *args: self.make(op.strip("_"), *args)

    def under(self, terms):
        """The nodes that these terms are made of, in the order they were made."""
        todo, seen = [t.at for t in terms if isinstance(t, Term)], set()
        while todo:
            at = todo.pop()
            if at not in seen:
                seen.add(at)
                todo += [a.at for a in self.nodes[at][1] if isinstance(a, Term)]
        return sorted(seen)

    def numbers(self, inputs, needed):
        """The number that each of the ``needed`` terms has when input ``name`` is ``inputs(bits, name)``."""
        value = {}
        for at in self.under(needed):
            op, args = self.nodes[at]
            value[at] = signed(inputs(*args), args[0]) if op == "input" else int(SIMPLE.get(op, MEANING[op])(*(value[a.at] if isinstance(a, Term) else a for a in args)))
        return [value[t.at] if isinstance(t, Term) else t for t in needed]

    def doubt(self, term):
        """Why a term depends on something that is not described, or None."""
        return next((n[1][1][1] for n in map(self.nodes.__getitem__, self.under([term])) if n[0] == "input" and n[1][1][0] == "unknown"), None)


def draw(seed, finite=True, known=()):
    """Input numbers for a test run: ordinary, small or extreme ones, and those ``known`` from the program. With many
    zeros, more of the results stay where a rounding or a clip changes something."""
    source, chosen = random.Random(seed), {}
    zeros, wide = source.choice((0, 0.5, 1)), source.choice((0.3, 1, 100, 1e30))
    special = (0.0, -0.0, 0.5) if finite else (0.0, float("inf"), float("-inf"), float("nan"))

    def number(bits, name):
        if name not in chosen:
            limit = 1 << bits - 1
            if name[-1] == "float":
                chosen[name] = binary32(source.gauss(0, wide) if source.random() < 0.8 else source.choice(special))
            else:
                chosen[name] = 0 if source.random() < zeros else source.choice((source.randint(-limit, limit - 1), source.randint(-9, 9), limit - 1, -limit, *(signed(n, bits) for n in source.sample(known, min(len(known), 2)))))
        return chosen[name]
    return number
