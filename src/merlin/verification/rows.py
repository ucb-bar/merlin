"""Names for whole rows, for programs that are too large to follow number by number.

A product of two 512 x 512 matrices adds 134 million products, but it computes all its elements in the same few ways. So
here one term says what happens to all numbers of a row in the binary, and to all elements of a tensor in the source.
Its inputs are of type :class:`Names`: for each of these numbers, which input element it is, or which products are added.

Then one output element of each kind is written out in full, and the Lean judge compares it as in any other program.
Another element is of the same kind if its terms are the same operations, on other names in the same places. What was
proved holds for every value of the inputs, so it also holds with the other names (``Program.proved_elsewhere``).

What does not fit raises ``Abstained``. Then :mod:`.whole_program` follows every number, if there are not too many.
"""

import gc
from bisect import bisect_right
from functools import cache
from itertools import repeat

import numpy as np

from merlin.verification.binary import Device, Row, runs
from merlin.verification.command_stream import Abstained, Place, Refuted
from merlin.verification.source_program import Source, bits, element, numbers
from merlin.verification.terms import Graph, Term

# How a name is written as one integer: a number of the program itself, an input element, or one that the source computes.
BITS, ZERO, COMPUTED, OPEN = 40, -1 << 40, 1 << 50, -1 << 60


class Names:
    """What a term over many numbers reads. ``at(which)`` has a line for each of these. It is the name of the number, or
    what a sum adds: for ``factors`` = 2, all left factors and then all right ones, and ``add(graph, total, left, right)``
    is one step."""

    def __init__(self, at, width=1, all=None, add=None, factors=1):
        self.at, self.width, self.all, self.add, self.factors = at, width, all, add, factors


def product(graph, total, a, b):
    return graph.add(total, graph.mul(a, b))


def single(names):
    """One name for each number."""
    return Names(lambda which: names[which][:, None], all=names)


class Elements:
    """The input elements by name: ``graph`` has terms over many numbers, and ``single`` those that are written out."""

    def __init__(self, arguments):
        self.graph, self.single, self.kinds, self.first, self.beside, at = Graph(), Graph(), arguments, {}, {}, 0
        for n, (wide, count, _) in enumerate(arguments):
            self.first[n], at = (wide << BITS) + at, at + count
        self.order = sorted((first, n) for n, first in self.first.items())

    def term(self, name):
        if name == OPEN:
            return self.single.unknown("an empty tensor")
        if name < 0:
            return int(name - ZERO)
        first, n = self.order[bisect_right(self.order, (name, len(self.order))) - 1]
        return self.single.input(self.kinds[n][0], (n, int(name - first), self.kinds[n][2]))

    def name(self, term):
        if isinstance(term, int) and abs(term) < 1 << BITS - 1:
            return ZERO + term
        op, args = self.graph.nodes[term.at] if isinstance(term, Term) else ("", ())
        if op != "input" or type(args[1]) is not tuple or type(args[1][0]) is not int:
            raise Abstained("puts numbers together that are not all inputs")
        return self.first[args[1][0]] + args[1][1]

    def whole(self, term):
        """A number that the host computes from one number of a row, as (the same operations on the row, which number it
        is). An input element that it also uses stands for the elements that are as far from the other numbers of the
        row. Any other term comes back with None."""
        graph, new, todo, nodes = self.graph, {}, [term.at] if isinstance(term, Term) else [], set()
        while todo:  # down to the numbers of rows, and not into the rows
            if (at := todo.pop()) not in nodes:
                nodes.add(at)
                todo += [a.at for a in graph.nodes[at][1] if isinstance(a, Term)] if graph.nodes[at][0] != "element" else []
        which = {graph.nodes[at][1][1] for at in nodes if graph.nodes[at][0] == "element"}
        if len(which) != 1:
            if which:
                raise Abstained("the host puts different numbers of a row together")
            return term, None
        for at in sorted(nodes):
            op, args = graph.nodes[at]
            if op == "element":
                new[at] = args[0]
            elif op == "input" and type(args[1]) is tuple and type(args[1][0]) is int:
                key = args[0], self.first[args[1][0]] + args[1][1] - min(which)
                if key not in self.beside:
                    self.beside[key] = graph.input(args[0], Names(lambda lines, first=key[1]: first + np.arange(*lines.indices(1 << 62))[:, None]))
                new[at] = self.beside[key]
            elif any(isinstance(a, Term) and a.at in new for a in args):
                new[at] = graph.make(op, *(new.get(a.at, a) if isinstance(a, Term) else a for a in args))
        return new[term.at], which.pop()

    def written(self, names, line):
        """What one line of these :class:`Names` stands for: a number, or how to continue a sum."""
        if names.add is None:
            return self.term(line[0])

        def total(start):
            for factors in zip(*line.reshape(names.factors, -1).tolist()):
                start = names.add(self.single, start, *map(self.term, factors))
            return start
        return total


def names_of(graph, term):
    """The :class:`Names` of a term that is nothing else, or None."""
    op, args = graph.nodes[term.at] if isinstance(term, Term) else ("", ())
    return args[1] if op == "input" and isinstance(args[1], Names) else None


def rebuild(graph, term, change, into):
    """The same operations in the graph ``into``, where ``change`` says what to put for each of the :class:`Names`."""
    if isinstance(term, int):
        return term
    simple, new = {"add": into.add, "mul": into.mul, "wrap": into.wrap, "ite": into.ite}, {}
    for at in graph.under([term]):
        op, args = graph.nodes[at]
        if op == "input" and isinstance(args[1], Names):
            new[at] = change(args[1])
        else:
            args = [new[a.at] if isinstance(a, Term) else a for a in args]
            new[at] = args[1](args[0]) if op == "sum" and callable(args[1]) else simple[op](*args) if op in simple else into.make(op, *args)
    return new[term.at]


def shape(graph, term):
    """(the operations of a term, its :class:`Names` in order)."""
    if isinstance(term, int):
        return term, []
    steps, place, found = [], {}, []
    for at in graph.under([term]):
        op, args = graph.nodes[at]
        place[at] = f"#{len(place)}"
        if op != "input":
            steps.append((op, *(place[a.at] if isinstance(a, Term) else a for a in args)))
        elif isinstance(args[1], Names):
            steps.append((op, args[0], args[1].width, args[1].add, args[1].factors))
            found.append(args[1])
        else:
            raise Abstained(f"depends on {args[1][1]}")
    return tuple(steps), found


class Rows(Device):
    """The accelerator, where the first cell of a row holds the term for all its numbers."""

    elements = None

    def __init__(self, design, host, graph):
        super().__init__(design, host, graph)
        self.lines, self.together = {}, {}  # a row of names -> its term; a row of a memory -> how many of its numbers the term is for

    def across(self, columns, *places):
        places = [p for p in places if isinstance(p, Place)]
        widths = {p.width for p in places if p.store}
        if len(widths) != 1:
            raise Abstained("moves numbers between memories with rows of different sizes")
        for p in places:
            (p.step,) = widths
        return range(0, columns, *widths)

    def reader(self, place, format, rows, columns):
        read = super().reader(place, format, rows, columns)
        if place.null or not place.store:
            return read
        if place.transposed:
            raise Abstained("reads the columns of a memory")

        def row(r, c):
            if self.together.get((place.name, place.cell(r, c)[0]), place.width) < min(place.width, columns - c):
                raise Abstained("reads numbers of a row that were not written together")
            return read(r, c)
        return row

    def write(self, place, format, rows, columns, values, loads=False):
        if place.transposed:
            raise Abstained("writes the columns of a memory")
        super().write(place, format, rows, columns, values, loads)
        for r, c in values if place.store else ():
            self.together[place.name, place.cell(r, c)[0]] = min(place.width, columns - c)

    def move(self, op, sources, into):
        super().move(op, sources, into)
        have, want = sources[0].columns, into.columns
        if have and want and have < want:  # zeros follow the numbers that are there
            if not into.store:
                raise Abstained("stores more numbers than there are")
            for r in range(sources[0].rows or into.rows) if have % into.width else ():
                self.together[into.name, into.cell(r, have // into.width * into.width)[0]] = have % into.width

    def land(self, name, row, lane, value):
        try:
            super().land(name, row, lane, value)
        except Refuted as error:  # two terms for a row may still be the same where both loads have numbers
            raise Abstained(str(error)) from None

    def line(self, names, size):
        """The term for a row of names."""
        key = size, names.tobytes()
        if key not in self.lines:
            self.lines[key] = self.graph.input(8 * size, single(names))
        return self.lines[key]

    def products(self, lhs, rhs, rows, columns, depth):
        left, right = self.names(lhs, rows, depth), np.array(self.names(rhs, depth, columns))

        def factors(line):
            return lambda which: np.hstack([np.broadcast_to(line, (right[:, which].shape[1], depth)), right[:, which].T])
        return {(r, 0): self.graph.make("sum", 0, self.graph.input(64, Names(factors(line), 2 * depth, None, product, 2))) for r, line in enumerate(left)}

    def names(self, place, rows, columns):
        read, found = self.reader(place, None, rows, columns), []
        if not place.null and (not place.store or columns > place.width):
            raise Abstained("multiplies numbers that are not one row of a memory")
        for r in range(rows):
            value = read(r, 0)
            names = np.full(columns, ZERO + value) if isinstance(value, int) else getattr(names_of(self.graph, value), "all", None)
            if names is None or len(names) < columns:
                raise Abstained("multiplies numbers that are no inputs")
            found.append(names[:columns])
        return found

    def read_row(self, address, size, count):
        key, host = self.host.lend(address, size * count), self.host
        if key >> 60 in host.given:
            wide, value = host.given[key >> 60]
            start, rest = divmod(key & (1 << 60) - 1, size)
            if wide != size or rest:
                raise Abstained("loads a part of an input element")
            return self.line(self.elements.name(value(start)) + np.arange(count), size)
        cells = [host.byte(key + i) for i in range(size * count)]
        row = cells[0][0] if isinstance(cells[0], tuple) else None
        if isinstance(row, Row):
            if row.size != size or row.count != count or any(cell != (row, i) for i, cell in enumerate(cells)):
                raise Abstained("loads a part of a row that it stored")
            return row.value
        return self.line(np.array([self.elements.name(host.load(key + i * size, size)) for i in range(count)]), size)

    def write_row(self, address, size, count, value):
        key = self.host.receive(address, size * count)
        if isinstance(value, int):
            for i in range(count):
                self.host.put(key + i * size, size, value)
        else:
            self.host.memory.update(zip(range(key, key + size * count), zip(repeat(Row(value, size, count)), range(size * count))))


class Tensors(Source):
    """The source, where a tensor is an array of names. The elements that one operation computes have names in a row, and
    one term says what they are."""

    cell = np.int64

    def __init__(self, module, elements):
        super().__init__(module, elements.graph)
        self.elements, self.computed, self.steps, self.next, self.work = elements, [], {}, COMPUTED, 0

    def argument(self, n, kind, shape):
        return self.elements.first[n] + np.arange(np.prod(shape, dtype=int)).reshape(shape)

    def array(self, shape, value=None):
        unknown = isinstance(value, Term) and self.graph.doubt(value)
        return np.full(tuple(shape), OPEN if unknown else self.elements.name(value or 0), self.cell)

    def each(self, step, op, given, env):
        shape = np.broadcast_shapes(*map(np.shape, given))
        x = [self.lift(np.broadcast_to(v, shape).ravel(), o.type) if isinstance(v, np.ndarray) else v for v, o in zip(given, op.operands)]
        return self.compute(step(op, x, env), shape)[0]

    def compute(self, terms, shape):
        """Names for the elements that these terms give."""
        found, count = [], int(np.prod(shape, dtype=int))
        for term in terms:
            names = names_of(self.graph, term)
            if isinstance(term, int):
                found.append(self.array(shape, term))
            elif names and names.all is not None:
                found.append(names.all.reshape(shape))
            else:
                found.append(self.next + np.arange(count).reshape(shape))
                self.computed.append((self.next, term, count))
                self.next += count
        self.work += count
        return found

    def lift(self, names, type_):
        """The term for these elements."""
        if names.max(initial=ZERO) < COMPUTED:
            alike = len(names) and OPEN < names[0] < 0 and (names == names[0]).all()
            return self.elements.term(names[0]) if alike else self.graph.input(bits(element(type_)), single(names))
        term, which = self.meaning(names, type_)
        if len(which) == which[-1] + 1 and np.array_equal(which, np.arange(len(which))):
            return term
        return self.rename(term, lambda old: self.graph.input(64, Names(
            lambda some: old.at(which[some]), old.width, None if old.all is None else old.all[which], old.add, old.factors)), self.graph, self.defined)

    def rename(self, term, change, into, defined):
        """The same term for other elements (:func:`rebuild`). What is :attr:`.Source.defined` about its conversions goes along."""
        change = cache(change)  # all of these terms get the same new names
        new = lambda old: rebuild(self.graph, old, change, into)  # noqa: E731
        for at in self.defined.keys() & {*self.graph.under([term])} if self.defined else ():
            number, fits = new(Term(at)), new(self.defined[at])
            if isinstance(number, Term):
                defined[number.at] = into.mul(defined.get(number.at, 1), fits)
        return new(term)

    def meaning(self, names, type_):
        """(a term, which of its numbers these elements are)."""
        if names.max() < COMPUTED:
            return self.graph.input(bits(element(type_)), single(names)), np.arange(len(names))
        first, term, count = self.computed[bisect_right(self.computed, names[0], key=lambda c: c[0]) - 1]
        if names.min() < first or names.max() >= first + count:
            raise Abstained("a tensor whose elements are computed in several ways")
        return term, names - first

    def linalg_generic(self, op, x, env):
        maps, body, outs = [m.data for m in op.properties["indexing_maps"].data], op.regions[0].blocks[0], len(op.results)
        space = {r.position: n for m, v in zip(maps, x) for r, n in zip(m.results, np.shape(v)) if hasattr(r, "position")}
        shape, outer = np.shape(x[-1]), [getattr(r, "position", None) for r in maps[-1].results]
        inner = [d for d in range(maps[0].num_dims) if d not in outer]
        if None in outer or len({*outer}) < len(outer) or any(m != maps[-1] for m in maps[-outs:]):
            raise Abstained("an operation that writes its elements in another order")

        def names(value, where, m):
            return value[tuple(m.eval(where, []))]
        if inner:
            if outs > 1:
                raise Abstained("several sums in one operation")
            return [self.sums(op, body, x, env, shape, [space[d] for d in inner], [
                lambda out, sum_, v=v, m=m: names(v, [out[outer.index(d)] if d in outer else sum_[inner.index(d)] for d in range(m.num_dims)], m)
                for v, m in zip(x[:-1], maps)])]
        count = int(np.prod(shape, dtype=int))
        at = np.unravel_index(np.arange(count), shape) if shape else ()
        where = [at[outer.index(d)] for d in range(maps[0].num_dims)]
        given = [self.lift(np.broadcast_to(names(v, where, m), count), o.type) if isinstance(v, np.ndarray) else v for v, m, o in zip(x, maps, op.operands)]
        return self.compute(self.block(body, {**env, **dict(zip(body.args, given))}), shape)

    def linalg_index(self, op, x, env):
        raise Abstained("computes with the position of an element")

    def sums(self, op, body, x, env, size, inner, factors):
        """A tensor of this ``size`` whose elements start as those of the last operand. Then ``body`` adds something for
        each position of the ``inner`` loops."""
        g, add, many = self.graph, product, int(np.prod(inner))
        self.work += many * int(np.prod(size, dtype=int))
        if not all(isinstance(v, np.ndarray) and v.max(initial=ZERO) < COMPUTED for v in x[:-1]):
            raise Abstained("adds up numbers that are no inputs")
        if body:
            fresh = [Names(None) for _ in x]
            (found,) = self.block(body, {**env, **{b: g.input(bits(element(b.type)), n) for b, n in zip(body.args, fresh)}})
            steps, used = shape(g, found)
            if not {*used} <= {*fresh} or self.defined.keys() & {*g.under([found])}:
                raise Abstained("a sum that uses other numbers, or floats that perhaps do not fit an integer")

            def step(graph, total, *factors):
                return rebuild(g, found, dict(zip(fresh, (*factors, total))).get, graph)
            add = self.steps.setdefault((steps, len(fresh), *map(fresh.index, used)), step)  # the same for operations that add in the same way
        steps = np.indices(inner).reshape(len(inner), 1, -1)

        def at(which):
            out = np.unravel_index(which, size) if size else ()
            return np.hstack([np.broadcast_to(f([n[:, None] for n in out], steps), (len(which), many)) for f in factors])
        total = g.make("sum", self.lift(x[-1].ravel(), op.results[0].type), g.input(64, Names(at, len(factors) * many, None, add, len(factors))))
        return self.compute([total if body else g.wrap(bits(element(op.results[0].type)), total)], size)[0]

    def linalg_conv_2d_nchw_fchw(self, op, x, env):
        (sh, sw), (dh, dw) = numbers(op, "strides"), numbers(op, "dilations")
        if element(op.results[0].type)[0] != "i":
            raise Abstained("a convolution of floats adds in an order that MLIR leaves open")
        return [self.sums(op, None, x, env, x[2].shape, x[1].shape[1:], [
            lambda out, k: x[0][out[0], k[0], out[2] * sh + k[1] * dh, out[3] * sw + k[2] * dw],
            lambda out, k: x[1][out[1], k[0], k[1], k[2]]])]


class Kind:
    """An output element that is written out in full."""

    def __init__(self, line):
        _, self.first, self.place = np.unique(line, return_index=True, return_inverse=True)
        self.names = line[self.first]
        self.fixed = self.names < 0

    def like(self, lines):
        """Which lines are this one with other names. Each name must always have the same other name, for an input of as
        many bits, and a number must be the same number."""
        other = lines[:, self.first]
        return (other >> BITS == self.names >> BITS).all(1) & (other[:, self.fixed] == self.names[self.fixed]).all(1) & (other[:, self.place] == lines).all(1)


def pairs(source, elf, design, parameters, arguments):
    """A graph with one output element of each kind, as [(argument, element, term in the binary, term in the source)], and
    what :attr:`.Source.defined` says about them."""
    graph, elements, (_, results) = source.graph, source.elements, source.run()
    outputs = [(n, p, r.ravel()) for (n, p), r in zip(((n, p) for n, p in enumerate(parameters) if p.output), results, strict=True)]
    found, known, defined, shapes = [], {}, {}, {}

    def compare(n, i, mine, first, names, type_):
        """Elements of an output from ``i`` on. The binary computes them with one term, for its numbers from ``first`` on,
        or its host code computes one element, and ``first`` is None. That term has no other names to put in, so no
        other element is of its kind."""
        try:
            term, which = source.meaning(names, type_)
        except Abstained:
            if len(names) == 1:
                raise
            for k in range(len(names)):
                compare(n, i + k, mine, first + k, names[k:k + 1], type_)
            return
        if first is None and isinstance(mine, Term) and (why := graph.doubt(mine)):
            raise Abstained(f"depends on {why}")
        a, ours = shape(graph, mine) if first is not None or isinstance(mine, int) else ((n, i, mine), [])
        b, theirs = shapes[term] = shapes.get(term) or shape(graph, term)
        lines = np.hstack([np.zeros((len(names), 0), int), *(v.at(slice(first, first + len(names))) for v in ours), *(v.at(which) for v in theirs)])
        alike, left = known.setdefault((a, b, type_), []), np.arange(len(names))
        for kind in alike:
            left = left[~kind.like(lines if len(left) == len(lines) else lines[left])]
            if not len(left):
                return
        while len(left):
            alike.append(Kind(lines[left[0]]))
            parts = iter(np.split(lines[left[0]], np.cumsum([v.width for v in (*ours, *theirs)], dtype=int)[:-1]))
            written = {v: elements.written(v, next(parts)) for v in (*ours, *theirs)}
            found.append((n, i + int(left[0]), rebuild(graph, mine, written.get, elements.single), source.rename(term, written.get, elements.single, defined)))
            left = left[1:]
            left = left[~alike[-1].like(lines[left])]

    device, collects = type("Named", (Rows,), {"elements": elements}), gc.isenabled()
    gc.disable()  # millions of terms and no garbage: looking for some takes half of the time
    try:
        hosts = runs(elf, design, arguments, graph, device=device)
    finally:
        if collects:
            gc.enable()
    for host in hosts:
        for n, p, names in outputs:
            size, start, i = bits(p.element) // 8, host.areas[host.pointers[n].area], 0
            while i < p.size:
                cell, many = host.byte(start + i * size), 0
                row, at = cell if isinstance(cell, tuple) else (None, 0)
                if isinstance(row, Row):
                    while many < row.size * row.count - at and host.memory.get(start + i * size + many) == (row, at + many):
                        many += 1
                    if row.size != size or at % size or many < size:
                        raise Abstained("a part of an output element is stored")
                    many = min(many // size, p.size - i)
                    compare(n, i, row.value, at // size, names[i:i + many], p.element)
                else:
                    mine, first = elements.whole(host.result(n, i, size))
                    many = 1
                    while first is not None and i + many < p.size and elements.whole(host.result(n, i + many, size)) == (mine, first + many):
                        many += 1
                    compare(n, i, mine, first, names[i:i + many], p.element)
                i += many or 1
    return elements.single, found, defined
