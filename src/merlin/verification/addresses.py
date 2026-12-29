"""Numbers that depend on where the caller puts things.

The caller of a function chooses where the stack and each argument are. An :class:`Address` is a sum of the unknown
starts of such areas and a known distance: ``p + 4`` is ({p: 1}, 4), and ``(q + 8) - p`` is ({q: 1, p: -1}, 8).

:class:`Places` answers what a function asks about one, but only from what the caller promises: areas do not overlap,
they start at multiples of some number, and all of them are between PAGE and TOP. If the answer is not the same
everywhere, it is None. Some answers rest on a question of their own with few answers, such as which of two areas comes
first. If that matters, a :class:`Question` is raised, and the function runs once for every answer.
"""

from dataclasses import dataclass
from itertools import count

from merlin.verification.command_stream import Abstained
from merlin.verification.terms import signed

WORD, PAGE, TOP, LINE = 64, 1 << 12, 1 << 56, 64
ALL = (1 << WORD) - 1
NEW = count()


class Question(Exception):
    """(what the function asks about its surroundings, the possible answers)."""


class Area:
    """Memory that somebody else chose the place of: from ``low`` to ``high`` bytes after its start, which is ``rest``
    more than a multiple of ``unit``. One without a name is a number of which only that is known, and perhaps ``spans``:
    it is between the two numbers of one of these pairs."""

    def __init__(self, name=None, size=0, unit=1, rest=0, start=None, writes=False, spans=()):
        self.name, self.low, self.high, self.unit, self.rest, self.spans = name, 0, size, unit, rest, spans
        self.start, self.writes, self.index = start, writes, next(NEW)


@dataclass(frozen=True)
class Address:
    starts: tuple  # ((area, how many times its start counts), ...)
    at: int

    @property
    def area(self):
        """The area that this points into or near, or None if it is no such address."""
        ((area, times), *more) = self.starts
        return area if times == 1 and not more and area.name is not None else None

    def __add__(self, distance):
        return Address(self.starts, signed(self.at + distance, WORD))

    __radd__ = __add__

    def __mod__(self, unit):
        rest = known(self, unit)
        if rest is None:
            raise Abstained(f"whether an address is a multiple of {unit} depends on where the caller puts things")
        return rest


def combine(a, b, times):
    """a + times * b, without cutting anything off."""
    starts = dict(getattr(a, "starts", ()))
    for area, n in getattr(b, "starts", ()):
        starts[area] = starts.get(area, 0) + times * n
    at = getattr(a, "at", a) + times * getattr(b, "at", b)
    left = tuple(sorted(((area, n) for area, n in starts.items() if n), key=lambda s: s[0].index))
    return Address(left, at) if left else at


def rest(v):
    """(unit, r): the number is r more than a multiple of this power of two."""
    unit, r = 1 << WORD, getattr(v, "at", v)
    for area, n in getattr(v, "starts", ()):
        unit, r = min(unit, area.unit * (n & -n)), r + n * area.rest
    return unit, r % unit


def known(v, unit):
    """The remainder of a number divided by a power of two, or None."""
    have, r = rest(v)
    if have < unit <= LINE and any(area.name == "stack" and area.unit < LINE for area, _ in v.starts):
        raise Question("line", range(0, LINE, 16))  # where in a line the stack starts
    return r % unit if have >= unit else None


def settle(v, width=WORD):
    """What a register holds after an instruction with this result."""
    unit, r = rest(v)
    if unit >= 1 << width:
        return signed(r, width)
    if width < WORD:
        return Address(((Area(unit=unit), 1),), r)
    return combine(0, Address(tuple((area, signed(n, WORD)) for area, n in v.starts), signed(v.at, WORD)), 1)


class Places:
    """What is known about the places of all areas. ``answers`` are those that this run assumes."""

    def __init__(self, answers, objects=()):
        self.answers, self.objects = answers, objects  # objects: areas of the program itself, whose start is known

    def every(self, ask, *given):
        """What a method gives for each answer to the questions that it raises, and the first of these questions."""
        try:
            return {getattr(self, ask)(*given)}, None
        except Question as question:
            asked, possible = question.args
            return set().union(*(Places({**self.answers, asked: answer}, self.objects).every(ask, *given)[0] for answer in possible)), question

    def compute(self, name, a, b):
        """The result of an instruction: a number, an address, or None if it depends on the places in another way."""
        op, width = name.removesuffix("w"), 32 if name[-1] == "w" else WORD
        if op in ("slt", "sltu", "equal"):
            found, question = self.every(*(("equal", a, b) if op == "equal" else ("less", a, b, op == "sltu")))
            if len(found) == 1:
                return found.pop()
            if isinstance(question.args[0], Area):  # the function made this number, so its caller has no answer
                return None
            raise question
        if name == "srl" and isinstance(b, int) and b % WORD:
            spans = self.every("span", a)[0]
            if None in spans or any(low >> WORD != high >> WORD for low, high in spans):
                return None
            return Address(((Area(spans=tuple(((low & ALL) >> b % WORD, (high & ALL) >> b % WORD) for low, high in spans)), 1),), 0)
        if op in ("add", "sub"):
            return settle(combine(a, b, 1 if op == "add" else -1), width)
        if op == "sll" and isinstance(b, int):
            return settle(combine(0, a, 1 << (b & width - 1)), width)
        if op == "mul" and int in (type(a), type(b)):
            return settle(combine(0, a, b) if isinstance(b, int) else combine(0, b, a), width)
        if op not in ("and", "or", "xor"):
            return None
        v, mask = (a, b) if isinstance(a, Address) else (b, a)
        if op == "and" and isinstance(mask, int) and (mask >= 0 or -mask & -mask - 1 == 0):
            low = known(v, 1 << mask.bit_length() if mask >= 0 else -mask)
            return None if low is None else low & mask if mask >= 0 else settle(combine(v, low, -1))
        (one, r), (two, s) = rest(a), rest(b)
        unit = min(one, two)  # only the lowest bits are known
        return Address(((Area(unit=unit), 1),), {"and": r & s, "or": r | s, "xor": r ^ s}[op] % unit)

    def less(self, a, b, unsigned):
        """Whether one register is below another."""
        spans = [self.span(v) for v in (a, b, combine(a, b, -1))]
        if None in spans:
            return None
        half = 0 if unsigned else 1 << WORD - 1
        turns = [{n + half >> WORD for n in span} for span in spans[:2]]  # a register holds the number minus so many times 2**64
        if any(len(t) > 1 for t in turns):
            return None
        low, high = (n + (min(turns[1]) - min(turns[0]) << WORD) for n in spans[2])
        return 1 if high < 0 else 0 if low >= 0 else None

    def equal(self, a, b):
        """Whether two registers hold the same number."""
        difference = combine(a, b, -1)
        if isinstance(difference, int):
            return int(difference % (1 << WORD) == 0)
        span = None if rest(difference)[1] else self.span(difference)
        return 0 if rest(difference)[1] or span and -(-span[0] >> WORD) > span[1] >> WORD else None

    def span(self, v):
        """The smallest and the largest number that this can be, or None."""
        if isinstance(v, int):
            return v, v
        ((area, times), *more) = v.starts
        if area.spans and not more and times in (1, -1):
            if len(area.spans) > 1 and area not in self.answers:
                raise Question(area, area.spans)
            return tuple(sorted(times * n + v.at for n in self.answers.get(area, area.spans[0])))
        plus, minus = ([area for area, n in v.starts if n == times] for times in (1, -1))
        if len(plus) + len(minus) < len(v.starts) or len(plus) > 1 or len(minus) > 1 or any(a.name is None for a in plus + minus):
            return None
        at = v.at
        if not (plus and minus):  # the distance to an object of the program?
            place = -at if plus else at
            thing = next((o for o in self.objects if o.start <= place <= o.start + o.high), None)
            if thing and plus:
                minus, at = [thing], at + thing.start
            elif thing:
                plus, at = [thing], at - thing.start
        if plus and minus:
            (p,), (m,) = plus, minus
            low, high = (-TOP, m.low - p.high) if self.first(p.name, m.name) == p.name else (m.high - p.low, TOP)
        elif plus:
            low, high = PAGE - plus[0].low, TOP - plus[0].high
        else:
            low, high = minus[0].high - TOP, minus[0].low - PAGE
        return low + at, high + at

    def first(self, x, y):
        """Which of two areas comes first."""
        if self.before(x, y) or self.before(y, x):
            return x if self.before(x, y) else y
        raise Question(asked := (x, y), asked)

    def before(self, x, y):
        """Whether the answers so far say that x comes before y, perhaps with others between them."""
        return any(first == x and (y in pair or self.before(*{*pair} - {x}, y)) for pair, first in self.answers.items() if isinstance(pair, tuple))
