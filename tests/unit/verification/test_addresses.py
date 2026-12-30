"""What the whole-program check concludes about addresses, against real placements of the stack and the arguments."""

import random

import pytest

from merlin.verification.addresses import PAGE, TOP, Address, Area, Places, Question, known
from merlin.verification.terms import signed

OPS = "add sub addw subw sll srl sllw mul and or xor slt sltu equal".split()
SIZES = {"stack": 16, 0: 64, 1: 100, "return": 2}
UNITS = {"stack": 16, 0: 64, 1: 64, "return": 2}
OWN = Area(("data", 0x80002000), 48, start=0x80002000, writes=True)
ROOM = 4096  # of the stack, in use
EDGES = [signed(sign * (size + near) + far, 64) for size in (0, 2, 16, 64, 100, ROOM) for near in (-1, 0, 1) for sign in (1, -1) for far in (0, 0, PAGE, TOP, -PAGE, -TOP, 1 << 63)]


def placement(draw):
    """Starts of all areas that keep the caller's promises, often as close together as they may be."""
    taken = [(OWN.start, OWN.start + OWN.high)]
    starts = {}
    for name in draw.sample(list(SIZES), len(SIZES)):
        low = ROOM if name == "stack" else 0
        while name not in starts:
            begin, end = draw.choice(taken)
            near = draw.choice((begin - SIZES[name], end + low, PAGE + low, TOP - SIZES[name], draw.randrange(PAGE + low, TOP - 200)))
            at = near // UNITS[name] * UNITS[name] + draw.choice((0, 0, UNITS[name]))
            if at - low >= PAGE and at + SIZES[name] <= TOP and all(at + SIZES[name] <= b or at - low >= e for b, e in taken):
                starts[name] = at
                taken.append((at - low, at + SIZES[name]))
    return starts


def real(op, a, b):
    """The RISC-V instruction."""
    width = 32 if op[-1] == "w" else 64
    unsigned = lambda v: v % (1 << 64)  # noqa: E731
    return signed({"add": lambda: a + b, "sub": lambda: a - b, "mul": lambda: a * b, "sll": lambda: a << (b % width), "srl": lambda: unsigned(a) >> (b % width), "and": lambda: a & b,
                   "or": lambda: a | b, "xor": lambda: a ^ b, "slt": lambda: int(a < b), "sltu": lambda: int(unsigned(a) < unsigned(b)),
                   "equal": lambda: int(a == b)}[op.removesuffix("w")](), width)


def fits(answers, starts):
    """Whether a placement is one of those that these answers describe."""
    return all(starts["stack"] % 64 == answer if asked == "line" else answer == min(asked, key=lambda n: starts.get(n, OWN.start))
               for asked, answer in answers.items())


def follow(steps, answers):
    """The values that these steps give, starting from the addresses of all areas."""
    line = {"unit": 64, "rest": answers["line"]} if "line" in answers else {"unit": 16}
    areas = {name: Area(name, SIZES[name], **(line if name == "stack" else {"unit": UNITS[name]})) for name in SIZES}
    areas["stack"].low = -ROOM
    places, values = Places(answers, [OWN]), [Address(((area, 1),), 0) for area in areas.values()]
    for op, a, b in steps:
        a, b = (values[v[0]] if isinstance(v, tuple) else v for v in (a, b))
        if None in (a, b):
            values.append(None)
        else:
            values.append(places.compute(op, a, b) if isinstance(a, Address) or isinstance(b, Address) else real(op, a, b))
    return values


@pytest.mark.parametrize("seed", range(4))
def test_every_answer_holds_wherever_the_caller_puts_things(seed):
    draw, definite, asked = random.Random(seed), 0, 0
    for _ in range(2000):
        steps = []
        for n in range(len(SIZES), len(SIZES) + draw.randint(1, 5)):
            constant = draw.choice((draw.randint(-200, 200), 1 << draw.randrange(64), -1 << draw.randrange(63), OWN.start + draw.randint(-8, 56), draw.choice((7, 15, 63, -8, -16, -64))))
            steps.append((draw.choice(OPS), (draw.randrange(n),), draw.choice(((draw.randrange(n),), (draw.randrange(n),), signed(constant, 64)))))
        if draw.random() < 0.5:  # a comparison whose answer changes just where two areas touch, or where memory ends
            n, (one, two) = len(SIZES), draw.sample(range(len(SIZES)), 2)
            compare = draw.choice(("slt", "sltu", "equal"))
            steps = draw.choice(([("add", (one,), draw.choice(EDGES)), (compare, *draw.choice((((n,), (two,)), ((two,), (n,)))))],
                                 [("sub", (one,), (two,)), (compare, (n,), draw.choice(EDGES))],
                                 [("sub", draw.choice(EDGES), (one,)), (compare, (n,), draw.choice(EDGES))],
                                 [(compare, (one,), draw.choice(EDGES))]))
        todo, runs = [{}], []
        while todo:
            answers = todo.pop()
            try:
                runs.append((answers, follow(steps, answers)))
            except Question as question:
                todo += [{**answers, question.args[0]: answer} for answer in question.args[1]]
                asked += 1
        for _ in range(12):
            starts = placement(draw)
            wanted = [starts[name] for name in SIZES]
            for op, a, b in steps:
                wanted.append(real(op, *(wanted[v[0]] if isinstance(v, tuple) else v for v in (a, b))))
            mine = [values for answers, values in runs if fits(answers, starts)]
            assert mine, (steps, starts)
            for values in mine:
                for value, number in zip(values, wanted):
                    if type(value) is int:
                        definite += 1
                        assert value == number, (steps, starts)
                    elif value is not None:
                        assert all(known(value, unit) in (None, number % unit) for unit in (1, 2) if value.starts), (steps, starts)
                        if all(area.name is not None for area, _ in value.starts):
                            assert signed(sum(n * starts[area.name] if area.start is None else n * area.start for area, n in value.starts) + value.at, 64) == number
    assert definite > 2000 and asked > 20
