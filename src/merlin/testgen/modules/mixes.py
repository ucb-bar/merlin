"""Pseudorandom programs of ATen operators that need not belong together.

The blocks of :mod:`.library` join operators as networks do. A compiler also has to be right when others meet: a matrix product
may feed an exponential, two operators may follow each other on the vector unit, and one may start from memory. A mix only has
operators that the device can run, in the formats of the design. How a compiler splits a program between the device and the host
is not tested here.

A mix is written as a recipe. Each line is one value: an input, or an operator and the numbers of the values that it reads::

    ["normal", "linear 0", "exp 1", "amax:rows 2", "positive", "maximum 4 3"]

The operators and their names are in :mod:`.pool`. A value that no line reads is a result. The weights and inputs follow from
the recipe, so a line can be removed or changed to find an error. ``deal`` makes the recipes. It shuffles the operators and
uses each one once, so the mixes repeat little. It runs every line, and only puts an operator where its result is finite, not
too large, in the format that the design computes in, different from its operands and not at the mercy of rounding, where
the call has no known bug (:mod:`.known`), and where a result of the mix still shows if any operator returns zeros instead.
"""

from __future__ import annotations

from itertools import product
import random
import zlib

import torch
from torch import nn

from merlin.contracts.isa.realize import TOLERANCE

from . import known
from .formats import STORED, Native, native
from .pool import OPERATORS

LENGTH = 6              # operators in a mix, about
LARGEST = {True: 2**30, False: 100}         # magnitude of a value, for integers and for floating point

INPUTS = {
    "normal": lambda shape, rng: torch.randn(shape, generator=rng),
    "positive": lambda shape, rng: torch.rand(shape, generator=rng) * 1.5 + 0.5,
}


def _operator(name, width):
    """The function of an operator. The weights of a layer only depend on its name."""
    if not OPERATORS[name].layer:
        return OPERATORS[name].run
    with torch.random.fork_rng():
        torch.manual_seed(zlib.crc32(name.encode()))
        return OPERATORS[name].run(width).eval().requires_grad_(False)


def _input(kind, place, sizes):
    return INPUTS[kind]((sizes["tokens"], sizes["width"]), torch.Generator().manual_seed(place))


class Mix(nn.Module):
    """The program of a recipe."""

    def __init__(self, recipe, width):
        super().__init__()
        lines = [line.split() for line in recipe]
        self.lines = [(name, [int(place) for place in places]) for name, *places in lines]
        self.run = {place: _operator(name, width) for place, (name, _) in enumerate(self.lines) if name not in INPUTS}
        self.layers = nn.ModuleList(run for run in self.run.values() if isinstance(run, nn.Module))
        self.results = sorted(set(range(len(lines))) - {place for _, places in self.lines for place in places})

    def forward(self, *inputs):
        inputs, values = iter(inputs), []
        for place, (name, places) in enumerate(self.lines):
            values.append(next(inputs) if name in INPUTS else self.run[place](*(values[one] for one in places)))
        return tuple(values[place] for place in self.results)


def program(recipe, sizes, formats):
    """The module of a recipe and its inputs, in the formats of a design."""
    inputs = tuple(_input(line, place, sizes) for place, line in enumerate(recipe) if line in INPUTS)
    return native(Mix(recipe, sizes["width"]), inputs, formats)


def _call(name, operands, width, formats):
    """The result of an operator in the formats of a design, and the known bug in the way. Not every operator takes them."""
    run = _operator(name, width)
    try:
        module, operands = native(run, operands, formats) if isinstance(run, nn.Module) else (Native(run, formats), operands)
        return known.run(module, *operands)
    except (RuntimeError, NotImplementedError, TypeError):
        return None, None


def _fits(name, operands, whole):
    """Can the operator read values of these shapes?"""
    operator = OPERATORS[name]
    return (operator.shape is None or all(value.shape == whole for value in operands)) and (
        operator.axis is None or operands[0].shape[operator.axis] > 1)


def _useful(result, operands, formats):
    """Is the result a number of a usual size in the right format, and more than a copy or a constant?"""
    return (result.dtype == STORED[formats.vector] and bool(result.isfinite().all())
            and float(result.double().abs().max()) <= LARGEST[formats.integer]
            and (result.numel() == 1 or float(result.double().std()) > 1e-2)
            and not any(torch.equal(result, value) for value in operands))


def _close(found, result, formats):
    """Would a grader take this for the result?"""
    allowed = 0 if formats.integer else TOLERANCE
    return float((found.double() - result.double()).norm()) <= allowed * float(result.double().norm())


def _steady(name, operands, result, width, formats, computed=()):
    """Does the result hardly change if the operands are off by one step? The sine of a large BF16 number is nearly arbitrary,
    and so is a sum of many that cancel out. Such a result says nothing about a compiler. The operands at the places ``computed``
    are no inputs. In a matrix product, a small number is as far off as a large one, so its reciprocal can be anything."""
    if formats.integer:
        return True
    typical = [float(value.double().square().mean().sqrt()) if place in computed else 0 for place, value in enumerate(operands)]
    moved = tuple(value + (value.abs() + size) * (-1) ** place * 2.0**-7
                  for place, (value, size) in enumerate(zip(operands, typical, strict=True)))
    other = _call(name, moved, width, formats)[0]
    return other is not None and _close(other, result, formats)


class _Draft:
    """A recipe that is being written, with its values."""

    def __init__(self, sizes, formats, rng, separate=()):
        self.sizes, self.formats, self.rng, self.separate = sizes, formats, rng, separate
        self.recipe, self.values, self.unread, self.taken, self.zeroed = [], [], set(), set(), {}

    def _line(self, line, value, reads=()):
        self.recipe.append(line)
        self.values.append(value)
        self.unread = self.unread - set(reads) | {len(self.values) - 1}

    def _choices(self, name):
        """Operands in the order to try them: mostly the last value, sometimes a new input, then results that nothing reads.
        One of the operators in ``separate`` gets inputs of its own."""
        old = sorted(set(range(len(self.values))) - self.taken, key=lambda place: (place in self.unread, place), reverse=True)
        new = self.rng.sample(sorted(INPUTS), len(INPUTS))
        if name in self.separate:
            return new
        return [new[0], *old, new[1]] if self.rng.random() < 0.25 else [*old, *new]

    def _computed(self, chosen):
        return isinstance(chosen, int) and self.recipe[chosen] not in INPUTS

    def _zeroed(self, name, places, values, result):
        """{operator: all values if it returned zeros}, with a new operator that reads ``places``. None if the graders would not
        notice that for one of them, as a maximum can hide a small operand."""
        now, last = [*values, result], self.unread - set(places) | {len(values)}
        found = {len(values): [*values, torch.zeros_like(result)]}
        for wrong, others in self.zeroed.items():
            others = [*others, *values[len(others):]]
            same = all(others[place] is values[place] for place in places)
            other = result if same else _call(name, tuple(others[place] for place in places), self.sizes["width"], self.formats)[0]
            found[wrong] = [*others, other]
        shown = all(others[-1] is not None and any(not _close(others[place], now[place], self.formats) for place in last)
                    for others in found.values())
        return found if shown else None

    def add(self, name):
        """Put an operator at the first place where it is useful and no known bug is in the way."""
        whole = self.sizes["tokens"], self.sizes["width"]
        choices, bug = self._choices(name), None
        for chosen in product(choices, repeat=OPERATORS[name].operands):
            if len({one for one in chosen if isinstance(one, int)}) < sum(isinstance(one, int) for one in chosen):
                continue        # x - x tests nothing
            fresh, places = [], []
            for one in chosen:
                places.append(one if isinstance(one, int) else len(self.values) + len(fresh))
                fresh += [] if isinstance(one, int) else [
                    (one, self.formats.start(_input(one, places[-1], self.sizes), self.formats.vector))]
            values = [*self.values, *(value for _, value in fresh)]
            operands = [values[place] for place in places]
            if not _fits(name, operands, whole):
                continue
            result, why = _call(name, tuple(operands), whole[1], self.formats)
            bug = bug or why
            if result is not None and not why and _useful(result, operands, self.formats) and _steady(
                    name, operands, result, whole[1], self.formats, {i for i, one in enumerate(chosen) if self._computed(one)}) and (
                    zeroed := self._zeroed(name, places, values, result)):
                self.zeroed = zeroed
                for kind, value in fresh:
                    self._line(kind, value)
                self.taken |= set(places) if name in self.separate else set()
                return self._line(" ".join([name, *map(str, places)]), result, places)
        raise known.KnownBug(bug) if bug else ValueError(f"it gives no useful result in {self.formats.vector}")


def alone(name, sizes, formats):
    """A recipe with only this operator."""
    draft = _Draft(sizes, formats, random.Random(name))
    draft.add(name)
    return draft.recipe


def deal(operators, sizes, formats, seed, separate=()):
    """{name: recipe} in which every one of these operators occurs once. ``separate`` are the products of a design that cannot
    convert a computed value for them. They only read inputs that nothing else reads."""
    rng = random.Random(seed)
    deck = rng.sample(sorted(operators), len(operators))
    recipes, count = {}, max(1, round(len(deck) / LENGTH))
    for i in range(count):
        draft = _Draft(sizes, formats, rng, separate)
        for name in deck[len(deck) * i // count:len(deck) * (i + 1) // count]:
            draft.add(name)
        recipes[f"mix_{i}"] = draft.recipe
    return recipes
