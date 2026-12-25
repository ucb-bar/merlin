"""Pseudorandom programs of ATen operators that need not belong together.

The blocks of :mod:`.library` join operators as networks do. A compiler also has to be right when others meet, and when the
device can run only a part of a program. A mix has both: a matrix product may feed an exponential, two operators may follow
each other on the vector unit, one may start from memory, and between them are some that only the host can run.

A mix is written as a recipe. Each line is one value: an input, or an operator and the numbers of the values that it reads::

    ["normal", "linear 0", "exp 1", "amax:rows 2", "positive", "maximum 4 3"]

The operators and their names are in :mod:`.pool`. A value that no line reads is a result. The weights and inputs follow from
the recipe, so a line can be removed or changed to find an error. ``deal`` makes the recipes. It shuffles the operators and
uses each one once, so the mixes repeat little. It runs every line, and only puts an operator where its result is finite, not
too large, and different from its operands, and where the call has no known bug (:mod:`.known`).
"""

from __future__ import annotations

from itertools import product
import random
import zlib

import torch
from torch import nn

from . import known
from .pool import OPERATORS

LENGTH = 6              # operators in a mix, about
LARGEST = 100           # magnitude of a value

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


def program(recipe, sizes):
    """The module of a recipe and its inputs."""
    return Mix(recipe, sizes["width"]), tuple(_input(line, place, sizes) for place, line in enumerate(recipe) if line in INPUTS)


def _fits(name, operands, whole):
    """Can the operator read values of these shapes?"""
    operator = OPERATORS[name]
    return (operator.shape is None or all(value.shape == whole for value in operands)) and (
        operator.axis is None or operands[0].shape[operator.axis] > 1)


def _useful(result, operands):
    """Is the result an FP32 number of a usual size, and more than a copy or a constant?"""
    return (result.dtype == torch.float32 and bool(result.isfinite().all()) and float(result.abs().max()) <= LARGEST
            and (result.numel() == 1 or float(result.std()) > 1e-2)
            and not any(torch.equal(result, value) for value in operands))


class _Draft:
    """A recipe that is being written, with its values."""

    def __init__(self, sizes, rng):
        self.sizes, self.rng, self.recipe, self.values, self.unread = sizes, rng, [], [], set()

    def _line(self, line, value, reads=()):
        self.recipe.append(line)
        self.values.append(value)
        self.unread = self.unread - set(reads) | {len(self.values) - 1}

    def _choices(self):
        """Operands in the order to try them: mostly the last value, sometimes a new input, then results that nothing reads."""
        old = sorted(range(len(self.values)), key=lambda place: (place in self.unread, place), reverse=True)
        new = self.rng.sample(sorted(INPUTS), len(INPUTS))
        return [new[0], *old, new[1]] if self.rng.random() < 0.25 else [*old, *new]

    def add(self, name):
        """Put an operator at the first place where it is useful and no known bug is in the way."""
        run, whole = _operator(name, self.sizes["width"]), (self.sizes["tokens"], self.sizes["width"])
        choices, bug = self._choices(), None
        for chosen in product(choices, repeat=OPERATORS[name].operands):
            if len({one for one in chosen if isinstance(one, int)}) < sum(isinstance(one, int) for one in chosen):
                continue        # x - x tests nothing
            fresh, places = [], []
            for one in chosen:
                places.append(one if isinstance(one, int) else len(self.values) + len(fresh))
                fresh += [] if isinstance(one, int) else [(one, _input(one, places[-1], self.sizes))]
            values = [*self.values, *(value for _, value in fresh)]
            operands = [values[place] for place in places]
            if not _fits(name, operands, whole):
                continue
            result, why = known.run(run, *operands)
            bug = bug or why
            if not why and _useful(result, operands):
                for kind, value in fresh:
                    self._line(kind, value)
                return self._line(" ".join([name, *map(str, places)]), result, places)
        raise known.KnownBug(bug) if bug else ValueError(f"the operator {name} fits no input")


def alone(name, sizes):
    """A recipe with only this operator."""
    draft = _Draft(sizes, random.Random(name))
    draft.add(name)
    return draft.recipe


def deal(device, host, sizes, seed):
    """{name: recipe} in which every operator of ``device`` occurs once. Between them are operators of ``host``, evenly spread
    and at most one for two of the device."""
    rng = random.Random(seed)
    device, host = (rng.sample(names, len(names)) for names in (sorted(device), sorted(host)))
    places = [((i + 0.5) / len(part), name) for part in (device, host[:len(device) // 2]) for i, name in enumerate(part)]
    deck = [name for _, name in sorted(places)]
    recipes, count = {}, max(1, round(len(deck) / LENGTH))
    for i in range(count):
        draft = _Draft(sizes, rng)
        for name in deck[len(deck) * i // count:len(deck) * (i + 1) // count]:
            draft.add(name)
        recipes[f"mix_{i}"] = draft.recipe
    return recipes
