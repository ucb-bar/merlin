"""Modules of the library with the movements of a design at their end."""

from __future__ import annotations

from torch import nn

from merlin.contracts.isa.computations import CONTRACTION, ELEMENTWISE, REDUCTION

from .dependencies import behind
from .moves import Mover, used, weight
from .scope import on_host


class Appended(Mover):
    """A module of the library whose first result every movement of a design moves off a tile boundary. A vector step reads each."""

    def __init__(self, module, inputs, recipe, formats):
        value = _results(module(*inputs))[0]
        value = value.reshape(-1, value.shape[-1])
        axis = int(value.shape[1] >= value.shape[0])
        super().__init__(recipe, formats, value.shape, {axis: max(1, min(recipe["step"], value.shape[axis] // 2))})
        self.module, self.axis = module, axis
        self.reads = nn.ParameterDict({name: weight(self._moved(name, value).shape, formats.vector, formats) for name in self.movements})

    def _moved(self, name, value):
        return self.move(name, self.keep(name, value), self.axis, 1)

    def forward(self, *inputs):
        results = _results(self.module(*inputs))
        value = results[0].reshape(-1, results[0].shape[-1])
        return *results, *(self.combine(self._moved(name, value), read) for name, read in self.reads.items())


def _results(value):
    return value if isinstance(value, tuple) else (value,)


def recipes(design, limits, tile, found):
    """{program: recipe}. ``found`` has what each module emits. Of those that need no host, these are the ones whose first result comes
    soonest after a matrix product, a reduction and a vector operation."""
    after = {name: behind(one.nodes) for name, one in found.items() if not on_host(one, limits)}
    names, common = [], used(design, limits)
    for kind in (CONTRACTION, REDUCTION, ELEMENTWISE):
        if near := [(far[kind], name not in names, len(found[name].nodes), name) for name, far in after.items() if kind in far]:
            names.append(min(near)[-1])
    return {f"{name}_then_moves": {"module": name, "step": tile // 4 + 1, **common} for name in dict.fromkeys(names)} if common else {}
