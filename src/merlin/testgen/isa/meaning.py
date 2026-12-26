"""The numbers that the steps of an operation give, from :mod:`merlin.contracts.numerics.computations`.

Every value has one axis for each index of the operation, of size one where it does not depend on the index. An element that
the steps do not define is NaN.
"""

from __future__ import annotations

import numpy as np

from merlin.contracts.isa.computations import (
    COMPUTATIONS, CONTRACTION, CONVERSION, CONVOLUTION, ELEMENTWISE, MOVEMENT, POOLING, REDUCTION, TRUTH,
)
from merlin.contracts.isa.steps import LOOKUPS, attributes_of, flow
from merlin.contracts.numerics.arrays import decode, encode
from merlin.contracts.numerics.computations import REFERENCES

from .sizes import Unsupported, terms

# The result has the numbers of the operand at the places that the indices of the operation give.
PLACED = {"copy", "transpose", "broadcast", "expand_dims", "fill"}
ALONG = {"reverse", "roll", "sort", "argsort", "repeat", "tril", "triu", "extract", "slice"}
PADDED = {"pad": "constant", "pad_reflect": "reflect", "pad_edge": "edge"}


def gap(record):
    """Why ``meaning`` does not have the result of an operation, or None if it does."""
    for step in flow(record):
        function = COMPUTATIONS[step.kind]
        known = {
            ELEMENTWISE: "f" in function.elements or step.kind in TRUTH, REDUCTION: True, CONVERSION: step.kind != "bitcast",
            MOVEMENT: step.kind in PLACED | ALONG | LOOKUPS | {*PADDED},
            CONTRACTION: True, CONVOLUTION: not step.attributes and "transposed" not in step.kind, POOLING: True,
        }.get(function.group, step.kind in ("softmax", "log_softmax"))
        if not known:
            return f"the generator does not compute {step.kind}"
    return None


def meaning(record, values, sizes, elements=None, slip=0.0):
    """The exact results of an operation on numbers: {result: float64}. ``elements`` has the type of each result, which is what
    a ``quantize`` step rounds to. Every operand is an array with the indices that the operation gives it. A sum starts from 0
    without its ``init``. ``slip`` changes every value between two steps by this part of it, up and down in turn, and
    one that the type of the result does not have is unknown."""
    maps, names, init = record["operands"], record["results"], record.get("init")
    loops = list(dict.fromkeys(name for axes in maps.values() for index in axes for name in terms(index)[0]))
    numbers = {**record.get("constants", {}), **values}
    held = {name: _on_loops(np.asarray(x, float), maps[name], loops, sizes) for name, x in numbers.items()}
    scalars = {name: float(x) for name, x in numbers.items() if not maps[name]}
    for number, step in enumerate(flow(record)):
        operands, goal = [held[name] for name in step.inputs], step.result if step.result in names else names[-1]
        if COMPUTATIONS[step.kind].group in (CONTRACTION, CONVOLUTION) and init in held:
            operands.append(held[init])
        kept = maps[goal] if step.axes is None else step.axes
        summed = tuple(place for place, index in enumerate(loops) if index not in kept)
        attributes = attributes_of(step, sizes, scalars)
        if COMPUTATIONS[step.kind].group == CONVERSION:
            found = _converted(step.kind, operands, (elements or {}).get(goal))
        elif COMPUTATIONS[step.kind].group == MOVEMENT:
            found = _moved(step, operands, attributes, loops)
        else:
            found = _computed(step, operands, attributes, loops, summed)
        for old, new in step.changed.items():
            found = np.swapaxes(found, loops.index(old), loops.index(new or old))
        if slip and step.result not in names and step.kind not in ("argmax", "argmin", "argsort"):
            found = np.where(np.abs(found) > elements[goal].max, np.nan, found * (1 + slip * (-1) ** number))
        held[step.result] = found
    return {name: _result(held[name], maps[name], loops, sizes) for name in names}


def _converted(kind, operands, element):
    x, factor = operands[0], operands[1] if len(operands) > 1 else 1.0
    x = x / factor if kind == "quantize" else x * factor
    return decode(encode(x, element), element) if kind == "quantize" and element else x


def _computed(step, operands, attributes, loops, summed):
    kind, function, x = step.kind, COMPUTATIONS[step.kind], operands[0]
    if function.group in (CONTRACTION, CONVOLUTION):
        return np.sum(x * operands[1], summed, keepdims=True) + (operands[2] if len(operands) > 2 else 0)
    if function.group == POOLING:
        places = [loops.index(index) for index in step.changed]
        last = tuple(range(-len(places), 0))
        x = np.moveaxis(x, places, last)
        y = REFERENCES[kind](x.reshape(-1, *x.shape[-len(places):], 1), **attributes)
        return np.moveaxis(y.reshape(*x.shape[:-len(places)], *y.shape[1:-1]), last, places)
    if function.group == ELEMENTWISE:
        truth = [":bool" in role or function.elements == "b" for role in function.operands]
        return np.asarray(REFERENCES[kind](*(part.astype(bool) if flag else part for part, flag in zip(operands, truth)),
                                           **attributes), float)
    if "axis" in attributes and kind not in ("argmax", "argmin"):       # softmax and the cumulative ones
        return REFERENCES[kind](x, axis=loops.index(attributes["axis"]))
    if kind in ("argmax", "argmin"):
        whole = np.moveaxis(x, summed, range(-len(summed), 0))
        found = REFERENCES[kind](whole.reshape(*whole.shape[:x.ndim - len(summed)], -1), axis=-1)
        return np.expand_dims(np.where(np.isnan(x).any(summed), np.nan, found), summed)
    return np.asarray(np.expand_dims(REFERENCES[kind](x.astype(bool) if kind in TRUTH else x, summed), summed), float)


def _moved(step, operands, attributes, loops):
    kind, x, axis = step.kind, operands[0], attributes.pop("axis", ())
    along = [loops.index(index) for index in ([axis] if isinstance(axis, str) else axis)]
    if kind in PLACED:
        return x
    if kind in LOOKUPS:
        return _look_up(x, operands[1], loops.index(next(iter(step.changed))))
    if kind == "extract":
        return np.take(x, [attributes["index"]], along[0])
    if kind == "slice":
        return _slice(x, along[0], **attributes)
    if kind in PADDED:
        for index, ends in attributes["amounts"].items():
            x = _pad(x, loops.index(index), ends, PADDED[kind], attributes.get("value"))
        return x
    if kind in ("tril", "triu"):
        pair = [loops.index(index) for index in list(step.axes)[-2:]]
        return np.moveaxis(REFERENCES[kind](np.moveaxis(x, pair, (-2, -1)), **attributes), (-2, -1), pair)
    return REFERENCES[kind](x, axis=along[0] if len(along) == 1 else tuple(along), **attributes)


def _look_up(table, index, place):
    table = np.swapaxes(table[..., None], place, -1)
    shape, size = np.broadcast_shapes(table.shape[:-1], index.shape), table.shape[-1]
    at = np.broadcast_to(np.where(np.isnan(index), -1, index).astype(np.int64), shape)
    found = np.take_along_axis(np.broadcast_to(table, (*shape, size)), np.clip(at, 0, size - 1)[..., None], -1)[..., 0]
    return np.where((at >= 0) & (at < size), found, np.nan)


def _slice(x, place, start=0, stop=None, step=1):
    at = np.arange(start, x.shape[place] if stop is None else stop, step)
    inside = (at >= 0) & (at < x.shape[place])
    return np.where(inside.reshape([-1 if axis == place else 1 for axis in range(x.ndim)]),
                    np.take(x, np.where(inside, at, 0), place), np.nan)


def _pad(x, place, ends, mode, value):
    cut = [slice(None)] * x.ndim
    cut[place] = slice(max(-ends[0], 0), x.shape[place] - max(-ends[1], 0))
    widths = [(0, 0)] * x.ndim
    widths[place] = [max(end, 0) for end in ends]
    return np.pad(x[tuple(cut)], widths, mode, **({"constant_values": value or 0} if mode == "constant" else {}))


def _on_loops(x, axes, loops, sizes):
    """An operand with one axis for each index of the operation, of size one where it does not have the index."""
    grid = {index: np.arange(sizes[index]).reshape([-1 if index == other else 1 for other in loops]) for index in loops}
    places = []
    for factors, subtracted in map(terms, axes):
        if any(sizes[name] for name in subtracted):
            raise Unsupported("an index with padding inside of it has no meaning here")
        places.append(sum(grid[index] * (sizes[factor] if factor else 1) for index, factor in factors.items()))
    return x[tuple(places)] if places else x


def _result(x, axes, loops, sizes):
    x = np.broadcast_to(x, [sizes[index] if index in axes else 1 for index in loops])
    kept = [index for index in loops if index in axes]
    return np.transpose(x.reshape([sizes[index] for index in kept]), [kept.index(index) for index in axes])
