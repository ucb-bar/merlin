"""Programs for a design that multiplies whole matrices of integers, or convolves whole images, in one operation (``Device.scaled``).

The first programs have one operation each. Every later one starts from the next operation of the list, and it is one of three kinds:

* the operation alone, with operands that are repeated, strides, dilations, padding and several images,
* several operations that share no value,
* a chain. An operation reads the int8 result of an earlier one, or an operand that an earlier one read as well. It reads them where the
  data flows, as its first operand or as either whole operand of an elementwise operation, and never as kernels, second factor or bias.
  Some results in between are results of the program too.

Sizes are drawn around the tile of the device. One program in ``LONG`` has a single operation with one long direction. With ``largest``
above three tiles, products and convolutions come alone and large, with up to ``MULTIPLICATIONS`` multiplications, so that
most of them do not fit into one use of the operation.

A scale brings most results into int8 (``fit``), or it is small and odd, so that many products end in one half (``halves``), or most
results saturate (``saturate``), or it is any scale of the design, with the smallest and the largest (``any``). The ratio of a sum of two
tensors with a scale each has either sign. Both tensors matter with most ratios, and with ``any`` it can be every one of the design.

If each kernel has its own scale, it is any FP32 number up to the largest scale of the design, also between two numbers of its format, and
``any`` has scales of 0 and tiny ones.

A bias has the size of the sums, or it is up to 64 times smaller or larger, and some are the numbers where 16 bits end, for a device
that adds it in two parts. A sum with its bias always fits into int32.

The expected results are those of the placed functions. An operation with a ``tolerance``, such as an average, may be off, and then this
holds for all results of a program. So it comes alone, or last in a chain that returns nothing else.
"""

from __future__ import annotations

from math import hypot, log2, prod, sqrt

import numpy as np

from merlin.compiler.interface.operation import WHOLE, Step, body
from merlin.compiler.interface.pooling import Pool
from merlin.compiler.interface.scaled import Scaled
from merlin.contracts.isa.operations import format_rows
from merlin.contracts.isa.realize import ScaledOffer, WindowOffer
from merlin.contracts.numerics.data_format import F32
from merlin.oot.grading.operation_programs import FAR, FEW, LONG, SEVERAL, _forms, _label, _shape, _size, program
from merlin.verification.reference import evaluate, parse

MULTIPLICATIONS = 1 << 26
SMALL = 1 << 19
WAYS, SHARES = ("fit", "halves", "saturate", "any"), (0.5, 0.25, 0.15, 0.1)
KERNELS, STRIDES, DILATIONS = (1, 2, 3, 3, 4, 5), (1, 1, 1, 2, 2, 3, 4, 8), (1, 1, 1, 2, 3)
AROUND_16_BITS = 32767, 32768, -32768, -32769
WINDOWS, MOVES = (1, 2, 2, 3, 3, 4, 5, 8), (1, 1, 2, 2, 3, 5)


def _numbers(rng, shape, most=128):
    """int8 numbers from -most to most. Some tensors only have the ends, 0 and 1."""
    low, high = -min(most, 128), min(most, 127)
    if rng.integers(4) == 0:
        return rng.choice(np.array([low, -1, 0, 1, high], np.int8), shape)
    return rng.integers(low, high, shape, np.int8, endpoint=True)


def _size_of(x):
    """The usual size of the numbers of a tensor, or of a number."""
    return float(np.sqrt(np.mean(np.square(x, dtype=float))))


def _wanted(rng, way, size, *ends):
    """A scale for integers of the usual size ``size``. ``ends`` are special scales, and the last two the smallest and the largest."""
    size = max(size, 1.0)
    if way == "halves":
        return min(2.0 ** int(log2(60 / size) // 1), 0.5) * rng.choice([1, 3, 5])
    if way == "any":
        return rng.choice([*ends, 2.0 ** rng.uniform(*map(log2, ends[-2:]))])
    return 127 / size * (rng.uniform(0.2, 0.7) if way == "fit" else rng.uniform(2, 20))


def _scale(rng, kind, way, size):
    """A scale of this type for integers of the usual size ``size``."""
    return kind.decode(kind.encode(float(_wanted(rng, way, size, kind.min_normal, kind.max))))


def _scales(rng, kind, way, sizes):
    """An FP32 scale for each kernel, whose sums have these sizes."""
    return np.array([min(_wanted(rng, way, size, 0.0, kind.min_positive, kind.max), kind.max) for size in sizes], np.float32)


def _ratio(rng, offer, way):
    """The scale of the first tensor of a sum divided by that of the second one. The settings may have no room for the largest ones."""
    kind = offer.ratio[1]
    if way == "halves":
        number = rng.choice([0.25, 0.5, 1, 1.5, 2, 3])
    elif way == "any":
        number = rng.choice([0, kind.min_positive, kind.max, 2.0 ** rng.uniform(log2(kind.min_positive), log2(kind.max))])
    else:
        number = 2.0 ** rng.uniform(-6, 6)
    ratio = kind.decode(kind.encode(float(number * rng.choice([1, -1]))))
    while not offer.holds(1.0, ratio):
        ratio /= 2
    return ratio


def _large(rng, count, largest, most):
    """Sizes with a product of up to ``most``. One of them can be as large as ``largest``, and the others share what is left."""
    sizes, left = [1] * count, most
    for place, side in enumerate(rng.permutation(count)):
        limit = max(1, min(largest, left if place == count - 1 else largest if not place else int(left ** (1 / (count - place)))))
        sizes[side] = int(rng.integers(-(-limit // 2), limit, endpoint=True))
        left //= sizes[side]
    return sizes


def _elementwise(target, offer, rng, way, x, sizes, plain, known):
    """A step on every element of a matrix, and its operands. ``known`` has other matrices that it may read."""
    shape = x.shape if x is not None else sizes or (_size(rng, target.tile), _size(rng, target.tile))
    forms, constants, scaled = _forms(offer, rng, plain), dict(offer.constants), "quantize" in offer.kinds
    if offer.ratio:
        forms = [WHOLE if loops is None and taken else loops for loops, (_, taken) in zip(forms, offer.operands)]
    if x is not None and WHOLE not in forms:
        forms[0] = WHOLE
    first = rng.choice([place for place, loops in enumerate(forms) if loops == WHOLE] or [0])
    others = [value for value in known if value.shape == shape]
    most = 16 if way == "halves" and offer.kinds.count("mul") > 1 else 128
    operands, arguments, read = [], [], []
    for place, loops in enumerate(forms[:len(forms) - scaled]):
        if loops is None:
            operands.append(constants[place] if place in constants else _ratio(rng, offer, way) if offer.ratio else
                            _number(target, offer, rng, place))
            read.append(operands[-1])
            continue
        if loops == WHOLE and x is not None and place == first:
            value = x
        elif loops == WHOLE and others and rng.integers(2):
            value = others[rng.integers(len(others))]
        else:
            value = _numbers(rng, [shape[loop] for loop in loops], most)
        operands.append(loops)
        arguments.append(value)
        read.append(value)
    if offer.kinds == ("max", "min"):
        operands[1:] = sorted(operands[1:])
    if scaled:
        size, *rest = map(_size_of, read)
        for kind, other in zip(offer.kinds, rest):
            size = hypot(size, other) if kind == "add" else size * other if kind == "mul" else size
        operands.append(_scale(rng, offer.scale[1] if offer.scale else F32, way, size))
        while offer.ratio and not offer.holds(operands[-1], operands[offer.ratio[0]]):
            operands[-1] *= 2
    return Step(offer.operation, offer.kinds, tuple(operands), *shape, offer.elements, ties=offer.ties), arguments


def _number(target, offer, rng, place):
    """An integer that the operation takes for a whole operand. Without a scale at the end, the result has to hold it too."""
    record, key = target.operations[offer.operation], offer.operands[place][0]
    names = {used[key] for used, _ in format_rows(record)}
    kinds = [max((target.formats[name].element for name in names), key=lambda kind: kind.bits)]
    if "quantize" not in offer.kinds:
        kinds.append(target.formats[dict(offer.formats)[offer.results[0][0]]].element)
    return float(rng.integers(max(-1000, *(kind.min for kind in kinds)), min(1000, *(kind.max for kind in kinds)), endpoint=True))


def _window(offer, rng, spatial, plain, sizes, moves, dilations=(1,)):
    """The size, strides, dilations and padding of a window that fits an image, and the size of the result."""
    while True:
        window = [int(size) for size in rng.choice(sizes, 2)]
        strides, dilation = ([1, 1] if plain else [int(size) for size in rng.choice(values, 2)] for values in (moves, dilations))
        spans = [(size - 1) * step + 1 for size, step in zip(window, dilation)]
        pads = [0] * 4 if plain or rng.integers(3) == 0 else [int(rng.integers(0, span)) for span in spans * 2]
        result = [(size + before + after - span) // stride + 1 for size, before, after, span, stride in zip(
            spatial, pads, pads[2:], spans, strides)]
        geometry = (window, strides, dilation, pads) if len(dilations) > 1 else (window, strides, pads)
        if min(result) > 0 and offer.fits(*geometry):
            return *map(tuple, geometry), result


def _pool(target, offer, rng, x, sizes, plain):
    """A step that pools an image, and the image."""
    if x is None:
        *spatial, channels = sizes or (*(int(size) for size in rng.integers(1, 2 * target.tile, 2)), _size(rng, target.tile))
        x = _numbers(rng, (1 if plain else int(rng.integers(1, 3)), *spatial, channels))
    window, strides, pads, _ = _window(offer, rng, x.shape[1:3], plain, WINDOWS, MOVES)
    return Pool(offer.operation, offer.kinds, x.shape, window, strides, offer.element, pads, offer.ties), [x]


def _product(target, offer, rng, way, x, sizes, plain, most):
    """A step that multiplies matrices or convolves an image, and its operands."""
    window, convolves = {}, offer.kinds[0] != "matmul"
    while True:
        if sizes:
            drawn = sizes(3 + convolves) if callable(sizes) else sizes
        else:
            drawn = [*(rng.integers(1, 2 * target.tile, 2) if convolves else [_size(rng, target.tile)]),
                     *(_size(rng, target.tile) for _ in range(2))]
        *spatial, depth, count = map(int, drawn)
        images = 1 if plain or sizes else int(rng.choice([1, 1, 2, 3]))
        if x is not None:
            *spatial, depth = x.shape
            images = spatial.pop(0) if convolves else images
        shapes = ((*spatial, depth), (depth, count))
        if convolves:
            kernel, strides, dilations, pads, result = _window(
                offer, rng, spatial, plain, KERNELS[:4] if sizes else KERNELS, STRIDES, DILATIONS)
            shapes = (images, *spatial, depth), (*kernel, depth, count)
            window = {"strides": strides, "dilations": dilations, "pads": pads}
        summed = prod(shapes[1][:-1])
        if (images * prod(result) if convolves else spatial[0]) * summed * count <= most:
            break
    most = max(1, round(sqrt(100 / sqrt(summed)))) if way == "halves" else 128
    x = _numbers(rng, shapes[0], most) if x is None else x
    arguments = [x, _numbers(rng, shapes[1], most)]
    size, bias = prod(map(_size_of, arguments)) * sqrt(summed), offer.bias and np.dtype(offer.bias.replace("i", "int"))
    if bias:
        room = min(np.iinfo(bias).max, np.iinfo(np.int32).max - (summed << 14))
        limit = min(room, int(size * (2 if way == "halves" else 2 ** rng.uniform(-6, 6))) + 1)
        drawn, ends = rng.integers(-limit, limit, count, bias, endpoint=True), rng.choice(np.clip(AROUND_16_BITS, -room, room), count)
        arguments.append(drawn if way == "halves" else np.where(rng.integers(8, size=count) == 0, ends.astype(bias), drawn))
    if offer.per_channel:
        arguments.append(_scales(rng, offer.scale, way, np.hypot(size, arguments[2] if bias else [0] * count)))
    elif bias:
        size = hypot(size, _size_of(arguments[-1]))
    scale = None if offer.per_channel else _scale(rng, offer.scale, way, size)
    return Scaled(offer.operation, offer.kinds, *shapes, scale, offer.elements, offer.bias, ties=offer.ties, **window), arguments


def _step(target, offer, rng, *, x=None, sizes=None, plain=False, most=SMALL, known=()):
    way = "fit" if plain else str(rng.choice(WAYS, p=SHARES))
    if isinstance(offer, WindowOffer):
        return _pool(target, offer, rng, x, sizes, plain)
    if isinstance(offer, ScaledOffer):
        return _product(target, offer, rng, way, x, sizes, plain, most)
    return _elementwise(target, offer, rng, way, x, sizes, plain, known)


def _sides(offer):
    """How many sizes a step with this operation has."""
    return 2 if not isinstance(offer, (WindowOffer, ScaledOffer)) else 3 + (isinstance(offer, ScaledOffer) and offer.kinds[0] != "matmul")


def _on_images(offer):
    return isinstance(offer, WindowOffer) or isinstance(offer, ScaledOffer) and offer.kinds[0] != "matmul"


def _exact(offer):
    """Does the operation have to give exactly what its placed function computes?"""
    return getattr(offer, "tolerance", None) is None


def _results(step, arguments):
    """What one step gives."""
    from xdsl.dialects import builtin, func
    from xdsl.ir import Region

    return evaluate(builtin.ModuleOp([func.FuncOp("forward", step.types(), Region(body(step)))]), arguments)


def _chain(target, offers, rng):
    """Steps that read results of each other, what they read, the arguments, and which results the program returns although a step reads
    them."""
    alone = not all(map(_exact, offers))
    steps, uses, values, flowing, last = [], [], {}, [], None
    for offer in offers:
        x = last if last is None or alone or rng.integers(3) else flowing[rng.integers(len(flowing))]
        step, arguments = _step(target, offer, rng, x=x, known=flowing)
        for value in arguments:
            if not any(value is other for other in values.values()):
                values[sum(isinstance(key, int) for key in values)] = value
        uses.append([next(key for key, other in values.items() if other is value) for value in arguments])
        last, = _results(step, arguments)
        values[len(steps), 0] = last
        steps.append(step)
        flowing += [value for value, kind in zip(arguments, step.operands) if kind in ("whole", WHOLE) and value is not None][:1] + [last]
    read = {key for used in uses for key in used if not isinstance(key, int)}
    also = {key for key in sorted(read) if not alone and rng.integers(2)}
    return steps, uses, [value for key, value in values.items() if isinstance(key, int)], also


def draw(target, offers, number, rng, largest):
    """Program ``number`` as :func:`merlin.oot.grading.operation_programs.draw` returns it. ``offers`` has those of each operation."""
    names, design, tile = list(offers), target.design, target.tile
    long, number = number % LONG == LONG - 1, number - number // LONG
    offer = offers[names[rng.integers(len(names)) if long else number % len(names)]][0]
    exact = [found[0] for found in offers.values() if _exact(found[0])]
    plain, uses, also = number < len(names) and not long, None, ()
    if long:
        sizes = [int(size) for size in rng.integers(*FEW, _sides(offer), endpoint=True)]
        sizes[rng.integers(len(sizes))] = int(rng.integers(FAR[0] * tile, FAR[1] * tile, endpoint=True))
        rows, label = [_step(target, offer, rng, sizes=sizes)], f"long_{offer.operation}"
    elif isinstance(offer, ScaledOffer) and largest > 3 * tile:
        rows = [_step(target, offer, rng, most=MULTIPLICATIONS, sizes=lambda count: _large(rng, count, largest, MULTIPLICATIONS))]
        label = f"large_{offer.operation}"
    else:
        kind = "alone" if plain else str(rng.choice(["alone", "several", "chain"]))
        others = [] if kind == "alone" else [other for other in exact if other is not offer and (
            kind == "several" or _on_images(other) == _on_images(offer))]
        chosen = [others[place] for place in rng.permutation(len(others))[:rng.integers(1, SEVERAL)]]
        if offer in exact:
            chosen.insert(rng.integers(len(chosen) + 1) if kind == "chain" else 0, offer)
        else:
            chosen, kind = (chosen if kind == "chain" else []) + [offer], "chain" if kind == "chain" else "alone"
        label = f"{offer.operation}_chain_{len(chosen)}" if kind == "chain" else _label(chosen)
        if kind == "chain":
            steps, uses, arguments, also = _chain(target, chosen, rng)
            rows = [(step,) for step in steps]
        else:
            rows = [_step(target, other, rng, plain=plain) for other in chosen]
    if uses is None:
        arguments = [value for _, own in rows for value in own]
    text = program(design, [row[0] for row in rows], uses, also)
    results, tolerance = evaluate(parse(text), arguments), getattr(offer, "tolerance", None)
    return (label, text, _shape(rows), arguments, [value.astype(float) for value in results] if tolerance else results,
            design.numerics["tolerances"][tolerance] if tolerance else None)
