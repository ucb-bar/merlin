"""Search the installed ATen registry for calls that a design may execute."""

from __future__ import annotations

import ast
import itertools
import math
import warnings
from collections import Counter
from dataclasses import dataclass, field, replace

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from merlin.testgen.support.windows import WindowProduct

WINDOW = ["input", "weight", "bias", "stride", "padding", "dilation"]
CONSTANTS = {"index": torch.int64, "mask": torch.bool}
TENSORS = ("Tensor", "List[Tensor]", "List[Optional[Tensor]]")
META_CALLS = 400
ACCEPTED = 24
TRACED = 6
LAYOUTS = 64
VARIED = 12
WORKLOAD_ELEMENTS = 1 << 16  # A larger recorded call shows nothing that a smaller one or a hardware limit does not.
FACTORS = (-3, 5, 7)
OTHER_LISTS = 3  # A longer list names axes or repeats a tensor, so larger numbers in it only make the call larger.
SCALARS = (  # Negative, whole, fractional, tiny and huge.
    lambda rng: rng.choice((-rng.randint(1, 100), -rng.uniform(0.01, 100))),
    lambda rng: rng.randint(2, 127),
    lambda rng: rng.choice((rng.uniform(0.01, 1), rng.uniform(1, 100))),
    lambda rng: rng.choice((-1, 1)) * 10 ** rng.uniform(-30, -6),
    lambda rng: rng.choice((rng.randint(1 << 20, (1 << 31) - 1), 10 ** rng.uniform(5, 30))),
)


def _below_one():
    """The least whole number whose product with its own binary32 inverse is just below one, not one."""
    return next(n for n in itertools.count(2) if torch.tensor(1 / n, dtype=torch.float32) * n < 1)


# Negative and whole, a fraction, zero, and a whole number that makes the result a float. A quotient by any but zero rounds.
CLASSES = (-_below_one(), 0.1, 0, float(_below_one()))


def extremes(bits):
    """A tiny and a huge scalar by which a ``bits``-bit integer can be divided and multiplied in binary32, and a whole one.

    The result is finite and fits in no integer type, or rounds to zero. Neither is a power of two, whose inverse is exact.
    The whole number fits in ``bits`` bits, and none of its bytes is zero.
    """
    far = 1.5 * 2.0 ** (127 - bits)
    return -1 / far, far, (1 << bits - 1) // 3


@dataclass(frozen=True)
class Slot:
    """A tensor argument: program input data, or a constant index map or mask."""

    shape: tuple[int, ...]
    role: str = "data"
    wide: bool = False  # In a program with two input types, this input has the wider one.


@dataclass(frozen=True)
class Call:
    overload: str
    args: tuple
    kwargs: tuple = ()
    source: str = "schema"
    lowest: bool = False  # Every input holds the smallest value of its type.
    seed: int = 42  # Of the input values.

    def __str__(self):
        def show(value):
            if isinstance(value, Slot):
                return f"{'wide ' * value.wide}{value.role}{list(value.shape)}"
            return f"[{', '.join(map(show, value))}]" if isinstance(value, tuple) else str(value)

        return f"{self.overload}({', '.join([*map(show, self.args), *(f'{k}={show(v)}' for k, v in self.kwargs)])})"

    def slots(self):
        return [v for v in _leaves((self.args, [v for _, v in self.kwargs])) if isinstance(v, Slot)]

    def rank(self):
        return max((len(slot.shape) for slot in self.slots()), default=0)

    def __call__(self, *tensors):
        """Run the overload with one tensor per slot, in slot order."""
        tensors = iter(tensors)
        args = _bind(self.args, tensors)
        return resolve(self.overload)(*args, **{name: _bind(value, tensors) for name, value in self.kwargs})


@dataclass
class Screen:
    """What the meta device said about one overload."""

    calls: list[Call] = field(default_factory=list)
    refusals: Counter = field(default_factory=Counter)
    traced: list[Call] = field(default_factory=list)
    telling: list[Call] = field(default_factory=list)  # Traced from a call whose arguments a lowering cannot ignore or swap.


class Unfillable(ValueError):
    """Neither the schema nor the design supplies a value of this argument type."""


def _leaves(value):
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _bind(value, tensors):
    if isinstance(value, Slot):
        return next(tensors)
    if isinstance(value, (tuple, list)):
        return [_bind(item, tensors) for item in value]
    return value


def _freeze(value):
    return tuple(map(_freeze, value)) if isinstance(value, (tuple, list)) else value


def resolve(overload):
    _, name, variant = overload.split(".")
    return getattr(getattr(torch.ops.aten, name), variant)


def functional_schemas():
    """The installed inventory, the overloads that only return tensors, and why the others do not qualify."""
    from m2m.coverage import registry

    inventory = registry()
    excluded = {}
    for key in inventory:
        schema = resolve(key)._schema
        if schema.is_mutable:
            excluded[key] = "mutates_an_argument"
        elif not torch._C._dispatch_has_kernel(f"{schema.name}.{schema.overload_name}".rstrip(".")):
            excluded[key] = "torchscript_only"
        elif not schema.returns or any(str(r.type) not in ("Tensor", "List[Tensor]") for r in schema.returns):
            excluded[key] = "returns_no_tensor"
    return inventory, [key for key in inventory if key not in excluded], excluded


def tile_axes(tile):
    """Three extents that cross the tile edge and differ from each other."""
    return tile + 1, tile + 2, tile + 3


def probe_shapes(tile):
    """Shapes by rank, most telling rank first. Matrix axes and channels cross the tile edge."""
    channels, filters, _ = m, k, n = tile_axes(tile)
    batch, window, extent = 2, 3, 7
    return [
        [(m, k), (k, n), (m, n), (n, k)],
        [(batch, channels, extent, extent), (filters, channels, window, window), (channels, filters, window, window)],
        [(batch, m, k), (batch, k, n), (batch, m, n), (n, m, window)],
        [(k,), (m,), (n,)],
        [(batch, channels, *[extent] * 3), (filters, channels, *[window] * 3)],
        [()],
    ]


def _of_total(sizes, total):
    """Index tuples below ``sizes`` that sum to ``total``."""
    if not sizes:
        if not total:
            yield ()
        return
    for i in range(min(total, sizes[0] - 1) + 1):
        for rest in _of_total(sizes[1:], total - i):
            yield (i, *rest)


def _layouts(count, shapes):
    """(cost, slots) for ``count`` tensors: equal ranks, mixed ranks, and one constant index or mask."""
    pools = shapes
    if count > 1:
        low = sorted((s for group in shapes for s in group if len(s) < 2), key=len, reverse=True)
        pools = [*shapes, [shapes[0][0], *low], [group[0] for group in shapes]]
    found = {}
    for rank, pool in enumerate(pools):
        ordered = ((total, picks) for total in range(7) for picks in _of_total([len(pool)] * count, total))
        for total, picks in itertools.islice(ordered, LAYOUTS):
            found.setdefault(tuple(Slot(pool[i]) for i in picks), total + rank % len(shapes))
    for slots, cost in list(found.items()) if count > 1 else ():
        for i, slot in enumerate(slots):
            for role in CONSTANTS:
                found[*slots[:i], replace(slot, role=role), *slots[i+1:]] = cost + 3
    return sorted(((cost, slots) for slots, cost in found.items()), key=lambda row: row[0])


def _lists(shape, length):
    """Axis lists, extents and window parameters that suit ``shape``; windows come first above rank two."""
    rank, spatial = len(shape), max(len(shape) - 2, 1)
    windows = [[v] * n for n in dict.fromkeys([length or spatial, spatial, 2 * spatial]) for v in (1, 0, 2)]
    axes = [[0], list(range(rank))[::-1], list(shape), [2, *shape], list(shape)[::-1], [math.prod(shape)],
            [2] * rank, [math.prod(shape[i+1:]) for i in range(rank)], [1, *(s - 1 for s in shape[:1])]]
    return [list(v) for v in dict.fromkeys(map(tuple, axes + windows if rank < 3 else windows + axes))]


def _values(argument, shapes, result_dtypes):
    kind, shape = str(argument.real_type), shapes[0] if shapes else (2, 3)
    optional = kind.startswith("Optional[")
    if optional:
        kind = kind[len("Optional["):-1]
    values = {
        "int": [0, 1, 2, -1], "bool": [False, True], "number": [2, 1, -1], "float": [1.0, 0.5, 2.0],
        "ScalarType": list(result_dtypes), "List[int]": _lists(shape, argument.N),
        "List[float]": [[2.0] * max(len(shape) - 2, 1)], "List[number]": [[2], [2, 2]],
        "List[bool]": [[True] * (argument.N or 1)], "Tensor": [Slot(s) for s in dict.fromkeys(shapes)],
    }.get(kind, [])
    if argument.has_default_value():
        return [argument.default_value, *(v for v in values if v != argument.default_value)]
    if not values and not optional:
        raise Unfillable(kind)
    return [None, *values] if optional else values


def candidate_calls(overload, shapes, result_dtypes):
    """Calls with default options, in order of distance from the first value of every required argument."""
    arguments = resolve(overload)._schema.arguments
    counts = [{"List[Tensor]": 2}.get(str(a.real_type), 1)
              if not a.has_default_value() and str(a.real_type) in TENSORS else 0 for a in arguments]
    layouts = _layouts(sum(counts), shapes) if sum(counts) else [(0, ())]
    choices = [[None if n else [a.default_value] if a.has_default_value()
                else _values(a, [s.shape for s in slots], result_dtypes)
                for a, n in zip(arguments, counts, strict=True)] for _, slots in layouts]
    for total in itertools.count():
        reachable = False
        for (cost, slots), values in zip(layouts, choices, strict=True):
            sizes = [len(v) if v else 1 for v in values]
            reachable |= cost + sum(sizes) - len(sizes) > total
            for picks in _of_total(sizes, total - cost) if cost <= total else ():
                tensors = iter(slots)
                filled = [
                    values[i][pick] if not n else next(tensors) if str(a.real_type) == "Tensor"
                    else tuple(itertools.islice(tensors, n))
                    for i, (a, n, pick) in enumerate(zip(arguments, counts, picks, strict=True))
                ]
                yield _call(overload, arguments, filled)
        if not reachable:
            return


def _call(overload, arguments, values):
    split = next((i for i, a in enumerate(arguments) if a.kwarg_only), len(arguments))
    return Call(overload, _freeze(values[:split]),
                tuple((a.name, _freeze(v)) for a, v in zip(arguments[split:], values[split:], strict=True)))


def _arguments(call):
    """The schema's arguments and the value of each one, given or by default."""
    arguments = resolve(call.overload)._schema.arguments
    given = dict(zip((a.name for a in arguments), call.args, strict=False)) | dict(call.kwargs)
    return arguments, [given.get(a.name, a.default_value) for a in arguments]


def _with_argument(call, place, value):
    arguments, values = _arguments(call)
    return _call(call.overload, arguments, [*values[:place], value, *values[place+1:]])


def variants(call, result_dtypes):
    """The same call with one option changed, or with one of several tensors a constant index map or mask."""
    shapes = [s.shape for s in call.slots()]
    for i, (argument, value) in enumerate(zip(*_arguments(call), strict=True)):
        if argument.has_default_value():
            for other in _values(argument, shapes, result_dtypes)[1:]:
                yield _with_argument(call, i, other)
        elif isinstance(value, Slot) and len(shapes) > 1:
            for role in CONSTANTS:
                yield _with_argument(call, i, replace(value, role=role))


def widened(call, result_types=()):
    """The same call with all its inputs in the wider type, and with only the first or only the second of several.

    If the call names no result type, it is also yielded with each of ``result_types``.
    """
    opened = [a.name for a in resolve(call.overload)._schema.arguments
              if str(a.real_type) == "Optional[ScalarType]" and dict(call.kwargs).get(a.name) is None]
    data = [i for i, slot in enumerate(call.slots()) if slot.role == "data"]
    for wide in (data, *([i] for i in data[:2] if len(data) > 1)):
        typed = replace(_with_slots(call, [replace(s, wide=i in wide) for i, s in enumerate(call.slots())]), source="wide")
        yield typed
        for name, result in itertools.product(opened, result_types):
            yield replace(typed, kwargs=tuple((dict(typed.kwargs) | {name: result}).items()))


def rescaled(call, scalars=CLASSES):
    """``(argument, scalar, call)`` for each number argument, given or by default, which each scalar replaces."""
    for i, (argument, value) in enumerate(zip(*_arguments(call), strict=True)):
        given = value is not None or i < len(call.args) or argument.name in dict(call.kwargs)
        if given and str(argument.real_type) in ("number", "Optional[number]"):
            for scalar in scalars:
                yield argument.name, scalar, replace(_with_argument(call, i, scalar), source="scalar")


def optioned(call, dtype):
    """``(argument, call)`` for each option that a program can show on its own, set to its other value.

    A flag is flipped, a number that replaces a computed one is left out, a result type becomes ``dtype``, and a tensor
    that may be absent is present.
    """
    extents = sorted({size for slot in call.slots() for size in slot.shape})
    for i, (argument, value) in enumerate(zip(*_arguments(call), strict=True)):
        kind = str(argument.real_type)
        others = [not value] if kind == "bool" else []
        if kind.startswith("Optional["):
            others = [None] if value is not None else {
                "Optional[ScalarType]": [dtype], "Optional[Tensor]": [Slot((n,)) for n in extents]}.get(kind, [])
        for other in others:
            yield argument.name, replace(_with_argument(call, i, other), source="option")


def told_apart(call, accepts, rng=None, only=None):
    """The same call with other integers wherever a lowering could ignore or swap them unnoticed.

    An integer at zero or at its default gets another value, and so does one that an earlier call of this function set to
    one, as a power. A list with equal entries gets different ones. An axis changes with a number of groups that divides
    it, a start that moves a smaller tensor inside it, or split sizes that add up to it. ``accepts`` limits all changes.
    With ``rng`` the values are random, and so are lists of any length. ``only`` changes that argument alone, or only the
    ``shape`` of the tensors.
    """
    arguments, values = _arguments(call)
    rank, lists, again = max(call.rank(), 1), 0, call.source == "told"
    for i, argument in enumerate(arguments):
        if only in (None, argument.name):
            value = None if again and values[i] == 1 and not argument.has_default_value() else values[i]
            for choice in _telling_values(argument, value, rank, rng, i, lists):
                trial = _with_argument(call, i, choice)
                trials = [trial, *(_fitted(trial, choice) if type(choice) is int and choice > 0 else ()),
                          *([_refilled(trial, sum(values[i]), sum(choice))] if type(choice) is tuple and values[i] else ())]
                if (found := next(filter(accepts, trials), None)) is not None:
                    call = replace(found, source="told", seed=call.seed)
                    _, values = _arguments(call)
                    break
        lists += str(argument.real_type) == "List[int]"
    if not rng and only in (None, "shape"):
        for index, shape in _uneven([slot.shape for slot in call.slots()]):
            trial = _reshaped(call, [shape if i == index else slot.shape for i, slot in enumerate(call.slots())])
            if accepts(trial):
                call = replace(trial, source="told")
    return call


def _uneven(shapes):
    """Other shapes of one tensor: a window or image with two different sides, a window smaller than its image, and a
    second operand that repeats its only row."""
    for i, shape in enumerate(shapes):
        if len(shape) > 3 and shape[-2] == shape[-1] > 2:
            yield i, (*shape[:-2], shape[-2] - 1, shape[-1])
        if i and len(shape) > 2 and shape[2:] == shapes[0][2:] and min(shape[2:]) > 3:
            yield i, (*shape[:2], *(max(size // 2 - axis, 1) for axis, size in enumerate(shape[2:])))
        if i and len(shape) > 1 and shape == shapes[0]:
            yield i, shape[-1:]


def _telling_values(argument, value, rank, rng, place, lists):
    """Other values for one argument, the ``place``-th of its call and preceded by ``lists`` lists of integers.

    Numbers fall by half from one list to the next, so that a window is larger than its stride, and that than its padding.
    """
    kind, default = str(argument.real_type), _freeze(argument.default_value if argument.has_default_value() else None)
    if kind.startswith("Optional["):
        kind = kind[len("Optional["):-1]
    if kind == "int" and value in (0, None, default):
        choices = [v for v in ((3, 2, 1, -1) if value is None else (1, 2, -1, 3)) if v != value]
        return rng.sample(choices, len(choices)) if rng else choices
    if kind == "number" and value in (0, 1, None, default):
        first = rng.randrange(len(FACTORS)) if rng else place % len(FACTORS)
        return [*FACTORS[first:], *FACTORS[:first]]
    if kind != "List[int]":
        return []
    count, free = len(value or ()) or argument.N or 1, argument.N in (None, 1)
    if rng:
        axes = [rng.sample(range(rank), rng.randint(1, rank)) for _ in range(3 * free)]
        return [tuple(v) for v in (*axes, *(rng.sample(range(count + 1), count) for _ in range(3)))]
    if count == 1:
        choices = (3, 2, 1) if value and not lists else (2, 1, 3)
        return [(v,) for v in choices if (v,) != value] if not value or value[0] in (0, 1, default) else []
    if value and len(set(value)) == count:
        return []
    up, halved = tuple(range(count + 1)), tuple(2 * (i + 1) >> lists for i in range(count))
    falling = [halved, halved[::-1]] if count <= OTHER_LISTS and lists < OTHER_LISTS else []
    return [*falling, up[1:], up[1:][::-1], up[:-1], up[:-1][::-1]]


def _fitted(call, number):
    """The call with one axis of one tensor ``number`` times as long, or that much shorter."""
    shapes = [slot.shape for slot in call.slots()]
    for change in (lambda size: size * number, lambda size: size - number):
        for i, shape in enumerate(shapes):
            for axis, size in enumerate(shape):
                if change(size) > 0:
                    fitted = (*shape[:axis], change(size), *shape[axis+1:])
                    yield _reshaped(call, [*shapes[:i], fitted, *shapes[i+1:]])


def _refilled(call, total, other):
    """The call with each axis of length ``total`` changed to ``other``."""
    return _reshaped(call, [tuple(other if size == total else size for size in slot.shape) for slot in call.slots()])


def changed(call, other):
    """The names of the arguments that differ between two calls of one overload, and ``shape`` if a tensor's shape does."""
    names = [a.name for a, given, wanted in zip(*_arguments(call), _arguments(other)[1], strict=True)
             if str(a.real_type) not in TENSORS and _freeze(given) != _freeze(wanted)]
    return names + ["shape"] * ([s.shape for s in call.slots()] != [s.shape for s in other.slots()])


def longer(call):
    """A call that reads one tensor, with each axis one longer in turn, last axis first.

    PyTorch aborts on some calls whose tensors do not fit together, which the meta device accepts.
    """
    if len(shapes := [slot.shape for slot in call.slots()]) == 1:
        for axis in reversed(range(len(shapes[0]))):
            yield _reshaped(call, [(*shapes[0][:axis], shapes[0][axis] + 1, *shapes[0][axis+1:])])


def _reshaped(call, shapes):
    return _with_slots(call, [replace(slot, shape=shape) for slot, shape in zip(call.slots(), shapes, strict=True)])


def _with_slots(call, slots):
    slots = iter(slots)

    def change(value):
        if isinstance(value, Slot):
            return next(slots)
        return tuple(map(change, value)) if isinstance(value, tuple) else value

    return replace(call, args=change(call.args), kwargs=change(call.kwargs))


def resized(call, sizes):
    """The same call with each extent in ``sizes`` replaced everywhere, so that equal axes stay equal."""
    def change(value):
        if isinstance(value, Slot):
            return replace(value, shape=change(value.shape))
        if isinstance(value, tuple):
            return tuple(map(change, value))
        return sizes.get(value, value) if type(value) is int else value

    return replace(call, args=change(call.args), kwargs=change(call.kwargs), source="limit")


def fitted(call, dtype, shape):
    """The same call resized so that its one matrix result holds a tensor of ``shape`` row by row, or None."""
    def results(call):
        return [result for result, _ in accept(call, (dtype,)).get(dtype, ())]

    found, wanted = results(call), (math.prod(shape[:-1]), *shape[-1:])
    if len(found) != 1 or not len(found[0]) == len(wanted) == 2:
        return None
    sized = resized(call, dict(zip(found[0], wanted, strict=True)))
    return sized if results(sized) == [wanted] and runs(sized, (dtype,)) else None


def lengthened(call, length):
    """The same call with another length for the first axis of its first input alone."""
    first, *rest = call.slots()
    return replace(_with_slots(call, [replace(first, shape=(length, *first.shape[1:])), *rest]), source="limit")


def drawn(call, rng, tile, longest=None):
    """The same call with random lengths for the axes that cross the tile, one random number, and random inputs.

    One draw in three has an axis longer than ``longest``, the elements that one transfer moves.
    """
    lengths = rng.sample(range(1, 3 * tile), 3)
    if longest and rng.random() < 1 / 3:
        lengths[rng.randrange(3)] += longest
    call = resized(call, dict(zip(tile_axes(tile), lengths, strict=True)))
    calls = [scaled for _, _, scaled in rescaled(call, (rng.choice(SCALARS)(rng),))] or [call]
    return replace(rng.choice(calls), seed=rng.randrange(1 << 32), source="draw")


def emptied(call):
    """The call with one length zero in every input, or with one input that has no rows.

    The inputs of a call traced from a gradient depend on each other, so none of them is emptied alone.
    """
    slots = call.slots()
    yield from (resized(call, {size: 0}) for size in sorted({size for slot in slots for size in slot.shape}))
    for emptied_slot in range(len(slots) if not call.source.startswith("aten.") else 0):
        shapes = [(0, *s.shape[1:]) if i == emptied_slot and s.shape else s.shape for i, s in enumerate(slots)]
        yield replace(_reshaped(call, shapes), source="limit")


def workload_calls(sites):
    """The distinct calls that captured workloads make, from their recorded signatures, smallest first.

    Also returns why the others are not tried, as ``{reason: {overload: count}}``.
    """
    calls, dropped = {}, {}

    def drop(reason, overload):
        dropped.setdefault(reason, Counter())[overload] += 1

    for site in sites:
        try:
            arguments = resolve(site["overload"])._schema.arguments
            given = dict(zip([a.name for a in arguments], site["args"], strict=False)) | site["kwargs"]
            values = [_recorded(given[a.name], str(a.real_type)) if a.name in given else a.default_value
                      for a in arguments]
        except (AttributeError, ValueError, SyntaxError) as error:
            drop(f"unreadable:{type(error).__name__}", site["overload"])
            continue
        call = replace(_call(site["overload"], arguments, values), source="workload")
        calls[call] = sum(math.prod(slot.shape) for slot in call.slots())
    for call, size in calls.items():
        if size > WORKLOAD_ELEMENTS:
            drop(f"more_than_{WORKLOAD_ELEMENTS}_elements", call.overload)
    return sorted((call for call, size in calls.items() if size <= WORKLOAD_ELEMENTS), key=calls.get), dropped


def _recorded(value, kind):
    """Read back one argument of type ``kind`` from ``m2m.coverage.signature``."""
    if isinstance(value, dict):
        role = next((name for name, dtype in CONSTANTS.items() if str(dtype) == value["dtype"]), "data")
        return Slot(tuple(map(int, value["shape"])), role)
    if isinstance(value, list):
        return tuple(_recorded(item, kind) for item in value)
    if value != "None" and kind in ("str", "Optional[str]"):
        return value
    if value.startswith("torch."):
        return getattr(torch, value.removeprefix("torch."))
    return ast.literal_eval(value)


def tensors_of(result):
    """The tensors a call returned. A gradient that was not requested is None."""
    return [v for v in _leaves(result) if v is not None]


def _signature(result):
    values = tensors_of(result)
    if (not values or any(not isinstance(v, torch.Tensor) or v.layout != torch.strided or not v.numel()
                          or v.dtype.is_complex or v.is_quantized for v in values)):
        return None
    return tuple((tuple(v.shape), v.dtype) for v in values)


def accept(call, dtypes, refusals=None):
    """Result signatures by input type, for the types whose abstract kernel returns nonempty strided tensors."""
    accepted, refusals = {}, Counter() if refusals is None else refusals
    for dtype in dtypes:
        try:
            with warnings.catch_warnings(), torch.no_grad():
                warnings.simplefilter("ignore")
                signature = _signature(call(*_meta(call, dtype)))
        except Exception as error:
            refusals["meta_refused:" + type(error).__name__] += 1
            continue
        if signature is None:
            refusals["result_not_dense"] += 1
        else:
            accepted[dtype] = signature
    return accepted


def elements(call, dtype):
    """How many elements the inputs and results of a call hold together, or none when the abstract kernel refuses it."""
    try:
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter("ignore")
            inputs = _meta(call, dtype)
            return sum(t.numel() for t in (*inputs, *tensors_of(call(*inputs))))
    except Exception:
        return 0


def runs(call, dtypes):
    """Whether PyTorch executes the call for one of the types. An abstract kernel accepts shapes that a real one refuses."""
    for dtype in accept(call, dtypes):
        try:
            with warnings.catch_warnings(), torch.no_grad():
                warnings.simplefilter("ignore")
                call(*(torch.zeros_like(t, device="cpu") for t in _meta(call, dtype)))
            return True
        except Exception:
            continue
    return False


def _meta(call, dtype):
    return [torch.empty(s.shape, device="meta", dtype=CONSTANTS.get(s.role, dtype)) for s in call.slots()]


def _geometry(call, accepted=None):
    """Which axes are equal, not how long they are."""
    names = {}
    shapes = [(s.role, s.shape) for s in call.slots()]
    for dtype, signature in (accepted or {}).items():
        shapes += [((dtype, result), shape) for shape, result in signature]
    return tuple((role, tuple(names.setdefault(size, len(names)) for size in shape)) for role, shape in shapes)


class _Recorder(TorchDispatchMode):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.calls = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        slots = tuple((name, _slots(value)) for name, value in kwargs.items())
        self.calls.setdefault(Call(str(func), _slots(args), slots, self.source))
        return result


def _slots(value):
    if isinstance(value, torch.Tensor):
        role = next((name for name, dtype in CONSTANTS.items() if dtype == value.dtype), "data")
        return Slot(tuple(value.shape), role)
    return tuple(map(_slots, value)) if isinstance(value, (tuple, list)) else value


def _trace(call):
    """The ATen calls that this call and its gradient make. An abstract kernel accepts arguments that a real one refuses."""
    recorder = _Recorder(call.overload)
    tensors = [torch.zeros_like(t, device="cpu", requires_grad=t.dtype.is_floating_point)
               for t in _meta(call, torch.float32)]
    try:
        with recorder:
            outputs = [v for v in tensors_of(call(*tensors)) if v.requires_grad]
            if outputs:
                torch.autograd.grad(outputs, [t for t in tensors if t.requires_grad],
                                    [torch.ones_like(v) for v in outputs], allow_unused=True)
    except Exception:
        pass
    return [c for c in recorder.calls if c.overload != call.overload]


def screen(overload, shapes, dtypes, result_dtypes):
    """Find legal calls of one overload on storage-free tensors."""
    found = Screen()
    for tag in (torch.Tag.nondeterministic_seeded, torch.Tag.dynamic_output_shape):
        if tag in resolve(overload).tags:
            found.refusals["unsupported_tag:" + tag.name] += 1
            return found
    seen = set()

    def keep(call):
        accepted = accept(call, dtypes, found.refusals)
        geometry = _geometry(call, accepted)
        if not accepted or geometry in seen or len(found.calls) == ACCEPTED:
            return False
        seen.add(geometry)
        found.calls.append(call)
        found.traced += _trace(call)
        if len(found.calls) == 1:  # A gradient has the arguments of its call, so tell those apart too.
            apart = told_apart(call, lambda c: runs(c, dtypes))
            found.telling += [traced for c in (apart, *(c for _, c in optioned(apart, dtypes[0]))) for traced in _trace(c)]
        return True

    try:
        for pool in (shapes, [[shapes[0][2], *shapes[2][:2]]]):  # A matrix added to a batch of products comes last.
            if found.calls:
                break
            for call in itertools.islice(candidate_calls(overload, pool, result_dtypes), META_CALLS):
                if keep(call) and len(found.calls) <= VARIED:
                    for variant in variants(call, result_dtypes):
                        keep(variant)
                if len(found.calls) == ACCEPTED:
                    break
    except Unfillable as error:
        found.refusals["unfillable:" + str(error)] += 1
    return found


def join_traced(screens):
    """Calls to try per overload. Recorded calls lead, those with telling arguments first."""
    def recorded(kind):
        calls = {overload: {} for overload in screens}
        for found in screens.values():
            for call in getattr(found, kind):
                if call.overload in calls:
                    calls[call.overload].setdefault(_geometry(call), call)
        return {overload: list(found.values())[:TRACED] for overload, found in calls.items()}

    telling, traced = recorded("telling"), recorded("traced")
    return {overload: [*telling[overload], *traced[overload], *found.calls] for overload, found in screens.items()}


def matrix_calls(overloads, shape, batched, input_dtype, result_dtype):
    """Two-tensor calls whose abstract result has the matrix product's shape and type."""
    m, k, n = shape
    prefix = (2,) if batched else ()
    refusals, matches = Counter(), []
    for overload in overloads:
        call = Call(overload, (Slot((*prefix, m, k)), Slot((*prefix, k, n))))
        signature = accept(call, (input_dtype,), refusals).get(input_dtype)
        if signature == (((*prefix, m, n), result_dtype),):
            matches.append(resolve(overload))
        elif signature:
            refusals["other_result_signature"] += 1
    return matches, dict(sorted(refusals.items()))


class Program(torch.nn.Module):
    """One call on narrow integers, converted to ``compute`` first. A floating result is rounded and saturated."""

    def __init__(self, call, narrow, compute, rounding=torch.round):
        super().__init__()
        self.call, self.narrow, self.compute, self.rounding = call, narrow, compute, rounding
        self.bound = _bound(call)

    def results(self, *inputs):
        """What the call itself returns, before any readout."""
        inputs = iter(inputs)
        return tensors_of(self.call(*[next(inputs).to(self.compute) if s.role == "data" else _constant(s, self.bound)
                                      for s in self.call.slots()]))

    def forward(self, *inputs):
        results = self.results(*inputs)
        if self.compute.is_floating_point:
            results = [_saturated(r, self.narrow, self.rounding) if r.dtype.is_floating_point else r for r in results]
        return results[0] if len(results) == 1 else tuple(results)


class Clamped(Program):
    """The same call, whose wider integer results are clamped and cast to narrow integers without a float."""

    def forward(self, *inputs):
        limits = torch.iinfo(self.narrow)
        results = [r if r.is_floating_point() or r.dtype in (torch.bool, self.narrow)
                   else r.clamp(limits.min, limits.max).to(self.narrow) for r in self.results(*inputs)]
        return results[0] if len(results) == 1 else tuple(results)


def _saturated(value, narrow, rounding=torch.round):
    limits = torch.iinfo(narrow)
    return rounding(value).clamp(limits.min, limits.max).to(narrow)


class Chained(torch.nn.Module):
    """Two programs. The second reads the sums of the first as ``shape``, rescaled and saturated to narrow integers."""

    def __init__(self, first, second, shape, scale):
        super().__init__()
        self.first, self.second, self.shape, self.scale = first, second, shape, scale
        self.reads = sum(slot.role == "data" for slot in first.call.slots())

    def forward(self, *inputs):
        total, = self.first.results(*inputs[:self.reads])
        narrow = _saturated(total.float() * self.scale, self.first.narrow)
        return self.second(narrow.reshape(self.shape), *inputs[self.reads:])


def _bound(call):
    """An index below this is legal on every axis longer than one."""
    return min((n for s in call.slots() if s.role == "data" for n in s.shape if n > 1), default=1)


def _constant(slot, bound):
    """Computed in the program, because a stored tensor would import as one more input."""
    count = math.prod(slot.shape)
    values = torch.arange(count).reshape(slot.shape)
    return values < (count + 1) // 2 if slot.role == "mask" else values.clamp(max=bound - 1)


class Typed(torch.nn.Module):
    """One call on inputs that each have their own type, with the results that PyTorch returns."""

    def __init__(self, call):
        super().__init__()
        self.call, self.bound = call, _bound(call)

    def forward(self, *inputs):
        inputs = iter(inputs)
        results = tensors_of(self.call(*[next(inputs) if s.role == "data" else _constant(s, self.bound)
                                         for s in self.call.slots()]))
        return results[0] if len(results) == 1 else tuple(results)


class FloatBoundary(torch.nn.Module):
    """One call between two float tensors that both hold multiples of ``step`` in the ``narrow`` range."""

    def __init__(self, call, narrow):
        super().__init__()
        self.program = Program(call, narrow, torch.float32)
        self.limits, self.step = torch.iinfo(narrow), 1 / -torch.iinfo(narrow).min

    def forward(self, *inputs):
        codes = [(x / self.step).round().clamp(self.limits.min, self.limits.max).to(self.program.narrow) for x in inputs]
        return self.program(*codes).float() * self.step


class WidenedCall(torch.nn.Module):
    def __init__(self, call):
        super().__init__()
        self.call = call

    def forward(self, *args):
        return self.call(*(arg.int() for arg in args))


class Witness(torch.nn.Module):
    """Compose a registry overload with the input conversions and exit being tested."""

    def __init__(self, op, widened, form, output_bounds):
        super().__init__()
        self.op = op
        self.widened = widened
        self.form = form
        self.lower, self.upper = output_bounds

    def product(self, lhs, rhs):
        if self.widened:
            lhs, rhs = lhs.int(), rhs.int()
        return self.op(lhs, rhs)

    def forward(self, lhs, rhs, *extra):
        raw = self.product(lhs, rhs)
        if self.form == "shared_rhs":
            return raw, self.product(extra[0], rhs)
        if self.form == "independent":
            return raw, self.product(extra[0], extra[1])
        if self.form == "shared_lhs":
            return raw, self.product(lhs, extra[0])
        if self.form == "raw":
            return raw
        if self.form == "bias":
            return raw + extra[0]
        acc = raw.relu() if self.form == "relu_scaled" else raw + extra[0] if self.form == "bias_scaled" else raw
        scaled = acc.float() * 0.5
        if self.form.startswith("readout."):
            for stage in self.form.split(".")[1:]:
                if stage == "round_even":
                    scaled = scaled.round()
                elif stage == "lower":
                    scaled = scaled.clamp(min=self.lower)
                elif stage == "upper":
                    scaled = scaled.clamp(max=self.upper)
                else:
                    raise ValueError(f"unknown readout operation {stage}")
            return scaled.to(torch.int8)
        rounded = scaled.floor() if self.form == "floor" else scaled.round()
        result = rounded.clamp(self.lower, self.upper).to(torch.int8)
        return (raw, result) if self.form == "live_raw" else result


def window_of(call):
    """The window product that a call computes, read from its schema's argument names, or None."""
    arguments, values = _arguments(call)
    given = {argument.name: value for argument, value in zip(arguments, values, strict=True)}
    names = [argument.name for argument in arguments]
    if names[:6] != WINDOW or set(names[6:]) - {"groups", "transposed", "output_padding"} or given.get("transposed"):
        return None
    image, weights = given["input"].shape, given["weight"].shape
    rank = len(weights) - 2

    def each(value):
        return (value,) * rank if type(value) is int else tuple(value) * (rank if len(value) == 1 else 1)

    dilation, padding = each(given["dilation"]), given["padding"]
    if isinstance(padding, str):
        around = [step * (size - 1) for step, size in zip(dilation, weights[2:], strict=True)]
        if padding == "same" and any(total % 2 for total in around):
            return None  # One side gets more zeros than the other.
        padding = tuple(total // 2 if padding == "same" else 0 for total in around)
    try:
        return WindowProduct(image, weights, each(given["stride"]), each(padding), dilation, given["groups"])
    except ValueError:
        return None


def window_calls(inventory):
    """Schema matching proposes probes. Numerical and indexing checks establish support."""
    common = ("input", "weight", "bias", "stride", "padding", "dilation")
    for key in inventory:
        _, name, overload = key.split(".")
        if name.startswith("_"):
            continue
        op = getattr(getattr(torch.ops.aten, name), overload)
        schema = op._schema
        args = schema.arguments
        if schema.is_mutable or tuple(a.name for a in args[:6]) != common:
            continue
        tail = tuple(a.name for a in args[6:])
        generic = tail == ("transposed", "output_padding", "groups")
        if not generic and tail != ("groups",):
            continue
        rank = args[3].N or 2
        same = str(args[4].type) == "str"
        if rank not in (1, 2, 3) or (generic and same):
            continue
        size = 9 if rank == 2 else 5
        window = WindowProduct((1, 3, *((size,) * rank)), (4, 3, *((3,) * rank)),
                               (2 if generic else 1,) * rank, (int(same or generic),) * rank, (1,) * rank)
        yield key, window, WindowCall(op, window, same, generic)


class WindowCall(torch.nn.Module):
    def __init__(self, op, window, same, generic):
        super().__init__()
        self.op = op
        self.stride = window.stride
        self.padding = "same" if same else window.padding
        self.dilation = window.dilation
        self.groups = window.groups
        self.generic = generic
        self.bias = not (same or generic)

    def forward(self, image, weights, bias=None):
        args = (image.int(), weights.int(), None if bias is None else bias.int(),
                self.stride, self.padding, self.dilation)
        if self.generic:
            return self.op(*args, False, (0,) * len(self.stride), self.groups)
        return self.op(*args, self.groups)
