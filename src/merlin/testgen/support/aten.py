"""Find the PyTorch operators that do exactly one computation of :mod:`merlin.contracts.isa.computations`.

Nobody writes down which operator belongs to which computation. ``aten_table`` calls every functional ATen operator on
the inputs of every computation, in every way its signature allows, and compares the results with the meaning of the
computation in NumPy (:mod:`merlin.contracts.numerics.computations`)::

    {"matmul": [{"op": "aten.mm.default", "core": True, "arguments": {"self": {"operand": 0}, "mat2": {"operand": 1}},
                 "elements": "fi", "special": True}, ...], ...}

An argument is one of

* ``{"operand": 0}``, an operand of the computation. ``"scalar": True`` marks one that is passed as a number, and
  ``"axes": "ncHW"`` the order of the axes that the operator wants, if it is not the one of the computation. ``1`` is an
  axis of size one. ``{"operands": [0, 1]}`` is a list of them.
* ``{"attribute": "axes"}``, a parameter of the computation. With ``"single": True`` it is a list with one entry, and the
  operator takes that entry.
* ``{"size": "c"}``, the size of an axis, or a list of sizes for several letters.
* ``{"literal": 0.5}``, a fixed value.

An argument that is not listed keeps its default. ``when`` names the operands that must hold a constant: relu is max when
one operand is 0. ``without`` names the parameters and ``operands`` the number of operands that the operator covers, if it
is not all of them. ``result`` is the position of the result, if the operator gives several, and ``result_axes`` its
order of axes. ``elements`` says for which numbers the results agree, as in the list of computations. ``special`` is False
if they differ for infinities or NaN. ``refuses`` lists the number types that the operator does not take.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import combinations, islice, permutations, product
import json
from multiprocessing import get_context
from multiprocessing.connection import wait
from time import monotonic
import warnings

import numpy as np
import torch

from merlin.contracts.isa.computations import (COMPUTATIONS, CONTRACTION, CONVERSION, CONVOLUTION, ELEMENTWISE, MOVEMENT,
                                               POOLING, REDUCTION)
from merlin.contracts.numerics.computations import REFERENCES

SEED, TRIALS = 0, 6
WINDOW = "window"        # convolutions and pooling, whose axes PyTorch orders in its own way
LITERALS = {"int": (0, 1, 2, -1), "float": (0.0, 1.0, 2.0), "number": (0, 1, 2, -1, 0.5, -0.5), "bool": (False, True),
            "str": ("none", "tanh", "trunc", "floor", "prod", "amax", "amin"), "List[int]": ([], [0])}
CONSTANTS = (0, 1, 2, -1)
TYPES = {"f": ("float32", "float16", "bfloat16"), "i": ("int8", "uint8", "int32"), "b": ()}
STORED = ("float8_e4m3fn", "float8_e5m2")      # PyTorch can move these, but not compute with them
ERRORS = (RuntimeError, ValueError, TypeError, IndexError, NotImplementedError, AssertionError)
NUMPY = {"f": np.float64, "i": np.int32, "b": np.bool_}
# Values that tell computations apart: ties for rounding, both sides of every bend, and numbers that also occur as a scalar.
GRID = np.array([0.5, 1.5, 2.5, -0.5, -1.5, 0.0, 1.0, -1.0, 2.0, 7.5, -7.5])
SPECIAL = np.array([np.inf, -np.inf, np.nan, 0.0, 1.0, -1.0])


# region 1. The operators

@dataclass(frozen=True)
class Operator:
    name: str
    call: object
    core: bool
    tensors: tuple      # (name, "one", "optional", "or none" for one that has to be named, or "list")
    others: tuple       # (name, type, may be None, has a default, default)


def _names_axes(argument):
    """Does the argument name axes? PyTorch gives such a name the type of any other string."""
    return "str" in str(argument.type) and ("dim" in argument.name or argument.name in ("names", "order"))


def operators():
    """Every ATen operator that only computes: no in-place form, no gradient, nothing internal to PyTorch, and a kernel
    for the CPU, since the search has to run it."""
    for schema in torch._C._jit_get_all_schemas():
        space, _, name = schema.name.partition("::")
        overload = schema.overload_name or "default"
        if space != "aten" or schema.is_mutable or any(
                a.alias_info and a.alias_info.is_write or _names_axes(a) for a in schema.arguments):
            continue        # it writes to an argument, or needs PyTorch's unfinished names for axes
        try:
            call = getattr(getattr(torch.ops.aten, name), overload)
        except AttributeError:
            continue
        core = torch.Tag.core in call.tags
        if name.startswith("_") and not core or not any("Tensor" in str(value.type) for value in schema.returns):
            continue
        full = f"{schema.name}.{schema.overload_name}".rstrip(".")
        if name.endswith("_backward") or not torch._C._dispatch_has_kernel(full) or (
                not torch._C._dispatch_has_computed_kernel_for_dispatch_key(full, "CPU")):
            continue
        tensors, others = [], []
        for argument in schema.arguments:
            kind, default = str(argument.real_type), argument.has_default_value()
            may_be_none = kind.startswith("Optional[")
            kind = kind[9:-1] if may_be_none else kind
            if kind in ("Tensor", "List[Tensor]", "List[Optional[Tensor]]"):
                shape = ("list" if kind.startswith("List") else "one" if not may_be_none else
                         "optional" if default else "or none")
                tensors.append((argument.name, shape))
            else:
                others.append((argument.name, kind, may_be_none, default, argument.default_value if default else None))
        if sum(shape == "list" for _, shape in tensors) <= 1:
            yield Operator(f"aten.{name}.{overload}", call, core, tuple(tensors), tuple(others))

# endregion


# region 2. The inputs

@dataclass(frozen=True)
class Form:
    """One way to use a computation: how many operands it gets, which are numbers, and which parameters it goes without."""
    operands: tuple
    scalars: tuple
    attributes: tuple       # (name, values to try)
    group: str              # decides the axis orders and the literals to try
    elements: str


@dataclass(frozen=True)
class Meaning:
    computation: str
    when: tuple = ()        # (operand, the constant it holds)
    without: tuple = ()


def forms():
    """Each form with everything that has this form. Those share their inputs, so one call is compared with all."""
    found = defaultdict(list)
    for computation in COMPUTATIONS.values():
        if computation.name not in REFERENCES:
            continue
        group = WINDOW if computation.group in (CONVOLUTION, POOLING) else computation.group
        group = group if group in (ELEMENTWISE, CONTRACTION, WINDOW, MOVEMENT, REDUCTION) else ""
        droppable = [name for name, values in computation.attributes.items() if not callable(values) and values[0] is None]
        for count in range(len(computation.operands) - computation.optional, len(computation.operands) + 1):
            operands = computation.operands[:count]
            plain = [i for i, axes in enumerate(operands) if not axes]
            scalars = [s for size in range(len(plain)) for s in combinations(plain, size)] if group == ELEMENTWISE else [()]
            scalars = [(0,)] if operands == (":number",) else scalars
            subsets = (some for n in range(len(droppable) + 1) for some in combinations(droppable, n))
            for numbers, without in product(scalars, subsets):
                attributes = tuple((name, values if callable(values) else
                                    tuple(map(_frozen, (v for v in values if v is not None))))
                                   for name, values in computation.attributes.items() if name not in without)
                form = Form(operands, numbers, attributes, group, computation.elements)
                found[form].append(Meaning(computation.name, without=without))
        if group == ELEMENTWISE and computation.operands == ("", "") and "f" in computation.elements:
            for place, constant in product((0, 1), CONSTANTS):
                found[Form(("",), (), (), group, computation.elements)].append(Meaning(computation.name, ((place, constant),)))
    return found


def _frozen(value):
    return tuple(value) if isinstance(value, list) else value


class Case:
    """Inputs for one form. Each trial has other numbers, sizes and parameters."""

    def __init__(self, form, trial, element, special=False, single=()):
        rng, self.trial, self.form = np.random.default_rng(SEED + trial), trial, form
        small = [3, 4, 5, 6, 7][trial % 3:] + [3, 4, 5, 6, 7][:trial % 3]
        letters = sorted({letter for axes in form.operands for letter in axes.partition(":")[0]})
        names = [letter for letter in letters if letter.islower() and letter not in "dhwc"]
        self.sizes = {**dict(zip(names, small)), **{"c": (6, 4, 8)[trial % 3]}, "d": 2, "h": 3 - trial % 2, "w": 2 + trial % 2,
                      "D": 7, "H": 8 + trial % 2, "W": 9 - trial % 3}
        self.sizes["i"] = self.sizes.get("i", 3 + trial % 3)
        self.shape = ((4, 6), (3, 2, 4), (24,), (4, 6), (1, 24, 1), (24,))[trial % 6]     # squeeze is not a copy
        self.attributes = {}
        for name, values in form.attributes:
            values = values(self.sizes) if callable(values) else values
            values = [v for v in values if len(v) == 1] if name in single else values
            value = values[trial % len(values)]
            self.attributes[name] = list(value) if isinstance(value, tuple) else value
        self.operands = []
        for place, axes in enumerate(form.operands):
            number = place in form.scalars
            if number and element == "f":
                self.operands.append(float(rng.choice(GRID)))
                continue
            value = self._draw(rng, axes, place, element, () if number else None, special)
            self.operands.append(value.item() if number else value)
        self.axes = tuple(axes.partition(":")[0] for axes in form.operands)

    def _draw(self, rng, axes, place, element, shape, special):
        axes, _, content = axes.partition(":")
        if shape is None:
            shape = tuple(self.sizes[letter] for letter in axes) if axes else self.shape
        if content.startswith("index"):
            _, _, axis = content.partition(" ")
            return rng.integers(0, self.sizes[axis] if axis else min(shape), shape)
        if content == "positive":
            return rng.uniform(0.5, 3, shape)
        if content == "bool" or element == "b":
            return rng.random(shape) < ((0.5, 1, 0)[self.trial % 3] if axes else 0.5)    # a reduction also gets equal values
        if element == "i":     # a divisor is not 0, and a shift is not negative
            return rng.integers(1 if place else -9, 7 if place else 10, shape).astype(np.int32)
        value = np.array(rng.uniform(-3, 3, shape))
        if self.form.group == MOVEMENT and self.trial == 3:
            return np.full_like(value, 1.25)       # dropping repeated values is not a copy
        if self.form.group == REDUCTION and self.trial % 2:
            value = np.round(value)                # the most frequent value is not the smallest
        if not axes:
            some = rng.choice(value.size, len(GRID), replace=False)
            value.flat[some] = rng.permutation(GRID)
        if special:
            some = rng.choice(value.size, min(len(SPECIAL), value.size), replace=False)
            value.flat[some] = rng.permutation(SPECIAL)[:len(some)]
        return value

    def expected(self, meaning):
        operands = list(self.operands)
        for place, constant in meaning.when:
            operands.insert(place, np.full_like(operands[0], constant))
        return np.asarray(REFERENCES[meaning.computation](*operands, **self.attributes))

    @cache
    def tensor(self, place, axes):
        value = self.operands[place]
        if axes:
            value = _reordered(value, self.axes[place], axes)
        return torch.from_numpy(np.array(value))


def _reordered(value, have, want):
    """Bring the axes into another order. ``1`` adds an axis of size one."""
    value = np.transpose(value, [have.index(letter) for letter in want if letter != "1"])
    return value.reshape([1 if letter == "1" else value.shape[want.replace("1", "").index(letter)] for letter in want])


def _orders(form, axes):
    """The orders in which an operator may want these axes. PyTorch puts channels before the spatial axes."""
    axes = axes.partition(":")[0]
    if any(letter.isupper() for letter in axes):
        return [axes[0] + axes[-1] + axes[1:-1]]
    if form.group == WINDOW and len(axes) > 1:
        spatial = axes.rstrip("cf")
        return [f"fc{spatial}", f"cf{spatial}"] if axes.endswith("cf") else [f"c1{spatial}"]
    return [None, axes[::-1]] if form.group == CONTRACTION and len(axes) == 2 else [None]

# endregion


# region 3. The calls

def _takes(kind, values):
    """How an argument of this type can take a parameter: as it is, as its single entry, or not at all."""
    value = values[0]
    if isinstance(value, str):
        return [{}] if kind == "ScalarType" else []
    if isinstance(value, (list, tuple)):
        if isinstance(value[0], float):
            return [{}] if kind == "List[float]" else []
        one = kind == "int" and any(len(v) == 1 for v in values)
        return [{}] if kind == "List[int]" else [{"single": True}] if one else []
    if isinstance(value, int):
        return [{}] if kind in ("int", "number") else [{"list": True}] if kind == "List[int]" else []
    return [{}] if kind in ("float", "number") else []


def _tensors(operator, form):
    """Every way to hand the tensors of a form to the tensor arguments."""
    given = [i for i in range(len(form.operands)) if i not in form.scalars]
    required = [name for name, shape in operator.tensors if shape == "one"]
    optional = [name for name, shape in operator.tensors if shape in ("optional", "or none")]
    many = next((name for name, shape in operator.tensors if shape == "list"), None)
    spare = len(given) - len(required)
    if spare < (many is not None) or (many is None and spare > len(optional)):
        return
    orders = [_orders(form, axes) for axes in form.operands]
    for filled in combinations(optional, 0 if many else spare):
        names = [name for name, _ in operator.tensors if name in required or name in filled]
        for order in permutations(given):
            for axes in product(*(orders[i] for i in order)):
                roles = [{"operand": i, **({"axes": a} if a else {})} for i, a in zip(order, axes)]
                arguments = {name: {"literal": None} for name, shape in operator.tensors if shape == "or none"}
                arguments.update(zip(names, roles))
                if many:
                    arguments[many] = {"operands": list(order[len(names):])}
                    if any(axes[len(names):]) or list(order[len(names):]) != sorted(order[len(names):]):
                        continue
                yield arguments


def _literals(kind, may_be_none, form):
    letters = dict.fromkeys(letter for axes in form.operands for letter in axes.partition(":")[0])
    values = [{"literal": value} for value in ((None,) if may_be_none else ()) + LITERALS.get(kind, ())]
    if form.group == WINDOW:        # a number of groups. A list is a stride or a padding, and no size of an axis.
        return values + [{"size": letter} for letter in letters if kind == "int"]
    return values + [{"size": [letter]} for letter in letters if kind == "List[int]"]


def _parameters(operator, form):
    """Every way to fill the other arguments. Each parameter and each number of the form has to be used."""
    wanted = [({"attribute": name}, values(defaultdict(lambda: 1)) if callable(values) else values)
              for name, values in form.attributes]
    wanted += [({"operand": i, "scalar": True}, (1.5 if "f" in form.elements else 1,)) for i in form.scalars]
    options = [[(name, {**role, **how}) for name, kind, *_ in operator.others for how in _takes(kind, values)]
               for role, values in wanted]
    for chosen in product(*options):
        used = dict(chosen)
        if len(used) < len(chosen):
            continue
        rest = [row for row in operator.others if row[0] not in used]
        open_ = [(name, _literals(kind, none, form)) for name, kind, none, default, _ in rest if not default]
        if not all(values for _, values in open_):
            continue
        for values in islice(product(*(values for _, values in open_)), 256):
            filled = {**used, **dict(zip((name for name, _ in open_), values))}
            yield filled
            if len(open_) > 1:
                continue
            for name, kind, none, default, standard in rest:       # one argument may differ from its default
                if default:
                    yield from ({**filled, name: role} for role in _literals(kind, False, form)
                                if role.get("literal", form) != standard)


def _values(arguments, case):
    """The arguments of a call."""
    values = {}
    for name, role in arguments.items():
        if "operands" in role:
            values[name] = [case.tensor(i, None).clone() for i in role["operands"]]
        elif role.get("scalar"):
            values[name] = case.operands[role["operand"]]
        elif "operand" in role:
            values[name] = case.tensor(role["operand"], role.get("axes")).clone()   # batch_norm changes its inputs
        elif "attribute" in role:
            value = case.attributes[role["attribute"]]
            value = value[0] if role.get("single") else [value] if role.get("list") else value
            values[name] = getattr(torch, value) if isinstance(value, str) else value
        elif "size" in role:
            sizes = [case.sizes[letter] for letter in role["size"]]
            values[name] = sizes if isinstance(role["size"], list) else sizes[0]
        else:
            values[name] = role["literal"]
    return values


def _array(value):
    """Tensors as arrays, which can go to another process."""
    return value.numpy() if isinstance(value, torch.Tensor) else [
        _array(part) for part in value] if isinstance(value, list) else value


def _run(operator, arguments, case):
    try:
        result = operator.call(**_values(arguments, case))
        return [value.numpy() if isinstance(value, torch.Tensor) and value.layout == torch.strided else None
                for value in (result if isinstance(result, (tuple, list)) else [result])]
    except ERRORS:
        return []


def _refused(operator, form, arguments, element, single):
    """The number types of this kind that the operator does not take."""
    given = _values(arguments, _case(form, 0, element, False, single))
    main = torch.from_numpy(np.empty(0, NUMPY[element])).dtype

    def typed(value, dtype):
        if isinstance(value, list):
            return [typed(part, dtype) for part in value]
        return value.to(dtype) if isinstance(value, torch.Tensor) and value.dtype == main else value

    for name in TYPES[element] + (STORED if element == "f" and form.group == MOVEMENT else ()):
        try:
            operator.call(**{key: typed(value, getattr(torch, name)) for key, value in given.items()})
        except ERRORS:
            yield name


def _same(actual, expected, exact_type):
    if actual is None or actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
        return False
    if exact_type and actual.dtype != expected.dtype:
        return False
    if actual.dtype.kind != "f":
        return np.array_equal(actual, expected)
    return np.allclose(actual, expected, rtol=1e-6 if actual.dtype == np.float32 else 1e-9, atol=1e-12, equal_nan=True)


def _agrees(operator, form, meaning, arguments, place, axes, trials, element, special=False):
    single = {role["attribute"] for role in arguments.values() if role.get("single")}
    for trial in trials:
        case = _case(form, trial, element, special, tuple(sorted(single)))
        results = _run(operator, arguments, case)
        expected = case.expected(meaning)
        expected = _reordered(expected, COMPUTATIONS[meaning.computation].result, axes) if axes else expected
        if place >= len(results) or not _same(results[place], expected, COMPUTATIONS[meaning.computation].group == CONVERSION):
            return False
    return True


@cache
def _case(form, trial, element, special=False, single=()):
    return Case(form, trial, element, special, single)

# endregion


# region 4. The table

def _wanted(form, meanings):
    """What the first trial should give: (meaning, order of the result axes, values)."""
    case = _case(form, 0, form.elements[0])
    for meaning in meanings:
        computation, value = COMPUTATIONS[meaning.computation], case.expected(meaning)
        if meaning.when and (_unchanged(case, meaning) or _constant(value)) or meaning.without and all(
                _unchanged(_case(form, trial, form.elements[0]), meaning) for trial in range(3)):
            continue        # x + 0, x * 0 and a slice without bounds are nothing to look for
        orders = _orders(form, computation.result) if computation.result and form.group == WINDOW or any(
            letter.isupper() for letter in computation.result) else [None]
        for axes in orders:
            yield meaning, axes, _reordered(value, computation.result, axes) if axes else value


def _unchanged(case, meaning):
    return bool(case.operands) and _same(case.expected(meaning), np.asarray(case.operands[0]), False)


def _constant(value):
    return np.array_equal(value, np.full_like(value, value.flat[0]), equal_nan=value.dtype.kind == "f")


def search(operator, wanted):
    """The entries of one operator, as (computation, entry)."""
    found = list(_search(operator, wanted))
    certain = {_call(entry) for _, entry in found if entry["special"]}
    general = {computation for computation, entry in found if "when" not in entry}
    for computation, entry in found:
        if "when" in entry and (computation in general or _fixed(entry)):
            continue        # the general form covers it
        if torch.Tag.nondeterministic_seeded in operator.call.tags and _fixed(entry):
            continue        # random numbers without any spread
        if not entry["special"] and _call(entry) in certain:
            continue        # it is another computation, which differs only for infinities and NaN
        yield computation, entry


def _fixed(entry):
    """Does it need a value that somebody has to think of?"""
    return any(role.get("literal") is not None and role["literal"] is not False for role in entry["arguments"].values())


def _call(entry):
    return json.dumps([entry["arguments"], entry.get("when"), entry.get("result")])


def _search(operator, wanted):
    for form, meanings in wanted.items():
        missing, first = {meaning for meaning, *_ in meanings}, form.elements[0]
        for tensors, others in product(_tensors(operator, form), _parameters(operator, form)):
            if not missing:
                break
            arguments = {**tensors, **others}
            single = tuple(sorted(role["attribute"] for role in arguments.values() if role.get("single")))
            results = _run(operator, arguments, _case(form, 0, first, False, single))
            for (meaning, axes, value), (place, actual) in product(meanings, enumerate(results)):
                if actual is None or meaning not in missing:
                    continue
                if not single and not _same(actual, value, COMPUTATIONS[meaning.computation].group == CONVERSION):
                    continue
                if not _agrees(operator, form, meaning, arguments, place, axes, range(0 if single else 1, TRIALS), first):
                    continue
                missing.remove(meaning)
                entry = _entry(operator, form, meaning, arguments, place, axes)
                if entry["special"] or not _constant(_case(form, 1, first, False, single).expected(meaning)):
                    yield meaning.computation, entry


def _entry(operator, form, meaning, arguments, place, axes):
    computation, constant = COMPUTATIONS[meaning.computation], dict(meaning.when)
    places = [i for i in range(len(computation.operands)) if i not in constant]
    roles = {name: {**role, "operand": places[role["operand"]]} if "operand" in role else role
             for name, role in arguments.items()}
    also = [e for e in form.elements[1:] if _agrees(operator, form, meaning, arguments, place, axes, range(3), e)]
    special = form.elements[0] != "f" or _agrees(operator, form, meaning, arguments, place, axes, range(3), "f", True)
    entry = {"op": operator.name, "core": operator.core,
             "arguments": {a.name: roles[a.name] for a in operator.call._schema.arguments if a.name in roles},
             "elements": form.elements[0] + "".join(also), "special": bool(special)}
    single = tuple(sorted(role["attribute"] for role in arguments.values() if role.get("single")))
    entry["call"] = {name: _array(value) for name, value in _values(
        arguments, _case(form, 0, form.elements[0], False, single)).items()}
    if refused := [name for element in entry["elements"] for name in _refused(operator, form, arguments, element, single)]:
        entry["refuses"] = refused
    if constant:
        entry["when"] = constant
    if meaning.without:
        entry["without"] = list(meaning.without)
    if len(form.operands) + len(meaning.when) < len(computation.operands):
        entry["operands"] = len(form.operands)
    if place:
        entry["result"] = place
    if axes:
        entry["result_axes"] = axes
    return entry



def in_children(names, work, processes=4, patience=60):
    """``work(name)`` for each name, in child processes that may crash or hang. A name whose child was lost has None."""
    context, waiting, found, lost, busy = get_context("fork"), list(names)[::-1], {}, set(), {}

    def serve(pipe):
        warnings.simplefilter("ignore")
        torch.set_num_threads(1)
        while name := pipe.recv():
            pipe.send(work(name))

    def start():
        ours, theirs = context.Pipe()
        child = context.Process(target=serve, args=(theirs,), daemon=True)
        child.start()
        theirs.close()
        return child, ours

    def give(child, pipe):
        name = waiting.pop() if waiting else None
        pipe.send(name)
        if name:
            busy[pipe] = child, name, monotonic() + patience

    for _ in range(min(processes, len(waiting))):
        give(*start())
    while busy:
        ready = wait(list(busy), timeout=1)
        for pipe in ready or [pipe for pipe, (*_, limit) in busy.items() if monotonic() > limit]:
            child, name, _ = busy.pop(pipe)
            try:
                found[name] = pipe.recv() if ready else None
            except EOFError:
                found[name] = None
            if found[name] is None:
                child.kill()
                child, pipe = start()
                if name not in lost:       # the damage may be from an earlier name, so it gets a second try
                    lost.add(name)
                    waiting.append(name)
            give(child, pipe)
    return found


def aten_table(names=None, processes=4):
    """The table, the operators that could not be tried because PyTorch crashed or did not return, and for each operator
    in the table the arguments of one call."""
    by_name = {operator.name: operator for operator in operators() if names is None or operator.name in names}
    wanted = {form: list(_wanted(form, meanings)) for form, meanings in forms().items()}
    found = in_children(by_name, lambda name: list(search(by_name[name], wanted)), processes)
    table, calls = {name: [] for name in COMPUTATIONS}, {}
    for name in by_name:
        for computation, entry in found[name] or ():
            calls.setdefault(name, entry.pop("call"))
            table[computation].append(entry)
    for name, entries in table.items():
        entries.sort(key=lambda entry: _plain(entry, by_name[entry["op"]].call._schema))
        if name == "copy":      # x * 1 is a copy, but nobody writes it
            table[name] = [entry for entry in entries if not _fixed(entry)]
    return table, sorted(name for name in by_name if found[name] is None), calls


def _plain(entry, schema):
    """The most usual operator first: complete, in PyTorch's core set, right for special values, without fixed values, a
    result of its own instead of a view, and few arguments."""
    roles = entry["arguments"].values()
    return ("when" in entry, "operands" in entry, len(entry.get("without", ())), not entry["core"], not entry["special"],
            sum("literal" in role for role in roles), sum("scalar" in role for role in roles),
            any("operands" in role for role in roles), any(value.alias_info for value in schema.returns),
            len(schema.arguments), len(roles), entry["op"])

# endregion
