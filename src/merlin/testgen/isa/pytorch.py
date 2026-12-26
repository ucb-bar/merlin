"""PyTorch programs that compute the same as an operation of a design, and the second check of a result.

``aten_calls`` builds the programs for one format row. No operator is named here or in a design. The operators and their
arguments come from the table that ``merlin design aten`` writes (:mod:`merlin.testgen.support.aten`), and this file adds
what follows from the index lists of the operation: axes, permutations, repeated operands and number types. A program is a
list of calls::

    {"op": "aten.sub.Tensor", "arguments": {"self": "a", "other": "t0"}, "output": 0, "result": "t1"}

A string is an operand of the operation or an earlier result. ``{"size": "row"}`` is an expression over the sizes and other
integer arguments of the operation, ``{"dtype": "int32"}`` a PyTorch number type, ``{"number": "x"}`` a value without axes as a number
and ``{"literal": "floor"}`` a fixed value. ``output`` picks the result of an operator that gives several.

``run`` executes a program. ``compare`` uses it to check results a second time. The first check follows ``nums.py`` bit for
bit, so it cannot find a mistake in ``nums.py`` itself. PyTorch knows nothing of ``nums.py`` and has to come within 5 %.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from merlin.contracts.isa.computations import (
    COMPUTATIONS, CONTRACTIONS, CONVERSION, CONVOLUTION, ELEMENTWISE, MOVEMENT, POOLING, REDUCTION, TRUTH,
)
from merlin.contracts.isa.operations import steps
from merlin.contracts.isa.steps import LOOKUPS, evaluate, flow
from merlin.contracts.numerics.arrays import decode, value
from merlin.contracts.numerics.data_format import BF16, BYTES, E4M3, E5M2, E8M0, F16, F32, FloatType, IntegerType

from .expected import within
from .meaning import PADDED, PLACED
from .sizes import Unsupported, terms

TOLERANCE = 0.05       # A current heuristic, to be refined later. docs/design-format.md has the whole rule.
FLOATS = {F32: "float32", F16: "float16", BF16: "bfloat16", FloatType(11, 52): "float64", E4M3: "float8_e4m3fn",
          E5M2: "float8_e5m2", E8M0: "float8_e8m0fnu"}
STORED_ONLY = {"float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu"}    # PyTorch converts these, but does not compute with them
ANY = "any"                                                         # bytes: the program may have any number type
RANGE = {"int8": (-128, 127), "int16": (-32768, 32767), "int32": (-2**31, 2**31 - 1), "uint8": (0, 255)}
NARROW = {"int8", "int16", "uint8"}
LARGEST = RANGE | {name: (-kind.max, kind.max) for kind, name in FLOATS.items() if kind in (E4M3, E5M2)}


@dataclass
class Program:
    calls: list
    results: dict                 # the value that holds each result operand
    dtypes: dict                  # the PyTorch type of each operand
    decoded: list                 # operands in a format that PyTorch does not have: the program takes their values
    open: list = field(default_factory=list)        # what it does not compute, because the operation does not say it
    when: dict = field(default_factory=dict)        # operand -> the value it must have for this program to be right


# region 1. What an operation says


def torch_dtype(fmt):
    """The PyTorch type of a format, or None."""
    if fmt.name == BYTES:
        return ANY
    if fmt.scales or fmt.codebook:
        return None
    if isinstance(fmt.element, IntegerType):
        name = f"{'' if fmt.element.signed else 'u'}int{fmt.element.bits}"
        return "bool" if name == "uint1" else name if name in RANGE else None
    return FLOATS.get(fmt.element)


def _part_of_a_format(formats, name):
    """Does this type only hold scales, or the entries of a codebook, of another format?"""
    kind = formats[name].element
    if isinstance(kind, FloatType) and not kind.mantissa_bits and not kind.signed:
        return True      # only powers of two
    return not formats[name].scales and not formats[name].codebook and any(
        other.codebook and other.element == kind for other in formats.values())


def _window(expression, index):
    """From "row * stride + kernel_row * dilation" and "row": the window index, the stride and the dilation."""
    factors = terms(expression)[0]
    stride = factors.pop(index)
    (inner, dilation), = factors.items()
    return inner, stride, dilation

# endregion

# region 2. Building a program


class _Builder:
    def __init__(self, target, operation, row, table):
        self.operation, self.row, self.table = target.operations[operation], row, table
        self.maps = dict(self.operation["operands"])
        self.constants = self.operation.get("constants", {})
        self.dtypes = {name: torch_dtype(target.formats[row[name]]) for name in self.maps}
        self.floating = next((d for d in ("bfloat16", "float16", "float32") if d in self.dtypes.values()), "float32")
        self.type_of = {name: dtype or self.floating for name, dtype in self.dtypes.items()}
        self.calls, self.open, self.when = [], [], {}

    # One computation

    def fitting(self, function, operands, attributes=(), integers=False, sizes=()):
        """The entries of the table that fit: same operands and parameters, the constants and sizes they ask for, and a
        number type that PyTorch takes."""
        fits, types = [], {self.type_of.get(name) for name in operands if isinstance(name, str)}
        if COMPUTATIONS[function].group != MOVEMENT:      # these compute in a type that PyTorch can compute with
            types = {self.floating if dtype in STORED_ONLY else dtype for dtype in types}
        for entry in self.table.get(function, ()):
            roles = entry["arguments"].values()
            scalar = {role["operand"] for role in roles if role.get("scalar")}
            tensor = {place for role in roles if not role.get("scalar")
                      for place in role.get("operands", [role["operand"]] if "operand" in role else [])}
            used = {role["attribute"]: role for role in roles if "attribute" in role}
            when = {int(place): number for place, number in entry.get("when", {}).items()}
            if (entry.get("operands", len(COMPUTATIONS[function].operands)) == len(operands)
                    and set(used) == set(attributes)
                    and not types & set(entry.get("refuses", ()))
                    and not any(role.get("single") and len(attributes[name]) != 1 for name, role in used.items())
                    and all(set(role.get("size", ())) <= set(sizes) for role in roles)
                    and all(self.number(operands[place]) == number for place, number in when.items())
                    and all(self.number(operands[place]) is not None for place in scalar)
                    and all(self.number(operands[place]) is None for place in tensor)
                    # PyTorch has no integer convolution with a dilation. Without one there is no difference.
                    and (not integers or "i" in entry["elements"] or "dilations" in used)):
                fits.append(entry)
        return sorted(fits, key=lambda entry: not entry.get("when"))     # relu before clamp if one operand is 0

    def number(self, operand):
        return self.constants.get(operand) if isinstance(operand, str) else operand

    def use(self, entry, operands, attributes=None, sizes=None, *, maps, dtype):
        """Call the operator of one entry."""
        arguments = {}
        for name, role in entry["arguments"].items():
            if "operands" in role:
                arguments[name] = [operands[place] for place in role["operands"]]
            elif "operand" in role:
                operand = operands[role["operand"]]
                number = self.number(operand)
                arguments[name] = number if number is not None else {"number": operand} if role.get("scalar") else operand
            elif "attribute" in role:
                given = attributes[role["attribute"]]
                arguments[name] = given[0] if role.get("single") else [given] if role.get("list") else given
            elif "size" in role:
                arguments[name] = ([{"size": sizes[letter]} for letter in role["size"]] if isinstance(role["size"], list)
                                   else {"size": sizes[role["size"]]})
            else:
                arguments[name] = {"literal": role["literal"]}
        name = f"t{len(self.calls)}"
        self.calls.append({"op": entry["op"], "arguments": arguments, "output": entry.get("result", 0), "result": name})
        self.maps[name], self.type_of[name] = list(maps), dtype
        return name

    def pick(self, fits, choice, function):
        if choice >= len(fits):
            raise Unsupported("no further form" if fits else f"no ATen operator is known for {function}")
        return fits[choice]

    def apply(self, function, operands, attributes=None, *, maps, dtype):
        """Call the first operator that fits."""
        entry = self.pick(self.fitting(function, operands, attributes or {}), 0, function)
        return self.use(entry, operands, attributes, maps=maps, dtype=dtype)

    # Values in a form an operator accepts

    def convert(self, name, dtype):
        """Change the number type, if it is another one. Rounds to even and saturates on the way to a small one, where
        PyTorch would cut off an integer and turn a large FP8 number into NaN."""
        have = self.type_of[name]
        if have == dtype or ANY in (have, dtype):
            return name
        if have in ("bool", "int64"):
            return self.cast(name, dtype)
        if dtype in LARGEST and have not in LARGEST:
            if dtype in RANGE:
                name = self.apply("roundeven", [name], maps=self.maps[name], dtype=have)
            name = self.apply("clamp", [name, *LARGEST[dtype]], maps=self.maps[name], dtype=have)
        return self.cast(name, dtype)

    def cast(self, name, dtype):
        return self.apply("cast", [name], {"dtype": {"dtype": dtype}}, maps=self.maps[name], dtype=dtype)

    def computable(self, name):
        return self.convert(name, self.floating) if self.type_of[name] in STORED_ONLY else name

    def ordered(self, name, order):
        """Bring the axes into this order. "1" adds an axis of size one."""
        have, want = self.maps[name], [index for index in order if index != "1"]
        if sorted(have) != sorted(want):
            raise Unsupported(f"an operand with the indices {have} does not fit {want}")
        if have != want:
            name = self.apply("transpose", [name], {"axes": [have.index(index) for index in want]}, maps=want,
                              dtype=self.type_of[name])
        for position, index in enumerate(order):
            if index == "1":
                have = self.maps[name]
                name = self.apply("expand_dims", [name], {"axis": position}, dtype=self.type_of[name],
                                  maps=[*have[:position], "1", *have[position:]])
        return name

    def aligned(self, name, target):
        """Give an operand the axes PyTorch needs to repeat it along the missing indices of the result."""
        have = self.maps[name]
        first = next((place for place, index in enumerate(target) if index in have), len(target))
        return self.ordered(name, [index if index in have else "1" for index in target[first:]])

    # The groups of computations

    def elementwise(self, kind, operands, target, choice, attributes):
        function, operands = COMPUTATIONS[kind], list(operands)
        for place, role in enumerate(function.operands):
            if ":bool" in role or function.elements == "b":
                operands[place] = self.cast(operands[place], "bool")
        types = [self.type_of[name] for name in operands if self.number(name) is None and self.type_of[name] != "bool"]
        whole = all(dtype in RANGE for dtype in types)
        entry = self.pick(self.fitting(kind, operands, attributes, integers=whole), choice, kind)
        small = kind in ("add", "sub", "mul") and all(dtype in NARROW for dtype in types)       # these wrap
        operands = [name if self.number(name) is not None else self.aligned(self.convert(
            name, "int32") if small else self.computable(name), target) for name in operands]
        types = [self.type_of[name] for name in operands if self.number(name) is None and self.type_of[name] != "bool"]
        dtype = "bool" if kind in TRUTH else next((dtype for dtype in types if dtype not in RANGE), None) or max(
            types, key=lambda each: RANGE[each][1])
        return self.use(entry, operands, attributes, maps=target, dtype=dtype)

    def reduction(self, kind, operands, target, choice):
        name = self.computable(operands[0])
        have, dtype = self.maps[name], self.type_of[name]
        axes = [place for place, index in enumerate(have) if index not in target]
        attributes = {"axes": axes}
        if "axis" in COMPUTATIONS[kind].attributes:
            if len(axes) != 1:
                raise Unsupported(f"{kind} runs along more than one index")
            attributes = {"axis": axes[0]}
        entry = self.pick(self.fitting(kind, [name], attributes, dtype in RANGE), choice, kind)
        return self.ordered(self.use(entry, [name], attributes, maps=[index for index in have if index in target],
                                     dtype="int64" if kind in ("argmax", "argmin") else dtype), target)

    def along(self, step, operands, choice, attributes):
        """A step along the axes that it names."""
        kind, name = step.kind, self.computable(operands[0])
        have = self.maps[name]
        if kind in PADDED or kind in ("tril", "triu"):
            ends = list(step.changed) or list(step.axes)[-2:]
            for index in ends if kind in PADDED else [ends]:         # PyTorch pads the last axis first
                last = [index] if kind in PADDED else index
                name = self.ordered(name, [*(other for other in self.maps[name] if other not in last), *last])
                given = {**attributes, **({"amounts": attributes["amounts"][index]} if kind in PADDED else {})}
                if single := kind in ("pad_reflect", "pad_edge") and len(have) == 1:
                    name = self.ordered(name, ["1", *last])
                maps = [step.changed.get(other, other) if other in last else other for other in self.maps[name]]
                name = self.use(self.pick(self.fitting(kind, [name], given), choice, kind), [name], given, maps=maps,
                                dtype=self.type_of[name])
                if single:
                    name = self.apply("extract", [name], {"axis": 0, "index": 0}, maps=maps[1:], dtype=self.type_of[name])
            return name
        axis = attributes["axis"]
        attributes = attributes | {"axis": have.index(axis) if isinstance(axis, str) else [have.index(index) for index in axis]}
        if kind == "reverse" and isinstance(axis, str):
            attributes["axis"] = [attributes["axis"]]
        entry = self.pick(self.fitting(kind, [name], attributes), choice, kind)
        maps = [step.changed.get(index, index) for index in have if kind != "extract" or index != axis]
        return self.use(entry, [name], attributes, maps=maps, dtype="int64" if kind == "argsort" else self.type_of[name])

    def lookup(self, step, operands, choice):
        """A table of numbers at the places that another operand gives."""
        (table, places), axis = operands, next(iter(step.changed))
        places, rows, inside = self.cast(places, "int64"), self.maps[table], self.maps[places]
        dtype, others = self.type_of[table], [index for index in rows if index != axis]
        if set(others) & set(inside):
            left = [index for index in inside if index not in others]
            if len(left) != 1 or not set(others) <= set(inside):
                raise Unsupported("no ATen operator looks up in a part of the shared indices")
            order = [left[0] if index == axis else index for index in rows]
            return self.use(self.pick(self.fitting("gather", [table, places], ("axis",)), choice, "gather"),
                            [self.computable(table), self.ordered(places, order)], {"axis": rows.index(axis)}, maps=order,
                            dtype=self.type_of[self.computable(table)])
        entry = self.pick(self.fitting("take", [table, places], ("axis",)), choice, "take")
        flat = places if len(inside) == 1 else self.apply("reshape", [places], {"shape": [-1]}, maps=["*"], dtype="int64")
        place = rows.index(axis)
        order = [*rows[:place], *inside, *rows[place + 1:]]
        name = self.use(entry, [table, flat], {"axis": place}, dtype=dtype, maps=order if len(inside) == 1 else [
            *rows[:place], "*", *rows[place + 1:]])
        return name if len(inside) == 1 else self.apply(
            "reshape", [name], {"shape": [{"size": index} for index in order]}, maps=order, dtype=dtype)

    def product(self, kind, operands, target, choice, letters, result, attributes=None):
        """A contraction or a convolution. ``letters`` says which index of the operation each axis of the kind is."""
        attributes, init = attributes or {}, self.operation.get("init")
        # Integer products are summed in the type of the result or of the start value, and in int32 if both are smaller.
        ends = [self.type_of[name] for name in (target, init) if name]
        wide = max((dtype for dtype in ends if dtype in RANGE), key=lambda dtype: RANGE[dtype][1], default=None)
        wide = "int32" if wide in NARROW else wide
        operands = [self.convert(name, wide) if wide and self.type_of[name] in RANGE else self.computable(name)
                    for name in operands]
        dtype = wide or self.type_of[operands[0]]
        full = self.fitting(kind, [*operands, init], attributes, bool(wide), letters) if init else []
        entry = self.pick(full + self.fitting(kind, operands, attributes, bool(wide), letters), choice, kind)
        function = COMPUTATIONS[kind]
        if entry in full:
            start = self.convert(init, dtype) if wide else self.computable(init)
            operands.append(self.aligned(start, [letters.get(axis, result.get(axis)) for axis in function.operands[-1]]))
        elif init:
            self.when[init] = 0
        for role in entry["arguments"].values():
            for place in role.get("operands", [role["operand"]] if "operand" in role else []):
                if place < 2:
                    axes = role.get("axes") or function.operands[place]
                    operands[place] = self.ordered(operands[place], [letters.get(axis, axis) for axis in axes])
        order = [result.get(axis, axis) for axis in entry.get("result_axes") or function.result]
        return self.ordered(self.use(entry, operands, attributes, letters, maps=order, dtype=dtype), self.maps[target])

    def matmul(self, operands, target, choice):
        (a, b), want = operands, self.maps[target]
        common = [index for index in self.maps[a] if index in self.maps[b] and index not in want]
        if len(common) != 1 or len(want) != 2:
            raise Unsupported("the index lists are not those of one matrix product")
        letters = {"m": want[0], "k": common[0], "n": want[1]}
        return self.product("matmul", operands, target, choice, letters, letters)

    def convolution(self, kind, operands, target, choice):
        n, rows, columns, channel = self.maps[target]
        _, first, second, inner = self.maps[operands[0]]
        (height, stride, dilation), (width, _, _) = _window(first, rows), _window(second, columns)
        attributes = {name: [{"size": size}] * 2 for name, size in (("strides", stride), ("dilations", dilation)) if size}
        letters = {"n": n, "H": first, "W": second, "c": channel if kind.startswith("depthwise") else inner,
                   "h": height, "w": width, "f": channel}
        return self.product(kind, operands, target, choice, letters,
                            {"n": n, "H": rows, "W": columns, "c": channel, "f": channel}, attributes)

    def windows(self, step, operands, choice, attributes):
        """A pooling along plain indices."""
        kind, name = step.kind, operands[0]
        have, letters = self.maps[name], [axis for axis in COMPUTATIONS[step.kind].operands[0]]
        entry = self.pick(self.fitting(kind, [name], attributes, self.type_of[name] in RANGE), choice, kind)
        role = next(role for role in entry["arguments"].values() if "operand" in role)
        given = dict(zip(letters, ["1"] * (len(letters) - len(have)) + have))
        name = self.ordered(name, [given[axis] for axis in role["axes"]])
        order = [step.changed.get(given[axis], given[axis]) for axis in entry["result_axes"]]
        name = self.use(entry, [name], attributes, maps=order, dtype=self.type_of[name])
        return self.apply("extract", [name], {"axis": order.index("1"), "index": 0}, dtype=self.type_of[name],
                          maps=[index for index in order if index != "1"]) if "1" in order else name

    def pooling(self, kind, operands, target, choice):
        (rows, columns, channel), (first, second, _) = self.maps[target], self.maps[operands[0]]
        (height, stride, _), (width, _, _) = _window(first, rows), _window(second, columns)
        # PyTorch pads with the smallest value, on both sides.
        self.when |= {name: 0 for expression in (first, second) for name in terms(expression)[1]}
        attributes = {"window": [{"size": height}, {"size": width}], **({"strides": [{"size": stride}] * 2} if stride else {})}
        name, dtype = operands[0], self.type_of[operands[0]]
        entry = self.pick(self.fitting(kind, [name], attributes, dtype in RANGE), choice, kind)
        role = next(role for role in entry["arguments"].values() if "operand" in role)
        name = self.ordered(name, [{"n": "1", "H": first, "W": second, "c": channel}[axis] for axis in role["axes"]])
        order = [{"n": "1", "H": rows, "W": columns, "c": channel}[axis] for axis in entry["result_axes"]]
        name = self.use(entry, [name], attributes, maps=order, dtype=dtype)
        name = self.apply("extract", [name], {"axis": order.index("1"), "index": 0}, dtype=dtype,
                          maps=[index for index in order if index != "1"])
        return self.ordered(name, self.maps[target])

    def movement(self, operands, target, choice):
        name, want, wanted = operands[0], self.maps[target], self.type_of[target]
        shape = {"shape": [{"size": index} for index in want]}
        if choice and not want:         # some operators that copy need an axis, such as aten.slice
            raise Unsupported("no further form")
        if not self.maps[name] and want:
            entry = self.pick([entry for entry in self.table.get("fill", ()) if set(shape) == {
                role["attribute"] for role in entry["arguments"].values() if "attribute" in role}], choice, "fill")
            return self.cast(self.use(entry, [name], shape, maps=want, dtype=None), wanted)
        if self.type_of[name] != wanted and ANY not in (self.type_of[name], wanted):
            if choice:
                raise Unsupported("no further form")
            name = self.convert(name, wanted)
        dtype, have = self.type_of[name], self.maps[name]
        whole = dtype in RANGE or dtype == ANY
        if sorted(have) != sorted(want):
            kind, attributes, name = "broadcast", shape, self.aligned(name, want)
        elif have != want:
            kind, attributes = "transpose", {"axes": [have.index(index) for index in want]}
        elif name not in operands:      # the conversion already gave a new tensor
            return name
        else:
            kind, attributes = "copy", {}
        entry = self.pick(self.fitting(kind, [name], attributes, whole), choice, kind)
        return self.use(entry, [name], attributes, maps=want, dtype=dtype)

    def conversion(self, kind, operands, target):
        """quantize divides by the scale, dequantize multiplies by it."""
        name, *scale = operands
        if None in (self.dtypes.get(name, ANY), self.dtypes[target]):
            raise Unsupported(f"PyTorch has no number type for {self.row[name if self.dtypes[target] else target]}: "
                              "the format is a TorchAO quantization, not an ATen operator")
        if not scale and self.type_of[target] in RANGE and self.type_of[name] in RANGE:
            raise Unsupported("an integer is narrowed, and the operation names no scale")
        if scale:
            name = self.convert(name, "float32") if self.type_of[name] in RANGE else self.computable(name)
            dtype, factor = self.type_of[name], scale[0]
            factor = self.convert(factor, dtype) if self.type_of[factor] in STORED_ONLY else factor
            name = self.apply("div" if kind == "quantize" else "mul", [name, factor], maps=self.maps[name], dtype=dtype)
        return self.convert(name, self.type_of[target])

    def spread(self, name, want):
        """Repeat a value along the indices it does not have."""
        if set(self.maps[name]) == set(want):
            return self.ordered(name, want)
        return self.apply("broadcast", [self.aligned(name, want)], {"shape": [{"size": index} for index in want]}, maps=want,
                          dtype=self.type_of[name])

    def attributes(self, step):
        """The attributes of a step as arguments of a call."""
        def each(value):
            if isinstance(value, dict):
                return {key: each(part) for key, part in value.items()}
            if isinstance(value, (list, tuple)):
                return [each(part) for part in value]
            return value if not isinstance(value, str) else {"number" if value in self.operation["operands"] else "size": value}
        return {name: value if name in ("axis", "axes") else each(value) for name, value in step.attributes.items()}

    def program(self, choices):
        names, done, results = {}, {}, self.operation["results"]
        for number, step in enumerate(flow(self.operation)):
            kind, operands = step.kind, [names.get(name, name) for name in step.inputs]
            choice, group, last = choices[number], COMPUTATIONS[kind].group, step.result if step.result in results else results[-1]
            attributes, target = self.attributes(step), last if step.result == last else None
            # In the middle of several steps a value has the order of its largest operand.
            order = self.maps[target] if target else max((self.maps[name] for name in operands if name in self.maps), key=len)
            shape = order if step.axes is None else [index for index in dict.fromkeys([*order, *step.axes]) if index in step.axes]
            if group == CONVERSION:
                if choice:
                    raise Unsupported("no further form")
                name = self.conversion(kind, operands, last)
            elif group == ELEMENTWISE:
                name = self.elementwise(kind, operands, shape, choice, attributes)
            elif group == POOLING:
                name = self.windows(step, operands, choice, attributes) if attributes else self.pooling(kind, operands, last, choice)
            elif kind in LOOKUPS:
                name = self.lookup(step, operands, choice)
            elif kind in PLACED:
                name = self.movement(operands, last, choice) if target else operands[0]
            elif group == MOVEMENT or attributes.get("axis") and kind not in ("argmax", "argmin"):
                name = self.along(step, operands, choice, attributes)
            elif group == REDUCTION:
                name = self.reduction(kind, operands, shape, choice)
            elif kind == "matmul":
                name = self.matmul(operands, last, choice)
            elif group == CONVOLUTION:
                name = self.convolution(kind, operands, last, choice)
            else:
                raise Unsupported(f"the index lists of {kind} are not handled yet")
            names[step.result] = name
            if target:
                done[target] = self.spread(name, self.maps[target])
        dtypes = dict(self.type_of)
        for target, name in done.items():
            have, want = self.type_of[name], self.type_of[target]
            if self.dtypes[target] is None:
                self.open.append(f"{target} is rounded to {self.row[target]} afterwards (TorchAO)")
            elif have in RANGE and want in RANGE and RANGE[have][1] > RANGE[want][1]:
                self.open.append(f"{target} is narrowed from {have} to {want}, and the operation names no scale")
                dtypes[target] = have
            elif have != want and ANY not in (have, want):
                done[target] = self.convert(name, want)
        operands = self.operation["operands"]
        return Program(self.calls, done, {name: dtypes[name] for name in operands},
                       [name for name in operands if self.dtypes[name] is None], self.open, self.when)


def aten_calls(target, operation, row, table):
    """The PyTorch programs that compute an operation in the formats of ``row``, the best one first.

    ``table`` gives the ATen operators of each computation. There is one program for every operator that fits one step, with
    the first operator for the other steps. Raises Unsupported when there is none."""
    record = target.operations[operation]
    kinds, parts = steps(record), [name for name in record["operands"] if _part_of_a_format(target.formats, row[name])]
    if len(parts) == len(record["operands"]) and all(COMPUTATIONS[kind].group == MOVEMENT for kind in kinds):
        raise Unsupported(f"it loads {row[parts[0]]} values that belong to the format of another operand, and a PyTorch "
                          "program never sees them. The operation that reads that operand tests them")
    programs, reason = [], None
    for position in range(len(kinds)):
        for choice in range(max(map(len, table.values()))):
            try:
                program = _Builder(target, operation, row, table).program(
                    [choice if place == position else 0 for place in range(len(kinds))])
            except Unsupported as error:
                reason = reason or error
                break
            if program not in programs:
                programs.append(program)
    if not programs:
        raise reason
    return programs

# endregion

# region 3. Running a program, and the second check


def run(program, sizes, values):
    """The results of a program as float64: {result operand: array}. ``values`` has the number of every element."""
    import torch

    def argument(x):
        if isinstance(x, str):
            return held[x]
        if isinstance(x, dict):
            (kind, x), = x.items()
            return {"size": lambda x: evaluate(x, sizes), "dtype": lambda name: getattr(torch, name), "literal": lambda literal: literal,
                    "number": lambda name: held[name].item()}[kind](x)
        return [argument(each) for each in x] if isinstance(x, list) else x

    held = {name: torch.as_tensor(np.array(x)).to(getattr(torch, "uint8" if program.dtypes[name] == ANY else
                                                          program.dtypes[name])) for name, x in values.items()}
    for call in program.calls:
        _, name, overload = call["op"].split(".")
        result = getattr(getattr(torch.ops.aten, name), overload)(**{key: argument(x) for key, x in call["arguments"].items()})
        held[call["result"]] = result[call["output"]] if isinstance(result, (tuple, list)) else result
    return {name: held[result].to(torch.float64).numpy() for name, result in program.results.items()}


def compare(target, examples, table):
    """Check results with PyTorch: {operation and formats: {"elements", "wrong", "distance", "operators"}, or the reason why
    there is no program}

    A matrix product cuts off low bits in many places, so a single element can be further off. All products of a format row
    together have to be within 5 %, on ordinary data. Of any other operation each element has to be, on all values."""
    report, programs, sums = {}, {}, {}
    for one in examples:
        case, record = one.case, target.operations[one.case.operation]
        product = bool(set(steps(record)) & CONTRACTIONS)
        if case.group != "values" or product and case.detail != "normal":
            continue
        label = case.title(target)
        if label not in report:
            try:
                programs[label] = aten_calls(target, case.operation, case.row, table)[0]
                report[label] = {"elements": 0, "wrong": 0, "operators": [call["op"] for call in programs[label].calls]}
                sums[label] = np.zeros(2)
            except Unsupported as reason:
                report[label] = str(reason)
        if label not in programs:
            continue
        axes, row = record["operands"], report[label]
        # A sum starts from 0 here, whatever the device can add to.
        values = {name: np.zeros([case.sizes[index] for index in axes[name]]) for name in {record.get("init")} & set(axes)}
        values |= {name: np.multiply(*value(target.format(case.operation, name, case.row[name]), planes, axes[name]))
                   for name, planes in one.drawn.items()}
        for name, wanted in run(programs[label], case.sizes, values).items():
            result, kind = one.results[name], target.formats[case.row[name]].element
            numbers, wanted = decode(result.planes["elements"], kind)[result.known], wanted[result.known]
            least = (result.tolerance or {"absolute": int(isinstance(kind, IntegerType))})["absolute"]
            near = within(numbers, wanted, {"relative": TOLERANCE, "absolute": least}, kind)
            row["elements"] += numbers.size
            if product:
                sums[label] += np.sum((numbers - wanted) ** 2), np.sum(wanted**2)
                row["distance"] = float(np.sqrt(sums[label][0] / sums[label][1]))
                row["wrong"] = 0 if row["distance"] <= TOLERANCE else row["elements"]      # NaN is wrong
            else:
                row["wrong"] += int((~near).sum())
    return report

# endregion
