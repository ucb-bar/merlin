"""What a design can compute, as ATen operators, and which of them a captured program contains.

Both sides use the table of ``merlin design aten`` (:mod:`merlin.testgen.support.parts`). A design says which computations
its operations do. ``scope`` turns that into the operators that the device can run: an operation computes what the operator does,
or the design has an operation for each step that the operator is lowered to.

These steps also say which operators need no test of their own. If every step of an operator is tested, movement included,
the compiler gets nothing new from it (``untested``).

``emitted`` reads the same from a captured program. Its operators are the ones that PyTorch exported and the ones that
model2MLIR saw after PyTorch split them. Its computations come from the lowered program, step by step.

An operation of a design may do several steps in one go, and none of them alone: Gemmini scales a sum and rounds it to int8 when
it stores it, but it cannot multiply two matrices element by element. So a step only counts by itself if an operation does just
that. Otherwise the program needs all steps of the operation, in its order (``whole``). A computation that takes several operations,
such as a division on a device with a reciprocal, counts too. The rules for this are the ones that the compiler places by
(:mod:`merlin.contracts.isa.realize`).

Every program starts in the formats of the design (:mod:`.formats`). One that takes or returns anything else needs the host, as
does one that computes block scales. This decides which operators the mixes use. The modules are tested in any case, and the
report says what they leave to the host.

An operation can also do what a program needs several loops for: a convolution with its bias, relu, the scale and the rounding, or
the average of an image. ``Scope.flow`` puts the steps of such loops together.

The array multiplies numbers of its own format. ``emitted`` follows each factor of a product back to one, over movement and
exact casts. To widen a factor belongs to the product, and is no step for the host.

This is a rough check that errs on the side of the host. Apart from the factors, it does not look at the formats inside of a
program, nor at sizes and the order of axes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from merlin.contracts.isa.computations import COMPUTATIONS, CONTRACTIONS, ELEMENTWISE, MOVEMENT, POOLING
from merlin.contracts.isa.operations import format_rows
from merlin.contracts.isa.realize import Device
from merlin.contracts.isa.steps import plain as follows, steady
from merlin.contracts.numerics.data_format import DataFormat

from .formats import formats_of
from .sizes import usable

# Moving data is part of running anything, and a cast belongs to the formats around it.
MOVING = {name for name, row in COMPUTATIONS.items() if row.group == MOVEMENT} | {"cast", "bitcast"}
CASTS = {"arith.extf", "arith.truncf", "arith.extsi", "arith.sitofp"}
EVERYWHERE = {"copy"}       # every program loads its inputs and stores its results
FORMATS = {"cast", "bitcast"}


@dataclass(frozen=True)
class Scope:
    computations: dict      # computation -> the formats of the results that the design computes with it
    done: frozenset         # those that it does by themselves: with one operation, with several, or with a fixed operand
    whole: frozenset        # the steps of each operation that does several, in order
    operators: dict         # ATen operator -> the ways to lower it, each a list of steps
    formats: object         # what programs start in and compute in
    loops: dict = field(default_factory=dict)       # {steps that one operation does and a program in several loops: the computation}

    def flow(self, one):
        """The operations of a program, where one operation of the device does the steps of several loops in one place."""
        flow = [([*own], sources) for own, sources in one.flow]
        for place, (own, _) in enumerate(flow):
            readers = [i for i, (_, sources) in enumerate(flow) if place in sources]
            after = computing(flow[readers[0]][0])[:1] if len(readers) == 1 else ()
            for start in range(len(own) if len(readers) == 1 else 0):
                begun = computing(own[start:])
                if begun and own[start] is begun[0] and any(
                        len(begun) < len(names) and _follow(names[:len(begun + after)], begun + after) for names in self.loops):
                    flow[readers[0]][0][:0] = own[start:]
                    del own[start:]
                    break
        return tuple((tuple(own), sources) for own, sources in flow)

    def contained(self, one):
        """The computations of a program, and those of the device that it does in several loops, such as an average."""
        parts = [computing(own[i:]) for own, _ in self.flow(one) for i in range(len(own))]
        return one.computations | {name for names, name in self.loops.items() if any(_follow(names, steps) for steps in parts)}

    @property
    def requantizes(self):
        """Can the device convert a value that it computed to the format that it multiplies?"""
        return "quantize" in self.done or any(names[-1] == "quantize" for names in self.whole)


@dataclass(frozen=True)
class Emitted:
    """What the programs of a test emit. ``nodes`` are the operations with everything that they read (:mod:`.dependencies`)."""
    operators: frozenset
    computations: frozenset
    steps: tuple            # the lowered program, as merlin.compiler.discovery.steps gives it
    ends: frozenset         # the MLIR types of its inputs, weights and results
    flow: tuple = ()        # the operations of the program and where their operands come from, from the same module
    factors: frozenset = frozenset()    # the MLIR types of the numbers that it multiplies without converting them to the operand format
    nodes: tuple = ()


def _inside(step, have):
    """Does the design have an operation for this step, or for everything it is made of?"""
    return any(name in have for name in (step["computation"], *step.get("also", ()))) or bool(step.get("made_of")) and all(
        _inside(part, have) for part in step["made_of"])


def computing(steps):
    return [step for step in steps if step["computation"] not in MOVING]


def _follow(names, steps):
    """Do these steps begin with these computations?"""
    return len(steps) >= len(names) and all(name in (step["computation"], *step.get("also", ())) for name, step in zip(names, steps))


def _label(step):
    return step["computation"] or f"?{step.get('aten') or step['mlir']}"


def outside(steps, have, whole=()):
    """The steps that the design has no operation for. Movement is left out."""
    steps, found = computing(steps), []
    while steps:
        size = max((len(names) for names in whole if _follow(names, steps)), default=0)
        if not size and not _inside(steps[0], have):
            found.append(_label(steps[0]))
        steps = steps[size or 1:]
    return found


def on_host(one, limits):
    """What the host has to do in a program: steps, and formats at its ends that the device does not take."""
    foreign = one.ends - {limits.formats.operand, limits.formats.vector}
    return [*dict.fromkeys(name for own, _ in limits.flow(one) for name in outside(own, limits.done, limits.whole)),
            *(f"a tensor of {kind}" for kind in sorted(foreign)),
            *(f"a matrix product of {kind} numbers" for kind in sorted(one.factors))]


def hand_offs(flow, have, whole=()):
    """{"array > vector": how often} for the data that a program passes on. ``array`` computes matrix products and convolutions,
    ``vector`` is every other operation of the device, and ``host`` computes what the device has no operation for. ``memory``
    counts if all operands come from there. Movement belongs to the steps around it."""
    at, counts = [], Counter()
    for own, sources in flow:
        before = set().union(*({"memory"} if source is None else at[source] for source in sources)) or {"memory"}
        before = before - {"memory"} or before
        host = outside(own, have, whole)
        for step in own:
            if step["computation"] in MOVING:
                continue
            here = ("host" if _label(step) in host else
                    "array" if CONTRACTIONS.intersection(_names([step])) else "vector")
            counts.update(f"{place} > {here}" for place in before)
            before = {here}
        at.append(before)
    return dict(sorted(counts.items()))


def untested(ways, have):
    """The steps of an operator that ``have`` does not contain, for the way to lower it that lacks the fewest."""
    return min(({_label(step) for step in way if step["computation"] not in EVERYWHERE | FORMATS and not _inside(step, have)}
                for way in ways), key=len)


def _plain(table):
    """{computation: its links that fix no argument of the operator}. Only with alpha = -1, sub is an add."""
    return {name: [entry for entry in row["whole"] if not any("literal" in role for role in entry["arguments"].values())]
            for name, row in table["computations"].items()}


def _with_constants(plain, have):
    """The computations of a design, and those that a call of the same operator also gives if one operand is fixed."""
    def call(entry):
        return entry["op"], entry.get("result"), *sorted(entry["arguments"])

    fixed = {call(entry) for name in have for entry in plain[name] if "when" in entry}
    return frozenset(have) | {name for name, entries in plain.items() if COMPUTATIONS[name].elements != "b" and any(
        "when" not in entry and call(entry) in fixed for entry in entries)}


def _made(device):
    """The elementwise computations that the device does with one or more of its operations."""
    return {name for name, row in COMPUTATIONS.items() if row.group == ELEMENTWISE and device.computes(name)}


def _special(row, plain, steps):
    """Was the operator lowered with an argument that turns it into another one? An ELU with a slope of 0 is a ReLU."""
    return (len(steps) == 1 and {COMPUTATIONS[name].group for name in row["whole"]} == {ELEMENTWISE}
            and plain.isdisjoint((steps[0]["computation"], *steps[0].get("also", ()))))


def _ways(row, plain, have):
    """How the device can run an operator: the ways to lower it, or None."""
    ways = [way for way in row["lowerings"] if way]
    if equal := sorted(name for name in plain if name in have and name not in MOVING):
        return ways + [[{"computation": name}] for name in equal]
    if not ways:
        return None
    steps = computing(max(ways, key=len))
    return None if not steps or outside(steps, have) or _special(row, plain, steps) else ways


def _averages(device):
    """{computation: (the formats of its results, the ways that a program writes it)} for the averages of a device."""
    return {offer.kind: ({offer.formats[-1][1]}, {("dequantize", sums, "div", "quantize") for sums in (
        offer.kind.replace("mean", "sum"), "reduce_sum")}) for offer in device.windows if offer.averages}


def scope(design, table):
    """The computations and the ATen operators that a design has operations for."""
    computations, alone, whole, device, formats = {}, set(), set(), Device(design), formats_of(design)
    scaled = {name for name, row in design.numerics["formats"].items() if DataFormat.from_record(name, row).scales}
    for record in usable(design).values():
        kinds = tuple(step.kind for step in steady(record))
        if not follows(record) and {COMPUTATIONS[kind].group for kind in kinds} != {POOLING}:
            continue
        for row, _ in format_rows(record):
            results = {row[name] for name in record["results"]}
            if results & scaled:        # the device would compute block scales
                continue
            for kind in kinds:
                computations.setdefault(kind, set()).update(results)
            if len(kinds) == 1:
                alone |= {*kinds}
            else:
                whole.add(kinds)
    averages, loops = _averages(device), {names: names[0] for names in whole if CONTRACTIONS.intersection(names)}
    for name, (results, ways) in averages.items():
        computations[name] = results
        whole |= ways
        loops |= dict.fromkeys(ways, name)
    if not computations:
        raise ValueError(f"{design.name} describes no operations in its ISA view")
    plain, meaning = _plain(table), {}
    for name, entries in plain.items():
        for entry in entries:
            meaning.setdefault(entry["op"], set()).add(name)
    done = _with_constants(plain, alone) | _made(device)
    # A program for a design that stores every result in a narrow format scales and rounds it anyway.
    rounded = {names[0] for names in whole if names[1:] == ("mul", "quantize")} | averages.keys() if formats.stored else set()
    operators = {name: ways for name, row in table["operators"].items()
                 if (ways := _ways(row, meaning.get(name, set()), done | rounded))}
    return Scope({name: sorted(results) for name, results in computations.items()}, done, frozenset(whole), operators,
                 formats, loops)


def _names(steps):
    for step in steps:
        yield from filter(None, (step["computation"], *step.get("also", ())))
        yield from _names(step.get("made_of", ()))


def _from(value, kind):
    """Does a number in ``value`` come from one of the type ``kind``, with only movement and exact casts in between?"""
    from xdsl.dialects.builtin import TensorType
    from xdsl.ir import BlockArgument

    from merlin.compiler.discovery.steps import number

    if str(value.type.element_type if isinstance(value.type, TensorType) else value.type) == kind or number(value) == 0:
        return True
    if isinstance(value, BlockArgument):
        loop = value.block.parent_op()
        return loop.name == "linalg.generic" and _from(loop.operands[value.index], kind)
    op = value.owner
    if op.name == "linalg.generic":
        return _from(op.body.block.last_op.operands[value.index], kind)
    read = [one for one in op.operands if isinstance(one.type, TensorType) or op.name in CASTS]
    return op.name == "tensor.empty" or (op.name in CASTS or _moves(op)) and bool(read) and all(_from(one, kind) for one in read)


def _moves(op):
    return op.name.startswith("tensor.") or op.name in ("linalg.transpose", "linalg.broadcast")


def _factors(main, kind):
    """The types of the factors of matrix products and convolutions that do not come from numbers of the type ``kind``."""
    from merlin.compiler.discovery.steps import operation_steps

    return frozenset(str(value.type.element_type) for op in main.walk()
                     if op.name.startswith("linalg.") and CONTRACTIONS.intersection(_names(operation_steps(op, set())))
                     for value in op.operands[:2] if not _from(value, kind))


def _folded(flow):
    """The operations of a program without the ones that widen the factors of a product, which is a part of the product."""
    flow = [([*own], sources) for own, sources in flow]
    readers = {place: [i for i, (_, sources) in enumerate(flow) if place in sources] for place in range(len(flow))}

    def multiplied(place):
        """Do only products read this result, over any movement?"""
        return bool(readers[place]) and all(
            CONTRACTIONS.intersection(_names(flow[i][0])) or
            all(step["computation"] in MOVING for step in flow[i][0]) and multiplied(i) for i in readers[place])

    for place, (own, _) in enumerate(flow):
        if own and own[-1]["computation"] == "dequantize" and multiplied(place):
            own.pop()
    return tuple((tuple(own), sources) for own, sources in flow)


def emitted(record, text, table, formats):
    """The operators and computations of a program of an m2m bundle: its ``record`` in the manifest and its MLIR."""
    from xdsl.dialects.builtin import TensorType

    from merlin.compiler.frontend.ir import parse
    from merlin.compiler.discovery.steps import flow, steps

    from .dependencies import graph

    operators = frozenset(name for name in (*record["aten_ops"], *(site["overload"] for site in record["original_aten_sites"]))
                          if name.startswith("aten."))
    module = parse(text)
    main = next(op for op in module.ops if op.name == "func.func" and op.body.blocks)
    ends = {str(kind.element_type) for kind in (*main.function_type.inputs, *main.function_type.outputs)
            if isinstance(kind, TensorType)}
    found = tuple(steps(module))
    rows = (table["operators"].get(name, {"whole": ()}) for name in operators)
    # A constant is no step, so an operator such as full only shows by its name. It has to have a single meaning.
    single = {next(iter(whole)) for row in rows if len(whole := set(row["whole"])) == 1}
    return Emitted(operators, frozenset({*_names(found), *(single & MOVING), *EVERYWHERE}), found,
                   frozenset(ends), _folded(flow(module)), _factors(main, formats.operand), graph(main))
