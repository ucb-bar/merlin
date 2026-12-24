"""What a design can compute, as ATen operators, and which of them a captured program contains.

Both sides use the table of ``merlin design aten`` (:mod:`merlin.testgen.support.parts`). A design says which computations
its operations do. ``scope`` turns that into the operators that the device can run: an operation computes what the operator does,
or the design has an operation for each step that the operator is lowered to.

These steps also say which operators need no test of their own. If every step of an operator is tested, movement included,
the compiler gets nothing new from it (``untested``).

``emitted`` reads the same from a captured program. Its operators are the ones that PyTorch exported and the ones that
model2MLIR saw after PyTorch split them. Its computations come from the lowered program, step by step.

Formats matter in one way. Most modules compute in FP32, and the formats of a design are applied to them by quantization. A
module that itself stores numbers in 8 bits or less only fits a design with that format. Sizes and the order of axes are not
compared.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from merlin.contracts.isa.computations import COMPUTATIONS, CONTRACTIONS, ELEMENTWISE, MOVEMENT
from merlin.contracts.isa.operations import format_rows, steps as steps_of
from merlin.contracts.numerics.data_format import DataFormat

# Moving data is part of running anything, and a cast belongs to the formats around it.
MOVING = {name for name, row in COMPUTATIONS.items() if row.group == MOVEMENT} | {"cast", "bitcast"}
EVERYWHERE = {"copy"}       # every program loads its inputs and stores its results
FORMATS = {"cast", "bitcast"}


@dataclass(frozen=True)
class Scope:
    computations: dict      # computation -> the formats of the results that the design computes with it
    done: frozenset         # these and what the same operations do with a fixed operand, such as negf with a mul by -1
    operators: dict         # ATen operator -> the ways to lower it, each a list of steps
    small: frozenset        # the MLIR types with 8 bits or less that its operations take and PyTorch can store


@dataclass(frozen=True)
class Emitted:
    operators: frozenset
    computations: frozenset
    steps: tuple            # the lowered program, as merlin.testgen.support.lowering gives it
    small: frozenset        # the MLIR types with 8 bits or less that it stores numbers in
    flow: tuple = ()        # the operations of the program and where their operands come from, from the same module


def _inside(step, have):
    """Does the design have an operation for this step, or for everything it is made of?"""
    return any(name in have for name in (step["computation"], *step.get("also", ()))) or bool(step.get("made_of")) and all(
        _inside(part, have) for part in step["made_of"])


def _label(step):
    return step["computation"] or f"?{step.get('aten') or step['mlir']}"


def outside(steps, have):
    """The steps that the design has no operation for. Movement is left out."""
    return [_label(step) for step in steps if step["computation"] not in MOVING and not _inside(step, have)]


def hand_offs(flow, have):
    """{"array > vector": how often} for the data that a program passes on. ``array`` computes matrix products and convolutions,
    ``vector`` is every other operation of the device, and ``host`` computes what the device has no operation for. ``memory``
    counts if all operands come from there. Movement belongs to the steps around it."""
    at, counts = [], Counter()
    for own, sources in flow:
        before = set().union(*({"memory"} if source is None else at[source] for source in sources)) or {"memory"}
        before = before - {"memory"} or before
        for step in own:
            if step["computation"] in MOVING:
                continue
            here = ("host" if not _inside(step, have) else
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
    steps = [step for step in max(ways, key=len) if step["computation"] not in MOVING]
    return None if not steps or outside(steps, have) or _special(row, plain, steps) else ways


def scope(design, table):
    """The computations and the ATen operators that a design has operations for."""
    computations, used = {}, set()
    for record in design.isa.get("operations", {}).values():
        for row, _ in format_rows(record):
            used |= set(row.values())
            for kind in steps_of(record):
                computations.setdefault(kind, set()).update(row[name] for name in record["results"])
    if not computations:
        raise ValueError(f"{design.name} describes no operations in its ISA view")
    plain, meaning = _plain(table), {}
    for name, entries in plain.items():
        for entry in entries:
            meaning.setdefault(entry["op"], set()).add(name)
    done = _with_constants(plain, computations)
    formats = [DataFormat.from_record(name, row) for name, row in design.numerics["formats"].items() if name in used]
    small = {row.element.mlir for row in formats if row.element.bits <= 8 and not row.scales and not row.codebook}
    operators = {name: ways for name, row in table["operators"].items() if (ways := _ways(row, meaning.get(name, set()), done))}
    return Scope({name: sorted(results) for name, results in computations.items()}, done, operators, frozenset(small))


def _names(steps):
    for step in steps:
        yield from filter(None, (step["computation"], *step.get("also", ())))
        yield from _names(step.get("made_of", ()))


def emitted(record, text, table):
    """The operators and computations of a program of an m2m bundle: its ``record`` in the manifest and its MLIR."""
    from xdsl.dialects.builtin import TensorType

    from merlin.compiler.frontend.ir import parse
    from merlin.testgen.support.lowering import flow, steps

    operators = frozenset(name for name in (*record["aten_ops"], *(site["overload"] for site in record["original_aten_sites"]))
                          if name.startswith("aten."))
    module = parse(text)
    types = {value.type.element_type for op in module.walk() for value in (*op.operands, *op.results)
             if isinstance(value.type, TensorType)}
    found = tuple(steps(module))
    rows = (table["operators"].get(name, {"whole": ()}) for name in operators)
    # A constant is no step, so an operator such as full only shows by its name. It has to have a single meaning.
    single = {next(iter(whole)) for row in rows if len(whole := set(row["whole"])) == 1}
    return Emitted(operators, frozenset({*_names(found), *(single & MOVING), *EVERYWHERE}), found,
                   frozenset(str(kind) for kind in types if hasattr(kind, "bitwidth") and 1 < kind.bitwidth <= 8),
                   tuple(flow(module)))
