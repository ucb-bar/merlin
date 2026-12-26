"""How a placed operation rounds to an integer, and how the program that it comes from does.

Both are the same, unless a design rounds in its own way and says in nums.py how far off that may be: the ``conversions`` of the integer
format then name a ``tolerance``. The placed function computes what the hardware does, so that a compiler can be right to the last
bit. Its attribute ``program = {ties = "even", scale = 0.3 : f32}`` keeps what the program says, for a check of everything else.
Several factors in a row are ``scale = ["mul", 0.3 : f32, "div", 1.7 : f32]``, since each step rounds to FP32. A sum or a product of
two tensors with a scale each has one entry for either tensor, such as ``scale = [0.43 : f32, 0.71 : f32]``, and one more for what the
program does after it. An average has one for the steps before it adds the numbers up, and one for those after it with the division.

* A module in which every placed function computes that (:func:`merlin.compiler.placement.outlined.as_written`) has to equal the program.
* Each operation by itself has to be within its tolerance on the same inputs (:func:`differences`). If it takes a scale for each
  kernel, all of them have to be in the range of the design.

How far the outputs of a whole program are apart is no error, since later operations can make a difference of 1 larger.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import prod

from xdsl.dialects.builtin import ArrayAttr, DictionaryAttr, FloatAttr, StringAttr, f32

from merlin.contracts.isa.realize import WindowOffer, holds, is_number, nearest
from merlin.contracts.numerics.data_format import F32


@dataclass(frozen=True)
class Rounding:
    """Where halves go, "even" or "away", and ``steps``, which scale the number in FP32: a row of ("mul", number) and ("div", number) in the
    order of the program. There is no row without a scale, usually one, and two or three for two tensors with a scale each: for the first
    one, for the second one, and for their sum or product. An average has two: for the numbers, and for their sum."""
    ties: str = "even"
    steps: tuple = ()


def accepted(offer, ties, steps=()):
    """The scale and the fields ``ties`` and ``program`` of a step that does an operation of the ISA for a program that rounds and scales like
    this (:class:`Rounding`), or None if the results would differ and the design does not accept that. For a sum with several rows, the
    scale is a pair: the ratio and the scale of the operation. ``steps`` can also be the only factor."""
    steps = ((("mul", steps),),) if is_number(steps) else steps
    kind, window = offer.scales_in, isinstance(offer, WindowOffer)
    paired = len(steps) > 1 and not window and offer.ratio is not None
    scale = float(product(sum(steps, ()))) if steps and not window and not paired else None
    if ties == offer.ties and (not steps or scale and [[name for name, _ in row] for row in steps] == [["mul"]] and (
            kind is None or holds(kind, scale))):
        return scale, {"ties": ties, "program": None}
    if paired:
        _, scale = shared(offer, steps) or (None, None)
    elif scale is not None:
        scale = nearest(F32 if kind is None else kind, scale)
    if offer.rounding is None or scale is None and steps and not window:
        return None
    return scale, {"ties": offer.ties, "program": Rounding(ties, steps)}


def product(steps):
    """All factors of a row as one exact number."""
    return prod((Fraction(number) if name == "mul" else 1 / Fraction(number) for name, number in steps), start=Fraction(1))


def cancels(steps, size=1):
    """Do these steps together only divide by ``size``, up to the rounding of each one to FP32?"""
    return abs(product(steps) * size - 1) <= Fraction(len(steps) + 1, 1 << 23)


def shared(offer, steps):
    """(error, (ratio, scale)) for an operation that adds two tensors with a scale each, or None if the design does not accept what is
    different for a program with these rows. The error is how far the sum can be off before the last rounding, with the steps of the
    program, which each round to FP32. The rounded numbers differ by at most 1 as long as it is below 1."""
    first, second = (product(row) * product(sum(steps[2:], ())) for row in steps[:2])
    if offer.ratio is None or offer.rounding is None or not first or second <= 0 or (
            scale := nearest(offer.scales_in, float(second))) is None or first < 0 and not offer.ratio[1].signed:
        return None
    kind, largest = offer.ratio[1], 1 << int(offer.elements[0][1:]) - 1
    ratio = kind.decode(kind.encode(first / Fraction(scale)))
    off = abs(Fraction(ratio) * Fraction(scale) - first) + abs(Fraction(scale) - second)
    error = largest * (off + (abs(first) + second) * (1 + sum(map(len, steps))) / (1 << 23))
    accepts = error < offer.design.numerics["tolerances"][offer.rounding]["absolute"] and offer.holds(scale, ratio)
    return (error, (ratio, scale)) if accepts else None


def rounding_attributes(step):
    """The attributes of a step that does not round halves to the even integer, or not like its program."""
    found = {} if step.ties == "even" else {"ties": StringAttr(step.ties)}
    if step.program is not None:
        rows = [FloatAttr(row[0][1], f32) if [name for name, _ in row] == ["mul"] else ArrayAttr(
            [part for name, number in row for part in (StringAttr(name), FloatAttr(number, f32))]) for row in step.program.steps]
        scale = {"scale": rows[0] if len(rows) == 1 else ArrayAttr(rows)} if rows else {}
        found["program"] = DictionaryAttr({"ties": StringAttr(step.program.ties), **scale})
    return found


def rounding_of(placed):
    """The fields of a step that these attributes describe."""
    def row(value):
        parts = [StringAttr("mul"), value] if isinstance(value, FloatAttr) else value.data
        return tuple((name.data, number.value.data) for name, number in zip(parts[::2], parts[1::2], strict=True))

    program, rows = placed["program"].data if "program" in placed else {}, []
    if (scale := program.get("scale")) is not None:
        rows = scale.data if isinstance(scale, ArrayAttr) and scale.data and not isinstance(scale.data[0], StringAttr) else [scale]
    return {"ties": placed["ties"].data if "ties" in placed else "even",
            "program": Rounding(program["ties"].data, tuple(map(row, rows))) if program else None}


def differences(module, arguments, designs, evaluate_bound=None):
    """Run a placed program and compare each operation that has a ``program`` with it, on the inputs that the operation gets there.
    Returns the outputs, the largest difference, and what is wrong: the names of the operations that are further off than their design
    accepts, and those that get a scale which the design cannot hold."""
    import numpy as np
    from xdsl.dialects import builtin, func
    from xdsl.ir import Region

    from merlin.compiler.interface.operation import as_written, body, tolerance_of
    from merlin.compiler.placement.outlined import dispatches
    from merlin.contracts.isa.realize import Device
    from merlin.verification.numerical import largest_difference
    from merlin.verification.reference import evaluate

    def alone(step):
        return builtin.ModuleOp([func.FuncOp("forward", step.types(), Region(body(step)))])

    def per_channel(step, device):
        return next((offer for offer in device.scaled if offer.per_channel and offer.operation == step.operation), None)

    devices, steps, known, largest, beyond = {design.name: Device(design) for design in designs}, {}, {}, [0], {}
    for row in dispatches(module):
        if "program" in row.attributes:
            if row.function not in known:
                step, device = row.step(), devices[row.unit]
                known[row.function] = (step.operation, tolerance_of(step, device), per_channel(step, device), alone(step),
                                       alone(as_written(step)))
            steps[row.call] = known[row.function]

    def compare(op, env):
        if op not in steps:
            return evaluate_bound and evaluate_bound(op, env)
        name, tolerance, offer, *both = steps[op]
        inputs = [env[id(value)] for value in op.operands]
        found, wanted = (evaluate(one, inputs)[0] for one in both)
        largest.append(largest_difference(wanted, found))
        if np.any(np.abs(found.astype(float) - wanted) > tolerance["relative"] * np.abs(wanted.astype(float)) + tolerance["absolute"]):
            beyond[name] = None
        if offer is not None and not offer.spans(inputs[-1]):
            beyond[f"{name} takes scales from 0 to {offer.scale.max}, and gets one of {max(inputs[-1], key=abs)}"] = None
        return [found]

    outputs = evaluate(module, arguments, evaluate_bound=compare)
    return outputs, max(largest), [*beyond]


__all__ = ["Rounding", "accepted", "cancels", "differences", "product", "rounding_attributes", "rounding_of", "shared"]
