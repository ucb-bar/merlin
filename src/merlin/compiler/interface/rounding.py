"""How a placed operation rounds to an integer, and how the program that it comes from does.

Both are the same, unless a design rounds in its own way and says in nums.py how far off that may be: the ``conversions`` of the integer
format then name a ``tolerance``. The placed function computes what the hardware does, so that a compiler can be right to the last
bit. Its attribute ``program = {ties = "even", scale = 0.3 : f32}`` keeps what the program says, for a check of everything else:

* A module in which every placed function computes that (:func:`merlin.compiler.placement.outlined.as_written`) has to equal the program.
* Each operation by itself has to be within its tolerance on the same inputs (:func:`differences`). If it takes a scale for each
  kernel, all of them have to be in the range of the design.

How far the outputs of a whole program are apart is no error, since later operations can make a difference of 1 larger.
"""

from __future__ import annotations

from dataclasses import dataclass

from xdsl.dialects.builtin import DictionaryAttr, FloatAttr, StringAttr, f32

from merlin.contracts.isa.realize import holds, nearest


@dataclass(frozen=True)
class Rounding:
    """Where halves go, "even" or "away", and the scale, if there is one."""
    ties: str = "even"
    scale: float | None = None


def accepted(offer, ties, scale=None):
    """The scale and the fields ``ties`` and ``program`` of a step that does an operation of the ISA for a program that rounds like
    this, or None if the results would differ and the design does not accept that. ``scale`` is a number, or None if there is none."""
    kind = offer.scales_in
    if ties == offer.ties and (scale is None or kind is None or holds(kind, scale)):
        return scale, {"ties": ties, "program": None}
    found = scale if scale is None or kind is None else nearest(kind, scale)
    if offer.rounding is None or found is None and scale is not None:
        return None
    return found, {"ties": offer.ties, "program": Rounding(ties, scale)}


def rounding_attributes(step):
    """The attributes of a step that does not round halves to the even integer, or not like its program."""
    found = {} if step.ties == "even" else {"ties": StringAttr(step.ties)}
    if step.program is not None:
        scale = {} if step.program.scale is None else {"scale": FloatAttr(step.program.scale, f32)}
        found["program"] = DictionaryAttr({"ties": StringAttr(step.program.ties), **scale})
    return found


def rounding_of(placed):
    """The fields of a step that these attributes describe."""
    program = placed["program"].data if "program" in placed else None
    return {"ties": placed["ties"].data if "ties" in placed else "even", "program": None if program is None else Rounding(
        program["ties"].data, program["scale"].value.data if "scale" in program else None)}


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


__all__ = ["Rounding", "accepted", "differences", "rounding_attributes", "rounding_of"]
