"""How a placed operation rounds to an integer, and how the program that it comes from does.

Both are the same, unless a design rounds in its own way and says in nums.py how far off that may be: the ``conversions`` of the integer
format then name a ``tolerance``. The placed function computes what the hardware does, so that a compiler can be right to the last
bit. Its attribute ``program = {ties = "even", scale = 0.3 : f32}`` keeps what the program says, for a check of everything else.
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


__all__ = ["Rounding", "accepted", "rounding_attributes", "rounding_of"]
