"""Typed accumulator exits and the fields selecting their physical realization."""

import math
import struct

from .recipes import ACTIVATION_OBSERVERS, recipe  # Published import path.

SCALED = ["convert_f32_rne", "multiply_f32_rne", "round_even", "saturate"]


INTEGER_SHIFTS = (["right_shift_rne", "saturate"], ["right_shift_half_up", "saturate"])


def _tolerance(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("comparison tolerances must be finite and nonnegative")


def validate_readouts(design):
    regression = design.numerics.get("regression")
    if regression is not None:
        required = {
            "integer",
            "default_layer_atol",
            "default_layer_rtol",
            "default_quality_regression",
        }
        if (
            not isinstance(regression, dict)
            or regression.keys() - required - {"layers"}
            or regression.get("integer", "exact") != "exact"
        ):
            raise ValueError("invalid regression policy")
        for field in (required & regression.keys()) - {"integer"}:
            _tolerance(regression[field])
        for name, budget in regression.get("layers", {}).items():
            if not isinstance(name, str) or not name or set(budget) - {"atol", "rtol"}:
                raise ValueError("invalid layer comparison policy")
            for value in budget.values():
                _tolerance(value)
    for name, tolerance in design.numerics.get("tolerances", {}).items():
        if not isinstance(tolerance, dict) or set(tolerance) != {"relative", "absolute"}:
            raise ValueError(f"tolerance {name} needs a relative and an absolute part")
        for value in tolerance.values():
            _tolerance(value)
    paths = design.numerics.get("readouts", {})
    formats = design.numerics["formats"]
    for name, path in paths.items():
        if (
            path.get("input") not in formats
            or path.get("output") not in formats
            or path.get("steps") not in ([], SCALED, *INTEGER_SHIFTS)
            or any(
                formats[path[k]]["kind"] != "signed_integer"
                for k in ("input", "output")
            )
            or not path["steps"]
            and formats[path["input"]] != formats[path["output"]]
        ):
            raise ValueError(f"{name}: invalid typed readout")
    for mapping, bindings in design.software.get("readout_bindings", {}).items():
        if mapping not in design.software["mappings"]:
            raise ValueError("unknown readout mapping")
        reduction = design.numerics["reductions"][
            design.software["mappings"][mapping]["reduction"]
        ]
        for name, binding in bindings.items():
            if name not in paths or paths[name]["input"] != reduction["accumulator"]:
                raise ValueError(f"{name}: missing arithmetic for physical readout")
            required = {"control", "scale"} if paths[name]["steps"] else {"control"}
            allowed = required | (
                {"scale_columns", "relu_after_narrow"}
                if paths[name]["steps"]
                else {"bias_preload"}
            )
            if set(binding) - allowed:
                raise ValueError("unknown physical readout binding")
            for role in sorted(
                required | (binding.keys() & {"bias_preload", "relu_after_narrow"})
            ):
                ref = binding.get(role)
                if not isinstance(ref, list) or len(ref) != (
                    4 if role == "scale" else 5
                ):
                    raise ValueError(f"missing {role} field binding")
                instruction, payload, register, field = ref[:4]
                matches = [
                    f
                    for m in design.isa["instructions"]
                    if m["id"] == instruction
                    for p in m.get("payloads", [])
                    if p["name"] == payload and p.get("availability") != "disabled"
                    for r in p["registers"]
                    if r["register"] == register
                    for f in r["fields"]
                    if f["name"] == field
                ]
                if not matches:
                    raise ValueError(f"unavailable ISA field {ref}")
                f = matches[0]
                if role == "scale":
                    if (
                        f["width"] != 32
                        or type(binding.get("scale_columns")) != int
                        or binding["scale_columns"] < 1
                    ):
                        raise ValueError(
                            "expected a binary32 scale field with positive column grouping"
                        )
                elif (
                    type(ref[4]) != int
                    or not f.get("minimum", 0)
                    <= ref[4]
                    <= f.get("maximum", 2 ** f["width"] - 1)
                    or ref[4] % f["step"]
                ):
                    raise ValueError("invalid readout selector")


def evaluate(design, name, value, *, scale=None, shift=None):
    path = design.numerics["readouts"][name]
    formats = design.numerics["formats"]
    limit = 1 << (formats[path["input"]]["bits"] - 1)
    if type(value) != int or not -limit <= value < limit:
        raise ValueError("accumulator outside its format")
    if path["steps"] in INTEGER_SHIFTS:
        if (
            type(shift) != int
            or not 0 <= shift < formats[path["input"]]["bits"]
            or scale is not None
        ):
            raise ValueError(
                "integer readout requires a shift in the accumulator width"
            )
        divisor = 1 << shift
        quotient, remainder = divmod(value, divisor)
        tie = remainder * 2 == divisor
        increment = (
            remainder * 2 > divisor
            or tie
            and (path["steps"][0] == "right_shift_half_up" or quotient % 2)
        )
        limit = 1 << (formats[path["output"]]["bits"] - 1)
        return max(-limit, min(limit - 1, quotient + int(increment)))
    if shift is not None:
        raise ValueError("this readout has no integer shift")
    if not path["steps"]:
        if scale is not None:
            raise ValueError("raw readout has no scale")
        return value

    def f32(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    if scale is None or not math.isfinite(scale):
        raise ValueError("requires a finite scale")
    product = f32(f32(value) * f32(scale))
    if not math.isfinite(product):
        raise ValueError("outside the finite readout domain")
    limit = 1 << (formats[path["output"]]["bits"] - 1)
    return max(-limit, min(limit - 1, round(product)))


def equivalent_round_clamp_orders(lower, upper):
    """Close the declared RNE and saturation sequence under adjacent exact swaps.

    A lower and upper bound commute for an ordered interval. A monotone round
    commutes with a min/max at a fixed point of that round.
    """
    from merlin.compiler.discovery.readout_eqsat import reachable_orders

    terms = reachable_orders(lower, upper)
    # Keep the existing breadth-first witness numbering for replayable exports.
    start = ("round_even", "lower", "upper")
    pending = [start]
    remaining = set(terms) - {start}
    for order in pending:
        for i in range(len(order) - 1):
            adjacent = (*order[:i], order[i+1], order[i], *order[i+2:])
            if adjacent in remaining:
                remaining.remove(adjacent)
                pending.append(adjacent)
    return pending
