"""Typed accumulator exits and the fields selecting their physical realization."""

import math
import struct
from dataclasses import dataclass

from .arithmetic import wrap
from .recipes import ACTIVATION_OBSERVERS, recipe  # Published import path.

SCALED = ["convert_f32_rne", "multiply_f32_rne", "round_even", "saturate"]
WRAPPED = ["wrap"]
RECTIFIED = ["rectify"]
UNSCALED = ([], WRAPPED, RECTIFIED)

INTEGER_SHIFTS = (["right_shift_rne", "saturate"], ["right_shift_half_up", "saturate"])


def scale_bits(scale):
    """Encode an exact binary32 coefficient that keeps every signed i32 input finite."""
    if not math.isfinite(scale) or abs(scale) * 2**31 > float.fromhex("0x1.fffffep127"):
        raise ValueError("scale can overflow the finite binary32 readout domain")
    packed = struct.pack(">f", scale)
    if struct.unpack(">f", packed)[0] != scale:
        raise ValueError("scale must be an exact binary32 literal")
    return int.from_bytes(packed, "big")


def scale_value(bits):
    """Decode one finite, domain-safe scale word."""
    if type(bits) is not int or not 0 <= bits < 2**32:
        raise ValueError("scale bits must be a binary32 word")
    scale = struct.unpack(">f", bits.to_bytes(4, "big"))[0]
    scale_bits(scale)
    return scale


@dataclass(frozen=True)
class GroupedScale:
    """One coefficient for each run of ``columns`` output columns. The last run may be shorter.

    A readout that takes one coefficient per store applies it by storing each run on its own.
    """

    columns: int
    values: tuple[float, ...]

    def at(self, column):
        return self.values[column // self.columns]

    def fits(self, readout_columns):
        """Whether every store of ``readout_columns`` columns needs a single coefficient."""
        return self.columns % readout_columns == 0


def column_scale(values):
    """The coefficient of a readout from its value in each column: one float when they all agree."""
    values = tuple(values)
    starts = [i for i in range(1, len(values)) if values[i] != values[i - 1]]
    if not starts:
        return values[0]
    columns = math.gcd(*starts)
    return GroupedScale(columns, values[::columns])


def scale_values(scale):
    """Every coefficient of a matched readout, whether uniform, grouped, or grouped in a JSON record."""
    if isinstance(scale, dict):
        return tuple(scale["values"])
    return scale.values if isinstance(scale, GroupedScale) else (scale,)


def scaled_i8_binding(design, mapping, *, relu):
    """Resolve one declared signed-i32 to signed-i8 binary32 accumulator exit."""
    formats = design.numerics["formats"]
    matches = []
    for name, binding in design.software.get("readout_bindings", {}).get(mapping, {}).items():
        path = design.numerics["readouts"][name]
        if (path["steps"] == SCALED
                and formats[path["input"]] == {"kind": "signed_integer", "bits": 32}
                and formats[path["output"]] == {"kind": "signed_integer", "bits": 8}):
            matches.append(binding)
    if len(matches) != 1 or relu and "relu_after_narrow" not in matches[0]:
        raise ValueError(f"{mapping}: expected a unique binary32 scaled readout for this activation")
    return matches[0]


def local_i8_readout(design, storage, *, relu):
    """Resolve the array exit used by a byte operation in a shared accumulator."""
    choices = [name for name, row in design.software["mappings"].items()
               if row.get("result_storage") == storage and row["operation"] == "matmul"]
    if len(choices) != 1:
        raise ValueError(f"{storage}: expected a unique accumulator readout")
    scaled_i8_binding(design, choices[0], relu=relu)
    return choices[0]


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
    paths = design.numerics.get("readouts", {})
    formats = design.numerics["formats"]
    for name, path in paths.items():
        if (
            path.get("input") not in formats
            or path.get("output") not in formats
            or path.get("steps") not in (*UNSCALED, SCALED, *INTEGER_SHIFTS)
            or (path["steps"] and any(formats[path[k]]["kind"] != "signed_integer"
                                      for k in ("input", "output")))
            or formats[path["input"]]["kind"] not in ("signed_integer", "floating")
            or path["steps"] in ([], RECTIFIED)
            and formats[path["input"]] != formats[path["output"]]
        ):
            raise ValueError(f"{name}: invalid typed readout")
    accumulators = {
        name: design.numerics["reductions"][row["reduction"]]["accumulator"]
        for name, row in design.software["mappings"].items()
    } | {name: row["result"] for name, row in design.software.get("region_mappings", {}).items()}
    for mapping, bindings in design.software.get("readout_bindings", {}).items():
        if mapping not in accumulators:
            raise ValueError("unknown readout mapping")
        for name, binding in bindings.items():
            if name not in paths or paths[name]["input"] != accumulators[mapping]:
                raise ValueError(f"{name}: missing arithmetic for physical readout")
            steps = paths[name]["steps"]
            required = {"control"} if steps in UNSCALED else {"control", "scale"}
            allowed = required | (
                {"scale_columns", "relu_after_narrow"}
                if steps not in UNSCALED
                else set() if steps else {"bias_preload"}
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


def rescale(value, scale, bits):
    """An integer times a binary32 factor, rounded to the nearest even integer and clipped to ``bits`` signed bits."""
    def f32(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    if not math.isfinite(scale):
        raise ValueError("requires a finite scale")
    product = f32(f32(value) * f32(scale))
    if not math.isfinite(product):
        raise ValueError("outside the finite readout domain")
    limit = 1 << (bits - 1)
    return max(-limit, min(limit - 1, round(product)))


def evaluate(design, name, value, *, scale=None, shift=None):
    path = design.numerics["readouts"][name]
    formats = design.numerics["formats"]
    source = formats[path["input"]]
    if source["kind"] == "floating":
        # An identity port carries the complete bit pattern, including the sign of zero.
        if (path["steps"] or source != formats[path["output"]] or scale is not None or shift is not None
                or type(value) is not int or not 0 <= value < 1 << source["bits"]):
            raise ValueError("expected an unchanged floating-point word")
        return value
    limit = 1 << (source["bits"] - 1)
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
    if path["steps"] in UNSCALED:
        if scale is not None:
            raise ValueError("this readout has no scale")
        if path["steps"] == RECTIFIED:
            return max(value, 0)
        return wrap(value, formats[path["output"]]["bits"], True)

    if scale is None:
        raise ValueError("requires a finite scale")
    return rescale(value, scale, formats[path["output"]]["bits"])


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
