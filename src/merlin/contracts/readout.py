"""Typed accumulator exits and the fields selecting their physical realization."""

import hashlib
import math
import struct

from .model import canonical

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


ACTIVATION_OBSERVERS = ("histogram", "minmax")


def recipe(
    design,
    mapping,
    *,
    calibration_count=None,
    observer="histogram",
    workload=None,
    quant_format=None,
):
    """Derive the static stored-weight contraction profile accepted by PT2E."""
    options = {}
    if workload is not None:
        application = next(
            (w for w in design.application["workloads"] if w["id"] == workload), None
        )
        if application is None:
            raise ValueError("unknown application workload")
        options = application.get("quantization", {})
        if calibration_count is None:
            calibration_count = options.get("calibration_count")
    if (
        type(calibration_count) != int
        or calibration_count < 1
        or observer not in ACTIVATION_OBSERVERS
    ):
        raise ValueError("supply a positive calibration count and a supported observer")
    from .quant_formats import mapping_formats, select_grid

    grid, name = select_grid(mapping_formats(design, mapping), quant_format)
    exits = design.software["readout_bindings"][mapping]
    binding = exits[name]
    activation_min, activation_max = grid["activation_range"]
    weight_min, weight_max = grid["weight_range"]
    tensor = dict(mode="static", dtype="int8", symmetric=True, block=None)
    preload = any(b.get("bias_preload") for b in exits.values())
    result = dict(
        schema="quant_recipe",
        status="derived",
        target=design.name,
        unit=mapping,
        activation=dict(
            tensor,
            granularity="tensor",
            observer=observer,
            quant_min=activation_min,
            quant_max=activation_max,
        ),
        weight=dict(
            tensor,
            granularity="channel",
            channels_per_scale=binding["scale_columns"],
            observer="minmax",
            quant_min=weight_min,
            quant_max=weight_max,
        ),
        families=["contraction"],
        accumulator_dtype="int32",
        bias_domain="accumulator" if preload else "float",
        framework_capture_policy={"calibration_count": calibration_count},
        why={
            "scale_group": binding["scale"],
            "design_sha256": design.sha256,
            "bias_domain": "Declared accumulator preload" if preload else "Host bias",
        },
    )
    # The PT2E integer epilogue commutes accumulator ReLU through a positive
    # calibrated scale; RNE and signed saturation are monotone and preserve zero.
    if preload and "relu_after_narrow" in binding:
        result["epilogue"] = {
            "schema": "integer_epilogue",
            "order": ["activation", "convert", "scale", "requant"],
            "activation": {"function": "relu", "domain": "accumulator"},
            "convert": {"to": "fp32", "rounding": "half_even"},
            "scale": {
                "dtype": "fp32",
                "granularity": "per_command",
                "rounding": "half_even",
                "columns_per_scale": binding["scale_columns"],
            },
            "bias": {
                "mode": "accumulator_preload",
                "dtype": "int32",
                "rounding": "half_even",
                "range": [-(2**31), 2**31 - 1],
                "scale": "s_x * s_w",
            },
            "requant": {"to": "int8", "clamp": [-128, 127], "rounding": "half_even"},
            "exits": {"accumulator": True, "requant": True},
        }
    if not grid["full_port_width"]:
        result["why"]["logical_operand_grid"] = grid["format"]
        if grid["activation_bits"] < grid["operand_port_bits"] and "epilogue" in result:
            # The bound store saturates to the physical byte range. A narrower
            # activation quantizer needs its own clamp after the accumulator exit.
            result["epilogue"]["exits"]["requant"] = False
    if attention := options.get("runtime_products"):
        if grid["activation_bits"] != grid["operand_port_bits"]:
            raise ValueError(
                "the model2MLIR static-head runtime-product policy requires full-width activations"
            )
        result["families"].append("activation_contraction")
        result["dynamic"] = {
            "schema": "dynamic_contractions",
            "families": ["activation_contraction"],
            "scales": "static_heads",
            "planes": attention["planes"],
            "smooth": None,
            "site_agreement": {
                "schema": "dynamic_site_agreement",
                "cosine_min": attention["site_cosine_min"],
                "rel_rmse_max": attention["site_rel_rmse_max"],
            },
        }
    result["recipe_sha256"] = hashlib.sha256(
        canonical({k: v for k, v in result.items() if k != "why"})
    ).hexdigest()
    return result


def equivalent_round_clamp_orders(lower, upper):
    """Close the declared RNE and saturation sequence under adjacent exact swaps.

    A lower and upper bound commute for an ordered interval. A monotone round
    commutes with a min/max at a fixed point of that round.
    """
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError("expected a finite ordered interval")
    bounds = {"lower": lower, "upper": upper}
    pending = [("round_even", "lower", "upper")]
    seen = set(pending)
    for order in pending:
        for i in range(len(order) - 1):
            a, b = order[i:i+2]
            if "round_even" in (a, b):
                endpoint = bounds[b if a == "round_even" else a]
                if round(endpoint) != endpoint:
                    continue
            other = (*order[:i], b, a, *order[i+2:])
            if other not in seen:
                seen.add(other)
                pending.append(other)
    return pending
