"""Frontend quantization recipes derived from the selected arithmetic and physical readout."""

import hashlib

from ..model import canonical
from .quantizer import ACTIVATION_OBSERVERS as ACTIVATION_OBSERVERS


def recipe(
    design,
    mapping,
    *,
    calibration_count=None,
    observer=None,
    workload=None,
    quant_format=None,
    weight_scale_columns=None,
    integer_interlayer=False,
    rectified_zero=-128,
):
    """Derive the static stored-weight contraction profile accepted by PT2E.

    ``integer_interlayer`` also keeps residual sums, rectifiers and max pools on the integer grids,
    so every contraction can leave through the narrowing readout. It asks model2MLIR for GPTQ weight
    codes and corrected biases, which recover the accuracy of one scale per readout group. A rectified
    value is stored from ``rectified_zero``: the lowest code uses them all, and 0 is for a network whose
    padded windows read a stored sum, since their border is zero.
    """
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
    ):
        raise ValueError("supply a positive calibration count and a supported observer")
    from .formats import mapping_formats, select_grid

    report = mapping_formats(design, mapping)
    grid, name = select_grid(report, quant_format)
    adapter = report["static_int8_adapter"]
    observers = adapter["activation_observers"]
    groups = adapter["weight_scale_columns"]
    if observer is None:
        observer = observers[0]
    if observer not in observers:
        raise ValueError(f"supply a supported observer from {observers}")
    if weight_scale_columns is None:
        weight_scale_columns = groups[0]
    if type(weight_scale_columns) is not int or weight_scale_columns not in groups:
        raise ValueError(f"weight scales must use a declared group width from {groups}")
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
            channels_per_scale=weight_scale_columns,
            observer=adapter["weight_observer"],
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
    if integer_interlayer:
        if not result.get("epilogue", {}).get("exits", {}).get("requant") or (activation_min, activation_max) != (-128, 127):
            raise ValueError("integer interlayer values need a narrowing readout with a rectifier and full int8 activations")
        result["families"] += ["operand_sum", "window_mean"]
        if rectified_zero not in (activation_min, 0):
            raise ValueError("a rectified value is stored from the lowest code or from zero")
        result["interlayer"] = {"schema": "integer_interlayer", "rectified_zero": rectified_zero}
        result["weight"]["rounding"] = "gptq"
        result["recovery"] = {"bias_correction": True}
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
    result["recipe_sha256"] = hashlib.sha256(canonical({k: v for k, v in result.items() if k != "why"})).hexdigest()
    return result


# The finite-operand proofs cover these E4M3FN exponent domains.
PROVED_EXPONENT_RANGES = ([1, 14], [1, 15])


def e4m3fn_maximum(high):
    """Largest finite E4M3FN magnitude up to exponent field ``high``; FN spends the top code on NaN."""
    return (1 + (6 if high == 15 else 7) / 8) * 2.0 ** (high - 7)


def floating_recipe(design, mapping):
    """A guarded raw FP8 quantizer for a finite, ordered BF16 contraction."""
    from ..dialects.virtual import virtual_tile_signatures

    signature = virtual_tile_signatures(design).get(mapping)
    if (signature is None or design.reduction_policy(mapping).get("model") != {"engine": "finite_binary_reference"}
            or signature.element != "f8E4M3FN" or signature.result != "bf16"
            or design.software["mappings"][mapping]["operation"] != "matmul"
            or not design.tile_storage(mapping)["fits"]):
        return None
    policy = design.reduction_policy(mapping)
    low, high = policy["internal_arithmetic"]["operand_domain"]["exponent_range"]
    # E4M3 carries a sign, a biased four-bit exponent and three fraction bits.
    bias, mantissa_bits = 7, 3
    smallest = 2.0 ** (low - bias)
    step = smallest / (1 << mantissa_bits)
    maximum = e4m3fn_maximum(high)
    return {
        "operand_dtype": signature.element, "accumulator_dtype": signature.result,
        "readout_dtype": signature.result, "rounding": policy["rounding"],
        "reduction_order": policy["reduction_order"], "reduction_cadence": policy["reduction_cadence"],
        "exponent_range": [low, high], "max_magnitude": maximum, "min_normal": smallest,
        "flush_below": smallest - step / 2, "preserve_signed_zero": True,
        "source_dtype": "f32", "source_domain": "finite", "scale": 1.0,
        "tile_mnk": list(signature.mnk), "transpose_weights": signature.transposed,
        "adapter": "torchao.float8.float8_utils.to_fp8_saturated",
        "scale_policy": "identity (raw device operands); workload calibration is separate",
    }
