"""Frontend quantization recipes derived from the selected arithmetic and physical readout."""

import hashlib

from ..model import canonical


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
    from .formats import mapping_formats, select_grid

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
    result["recipe_sha256"] = hashlib.sha256(canonical({k: v for k, v in result.items() if k != "why"})).hexdigest()
    return result


def validate_scaled_recipes(options, policy):
    """Source scale choices must preserve the contract's single scale over K."""
    model, scale = policy.get("model"), policy.get("scale")
    if (not isinstance(options, dict) or set(options) != {"default", "recipes", "weight_optimizers"}
            or not isinstance(options["recipes"], dict) or not isinstance(options["default"], str)
            or options["default"] not in options["recipes"]
            or not isinstance(model, dict) or model.get("engine") != "anchored_integer_dot"
            or not isinstance(scale, dict) or scale.get("constant_over") != "reduction"):
        raise ValueError("expected scaled recipes with a default and a constant reduction scale")
    interval = scale.get("exponent")
    if (not isinstance(interval, list) or len(interval) != 2
            or any(type(v) is not int for v in interval) or interval[0] > interval[1]):
        raise ValueError("scaled recipes require an ordered exponent interval")
    optimizers = options["weight_optimizers"]
    if (not isinstance(optimizers, list) or "none" not in optimizers
            or any(key not in ("none", "awq", "gptq", "awq_gptq") for key in optimizers)):
        raise ValueError("unsupported weight optimizers")
    low, high = interval
    rules = ("reference", "never_clip")
    for name, spec in options["recipes"].items():
        if (not isinstance(name, str) or not name or not isinstance(spec, dict)
                or set(spec) - {"softmax"} != {"activation", "activation_rule", "weight", "weight_rule", "qkv", "probability"}
                or spec["activation"] not in ("static", "block") or spec["weight"] not in ("tensor", "panel")
                or any(spec[k] not in rules for k in ("activation_rule", "weight_rule", "qkv"))):
            raise ValueError(f"invalid scaled recipe {name!r}")
        probability = spec["probability"]
        if probability not in rules and not (type(probability) is int and low <= probability <= high):
            raise ValueError(f"invalid probability scale for {name!r}")
        if "softmax" in spec and spec["softmax"] != "bf16_tree32_q12":
            raise ValueError(f"unsupported softmax contract for {name!r}")


def scaled_recipe(design, mapping, *, recipe=None, weight_optimizer="none"):
    """Resolve the source recipe independently of raw virtual tile admission."""
    binding = design.software["mappings"][mapping]
    options = design.numerics.get("quantization", {}).get(binding["reduction"])
    if not options:
        raise ValueError(f"{mapping} has no source scale recipes in its numerical spec")
    name = options["default"] if recipe is None else recipe
    if not isinstance(name, str) or name not in options["recipes"] or weight_optimizer not in options["weight_optimizers"]:
        raise ValueError(f"{mapping} does not declare recipe {name!r} with optimizer {weight_optimizer!r}")
    m, n, _ = binding["tile"]
    source = options["recipes"][name]
    return {**source, "recipe": name, "weight_optimizer": weight_optimizer, "tile_mnk": binding["tile"],
            "activation_rows": m if source["activation"] == "block" else None,
            "weight_rows": n if source["weight"] == "panel" else None}


def floating_recipe(design, mapping):
    """A guarded raw FP8 quantizer for a finite, ordered BF16 contraction."""
    from ..dialects.virtual import virtual_tile_signatures

    signature = virtual_tile_signatures(design).get(mapping)
    if (signature is None or signature.seeded or signature.element != "f8E4M3FN" or signature.result != "bf16"
            or design.software["mappings"][mapping]["operation"] != "matmul"
            or not design.tile_storage(mapping)["fits"]):
        return None
    policy = design.reduction_policy(mapping)
    low, high = policy["internal_arithmetic"]["operand_domain"]["exponent_range"]
    # E4M3 carries a sign, a biased four-bit exponent and three fraction bits.
    bias, mantissa_bits = 7, 3
    smallest = 2.0 ** (low - bias)
    step = smallest / (1 << mantissa_bits)
    maximum = (2.0 - 2.0**-mantissa_bits) * 2.0 ** (high - bias)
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


def ordered_matrix_recipe(design, mapping):
    """Resolve the declared application readout of a finite, ordered BF16 matrix product."""
    recipe = floating_recipe(design, mapping)
    if not recipe or not recipe["transpose_weights"]:
        return None
    result = design.software["mappings"][mapping]["result"]
    if result.get("application") == result["readout"] and not result.get("conversion"):
        return dict(recipe, application_dtype="bf16")
    conversion = design.reduction_policy(mapping).get("conversion_contract", {})
    if (result.get("application") == {"dtype": "fp32.raw", "bits": 32}
            and result.get("conversion") == "lib.numerics.e4m3.widen_bf16"
            and conversion.get("bf16_readout") == {"result": "fp32.raw", "rule": "preserve BF16 bits in FP32 bits 31:16"}):
        return dict(recipe, application_dtype="f32")
    return None


COLUMN_OPERATIONS = {"bias": "add", "subtract": "sub", "scale": "mul"}


def column_stage(stages):
    """Return the binary column operation, if present, in an ordered epilogue."""
    return next((stage for stage in stages if stage in COLUMN_OPERATIONS), None)


def bf16_vector_recipes(design, mapping=None):
    """Index supported BF16 exits by their ordered stages, with admissible dispatch cuts."""
    from ..isa.policy import forbidden

    bindings = design.software.get("vector_bindings", ())
    if not bindings:
        return {}
    banned = forbidden(design)
    modes = {op["id"]: op for op in design.isa["instructions"] if op["id"] not in banned}

    def ports(instruction, access):
        return [r for r in modes.get(instruction, {}).get("register_operands", ()) if r["access"] == access]

    def connects(instruction, access, file, span):
        return any(r["register_file"] == file and r["span"] == span for r in ports(instruction, access))

    recipes = {}
    for lane in bindings:
        if lane["dtype"] != "bf16.raw":
            continue
        if lane["operation"] == "relu" and lane.get("clear_if_set") == 0x8000:
            stage, arity = "relu", 1
        elif lane.get("compute") == "fp32" and lane.get("rounding") == "rne":
            stage = next((s for s, op in COLUMN_OPERATIONS.items() if op == lane["operation"]), None)
            readout = "bf16_rne" if stage == "scale" else "high16"
            if stage is None or lane.get("readout") != readout:
                continue
            arity = 2
        else:
            continue
        op = lane["instruction"]
        reads, writes = ports(op, "read"), ports(op, "write")
        if len(reads) != arity or len(writes) != 1 or len({r["field"] for r in reads}) != arity:
            continue
        file, span = writes[0]["register_file"], writes[0]["span"]
        fields = {field["name"]: field for field in modes[op]["operands"]}
        if any(r["register_file"] != file or r["span"] != span or r["field"] not in fields
               or fields[r["field"]].get("step", 1) != span or fields[r["field"]]["width"] != r["width"]
               for r in reads + writes):
            continue
        load = connects(lane["load"], "write", file, 1)
        if not connects(lane["store"], "read", file, 1):
            continue
        # The second input is a full tiled operand. Both source groups must be addressable.
        if arity == 2:
            columns, count = lane.get("columns_per_register"), lane.get("register_count")
            if (not load or type(columns) is not int or columns * span != lane["tile"][1]
                    or type(count) is not int or count < arity * span
                    or any(1 << r["width"] < arity * span for r in reads)):
                continue
        choices = []
        if mapping is not None:
            spec = design.software["mappings"][mapping]
            if spec["tile"][:2] != lane["tile"] or spec["result"]["readout"]["dtype"] != lane["dtype"]:
                continue
            readout = next((s["instruction"] for s in spec["stages"] if s["role"] == "readout"), None)
            if not connects(readout, "write", file, span):
                continue
            choices.append("fused")
        if load:
            choices.append("separate")
        if choices:
            recipes[stage] = {**lane, "dispatches": choices}

    if mapping is not None and "bias" in recipes and "relu" in recipes:
        bias, relu = recipes["bias"], recipes["relu"]
        if bias["load"] == relu["load"] and bias["store"] == relu["store"]:
            recipes["bias_relu"] = {
                **bias, "activation": relu["instruction"],
                "dispatches": ["fused", "materialize_product", "materialize_bias", "separate"],
            }
    return recipes
