"""Build a TorchAO quantizer from an OOT repository's pinned numerical spec."""

from pathlib import Path

from merlin.contracts import load_design
from merlin.contracts.numerics.recipes import recipe


def _design(spec, design_sha256):
    design = load_design(Path(spec))
    if design.sha256 != design_sha256:
        raise ValueError("TorchAO spec differs from the prepared design")
    return design


def integer_operands(design):
    return design.numerics["formats"].get("operand", {}).get("kind") == "signed_integer"


def _floating(design, mapping, options):
    from merlin.compiler.quantization.torchao import FloatingTileQuantization

    if options:
        raise ValueError("floating tile parameters come from the numerical spec")
    return FloatingTileQuantization(design, mapping)


def _block_scaled(design, options):
    if "projection_formats" not in design.numerics["policy"]:
        raise ValueError("the design does not declare block-scaled operands")
    from merlin.compiler.quantization.block import BlockScaledMatmul

    return BlockScaledMatmul(design, **options)


def _variant(options):
    if set(options) - {"recipe"}:
        raise ValueError("anchored numerical parameters come from the spec and calibration operands")
    return options.get("recipe", "tensor")


def quantization_profile(spec, mapping, *, design_sha256, **options):
    """Resolve the settings and physical operand contract used by the adapter."""
    design = _design(spec, design_sha256)
    if mapping not in design.software["mappings"]:
        raise ValueError(f"unknown design mapping {mapping!r}")
    if integer_operands(design):
        return recipe(design, mapping, **options)
    if "activation" in options or "weight" in options:
        adapter = _block_scaled(design, options)
        return {"scope": "logical_host_arithmetic", "activation": adapter.activation.element,
                "weight": adapter.weight.element, "scale": "f8E8M0FNU", "block_size": adapter.activation.block_size}
    if design.reduction_policy(mapping).get("model", {}).get("engine") == "anchored_integer_dot":
        from merlin.compiler.quantization import anchored as calibrated

        return {"recipe": calibrated.recipe(design, mapping), "policy": design.reduction_policy(mapping),
                "scaling": calibrated.scaling(design, mapping, recipe=_variant(options))}
    adapter = _floating(design, mapping, options)
    return {"recipe": adapter.recipe, "cast": adapter.profile, "operand_scale": adapter.scale,
            "packed_format": adapter.signature.packed_format, "lane_precision": adapter.signature.lane_precision}


def build_quantizer(spec, mapping, *, design_sha256, model=None, calibration_inputs=None, **options):
    """Return the quantizer used by model2MLIR for the selected mapping."""
    design = _design(spec, design_sha256)
    if mapping not in design.software["mappings"]:
        raise ValueError(f"unknown design mapping {mapping!r}")
    if integer_operands(design):
        if model is None:
            raise ValueError("the INT8 quantizer needs the PyTorch model")
        from m2m.quantize import load_recipe
        from m2m.quantize.placement import plan_layers
        from m2m.quantize.pt2e import build_quantizer as build_pt2e

        selected = load_recipe(recipe(design, mapping, **options))
        return build_pt2e(selected, plan_layers(selected.body, model))

    if "activation" in options or "weight" in options:
        return _block_scaled(design, options).quantizer()

    if model is not None:
        from merlin.compiler.quantization.torchao import module_quantizer

        if calibration_inputs is None:
            raise ValueError("module quantization requires the exported model's example inputs")
        return module_quantizer(design, mapping, model, calibration_inputs, variant=_variant(options))

    if design.reduction_policy(mapping).get("model", {}).get("engine") == "anchored_integer_dot":
        from merlin.compiler.quantization.anchored import CalibratedMatmul

        if calibration_inputs is None:
            raise ValueError("the anchored quantizer requires a logical calibration operand pair")
        return CalibratedMatmul(design, mapping, *calibration_inputs, variant=_variant(options)).quantizer()

    return _floating(design, mapping, options).quantizer()
