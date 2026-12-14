"""Build a TorchAO quantizer from an OOT repository's pinned numerical spec."""

from pathlib import Path

from merlin.contracts import load_design
from merlin.contracts.numerics.recipes import recipe


def _design(spec, design_sha256):
    design = load_design(Path(spec))
    if design.sha256 != design_sha256:
        raise ValueError("TorchAO spec differs from the prepared design")
    return design


def _integer(design):
    return design.numerics["formats"].get("operand", {}).get("kind") == "signed_integer"


def _floating(design, mapping, options):
    from merlin.compiler.quantization.torchao import FloatingTileQuantization

    if options:
        raise ValueError("floating tile parameters come from the numerical spec")
    return FloatingTileQuantization(design, mapping)


def _block_scaled(design, options):
    if "projection_formats" not in design.numerics["policy"]:
        raise ValueError("the design does not declare block-scaled operands")
    from mx_gemmini_support.torchao_block import BlockScaledMatmul

    return BlockScaledMatmul(design, **options)


def quantization_profile(spec, mapping, *, design_sha256, **options):
    """Resolve the settings and physical operand contract used by the adapter."""
    design = _design(spec, design_sha256)
    if mapping not in design.software["mappings"]:
        raise ValueError(f"unknown design mapping {mapping!r}")
    if _integer(design):
        return recipe(design, mapping, **options)
    if "activation" in options or "weight" in options:
        adapter = _block_scaled(design, options)
        return {"scope": "logical_host_arithmetic", "activation": adapter.activation.element,
                "weight": adapter.weight.element, "scale": "f8E8M0FNU", "block_size": adapter.activation.block_size}
    if design.reduction_policy(mapping).get("model", {}).get("engine") == "anchored_integer_dot":
        from atlas_mlir_native.mxu1_capture import recipe as atlas_recipe

        if options:
            raise ValueError("anchored numerical parameters come from the spec and calibration operands")
        return {"recipe": atlas_recipe(design), "policy": design.reduction_policy(mapping)}
    adapter = _floating(design, mapping, options)
    return {"recipe": adapter.recipe, "cast": adapter.profile, "operand_scale": adapter.scale,
            "packed_format": adapter.signature.packed_format, "lane_precision": adapter.signature.lane_precision}


def build_quantizer(spec, mapping, *, design_sha256, model=None, calibration_inputs=None, **options):
    """Build a quantizer for capture or a TorchAO module configuration for frozen linears."""
    design = _design(spec, design_sha256)
    if mapping not in design.software["mappings"]:
        raise ValueError(f"unknown design mapping {mapping!r}")
    if _integer(design):
        if model is None:
            raise ValueError("the INT8 quantizer needs the PyTorch model")
        from m2m.quantize import load_recipe
        from m2m.quantize.placement import plan_layers
        from m2m.quantize.pt2e import build_quantizer as build_pt2e

        selected = load_recipe(recipe(design, mapping, **options))
        return build_pt2e(selected, plan_layers(selected.body, model))

    if "activation" in options or "weight" in options:
        return _block_scaled(design, options).quantizer()

    if design.reduction_policy(mapping).get("model", {}).get("engine") == "anchored_integer_dot":
        from atlas_mlir_native.mxu1_capture import CalibratedMatmul

        if calibration_inputs is None or options:
            raise ValueError("expected calibration samples for a model or a logical operand pair for a tile")
        if model is not None:
            return CalibratedMatmul.linear_config(design, mapping, model, calibration_inputs)
        return CalibratedMatmul(design, *calibration_inputs).quantizer()

    return _floating(design, mapping, options).quantizer()
