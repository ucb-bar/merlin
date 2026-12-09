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


def quantization_profile(spec, mapping, *, design_sha256, **options):
    """Resolve the settings and physical operand contract used by the adapter."""
    design = _design(spec, design_sha256)
    if _integer(design):
        return recipe(design, mapping, **options)
    adapter = _floating(design, mapping, options)
    return {"recipe": adapter.recipe, "cast": adapter.profile, "operand_scale": adapter.scale,
            "packed_format": adapter.signature.packed_format, "lane_precision": adapter.signature.lane_precision}


def build_quantizer(spec, mapping, *, design_sha256, model=None, **options):
    """Return the quantizer used by model2MLIR for the selected mapping."""
    design = _design(spec, design_sha256)
    if _integer(design):
        if model is None:
            raise ValueError("the INT8 quantizer needs the PyTorch model")
        from m2m.quantize import load_recipe
        from m2m.quantize.placement import plan_layers
        from m2m.quantize.pt2e import build_quantizer as build_pt2e

        selected = load_recipe(recipe(design, mapping, **options))
        return build_pt2e(selected, plan_layers(selected.body, model))

    return _floating(design, mapping, options).quantizer()
