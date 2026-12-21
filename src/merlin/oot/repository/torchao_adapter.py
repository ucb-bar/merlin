"""Build a TorchAO quantizer from an OOT's pinned numerical spec.

Adapted from Merlin refactor/incremental-migration at 6c076ccb928c.
"""

from merlin.compiler.interface.tiles import reference_recipe
from merlin.contracts import load_design
from merlin.contracts.isa.policy import forbidden, instruction_uses, refuse
from merlin.contracts.numerics.recipes import floating_recipe, recipe
from merlin.oot.repository import hooks
from merlin.oot.repository.quantization import schemes_for


def _floating_profile(design, mapping, policy):
    if not design.tile_storage(mapping)["fits"]:
        raise ValueError(f"{mapping} exceeds the declared tile storage")
    tile = reference_recipe(design, mapping)
    if policy.get("model", {}).get("engine") == "anchored_integer_dot":
        from atlas_mlir_native.mxu1_capture import recipe as calibration_recipe

        source = calibration_recipe(design)
        if any(source[key] != tile[key] for key in ("mapping", "design_sha256", "contract_sha256")):
            raise ValueError("calibration provider does not implement the selected tile")
        return {"recipe": source, "tile_recipe": tile, "policy": policy}

    cast = floating_recipe(design, mapping)
    if cast is None:
        raise ValueError(f"{mapping} has no executable floating operand encoder")
    cast.update(mapping=mapping, design_sha256=design.sha256)
    return {"recipe": tile, "cast": cast}


def _select(repository, digest, mapping, options):
    design = load_design(repository / "frontend/spec")
    if design.sha256 != digest:
        raise ValueError("TorchAO spec differs from the prepared design")
    if mapping not in design.software["mappings"]:
        raise ValueError(f"unknown design mapping {mapping!r}")
    refuse(forbidden(design), instruction_uses(design, mapping), what=f"TorchAO mapping {mapping}")
    policy = design.reduction_policy(mapping)
    if policy.get("model", {}).get("engine") == "integer_reference":
        profile = recipe(design, mapping, **options)
    else:
        if options:
            raise ValueError("floating tile parameters come from the numerical spec")
        profile = _floating_profile(design, mapping, policy)
    # Calibration stays explicit in the host graph. Admitting its typed device
    # boundary does not authorize a backend to consume the full source recipe.
    schemes = schemes_for(repository, design)
    problems = hooks.admit_recipe(schemes, profile.get("tile_recipe", profile))
    if "cast" in profile:
        problems.extend(hooks.admit_recipe(schemes, profile["cast"]))
    if problems:
        raise hooks.HookRefusal(problems)
    return design, profile


def quantization_profile(repository, mapping, *, design_sha256, **options):
    """Return the source policy and its separate device recipe when calibrated."""
    return _select(repository, design_sha256, mapping, options)[1]


def build_quantizer(repository, mapping, *, design_sha256, model=None, calibration_inputs=None, **options):
    """Construct the selected model2MLIR quantizer in the frontend process."""
    design, profile = _select(repository, design_sha256, mapping, options)
    if design.reduction_policy(mapping).get("model", {}).get("engine") == "anchored_integer_dot":
        if calibration_inputs is None or len(calibration_inputs) != 2:
            raise ValueError("the anchored quantizer requires a logical calibration operand pair")
        from atlas_mlir_native.mxu1_capture import CalibratedMatmul

        return CalibratedMatmul(design, *calibration_inputs).quantizer()

    if calibration_inputs is not None:
        raise ValueError(f"{mapping} does not accept a calibration operand pair")
    if profile.get("schema") == "quant_recipe":
        if model is None:
            raise ValueError("the INT8 quantizer needs the PyTorch model")
        from m2m.quantize import load_recipe
        from m2m.quantize.placement import plan_layers
        from m2m.quantize.pt2e import build_quantizer as build_pt2e

        selected = load_recipe(profile)
        return build_pt2e(selected, plan_layers(selected.body, model))

    from merlin.compiler.quantization.torchao import FloatingTileQuantization

    return FloatingTileQuantization(design, mapping).quantizer()
