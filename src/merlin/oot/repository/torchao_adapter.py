"""Build a TorchAO quantizer from an OOT's pinned numerical spec.

Adapted from Merlin refactor/incremental-migration at 6c076ccb928c.
"""

from merlin.compiler.interface.tiles import reference_recipe
from merlin.contracts import load_design
from merlin.contracts.isa.policy import forbidden, instruction_uses, refuse
from merlin.contracts.numerics.recipes import floating_recipe, recipe, scaled_recipe
from merlin.oot.repository import hooks
from merlin.oot.repository.quantization import schemes_for


def _floating_profile(design, mapping, policy, options):
    if not design.tile_storage(mapping)["fits"]:
        raise ValueError(f"{mapping} exceeds the declared tile storage")
    tile = reference_recipe(design, mapping)
    if policy.get("model", {}).get("engine") == "anchored_integer_dot":
        if set(options) - {"recipe", "weight_optimizer"}:
            raise ValueError("choose a recipe and weight optimizer from the numerical spec")
        source = dict(tile, precision_authorization="scaled_operands",
                      quantization=scaled_recipe(design, mapping, **options))
        return {"recipe": source, "tile_recipe": tile, "policy": policy}

    if options:
        raise ValueError("floating tile parameters come from the numerical spec")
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
        profile = _floating_profile(design, mapping, policy, options)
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


def build_quantizer(repository, mapping, *, design_sha256, model=None, calibration_inputs=None,
                    calibration_samples=None, role=None, **options):
    """Construct the selected model2MLIR quantizer in the frontend process."""
    design, profile = _select(repository, design_sha256, mapping, options)
    if "tile_recipe" in profile:
        from merlin.compiler.quantization.scaled import scaled_quantizer

        return scaled_quantizer(design.name, profile, calibration_inputs, calibration_samples, role)

    if calibration_inputs is not None or calibration_samples is not None or role is not None:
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
