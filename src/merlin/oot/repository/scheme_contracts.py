"""Model2MLIR recipe admission for OOTs initialized from an authored design."""

import math

from merlin.common.digest import canonical_sha256, is_sha256
from merlin.contracts.numerics.formats import mapping_formats
from merlin.contracts.numerics.recipes import recipe

SCHEMA = "merlin.oot.derived_quantization.v1"
MULTI_DESIGN = "merlin.oot.derived_quantization.v2"
SCHEMAS = (SCHEMA, MULTI_DESIGN)


def contract_digest(body):
    """Pin all numerical fields, including paired bounds, operand layout and epilogue order."""
    if not isinstance(body, dict):
        return None
    if body.get("schema") == "quant_recipe":
        calibration = body.get("framework_capture_policy")
        if not isinstance(calibration, dict) or set(calibration) - {"calibration_count", "observer_epsilon"}:
            return None
        count = calibration.get("calibration_count")
        if type(count) != int or count < 1:
            return None
        epsilon = calibration.get("observer_epsilon", 0)
        if type(epsilon) not in (int, float) or not 0 <= epsilon < math.inf:
            return None
        # These settings control observation. The compiler consumes the resulting explicit scales.
        body = {k: v for k, v in body.items() if k not in ("framework_capture_policy", "why", "recipe_sha256")}
    try:
        return canonical_sha256(body)
    except (TypeError, ValueError):
        return None


def design_schemes(design):
    from merlin.compiler.interface.tiles import reference_recipe
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    contracts = {}
    for mapping in virtual_tile_signatures(design):
        body = reference_recipe(design, mapping)
        contracts[contract_digest(body)] = f"{mapping} / raw virtual tile"
    runtime_workloads = [w["id"] for w in design.application["workloads"]
                         if w.get("quantization", {}).get("runtime_products")]
    for mapping in design.software["mappings"]:
        found = mapping_formats(design, mapping)
        if profile := found.get("floating_recipe"):
            raw = {**profile, "mapping": mapping, "design_sha256": design.sha256}
            contracts[contract_digest(raw)] = f"{mapping} / {profile['operand_dtype']} / {profile['reduction_cadence']}"
        admitted = found["static_int8_adapter"]["formats"]
        for grid in found["integer_grids"]:
            if grid["format"] not in admitted:
                continue
            workloads = [None]
            if grid["activation_bits"] == grid["operand_port_bits"]:
                workloads.extend(runtime_workloads)
            for workload in workloads:
                for observer in found["static_int8_adapter"]["activation_observers"]:
                    body = recipe(design, mapping, quant_format=grid["format"], calibration_count=1,
                                  workload=workload, observer=observer)
                    label = f"{mapping} / {grid['format']} / {observer}"
                    if workload is not None:
                        label += f" / {workload}"
                    contracts[contract_digest(body)] = label
                    for width in found["static_int8_adapter"]["weight_scale_columns"][1:]:
                        alternate = recipe(design, mapping, quant_format=grid["format"], calibration_count=1,
                                           workload=workload, observer=observer, weight_scale_columns=width)
                        contracts[contract_digest(alternate)] = f"{label} / {width} columns per scale"
                    if workload is None and grid["full_port_width"]:
                        if (body.get("epilogue", {}).get("exits", {}).get("requant")
                                and (body["activation"]["quant_min"], body["activation"]["quant_max"]) == (-128, 127)):
                            for zero, stored in ((-128, ""), (0, ", rectified values from zero")):
                                interlayer = recipe(design, mapping, quant_format=grid["format"], calibration_count=1,
                                                    observer=observer, integer_interlayer=True, rectified_zero=zero)
                                contracts[contract_digest(interlayer)] = f"{label} / integer interlayer{stored}"
                        if 1 not in found["static_int8_adapter"]["weight_scale_columns"]:
                            continue
                        # Model2MLIR's generic static capture leaves the epilogue explicit in standard IR.
                        portable = {k: body[k] for k in ("schema", "status", "activation", "weight", "families",
                                                         "accumulator_dtype", "bias_domain",
                                                         "framework_capture_policy")}
                        portable["weight"] = {k: v for k, v in body["weight"].items() if k != "channels_per_scale"}
                        contracts[contract_digest(portable)] = f"{label} / explicit host epilogue"
    return {"schema": SCHEMA, "design_sha256": design.sha256, "contracts": contracts}


def validate(schemes):
    if schemes.get("schema") == MULTI_DESIGN:
        designs = schemes.get("designs")
        if set(schemes) != {"schema", "designs"} or not isinstance(designs, dict) or not designs:
            return ["expected schema and a nonempty design digest to contracts map"]
    else:
        if set(schemes) != {"schema", "design_sha256", "contracts"} or not is_sha256(schemes["design_sha256"]):
            return ["expected schema, design_sha256 and contracts for design-derived admission"]
        designs = design_contracts(schemes)
    for design, contracts in designs.items():
        if not is_sha256(design) or not isinstance(contracts, dict) or any(
            not is_sha256(key) or not isinstance(label, str) or not label for key, label in contracts.items()
        ):
            return ["design contracts must map numerical recipe digests to descriptions"]
    return []


def design_contracts(schemes):
    """Return the revision-scoped contract table for either design-derived schema."""
    if schemes["schema"] == MULTI_DESIGN:
        return schemes["designs"]
    return {schemes["design_sha256"]: schemes["contracts"]}
