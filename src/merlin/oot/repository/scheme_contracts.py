"""Model2MLIR recipe admission for OOTs initialized from an authored design."""

from merlin.common.digest import canonical_sha256, is_sha256
from merlin.contracts.numerics.formats import mapping_formats
from merlin.contracts.numerics.recipes import ACTIVATION_OBSERVERS, recipe

SCHEMA = "merlin.oot.derived_quantization.v1"


def contract_digest(body):
    """Pin all numerical fields, including paired bounds, operand layout and epilogue order."""
    if not isinstance(body, dict):
        return None
    if body.get("schema") == "quant_recipe":
        calibration = body.get("framework_capture_policy")
        if not isinstance(calibration, dict) or set(calibration) != {"calibration_count"}:
            return None
        count = calibration["calibration_count"]
        if type(count) != int or count < 1:
            return None
        # Sample count controls observation. The device consumes the resulting static scales.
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
                for observer in ACTIVATION_OBSERVERS:
                    body = recipe(design, mapping, quant_format=grid["format"], calibration_count=1,
                                  workload=workload, observer=observer)
                    label = f"{mapping} / {grid['format']} / {observer}"
                    if workload is not None:
                        label += f" / {workload}"
                    contracts[contract_digest(body)] = label
    return {"schema": SCHEMA, "design_sha256": design.sha256, "contracts": contracts}


def validate(schemes):
    if set(schemes) != {"schema", "design_sha256", "contracts"} or not is_sha256(schemes["design_sha256"]):
        return ["expected schema, design_sha256 and contracts for design-derived admission"]
    contracts = schemes["contracts"]
    if not isinstance(contracts, dict) or any(not is_sha256(k) or not isinstance(v, str) or not v
                                             for k, v in contracts.items()):
        return ["contracts must map numerical recipe digests to descriptions"]
    return []
