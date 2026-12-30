"""Infer signed quantizer grids over a declared MAC and report other declared numerical formats."""

from .arithmetic import signed_dot_equations
from .quantizer import SymmetricQuantization
from .readout import SCALED


def _grids(widths, tile_k):
    """Symmetric stored weights and signed activations with zero point zero, widened before MAC."""
    result = []
    port = widths["operand"]
    partial_max = (1 << (widths["partial_sum"] - 1)) - 1
    sum_max = (1 << (min(widths["accumulator"], widths["result"]) - 1)) - 1
    for w in range(port, 1, -1):
        weights = SymmetricQuantization.bounds(w, weight=True)
        for a in range(port, 1, -1):
            activations = SymmetricQuantization.bounds(a, weight=False)
            product_bound = -activations[0] * weights[1]
            if tile_k * product_bound > min(partial_max, sum_max):
                continue
            result.append(
                {
                    "format": f"W{w}A{a}",
                    "weight_bits": w,
                    "activation_bits": a,
                    "weight_range": weights.copy(),
                    "activation_range": activations,
                    "operand_port_bits": port,
                    "full_port_width": a == w == port,
                    "max_abs_tile_sum": tile_k * product_bound,
                    "max_reduction_k": sum_max // product_bound,
                }
            )
    return result


def mapping_formats(design, mapping):
    if mapping not in design.software["mappings"]:
        raise ValueError(f"unknown mapping {mapping}")
    row = design.software["mappings"][mapping]
    rule = design.numerics["reductions"][row["reduction"]]
    formats = design.numerics["formats"]
    roles = {
        key: formats[rule[key]]
        for key in ("operand", "partial_sum", "accumulator", "result")
    }
    paths = design.numerics.get("readouts", {})
    bindings = design.software.get("readout_bindings", {}).get(mapping, {})
    exits = {
        name: {
            "output": formats[path["output"]],
            "steps": path["steps"],
            "binding": bindings.get(name),
        }
        for name, path in paths.items()
        if path["input"] == rule["accumulator"]
    }
    report = {
        "reduction": row["reduction"],
        "roles": roles,
        "tile_k": row["tile"][2],
        "readouts": exits,
        "integer_grids": [],
    }
    # The decoder alternatives and scale storage describe the design configuration.
    # A reduction can separately bind a stricter executable arithmetic policy.
    policy = design.numerics["policy"]
    projections = policy.get("projection_formats", [])
    if projections and (launch := design.tile_storage(mapping).get("launch")):
        report["launch_storage"] = launch
    if tile := design.reduction_policy(mapping).get("tile_codebook"):
        from .declarations import Codebook

        descriptor, = (p for p in projections if p["operand"] == {
            "name": roles["operand"]["name"], "bits": roles["operand"]["bits"]
        } and p["config_code"] == design.reduction_policy(mapping)["execute_format"])
        virtual = Codebook.from_record(tile)
        native = Codebook.from_record(descriptor["native_codebook"])
        report["codebooks"] = dict(tile=virtual.record(), native=native.record(), same_layout=virtual == native)
    operand = roles["operand"]
    if any(
        p["name"] == policy.get("selected_projection")
        and p["operand"] == {"name": operand.get("name"), "bits": operand["bits"]}
        for p in projections
    ):
        mesh = design.software.get("configuration", {}).get("mesh_dim")
        report["projections"] = [
            {
                **p,
                "selected": p["name"] == policy["selected_projection"],
                "decoder_for_configured_mesh": mesh in p["decoder_meshes"],
            }
            for p in projections
        ]
        report["operand_scale"] = policy.get("operand_scale")
    if operand["kind"] == "floating":
        from .recipes import floating_recipe
        if (profile := floating_recipe(design, mapping)) is not None:
            report["floating_recipe"] = profile
    reason = rule["unsupported"]
    if not reason and (
        row["operation"] != "matmul" or not signed_dot_equations(design, rule)
    ):
        reason = "The reduction does not match the signed dot-product equations."
    if not reason and not design.tile_storage(mapping)["fits"]:
        reason = "The minimum tile exceeds the declared storage."
    if not reason:
        widths = {key: fmt["bits"] for key, fmt in roles.items()}
        report["integer_grid_policy"] = {
            "weight": "symmetric_signed",
            "activation": "signed_twos_complement",
            "zero_point": 0,
            "physical_operand_bits": widths["operand"],
            "bound_scope": "zero-initialized dot, before bias, scaling and output rounding",
        }
        report["integer_grids"] = _grids(widths, row["tile"][2])
        if not report["integer_grids"]:
            reason = "No two-sided signed quantizer grid fits the tile and accumulator bounds."
    report["arithmetic_limitation"] = reason
    scaled = [
        name
        for name in bindings
        if exits[name]["steps"] == SCALED and exits[name]["output"] == roles["operand"]
    ]
    adapter_reason = reason
    if not adapter_reason and [
        roles[r]["bits"] for r in ("operand", "accumulator", "result")
    ] != [8, 32, 32]:
        adapter_reason = "The model2MLIR static-int8 adapter requires byte operands and an i32 accumulator and result."
    if not adapter_reason and len(scaled) != 1:
        adapter_reason = "The model2MLIR recipe needs a unique bound scaled exit returning to the operand grid."
    accumulator_exit = any(
        not exits[name]["steps"] and exits[name]["output"] == roles["accumulator"]
        for name in bindings
    )
    quantization = design.reduction_policy(mapping).get("quantization")
    if not adapter_reason and quantization is None:
        adapter_reason = "No static signed quantizer is declared for this reduction."
    eligible = [
        g["format"]
        for g in report["integer_grids"]
        if not adapter_reason
        and (accumulator_exit or g["activation_bits"] == g["operand_port_bits"])
    ]
    report["static_int8_adapter"] = {
        "readout": scaled[0] if len(scaled) == 1 else None,
        "limitation": adapter_reason,
        "formats": eligible,
        "bound_accumulator_exit": accumulator_exit,
    }
    if eligible:
        policy = SymmetricQuantization.from_record(quantization)
        columns = bindings[scaled[0]]["scale_columns"]
        report["static_int8_adapter"].update(
            activation_observers=list(policy.activation_observers),
            weight_observer=policy.weight_observer,
            weight_scale_columns=list(policy.group_widths(columns)),
        )
    return report


def quant_formats(design):
    return {
        "schema": "merlin.quantization_formats",
        "target": design.name,
        "design_sha256": design.sha256,
        "mappings": {
            name: mapping_formats(design, name) for name in design.software["mappings"]
        },
    }


def select_grid(found, requested):
    adapter = found["static_int8_adapter"]
    if adapter["limitation"]:
        raise ValueError(f"no supported static W8A8 carrier: {adapter['limitation']}")
    port = found["roles"]["operand"]["bits"]
    selected = requested if requested is not None else f"W{port}A{port}"
    for grid in found["integer_grids"]:
        if grid["format"] == selected:
            if selected not in adapter["formats"]:
                raise ValueError(
                    f"{selected}: a narrower activation clamp requires a bound accumulator exit"
                )
            return grid, adapter["readout"]
    raise ValueError(f"{selected} is outside the inferred quantization grids")
