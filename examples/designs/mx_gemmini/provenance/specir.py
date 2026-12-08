"""Project the native selected MX system into the fields of a public configuration."""

import importlib
from dataclasses import asdict


def configuration(prefix, system):
    software = next(view for view in system.specifications if view.kind == "software")
    mesh = software.mapping.mesh
    constants = {
        "MESH_DIM": mesh.dim, "XLEN": 64, "ROCC_OPCODE": 0x7b,
        "SCALE_BLOCK": importlib.import_module(prefix + ".nums").SCALE_BLOCK,
        "SCRATCHPAD_BYTES": mesh.scratchpad_rows * mesh.dim,
        "SCRATCHPAD_BANKS": 4, "SCRATCHPAD_ROWS": mesh.scratchpad_rows,
        "SCRATCHPAD_BANK_BYTES": mesh.bank_bytes, "ROW_ADDRESS_BITS": mesh.row_bits,
        "ACCUMULATOR_BYTES": mesh.accumulator_rows * 8 * mesh.dim,
        "ACCUMULATOR_ROWS": mesh.accumulator_rows, "ACCUMULATOR_ROW_BYTES": 8 * mesh.dim,
        "BF16_RESULTS_PER_ROW": 4 * mesh.dim,
        "PROJECTION": software.mapping.projection.name,
        "MODEL": next(view for view in system.specifications if view.kind == "application").selected_decoder.name,
        "SCRATCHPAD_ADDRESS_BITS": mesh.scratchpad_address_bits,
        "VECTOR_LANES": mesh.vector_lanes,
        "CODEBOOK_TABLES": mesh.codebook_tables,
        "CODEBOOKS_PER_HALF": mesh.codebooks_per_half,
        "MIXED_PRODUCTS": mesh.mixed_products,
        "SIGNIFICAND_FRAGMENT_BITS": mesh.significand_fragment_bits,
    }
    domains = {"mesh_dim": {"role": "architectural", "values": [4, 8, 16, 32]}}
    parameters = {key: constants[name] for key, name in (
        ("mesh_dim", "MESH_DIM"), ("projection", "PROJECTION"), ("model", "MODEL"),
        ("scale_block", "SCALE_BLOCK"), ("scratchpad_rows", "SCRATCHPAD_ROWS"),
        ("row_address_bits", "ROW_ADDRESS_BITS"), ("accumulator_rows", "ACCUMULATOR_ROWS"))}
    return constants, domains, parameters, None


def public_additions(public, native):
    """Check the selected RTL refinements of the generic SpecIR envelope."""
    refinements = {
        "MVIN2": {"rs2": "destination"}, "MVIN": {"rs2": "destination"},
        "MVIN3": {"rs2": "destination"}, "MVOUT": {"rs2": "source"},
        "COMPUTE_PRELOADED": {"rs1": "a", "rs2": "b"},
        "COMPUTE_ACCUMULATE": {"rs1": "a", "rs2": "b"},
        "PRELOAD": {"rs1": "preload", "rs2": "destination"},
        "STORE_SPAD": {"rs1": "destination", "rs2": "source"},
        "LOOP_WS_CONFIG_BOUNDS": {"rs1": "pad"},
    }
    additions = []
    for row, original in zip(public, native, strict=True):
        command = row["id"]
        if command in refinements:
            for register, coarse in zip(row["payloads"][0]["registers"],
                                        original["payloads"][0]["registers"], strict=True):
                prefix = refinements[command].get(register["register"])
                if prefix is None:
                    continue
                if prefix == "pad":
                    collapsed = [{**field, "name": field["name"].removeprefix("pad_")}
                                 for field in register["fields"]]
                else:
                    collapsed = []
                    for field in coarse["fields"]:
                        name = field["name"]
                        if name == "stride":
                            assert field in register["fields"]
                        else:
                            start, width = field["offset"], field["width"]
                            parts = [part for part in register["fields"]
                                     if start <= part["offset"] < start + width]
                            assert parts and all(part["name"].startswith(prefix + "_") or
                                                 part["name"] in {"mx_chunk_id", "reuse_tiled"} for part in parts)
                            assert all(part["offset"] + part["width"] <= start + width for part in parts)
                        collapsed.append(field)
                register["fields"] = collapsed
            additions.append(f"{command} has selected RTL payload subfields")
        if command == "MX_READ_SMEM":
            payload = row["payloads"][0]
            assert payload.pop("availability") == "disabled"
            assert "decodes no funct 28" in payload["requirement"]
            payload["requirement"] = original["payloads"][0]["requirement"]
            additions.append("MX_READ_SMEM is disabled for the selected RTL")
    return additions


def check_views(design, prefix, system):
    application = next(view for view in system.specifications if view.kind == "application")
    software = next(view for view in system.specifications if view.kind == "software")
    numerics = next(view for view in system.specifications if view.kind == "numerics")
    schedule = asdict(software.decoder_schedule)
    schedule["attention_key_blocks"] = list(schedule["attention_key_blocks"])
    assert design.configuration["parameters"]["decoder_schedule"] == schedule
    workloads = {work["id"]: work for work in design.application["workloads"]}
    for layer in application.decoder_layers:
        assert workloads[layer.name]["decoder"] == asdict(layer)
    expert = application.mixture_of_experts
    assert workloads[expert.name]["expert"] == asdict(expert)
    query = application.query_projection
    m, k = query.output.left.shape
    _, n = query.output.right.shape
    case = next(item for item in design.application["matmuls"] if item["name"] == "query_projection")
    assert (case["m"], case["k"], case["n"], case["seed"]) == (m, k, n, query.generator.seed)
    policy = design.numerics["policy"]
    for setting in ("fp4_rounding", "fp6_lut_assignment", "input_scale_direction", "output_scale_direction"):
        assert policy[setting] == getattr(numerics, setting)
    return ["decoder schedule", "decoder and expert profiles", "query projection", "operand quantization rules"]
