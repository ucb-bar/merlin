"""Qualify virtual tile ABIs against the selected design's exact numerical constraints."""
from types import SimpleNamespace

from merlin.contracts.dialects.virtual import VirtualTileSignature


def mx_fp8_tile_signature(design, mapping):
    """Admit the selected finite MXFP8 ABI with explicit code and scale bytes."""
    row = design.software["mappings"].get(mapping)
    if row is None or design.reduction_policy(mapping) != {
        "model": {"engine": "mx_fp8_block_reference", "version": 1},
        "activation": "e4m3_codes_with_final_e8m0_column",
        "weight": "e4m3_codes_with_final_e8m0_row",
        "result": "bf16",
        "product": "truncate_to_3_fraction_bits_flush_below_2pow_minus16_saturate_at_448",
        "input_domain": "finite_e4m3_codes_and_finite_e8m0_scales",
        "scale_domain": "paired_exponent_in_normal_range",
        "output_domain": "normal_or_zero_bf16",
    }:
        return None
    reduction = design.numerics["reductions"][row["reduction"]]
    operand, accumulator, result = (design.numerics["formats"][reduction[role]]
                                    for role in ("operand", "accumulator", "result"))
    profile = design.numerics["policy"]
    m, n, k = row["tile"]
    lanes = profile.get("lane_precision_by_mesh", {}).get(str(k), [])
    if (row["operation"] != "matmul" or row["transpose_weights"] or m != n or n != k
            or row["result"].get("readout") != {"dtype": "bf16.raw", "bits": 16}
            or [(x.get("kind"), x.get("name"), x.get("bits")) for x in (operand, accumulator, result)]
            != [("floating", "fp8.e4m3.raw", 8), ("floating", "bf16.raw", 16), ("floating", "bf16.raw", 16)]
            or profile.get("selected_projection") != "fp8" or profile.get("scale_block") != 2 * k
            or len(lanes) != k or any(lane not in ([4, 4], [4, 5], [4, 6], [8, 7]) for lane in lanes)
            or lanes[-1] != [8, 7]
            or not {"bind_scales", "bind_scale_strides", "bounds", "operands", "result", "compute"}
            <= {stage["role"] for stage in row["stages"]}):
        return None
    scale = profile.get("operand_scale", {})
    if (scale.get("codec"), scale.get("bias"), scale.get("elements"), scale.get("nonfinite_code")) != (
        "E8M0", 127, 2 * k, 255,
    ):
        return None
    return VirtualTileSignature((m, n, 2 * k), False, "i8", "bf16", tuple(tuple(lane) for lane in lanes))


def _mx_packed_signature(design, name, mapping):
    policy = design.reduction_policy(name)
    if policy.get("model") != {"engine": "mx_packed_block_reference", "version": 1}:
        return None
    fmt = policy.get("format")
    formats = {"fp4": (2, 0, "e2m1", 4), "fp6_lut": (1, 12, "e3m2", 6)}
    if fmt not in formats:
        return None
    mode, codebook, operand_name, bits = formats[fmt]
    product = "truncate_to_3_fraction_bits"
    if codebook:
        product += "_saturate_at_448"
    if policy != {"model": {"engine": "mx_packed_block_reference", "version": 1}, "format": fmt,
                  "execute_format": mode, "codebook_bytes_per_pair": codebook,
                  "product": product,
                  "layout": "codes_then_e8m0_then_codebook", "activation_pairs": "rows", "weight_pairs": "columns",
                  "scale_domain": "paired_exponent_in_normal_range", "output_domain": "normal_or_zero_bf16"}:
        return None
    topology = design.software["configuration"].get("mesh_dim")
    profile = design.numerics["policy"]
    lanes = profile.get("lane_precision_by_mesh", {}).get(str(topology), [])
    scale = profile.get("operand_scale", {})
    reduction = design.numerics["reductions"][mapping["reduction"]]
    operand = design.numerics["formats"][reduction["operand"]]
    roles = {stage["role"] for stage in mapping["stages"]}
    m, n, k = mapping["tile"]
    required = {"configure", "bind_scales", "bind_scale_strides", "bounds", "operands", "result", "compute"}
    if codebook:
        required.update(("load_activation_codebooks", "bind_weight_codebooks"))
    if (topology != 16 or (m, n) != (32, 32) or k < 32 or k % 32
            or mapping["transpose_weights"]
            or (operand.get("kind"), operand.get("name"), operand["bits"]) != ("floating", operand_name, bits)
            or mapping["result"].get("readout") != {"dtype": "bf16.raw", "bits": 16}
            or (scale.get("codec"), scale.get("bias"), scale.get("elements"), scale.get("nonfinite_code"))
            != ("E8M0", 127, 32, 255) or lanes != [[4, 4]] * 8 + [[4, 5]] * 2 + [[4, 6]] * 5 + [[8, 7]]
            or not required <= roles):
        return None
    if k > 32:
        storage = design.software["configuration"].get("native_projection", {}).get("loop_storage", {})
        scratchpad = design.memory("scratchpad")["rows"]
        rows = (m + n) * k // (2 * topology)
        if (storage.get("scratchpad_halves") != 2 or rows > scratchpad // 2
                or k // 32 * max(m, n) > storage.get("scale_elements_per_half", 0)
                or (codebook and max(m, n) // 2 > storage.get("codebook_tables_per_half", 0))):
            return None
    return VirtualTileSignature((m, n, k), False, "i8", "bf16", tuple(map(tuple, lanes)), fmt)


def signature(design, name, mapping):
    return mx_fp8_tile_signature(design, name) or _mx_packed_signature(design, name, mapping)


def provide():
    return SimpleNamespace(signature=signature, mx_fp8=mx_fp8_tile_signature)
