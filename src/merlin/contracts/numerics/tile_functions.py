"""Portable typed tile operations with explicit rounding and scale conventions."""

PACK = "bf16_to_e4m3_rne_flush_saturate_i32_exponent"
PRODUCT = "bf16_scale_pow2_add_bias_truncate"
CLAMP = "bf16_clamp_sign_bit"


def readout_domain(design, mapping):
    row = design.software["tile_operations"][mapping]
    function = design.numerics["tile_functions"][row["function"]]
    bounds = function.get("exponent_sums")
    limit = function.get("bias_magnitude_limit")
    if (not isinstance(bounds, list) or len(bounds) != 2 or any(type(v) is not int for v in bounds)
            or not -126 <= bounds[0] <= bounds[1] <= 127 or type(limit) is not int or not 0 < limit <= 0x7f80):
        raise ValueError("invalid scaled product domain")
    return *bounds, limit


def signature(design, mapping):
    row = design.software["tile_operations"][mapping]
    if not isinstance(row, dict) or not isinstance(row.get("tile"), list) or len(row["tile"]) != 2:
        raise ValueError("a tile operation requires two extents")
    m, n = row["tile"]
    if any(type(d) is not int or d <= 0 for d in (m, n)):
        raise ValueError("tile extents must be positive integers")
    engine = design.numerics["tile_functions"].get(row.get("function"))
    bf = f"tensor<{m}x{n}xbf16>"
    codes = f"tensor<{m}x{n}xi8>"
    fields = {"function", "tile", "instructions"}
    if engine == PACK and set(row) == fields:
        return [bf], [codes, "tensor<i32>"], True
    if engine == CLAMP and set(row) == fields:
        return [bf], [bf], False
    if isinstance(engine, dict) and engine.get("algorithm") == PRODUCT and set(row) == fields | {"product"}:
        readout_domain(design, mapping)
        product = design.software["mappings"][row["product"]]
        rows, columns, k = product["tile"]
        if rows == m and not n % columns and product["transpose_weights"]:
            return [f"tensor<{m}x{k}xi8>", "tensor<i32>", f"tensor<{n}x{k}xi8>",
                    f"tensor<{n}x1xi32>", f"tensor<{n}xbf16>"], [bf], False
    raise ValueError(f"unsupported tile function or geometry for {mapping}")


def evaluate(design, mapping, arrays, exponent):
    import numpy as np
    from merlin.contracts.dialects.virtual import evaluate_virtual_tile

    row = design.software["tile_operations"][mapping]
    engine = design.numerics["tile_functions"][row["function"]]
    x = arrays[0]
    if engine == CLAMP:
        return [(x.view(np.uint16) * ((x.view(np.uint16) >> 15) == 0)).view(x.dtype)]
    if engine == PACK:
        if not -127 <= exponent <= 127:
            raise ValueError("static exponent outside signed scale domain")
        words = x.view(np.uint16)
        flush = ((words & 0x7f80) == 0) | ((words & 0x7fff) > 0x7f80)
        normal = np.where(flush, np.uint16(0), words).view(x.dtype)
        scaled = np.ldexp(normal.astype(np.float64), -exponent)
        magnitude = np.minimum(np.abs(scaled), 448)
        fraction, power = np.frexp(magnitude)
        rounded = np.ldexp(np.rint(fraction * 16), power - 4)
        fraction, power = np.frexp(rounded)
        bits = ((power + 6) << 3) + (fraction * 16 - 8).astype(np.int32)
        codes = np.where(rounded < 2**-6, 0, bits | (np.signbit(scaled).astype(np.int32) << 7))
        return [codes.astype(np.int8), np.asarray(exponent, dtype=np.int32)]
    if not isinstance(engine, dict) or engine.get("algorithm") != PRODUCT:
        raise ValueError("unsupported tile arithmetic")
    _, sx, w, sw, bias = arrays
    sums = sx.astype(np.int64) + sw[:, 0]
    minimum, maximum, limit = readout_domain(design, mapping)
    if np.any((sums < minimum) | (sums > maximum)) or np.any((bias.view(np.uint16) & 0x7fff) >= limit):
        raise ValueError("power-of-two readout outside the finite normal scale domain")
    rows, columns, _ = design.software["mappings"][row["product"]]["tile"]
    panels = []
    for start in range(0, len(w), columns):
        raw = evaluate_virtual_tile(design, row["product"], x.tobytes(), w[start:start + columns].tobytes())
        panels.append(np.frombuffer(raw, dtype=bias.dtype).reshape(rows, columns))
    words = np.concatenate(panels, axis=1)
    restored = np.ldexp(words.astype(np.float32), sums).astype(bias.dtype)
    total = restored.astype(np.float32) + bias.astype(np.float32)
    if not np.isfinite(total).all():
        raise ValueError("nonfinite scaled readout")
    return [(total.view(np.uint32) >> 16).astype(np.uint16).view(bias.dtype)]
