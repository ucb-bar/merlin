"""Concrete numerical witnesses derived from the arithmetic and virtual tile contracts."""

from importlib.resources import files


def floating_recipe(design, mapping):
    """A guarded raw FP8 quantizer for a finite, ordered BF16 contraction."""
    from ..dialects.virtual import virtual_tile_signatures

    signature = virtual_tile_signatures(design).get(mapping)
    if (signature is None or signature.element != "f8E4M3FN" or signature.result != "bf16"
            or design.software["mappings"][mapping]["operation"] != "matmul"
            or not design.tile_storage(mapping)["fits"]):
        return None
    policy = design.reduction_policy(mapping)
    low, high = policy["internal_arithmetic"]["operand_domain"]["exponent_range"]
    # E4M3 carries a sign, a biased four-bit exponent and three fraction bits.
    bias, mantissa_bits = 7, 3
    smallest = 2.0 ** (low - bias)
    step = smallest / (1 << mantissa_bits)
    maximum = (2.0 - 2.0**-mantissa_bits) * 2.0 ** (high - bias)
    return {
        "operand_dtype": signature.element, "accumulator_dtype": signature.result,
        "readout_dtype": signature.result, "rounding": policy["rounding"],
        "reduction_order": policy["reduction_order"], "reduction_cadence": policy["reduction_cadence"],
        "exponent_range": [low, high], "max_magnitude": maximum, "min_normal": smallest,
        "flush_below": smallest - step / 2, "preserve_signed_zero": True,
        "source_dtype": "f32", "source_domain": "finite", "scale": 1.0,
        "tile_mnk": list(signature.mnk), "transpose_weights": signature.transposed,
        "adapter": "torchao.float8.float8_utils.to_fp8_saturated",
        "scale_policy": "identity (raw device operands); workload calibration is separate",
    }


def quantization_evidence(design):
    from .formats import mapping_formats

    result = {"schema": "merlin.quantization_evidence.v1", "design_sha256": design.sha256, "mappings": {}}
    for i, name in enumerate(design.software["mappings"]):
        derived = mapping_formats(design, name)
        profile = derived.get("floating_recipe")
        rows = []
        for j, grid in enumerate(derived["integer_grids"]):
            widths = {key: fmt["bits"] for key, fmt in derived["roles"].items()}
            rows.append({**grid, "tile_k": derived["tile_k"], "widths": widths, "theorem": f"grid{i}_{j}"})
        result["mappings"][name] = {
            "grids": rows, "floating_recipe": profile,
            "floating_theorem": f"finiteCarrier{i}" if profile is not None else None,
        }
    return result


def _grid_term(row):
    # Reconstruct the obligations from the recorded widths; reported bounds and
    # limits become separate propositions so editing any of them breaks replay.
    w, a, k = row["weight_bits"], row["activation_bits"], row["tile_k"]
    partial = row["widths"]["partial_sum"]
    acc = min(row["widths"]["accumulator"], row["widths"]["result"])
    limit, bound = row["max_reduction_k"], row["max_abs_tile_sum"]
    wl, wh = row["weight_range"]
    al, ah = row["activation_range"]
    port = row["operand_port_bits"]
    return f"""theorem {row['theorem']} (xs : List (Int × Int))
    (samples : ∀ p ∈ xs, ({al} : Int) ≤ p.1 ∧ p.1 ≤ ({ah} : Int) ∧
                          ({wl} : Int) ≤ p.2 ∧ p.2 ≤ ({wh} : Int)) :
    ({w} ≤ {port} ∧ {a} ≤ {port} ∧ {port} = {row['widths']['operand']} ∧
     {bound} = {k} * (2^({a}-1) * (2^({w}-1)-1)) ∧
     {limit} = (2^({acc}-1)-1) / (2^({a}-1) * (2^({w}-1)-1))) ∧
    (xs.length ≤ {k} → (dot xs).natAbs ≤ 2^({partial}-1)-1) ∧
    (xs.length ≤ {limit} → (dot xs).natAbs ≤ 2^({acc}-1)-1) := by
  have ranges : ({al} : Int) = -(2^({a}-1)) ∧ ({ah} : Int) = 2^({a}-1)-1 ∧
                ({wl} : Int) = -(2^({w}-1)-1) ∧ ({wh} : Int) = 2^({w}-1)-1 := by decide
  have h : ∀ p ∈ xs, p.1.natAbs ≤ {abs(al)} ∧ p.2.natAbs ≤ {wh} := by
    intro p hp
    have := samples p hp
    omega
  exact ⟨by decide, fun hl => grid {abs(al)} {wh} {partial} {k} (by decide) xs hl h,
                    fun hl => grid {abs(al)} {wh} {acc} {limit} (by decide) xs hl h⟩
#print axioms {row['theorem']}"""


def quantization_certificate(evidence):
    source = files("merlin.compiler.discovery").joinpath("proofs/Quantization.lean").read_text()
    terms = []
    for mapping in evidence["mappings"].values():
        terms.extend(_grid_term(row) for row in mapping["grids"])
        if mapping["floating_recipe"] is not None:
            theorem = mapping["floating_theorem"]
            terms.append(f"def {theorem} := finiteE4m3\n#print axioms {theorem}")
    return "\n".join([source, "namespace Merlin.Replay", "open Merlin.Quantization", *terms, "end Merlin.Replay", ""])
