"""Qualify virtual tile ABIs against the selected design's exact numerical constraints."""
from types import SimpleNamespace

from merlin.contracts.dialects.virtual import VirtualTileSignature


def _anchored_signature(design, name, mapping):
    policy = design.reduction_policy(name)
    if policy.get("model") != {"engine": "anchored_integer_dot", "version": 47}:
        return None
    reduction = design.numerics["reductions"][mapping["reduction"]]
    formats = [design.numerics["formats"][reduction[role]] for role in ("operand", "accumulator", "result")]
    if (mapping["operation"] != "matmul" or mapping["tile"] != [32, 32, 32]
            or not mapping["transpose_weights"]
            or [(item["kind"], item.get("name"), item["bits"]) for item in formats]
                != [("floating", "fp8.e4m3.raw", 8), ("floating", "bf16.raw", 16), ("floating", "bf16.raw", 16)]
            or mapping["result"].get("readout") != {"dtype": "bf16.raw", "bits": 16}
            or [policy.get(key) for key in ("operand_dtype", "accumulator_dtype", "readout_dtype",
                                            "reduction_cadence", "reduction_order")]
                != ["fp8_e4m3", "bf16", "bf16", "per_instruction", "index_sequential"]
            or [stage["role"] for stage in mapping["stages"]]
                != ["load_weights", "load_seed", "first_product", "next_product", "readout"]
            or policy.get("accumulation") != {
                "alignment": "truncating", "continuation": "seed_previous_bf16", "instruction_k": 32,
                "normalization": "short_sum", "overflow": "wrap_i32", "readout": "bf16_rne", "tail": "positive_zero",
            }
            or policy.get("encoding", {}).get("admitted_codes") != [[0, 0], [8, 126], [136, 254]]):
        return None
    return VirtualTileSignature((32, 32, 32), True, "f8E4M3FN", "bf16", seeded=True)


def provide():
    return SimpleNamespace(signature=_anchored_signature)
