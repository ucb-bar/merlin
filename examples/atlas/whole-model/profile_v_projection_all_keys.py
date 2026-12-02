"""Independent ordered RTL oracle and block operands for resident V projections."""

from __future__ import annotations

import numpy as np
from build_v_projection_all_keys_virtual import SOURCE_PANELS, source_kinds
from profile_attention32_pretrained_vmem import bf16_to_e4m3_words, bf16_to_float
from profile_k_projection_remaining import slots_from_virtual
from profile_kqv_projection_attention_k1_connected import bf16_trunc, bf16_words, ordered_mxu0


def block_operands(source: dict[str, np.ndarray], block: int) -> dict[str, np.ndarray]:
    start, end = block * 32, min((block + 1) * 32, 163)
    result: dict[str, np.ndarray] = {}
    for tag in source_kinds(block):
        panels = SOURCE_PANELS[tag]
        a_words = np.zeros((panels, 32, 32), dtype=np.uint16)
        a_fp8 = np.zeros((panels, 32, 32), dtype=np.uint8)
        tag_start, tag_end = (0, 113) if tag == "prefix" else (113, 163)
        lo, hi = max(start, tag_start), min(end, tag_end)
        src, dst = slice(lo - tag_start, hi - tag_start), slice(lo - start, hi - start)
        a_words[:, dst] = source[f"{tag}_activation_bf16_words"][:, src]
        a_fp8[:, dst] = source[f"{tag}_activation_fp8"][:, src]
        result[f"{tag}_a_words"] = a_words
        result[f"{tag}_a_fp8"] = a_fp8
        result[f"{tag}_w_fp8"] = source[f"{tag}_weight_fp8"]
    return result


def target_oracle(operands: dict[str, np.ndarray], receipt: dict, block: int, torch) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for half in range(2):
        branches = []
        for tag in source_kinds(block):
            policy = receipt["source_policies"][tag]
            exponent = policy["activation_e8m0_code"] + policy["weight_e8m0_code"] - 254
            words = ordered_mxu0(
                operands[f"{tag}_a_fp8"],
                operands[f"{tag}_w_fp8"][:, half * 32 : (half + 1) * 32],
                exponent,
                torch,
            )
            branches.append(bf16_to_float(words))
            if tag == "prefix" and len(source_kinds(block)) == 2:
                result["prefix_tmp"] = words
        y = bf16_words(branches[0] if len(branches) == 1 else bf16_trunc(branches[0] + branches[1]), torch)
        packed = bf16_to_e4m3_words(y, receipt["v_output_e8m0_code"])
        result["y"] = y
        result["row_packed"] = packed
        result["transposed"] = packed.T.copy()
        result[f"v{half}_target"] = packed.T.copy()
        result[f"v{half}_y"] = y
    return result
