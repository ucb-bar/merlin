#!/usr/bin/env python3
"""Assemble final outputs of two model-qualified resident attention calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from profile_attention32_pretrained_vmem import bf16_to_float, fp8_to_float
from profile_attention32_vmem import digest
from profile_attention_k32_masked_virtual import logical_bf16


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", required=True, type=Path)
    parser.add_argument("--fixture-receipt", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--optimized-receipts", action="store_true",
                        help="assemble the main compiler's independently replayed query receipts")
    args = parser.parse_args()
    directory = Path(__file__).parent
    source_receipt = json.loads(args.fixture_receipt.read_text())
    if digest(args.fixture_npz.read_bytes()) != source_receipt["fixture_sha256"]:
        raise ValueError("source fixture digest differs")
    probabilities = []
    outputs = []
    input_receipts = []
    for block, rows in ((0, 32), (1, 18)):
        prefix = f"attention_fullkeys_q{block}_n64_virtual"
        suffix = "_optimized_receipt.json" if args.optimized_receipts else "_receipt.json"
        receipt_path = directory / f"{prefix}{suffix}"
        target_path = directory / f"{prefix}_target.bin"
        receipt = json.loads(receipt_path.read_text())
        data = target_path.read_bytes()
        if (digest(data) != receipt["target_sha256"] or len(data) != 22528
                or receipt["board_runs"] != 0 or receipt["requires_dram"]):
            raise ValueError(f"wrong model target for query block {block}")
        proof = receipt
        if args.optimized_receipts and not all(
            sample.get("independent_mxu1_pv_both_tiles_exact", False)
            for sample in receipt["samples"]
        ):
            original = json.loads((directory / f"{prefix}_receipt.json").read_text())
            if (original["target_sha256"] != receipt["target_sha256"]
                    or original["source_sha256"] != receipt["source_sha256"]):
                raise ValueError("optimized query target lacks matching independent arithmetic proof")
            proof = original
        if not all(sample.get("independent_mxu1_pv_both_tiles_exact", False)
                   for sample in proof["samples"]):
            raise ValueError(f"missing independent MXU1 proof for block {block}")
        p_tiles = [
            np.frombuffer(data[tile * 3072:tile * 3072 + 1024],
                          dtype=np.uint8).reshape(32, 32)
            for tile in range(6)
        ]
        probabilities.append(np.concatenate(p_tiles, axis=1)[:rows, :163])
        output_tiles = [
            logical_bf16(data[18432 + output * 2048:20480 + output * 2048])
            for output in range(2)
        ]
        outputs.append(np.concatenate(output_tiles, axis=1)[:rows, :])
        input_receipts.append({
            "query_block": block,
            "receipt_sha256": digest(receipt_path.read_bytes()),
            "target_sha256": receipt["target_sha256"],
            "program_sha256": receipt["program_sha256"],
            "cycles": receipt["samples"][0]["cycles"],
        })
    if input_receipts[0]["program_sha256"] != input_receipts[1]["program_sha256"]:
        raise ValueError("query blocks did not run the same compiled image")
    p_codes = np.concatenate(probabilities, axis=0)
    out_words = np.concatenate(outputs, axis=0)
    if p_codes.shape != (50, 163) or out_words.shape != (50, 64):
        raise ValueError("assembled head shape differs")
    with np.load(args.fixture_npz, allow_pickle=False) as f:
        mask = f["mask"].copy()
        q = fp8_to_float(f["q_fp8"])
        kt = fp8_to_float(f["kt_fp8"])
        v = fp8_to_float(f["v_fp8"])
        source_p = f["p_source_fp32"].copy()
        source_out = f["output_source_fp32"].copy()
    if np.count_nonzero(p_codes[~mask]):
        raise ValueError("assembled head has nonzero masked P")
    logits = (q @ kt) * (2.0**-12 / np.sqrt(64.0))
    logits = np.where(mask, logits, -np.inf)
    exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    p_oracle = exp / exp.sum(axis=1, keepdims=True)
    out_oracle = (p_oracle @ v) * 2.0**-6
    p = fp8_to_float(p_codes) * 2.0**-10
    out = bf16_to_float(out_words)
    diagnostics = {
        "p_max_abs_vs_quantized_fp32": float(np.max(np.abs(p - p_oracle))),
        "out_max_abs_vs_quantized_fp32": float(np.max(np.abs(out - out_oracle))),
        "p_max_abs_vs_source_fp32": float(np.max(np.abs(p - source_p))),
        "out_max_abs_vs_source_fp32": float(np.max(np.abs(out - source_out))),
        "p_row_sum_min": float(np.min(p.sum(axis=1))),
        "p_row_sum_max": float(np.max(p.sum(axis=1))),
    }
    if (diagnostics["p_max_abs_vs_quantized_fp32"] > 0.1
            or diagnostics["out_max_abs_vs_quantized_fp32"] > 0.04):
        raise ValueError(f"assembled head differs from independent FP32 oracle: {diagnostics}")
    target = p_codes.tobytes() + out_words.astype("<u2").tobytes()
    if args.target.exists() and args.target.read_bytes() != target:
        raise ValueError("frozen head target differs")
    args.target.write_bytes(target)
    report = {
        "schema": "merlin.attention_head0_resident_two_invocations.v1",
        "execution_tier": "assembled_final_outputs_of_two_registered_compiler_model_runs",
        "board_runs": 0,
        "source_fixture_sha256": source_receipt["fixture_sha256"],
        "query_invocations": input_receipts,
        "query_rows": 50,
        "keys": 163,
        "reduction_width": 64,
        "output_columns": 64,
        "target_layout": "P FP8[50,163] || output BF16[50,64]",
        "target_sha256": digest(target),
        "p_codes_sha256": digest(p_codes.tobytes()),
        "out_bf16_sha256": digest(out_words.astype("<u2").tobytes()),
        "total_model_cycles": sum(row["cycles"] for row in input_receipts),
        "diagnostics": diagnostics,
        "requires_dram": False,
        "runtime_boundary": (
            "Q BF16, K FP8 and V FP8 are staged source fixtures; "
            "projections are not connected"
        ),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"cycles": report["total_model_cycles"], "diagnostics": diagnostics}))


if __name__ == "__main__":
    main()
