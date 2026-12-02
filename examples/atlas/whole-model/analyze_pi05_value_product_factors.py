#!/usr/bin/env python3
"""Decompose π₀.₅ P·V error and sweep hypothetical probability E8M0 scales.

These are format-only torch contractions; selected Atlas programs remain at
E8M0 code 127 and must be recompiled and measured before claiming a new scale.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from merlin.runtime.fp8_formats import codes_to_f32
from merlin.semantic_compiler.precision_values import FloatBoundarySpec


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def error(actual: np.ndarray, expected: np.ndarray) -> dict:
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    return {"rms": float(np.sqrt(np.mean(delta * delta))), "max_abs": float(np.max(np.abs(delta)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--measured-output", type=Path, required=True)
    parser.add_argument("--source-scores", type=Path, required=True)
    parser.add_argument("--source-mask", type=Path, required=True)
    parser.add_argument("--source-prepare", type=Path, required=True)
    parser.add_argument("--projection-fixture", type=Path, required=True)
    parser.add_argument("--application-fixture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    torch.set_num_threads(1)
    top_raw = (args.operands.parent / (args.operands.name + ".json")).read_bytes()
    top = json.loads(top_raw)
    if top["schema"] != "merlin.atlas_pi05_value_product_operands.v1" or len(top["heads"]) != 8:
        raise ValueError("P·V operand receipt differs")
    measured_raw = args.measured_output.read_bytes()
    if sha(measured_raw) != top["measured_softmax_output_sha256"]:
        raise ValueError("measured softmax bytes differ")
    measured = (np.frombuffer(measured_raw, dtype="<u2").astype("<u4") << 16).view("<f4")
    measured = measured.reshape(8, 50, 1018)
    scores_raw, mask_raw = args.source_scores.read_bytes(), args.source_mask.read_bytes()
    prepare_raw = args.source_prepare.read_bytes()
    prepare = json.loads(prepare_raw)
    if sha(prepare_raw) != top["source_prepare_sha256"]:
        raise ValueError("source score preparation receipt differs")
    for name, raw in (("source-scores-f32.bin", scores_raw), ("source-mask-f32.bin", mask_raw)):
        record = prepare["files"][name]
        if sha(raw) != record["sha256"] or len(raw) != record["bytes"]:
            raise ValueError(f"source attention input differs: {name}")
    scores = np.frombuffer(scores_raw, dtype="<f4").reshape(8, 50, 1018)
    mask = np.frombuffer(mask_raw, dtype="<f4").reshape(1, 50, 1018)
    source_probability = torch.softmax(torch.from_numpy(scores.copy()) + torch.from_numpy(mask.copy()), -1).numpy()
    projection_raw = (args.projection_fixture / "manifest.json").read_bytes()
    application_raw = (args.application_fixture / "manifest.json").read_bytes()
    if sha(projection_raw) != top["projection_fixture_sha256"]:
        raise ValueError("projection fixture differs")
    projection, application = json.loads(projection_raw), json.loads(application_raw)
    if projection["application_input_fixture_sha256"] != sha(application_raw):
        raise ValueError("source application input fixture differs")
    value_record = projection["rows"]["self_attn.v_proj"]["source-output"]
    value_raw = (args.projection_fixture / value_record["filename"]).read_bytes()
    prefix_record = application["inputs"][16]
    prefix_raw = (args.application_fixture / prefix_record["filename"]).read_bytes()
    if (
        sha(value_raw) != value_record["sha256"]
        or sha(prefix_raw) != prefix_record["sha256"]
        or prefix_record["source_name"] != "prefix_value"
    ):
        raise ValueError("source V operands differ")
    value = np.frombuffer(value_raw, dtype="<f4").reshape(50, 256)
    prefix = np.frombuffer(prefix_raw, dtype="<f4").reshape(968, 256)
    all_values = np.ascontiguousarray(np.concatenate((prefix, value)))
    rows = []
    for head in range(8):
        folder = args.operands / f"head-{head:02d}"
        manifest_raw = (folder / "manifest.json").read_bytes()
        manifest = json.loads(manifest_raw)
        if (
            top["heads"][head]["head"] != head
            or sha(manifest_raw) != top["heads"][head]["manifest_sha256"]
            or manifest["activation_e8m0_code"] != 127
            or manifest["weight_e8m0_code"] != 127
        ):
            raise ValueError("selected P·V head differs")
        raw_files = {}
        for name, record in manifest["files"].items():
            raw = (folder / name).read_bytes()
            if len(raw) != record["bytes"] or sha(raw) != record["sha256"]:
                raise ValueError(f"P·V operand differs: {head} {name}")
            raw_files[name] = raw
        spec_record = manifest["input_conversion_spec"]
        spec = FloatBoundarySpec(
            spec_record["policy"],
            spec_record["format"],
            spec_record["direction"],
            max_normal_exponent_code=spec_record["max_normal_exponent_code"],
            flush_below_normal=spec_record["flush_below_normal"],
            admitted_code_ranges=tuple(map(tuple, spec_record["admitted_code_ranges"])),
            canonicalize_negative_zero=spec_record["canonicalize_negative_zero"],
        )
        original = np.frombuffer(raw_files["source-output-f32.bin"], dtype="<f4").reshape(50, 256)
        source_exact = torch.matmul(
            torch.from_numpy(source_probability[head].copy()), torch.from_numpy(all_values)
        ).numpy()
        if source_exact.tobytes() != original.tobytes():
            raise ValueError("source P·V reconstruction differs")
        v_code = spec.encode(np.ascontiguousarray(all_values.T))
        if v_code.tobytes() != raw_files["weight-e4m3.bin"]:
            raise ValueError("selected V code differs")
        quantized_v = codes_to_f32(v_code, "fp8_e4m3").T.copy()

        def product(left: np.ndarray, right: np.ndarray) -> np.ndarray:
            return torch.matmul(torch.from_numpy(left.copy()), torch.from_numpy(right.copy())).numpy()

        source_p_quantized_v = product(source_probability[head], quantized_v)
        measured_p_real_v = product(measured[head], all_values)
        measured_p_quantized_v = product(measured[head], quantized_v)
        shifts = []
        for shift in range(9):
            scaled = np.ascontiguousarray(measured[head] * (2.0**shift), dtype="<f4")
            code = spec.encode(scaled)
            if shift == 0 and code.tobytes() != raw_files["activation-e4m3.bin"]:
                raise ValueError("selected probability code differs")
            decoded = codes_to_f32(code, "fp8_e4m3") / (2.0**shift)
            prediction = product(decoded, quantized_v)
            shifts.append(
                {
                    "probability_power_of_two_shift": shift,
                    "hypothetical_activation_e8m0_code": 127 - shift,
                    "nonzero_probability_fraction": float(np.count_nonzero(code) / code.size),
                    "probability_error_rms": error(decoded, measured[head])["rms"],
                    "format_only_error_vs_source": error(prediction, original),
                }
            )
        selected_format = np.frombuffer(raw_files["format-output-f32.bin"], dtype="<f4").reshape(50, 256)
        if (
            error(product(codes_to_f32(spec.encode(measured[head]), "fp8_e4m3"), quantized_v), selected_format)[
                "max_abs"
            ]
            > 1e-5
        ):
            raise ValueError("format-only selected contraction differs")
        rows.append(
            {
                "head": head,
                "source_output_rms": float(np.sqrt(np.mean(original.astype(np.float64) ** 2))),
                "upstream_measured_probability_error": error(measured_p_real_v, original),
                "value_only_e4m3_error": error(source_p_quantized_v, original),
                "measured_probability_plus_value_e4m3_error": error(measured_p_quantized_v, original),
                "selected_scale0_error": error(selected_format, original),
                "shifts": shifts,
            }
        )
    report = {
        "schema": "merlin.pi05_value_product_factor_analysis.v1",
        "scope": "eight_heads_format_only_pv_error_attribution_and_hypothetical_probability_scale_sweep",
        "value_product_operand_receipt_sha256": sha(top_raw),
        "measured_softmax_output_sha256": sha(measured_raw),
        "original_source_scores_sha256": sha(scores_raw),
        "original_source_mask_sha256": sha(mask_raw),
        "projection_fixture_sha256": sha(projection_raw),
        "application_fixture_sha256": sha(application_raw),
        "source_value_sha256": sha(value_raw),
        "source_prefix_value_sha256": sha(prefix_raw),
        "selected_activation_e8m0_code": 127,
        "selected_weight_e8m0_code": 127,
        "hypothetical_shifts_compiled_or_measured": False,
        "rows": rows,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {"heads": len(rows), "selected_mean_rms": float(np.mean([r["selected_scale0_error"]["rms"] for r in rows]))}
        )
    )


if __name__ == "__main__":
    main()
