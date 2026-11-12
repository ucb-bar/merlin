#!/usr/bin/env python3
"""Compare a few global F32-to-E4M3 scale pairs across seven expert projections."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from audit_pi05_application_projection_scales import PROJECTIONS, checked, sha

from merlin.runtime.fp8_formats import codes_to_f32
from merlin.semantic_compiler.precision_values import FloatBoundarySpec

GLOBAL_PAIRS = ((0, 0), (7, 11), (6, 10), (3, 11), (6, 11), (7, 10))


def spec_from(record: dict) -> FloatBoundarySpec:
    spec = FloatBoundarySpec(
        record["policy"],
        record["format"],
        record["direction"],
        max_normal_exponent_code=record["max_normal_exponent_code"],
        flush_below_normal=record["flush_below_normal"],
        admitted_code_ranges=tuple(map(tuple, record["admitted_code_ranges"])),
        canonicalize_negative_zero=record["canonicalize_negative_zero"],
    )
    if spec.record() != record:
        raise ValueError("selected application boundary differs")
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled-manifest", type=Path, required=True)
    parser.add_argument("--projection-fixture", type=Path, required=True)
    parser.add_argument("--application-fixture", type=Path, required=True)
    parser.add_argument("--selected-audit", type=Path, required=True)
    parser.add_argument("--isolated-operands", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    torch.set_num_threads(1)
    app_raw = args.compiled_manifest.read_bytes()
    projection_raw = (args.projection_fixture / "manifest.json").read_bytes()
    source_raw = (args.application_fixture / "manifest.json").read_bytes()
    audit_raw = args.selected_audit.read_bytes()
    app, projection, source, audit = map(json.loads, (app_raw, projection_raw, source_raw, audit_raw))
    if (
        audit["compiled_application_manifest_sha256"] != sha(app_raw)
        or audit["projection_fixture_sha256"] != sha(projection_raw)
        or audit["application_input_fixture_sha256"] != sha(source_raw)
    ):
        raise ValueError("selected projection audit provenance differs")
    rows = []
    for short, name, index, weight_index in PROJECTIONS:
        audit_row = next(item for item in audit["rows"] if item["projection"] == short)
        region = next(item for item in app["regions"] if item["context_index"] == index)
        record = region["description"]["precision_plan"]["inputs"][0]["conversion_spec"]
        spec = spec_from(record)
        activation = checked(args.projection_fixture, projection["rows"][name]["activation"])
        expected = checked(args.projection_fixture, projection["rows"][name]["source-output"])
        weight_record = source["inputs"][weight_index]
        if weight_record["source_name"] != f"{name}.weight":
            raise ValueError(f"{short} source weight differs")
        weight = checked(args.application_fixture, weight_record)
        if list(activation.shape) != [expected.shape[0], weight.shape[1]] or expected.shape[1] != weight.shape[0]:
            raise ValueError(f"{short} source projection shape differs")
        per_region_pair = (
            127 - audit_row["isolated_bf16_to_fp8_activation_e8m0_code"],
            127 - audit_row["isolated_bf16_to_fp8_weight_e8m0_code"],
        )
        isolated_root = args.isolated_operands / f"pi05-expert-{short}-real-operands-v1"
        isolated_raw = (isolated_root / "manifest.json").read_bytes()
        isolated = json.loads(isolated_raw)
        if sha(isolated_raw) != audit_row["isolated_operand_manifest_sha256"]:
            raise ValueError(f"{short} isolated projection manifest differs")
        isolated_code_domain = {}
        for role in ("activation", "weight"):
            code_raw = (isolated_root / f"{role}-e4m3.bin").read_bytes()
            if sha(code_raw) != isolated["files"][f"{role}-e4m3.bin"]["sha256"]:
                raise ValueError(f"{short} isolated {role} E4M3 bytes differ")
            codes = np.frombuffer(code_raw, dtype=np.uint8)
            admitted = np.zeros(codes.shape, dtype=np.bool_)
            for low, high in spec.admitted_code_ranges:
                admitted |= (codes >= low) & (codes <= high)
            isolated_code_domain[role] = {
                "elements": int(codes.size),
                "outside_selected_application_domain": int((~admitted).sum()),
                "exponent_15": int((((codes >> 3) & 15) == 15).sum()),
            }
        candidates = []
        for a_exp, w_exp in (*GLOBAL_PAIRS, per_region_pair):
            label = (
                "mapped_isolated_codes"
                if (a_exp, w_exp) == per_region_pair and len(candidates) == len(GLOBAL_PAIRS)
                else f"global_{a_exp}_{w_exp}"
            )
            a_spec = replace(spec, policy=f"format-only-a-{a_exp}", pre_encode_scale_exponent=a_exp)
            w_spec = replace(spec, policy=f"format-only-w-{w_exp}", pre_encode_scale_exponent=w_exp)
            a_code, w_code = a_spec.encode(activation), w_spec.encode(weight)
            a = codes_to_f32(a_code, "fp8_e4m3")
            w = codes_to_f32(w_code, "fp8_e4m3")
            result = torch.matmul(torch.from_numpy(a), torch.from_numpy(w.T.copy())).numpy()
            result = np.ldexp(result.astype(np.float64), -(a_exp + w_exp))
            delta = result - expected.astype(np.float64)
            error_rms = float(np.sqrt(np.mean(delta * delta)))
            if label == "global_0_0" and not math.isclose(
                error_rms, audit_row["selected_format_only_error_rms"], rel_tol=1e-6, abs_tol=1e-7
            ):
                raise ValueError(f"{short} selected scale-zero format error differs")
            candidates.append(
                {
                    "policy": label,
                    "input_exponents": [a_exp, w_exp],
                    "format_only_error_rms": error_rms,
                    "relative_error": error_rms / audit_row["source_output_rms"],
                    "activation_zero_fraction": float(np.mean(a_code == 0)),
                    "weight_zero_fraction": float(np.mean(w_code == 0)),
                }
            )
        rows.append(
            {
                "projection": short,
                "source_shape": audit_row["source_shape"],
                "selected_program_sha256": audit_row["selected_program_sha256"],
                "application_exponents_mapped_from_isolated_e8m0_codes": list(per_region_pair),
                "isolated_code_domain": isolated_code_domain,
                "isolated_bf16_to_fp8_error_rms": audit_row["isolated_format_only_error_rms"],
                "candidates": candidates,
            }
        )
    report = {
        "schema": "merlin.pi05_global_projection_scale_candidates.v2",
        "scope": (
            "six_global_and_one_isolated_code_mapped_f32_to_e4m3_format_only_policies; "
            "isolated_code_domain_audit; no compiled_alt_or_device_run"
        ),
        "compiled_application_manifest_sha256": sha(app_raw),
        "projection_fixture_sha256": sha(projection_raw),
        "application_input_fixture_sha256": sha(source_raw),
        "selected_audit_sha256": sha(audit_raw),
        "global_pairs": [list(pair) for pair in GLOBAL_PAIRS],
        "rows": rows,
        "alternative_scales_compiled_or_measured": False,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "projections": len(rows),
                "global_pairs": len(GLOBAL_PAIRS),
                "max_selected_to_mapped_isolated_ratio": max(
                    row["candidates"][0]["format_only_error_rms"] / row["candidates"][-1]["format_only_error_rms"]
                    for row in rows
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
