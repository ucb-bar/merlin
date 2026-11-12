#!/usr/bin/env python3
"""Bind every measured score-body sweep receipt to its compiled program."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from verify_complete_projection_receipt import CURVE_SHA256, MODEL_REVISION, check_receipt

CASES = {
    0: "gemma-decode-score-body-v1",
    1: "gemma-score-m31-profile-v1",
    **{i: f"attention-score-case-{i:03d}-profile-v1" for i in (2, 3, 4, 5, 6, 7)},
    8: "pi05-expert-score-complete-v2",
    **{i: f"pi05-score-case-{i:03d}-profile-v2" for i in (9, 13, 17, 18, 19, 20)},
    **{i: f"attention-score-case-{i:03d}-profile-v1" for i in (21, 26, 27)},
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root: Path) -> dict:
    ablation = json.loads((root / "attention-ablation-v1/ablation.json").read_text())
    results = []
    for index, stem in CASES.items():
        compiled = root / f"attention-ablation-v1/cases/case-{index:03d}"
        receipt = root / f"{stem}.json"
        profile = json.loads(receipt.read_text())
        case = ablation["cases"][index]
        if (
            profile["program_sha256"] != digest(compiled / "program.bin")
            or profile["program_sha256"] not in case["binary_sha256"]
            or profile["source_shape"] != case["shape"]
            or profile["model_revision"] != MODEL_REVISION
            or profile["memory_contract"]["curve_sha256"] != CURVE_SHA256
            or profile["memory_contract"]["numerics"] != "rtl"
        ):
            raise ValueError(f"{stem} differs from the pinned compiler or model contract")
        if "samples" in profile:
            result = check_receipt(receipt, compiled, root / f"{stem}-rtl-fixture")
            cycles = result["samples"]
            method = "independent_complete_receipt_and_fixture"
        else:
            cycles = profile["device_cycles"]
            if (
                profile["probe_scope"] != "whole_shape_nonstreamed"
                or profile["correctness"] != "passed"
                or profile["memory_contract"]["backend_class"] != "CurveMemoryBackend"
            ):
                raise ValueError(f"{stem} lacks exact nonstreamed score-body checks")
            method = "body_profiler_exact_output_and_guard_checks; program_and_contract_cross_check"
        if len(cycles) != 2 or cycles[0] != cycles[1]:
            raise ValueError(f"{stem} lacks repeatable model cycles")
        results.append(
            {
                "case": f"case-{index:03d}",
                "name": stem,
                "receipt_sha256": digest(receipt),
                "program_sha256": profile["program_sha256"],
                "source_shape": profile["source_shape"],
                "model_cycles": cycles,
                "verification": method,
                "rtl_status": profile.get("rtl_status", "unverified"),
            }
        )
    return {
        "schema": "merlin.atlas_attention_sweep_verification.v1",
        "model_revision": MODEL_REVISION,
        "memory_curve_sha256": CURVE_SHA256,
        "measured_score_shapes": len(results),
        "independent_complete_receipts": sum("independent" in row["verification"] for row in results),
        "rtl_cycles_measured": False,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output path required")
    report = verify(args.evidence_root)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))


if __name__ == "__main__":
    main()
