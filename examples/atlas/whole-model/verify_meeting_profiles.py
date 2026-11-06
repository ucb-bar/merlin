#!/usr/bin/env python3
"""Verify the measured meeting receipts against their compiled programs and RTL fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from verify_complete_projection_receipt import CURVE_SHA256, MODEL_REVISION, check_receipt

COMPLETE = {
    "gemma-decode-complete-v4": "shape-sweep-postfrontend-v4/cases/case-011",
    "pi05-expert-complete-v4": "shape-sweep-postfrontend-v4/cases/case-007",
    "pi05-expert-m63-complete-v1": "gemm-ablation-v1/cases/case-012",
    "pi05-expert-m64-complete-v1": "gemm-ablation-v1/cases/case-013",
    "pi05-expert-m65-complete-v1": "gemm-ablation-v1/cases/case-014",
    "pi05-expert-n4095-complete-v1": "gemm-ablation-v1/cases/case-015",
    "pi05-expert-n4097-complete-v1": "gemm-ablation-v1/cases/case-016",
    "pi05-expert-k1023-complete-v1": "gemm-ablation-v1/cases/case-017",
    "pi05-expert-k1025-complete-v2": "gemm-ablation-v1/cases/case-018",
    "pi05-expert-score-complete-v2": "attention-ablation-v1/cases/case-008",
}
GEMMA_SCORE = "gemma-decode-score-body-v1"
GEMMA_SCORE_COMPILED = "attention-ablation-v1/cases/case-000"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root: Path) -> dict:
    checked = []
    for name, compiled_relative in COMPLETE.items():
        receipt = root / f"{name}.json"
        compiled = root / compiled_relative
        fixture = root / f"{name}-rtl-fixture"
        result = check_receipt(receipt, compiled, fixture)
        data = json.loads(receipt.read_text())
        checked.append(
            {
                "name": name,
                "receipt_sha256": digest(receipt),
                "compiled_program_sha256": result["program_sha256"],
                "source_shape": result["source_shape"],
                "model_cycles": result["samples"],
                "relative_spread": result["relative_spread"],
                "verification": "independent_complete_receipt_and_fixture",
                "rtl_status": data["rtl_status"],
            }
        )
    body_path = root / f"{GEMMA_SCORE}.json"
    body = json.loads(body_path.read_text())
    compiled = root / GEMMA_SCORE_COMPILED
    program_sha = digest(compiled / "program.bin")
    if (
        body["program_sha256"] != program_sha
        or body["source_shape"] != [1, 160, 256]
        or body["probe_scope"] != "whole_shape_nonstreamed"
        or body["correctness"] != "passed"
        or len(body["device_cycles"]) != 2
        or body["model_revision"] != MODEL_REVISION
        or body["memory_contract"]["backend_class"] != "CurveMemoryBackend"
        or body["memory_contract"]["curve_sha256"] != CURVE_SHA256
        or body["memory_contract"]["numerics"] != "rtl"
    ):
        raise ValueError("Gemma score body report differs from compiled or model contract")
    checked.append(
        {
            "name": GEMMA_SCORE,
            "receipt_sha256": digest(body_path),
            "compiled_program_sha256": program_sha,
            "source_shape": body["source_shape"],
            "model_cycles": body["device_cycles"],
            "relative_spread": (max(body["device_cycles"]) - min(body["device_cycles"])) / min(body["device_cycles"]),
            "verification": "body_profiler_exact_output_and_guard_checks; program_and_contract_cross_check",
            "rtl_status": "unverified",
        }
    )
    return {
        "schema": "merlin.atlas_meeting_profile_verification.v1",
        "model_revision": MODEL_REVISION,
        "memory_curve_sha256": CURVE_SHA256,
        "complete_receipts_independently_verified": len(COMPLETE),
        "score_bodies_checked": 2,
        "rtl_cycles_measured": False,
        "results": checked,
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
