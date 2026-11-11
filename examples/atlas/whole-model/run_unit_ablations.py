#!/usr/bin/env python3
"""Compile and optionally profile independent Atlas MXU0 size ablations.

This is a diagnostic, DRAM-backed npu_model experiment. It deliberately does
not submit the generated DMA programs to the VMEM-only board bringup path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from sweep_shapes import run as compile_sweep

SCHEMA = "merlin.atlas_unit_ablation.v1"
VMEM_BYTES = 0x180000
IMEM_BYTES = 0x20000
PRACTICAL_IMAGE_BYTES = 0x10000


def cases() -> list[dict]:
    """One-axis tile-boundary and reduction sweeps with identical work classes."""
    dimensions = [(32, 32, k) for k in (32, 64, 128, 256)]
    dimensions += [(m, 32, 32) for m in (16, 31, 33, 64, 65)]
    dimensions += [(32, n, 32) for n in (16, 31, 33, 64, 65)]
    return [
        {
            "shape": list(shape),
            "origin": "independent_unit_ablation",
            "calls": 1,
            "weighted_flops": 2 * shape[0] * shape[1] * shape[2],
            "source_roles": ["mxu0_tile_boundary"],
        }
        for shape in dimensions
    ]


def demand(selected: list[dict]) -> dict:
    rows = [
        {
            "family": "gemm",
            "phase": "unit_ablation",
            "role": f"mxu0_{m}x{n}x{k}",
            "geometry": {"M": m, "N": n, "K": k},
            "calls": 1,
            "flops": 2 * m * n * k,
        }
        for m, n, k in (row["shape"] for row in selected)
    ]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return {"schema": "merlin.atlas_shape_demand.v1", "source_contract_sha256": digest, "rows": rows}


def admission(compiled: dict) -> dict:
    if compiled["status"] != "compiled_diagnostic":
        return {"status": "compiler_refusal", "reason": compiled.get("diagnostic")}
    images = compiled["program_bytes"]
    footprint = compiled["per_launch_footprint_bytes"]
    return {
        "status": "model_candidate",
        "board_status": "requires_vmem_resident_lowering",
        "model_uses_dram_dma": True,
        "image_below_practical_limit": all(size <= PRACTICAL_IMAGE_BYTES for size in images),
        "image_below_physical_limit": all(size <= IMEM_BYTES for size in images),
        "footprint_below_vmem_limit": footprint <= VMEM_BYTES,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--model-root", type=Path, help="enable numerical npu_model profiling")
    parser.add_argument("--model-git-dir", type=Path)
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    if args.max_cases < 0 or args.repetitions < 1:
        parser.error("max-cases must be nonnegative; repetitions must be positive")
    if bool(args.model_root) != bool(args.model_git_dir):
        parser.error("model-root and model-git-dir must be supplied together")
    selected = cases()[: args.max_cases or None]
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source = demand(selected)
    (root / "demand.json").write_text(json.dumps(source, indent=2) + "\n")
    compiled = compile_sweep(
        source,
        atlas_source=args.atlas_source.resolve(),
        atlas_bin=args.atlas_bin.resolve(),
        out=root / "compile",
        max_shapes=0,
        explicit_cases=selected,
    )
    by_shape = {tuple(row["shape"]): row for row in compiled["cases"]}
    records = []
    for index, case in enumerate(selected):
        row = by_shape[tuple(case["shape"])]
        decision = admission(row)
        record = {"shape": case["shape"], "compile": row, "admission": decision, "profile_status": "not_requested"}
        if args.model_root and decision["status"] == "model_candidate" and row["launch_count"] == 1:
            artifact = root / "compile" / "cases" / row["artifact"].split("/")[-1]
            output = root / f"profile-{index:03d}.json"
            command = [
                sys.executable,
                str(Path(__file__).with_name("profile_complete_projection.py")),
                "--compiled",
                str(artifact),
                "--out",
                str(output),
                "--fixture-name",
                f"ablation-{index:03d}",
                "--atlas-mlir-root",
                str(args.atlas_source.resolve()),
                "--merlin-root",
                str(Path(__file__).resolve().parents[3]),
                "--model-root",
                str(args.model_root.resolve()),
                "--model-git-dir",
                str(args.model_git_dir.resolve()),
                "--repetitions",
                str(args.repetitions),
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            (root / f"profile-{index:03d}.log").write_text(result.stdout + result.stderr)
            record["profile_status"] = "passed" if result.returncode == 0 else "failed"
            if result.returncode == 0:
                record["profile_receipt"] = output.name
            else:
                record["profile_error_log"] = f"profile-{index:03d}.log"
        elif args.model_root:
            record["profile_status"] = "not_single_image_or_refused"
        records.append(record)
    receipt = {
        "schema": SCHEMA,
        "execution_tier": "compiler_and_optional_npu_model_only",
        "board_runs": 0,
        "model_per_unit_busy_source": "profile_complete_projection.py",
        "cases": records,
    }
    (root / "ablation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                "cases": len(records),
                "profiled": sum(r["profile_status"] == "passed" for r in records),
                "receipt": str(root / "ablation.json"),
            }
        )
    )
    if any(row["profile_status"] == "failed" for row in records):
        raise SystemExit("one or more model profiles failed; inspect per-case logs")


if __name__ == "__main__":
    main()
