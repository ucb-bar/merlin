#!/usr/bin/env python3
"""Compile one-factor-at-a-time GEMM shape ablations around repeated model layers.

This records compiler acceptance, program extent, and launch/memory plans. It
does not measure NPU, RTL, host dispatch, or full-layer cycles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from sweep_shapes import _compile_case, shape_cases

SPEC = Path(__file__).with_name("shape_contracts.json")
AXES = ("M", "N", "K")
ANCHORS = (
    (
        "gemma_decode_gate",
        (1, 9216, 2304),
        {"M": (1, 31, 32, 33, 50), "N": (9215, 9216, 9217), "K": (2303, 2304, 2305)},
    ),
    (
        "pi05_expert_gate",
        (50, 4096, 1024),
        {"M": (49, 50, 51, 63, 64, 65), "N": (4095, 4096, 4097), "K": (1023, 1024, 1025)},
    ),
    (
        "pi05_vision_projection",
        (256, 1152, 1152),
        {"M": (255, 256, 257), "N": (1151, 1152, 1153), "K": (1151, 1152, 1153)},
    ),
    (
        "pi05_prefix_gate",
        (968, 16384, 2048),
        {"M": (967, 968, 969), "N": (16383, 16384, 16385), "K": (2047, 2048, 2049)},
    ),
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases(demand: dict) -> list[dict]:
    model_shapes = {tuple(row["shape"]): row for row in shape_cases(demand, 0) if row["origin"] == "source_derived"}
    result = []
    for name, anchor, options in ANCHORS:
        if anchor not in model_shapes:
            raise ValueError(f"ablation anchor is not in the pinned model: {name}")
        result.append(
            {
                "shape": list(anchor),
                "anchor": name,
                "axis": "baseline",
                "value": None,
                "origin": "model_shape",
                "model_calls": model_shapes[anchor]["calls"],
                "calls": 0,
                "weighted_flops": 0,
                "source_roles": model_shapes[anchor]["source_roles"],
            }
        )
        for axis in AXES:
            index = AXES.index(axis)
            if anchor[index] not in options[axis] or any(value <= 0 for value in options[axis]):
                raise ValueError(f"ablation axis lacks positive anchor value: {name}/{axis}")
            for value in options[axis]:
                if value == anchor[index]:
                    continue
                shape = list(anchor)
                shape[index] = value
                result.append(
                    {
                        "shape": shape,
                        "anchor": name,
                        "axis": axis,
                        "value": value,
                        "origin": "one_axis_variant",
                        "model_calls": 0,
                        "calls": 0,
                        "weighted_flops": 0,
                        "source_roles": model_shapes[anchor]["source_roles"],
                    }
                )
    return result


def render(report: dict) -> str:
    lines = [
        "# Atlas GEMM shape ablation",
        "",
        "One factor changes at a time around four repeated model shapes. All requests use",
        "FP8 E4M3 A and W, BF16 output, and the same diagnostic Atlas route.",
        "Compile time is local wall time for one case; it is not chip latency.",
        "Device launches are a compiler plan, not measured model cycles.",
        "",
        f"Source contract: `{report['source_contract_sha256']}`. Atlas: `{report['atlas_commit']}`.",
        "",
        "| Layer anchor | Axis | M | N | K | Status | Compile ms | Program B | Footprint B/launch | Launches/call |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |",
    ]
    for row in report["cases"]:
        m, n, k = row["shape"]
        programs = ",".join(str(value) for value in row.get("program_bytes", [])) or "—"
        lines.append(
            f"| {row['anchor']} | {row['axis']} | {m} | {n} | {k} | {row['status']} | "
            f"{row['compile_ms']} | {programs} | {row.get('per_launch_footprint_bytes', '—')} | "
            f"{row.get('launch_count', '—')} |"
        )
    failures = [row for row in report["cases"] if row["status"] != "compiled_diagnostic"]
    lines.extend(["", "## Refusals", ""])
    lines.extend(f"- {row['anchor']} {row['axis']}={row['value']}: {row['diagnostic']}" for row in failures)
    if not failures:
        lines.append("None.")
    lines.extend(["", "No NPU, RTL, host-dispatch, or full-layer timing is claimed.", ""])
    return "\n".join(lines)


def main() -> None:
    from merlin.semantic_compiler.snapshot import open_native_snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demand", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output directory required")
    demand = json.loads(args.demand.read_text())
    if demand["source_contract_sha256"] != _sha(SPEC):
        parser.error("demand differs from the pinned source contract")
    atlas_commit = subprocess.run(
        ["git", "-C", str(args.atlas_source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    os.environ["ATLAS_OOT_BIN_DIR"] = str(args.atlas_bin.resolve())
    snapshot = open_native_snapshot(args.snapshot)
    args.out.mkdir(parents=True)
    cases_dir = args.out / "cases"
    cases_dir.mkdir()
    results = [
        _compile_case(case, index, snapshot=snapshot, atlas_source=args.atlas_source, out=cases_dir)
        for index, case in enumerate(cases(demand))
    ]
    for row in results:
        if "artifact" in row:
            row["artifact"] = "cases/" + row["artifact"]
    report = {
        "schema": "merlin.atlas_gemm_shape_ablation.v1",
        "source_contract_sha256": demand["source_contract_sha256"],
        "atlas_commit": atlas_commit,
        "atlas_opt_sha256": _sha(args.atlas_bin / "atlas-opt"),
        "atlas_emit_sha256": _sha(args.atlas_bin / "atlas-emit"),
        "snapshot_manifest_sha256": _sha(args.snapshot / "manifest.json"),
        "scope": "diagnostic_compiler_shape_ablation_no_chip_execution",
        "operand_contract": "FP8 E4M3 A/W, BF16 output, diagnostic MXU route",
        "cases": results,
    }
    (args.out / "ablation.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (args.out / "ablation.md").write_text(render(report))
    print(f"wrote {args.out / 'ablation.json'} and {args.out / 'ablation.md'}")


if __name__ == "__main__":
    main()
