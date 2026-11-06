#!/usr/bin/env python3
"""Compile the π₀.₅ patch convolution's flattened matrix body and nearby axes.

This excludes im2col, bias, source f32→E4M3 conversion, host work, and the
complete convolution. It is a diagnostic matrix-body factor study only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from sweep_shapes import _compile_case

SPEC = Path(__file__).with_name("shape_contracts.json")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_matrix_shape(demand: dict) -> tuple[int, int, int]:
    rows = [row for row in demand["rows"] if row["phase"] == "pi05/prefix" and row["family"] == "conv_patch"]
    if len(rows) != 1 or rows[0]["calls"] != 3:
        raise ValueError("expected three pinned π₀.₅ patch convolutions")
    g = rows[0]["geometry"]
    if (
        g["batch"] != 1
        or g["input_height"] != 224
        or g["input_width"] != 224
        or g["kernel"] != [14, 14]
        or g["stride"] != [14, 14]
        or g["output_height"] != 16
        or g["output_width"] != 16
        or g["input_channels"] != 3
        or g["output_channels"] != 1152
    ):
        raise ValueError("π₀.₅ patch-convolution source geometry changed")
    return (
        g["batch"] * g["output_height"] * g["output_width"],
        g["output_channels"],
        (g["input_channels"] * g["kernel"][0] * g["kernel"][1]),
    )


def cases(shape: tuple[int, int, int]) -> list[dict]:
    result = []
    options = (
        ("baseline", None, "source_shape"),
        ("M", 225, "210x210 image at 14x14 nonoverlapping patches"),
        ("M", 255, "local flattened-matrix boundary; not a square image"),
        ("M", 257, "local flattened-matrix boundary; not a square image"),
        ("M", 289, "238x238 image at 14x14 nonoverlapping patches"),
        ("N", 768, "768 output channels"),
        ("N", 1151, "local output-channel boundary"),
        ("N", 1153, "local output-channel boundary"),
        ("N", 1280, "1280 output channels"),
        ("K", 392, "2 input channels at 14x14 patch size"),
        ("K", 587, "local flattened-reduction boundary; not a channel-product shape"),
        ("K", 589, "local flattened-reduction boundary; not a channel-product shape"),
        ("K", 784, "4 input channels at 14x14 patch size"),
    )
    for axis, value, factor in options:
        candidate = list(shape)
        if value is not None:
            candidate["MNK".index(axis)] = value
        result.append(
            {
                "shape": candidate,
                "anchor": "pi05_siglip_patch_conv_flattened_matrix",
                "axis": axis,
                "value": value,
                "origin": "source_conv_flattened_matrix" if value is None else "one_axis_diagnostic_variant",
                "factor": factor,
                "model_calls": 3 if value is None else 0,
                "calls": 0,
                "weighted_flops": 0,
                "source_roles": ["pi05/prefix:SigLIP patch embed"],
            }
        )
    return result


def main() -> None:
    from merlin.semantic_compiler.snapshot import open_native_snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demand", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--atlas-source", required=True, type=Path)
    parser.add_argument("--atlas-bin", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output directory required")
    demand = json.loads(args.demand.read_text())
    if demand["source_contract_sha256"] != digest(SPEC):
        parser.error("demand differs from the pinned model source contract")
    shape = source_matrix_shape(demand)
    os.environ["ATLAS_OOT_BIN_DIR"] = str(args.atlas_bin.resolve())
    revision = subprocess.run(
        ["git", "-C", str(args.atlas_source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    snapshot = open_native_snapshot(args.snapshot)
    args.out.mkdir(parents=True)
    cases_dir = args.out / "cases"
    cases_dir.mkdir()
    results = [
        _compile_case(case, index, snapshot=snapshot, atlas_source=args.atlas_source, out=cases_dir)
        for index, case in enumerate(cases(shape))
    ]
    for row in results:
        if "artifact" in row:
            row["artifact"] = "cases/" + row["artifact"]
    report = {
        "schema": "merlin.pi05_patch_conv_matrix_ablation.v1",
        "source_contract_sha256": demand["source_contract_sha256"],
        "atlas_commit": revision,
        "atlas_opt_sha256": digest(args.atlas_bin / "atlas-opt"),
        "atlas_emit_sha256": digest(args.atlas_bin / "atlas-emit"),
        "snapshot_manifest_sha256": digest(args.snapshot / "manifest.json"),
        "source_conv_shape": [1, 3, 224, 224, 1152, 14, 14, 16, 16],
        "flattened_matrix_shape": list(shape),
        "scope": "flattened E4M3 matrix body only; excludes im2col, bias, source conversion, complete conv",
        "cases": results,
    }
    (args.out / "ablation.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"shape": shape, "statuses": [case["status"] for case in results]}))


if __name__ == "__main__":
    main()
