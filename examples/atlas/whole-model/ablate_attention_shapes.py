#!/usr/bin/env python3
"""Compile one-factor attention-score matrix-body shape variations.

These bodies exclude scaling, masks, softcap, softmax, value application,
quantization, and dispatch. Acceptance is not full-attention support.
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
AXES = ("M", "N", "K")
ANCHORS = (
    (
        "gemma_decode_score",
        (1, 160, 256),
        {"M": (1, 31, 32, 33), "N": (159, 160, 161), "K": (255, 256, 257)},
    ),
    (
        "pi05_expert_score",
        (50, 1018, 256),
        {"M": (49, 50, 51, 63, 64, 65), "N": (1017, 1018, 1019, 1023, 1024, 1025), "K": (255, 256, 257)},
    ),
    (
        "pi05_vision_score",
        (256, 256, 72),
        {"M": (255, 256, 257), "N": (255, 256, 257), "K": (71, 72, 73)},
    ),
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases(observed: dict) -> list[dict]:
    anchors = {
        tuple(row["shape"]): row
        for row in observed["matrix_bodies"]
        if row["kind"] == "score" and row["origin"] == "observed_attention_body"
    }
    result = []
    for name, anchor, options in ANCHORS:
        if anchor not in anchors:
            raise ValueError(f"attention anchor absent from observed export: {name}")
        source = anchors[anchor]
        for axis in ("baseline", *AXES):
            for value in (None,) if axis == "baseline" else options[axis]:
                if axis != "baseline" and value == anchor[AXES.index(axis)]:
                    continue
                shape = list(anchor)
                if axis != "baseline":
                    shape[AXES.index(axis)] = value
                result.append(
                    {
                        "anchor": name,
                        "axis": axis,
                        "value": value,
                        "kind": "score",
                        "shape": shape,
                        "origin": "model_shape" if axis == "baseline" else "one_axis_variant",
                        "model_calls": source["calls"] if axis == "baseline" else 0,
                        "calls": 0,
                        "weighted_flops": 0,
                        "source_roles": source["source_roles"],
                    }
                )
    return result


def render(report: dict) -> str:
    lines = [
        "# Atlas attention-score shape ablation",
        "",
        "Diagnostic Q·Kᵀ matrix bodies only; no complete attention execution or chip timing.",
        "The M/N/K dimensions are query tokens, key tokens, and head depth.",
        "All use FP8 E4M3 operands and BF16 output.",
        "",
        "| Anchor | Axis | M | N | K | Status | Program B | Footprint B/launch | Launches/call |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in report["cases"]:
        m, n, k = row["shape"]
        program = ",".join(str(x) for x in row.get("program_bytes", [])) or "—"
        lines.append(
            f"| {row['anchor']} | {row['axis']} | {m} | {n} | {k} | {row['status']} | "
            f"{program} | {row.get('per_launch_footprint_bytes', '—')} | {row.get('launch_count', '—')} |"
        )
    failures = [row for row in report["cases"] if row["status"] != "compiled_diagnostic"]
    lines.extend(["", "## Refusals", ""])
    lines.extend(f"- {row['anchor']} {row['axis']}={row['value']}: {row['diagnostic']}" for row in failures)
    if not failures:
        lines.append("None.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    from merlin.semantic_compiler.snapshot import open_native_snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed-sweep", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output directory required")
    observed = json.loads(args.observed_sweep.read_text())
    if observed["source_contract_sha256"] != _sha(SPEC):
        parser.error("observed attention differs from the pinned source contract")
    atlas_commit = subprocess.run(
        ["git", "-C", str(args.atlas_source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if atlas_commit != observed["atlas_commit"]:
        parser.error("Atlas source commit differs from observed attention sweep")
    os.environ["ATLAS_OOT_BIN_DIR"] = str(args.atlas_bin.resolve())
    snapshot = open_native_snapshot(args.snapshot)
    args.out.mkdir(parents=True)
    cases_dir = args.out / "cases"
    cases_dir.mkdir()
    results = [
        _compile_case(case, index, snapshot=snapshot, atlas_source=args.atlas_source, out=cases_dir)
        for index, case in enumerate(cases(observed))
    ]
    for row in results:
        if "artifact" in row:
            row["artifact"] = "cases/" + row["artifact"]
    report = {
        "schema": "merlin.atlas_attention_score_shape_ablation.v1",
        "source_contract_sha256": observed["source_contract_sha256"],
        "observed_sweep_sha256": _sha(args.observed_sweep),
        "atlas_commit": atlas_commit,
        "atlas_opt_sha256": _sha(args.atlas_bin / "atlas-opt"),
        "atlas_emit_sha256": _sha(args.atlas_bin / "atlas-emit"),
        "snapshot_manifest_sha256": _sha(args.snapshot / "manifest.json"),
        "scope": "attention_score_matrix_body_compiler_ablation_no_chip_execution",
        "cases": results,
    }
    (args.out / "ablation.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (args.out / "ablation.md").write_text(render(report))
    print(f"wrote {args.out / 'ablation.json'} and {args.out / 'ablation.md'}")


if __name__ == "__main__":
    main()
