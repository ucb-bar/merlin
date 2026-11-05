#!/usr/bin/env python3
"""Summarize pinned model decomposition and the current shape sweep boundary."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

PHASES = ("gemma/prefill", "gemma/decode", "pi05/host", "pi05/prefix", "pi05/denoise_step")
SPEC = Path(__file__).with_name("shape_contracts.json")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unique(values) -> list:
    return sorted(set(values))


def build(demand: dict, observed: dict[str, dict], gemm: dict, attention: dict) -> dict:
    contract = _digest(SPEC)
    if demand["source_contract_sha256"] != contract:
        raise ValueError("structural demand differs from pinned contract")
    if any(report["source_contract_sha256"] != contract for report in observed.values()):
        raise ValueError("observed export differs from pinned contract")
    if gemm["demand_source_contract_sha256"] != contract or attention["source_contract_sha256"] != contract:
        raise ValueError("compiler sweep differs from pinned contract")

    cells = defaultdict(
        lambda: {
            "calls": 0,
            "shapes": set(),
            "dtypes": set(),
            "known_flops": 0,
            "known_logical_bytes": 0,
            "unknown_flop_calls": 0,
            "unknown_byte_calls": 0,
        }
    )
    for row in demand["rows"]:
        cell = cells[(row["family"], row["phase"])]
        cell["calls"] += row["calls"]
        cell["shapes"].add(json.dumps(row["geometry"], sort_keys=True, separators=(",", ":")))
        cell["dtypes"].add(row["source_dtype"])
        cell["known_flops"] += row["flops"] or 0
        cell["known_logical_bytes"] += row["source_logical_bytes"] or 0
        cell["unknown_flop_calls"] += row["calls"] if row["flops"] is None else 0
        cell["unknown_byte_calls"] += row["calls"] if row["source_logical_bytes"] is None else 0
    matrix = []
    for family in sorted({key[0] for key in cells}):
        matrix.append(
            {
                "family": family,
                "phases": {
                    phase: {
                        "calls": cells[(family, phase)]["calls"],
                        "distinct_geometries": len(cells[(family, phase)]["shapes"]),
                        "source_dtypes": sorted(cells[(family, phase)]["dtypes"]),
                        "known_flops": cells[(family, phase)]["known_flops"],
                        "known_logical_bytes": cells[(family, phase)]["known_logical_bytes"],
                        "unknown_flop_calls": cells[(family, phase)]["unknown_flop_calls"],
                        "unknown_byte_calls": cells[(family, phase)]["unknown_byte_calls"],
                    }
                    for phase in PHASES
                },
            }
        )

    observed_summary = {
        name: {
            "operator_calls": len(report["nodes"]),
            "grouped_signatures": len(report["groups"]),
            "gemm_calls": sum(row["family"] == "gemm" for row in report["nodes"]),
            "conv_calls": sum(row["family"] == "conv" for row in report["nodes"]),
            "attention_score_calls": sum(row["family"] == "attention_score_matmul" for row in report["nodes"]),
            "attention_value_calls": sum(row["family"] == "attention_value_matmul" for row in report["nodes"]),
        }
        for name, report in observed.items()
    }
    gemm_source = [row for row in gemm["cases"] if row["origin"] == "source_derived"]
    gemm_boundary = [row for row in gemm["cases"] if row["origin"] != "source_derived"]
    matrix_observed = [row for row in attention["matrix_bodies"] if row["calls"] > 0]
    matrix_boundary = [row for row in attention["matrix_bodies"] if row["calls"] == 0]
    return {
        "schema": "merlin.atlas_model_shape_coverage_matrix.v1",
        "source_contract_sha256": contract,
        "phases": list(PHASES),
        "structural_rows": len(demand["rows"]),
        "family_matrix": matrix,
        "observed_fx": observed_summary,
        "compiler_cases": {
            "gemm_source_derived": len(gemm_source),
            "gemm_tile_boundary": len(gemm_boundary),
            "gemm_statuses": sorted({row["status"] for row in gemm["cases"]}),
            "attention_matrix_observed": len(matrix_observed),
            "attention_matrix_boundary": len(matrix_boundary),
            "attention_matrix_statuses": sorted({row["status"] for row in attention["matrix_bodies"]}),
            "softmax_row_bodies": len(attention["softmax_rows"]),
            "patch_convolution": attention["patch_convolution"]["status"],
        },
        "tested_axes": {
            "gemm_source_derived": {
                "M": _unique(row["shape"][0] for row in gemm_source),
                "N": _unique(row["shape"][1] for row in gemm_source),
                "K": _unique(row["shape"][2] for row in gemm_source),
            },
            "gemm_tile_boundary_shapes": [row["shape"] for row in gemm_boundary],
            "attention_matrix_observed": {
                "query_tokens": _unique(row["shape"][0] for row in matrix_observed if row["kind"] == "score"),
                "key_tokens": _unique(row["shape"][1] for row in matrix_observed if row["kind"] == "score"),
                "head_dim": _unique(row["shape"][2] for row in matrix_observed if row["kind"] == "score"),
            },
            "attention_matrix_boundary_shapes": [row["shape"] for row in matrix_boundary],
            "patch_convolution_observed": attention["patch_convolution"]["geometry"],
        },
        "size_distribution": {
            "gemm_by_calls": [
                {key: row[key] for key in ("shape", "calls", "weighted_flops", "source_roles")}
                for row in sorted(gemm_source, key=lambda row: (-row["calls"], row["shape"]))[:8]
            ],
            "gemm_by_weighted_flops": [
                {key: row[key] for key in ("shape", "calls", "weighted_flops", "source_roles")}
                for row in sorted(gemm_source, key=lambda row: (-row["weighted_flops"], row["shape"]))[:8]
            ],
            "attention_matrix_by_calls": [
                {key: row[key] for key in ("kind", "shape", "calls", "weighted_flops")}
                for row in sorted(matrix_observed, key=lambda row: (-row["calls"], row["shape"]))[:8]
            ],
        },
        "ablation_status": "observed_shapes_and_selected_boundaries_only",
        "not_yet_ablated": [
            "GEMM cross-axis M/N/K size grid beyond two tile boundaries",
            "Full attention including scale, mask, softcap, and format conversion across sequence/head axes",
            "Convolution channel/kernel/stride/batch axes beyond the one observed patch shape",
            "Norm, activation, and fusion shapes as complete Atlas operators",
        ],
    }


def render(report: dict) -> str:
    lines = [
        "# Atlas model decomposition and shape coverage",
        "",
        f"Pinned source contract: `{report['source_contract_sha256']}`. "
        f"Structural family/phase rows: {report['structural_rows']}.",
        "Counts and FLOPs in the family matrix are source-derived workload estimates; "
        "the FX table counts calls in one exported graph. They are not runtime measurements.",
        "",
        "| Family | Gemma prefill | Gemma decode (32 steps) | pi0.5 host | pi0.5 prefix | pi0.5 denoise (10 steps) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["family_matrix"]:
        counts = [str(row["phases"][phase]["calls"]) for phase in PHASES]
        lines.append(f"| `{row['family']}` | " + " | ".join(counts) + " |")
    lines.extend(
        [
            "",
            "## Observed PyTorch export",
            "",
            "| Graph | Operator calls | Grouped signatures | GEMM | Conv | Attention score/value |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, row in report["observed_fx"].items():
        lines.append(
            f"| {name} | {row['operator_calls']} | {row['grouped_signatures']} | {row['gemm_calls']} | "
            f"{row['conv_calls']} | {row['attention_score_calls']}/{row['attention_value_calls']} |"
        )
    lines.extend(
        [
            "",
            "## Most repeated and largest GEMM geometries",
            "",
            "| Rank | M,N,K | Calls | Weighted FLOPs |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for index, row in enumerate(report["size_distribution"]["gemm_by_calls"], 1):
        lines.append(f"| calls #{index} | {row['shape']} | {row['calls']} | {row['weighted_flops']} |")
    for index, row in enumerate(report["size_distribution"]["gemm_by_weighted_flops"], 1):
        lines.append(f"| FLOPs #{index} | {row['shape']} | {row['calls']} | {row['weighted_flops']} |")
    cases = report["compiler_cases"]
    axes = report["tested_axes"]
    lines.extend(
        [
            "",
            "## Compiled shape cases",
            "",
            f"- GEMM: {cases['gemm_source_derived']} source-derived model geometries plus "
            f"{cases['gemm_tile_boundary']} "
            f"tile-boundary cases; statuses `{cases['gemm_statuses']}`.",
            f"- Attention: {cases['attention_matrix_observed']} observed matrix-body geometries plus "
            f"{cases['attention_matrix_boundary']} boundary cases; {cases['softmax_row_bodies']} "
            "unmasked BF16 softmax-row bodies. These are partial attention bodies.",
            f"- Patch convolution: one observed geometry, `{cases['patch_convolution']}`.",
            f"- Source-derived GEMM axis values: M={axes['gemm_source_derived']['M']}, "
            f"N={axes['gemm_source_derived']['N']}, K={axes['gemm_source_derived']['K']}.",
            f"- Observed attention score axes: {axes['attention_matrix_observed']}.",
            "",
            "## Missing size ablations",
            "",
        ]
    )
    lines.extend(f"- {item}." for item in report["not_yet_ablated"])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demand", type=Path, required=True)
    parser.add_argument("--gemma-prefill", type=Path, required=True)
    parser.add_argument("--gemma-decode", type=Path, required=True)
    parser.add_argument("--pi05", type=Path, required=True)
    parser.add_argument("--gemm-sweep", type=Path, required=True)
    parser.add_argument("--attention-sweep", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    markdown = args.out.with_suffix(".md")
    if args.out.exists() or markdown.exists():
        parser.error("fresh report paths required")
    observed = {
        "gemma_prefill": json.loads(args.gemma_prefill.read_text()),
        "gemma_decode": json.loads(args.gemma_decode.read_text()),
        "pi05": json.loads(args.pi05.read_text()),
    }
    report = build(
        json.loads(args.demand.read_text()),
        observed,
        json.loads(args.gemm_sweep.read_text()),
        json.loads(args.attention_sweep.read_text()),
    )
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    markdown.write_text(render(report))
    print(f"wrote {args.out} and {markdown}")


if __name__ == "__main__":
    main()
