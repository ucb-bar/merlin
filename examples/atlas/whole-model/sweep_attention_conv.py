#!/usr/bin/env python3
"""Probe observed attention matrix bodies, BF16 softmax rows, and patch convolution.

Each probe is a separate diagnostic source request. The matrix bodies omit
attention scaling, masks, softcaps, FP8 conversion and graph dispatch. The
softmax rows require the selected bounded BF16 input domain. A compile here
does not imply a full attention layer or convolution is executable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from sweep_shapes import _compile_case


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases(gemma_prefill: dict, gemma_decode: dict, pi05: dict) -> tuple[list[dict], list[dict], dict]:
    matrix = defaultdict(lambda: {"calls": 0, "source_roles": set()})
    rows = defaultdict(lambda: {"calls": 0, "source_roles": set()})
    for report in (gemma_prefill, gemma_decode, pi05):
        if report["schema"] == "merlin.atlas_observed_gemma_export.v1":
            phase = "gemma/" + report["phase"]
            factor = 32 if report["phase"] == "decode" else 1
        elif report["schema"] == "merlin.atlas_observed_pi05_export.v1":
            phase = None
            factor = None
        else:
            raise ValueError("unrecognized observed export schema")
        for node in report["nodes"]:
            family = node["family"]
            if family not in {"attention", "attention_score_matmul", "attention_value_matmul"}:
                continue
            observed_phase = node.get("phase", phase)
            repetitions = node.get("workload_repetitions", factor)
            geometry = node["geometry"]
            batch = geometry["batch"]
            heads = geometry.get("expanded_heads", geometry.get("query_heads"))
            query = geometry["query_tokens"]
            key = geometry["key_tokens"]
            depth = geometry["head_dim"]
            occurrence = repetitions * batch * heads
            role = f"{observed_phase}:{node['module_role']}"
            stages = (
                ("score", "value")
                if family == "attention"
                else (("score",) if family == "attention_score_matmul" else ("value",))
            )
            for stage in stages:
                shape = (query, key, depth) if stage == "score" else (query, depth, key)
                group = matrix[(stage, *shape)]
                group["calls"] += occurrence
                group["source_roles"].add(role)
            if "score" in stages:
                group = rows[key]
                group["calls"] += occurrence * query
                group["source_roles"].add(role)
    matrix_cases = [
        {
            "kind": stage,
            "shape": [m, n, k],
            "origin": "observed_attention_body",
            "calls": data["calls"],
            "weighted_flops": 2 * m * n * k * data["calls"],
            "source_roles": sorted(data["source_roles"]),
        }
        for (stage, m, n, k), data in matrix.items()
    ]
    matrix_cases.sort(key=lambda row: (-row["weighted_flops"], row["kind"], row["shape"]))
    for shape, stage in (((1, 129, 256), "score"), ((50, 1024, 256), "score")):
        matrix_cases.append(
            {
                "kind": stage,
                "shape": list(shape),
                "origin": "attention_tile_boundary",
                "calls": 0,
                "weighted_flops": 0,
                "source_roles": [],
            }
        )
    row_cases = [
        {"columns": columns, "calls": data["calls"], "source_roles": sorted(data["source_roles"])}
        for columns, data in rows.items()
    ]
    row_cases.sort(key=lambda row: (-row["calls"], row["columns"]))
    convolutions = [node for node in pi05["nodes"] if node["family"] == "conv"]
    if len(convolutions) != 3 or len({json.dumps(node["geometry"], sort_keys=True) for node in convolutions}) != 1:
        raise ValueError("expected three identical observed patch convolutions")
    return matrix_cases, row_cases, convolutions[0]["geometry"]


def _softmax_request(columns: int):
    from atlas_mlir_native.binding import TARGET_IDENTITY
    from atlas_mlir_native.row_softmax import SOFTMAX_DOMAIN, SOFTMAX_POLICY

    from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType

    shape = (1, columns)
    return KernelRequest(
        (
            SemanticNode(
                "scores",
                "input",
                (),
                TensorType(shape, "bf16", "raw-bit-pattern"),
                (("input_domain", SOFTMAX_DOMAIN),),
                "input",
            ),
            SemanticNode(
                "probabilities", "softmax", ("scores",), TensorType(shape, "bf16", SOFTMAX_POLICY), (("axis", 1),)
            ),
        ),
        ("probabilities",),
        ("external",),
        (("scores", "external"),),
        TARGET_IDENTITY,
        lowering_policy="diagnostic",
    )


def _compile_row(case: dict, index: int, *, snapshot, atlas_source: Path, out: Path) -> dict:
    from atlas_mlir_native.binding import AtlasNativeBinding

    from merlin.semantic_compiler.search import SearchLimits
    from merlin.semantic_compiler.target_binding import NativeCompilationError, verify_native_publication

    source = _softmax_request(case["columns"])
    destination = out / f"softmax-{index:03d}"
    started = time.perf_counter_ns()
    try:
        plan = AtlasNativeBinding.prepare_row_softmax(source)
        if len(plan.regions) != 1:
            raise NativeCompilationError("unsupported_semantics", "one-row source produced multiple regions")
        region = plan.regions[0]
        abi = AtlasNativeBinding.plan_boundary_abi(region.request)
        manifest = AtlasNativeBinding.compile(
            snapshot,
            region.request,
            fixed_inputs=abi["fixed_inputs"],
            fixed_outputs=tuple(abi["fixed_outputs"]),
            target_source=atlas_source,
            destination=destination,
            limits=SearchLimits(candidate_nodes=128),
        )
        verify_native_publication(
            destination,
            manifest,
            engine="merlin_native",
            request_digest=region.request.digest(),
            target_identity=source.target_identity,
        )
    except NativeCompilationError as error:
        return {
            **case,
            "status": error.status,
            "diagnostic": error.reason,
            "compile_ms": round((time.perf_counter_ns() - started) / 1_000_000, 3),
            "source_request_digest": source.digest(),
        }
    return {
        **case,
        "status": "compiled_unmasked_bounded_bf16_row_body",
        "compile_ms": round((time.perf_counter_ns() - started) / 1_000_000, 3),
        "source_request_digest": source.digest(),
        "selected_request_digest": region.request.digest(),
        "column_tiles": plan.column_tiles,
        "program_bytes": (destination / "program.bin").stat().st_size,
        "binary_sha256": manifest["binary_sha256"],
        "device_window_bytes": manifest["io_memory_bytes"],
        "numeric_status": "not_run",
        "artifact": destination.name,
    }


def _conv_request(geometry: dict):
    from atlas_mlir_native.binding import TARGET_IDENTITY

    from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType

    batch = geometry["batch"]
    channels = geometry["in_channels"]
    height, width = geometry["input_hw"]
    output_channels = geometry["out_channels"]
    out_h, out_w = geometry["output_hw"]
    kernel_h, kernel_w = geometry["kernel"]
    stride_h, stride_w = geometry["stride"]
    return KernelRequest(
        (
            SemanticNode(
                "image", "input", (), TensorType((batch, channels, height, width), "f32", "source-f32"), effect="input"
            ),
            SemanticNode(
                "weight",
                "input",
                (),
                TensorType((output_channels, channels, kernel_h, kernel_w), "f32", "source-f32"),
                effect="input",
            ),
            SemanticNode("bias", "input", (), TensorType((output_channels,), "f32", "source-f32"), effect="input"),
            SemanticNode(
                "output",
                "conv2d",
                ("image", "weight", "bias"),
                TensorType((batch, output_channels, out_h, out_w), "f32", "source-f32"),
                (("stride_h", stride_h), ("stride_w", stride_w), ("padding", "valid"), ("groups", 1)),
            ),
        ),
        ("output",),
        ("external",),
        (("image", "external"), ("weight", "external"), ("bias", "external")),
        TARGET_IDENTITY,
        lowering_policy="diagnostic",
    )


def _compile_conv(geometry: dict, *, snapshot, atlas_source: Path, out: Path) -> dict:
    from atlas_mlir_native.binding import AtlasNativeBinding

    from merlin.semantic_compiler.search import SearchLimits
    from merlin.semantic_compiler.target_binding import NativeCompilationError

    request = _conv_request(geometry)
    started = time.perf_counter_ns()
    try:
        AtlasNativeBinding.compile(
            snapshot,
            request,
            fixed_inputs={"image": 0, "weight": 1, "bias": 2},
            fixed_outputs=(3,),
            target_source=atlas_source,
            destination=out / "conv-patch",
            limits=SearchLimits(),
        )
    except NativeCompilationError as error:
        return {
            "geometry": geometry,
            "calls": 3,
            "status": error.status,
            "diagnostic": error.reason,
            "compile_ms": round((time.perf_counter_ns() - started) / 1_000_000, 3),
            "request_digest": request.digest(),
        }
    return {
        "geometry": geometry,
        "calls": 3,
        "status": "compiled_diagnostic",
        "compile_ms": round((time.perf_counter_ns() - started) / 1_000_000, 3),
        "request_digest": request.digest(),
    }


def run(
    gemma_prefill: dict,
    gemma_decode: dict,
    pi05: dict,
    *,
    snapshot_path: Path,
    atlas_source: Path,
    atlas_bin: Path,
    out: Path,
) -> dict:
    from merlin.capture.receipt_paths import encode
    from merlin.semantic_compiler.snapshot import open_native_snapshot

    contracts = {report["source_contract_sha256"] for report in (gemma_prefill, gemma_decode, pi05)}
    if len(contracts) != 1 or contracts != {_sha(Path(__file__).with_name("shape_contracts.json"))}:
        raise ValueError("observed reports differ from the current pinned shape contract")
    if gemma_prefill["phase"] != "prefill" or gemma_decode["phase"] != "decode":
        raise ValueError("Gemma observed reports must name distinct prefill and decode phases")
    matrix_cases, row_cases, conv = cases(gemma_prefill, gemma_decode, pi05)
    os.environ["ATLAS_OOT_BIN_DIR"] = str(atlas_bin.resolve())
    snapshot = open_native_snapshot(snapshot_path)
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for index, case in enumerate(matrix_cases):
        results.append(_compile_case(case, index, snapshot=snapshot, atlas_source=atlas_source, out=out))
    softmax = [
        _compile_row(case, index, snapshot=snapshot, atlas_source=atlas_source, out=out)
        for index, case in enumerate(row_cases)
    ]
    convolution = _compile_conv(conv, snapshot=snapshot, atlas_source=atlas_source, out=out)
    for result in (*results, *softmax):
        if "artifact" in result:
            result["artifact"] = encode(str(out / result["artifact"]), {"sweep": out.resolve()})
    report = {
        "schema": "merlin.atlas_attention_conv_sweep.v1",
        "scope": "independent_diagnostic_matrix_and_softmax_bodies_plus_source_conv_refusal",
        "limits": [
            "matrix bodies use diagnostic FP8 operands, not exported f32 tensors or scale/mask/softcap/pack graph",
            "BF16 row softmax is unmasked and accepts only the selected bounded score domain; "
            "no captured scores were checked",
            "convolution is probed as one exact-shape f32 source request including bias and valid padding",
            "no numerical execution, full attention layer, whole model, or RTL timing claim",
        ],
        "source_contract_sha256": next(iter(contracts)),
        "atlas_commit": subprocess.run(
            ["git", "-C", str(atlas_source), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip(),
        "matrix_bodies": results,
        "softmax_rows": softmax,
        "patch_convolution": convolution,
    }
    (out / "sweep.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "sweep.md").write_text(render(report))
    return report


def render(report: dict) -> str:
    lines = [
        "# Atlas attention and convolution compiler probes",
        "",
        "Independent diagnostic bodies; see `limits` in sweep.json before interpreting a compiled status.",
        "",
        "| Stage | M | N | K | Calls | Status | Compile ms | Program bytes | Footprint B/launch |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in report["matrix_bodies"]:
        m, n, k = row["shape"]
        lines.append(
            f"| {row['kind']} | {m} | {n} | {k} | {row['calls']} | {row['status']} | "
            f"{row['compile_ms']} | {row.get('program_bytes', '—')} | "
            f"{row.get('per_launch_footprint_bytes', '—')} |"
        )
    lines += [
        "",
        "## BF16 softmax rows",
        "",
        "| Columns | Rows/workload | Status | Compile ms | Program bytes |",
        "| ---: | ---: | --- | ---: | ---: |",
    ]
    for row in report["softmax_rows"]:
        lines.append(
            f"| {row['columns']} | {row['calls']} | {row['status']} | {row['compile_ms']} | "
            f"{row.get('program_bytes', '—')} |"
        )
    conv = report["patch_convolution"]
    lines += ["", "## Patch convolution", "", f"Status: `{conv['status']}`. {conv.get('diagnostic', '')}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemma-prefill", type=Path, required=True)
    parser.add_argument("--gemma-decode", type=Path, required=True)
    parser.add_argument("--pi05", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(
        json.loads(args.gemma_prefill.read_text()),
        json.loads(args.gemma_decode.read_text()),
        json.loads(args.pi05.read_text()),
        snapshot_path=args.snapshot.resolve(),
        atlas_source=args.atlas_source.resolve(),
        atlas_bin=args.atlas_bin.resolve(),
        out=args.out.resolve(),
    )
    print(
        json.dumps(
            {
                "matrix": {
                    status: sum(row["status"] == status for row in report["matrix_bodies"])
                    for status in sorted({row["status"] for row in report["matrix_bodies"]})
                },
                "softmax": {
                    status: sum(row["status"] == status for row in report["softmax_rows"])
                    for status in sorted({row["status"] for row in report["softmax_rows"]})
                },
                "convolution": report["patch_convolution"]["status"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
