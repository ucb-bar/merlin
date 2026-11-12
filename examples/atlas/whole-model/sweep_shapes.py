#!/usr/bin/env python3
"""Compile source-derived Atlas GEMM shapes through the Merlin native binding.

The sweep measures compilation and emitted artifacts only. It never executes a
model or treats a successful diagnostic program as a calibrated FP8 layer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from collections import defaultdict
from pathlib import Path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shape_cases(demand: dict, max_shapes: int) -> list[dict]:
    if demand.get("schema") != "merlin.atlas_shape_demand.v1":
        raise ValueError("expected pinned source-derived shape demand")
    groups: dict[tuple[int, int, int], dict] = defaultdict(
        lambda: {"calls": 0, "weighted_flops": 0, "source_roles": []}
    )
    for row in demand["rows"]:
        if row["family"] != "gemm":
            continue
        geometry = row["geometry"]
        shape = tuple(geometry[key] for key in ("M", "N", "K"))
        group = groups[shape]
        group["calls"] += row["calls"]
        group["weighted_flops"] += row["flops"]
        group["source_roles"].append(f"{row['phase']}:{row['role']}")
    cases = [dict(shape=list(shape), origin="source_derived", **data) for shape, data in groups.items()]
    cases.sort(key=lambda row: (-row["weighted_flops"], -row["calls"], row["shape"]))
    if max_shapes:
        cases = cases[:max_shapes]
    for shape in ((31, 33, 32), (33, 65, 31)):
        if shape not in groups:
            cases.append(dict(shape=list(shape), origin="tile_boundary", calls=0, weighted_flops=0, source_roles=[]))
    return cases


def _request(m: int, n: int, k: int):
    from atlas_mlir_native.binding import MXU0_INPUT_DOMAIN, MXU0_POLICY, TARGET_IDENTITY, _mxu0_maps

    from merlin.semantic_compiler.model import KernelRequest, SemanticNode, TensorType

    source = TensorType((m, k), "fp8_e4m3", "raw-bit-pattern")
    weight = TensorType((n, k), "fp8_e4m3", "raw-bit-pattern")
    output = TensorType((m, n), "bf16", MXU0_POLICY)
    attrs = (("input_domain", MXU0_INPUT_DOMAIN),)
    return KernelRequest(
        (
            SemanticNode("a", "input", (), source, attrs, "input"),
            SemanticNode("w", "input", (), weight, attrs, "input"),
            SemanticNode("y", "matmul", ("a", "w"), output, index_maps=_mxu0_maps()),
        ),
        ("y",),
        ("external",),
        (("a", "external"), ("w", "external")),
        TARGET_IDENTITY,
        lowering_policy="diagnostic",
    )


def _compile_case(case: dict, index: int, *, snapshot, atlas_source: Path, out: Path) -> dict:
    from atlas_mlir_native.binding import AtlasNativeBinding

    from merlin.semantic_compiler.search import SearchLimits
    from merlin.semantic_compiler.target_binding import NativeCompilationError, verify_native_publication

    m, n, k = case["shape"]
    request = _request(m, n, k)
    abi = AtlasNativeBinding.plan_boundary_abi(request)
    destination = out / f"case-{index:03d}"
    started = time.perf_counter_ns()
    try:
        manifest = AtlasNativeBinding.compile(
            snapshot,
            request,
            fixed_inputs=abi["fixed_inputs"],
            fixed_outputs=tuple(abi["fixed_outputs"]),
            target_source=atlas_source,
            destination=destination,
            limits=SearchLimits(),
        )
        verify_native_publication(
            destination,
            manifest,
            engine="merlin_native",
            request_digest=request.digest(),
            target_identity=request.target_identity,
        )
    except NativeCompilationError as error:
        return {
            **case,
            "status": error.status,
            "diagnostic": error.reason,
            "compile_ms": round((time.perf_counter_ns() - started) / 1_000_000, 3),
            "request_digest": request.digest(),
        }
    elapsed = round((time.perf_counter_ns() - started) / 1_000_000, 3)
    if manifest["artifact_kind"] == "program_set":
        streaming = json.loads((destination / "chunked-mnk-tiling.json").read_text())
        programs = [destination / segment["path"] / "program.bin" for segment in manifest["segments"]]
        binaries = [segment["binary_sha256"] for segment in manifest["segments"]]
        window = streaming["capacity_bytes"]
        footprint = streaming["footprint_bytes"]
        launch_counts = streaming["launch_counts"]
    else:
        plan = json.loads((destination / "execution_plan.json").read_text())
        streaming = plan.get("streaming")
        programs = [destination / "program.bin"]
        binaries = [manifest["binary_sha256"]]
        window = manifest["io_memory_bytes"]
        footprint = (
            streaming["footprint_bytes"]
            if streaming
            else sum(
                plan["input_buffer_bytes"]
                if "input_buffer_bytes" in plan
                else [plan["input_bytes"], plan.get("weight_bytes", 0)]
            )
            + plan["output_bytes"]
        )
        launch_counts = streaming["launch_counts"] if streaming else [1]
    return {
        **case,
        "status": "compiled_diagnostic",
        "compile_ms": elapsed,
        "request_digest": request.digest(),
        "program_bytes": [path.stat().st_size for path in programs],
        "binary_sha256": binaries,
        "device_window_bytes": window,
        "per_launch_footprint_bytes": footprint,
        "source_operand_and_output_bytes": m * k + n * k + 2 * m * n,
        "launch_count": math.prod(launch_counts),
        "weighted_device_launches": math.prod(launch_counts) * case["calls"],
        "machine_stream_checked": True,
        "numeric_status": "not_run",
        "model_cycles": None,
        "artifact": destination.name,
    }


def render(report: dict) -> str:
    lines = [
        "# Atlas shape compilation sweep",
        "",
        "Diagnostic compilation of source-derived GEMM shapes; no model execution,",
        "calibrated quantization, npu_model cycles, or RTL timing is claimed.",
        "Compile milliseconds are local wall time for each distinct shape, excluding",
        "snapshot build. Device launch counts are per model invocation; weighted",
        "launch counts multiply by the structural occurrence count.",
        "",
        f"Atlas commit: `{report['atlas_commit']}`",
        f"Atlas opt SHA-256: `{report['atlas_opt_sha256']}`",
        f"Atlas emit SHA-256: `{report['atlas_emit_sha256']}`",
        "",
        "| M | N | K | Structural calls | Status | Compile ms | Programs B | Device window B | "
        "Footprint B/launch | Launches/call | Weighted launches |",
        "| ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["cases"]:
        m, n, k = row["shape"]
        programs = ", ".join(map(str, row.get("program_bytes", []))) or "—"
        lines.append(
            f"| {m} | {n} | {k} | {row['calls']} | {row['status']} | {row['compile_ms']} | "
            f"{programs} | {row.get('device_window_bytes', '—')} | "
            f"{row.get('per_launch_footprint_bytes', '—')} | {row.get('launch_count', '—')} | "
            f"{row.get('weighted_device_launches', '—')} |"
        )
    lines += ["", "## Refusals", ""]
    failures = [row for row in report["cases"] if row["status"] != "compiled_diagnostic"]
    lines += [f"- {row['shape']}: {row['status']}: {row['diagnostic']}" for row in failures] or ["None for GEMM cases."]
    return "\n".join(lines) + "\n"


def run(
    demand: dict,
    *,
    atlas_source: Path,
    atlas_bin: Path,
    out: Path,
    max_shapes: int,
    explicit_cases: list[dict] | None = None,
) -> dict:
    from atlas_mlir_native.binding import AtlasNativeBinding

    from merlin.capture.receipt_paths import encode
    from merlin.semantic_compiler.snapshot import build_native_snapshot, open_native_snapshot, packaged_egg_bridge_path

    if not (atlas_bin / "atlas-opt").is_file() or not (atlas_bin / "atlas-emit").is_file():
        raise FileNotFoundError("built atlas-opt and atlas-emit are required")
    os.environ["ATLAS_OOT_BIN_DIR"] = str(atlas_bin.resolve())
    root = out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    snapshot_dir = root / "snapshot"
    atlas_commit = subprocess.run(
        ["git", "-C", str(atlas_source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    snapshot = build_native_snapshot(
        AtlasNativeBinding.profile(),
        destination=snapshot_dir,
        crate=packaged_egg_bridge_path(),
        cargo_target_dir=root / "cargo",
        source_revision=atlas_commit,
    )
    snapshot = open_native_snapshot(snapshot.root)
    cases_dir = root / "cases"
    cases_dir.mkdir()
    results = []
    for index, case in enumerate(explicit_cases if explicit_cases is not None else shape_cases(demand, max_shapes)):
        results.append(_compile_case(case, index, snapshot=snapshot, atlas_source=atlas_source, out=cases_dir))
    for result in results:
        if "artifact" in result:
            result["artifact"] = encode(str(cases_dir / result["artifact"]), {"sweep": root})
    report = {
        "schema": "merlin.atlas_shape_compile_sweep.v1",
        "scope": "diagnostic_compilation_no_model_execution",
        "artifact_path_encoding": "@sweep/ relative to the output directory; authenticate bytes by binary_sha256",
        "demand_source_contract_sha256": demand["source_contract_sha256"],
        "atlas_commit": atlas_commit,
        "atlas_opt_sha256": _sha(atlas_bin / "atlas-opt"),
        "atlas_emit_sha256": _sha(atlas_bin / "atlas-emit"),
        "native_snapshot_sha256": _sha(snapshot.root / "manifest.json"),
        "measurement_host": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "cases": results,
    }
    (root / "sweep.json").write_text(json.dumps(report, indent=2) + "\n")
    (root / "sweep.md").write_text(render(report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demand", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--max-shapes", type=int, default=0, help="0: all distinct GEMM shapes; otherwise largest weighted FLOPs first"
    )
    args = parser.parse_args()
    if args.max_shapes < 0:
        parser.error("--max-shapes must be nonnegative")
    report = run(
        json.loads(args.demand.read_text()),
        atlas_source=args.atlas_source.resolve(),
        atlas_bin=args.atlas_bin.resolve(),
        out=args.out,
        max_shapes=args.max_shapes,
    )
    counts: dict[str, int] = defaultdict(int)
    for case in report["cases"]:
        counts[case["status"]] += 1
    print(json.dumps(dict(sorted(counts.items())), sort_keys=True))


if __name__ == "__main__":
    main()
