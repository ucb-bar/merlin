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


def secondary_requests():
    """Independent MXU1 and VPU requests; output remains diagnostic."""
    from atlas_mlir_native.binding import (
        BF16_ADD_ATTRS,
        BF16_MUL_ATTRS,
        BF16_RELU_ATTRS,
        MXU0_INPUT_DOMAIN,
        MXU0_POLICY,
        MXU1_INPUT_DOMAIN,
        MXU1_POLICY,
        TARGET_IDENTITY,
        _mxu0_maps,
    )

    from merlin.semantic_compiler.model import (
        KernelRequest,
        SemanticNode,
        TensorType,
        pointwise_identity_maps,
    )

    fp8 = TensorType((32, 32), "fp8_e4m3", "raw-bit-pattern")
    bf16_mxu1 = TensorType((32, 32), "bf16", MXU1_POLICY)
    attrs = (("input_domain", MXU1_INPUT_DOMAIN),)
    yield (
        "mxu1_32x32x32",
        KernelRequest(
            (
                SemanticNode("a", "input", (), fp8, attrs, "input"),
                SemanticNode("w", "input", (), fp8, attrs, "input"),
                SemanticNode("y", "matmul", ("a", "w"), bf16_mxu1, index_maps=_mxu0_maps()),
            ),
            ("y",),
            ("external",),
            (("a", "external"), ("w", "external")),
            TARGET_IDENTITY,
            lowering_policy="diagnostic",
        ),
    )
    for second_unit in (0, 1):
        inputs = ("a", "wa", "b", "wb")
        domains = (
            MXU0_INPUT_DOMAIN,
            MXU0_INPUT_DOMAIN,
            MXU0_INPUT_DOMAIN if second_unit == 0 else MXU1_INPUT_DOMAIN,
            MXU0_INPUT_DOMAIN if second_unit == 0 else MXU1_INPUT_DOMAIN,
        )
        nodes = [
            SemanticNode(key, "input", (), fp8, (("input_domain", domain),), "input")
            for key, domain in zip(inputs, domains)
        ]
        nodes.extend(
            (
                SemanticNode(
                    "first", "matmul", ("a", "wa"), TensorType((32, 32), "bf16", MXU0_POLICY), index_maps=_mxu0_maps()
                ),
                SemanticNode(
                    "second",
                    "matmul",
                    ("b", "wb"),
                    TensorType((32, 32), "bf16", MXU0_POLICY if second_unit == 0 else MXU1_POLICY),
                    index_maps=_mxu0_maps(),
                ),
                SemanticNode(
                    "sum",
                    "add_bf16",
                    ("first", "second"),
                    TensorType((32, 32), "bf16", "raw-bit-pattern"),
                    attrs=BF16_ADD_ATTRS,
                    index_maps=pointwise_identity_maps(2, 2),
                ),
            )
        )
        yield (
            f"mxu0_mxu{second_unit}_vpu_add",
            KernelRequest(
                tuple(nodes),
                ("sum",),
                ("external",),
                tuple((key, "external") for key in inputs),
                TARGET_IDENTITY,
                lowering_policy="diagnostic",
            ),
        )
    for name, operation, attributes in (
        ("add", "add_bf16", BF16_ADD_ATTRS),
        ("mul", "mul_bf16", BF16_MUL_ATTRS),
        ("relu", "relu", BF16_RELU_ATTRS),
    ):
        inputs = ("a", "w") if name == "relu" else ("a", "w", "b")
        nodes = [
            SemanticNode(
                key,
                "input",
                (),
                fp8 if key != "b" else TensorType((32, 32), "bf16", "raw-bit-pattern"),
                (("input_domain", MXU0_INPUT_DOMAIN),) if key != "b" else (attributes[0],),
                "input",
            )
            for key in inputs
        ]
        nodes.append(
            SemanticNode(
                "product", "matmul", ("a", "w"), TensorType((32, 32), "bf16", MXU0_POLICY), index_maps=_mxu0_maps()
            )
        )
        nodes.append(
            SemanticNode(
                "result",
                operation,
                ("product",) if name == "relu" else ("product", "b"),
                TensorType((32, 32), "bf16", "raw-bit-pattern"),
                attrs=attributes,
                index_maps=pointwise_identity_maps(2, 1 if name == "relu" else 2),
            )
        )
        yield (
            f"mxu0_vpu_{name}",
            KernelRequest(
                tuple(nodes),
                ("result",),
                ("external",),
                tuple((key, "external") for key in inputs),
                TARGET_IDENTITY,
                lowering_policy="diagnostic",
            ),
        )
    for tiles in (1, 4, 16, 64):
        shape = (32 * tiles, 32)
        bf16 = TensorType(shape, "bf16", "raw-bit-pattern")
        for name, operation, attributes in (
            ("add", "add_bf16", BF16_ADD_ATTRS),
            ("mul", "mul_bf16", BF16_MUL_ATTRS),
            ("relu", "relu", BF16_RELU_ATTRS),
        ):
            unary = name == "relu"
            inputs = ("a",) if unary else ("a", "b")
            input_attrs = () if unary else (attributes[0],)
            nodes = [SemanticNode("a", "input", (), bf16, input_attrs, "input")]
            if not unary:
                nodes.append(SemanticNode("b", "input", (), bf16, input_attrs, "input"))
            nodes.append(
                SemanticNode(
                    "y", operation, inputs, bf16, attrs=attributes, index_maps=pointwise_identity_maps(2, len(inputs))
                )
            )
            request = KernelRequest(
                tuple(nodes),
                ("y",),
                ("external",),
                tuple((key, "external") for key in inputs),
                TARGET_IDENTITY,
                lowering_policy="diagnostic",
            )
            yield f"vpu_{name}_{tiles}tile", request


def compile_secondary(snapshot, source: Path, output: Path) -> list[dict]:
    from atlas_mlir_native.binding import AtlasNativeBinding

    from merlin.semantic_compiler.search import SearchLimits
    from merlin.semantic_compiler.target_binding import NativeCompilationError, verify_native_publication

    output.mkdir()
    results = []
    for name, request in secondary_requests():
        destination = output / name
        try:
            abi = AtlasNativeBinding.plan_boundary_abi(request)
            manifest = AtlasNativeBinding.compile(
                snapshot,
                request,
                fixed_inputs=abi["fixed_inputs"],
                fixed_outputs=tuple(abi["fixed_outputs"]),
                target_source=source,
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
            image = destination / "program.bin"
            result = {
                "case": name,
                "status": "compiled_diagnostic",
                "request_digest": request.digest(),
                "artifact": destination.name,
                "artifact_kind": manifest["artifact_kind"],
                "program_bytes": image.stat().st_size if image.is_file() else None,
                "board_status": "requires_vmem_resident_lowering",
                "model_uses_dram_dma": True,
                "numerical_status": "not_run",
                "board_runs": 0,
            }
        except NativeCompilationError as error:
            result = {
                "case": name,
                "status": error.status,
                "reason": error.reason,
                "request_digest": request.digest(),
                "numerical_status": "not_run",
                "board_runs": 0,
            }
        results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--model-root", type=Path, help="enable numerical npu_model profiling")
    parser.add_argument("--model-git-dir", type=Path)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--include-secondary", action="store_true", help="compile MXU1 and VPU-only diagnostic cases")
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
    secondary = []
    if args.include_secondary:
        from merlin.semantic_compiler.snapshot import open_native_snapshot

        secondary = compile_secondary(
            open_native_snapshot(root / "compile" / "snapshot"),
            args.atlas_source.resolve(),
            root / "secondary",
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
                "--model-revision",
                args.model_revision,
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
        "secondary_cases": secondary,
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
