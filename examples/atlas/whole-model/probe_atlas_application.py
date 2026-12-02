#!/usr/bin/env python3
"""Attempt a full diagnostic Atlas application without model execution.

The default scale exponents are synthetic zeros. This probe establishes only
the first compiler refusal; it cannot qualify model numerics or deployment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from atlas_mlir_native.application import AtlasApplicationAdapter
from atlas_mlir_native.application_precision import RTL_PACK_CONTRACTION_POLICY, SCALED_CONTRACTION_POLICY
from atlas_mlir_native.binding import TARGET_IDENTITY
from atlas_mlir_native.gelu import GELU_POLICY
from atlas_mlir_native.pointwise import POINTWISE_POLICY
from atlas_mlir_native.pointwise_math import MATH_POLICY
from atlas_mlir_native.reduction import REDUCTION_POLICY
from atlas_mlir_native.row_softmax import (
    BALANCED_MASKED_SOFTMAX_POLICY,
    GUARDED_SOFTMAX_POLICY,
    MASKED_SOFTMAX_POLICY,
    SOFTMAX_POLICY,
)
from atlas_mlir_native.sigmoid import SIGMOID_POLICY
from atlas_mlir_native.softmax_precision import FINITE_GUARDED_ADDITIVE_MASK_POLICY

from merlin.compile.c_float_arithmetic import FLOAT_ARITHMETIC_OPERATIONS
from merlin.compile.c_float_casts import FLOAT_CAST_OPERATIONS
from merlin.compile.c_integer import INTEGER_OPERATIONS
from merlin.compile.c_unary_math import OPERATIONS as UNARY_MATH_OPERATIONS
from merlin.compile.semantic_application import compile_semantic_application
from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
from merlin.semantic_compiler.linalg_bridge import translate_linalg_text
from merlin.semantic_compiler.search import SearchLimits
from merlin.semantic_compiler.snapshot import open_native_snapshot
from merlin.semantic_compiler.source_preparation import preparation_counts, prepare_source


def diagnostic_policy(
    source_sha256: str,
    *,
    finite_guarded_additive_mask: bool = False,
    balanced_masked_softmax: bool = False,
    contraction_scale_exponents: tuple[int, int] = (0, 0),
    atlas_e8m0_scales: dict[str, list[int]] | None = None,
) -> dict:
    """Select the broadest v20 routes, with uncalibrated placeholders."""
    policy = {
        "schema": "atlas.diagnostic_application_precision.v20",
        "source_sha256": source_sha256,
        "target_identity": TARGET_IDENTITY,
        "contraction": {
            "policy": SCALED_CONTRACTION_POLICY,
            "operand_scale_exponents": list(contraction_scale_exponents),
        },
        "row_softmax": SOFTMAX_POLICY,
        "host_support": [
            "transpose",
            "reshape",
            "copy",
            "gather",
            "insert_slice",
            "concat",
            "embedding_lookup",
            "indexed_insert_slice",
            "identity",
        ],
        "epilogues": ["relu"],
        "pointwise": POINTWISE_POLICY,
        "reduction": REDUCTION_POLICY,
        "pointwise_math": MATH_POLICY,
        "sigmoid": SIGMOID_POLICY,
        "masked_softmax": BALANCED_MASKED_SOFTMAX_POLICY if balanced_masked_softmax else MASKED_SOFTMAX_POLICY,
        "host_predicates": ["f32_nonzero", "mask", "select", "bucketize"],
        "host_integer_ops": list(INTEGER_OPERATIONS),
        "guarded_masked_softmax": GUARDED_SOFTMAX_POLICY,
        "gelu": GELU_POLICY,
        "host_float_casts": list(FLOAT_CAST_OPERATIONS),
        "host_float_arithmetic": list(FLOAT_ARITHMETIC_OPERATIONS),
        "host_unary_math": {
            "schema": "merlin.compiled_unary_math.v1",
            "policy": "selected-libm-rne-finite-v1",
            "isa": "rv64gc",
            "abi": "lp64d",
            "effects": "enabled-fpu-rne-unobserved-flags-and-errno-v1",
            "operations": sorted(UNARY_MATH_OPERATIONS),
            "linkage": {
                "schema": "merlin.host_linkage_contract.v1",
                "supplier": "selected_math_archive",
                "archive_sha256": "0" * 64,
                "symbols": sorted(symbol for _, symbol in UNARY_MATH_OPERATIONS.values()),
            },
        },
    }
    if atlas_e8m0_scales is not None:
        policy["schema"] = "atlas.diagnostic_application_precision.v22"
        policy["contraction"] = {
            "policy": RTL_PACK_CONTRACTION_POLICY,
            "scale_codes_by_node": atlas_e8m0_scales,
        }
    if finite_guarded_additive_mask:
        policy["finite_guarded_additive_softmax"] = FINITE_GUARDED_ADDITIVE_MASK_POLICY
    return policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linalg", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--memory-bytes", type=int, default=1 << 30)
    parser.add_argument("--io-memory-bytes", type=int)
    parser.add_argument("--atlas-e8m0-scales", type=Path, help="per-contraction Atlas E8M0 code pairs JSON")
    parser.add_argument(
        "--contraction-scale-exponents",
        type=int,
        nargs=2,
        default=(0, 0),
        metavar=("ACTIVATION", "WEIGHT"),
        help="one diagnostic F32-to-E4M3 input exponent pair for all contractions",
    )
    parser.add_argument(
        "--finite-guarded-additive-mask",
        action="store_true",
        help="admit only 0/0xff333332 masks and reject fully excluded rows before device I/O",
    )
    parser.add_argument(
        "--balanced-masked-softmax",
        action="store_true",
        help="select the explicit balanced BF16 denominator policy for masked softmax regions",
    )
    parser.add_argument(
        "--hypothetical-host-tanhf",
        action="store_true",
        help="diagnose past Gemma soft-cap tanh without claiming source equivalence or a linked math supplier",
    )
    args = parser.parse_args()
    if (
        args.artifact.exists()
        or args.out.exists()
        or args.memory_bytes <= 0
        or (args.io_memory_bytes is not None and args.io_memory_bytes <= 0)
        or any(not -32 <= exponent <= 32 for exponent in args.contraction_scale_exponents)
        or args.atlas_e8m0_scales is not None
        and tuple(args.contraction_scale_exponents) != (0, 0)
    ):
        parser.error("fresh artifact/report paths and positive memory budgets required")
    raw = args.linalg.read_bytes()
    source_sha = hashlib.sha256(raw).hexdigest()
    atlas_e8m0_scales = None
    if args.atlas_e8m0_scales:
        scale_raw = args.atlas_e8m0_scales.read_bytes()
        selection = json.loads(scale_raw)
        if (
            not isinstance(selection, dict)
            or set(selection)
            != {"schema", "scope", "source_sha256", "qualification", "selection_basis", "scale_codes_by_node"}
            or selection["schema"] != "merlin.atlas_e8m0_application_selection.v1"
            or selection["source_sha256"] != source_sha
            or selection["qualification"] != "format_only; model_quality_unmeasured"
        ):
            parser.error("Atlas E8M0 selection does not bind this source and format scope")
        atlas_e8m0_scales = selection["scale_codes_by_node"]
    report = {
        "schema": "merlin.atlas_full_application_probe.v1",
        "status": "not_compiled",
        "linalg_sha256": source_sha,
        "precision_evidence": (
            "atlas_bf16_rne_e8m0_rtl_fp8pack_per_contraction_format_only"
            if atlas_e8m0_scales is not None
            else "synthetic_zero_scale_exponents_and_unbound_math_archive_no_calibration"
            if tuple(args.contraction_scale_exponents) == (0, 0)
            else "format_only_chosen_global_scale_exponents_and_unbound_math_archive_no_device_calibration"
        ),
        "application_memory_bytes": args.memory_bytes,
        "io_memory_bytes": args.io_memory_bytes,
        "hypothetical_host_tanhf": args.hypothetical_host_tanhf,
        "finite_guarded_additive_mask": args.finite_guarded_additive_mask,
        "balanced_masked_softmax": args.balanced_masked_softmax,
        "model_execution": False,
        "numerical_qualification": False,
    }
    if args.atlas_e8m0_scales:
        report["atlas_e8m0_selection_sha256"] = hashlib.sha256(scale_raw).hexdigest()
    if tuple(args.contraction_scale_exponents) != (0, 0):
        report["contraction_scale_exponents"] = list(args.contraction_scale_exponents)
    try:
        tanhf = {"source_f32_tanh_unqualified": ("f32", "tanhf")} if args.hypothetical_host_tanhf else {}
        io_context = (
            codegen_options(CodegenOptions(io_memory_bytes=args.io_memory_bytes))
            if args.io_memory_bytes is not None
            else nullcontext()
        )
        with patch.dict(UNARY_MATH_OPERATIONS, tanhf), io_context:
            policy = diagnostic_policy(
                source_sha,
                finite_guarded_additive_mask=args.finite_guarded_additive_mask,
                balanced_masked_softmax=args.balanced_masked_softmax,
                contraction_scale_exponents=tuple(args.contraction_scale_exponents),
                atlas_e8m0_scales=atlas_e8m0_scales,
            )
            policy_raw = json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()
            report["policy_sha256"] = hashlib.sha256(policy_raw).hexdigest()
            source = translate_linalg_text(
                raw.decode(), entry="forward", target_identity=TARGET_IDENTITY, lowering_policy="diagnostic"
            ).request
            source, folding = prepare_source(source)
            report.update(preparation_counts(folding))
            report["semantic_request_digest"] = source.digest()
            adapter = AtlasApplicationAdapter(policy, original_source_sha256=source_sha)
            manifest = compile_semantic_application(
                source,
                adapter=adapter,
                snapshot=open_native_snapshot(args.snapshot),
                target_source=args.atlas_source,
                destination=args.artifact,
                limits=SearchLimits(),
                name="full_model_probe",
                capacity=args.memory_bytes,
                source_folding=folding,
            )
    except (OSError, ValueError, RuntimeError, ImportError, TypeError) as error:
        report.update(
            status=getattr(error, "status", "compile_error"),
            reason=str(error),
            error_type=type(error).__name__,
        )
    else:
        report.update(status="emitted_diagnostic", program_count=len(manifest["segments"]))
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": report["status"], "reason": report.get("reason")}))


if __name__ == "__main__":
    main()
