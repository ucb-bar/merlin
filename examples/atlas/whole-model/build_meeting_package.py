"""Build a reproducible Gemma/pi0.5 Atlas bringup meeting package.

The input directory is the managed task's .tmp directory. Every figure states
the evidence tier it depicts; compiler launch plans are never plotted as
measured cycles, and source logical bytes are never called device traffic.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator

INPUTS = {
    "demand": "shape-demand-v2/shape-demand.json",
    "matrix": "shape_coverage_matrix-v4.json",
    "ledger": "latency-utilization-ledger-v4/ledger.json",
    "gemm_ablation": "gemm-ablation-v1/ablation.json",
    "attention_ablation": "attention-ablation-v1/ablation.json",
    "action_scale": "pi05_action_scale_ablation-v1.json",
    "vision_scale": "pi05_vision_scale_ablation-v1.json",
    "gemma_projection": "gemma-decode-complete-v4.json",
    "pi_projection": "pi05-expert-complete-v4.json",
    "pi_m63": "pi05-expert-m63-complete-v1.json",
    "pi_m64": "pi05-expert-m64-complete-v1.json",
    "pi_m65": "pi05-expert-m65-complete-v1.json",
    "pi_n4095": "pi05-expert-n4095-complete-v1.json",
    "pi_n4097": "pi05-expert-n4097-complete-v1.json",
    "pi_k1023": "pi05-expert-k1023-complete-v1.json",
    "pi_k1025": "pi05-expert-k1025-complete-v2.json",
    "gemma_score_body": "gemma-decode-score-body-v1.json",
    "pi_score_projection": "pi05-expert-score-complete-v2.json",
    "profile_verification": "meeting-profile-verification-v1.json",
    "gemma_prefill_application": "gemma-prefill-application-v4.json",
    "gemma_decode_application": "gemma-decode-application-v1.json",
    "pi_application": "pi05-application-v1.json",
    "gemma_one_layer_frontend": "gemma-one-layer-decode-frontend-v1.json",
    "gemma_one_layer_application": "gemma-one-layer-decode-app-v1.json",
    "gemma_one_layer_counterfactual": "gemma-one-layer-counterfactual-emit-v1.json",
    "pi_one_layer_frontend": "pi05-one-expert-layer-frontend-v1.json",
    "pi_one_layer_application": "pi05-one-expert-layer-app-v1.json",
    "pi_one_layer_finite_mask": "pi05-one-expert-layer-finite-mask-emit-v1.json",
    "host_isa_diagnostic": "host-isa-diagnostic-v1.json",
    "attention_sweep_verification": "attention-sweep-verification-v1.json",
    "pi_mask_probe": "pi05-mask-sentinel-probe-v1.json",
    "pi_denoise_mask_domain": "pi05-denoise-mask-domain-v1.json",
    "pi_expert_checkpoint_source": "pi05-expert-checkpoint-source-v1.json",
    "pi_expert_application_c": "pi05-expert-application-c-v1.json",
    "pi_expert_application_fixture": "pi05-expert-application-input-fixture-v1.json",
    "pi_expert_rv64_object": "pi05-expert-rv64-object-v1.json",
    "pi_expert_q_operands": "pi05-expert-q-real-operands-v1.json",
    "pi_expert_q_profile": "pi05-expert-q-real-profile-v1.json",
    "pi_expert_q_verification": "pi05-expert-q-real-verification-v1.json",
    "pi_expert_q_mxu1_full": "pi05-expert-q-mxu1-full-v1/matrix-body.json",
    "pi_expert_q_mxu1_verification": "pi05-expert-q-mxu1-full-verification-v1.json",
    "pi_expert_projection_source": "pi05-expert-projection-source-v1.json",
    "pi_expert_softmax_prepare": "pi05-expert-softmax-prepare-v3.json",
    "pi_expert_real_softmax_profile": "pi05-expert-real-softmax-v6.json",
    "pi_expert_real_softmax_repeat": "pi05-expert-real-softmax-v5.json",
    "pi_expert_real_softmax_verification": "pi05-expert-real-softmax-verification-v1.json",
    "pi_expert_real_softmax_denominator": "pi05-expert-real-softmax-denominator-analysis-v1.json",
    "pi_expert_balanced_application": "pi05-one-expert-layer-balanced-softmax-emit-v1.json",
    "pi_expert_balanced_prepare": "pi05-expert-balanced-softmax-prepare-v1.json",
    "pi_expert_balanced_profile": "pi05-expert-balanced-softmax-profile-v1.json",
    "pi_expert_balanced_repeat": "pi05-expert-balanced-softmax-repeat-v1.json",
    "pi_expert_balanced_verification": "pi05-expert-balanced-softmax-verification-v1.json",
    "patch_matrix_ablation": "pi05-patch-matrix-ablation-v2.json",
    "patch_matrix_identity": "pi05-patch-matrix-source-identity-v1.json",
    "patch_matrix_synthetic": "pi05-patch-matrix-complete-v1.json",
    "patch_matrix_synthetic_verification": "pi05-patch-matrix-complete-verification-v1.json",
    "patch_matrix_m289": "pi05-patch-matrix-m289-complete-v1.json",
    "patch_matrix_m289_verification": "pi05-patch-matrix-m289-complete-verification-v1.json",
    "patch_matrix_n1280": "pi05-patch-matrix-n1280-complete-v1.json",
    "patch_matrix_n1280_verification": "pi05-patch-matrix-n1280-complete-verification-v1.json",
    "patch_matrix_k784": "pi05-patch-matrix-k784-complete-v1.json",
    "patch_matrix_k784_verification": "pi05-patch-matrix-k784-complete-verification-v1.json",
    "patch_matrix_real_first": "pi05-patch-matrix-real-first-panel-v1.json",
    "patch_matrix_real_first_verification": "pi05-patch-matrix-real-first-panel-verification-v5.json",
    "patch_matrix_real_full": "pi05-patch-matrix-real-complete-v1.json",
    "patch_matrix_real_full_verification": "pi05-patch-matrix-real-complete-verification-v1.json",
    "patch_matrix_real_prepare": "pi05-patch-matrix-real-operand-prepare-v1.json",
    "patch_matrix_scale_prepare": "pi05-patch-matrix-real-scale-prepare-v1.json",
    "patch_real_rtl_fixture_profile": "pi05-patch-real-rtl-fixture-first-panel-v1.json",
    "patch_real_rtl_fixture_verification": "pi05-patch-real-rtl-fixture-first-panel-verification-v1.json",
    "patch_real_rtl_fixture_audit": "pi05-patch-real-rtl-fixture-audit-v1.json",
    "patch_mxu_comparison": "pi05-patch-mxu-comparison-v3/probe.json",
    "patch_mxu_comparison_verification": "pi05-patch-mxu-comparison-verification-v3.json",
    "patch_mxu1_real_matrix": "pi05-patch-mxu1-real-matrix-v1/matrix-body.json",
    "patch_mxu1_real_matrix_verification": "pi05-patch-mxu1-real-matrix-verification-v1.json",
    "patch_mxu1_real_operand_manifest": "pi05-patch-mxu1-real-matrix-v1/operands/manifest.json",
    "patch_mxu1_native_input_equivalence": "pi05-patch-mxu1-native-input-equivalence-v1.json",
    "patch_left_format": "pi05-patch-left-format-v1.json",
    "patch_left_mxu1": "pi05-patch-left-mxu1-full-v1/matrix-body.json",
    "patch_left_mxu1_verification": "pi05-patch-left-mxu1-verification-v1.json",
    "patch_left_operand_manifest": "pi05-patch-left-operands-v1/manifest.json",
    "patch_right_format": "pi05-patch-right-format-v1.json",
    "patch_right_mxu1": "pi05-patch-right-mxu1-full-v1/matrix-body.json",
    "patch_right_mxu1_verification": "pi05-patch-right-mxu1-verification-v1.json",
    "patch_right_operand_manifest": "pi05-patch-right-operands-v1/manifest.json",
    "patch_mac_prefix": "pi05-patch-rtl-mac-prefix-v2.json",
}

PATCH_SCALE_VARIANTS = ("activation-minus1", "activation-plus1", "weight-minus1", "weight-plus1")
EXPERT_PROJECTIONS = {
    "q": ("self_attn.q_proj", [50, 2048, 1024], 41),
    "k": ("self_attn.k_proj", [50, 256, 1024], 50),
    "v": ("self_attn.v_proj", [50, 256, 1024], 59),
    "o": ("self_attn.o_proj", [50, 1024, 2048], 133),
    "gate": ("mlp.gate_proj", [50, 4096, 1024], 160),
    "up": ("mlp.up_proj", [50, 4096, 1024], 167),
    "down": ("mlp.down_proj", [50, 1024, 4096], 174),
}
EXPERT_ADDITIONAL = tuple(name for name in EXPERT_PROJECTIONS if name != "q")
EXPERT_PROFILE_VERSION = {name: ("v3" if name in ("k", "v") else "v2") for name in EXPERT_ADDITIONAL}
INPUTS.update(
    {
        f"pi_expert_{name}_{kind}": f"pi05-expert-{name}-real-{kind}-"
        f"{'v1' if kind == 'operands' else EXPERT_PROFILE_VERSION[name]}.json"
        for name in EXPERT_ADDITIONAL
        for kind in ("operands", "profile", "verification")
    }
)
INPUTS["pi_attention_score_operands"] = "pi05-attention-score-operands-v4.json"
INPUTS["pi_value_product_operands"] = "pi05-value-product-operands-v1.json"
INPUTS["pi_value_product_factors"] = "pi05-value-product-factor-analysis-v2.json"
INPUTS["pi_application_scale_audit"] = "pi05-application-projection-scale-audit-v1.json"
INPUTS["pi_measured_qkv_propagation"] = "pi05-measured-qkv-propagation-v2.json"
INPUTS["pi_global_scale_candidates"] = "pi05-global-projection-scale-candidates-v3.json"
INPUTS["pi_scaled_application_operands"] = "pi05-scaled-application-projection-operands-v1.json"
INPUTS["pi_compiled_global_scale"] = "pi05-compiled-global-scale-v2.json"
INPUTS.update(
    {
        "pi_staged_o_operands": "pi05-staged-o-operands-v1.json",
        "pi_staged_o_profile": "pi05-staged-o-profile-v1.json",
        "pi_staged_o_verification": "pi05-staged-o-verification-v1.json",
        "pi_staged_o_analysis": "pi05-staged-o-analysis-v1.json",
    }
)
INPUTS.update(
    {
        "pi_measured_score_assembly": "pi05-measured-attention-scores-v2.json",
        "pi_measured_score_scale_profile": "pi05-measured-score-scale-profile-v2.json",
        "pi_measured_score_scale_verification": "pi05-measured-score-scale-verification-v1.json",
        "pi_measured_score_softmax_prepare": "pi05-measured-score-softmax-prepare-v1.json",
        "pi_measured_score_softmax_profile": "pi05-measured-score-softmax-profile-v1.json",
        "pi_measured_score_softmax_repeat": "pi05-measured-score-softmax-profile-v2.json",
        "pi_measured_score_softmax_verification": "pi05-measured-score-softmax-verification-v1.json",
    }
)
for _head in range(8):
    INPUTS[f"pi_attention_score_head_{_head}_profile"] = f"pi05-attention-score-head{_head:02d}-profile-v1.json"
    INPUTS[f"pi_attention_score_head_{_head}_verification"] = (
        f"pi05-attention-score-head{_head:02d}-verification-v1.json"
    )
    INPUTS[f"pi_value_product_head_{_head}_profile"] = f"pi05-value-product-head{_head:02d}-profile-v1.json"
    INPUTS[f"pi_value_product_head_{_head}_verification"] = f"pi05-value-product-head{_head:02d}-verification-v1.json"
INPUTS.update(
    {f"pi_expert_{name}_raw_profile": f"pi05-expert-{name}-real-profile-raw-v1.json" for name in EXPERT_ADDITIONAL}
)
PATCH_MEASURED_VARIANTS = (
    ("M289", "patch_matrix_m289", 4),
    ("N1280", "patch_matrix_n1280", 8),
    ("K784", "patch_matrix_k784", 12),
)
INPUTS.update(
    {
        f"patch_scale_{name}_{kind}": (
            f"pi05-patch-real-scale-{name}-v1.json"
            if kind == "profile"
            else f"pi05-patch-real-scale-{name}-verification-v1.json"
        )
        for name in PATCH_SCALE_VARIANTS
        for kind in ("profile", "verification")
    }
)

PHASES = ("gemma/prefill", "gemma/decode", "pi05/prefix", "pi05/denoise_step")
PHASE_LABELS = ("Gemma prefill", "Gemma decode ×32", "π₀.₅ prefix", "π₀.₅ denoise ×10")
PHASE_COLORS = ("#355c7d", "#6c5b7b", "#c06c84", "#f67280")
FAMILY_COLORS = {"gemm": "#3569a8", "attention": "#e38c3b", "conv_patch": "#698f62"}
MEASURED_SWEEP = {
    "M": ("pi_m63", "pi_m64", "pi_m65"),
    "N": ("pi_n4095", "pi_n4097"),
    "K": ("pi_k1023", "pi_k1025"),
}
ATTENTION_MEASURED = {
    0: "gemma_score_body",
    1: "gemma_score_m31",
    2: "gemma_score_m32",
    3: "gemma_score_m33",
    4: "gemma_score_n159",
    5: "gemma_score_n161",
    6: "gemma_score_k255",
    7: "gemma_score_k257",
    8: "pi_score_projection",
    9: "pi_score_m49",
    13: "pi_score_m65",
    17: "pi_score_n1024",
    18: "pi_score_n1025",
    19: "pi_score_k255",
    20: "pi_score_k257",
    21: "vision_score_body",
    26: "vision_score_k71",
    27: "vision_score_k73",
}
INPUTS.update(
    {
        "gemma_score_m31": "gemma-score-m31-profile-v1.json",
        **{
            f"gemma_score_{axis}{value}": f"attention-score-case-{case:03d}-profile-v1.json"
            for case, axis, value in (
                (2, "m", 32),
                (3, "m", 33),
                (4, "n", 159),
                (5, "n", 161),
                (6, "k", 255),
                (7, "k", 257),
            )
        },
        **{
            f"pi_score_{axis}{value}": f"pi05-score-case-{case:03d}-profile-v2.json"
            for case, axis, value in (
                (9, "m", 49),
                (13, "m", 65),
                (17, "n", 1024),
                (18, "n", 1025),
                (19, "k", 255),
                (20, "k", 257),
            )
        },
        "vision_score_body": "attention-score-case-021-profile-v1.json",
        "vision_score_k71": "attention-score-case-026-profile-v1.json",
        "vision_score_k73": "attention-score-case-027-profile-v1.json",
    }
)


def read_inputs(root: Path) -> tuple[dict, dict]:
    data, checksums = {}, {}
    for name, relative in INPUTS.items():
        path = root / relative
        raw = path.read_bytes()
        data[name] = json.loads(raw)
        checksums[name] = {"path": relative, "sha256": hashlib.sha256(raw).hexdigest()}
    contracts = {
        data[key]["source_contract_sha256"]
        for key in ("demand", "matrix", "ledger", "gemm_ablation", "attention_ablation", "patch_matrix_ablation")
    }
    if len(contracts) != 1:
        raise ValueError(f"source contracts disagree: {sorted(contracts)}")
    if len(data["demand"]["rows"]) != data["matrix"]["structural_rows"]:
        raise ValueError("shape demand and coverage matrix have different row counts")
    if any(op["phase"] not in PHASES for op in data["ledger"]["operations"]):
        raise ValueError("ledger contains an unexpected phase")
    body_statuses = Counter(op["compiler_body_evidence"]["status"] for op in data["ledger"]["operations"])
    if body_statuses != {None: 9920, "compiled_diagnostic": 1324, "unsupported_semantics": 3}:
        raise ValueError("observed FX diagnostic-body coverage changed")
    counterfactual = data["gemma_one_layer_counterfactual"]
    if (
        counterfactual["status"] != "emitted_diagnostic"
        or counterfactual["compiled_device_regions"] != 70
        or counterfactual["selected_host_regions"] != 162
        or counterfactual["source_layer_equivalence"]
        or counterfactual["model_execution"]
        or counterfactual["device_io_window_platform_mapping_qualified"]
    ):
        raise ValueError("Gemma counterfactual compiler receipt changed scope")
    finite_mask = data["pi_one_layer_finite_mask"]
    if (
        finite_mask["status"] != "emitted_diagnostic"
        or finite_mask["compiled_device_regions"] != 48
        or finite_mask["selected_host_regions"] != 131
        or finite_mask["admitted_mask_f32_codes"] != ["0x00000000", "0xff333332"]
        or finite_mask["fully_excluded_row_policy"] != "reject_before_device_io"
        or not finite_mask["host_mask_c_has_required_checks"]
        or finite_mask["model_execution"]
        or finite_mask["source_layer_equivalence"]
        or finite_mask["device_io_window_platform_mapping_qualified"]
    ):
        raise ValueError("pi0.5 finite-mask compiler receipt changed scope")
    domain = data["pi_denoise_mask_domain"]
    if (
        domain["finite_sentinel_f32_bits"] != "0xff333332"
        or domain["guaranteed_allowed_suffix_columns_per_row"] != 50
        or domain["mask_shape"] != [1, 1, 50, 1018]
        or len(domain["prefix_modes"]) != 4
        or any(row["minimum_allowed_columns_per_suffix_row"] < 50 for row in domain["prefix_modes"])
        or not all(domain["source_checks"].values())
        or domain["model_execution"]
        or domain["source_layer_equivalence"]
    ):
        raise ValueError("pi0.5 source denoise-mask proof changed scope")
    source_layer = data["pi_expert_checkpoint_source"]
    if (
        source_layer["schema"] != "merlin.atlas_pi05_expert_checkpoint_probe.v1"
        or source_layer["output_shape"] != [1, 50, 1024]
        or source_layer["mask_allowed_per_row"] != 534
        or source_layer["npu_model_revision"] != "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
        or len(source_layer["weight_sha256"]) != 11
        or len(source_layer["format_ablation"]) != 7
        or any(
            len(item["rows"]) != 9 or item["source_output_rms"] <= 0
            for item in source_layer["format_ablation"].values()
        )
        or not source_layer["source_layer_executed"]
        or source_layer["bf16_score_rounding_proxy_is_atlas_execution"]
        or source_layer["format_ablation_is_atlas_execution"]
        or source_layer["atlas_layer_executed"]
        or source_layer["source_equivalence_qualified"]
        or source_layer["model_accuracy_measured"]
    ):
        raise ValueError("pi0.5 checkpoint source-layer receipt changed scope")
    fixture = data["pi_expert_application_fixture"]
    application = data["pi_expert_application_c"]
    binding = source_layer["application_input_fixture"]
    if (
        fixture["schema"] != "merlin.atlas_pi05_expert_application_input_fixture.v1"
        or fixture["atlas_execution"]
        or binding["atlas_execution"]
        or binding["input_count"] != 18
        or binding["input_bytes"] != 96_792_288
        or binding["manifest_sha256"] != checksums["pi_expert_application_fixture"]["sha256"]
        or binding["application_c_sha256"] != checksums["pi_expert_application_c"]["sha256"]
        or fixture["application_c_sha256"] != binding["application_c_sha256"]
        or fixture["source_output_sha256"] != source_layer["output_sha256"]
        or application["host_linkage"][0]["archive_sha256"] != "0" * 64
        or len(fixture["inputs"]) != 18
        or any(
            row["compiled_name"] != application["inputs"][index]
            or row["shape"] != application["input_types"][index]["shape"]
            or row["dtype"] != application["input_types"][index]["dtype"]
            for index, row in enumerate(fixture["inputs"])
        )
    ):
        raise ValueError("pi0.5 expert application input fixture changed scope")
    rv64 = data["pi_expert_rv64_object"]
    if (
        rv64["schema"] != "merlin.atlas_rv64_generated_application_object_probe.v1"
        or rv64["target"] != "riscv64-unknown-elf"
        or rv64["mabi"] != "lp64d"
        or rv64["unresolved_symbols"] != ["cosf", "memcpy", "memset", "sinf"]
        or not rv64["compiled"]
        or rv64["linked"]
        or rv64["host_isa_executed"]
        or rv64["atlas_device_executed"]
        or rv64["source_equivalence_qualified"]
    ):
        raise ValueError("pi0.5 generated RV64 object receipt changed scope")
    q_operands = data["pi_expert_q_operands"]
    q_baseline = next(
        row for row in source_layer["format_ablation"]["self_attn.q_proj"]["rows"] if row["axis"] == "baseline"
    )
    if (
        q_operands["schema"] != "merlin.atlas_real_projection_operands.v1"
        or q_operands["matrix_shape"] != [50, 2048, 1024]
        or q_operands["source_fixture_sha256"] != checksums["pi_expert_application_fixture"]["sha256"]
        or q_operands["source_report_sha256"] != checksums["pi_expert_checkpoint_source"]["sha256"]
        or q_operands["activation_e8m0_code"] != q_baseline["activation"]["e8m0_code"]
        or q_operands["weight_e8m0_code"] != q_baseline["weight"]["e8m0_code"]
        or abs(q_operands["format_error_rms"] - q_baseline["output_error"]["rms"]) > 1e-6
        or q_operands["atlas_execution"]
        or q_operands["source_layer_equivalence_qualified"]
    ):
        raise ValueError("pi0.5 expert Q operand fixture changed scope")
    q_profile = data["pi_expert_q_profile"]
    q_verification = data["pi_expert_q_verification"]
    q_samples = q_profile["samples"]
    if (
        q_profile["schema"] != "atlas.real_checkpoint_projection_profile.v1"
        or q_profile["source_shape"] != [50, 2048, 1024]
        or q_profile["model_revision"] != q_operands["npu_model_revision"]
        or q_profile["real_operand_manifest_sha256"] != checksums["pi_expert_q_operands"]["sha256"]
        or q_profile["memory_contract"]["backend"] != "CurveMemoryBackend"
        or q_profile["memory_contract"]["numerics"] != "rtl"
        or q_profile["memory_contract"]["curve_sha256"]
        != "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
        or q_profile["rtl_status"] != "unverified"
        or len(q_samples) != 2
        or not q_profile["repeatability"]["passed"]
        or any(s["output_sha256"] != q_samples[0]["output_sha256"] for s in q_samples)
        or any(s["dma_bytes_by_operand"] != q_samples[0]["dma_bytes_by_operand"] for s in q_samples)
        or q_verification["schema"] != "merlin.atlas_pi05_real_expert_q_verification.v1"
        or q_verification["receipt_sha256"] != checksums["pi_expert_q_profile"]["sha256"]
        or q_verification["operand_manifest_sha256"] != checksums["pi_expert_q_operands"]["sha256"]
        or q_verification["program_sha256"] != q_profile["program_sha256"]
        or q_verification["output_sha256"] != q_samples[0]["output_sha256"]
        or q_verification["device_cycles"] != [s["device_cycles"] for s in q_samples]
        or q_verification["rtl_fma_sampled_mac_checks"] != 5
        or q_verification["rtl_timing_measured"]
        or q_verification["source_layer_equivalence_qualified"]
    ):
        raise ValueError("pi0.5 expert Q model receipt changed scope")
    q_mxu1 = data["pi_expert_q_mxu1_full"]
    q_mxu1_verify = data["pi_expert_q_mxu1_verification"]
    if (
        q_mxu1["schema"] != "merlin.atlas_pi05_real_expert_q_mxu1_matrix.v1"
        or not q_mxu1["complete"]
        or q_mxu1["tiles_measured"] != 128
        or q_mxu1["source_shape"] != [50, 2048, 1024]
        or q_mxu1["operand_manifest_sha256"] != checksums["pi_expert_q_operands"]["sha256"]
        or q_mxu1["native_program_sha256"] != q_profile["program_sha256"]
        or q_mxu1["native_output_sha256"] != q_verification["output_sha256"]
        or q_mxu1["memory_contract"]["curve_sha256"] != q_profile["memory_contract"]["curve_sha256"]
        or q_mxu1["memory_contract"]["numerics"] != "rtl"
        or not q_mxu1["same_physical_e4m3_input_bytes"]
        or not q_mxu1["compiled_timing_checked"]
        or not q_mxu1["npu_model_words_equal"]
        or q_mxu1["rtl_simulated"]
        or q_mxu1["source_layer_equivalence_qualified"]
        or q_mxu1_verify["schema"] != "merlin.atlas_pi05_real_expert_q_mxu1_verification.v1"
        or q_mxu1_verify["matrix_receipt_sha256"] != checksums["pi_expert_q_mxu1_full"]["sha256"]
        or q_mxu1_verify["native_profile_sha256"] != checksums["pi_expert_q_profile"]["sha256"]
        or q_mxu1_verify["mxu1_program_sha256"] != q_mxu1["mxu1_program_sha256"]
        or q_mxu1_verify["mxu1_output_sha256"] != q_mxu1["mxu1_output_sha256"]
        or q_mxu1_verify["tiles_checked"] != 128
        or q_mxu1_verify["rtl_arithmetic_cells_checked"] != 640
        or len(q_mxu1_verify["tile_comparisons"]) != 128
        or q_mxu1_verify["rtl_simulated"]
        or q_mxu1_verify["semantic_mxu1_selected"]
        or q_mxu1_verify["source_layer_equivalence_qualified"]
    ):
        raise ValueError("pi0.5 expert Q MXU1 diagnostic changed scope")
    projection_source = data["pi_expert_projection_source"]
    if (
        projection_source["schema"] != "merlin.atlas_pi05_expert_projection_source_fixture.v1"
        or projection_source["source_report_sha256"] != checksums["pi_expert_checkpoint_source"]["sha256"]
        or projection_source["application_input_fixture_sha256"] != checksums["pi_expert_application_fixture"]["sha256"]
        or set(projection_source["rows"]) != {item[0] for item in EXPERT_PROJECTIONS.values()}
        or projection_source["atlas_execution"]
        or projection_source["source_layer_equivalence_qualified"]
    ):
        raise ValueError("pi0.5 projection source fixture changed scope")
    softmax_prepare = data["pi_expert_softmax_prepare"]
    if (
        softmax_prepare["schema"] != "merlin.atlas_pi05_expert_softmax_host_prepare_probe.v1"
        or softmax_prepare["scope"] != "generated_region_117_host_admission_and_bf16_packing_only"
        or softmax_prepare["source_report_sha256"] != checksums["pi_expert_checkpoint_source"]["sha256"]
        or softmax_prepare["projection_fixture_sha256"] != checksums["pi_expert_projection_source"]["sha256"]
        or softmax_prepare["application_fixture_sha256"] != checksums["pi_expert_application_fixture"]["sha256"]
        or softmax_prepare["combined_c_sha256"]
        != data["pi_one_layer_finite_mask"]["artifact_sha256"]["c-package/combined/full_model_probe_combined.c"]
        or softmax_prepare["scores_shape"] != [1, 8, 50, 1018]
        or softmax_prepare["score_range_f32"] != source_layer["source_score_range_f32"]
        or softmax_prepare["source_mask_codes"] != ["0x00000000", "0xff333332"]
        or softmax_prepare["allowed_per_row"] != [534]
        or softmax_prepare["checked_score_cells"] != 407200
        or not softmax_prepare["generated_host_prepare_accepted"]
        or set(softmax_prepare["rejected_mutations"]) != {"invalid_mask_value", "fully_excluded_row", "nan_score"}
        or not all(softmax_prepare["rejected_mutations"].values())
        or softmax_prepare["device_region_executed"]
        or softmax_prepare["composed_layer_executed"]
        or softmax_prepare["rtl_executed"]
    ):
        raise ValueError("pi0.5 source softmax host admission changed scope")
    softmax_profile = data["pi_expert_real_softmax_profile"]
    softmax_repeat = data["pi_expert_real_softmax_repeat"]
    softmax_verified = data["pi_expert_real_softmax_verification"]
    softmax_denominator = data["pi_expert_real_softmax_denominator"]
    if (
        softmax_profile["schema"] != "merlin.atlas_pi05_expert_real_softmax_profile.v1"
        or softmax_profile["scope"] != "one_source_derived_expert_layer_0_attention_softmax_device_region"
        or softmax_profile["host_prepare_sha256"] != checksums["pi_expert_softmax_prepare"]["sha256"]
        or softmax_profile["program_sha256"]
        != data["pi_one_layer_finite_mask"]["artifact_sha256"]["segments/region_117/program.bin"]
        or softmax_profile["model_revision"] != "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
        or softmax_profile["memory_backend"] != "CurveMemoryBackend"
        or softmax_profile["memory_curve_sha256"] != q_profile["memory_contract"]["curve_sha256"]
        or softmax_profile["numerics"] != "rtl"
        or softmax_profile["score_shape"] != [1, 8, 50, 1018]
        or softmax_profile["groups"] != 13
        or softmax_profile["device_model_cycles"] <= 0
        or softmax_profile["output_bytes"] != 400 * 1018 * 2
        or softmax_profile["output_physical_bytes"] != 13 * 32 * 2048
        or not softmax_profile["device_region_executed"]
        or softmax_profile["host_isa_executed"]
        or softmax_profile["composed_layer_executed"]
        or softmax_profile["rtl_executed"]
        or softmax_repeat["program_sha256"] != softmax_profile["program_sha256"]
        or softmax_repeat["input_image_sha256"] != softmax_profile["input_image_sha256"]
        or softmax_repeat["output_sha256"] != softmax_profile["output_sha256"]
        or softmax_repeat["device_model_cycles"] != softmax_profile["device_model_cycles"]
        or softmax_verified["schema"] != "merlin.atlas_pi05_expert_real_softmax_verification.v1"
        or softmax_verified["profile_sha256"] != checksums["pi_expert_real_softmax_profile"]["sha256"]
        or softmax_verified["repeat_profile_sha256"] != checksums["pi_expert_real_softmax_repeat"]["sha256"]
        or softmax_verified["host_prepare_sha256"] != checksums["pi_expert_softmax_prepare"]["sha256"]
        or not softmax_verified["generated_c_packed_input_matches_model_image"]
        or not softmax_verified["generated_c_scattered_output_matches_saved_output"]
        or not softmax_verified["repeated_cold_run_matches_cycles_and_output"]
        or softmax_verified["checked_output_cells"] != 407200
        or softmax_verified["masked_nonzero_cells"] != 0
        or len(softmax_verified["model_row_sums"]) != 400
        or len(softmax_verified["source_row_sums"]) != 400
        or len(softmax_verified["per_row_source_error_rms"]) != 400
        or softmax_verified["model_row_sum_range"] != softmax_profile["output_row_sums_range"]
        or softmax_verified["rtl_timing_measured"]
        or softmax_verified["composed_layer_executed"]
    ):
        raise ValueError("pi0.5 real softmax device receipt changed scope")
    if (
        softmax_denominator["schema"] != "merlin.atlas_pi05_real_softmax_denominator_analysis.v1"
        or softmax_denominator["scope"] != "exact_arithmetic_replay_and_unmeasured_reduction_counterfactuals"
        or softmax_denominator["profile_sha256"] != checksums["pi_expert_real_softmax_profile"]["sha256"]
        or softmax_denominator["model_output_sha256"] != softmax_profile["output_sha256"]
        or softmax_denominator["checked_output_cells"] != 407200
        or softmax_denominator["exact_measured_output_cells"] != 407200
        or softmax_denominator["input_sha256"]
        != {name: record["sha256"] for name, record in softmax_prepare["files"].items()}
        or softmax_denominator["candidates"]["selected_left_to_right_bf16_chop"]["output_sha256"]
        != softmax_profile["output_sha256"]
        or softmax_denominator["compiled_counterfactuals"]
        or softmax_denominator["counterfactual_cycles_measured"]
        or softmax_denominator["rtl_executed"]
    ):
        raise ValueError("pi0.5 real softmax denominator analysis changed scope")
    balanced_app = data["pi_expert_balanced_application"]
    balanced_prepare = data["pi_expert_balanced_prepare"]
    balanced_profile = data["pi_expert_balanced_profile"]
    balanced_repeat = data["pi_expert_balanced_repeat"]
    balanced_verified = data["pi_expert_balanced_verification"]
    if (
        balanced_app["schema"] != "merlin.atlas_full_application_probe.v1"
        or balanced_app["status"] != "emitted_diagnostic"
        or balanced_app["program_count"] != 48
        or not balanced_app["finite_guarded_additive_mask"]
        or not balanced_app["balanced_masked_softmax"]
        or balanced_app["semantic_request_digest"] != data["pi_one_layer_finite_mask"]["semantic_request_digest"]
        or balanced_app["linalg_sha256"] != data["pi_one_layer_finite_mask"]["source_linalg_sha256"]
        or balanced_app["model_execution"]
        or balanced_app["numerical_qualification"]
        or balanced_prepare["schema"] != "merlin.atlas_pi05_expert_softmax_host_prepare_probe.v1"
        or balanced_prepare["source_report_sha256"] != checksums["pi_expert_checkpoint_source"]["sha256"]
        or balanced_prepare["projection_fixture_sha256"] != checksums["pi_expert_projection_source"]["sha256"]
        or balanced_prepare["application_fixture_sha256"] != checksums["pi_expert_application_fixture"]["sha256"]
        or not balanced_prepare["generated_host_prepare_accepted"]
        or balanced_prepare["files"] != softmax_prepare["files"]
        or balanced_profile["schema"] != "merlin.atlas_pi05_expert_real_softmax_profile.v1"
        or balanced_profile["host_prepare_sha256"] != checksums["pi_expert_balanced_prepare"]["sha256"]
        or balanced_profile["model_revision"] != softmax_profile["model_revision"]
        or balanced_profile["memory_backend"] != softmax_profile["memory_backend"]
        or balanced_profile["memory_curve_sha256"] != softmax_profile["memory_curve_sha256"]
        or balanced_profile["numerics"] != "rtl"
        or balanced_profile["score_shape"] != softmax_profile["score_shape"]
        or balanced_profile["output_sha256"]
        != softmax_denominator["candidates"]["counterfactual_balanced_bf16_chop"]["output_sha256"]
        or balanced_profile["device_model_cycles"] <= softmax_profile["device_model_cycles"]
        or balanced_profile["error_vs_source_f32"]["rms"] >= softmax_profile["error_vs_source_f32"]["rms"]
        or balanced_profile["host_isa_executed"]
        or balanced_profile["composed_layer_executed"]
        or balanced_profile["rtl_executed"]
        or balanced_repeat["program_sha256"] != balanced_profile["program_sha256"]
        or balanced_repeat["input_image_sha256"] != balanced_profile["input_image_sha256"]
        or balanced_repeat["output_sha256"] != balanced_profile["output_sha256"]
        or balanced_repeat["device_model_cycles"] != balanced_profile["device_model_cycles"]
        or balanced_verified["schema"] != "merlin.atlas_pi05_expert_real_softmax_verification.v1"
        or balanced_verified["profile_sha256"] != checksums["pi_expert_balanced_profile"]["sha256"]
        or balanced_verified["repeat_profile_sha256"] != checksums["pi_expert_balanced_repeat"]["sha256"]
        or balanced_verified["host_prepare_sha256"] != checksums["pi_expert_balanced_prepare"]["sha256"]
        or not balanced_verified["generated_c_packed_input_matches_model_image"]
        or not balanced_verified["generated_c_scattered_output_matches_saved_output"]
        or not balanced_verified["repeated_cold_run_matches_cycles_and_output"]
        or balanced_verified["checked_output_cells"] != 407200
        or balanced_verified["masked_nonzero_cells"] != 0
        or len(balanced_verified["model_row_sums"]) != 400
        or balanced_verified["model_row_sum_range"] != balanced_profile["output_row_sums_range"]
        or balanced_verified["rtl_timing_measured"]
        or balanced_verified["composed_layer_executed"]
    ):
        raise ValueError("pi0.5 balanced softmax device receipt changed scope")
    for name, (source_name, shape, _region) in EXPERT_PROJECTIONS.items():
        source_row = projection_source["rows"][source_name]
        format_row = source_layer["format_ablation"][source_name]
        if (
            source_row["activation"]["shape"] != [shape[0], shape[2]]
            or source_row["source-output"]["shape"] != [shape[0], shape[1]]
            or source_row["activation"]["sha256"] != format_row["activation_sha256"]
        ):
            raise ValueError(f"pi0.5 source projection fixture differs: {name}")
        if name == "q":
            continue
        operands = data[f"pi_expert_{name}_operands"]
        profile = data[f"pi_expert_{name}_profile"]
        raw_profile = data[f"pi_expert_{name}_raw_profile"]
        verified = data[f"pi_expert_{name}_verification"]
        baseline = next(row for row in format_row["rows"] if row["axis"] == "baseline")
        expected_operand_kind = (
            f"public_pi05_checkpoint_{name}_weight_and_seeded_source_activation_e4m3; not representative calibration"
        )
        correction = profile.get("descriptive_label_correction", {})
        if (
            operands["schema"] != "merlin.atlas_real_projection_operands.v1"
            or operands["scope"]
            != f"pi05_expert_layer_0_{name}_projection_real_checkpoint_weight_seeded_source_activation"
            or operands["matrix_shape"] != shape
            or operands["source_fixture_sha256"] != checksums["pi_expert_application_fixture"]["sha256"]
            or operands["source_report_sha256"] != checksums["pi_expert_checkpoint_source"]["sha256"]
            or operands["activation_e8m0_code"] != baseline["activation"]["e8m0_code"]
            or operands["weight_e8m0_code"] != baseline["weight"]["e8m0_code"]
            or abs(operands["format_error_rms"] - baseline["output_error"]["rms"]) > 1e-6
            or operands.get("projection_fixture_sha256")
            != (checksums["pi_expert_projection_source"]["sha256"] if name in ("o", "gate", "up", "down") else None)
            or operands["atlas_execution"]
            or operands["source_layer_equivalence_qualified"]
            or profile["schema"] != "atlas.real_checkpoint_projection_profile.v1"
            or profile["scope"] != "one_real_checkpoint_projection_complete_shape"
            or profile["operand_kind"] != expected_operand_kind
            or profile["source_shape"] != shape
            or profile["body_shape"] != shape
            or profile["launch_counts"] != [1, 1]
            or profile["measured_launch_counts"] != [1, 1]
            or profile["real_operand_manifest_sha256"] != checksums[f"pi_expert_{name}_operands"]["sha256"]
            or profile["memory_contract"]["curve_sha256"] != q_profile["memory_contract"]["curve_sha256"]
            or profile["memory_contract"]["numerics"] != "rtl"
            or profile["memory_contract"]["backend"] != "CurveMemoryBackend"
            or profile["rtl_status"] != "unverified"
            or not profile["repeatability"]["passed"]
            or len(profile["samples"]) != 2
            or any(sample["output_sha256"] != profile["samples"][0]["output_sha256"] for sample in profile["samples"])
            or correction.get("raw_receipt_sha256") != checksums[f"pi_expert_{name}_raw_profile"]["sha256"]
            or correction.get("field") != "operand_kind"
            or correction.get("old") != raw_profile["operand_kind"]
            or correction.get("new") != expected_operand_kind
            or correction.get("measurement_fields_changed")
            or any(raw_profile[key] != profile[key] for key in raw_profile if key != "operand_kind")
            or verified["schema"] != "merlin.atlas_pi05_real_expert_projection_verification.v1"
            or verified["receipt_sha256"] != checksums[f"pi_expert_{name}_profile"]["sha256"]
            or verified["operand_manifest_sha256"] != checksums[f"pi_expert_{name}_operands"]["sha256"]
            or verified["program_sha256"] != profile["program_sha256"]
            or verified["output_sha256"] != profile["samples"][0]["output_sha256"]
            or verified["device_cycles"] != [sample["device_cycles"] for sample in profile["samples"]]
            or verified["rtl_fma_sampled_mac_checks"] != 5
            or verified["rtl_timing_measured"]
            or verified["source_layer_equivalence_qualified"]
        ):
            raise ValueError(f"pi0.5 checkpoint projection receipt changed scope: {name}")
    projection_keys = ("gemma_projection", "pi_projection", *(key for keys in MEASURED_SWEEP.values() for key in keys))
    for key in projection_keys:
        profile = data[key]
        if profile["operand_kind"] != "deterministic_synthetic_admitted_e4m3; not model accuracy":
            raise ValueError(f"{key} no longer matches the documented operand scope")
        if profile["memory_contract"]["backend"] != "CurveMemoryBackend":
            raise ValueError(f"{key} uses a different memory backend")
        if profile["memory_contract"]["numerics"] != "rtl":
            raise ValueError(f"{key} does not use RTL numeric mode")
        if profile["memory_contract"]["curve_sha256"] != (
            "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
        ):
            raise ValueError(f"{key} uses a different calibrated DMA curve")
        if profile["rtl_status"] != "unverified":
            raise ValueError(f"{key} RTL status changed; update the meeting brief")
        if len(profile["samples"]) != 2 or not profile["repeatability"]["passed"]:
            raise ValueError(f"{key} is missing repeatable cold and warm samples")
        if not profile["correctness"].startswith("all panels"):
            raise ValueError(f"{key} lacks complete panel checks")
    if len({data[key]["model_revision"] for key in projection_keys}) != 1:
        raise ValueError("projection profiles use different npu_model revisions")
    verification = data["profile_verification"]
    if (
        verification["complete_receipts_independently_verified"] != 10
        or verification["score_bodies_checked"] != 2
        or verification["rtl_cycles_measured"]
        or len(verification["results"]) != 11
        or verification["model_revision"] != data["gemma_projection"]["model_revision"]
        or verification["memory_curve_sha256"] != data["gemma_projection"]["memory_contract"]["curve_sha256"]
    ):
        raise ValueError("meeting profile verification summary changed")
    source_by_path = {record["path"]: name for name, record in checksums.items()}
    for row in verification["results"]:
        key = source_by_path.get(row["name"] + ".json")
        if (
            key is None
            or row["receipt_sha256"] != checksums[key]["sha256"]
            or row["compiled_program_sha256"] != data[key]["program_sha256"]
            or row["rtl_status"] != "unverified"
        ):
            raise ValueError(f"profile verification does not match evidence: {row['name']}")
    score = data["gemma_score_body"]
    if (
        score["probe_scope"] != "whole_shape_nonstreamed"
        or score["source_shape"] != [1, 160, 256]
        or score["correctness"] != "passed"
        or len(score["device_cycles"]) != 2
        or score["model_revision"] != data["gemma_projection"]["model_revision"]
        or score["memory_contract"]["backend_class"] != "CurveMemoryBackend"
        or score["memory_contract"]["numerics"] != "rtl"
        or score["memory_contract"]["curve_sha256"] != data["gemma_projection"]["memory_contract"]["curve_sha256"]
    ):
        raise ValueError("Gemma score-body receipt changed scope or memory contract")
    score = data["pi_score_projection"]
    if (
        score["source_shape"] != [50, 1018, 256]
        or score["launch_counts"] != [1, 2]
        or score["warmup_complete_shapes"] != 1
        or not score["repeatability"]["passed"]
        or score["memory_contract"] != data["pi_projection"]["memory_contract"]
        or score["model_revision"] != data["pi_projection"]["model_revision"]
    ):
        raise ValueError("π₀.₅ score-body receipt changed scope or memory contract")
    for case_index, key in ATTENTION_MEASURED.items():
        profile = data[key]
        case = data["attention_ablation"]["cases"][case_index]
        memory = profile["memory_contract"]
        streamed = "samples" in profile
        cycles = [sample["device_cycles"] for sample in profile["samples"]] if streamed else profile["device_cycles"]
        if (
            case["status"] != "compiled_diagnostic"
            or not case["machine_stream_checked"]
            or profile["source_shape"] != case["shape"]
            or profile["program_sha256"] not in case["binary_sha256"]
            or profile["model_revision"] != data["gemma_projection"]["model_revision"]
            or memory.get("backend_class", memory.get("backend")) != "CurveMemoryBackend"
            or memory["numerics"] != "rtl"
            or memory["curve_sha256"] != data["gemma_projection"]["memory_contract"]["curve_sha256"]
            or len(cycles) != 2
            or cycles[0] != cycles[1]
        ):
            raise ValueError(f"{key} is not a repeatable measurement of checked case {case_index}")
        if streamed:
            if (
                profile["warmup_complete_shapes"] != 1
                or not profile["repeatability"]["passed"]
                or not profile["correctness"].startswith("all panels")
                or profile["rtl_status"] != "unverified"
            ):
                raise ValueError(f"{key} is missing complete-shape correctness or warmup")
        elif profile["probe_scope"] != "whole_shape_nonstreamed" or profile["correctness"] != "passed":
            raise ValueError(f"{key} is not a checked nonstreamed score body")
    sweep_verification = data["attention_sweep_verification"]
    if (
        sweep_verification["measured_score_shapes"] != len(ATTENTION_MEASURED)
        or sweep_verification["independent_complete_receipts"] != 7
        or sweep_verification["rtl_cycles_measured"]
        or sweep_verification["model_revision"] != data["gemma_projection"]["model_revision"]
        or sweep_verification["memory_curve_sha256"] != data["gemma_projection"]["memory_contract"]["curve_sha256"]
    ):
        raise ValueError("attention sweep verification scope or model contract changed")
    verified_cases = {row["case"]: row for row in sweep_verification["results"]}
    if len(verified_cases) != len(ATTENTION_MEASURED):
        raise ValueError("attention sweep verification has missing or repeated cases")
    for index, key in ATTENTION_MEASURED.items():
        row = verified_cases[f"case-{index:03d}"]
        profile = data[key]
        cycles = (
            [sample["device_cycles"] for sample in profile["samples"]]
            if "samples" in profile
            else profile["device_cycles"]
        )
        if (
            row["receipt_sha256"] != checksums[key]["sha256"]
            or row["program_sha256"] != profile["program_sha256"]
            or row["source_shape"] != profile["source_shape"]
            or row["model_cycles"] != cycles
            or row["rtl_status"] != "unverified"
        ):
            raise ValueError(f"attention sweep verification differs at case {index}")
    host = data["host_isa_diagnostic"]
    if host["rtl_cycles_measured"] or host["host_cycles_measured"] or len(host["entries"]) != 2:
        raise ValueError("host ISA diagnostic scope changed")
    for entry, key in zip(host["entries"], ("gemma_projection", "pi_projection"), strict=True):
        profile = data[key]
        launch = profile["samples"][0]["launches"][0]
        if (
            entry["status"] != "PASS_QEMU_HOST_NPU_MODEL_DEVICE"
            or entry["host_result"] != 0
            or entry["starts"] != 1
            or entry["matching_profile_sample"] != 0
            or entry["matching_profile_launch"] != 0
            or entry["model_cycles"] != launch["device_cycles"]
            or entry["dma_bytes"] != {"load": launch["dma_load_bytes"], "store": launch["dma_store_bytes"]}
            or entry["program_sha256"] != profile["program_sha256"]
            or entry["model_revision"] != profile["model_revision"]
            or entry["memory_curve_sha256"] != profile["memory_contract"]["curve_sha256"]
            or entry["numeric_mode"] != "rtl"
        ):
            raise ValueError(f"host ISA receipt does not match {key} first launch")
    mask = data["pi_mask_probe"]
    if (
        mask["openpi_commit"] != "215abfb217dbac7d5f1273282331b9b1866c0479"
        or mask["openpi_source_sha256"] != "dcd7b6f508808ce4b7170a1720a4c62c6da04edae3652d16c94a469dca924e16"
        or mask["mask_sentinel_f32_bits"] != "0xff333332"
        or mask["all_masked_row_softmax_f32"] != [0.5, 0.5]
        or mask["guard_max_equals_negative_infinity"]
    ):
        raise ValueError("π₀.₅ source mask numerical probe changed")
    patch = data["patch_matrix_ablation"]
    identity = data["patch_matrix_identity"]
    if (
        patch["flattened_matrix_shape"] != [256, 1152, 588]
        or patch["atlas_opt_sha256"] != data["gemm_ablation"]["atlas_opt_sha256"]
        or patch["atlas_emit_sha256"] != data["gemm_ablation"]["atlas_emit_sha256"]
        or patch["snapshot_manifest_sha256"] != data["gemm_ablation"]["snapshot_manifest_sha256"]
        or len(patch["cases"]) != 13
        or any(case["status"] != "compiled_diagnostic" or not case["machine_stream_checked"] for case in patch["cases"])
        or patch["cases"][0]["shape"] != [256, 1152, 588]
        or patch["cases"][0]["launch_count"] != 12
        or identity["openpi_commit"] != mask["openpi_commit"]
        or identity["siglip_source_sha256"] != "ef2e99500f263fdd78db9d4d9a255e29d844eb92f53c25ad640f8056700ef84b"
        or identity["patch_matrix_shape"] != [1, 256, 588]
        or identity["input_image_bytes_f32"] != identity["unfolded_patch_bytes_f32"]
        or identity["max_abs_error_f32"] > 1e-4
    ):
        raise ValueError("π₀.₅ patch matrix ablation or source identity changed")
    patch_synthetic = data["patch_matrix_synthetic"]
    patch_synthetic_verify = data["patch_matrix_synthetic_verification"]
    if (
        patch_synthetic["source_shape"] != patch["flattened_matrix_shape"]
        or patch_synthetic["program_sha256"] not in patch["cases"][0]["binary_sha256"]
        or patch_synthetic["memory_contract"] != data["pi_projection"]["memory_contract"]
        or patch_synthetic["model_revision"] != data["pi_projection"]["model_revision"]
        or patch_synthetic["launch_counts"] != [2, 6]
        or len(patch_synthetic["samples"]) != 2
        or not patch_synthetic["repeatability"]["passed"]
        or not patch_synthetic["correctness"].startswith("all panels")
        or patch_synthetic_verify["status"] != "verified"
        or patch_synthetic_verify["samples"] != [row["device_cycles"] for row in patch_synthetic["samples"]]
        or patch_synthetic_verify["program_sha256"] != patch_synthetic["program_sha256"]
    ):
        raise ValueError("π₀.₅ patch matrix synthetic profile or independent verifier changed")
    for label, key, case_index in PATCH_MEASURED_VARIANTS:
        profile = data[key]
        verify = data[f"{key}_verification"]
        case = patch["cases"][case_index]
        if (
            profile["source_shape"] != case["shape"]
            or profile["program_sha256"] not in case["binary_sha256"]
            or profile["memory_contract"] != patch_synthetic["memory_contract"]
            or profile["model_revision"] != patch_synthetic["model_revision"]
            or len(profile["samples"]) != 2
            or not profile["repeatability"]["passed"]
            or not profile["correctness"].startswith("all panels")
            or len(profile["samples"][0]["launches"]) != case["launch_count"]
            or verify["status"] != "verified"
            or verify["source_shape"] != case["shape"]
            or verify["program_sha256"] != profile["program_sha256"]
            or verify["samples"] != [row["device_cycles"] for row in profile["samples"]]
        ):
            raise ValueError(f"π₀.₅ {label} measured matrix-body variant is inconsistent")
    patch_real = data["patch_matrix_real_first"]
    patch_real_verify = data["patch_matrix_real_first_verification"]
    patch_prep = data["patch_matrix_real_prepare"]
    mac = data["patch_mac_prefix"]
    if (
        patch_real["scope"] != "one_real_camera_first_matrix_panel"
        or patch_real["source_shape"] != patch_synthetic["source_shape"]
        or patch_real["program_sha256"] != patch_synthetic["program_sha256"]
        or patch_real["memory_contract"] != patch_synthetic["memory_contract"]
        or patch_real["measured_launch_counts"] != [1, 1]
        or len(patch_real["samples"]) != 2
        or not patch_real["repeatability"]["passed"]
        or patch_real_verify["receipt_sha256"] != checksums["patch_matrix_real_first"]["sha256"]
        or patch_real_verify["program_sha256"] != patch_real["program_sha256"]
        or patch_real_verify["measured_shape"] != [128, 192, 588]
        or patch_real_verify["device_cycles"] != [row["device_cycles"] for row in patch_real["samples"]]
        or patch_real_verify["rtl_fma_sampled_mac_checks"] < 6
        or patch_prep["camera"] != "cam_high"
        or patch_prep["openpi_commit"] != mask["openpi_commit"]
        or patch_prep["matrix_operands"]["manifest_sha256"] != patch_real["real_operand_manifest_sha256"]
        or mac["measured_output_sha256"] != patch_real_verify["output_sha256"]
        or mac["operand_manifest_sha256"] != patch_real["real_operand_manifest_sha256"]
        or mac["exact_rtl_mac_matches_at_full_k"] != mac["sampled_coordinates"]
        or [row["k_prefix"] for row in mac["rows"]] != [32, 64, 128, 256, 384, 588]
    ):
        raise ValueError("π₀.₅ real patch panel, operand receipt, or RTL arithmetic probe changed")
    patch_full = data["patch_matrix_real_full"]
    patch_full_verify = data["patch_matrix_real_full_verification"]
    if (
        patch_full["scope"] != "one_real_camera_flattened_matrix_body"
        or patch_full["source_shape"] != patch_real["source_shape"]
        or patch_full["program_sha256"] != patch_real["program_sha256"]
        or patch_full["memory_contract"] != patch_real["memory_contract"]
        or patch_full["real_operand_manifest_sha256"] != patch_real["real_operand_manifest_sha256"]
        or patch_full["measured_launch_counts"] != patch_synthetic["launch_counts"]
        or len(patch_full["samples"]) != 2
        or not patch_full["repeatability"]["passed"]
        or len(patch_full["samples"][0]["launches"]) != 12
        or patch_full_verify["receipt_sha256"] != checksums["patch_matrix_real_full"]["sha256"]
        or patch_full_verify["program_sha256"] != patch_full["program_sha256"]
        or patch_full_verify["operand_manifest_sha256"] != patch_full["real_operand_manifest_sha256"]
        or patch_full_verify["measured_shape"] != [256, 1152, 588]
        or patch_full_verify["device_cycles"] != [row["device_cycles"] for row in patch_full["samples"]]
        or len(patch_full_verify["panel_rows"]) != 12
        or patch_full_verify["rtl_fma_sampled_mac_checks"] < 6
    ):
        raise ValueError("π₀.₅ complete real patch matrix body has mismatched evidence")
    rtl_profile = data["patch_real_rtl_fixture_profile"]
    rtl_verify = data["patch_real_rtl_fixture_verification"]
    rtl_audit = data["patch_real_rtl_fixture_audit"]
    if (
        rtl_profile["program_sha256"] != patch_real["program_sha256"]
        or rtl_profile["real_operand_manifest_sha256"] != patch_real["real_operand_manifest_sha256"]
        or [row["output_sha256"] for row in rtl_profile["samples"]]
        != [row["output_sha256"] for row in patch_real["samples"]]
        or rtl_verify["receipt_sha256"] != checksums["patch_real_rtl_fixture_profile"]["sha256"]
        or rtl_verify["output_sha256"] != patch_real_verify["output_sha256"]
        or rtl_audit["model_receipt_sha256"] != checksums["patch_real_rtl_fixture_profile"]["sha256"]
        or rtl_audit["model_verification_sha256"] != checksums["patch_real_rtl_fixture_verification"]["sha256"]
        or rtl_audit["program_sha256"] != patch_real["program_sha256"]
        or rtl_audit["expected_output_sha256"] != patch_real_verify["output_sha256"]
        or rtl_audit["memory_curve_sha256"] != patch_real["memory_contract"]["curve_sha256"]
        or rtl_audit["model_numeric_mode"] != "rtl"
        or rtl_audit["rtl_root_revision"] != "0079c0541111197741a231c002e3843fa6f545b2"
        or rtl_audit["rtl_status"] != "not_run_missing_dependencies"
        or rtl_audit["rtl_cycles"] is not None
        or rtl_audit["fixture_input_chunks"] != 95
        or rtl_audit["expected_bf16_cells"] != 24576
    ):
        raise ValueError("real patch RTL fixture audit changed or implies an unrun comparison")
    mxu = data["patch_mxu_comparison"]
    mxu_verify = data["patch_mxu_comparison_verification"]
    mxu0 = mxu["mxu0_same_tile_model"]
    if (
        mxu["scope"] != "one real 32x32 patch matrix output tile; hand-scheduled diagnostic, not semantic selection"
        or mxu["operand_manifest_sha256"] != patch_real["real_operand_manifest_sha256"]
        or mxu["model_revision"] != patch_real["model_revision"]
        or mxu["memory_contract"]["curve_sha256"] != patch_real["memory_contract"]["curve_sha256"]
        or mxu["memory_contract"]["numerics"] != "rtl"
        or mxu["compiled_timing_checked"] is not True
        or mxu["npu_model_words_equal"] is not True
        or mxu["model_measured"] is not True
        or mxu["rtl_measured"] is not False
        or mxu["same_physical_e4m3_input_bytes"] is not True
        or mxu0["memory_contract"] != mxu["memory_contract"]
        or len(mxu["samples"]) != 2
        or len(mxu0["samples"]) != 2
        or mxu0["samples"][0]["output_sha256"] != mxu["mxu0_first_output_tile_sha256"]
        or mxu["samples"][0]["dma_bytes_by_operand"] != mxu0["samples"][0]["dma_bytes_by_operand"]
        or mxu_verify["receipt_sha256"] != checksums["patch_mxu_comparison"]["sha256"]
        or mxu_verify["program_sha256"] != mxu["program_sha256"]
        or mxu_verify["mxu0_program_sha256"] != mxu["mxu0_same_tile_program_sha256"]
        or mxu_verify["operand_manifest_sha256"] != mxu["operand_manifest_sha256"]
        or mxu_verify["same_physical_e4m3_input_bytes"] is not True
        or mxu_verify["same_dma_bytes_by_operand"] is not True
        or mxu_verify["exact_bf16_cells_checked"] != 1024
        or mxu_verify["bf16_mismatches"] != 0
        or mxu_verify["model_cycles"] != [sample["device_cycles"] for sample in mxu["samples"]]
        or mxu_verify["mxu0_model_cycles"] != [sample["device_cycles"] for sample in mxu0["samples"]]
        or mxu_verify["status"] != "verified_model_against_rtl_arithmetic_mirror"
        or mxu_verify["mxu1_source_rms_reduction_fraction"] <= 0
    ):
        raise ValueError("real same-tile MXU0/MXU1 comparison is incomplete or inconsistent")
    mxu_full = data["patch_mxu1_real_matrix"]
    mxu_full_verify = data["patch_mxu1_real_matrix_verification"]
    mxu_full_operands = data["patch_mxu1_real_operand_manifest"]
    mxu_native_inputs = data["patch_mxu1_native_input_equivalence"]
    if (
        mxu_full["schema"] != "merlin.atlas_pi05_real_patch_mxu1_matrix_body.v1"
        or mxu_full["scope"] != "hand-scheduled MXU1 real patch matrix body, not full convolution or semantic selection"
        or mxu_full["complete"] is not True
        or mxu_full["matrix_shape"] != [256, 1152, 588]
        or mxu_full["tile_shape"] != [32, 32, 588]
        or mxu_full["tiles_measured"] != 288
        or len(mxu_full["tiles"]) != 288
        or mxu_full["tile_probe_sha256"] != checksums["patch_mxu_comparison"]["sha256"]
        or mxu_full["tile_program_sha256"] != mxu["program_sha256"]
        or mxu_full["operand_manifest_sha256"] != mxu["operand_manifest_sha256"]
        or mxu_full["operand_manifest_sha256"] != checksums["patch_mxu1_real_operand_manifest"]["sha256"]
        or mxu_full_operands["matrix_shape"] != [256, 1152, 588]
        or mxu_full["model_revision"] != mxu["model_revision"]
        or mxu_full["memory_contract"] != mxu["memory_contract"]
        or mxu_full["warmup_per_tile"] != 0
        or mxu_full["repetitions_per_tile"] != 2
        or mxu_full["rtl_measured"] is not False
        or mxu_full["aggregate_model_cycles"] != [mxu_full_verify["aggregate_model_cycles"]] * 2
        or mxu_full_verify["receipt_sha256"] != checksums["patch_mxu1_real_matrix"]["sha256"]
        or mxu_full_verify["output_sha256"] != mxu_full["output_sha256"]
        or mxu_full_verify["aggregate_dma_bytes_by_operand"]
        != {key: value[0] for key, value in mxu_full["aggregate_dma_bytes_by_operand"].items()}
        or mxu_full_verify["aggregate_dma_bytes_by_operand"]["activation_load"]
        != patch_full["samples"][0]["dma_bytes_by_operand"]["activation_load"]
        or mxu_full_verify["aggregate_dma_bytes_by_operand"]["weight_load"]
        != patch_full["samples"][0]["dma_bytes_by_operand"]["weight_load"]
        or mxu_full_verify["aggregate_dma_bytes_by_operand"]["store"]
        != patch_full["samples"][0]["dma_bytes_by_operand"]["output_store"]
        or mxu_full_verify["tiles_checked"] != 288
        or mxu_full_verify["output_bf16_cells_checked"] != 256 * 1152
        or mxu_full_verify["rtl_arithmetic_mirror_cells_checked"] != 1440
        or mxu_full_verify["rtl_arithmetic_mirror_mismatches"] != 0
        or mxu_full_verify["status"] != "verified_complete_model_body_and_sampled_rtl_arithmetic_mirror"
        or mxu_full_verify["rtl_measured"] is not False
        or len(mxu_full_verify["panel_rows"]) != 12
        or mxu_full["tiles"][0]["output_sha256"] != mxu["samples"][0]["output_sha256"]
        or mxu_native_inputs["status"] != "all_real_patch_tiles_match_native_mxu0_physical_bytes"
        or mxu_native_inputs["output_tiles_checked"] != 288
        or mxu_native_inputs["same_physical_e4m3_bytes"] is not True
        or mxu_native_inputs["operand_manifest_sha256"] != mxu_full["operand_manifest_sha256"]
        or mxu_native_inputs["mxu1_tile_probe_sha256"] != mxu_full["tile_probe_sha256"]
        or mxu_native_inputs["native_full_receipt_sha256"] != checksums["patch_matrix_real_full"]["sha256"]
        or mxu_native_inputs["native_full_program_sha256"] != patch_full["program_sha256"]
        or mxu_full_verify["error_vs_source_f32"]["rms"] >= patch_full_verify["error_vs_source_f32"]["rms"]
    ):
        raise ValueError("full real MXU1 patch matrix evidence is incomplete or inconsistent")
    for side, camera in (("left", "cam_left_wrist"), ("right", "cam_right_wrist")):
        report = data[f"patch_{side}_format"]
        body = data[f"patch_{side}_mxu1"]
        check = data[f"patch_{side}_mxu1_verification"]
        operands = data[f"patch_{side}_operand_manifest"]
        if (
            report["schema"] != "merlin.atlas_pi05_public_vision_format_probe.v1"
            or report["camera"] != camera
            or report["checkpoint_manifest_sha256"] != patch_prep["checkpoint_manifest_sha256"]
            or report["source_weight_sha256"] != patch_prep["source_weight_sha256"]
            or report["matrix_operands"]["manifest_sha256"] != checksums[f"patch_{side}_operand_manifest"]["sha256"]
            or body["schema"] != mxu_full["schema"]
            or body["scope"] != mxu_full["scope"]
            or body["complete"] is not True
            or body["matrix_shape"] != mxu_full["matrix_shape"]
            or body["tiles_measured"] != 288
            or body["tile_probe_sha256"] != checksums["patch_mxu_comparison"]["sha256"]
            or body["tile_program_sha256"] != mxu_full["tile_program_sha256"]
            or body["operand_manifest_sha256"] != checksums[f"patch_{side}_operand_manifest"]["sha256"]
            or body["observation_report_sha256"] != checksums[f"patch_{side}_format"]["sha256"]
            or body["memory_contract"] != mxu_full["memory_contract"]
            or body["model_revision"] != mxu_full["model_revision"]
            or body["rtl_measured"] is not False
            or body["aggregate_model_cycles"][0] != body["aggregate_model_cycles"][1]
            or check["status"] != mxu_full_verify["status"]
            or check["receipt_sha256"] != checksums[f"patch_{side}_mxu1"]["sha256"]
            or check["output_sha256"] != body["output_sha256"]
            or check["tiles_checked"] != 288
            or check["output_bf16_cells_checked"] != 256 * 1152
            or check["rtl_arithmetic_mirror_cells_checked"] != 1440
            or check["rtl_arithmetic_mirror_mismatches"] != 0
            or check["aggregate_model_cycles"] != body["aggregate_model_cycles"][0]
            or check["rtl_measured"] is not False
            or operands["matrix_shape"] != mxu_full_operands["matrix_shape"]
            or operands["files"]["weights-e4m3.bin"]["sha256"]
            != mxu_full_operands["files"]["weights-e4m3.bin"]["sha256"]
            or operands["files"]["bias-f32.bin"]["sha256"] != mxu_full_operands["files"]["bias-f32.bin"]["sha256"]
            or operands["image_e8m0_code"] != mxu_full_operands["image_e8m0_code"]
            or operands["weight_e8m0_code"] != mxu_full_operands["weight_e8m0_code"]
        ):
            raise ValueError(f"{camera} matrix body or independent verification is incomplete")
    scale_prepare = data["patch_matrix_scale_prepare"]
    scale_rows = {row["name"]: row for row in scale_prepare["matrix_scale_variants"]}
    if (
        set(scale_rows) != {"baseline", *PATCH_SCALE_VARIANTS}
        or scale_rows["baseline"]["manifest_sha256"] != patch_real["real_operand_manifest_sha256"]
        or scale_prepare["checkpoint_manifest_sha256"] != patch_prep["checkpoint_manifest_sha256"]
        or scale_prepare["camera_sha256"] != patch_prep["camera_sha256"]
    ):
        raise ValueError("π₀.₅ real patch scale sweep changed source operands")
    for name in PATCH_SCALE_VARIANTS:
        profile = data[f"patch_scale_{name}_profile"]
        verify = data[f"patch_scale_{name}_verification"]
        factor = scale_rows[name]
        if (
            profile["scope"] != patch_real["scope"]
            or profile["source_shape"] != patch_real["source_shape"]
            or profile["program_sha256"] != patch_real["program_sha256"]
            or profile["memory_contract"] != patch_real["memory_contract"]
            or profile["real_operand_manifest_sha256"] != factor["manifest_sha256"]
            or profile["measured_launch_counts"] != [1, 1]
            or len(profile["samples"]) != 2
            or not profile["repeatability"]["passed"]
            or verify["receipt_sha256"] != checksums[f"patch_scale_{name}_profile"]["sha256"]
            or verify["operand_manifest_sha256"] != factor["manifest_sha256"]
            or verify["program_sha256"] != profile["program_sha256"]
            or verify["device_cycles"] != [row["device_cycles"] for row in profile["samples"]]
            or verify["measured_shape"] != patch_real_verify["measured_shape"]
            or verify["rtl_fma_sampled_mac_checks"] < 6
        ):
            raise ValueError(f"π₀.₅ real patch scale variant {name} has mismatched evidence")
    baseline = data["pi_projection"]["source_shape"]
    for axis, keys in MEASURED_SWEEP.items():
        dimension = "MNK".index(axis)
        for key in keys:
            shape = data[key]["source_shape"]
            changed_axes = sum(value != base for value, base in zip(shape, baseline, strict=True))
            if changed_axes != 1 or shape[dimension] == baseline[dimension]:
                raise ValueError(f"{key} is not a one-axis {axis} ablation")
            if any(shape[i] != baseline[i] for i in range(3) if i != dimension):
                raise ValueError(f"{key} changes another axis")
    for key in ("pi_projection", *(key for keys in MEASURED_SWEEP.values() for key in keys)):
        profile = data[key]
        matching = [
            case
            for case in data["gemm_ablation"]["cases"]
            if case["anchor"] == "pi05_expert_gate" and case["shape"] == profile["source_shape"]
        ]
        if (
            len(matching) != 1
            or matching[0]["status"] != "compiled_diagnostic"
            or not matching[0]["machine_stream_checked"]
            or profile["program_sha256"] not in matching[0]["binary_sha256"]
        ):
            raise ValueError(f"{key} does not match the checked compiler ablation")
    for key, anchor in (("gemma_score_body", "gemma_decode_score"), ("pi_score_projection", "pi05_expert_score")):
        profile = data[key]
        matching = [
            case
            for case in data["attention_ablation"]["cases"]
            if case["anchor"] == anchor and case["shape"] == profile["source_shape"]
        ]
        if (
            len(matching) != 1
            or matching[0]["status"] != "compiled_diagnostic"
            or not matching[0]["machine_stream_checked"]
            or profile["program_sha256"] not in matching[0]["binary_sha256"]
        ):
            raise ValueError(f"{key} does not match the checked attention-score ablation")
    for frontend, application in (
        ("gemma_one_layer_frontend", "gemma_one_layer_application"),
        ("pi_one_layer_frontend", "pi_one_layer_application"),
    ):
        if data[frontend]["linalg_sha256"] != data[application]["linalg_sha256"]:
            raise ValueError(f"{frontend} and {application} refer to different Linalg bytes")
        if data[application]["model_execution"] or data[application]["numerical_qualification"]:
            raise ValueError(f"{application} is no longer purely diagnostic")
    return data, checksums


def validate_ledger_tables(data: dict, operand_csv: Path) -> int:
    operations = data["ledger"]["operations"]
    layers = data["ledger"]["layers"]
    flops_by_phase = Counter()
    bytes_by_phase = Counter()
    expected_edges = 0
    complete_bytes = {}
    for op in operations:
        phase = op["phase"]
        repeats = op["workload_repetitions"]
        expected_edges += len(op["inputs"]) + len(op["outputs"])
        if op["source_flops_per_call"] is not None:
            flops_by_phase[phase] += repeats * op["source_flops_per_call"]
        if op["source_logical_tensor_bytes_per_call"] is not None:
            bytes_by_phase[phase] += repeats * op["source_logical_tensor_bytes_per_call"]
            complete_bytes[phase, op["fx_call_index"]] = repeats * op["source_logical_tensor_bytes_per_call"]
    layer_flops = Counter()
    layer_bytes = Counter()
    for row in layers:
        layer_flops[row["phase"]] += row["known_workload_flops"]
        layer_bytes[row["phase"]] += row["source_logical_tensor_bytes"]
    if flops_by_phase != layer_flops or bytes_by_phase != layer_bytes:
        raise ValueError("operation and layer work totals disagree")
    edge_counts = Counter()
    complete_edge_bytes = Counter()
    with operand_csv.open(newline="") as f:
        for edge in csv.DictReader(f):
            key = edge["phase"], int(edge["fx_call_index"])
            edge_counts[key] += 1
            if key in complete_bytes:
                complete_edge_bytes[key] += int(edge["workload_logical_bytes"])
    if sum(edge_counts.values()) != expected_edges or complete_edge_bytes != complete_bytes:
        raise ValueError("operation and operand-edge totals disagree")
    return expected_edges


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.18,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.hashsalt": "atlas-bringup-meeting-v1",
        }
    )


def save(fig, path: Path) -> None:
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", metadata={"Date": None})
    fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def workload_figure(data: dict, out: Path) -> None:
    rows = data["demand"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x = list(range(len(PHASES)))
    bottom = [0.0] * len(PHASES)
    for family in ("gemm", "attention", "conv_patch"):
        vals = [
            sum(row["flops"] or 0 for row in rows if row["phase"] == phase and row["family"] == family) / 1e12
            for phase in PHASES
        ]
        axes[0].bar(x, vals, bottom=bottom, label=family, color=FAMILY_COLORS[family])
        bottom = [a + b for a, b in zip(bottom, vals)]
    axes[0].set_ylabel("Known source arithmetic (TFLOPs / planned workload)")
    axes[0].legend(frameon=False)
    axes[0].set_title("Matrix/patch arithmetic by phase")
    families = ("gemm", "attention", "rmsnorm", "residual_add", "rope", "conv_patch")
    width = 0.12
    for i, family in enumerate(families):
        vals = [
            sum(row["calls"] for row in rows if row["phase"] == phase and row["family"] == family) for phase in PHASES
        ]
        axes[1].bar([j + (i - 2.5) * width for j in x], vals, width, label=family)
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_ylabel("Planned source-family calls (log scale)")
    axes[1].set_title("Repeated work by family")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    for ax in axes:
        ax.set_xticks(x, PHASE_LABELS, rotation=22, ha="right")
    fig.suptitle("Source-derived workload composition; no Atlas execution implied")
    fig.tight_layout()
    save(fig, out / "01_workload_composition")


def shape_figure(data: dict, out: Path) -> None:
    rows = [r for r in data["demand"]["rows"] if r["family"] == "gemm"]
    fig, ax = plt.subplots(figsize=(10.5, 7))
    for phase, label, color in zip(PHASES, PHASE_LABELS, PHASE_COLORS):
        selected = [r for r in rows if r["phase"] == phase]
        if not selected:
            continue
        ax.scatter(
            [r["geometry"]["M"] for r in selected],
            [r["geometry"]["N"] for r in selected],
            s=[max(22, min(500, 14 * math.sqrt(r["calls"]))) for r in selected],
            c=color,
            label=label,
            alpha=0.72,
            edgecolors="black",
            linewidths=0.3,
        )
    ax.set(xscale="log", yscale="log", xlabel="GEMM M (tokens / rows)", ylabel="GEMM N (output channels)")
    ax.legend(frameon=False)
    ax.set_title(
        f"All {len(rows)} source-derived GEMM family rows\n"
        "Bubble area reflects planned call count; K remains in the CSV"
    )
    fig.tight_layout()
    save(fig, out / "02_gemm_shape_distribution")

    attn = [r for r in data["demand"]["rows"] if r["family"] == "attention"]
    conv = [r for r in data["demand"]["rows"] if r["family"] == "conv_patch"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for phase, label, color in zip(PHASES, PHASE_LABELS, PHASE_COLORS):
        selected = [r for r in attn if r["phase"] == phase]
        axes[0].scatter(
            [r["geometry"]["query_tokens"] for r in selected],
            [r["geometry"]["key_tokens"] for r in selected],
            s=[max(40, min(450, 20 * math.sqrt(r["calls"]))) for r in selected],
            color=color,
            label=label,
            alpha=0.75,
            edgecolors="black",
            linewidths=0.3,
        )
    axes[0].set(xscale="log", yscale="log", xlabel="Query length", ylabel="Key length")
    axes[0].set_title("Source-derived attention requests\nFull attention is not compiled")
    axes[0].legend(frameon=False, fontsize=8)
    if len(conv) != 1:
        raise ValueError("expected one π₀.₅ patch-convolution shape row")
    c = conv[0]
    g = c["geometry"]
    axes[1].axis("off")
    axes[1].text(
        0.05,
        0.78,
        "π₀.₅ vision patch convolution\n\n"
        f"{c['calls']} calls · input {g['input_channels']}×{g['input_height']}×{g['input_width']}\n"
        f"{g['output_channels']} output channels · {g['kernel'][0]}×{g['kernel'][1]} kernel\n"
        f"output {g['output_height']}×{g['output_width']}\n\n"
        "Compiler status: unsupported semantics\nNo Atlas convolution latency",
        transform=axes[1].transAxes,
        va="top",
        fontsize=12,
        bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f1f4f7", "edgecolor": "#cbd5df"},
    )
    fig.tight_layout()
    save(fig, out / "03_attention_and_convolution_shapes")


def axis_distribution_figure(data: dict, out: Path) -> None:
    configurations = (
        ("gemm", ("M", "N", "K"), "10_gemm_axis_distribution"),
        (
            "attention",
            ("query_tokens", "key_tokens", "head_dim", "kv_heads"),
            "11_attention_axis_distribution",
        ),
    )
    for family, axes_names, filename in configurations:
        rows = [r for r in data["demand"]["rows"] if r["family"] == family]
        fig, axes = plt.subplots(1, len(axes_names), figsize=(4.15 * len(axes_names), 5.2))
        for ax, axis in zip(axes, axes_names, strict=True):
            values = sorted({r["geometry"][axis] for r in rows})
            bottom = [0] * len(values)
            for phase, label, color in zip(PHASES, PHASE_LABELS, PHASE_COLORS, strict=True):
                counts = [
                    sum(r["calls"] for r in rows if r["phase"] == phase and r["geometry"][axis] == value)
                    for value in values
                ]
                ax.bar(range(len(values)), counts, bottom=bottom, color=color, label=label)
                bottom = [a + b for a, b in zip(bottom, counts)]
            ax.set_xticks(range(len(values)), [str(value) for value in values], rotation=45, ha="right")
            ax.set_yscale("symlog", linthresh=1)
            ax.set_title(axis.replace("_", " "))
            ax.set_ylabel("Planned source-family calls (log scale)")
        handles, labels = axes[-1].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, fontsize=8, ncol=4, loc="lower center")
        fig.suptitle(
            f"{family.upper()} shape axes across the selected workload\nSource-derived calls; no device latency implied"
        )
        fig.tight_layout(rect=(0, 0.08, 1, 0.93))
        save(fig, out / filename)


def ablation_figure(cases: list[dict], title: str, filename: str, out: Path) -> None:
    anchors = list(dict.fromkeys(row["anchor"] for row in cases))
    axes_names = ("M", "N", "K")
    fig, axes = plt.subplots(len(anchors), 3, figsize=(14, max(6, 2.65 * len(anchors))), squeeze=False)
    for i, anchor in enumerate(anchors):
        baseline = next(r for r in cases if r["anchor"] == anchor and r["axis"] == "baseline")
        for j, axis in enumerate(axes_names):
            ax = axes[i][j]
            selected = sorted(
                (r for r in cases if r["anchor"] == anchor and r["axis"] == axis), key=lambda r: r["value"]
            )
            x = [r["value"] for r in selected]
            y = [r["launch_count"] for r in selected]
            if selected:
                ax.plot(x, y, marker="o", color="#3569a8", linewidth=1.7)
            ax.axhline(baseline["launch_count"], color="#e38c3b", linestyle="--", linewidth=1)
            ax.axvline(baseline["shape"][j], color="#777", linestyle=":", linewidth=1)
            ax.set_title(f"{anchor.replace('_', ' ')} · {axis}", fontsize=10)
            ax.set_xlabel(f"{axis} dimension")
            ax.set_ylabel("Planned launches / call")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    fig.suptitle(title + "\nDiagnostic compiler plans; no cycle measurements", y=1.01)
    fig.tight_layout()
    save(fig, out / filename)


def scale_figure(data: dict, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), sharex="col")
    for column, (key, title) in enumerate(
        (("action_scale", "π₀.₅ action projection"), ("vision_scale", "π₀.₅ vision patch"))
    ):
        rows = data[key]["scale_ablation"]["rows"]
        for axis, color in (("activation", "#3569a8"), ("weight", "#e38c3b")):
            selected = sorted((r for r in rows if r["axis"] == axis), key=lambda r: r["offset"])
            axes[0][column].plot(
                [r["offset"] for r in selected],
                [r["output_error"]["mean_abs"] for r in selected],
                marker="o",
                label=axis,
                color=color,
            )
            axes[1][column].plot(
                [r["offset"] for r in selected],
                [100 * r[axis]["saturation_candidates"] / r[axis]["elements"] for r in selected],
                marker="o",
                label=axis,
                color=color,
            )
        axes[0][column].set_title(title)
        axes[1][column].set_xlabel("E8M0 exponent offset from fit baseline")
        for row in axes:
            row[column].axvline(0, color="#777", linestyle=":", linewidth=1)
            row[column].legend(frameon=False)
    axes[0][0].set_ylabel("Output mean absolute error")
    axes[1][0].set_ylabel("Saturation candidates (% of changed operand)")
    fig.suptitle(
        "Format-only scale sensitivity; ideal float math after E4M3 unpack\n"
        "One seeded action vector / one public image; no Atlas model accuracy"
    )
    fig.tight_layout()
    save(fig, out / "06_operand_scale_sensitivity")


def expert_checkpoint_scale_figure(data: dict, out: Path) -> None:
    """Show independent E8M0 A/W sweeps for the real-weight expert layer."""
    ablation = data["pi_expert_checkpoint_source"]["format_ablation"]
    names = list(sorted(ablation))
    choices = [
        ("activation", -2),
        ("activation", -1),
        ("baseline", 0),
        ("activation", 1),
        ("activation", 2),
        ("weight", -2),
        ("weight", -1),
        ("weight", 1),
        ("weight", 2),
    ]
    labels = ("A−2", "A−1", "base", "A+1", "A+2", "W−2", "W−1", "W+1", "W+2")
    matrix = []
    csv_rows = []
    for name in names:
        record = ablation[name]
        rows = {(row["axis"], row["offset"]): row for row in record["rows"]}
        if set(rows) != set(choices):
            raise ValueError(f"unexpected expert scale choices: {name}")
        source_rms = record["source_output_rms"]
        matrix.append([])
        for axis, offset in choices:
            row = rows[(axis, offset)]
            relative = row["output_error"]["rms"] / source_rms
            matrix[-1].append(relative)
            csv_rows.append(
                {
                    "projection": name,
                    "scale_axis": axis,
                    "e8m0_offset": offset,
                    "activation_e8m0_code": row["activation"]["e8m0_code"],
                    "weight_e8m0_code": row["weight"]["e8m0_code"],
                    "activation_saturation_candidates": row["activation"]["saturation_candidates"],
                    "weight_saturation_candidates": row["weight"]["saturation_candidates"],
                    "activation_flushed_nonzero": row["activation"]["flushed_nonzero"],
                    "weight_flushed_nonzero": row["weight"]["flushed_nonzero"],
                    "source_output_rms": source_rms,
                    "format_output_error_rms": row["output_error"]["rms"],
                    "relative_rms_error": relative,
                }
            )
    with (out / "pi05_expert_checkpoint_scale_sweep.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    minimum = min(min(row) for row in matrix)
    maximum = max(max(row) for row in matrix)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    image = ax.imshow(matrix, cmap="viridis", aspect="auto", norm=LogNorm(vmin=minimum, vmax=maximum))
    ax.grid(False)
    ax.set_yticks(range(len(names)), [name.replace("self_attn.", "attn.").replace(".weight", "") for name in names])
    ax.set_xticks(range(len(labels)), labels)
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            ax.text(
                col_index,
                row_index,
                f"{100 * value:.1f}%",
                ha="center",
                va="center",
                color="white" if value < (minimum * maximum) ** 0.5 else "black",
                fontsize=8,
            )
    fig.colorbar(image, ax=ax, label="RMS format error / source projection RMS")
    ax.set_title(
        "π₀.₅ expert layer 0: E4M3 format sensitivity by projection and E8M0 offset\n"
        "Real public weights and seeded synthetic activations; pinned RTL pack/unpack, "
        "ideal float GEMM, no Atlas execution"
    )
    fig.tight_layout()
    save(fig, out / "22_pi05_expert_checkpoint_scale_sensitivity")


def expert_q_real_figure(data: dict, out: Path) -> None:
    """Display the measured projection and its independent numerical check."""
    sample = data["pi_expert_q_profile"]["samples"][0]
    checked = data["pi_expert_q_verification"]
    source_rms = checked["source_rms_f32"]
    labels = ("E4M3 format only", "Atlas MXU0 vs format", "Atlas MXU0 vs source")
    errors = (
        checked["format_only_vs_source_f32"]["rms"],
        checked["model_vs_format_only_f32"]["rms"],
        checked["model_vs_source_f32"]["rms"],
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].barh(labels, [100 * error / source_rms for error in errors], color=("#698f62", "#e38c3b", "#3569a8"))
    axes[0].invert_yaxis()
    axes[0].set_xlabel("RMS error / source projection RMS (%)")
    for index, value in enumerate(errors):
        axes[0].text(100 * value / source_rms, index, f"  {value:.4f} RMS", va="center", fontsize=9)
    axes[0].set_xlim(0, 4.7)
    charges = sample["resource_charges"]
    axes[1].bar(
        ("DRAM bound", "MXU0 charge", "Other charges"),
        (charges["DRAM"], charges["MXU0"], sum(value for key, value in charges.items() if key not in ("DRAM", "MXU0"))),
        color=("#e38c3b", "#3569a8", "#9b9b9b"),
    )
    axes[1].set_ylabel("Resource charge (model cycles)")
    axes[1].set_ylim(0, sample["device_cycles"] * 1.1)
    axes[1].text(
        0.5,
        0.95,
        f"Observed: {sample['device_cycles']:,} model cycles\n"
        f"Useful MXU0 peak fraction: {sample['mxu0_peak_fraction']:.2%}",
        transform=axes[1].transAxes,
        ha="center",
        va="top",
        fontsize=9,
    )
    fig.suptitle(
        "π₀.₅ expert layer 0 Q projection (50×2048×1024)\n"
        "Real checkpoint weight, seeded source activation; pinned npu_model, no RTL or full-layer run"
    )
    fig.tight_layout()
    save(fig, out / "23_pi05_expert_q_real_device")


def expert_q_mxu1_figure(data: dict, out: Path) -> None:
    verification = data["pi_expert_q_mxu1_verification"]
    rows = verification["tile_comparisons"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True)
    for row_index, ax in enumerate(axes):
        selected = [row for row in rows if row["m_start"] == 32 * row_index]
        if len(selected) != 64:
            raise ValueError("expert Q MXU1 tile grid changed")
        x = [row["n_start"] for row in selected]
        ax.plot(
            x,
            [row["native_mxu0_source_error_rms"] for row in selected],
            color="#3569a8",
            marker="o",
            markersize=2.5,
            linewidth=1,
            label="Native MXU0",
        )
        ax.plot(
            x,
            [row["diagnostic_mxu1_source_error_rms"] for row in selected],
            color="#e38c3b",
            marker="o",
            markersize=2.5,
            linewidth=1,
            label="Hand-scheduled MXU1",
        )
        ax.set_yscale("log")
        ax.set_ylim(0.01, 0.5)
        ax.set_ylabel(f"M={32 * row_index}..{min(32 * row_index + 31, 49)}\nTile source RMS")
        if row_index == 0:
            ax.legend(frameon=False, ncol=2)
    axes[-1].set_xlabel("Output channel tile origin N")
    fig.suptitle(
        "π₀.₅ expert Q: source RMS error across all 128 output tiles\n"
        "Same checkpoint weight and E4M3 bytes; npu_model RTL numerics, no semantic MXU1 selection"
    )
    fig.tight_layout()
    save(fig, out / "24_pi05_expert_q_mxu1_tile_error")


def expert_projection_rows(data: dict) -> list[dict]:
    rows = []
    for name, (source_name, shape, region) in EXPERT_PROJECTIONS.items():
        profile = data["pi_expert_q_profile" if name == "q" else f"pi_expert_{name}_profile"]
        verified = data["pi_expert_q_verification" if name == "q" else f"pi_expert_{name}_verification"]
        sample = profile["samples"][-1]
        rows.append(
            {
                "projection": name,
                "source_name": source_name,
                "compiled_region": region,
                "M": shape[0],
                "N": shape[1],
                "K": shape[2],
                "warm_device_model_cycles": sample["device_cycles"],
                "dma_activation_load_bytes": sample["dma_bytes_by_operand"]["activation_load"],
                "dma_weight_load_bytes": sample["dma_bytes_by_operand"]["weight_load"],
                "dma_output_store_bytes": sample["dma_bytes_by_operand"]["output_store"],
                "mxu0_peak_fraction": sample["mxu0_peak_fraction"],
                "dram_resource_bound_fraction": sample["resource_bound_utilization"],
                "source_output_rms": verified["source_rms_f32"],
                "format_only_error_rms": verified["format_only_vs_source_f32"]["rms"],
                "device_model_error_rms": verified["model_vs_source_f32"]["rms"],
                "device_model_vs_format_error_rms": verified["model_vs_format_only_f32"]["rms"],
            }
        )
    return rows


def expert_projections_figure(rows: list[dict], out: Path) -> None:
    names = [row["projection"].upper() if len(row["projection"]) == 1 else row["projection"] for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    axes[0].bar(x, [row["warm_device_model_cycles"] / 1e6 for row in rows], color="#3569a8")
    axes[0].set_ylabel("Millions of warm npu_model cycles")
    axes[1].bar(x, [100 * row["mxu0_peak_fraction"] for row in rows], color="#698f62")
    axes[1].set_ylabel("Useful MXU0 peak fraction (%)")
    axes[2].bar(
        [value - 0.2 for value in x],
        [100 * row["format_only_error_rms"] / row["source_output_rms"] for row in rows],
        width=0.4,
        label="E4M3 format only",
        color="#e38c3b",
    )
    axes[2].bar(
        [value + 0.2 for value in x],
        [100 * row["device_model_error_rms"] / row["source_output_rms"] for row in rows],
        width=0.4,
        label="Atlas MXU0 model",
        color="#3569a8",
    )
    axes[2].set_ylabel("RMS error / source output RMS (%)")
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks(x, names, rotation=40)
    fig.suptitle(
        "π₀.₅ expert layer 0: all seven real-weight projections\n"
        "Seeded source activations; pinned npu_model RTL numerics and calibrated DMA, no complete-layer run"
    )
    fig.tight_layout()
    save(fig, out / "25_pi05_expert_real_projections")


def expert_softmax_figure(verified: dict, out: Path) -> None:
    model_sums = verified["model_row_sums"]
    source_sums = verified["source_row_sums"]
    errors = verified["per_row_source_error_rms"]
    rows = list(range(len(model_sums)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    axes[0].scatter(rows, model_sums, s=9, alpha=0.6, color="#3569a8", label="Atlas device model")
    axes[0].plot(rows, source_sums, linewidth=1, color="#e38c3b", label="PyTorch source")
    axes[0].set(xlabel="Attention row (head × query)", ylabel="Sum of output probabilities")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].scatter(model_sums, errors, s=12, alpha=0.65, color="#698f62")
    axes[1].set(xlabel="Atlas output row sum", ylabel="RMS error vs source probabilities")
    fig.suptitle(
        "π₀.₅ expert softmax: generated region 117 on 400 source-derived rows\n"
        "npu_model RTL numerics and calibrated DMA; source mask accepted by generated host C, no layer run"
    )
    fig.tight_layout()
    save(fig, out / "26_pi05_expert_real_softmax")


def expert_softmax_denominator_figure(analysis: dict, out: Path) -> None:
    keys = (
        "selected_left_to_right_bf16_chop",
        "counterfactual_balanced_bf16_chop",
        "counterfactual_fp32_sum_of_bf16_tiles",
        "counterfactual_fp32_sum_of_exponentials",
    )
    labels = ("Measured left-to-right", "Pairwise BF16 estimate", "FP32 tile-sum estimate", "FP32 exp-sum estimate")
    colors = ("#3569a8", "#e38c3b", "#698f62", "#8b6ba7")
    candidates = analysis["candidates"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for key, label, color in zip(keys, labels, colors, strict=True):
        sums = candidates[key]["row_probability_sums"]
        axes[0].scatter(range(len(sums)), sums, s=6, alpha=0.4, color=color, label=label)
    axes[0].axhline(1, color="black", linewidth=0.8)
    axes[0].set(xlabel="Source attention row", ylabel="Sum of probabilities")
    axes[0].legend(frameon=False, fontsize=7)
    x = range(len(keys))
    axes[1].bar(x, [candidates[key]["denominator_over_exact_exponential_sum"]["mean"] for key in keys], color=colors)
    axes[1].axhline(1, color="black", linewidth=0.8)
    axes[1].set(ylabel="Mean denominator / sum of same exponentials", ylim=(0.92, 1.01))
    axes[2].bar(x, [candidates[key]["source_probability_error_rms"] * 1e4 for key in keys], color=colors)
    axes[2].set(ylabel="RMS error vs source (×10⁻⁴)")
    for ax in axes[1:]:
        ax.set_xticks(list(x), ("LTR", "Pairwise", "FP32 tiles", "FP32 exp"), rotation=25)
    fig.suptitle(
        "π₀.₅ expert softmax: exact replay isolates BF16 denominator loss\n"
        "Only left-to-right is a measured device output; other reductions are uncompiled arithmetic estimates"
    )
    fig.tight_layout()
    save(fig, out / "27_pi05_expert_softmax_denominator")


def expert_balanced_softmax_figure(old: dict, new: dict, old_rows: dict, new_rows: dict, out: Path) -> None:
    labels = ("Left-to-right", "Balanced pairwise")
    colors = ("#3569a8", "#e38c3b")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    axes[0].bar(labels, [old["device_model_cycles"] / 1e6, new["device_model_cycles"] / 1e6], color=colors)
    axes[0].set(ylabel="Millions of npu_model cycles")
    axes[1].scatter(range(400), old_rows["model_row_sums"], s=8, alpha=0.55, color=colors[0], label=labels[0])
    axes[1].scatter(range(400), new_rows["model_row_sums"], s=8, alpha=0.55, color=colors[1], label=labels[1])
    axes[1].axhline(1, color="black", linewidth=0.8)
    axes[1].set(xlabel="Attention row", ylabel="Sum of probabilities")
    axes[1].legend(frameon=False, fontsize=8)
    axes[2].bar(
        labels,
        [old["error_vs_source_f32"]["rms"] * 1e4, new["error_vs_source_f32"]["rms"] * 1e4],
        color=colors,
    )
    axes[2].set(ylabel="RMS error vs source (×10⁻⁴)")
    for ax in (axes[0], axes[2]):
        ax.tick_params(axis="x", labelrotation=17)
    fig.suptitle(
        "π₀.₅ expert softmax: two compiled policies on the same captured scores\n"
        "Pinned npu_model RTL numerics and calibrated DMA; source layer and RTL still unexecuted"
    )
    fig.tight_layout()
    save(fig, out / "28_pi05_balanced_softmax_device")


def real_attention_score_rows(data: dict, evidence_root: Path, checksums: dict) -> list[dict]:
    """Bind each measured head to the source, generated host encoder, and raw model bytes."""
    top = data["pi_attention_score_operands"]
    if (
        top["schema"] != "merlin.atlas_pi05_attention_score_operands.v1"
        or top["matrix_shape_each_head"] != [50, 1018, 256]
        or len(top["heads"]) != 8
        or top["generated_host_c_input_conversion_checked_heads"] != 8
        or top["device_execution"]
        or top["composed_attention_executed"]
        or top["source_report_sha256"] != checksums["pi_expert_checkpoint_source"]["sha256"]
        or top["softmax_prepare_sha256"] != checksums["pi_expert_balanced_prepare"]["sha256"]
        or top["source_score_sha256"] != data["pi_expert_balanced_prepare"]["files"]["source-scores-f32.bin"]["sha256"]
    ):
        raise ValueError("real attention-score source binding differs")

    def checked(relative: str, expected: str, *, size: int | None = None) -> bytes:
        raw = (evidence_root / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected or (size is not None and len(raw) != size):
            raise ValueError(f"real attention-score evidence differs: {relative}")
        checksums[f"pi_attention_score:{relative}"] = {"path": relative, "sha256": expected}
        return raw

    checked("pi05-attention-score-region113-program-v1.bin", top["program_sha256"])
    checked("pi05-attention-score-region113-host-v1.c", top["generated_host_c_sha256"])
    application = json.loads(
        checked("pi05-one-expert-layer-balanced-softmax-manifest-v1.json", top["application_manifest_sha256"])
    )
    segment = next(item for item in application["segments"] if item["path"] == "segments/region_113")
    compiled = json.loads(checked("pi05-attention-score-region113-manifest-v1.json", segment["manifest_sha256"]))
    if compiled["binary_sha256"] != top["program_sha256"]:
        raise ValueError("real attention-score selected program differs")
    checked("pi05-attention-score-region113-execution-plan-v1.json", compiled["execution_plan_sha256"])
    rows = []
    for head in range(8):
        item = top["heads"][head]
        if item["head"] != head:
            raise ValueError("attention score head order differs")
        root = f"pi05-attention-score-operands-v4/head-{head:02d}"
        manifest = json.loads(checked(f"{root}/manifest.json", item["manifest_sha256"]))
        if (
            manifest["matrix_shape"] != [50, 1018, 256]
            or manifest["head_index"] != head
            or manifest["files"] != item["files"]
            or manifest["program_sha256"] != top["program_sha256"]
            or manifest["activation_e8m0_code"] != 127
            or manifest["weight_e8m0_code"] != 127
        ):
            raise ValueError("real attention-score operand contract differs")
        for name, record in item["files"].items():
            checked(f"{root}/{name}", record["sha256"], size=record["bytes"])
        profile = data[f"pi_attention_score_head_{head}_profile"]
        verified = data[f"pi_attention_score_head_{head}_verification"]
        if (
            profile["schema"] != "atlas.real_source_matrix_profile.v1"
            or profile["source_shape"] != [50, 1018, 256]
            or profile["real_operand_manifest_sha256"] != item["manifest_sha256"]
            or profile["program_sha256"] != top["program_sha256"]
            or profile["model_revision"] != "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
            or profile["memory_contract"]["backend"] != "CurveMemoryBackend"
            or profile["memory_contract"]["numerics"] != "rtl"
            or profile["memory_contract"]["curve_sha256"]
            != "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
            or len(profile["samples"]) != 2
            or verified["schema"] != "atlas.real_source_matrix_verification.v1"
            or verified["receipt_sha256"] != checksums[f"pi_attention_score_head_{head}_profile"]["sha256"]
            or verified["operand_manifest_sha256"] != item["manifest_sha256"]
            or verified["program_sha256"] != top["program_sha256"]
            or verified["rtl_fma_sampled_mac_checks"] < 4
        ):
            raise ValueError("real attention-score model receipt differs")
        for index, sample in enumerate(profile["samples"]):
            relative = f"pi05-attention-score-head{head:02d}-output-v1/sample-{index:02d}.bin"
            checked(relative, sample["output_sha256"], size=131072)
        cycles = [sample["device_cycles"] for sample in profile["samples"]]
        if (
            verified["model_cycles"] != cycles
            or verified["output_sha256"] != profile["samples"][0]["output_sha256"]
            or verified["cycle_repeatability_criterion_passed"] != profile["repeatability"]["passed"]
        ):
            raise ValueError("real attention-score verified output differs")
        sample = profile["samples"][0]
        if sample["resource_charges"]["DRAM"] != sample["resource_bound_cycles"]:
            raise ValueError("real attention-score bottleneck is no longer DRAM")
        rows.append(
            {
                "head": head,
                "M": 50,
                "N": 1018,
                "K": 256,
                "model_cycles_first": cycles[0],
                "model_cycles_second": cycles[1],
                "cycle_relative_spread": verified["cycle_relative_spread"],
                "strict_repeatability_passed": verified["cycle_repeatability_criterion_passed"],
                "dma_load_bytes": sample["dma_load_bytes"],
                "dma_store_bytes": sample["dma_store_bytes"],
                "mxu0_peak_fraction": sample["mxu0_peak_fraction"],
                "resource_bound_utilization": sample["resource_bound_utilization"],
                "source_rms": verified["source_rms_f32"],
                "source_error_rms": verified["error_vs_source_f32"]["rms"],
                "format_only_source_error_rms": verified["format_only_vs_source_f32"]["rms"],
                "model_format_error_rms": verified["error_vs_format_only_f32"]["rms"],
                "output_sha256": verified["output_sha256"],
            }
        )
    if len({item["files"]["weight-e4m3.bin"]["sha256"] for item in top["heads"]}) != 1:
        raise ValueError("GQA shared K operand differs across heads")
    return rows


def real_attention_score_figure(rows: list[dict], out: Path) -> None:
    heads = [row["head"] for row in rows]
    cycle_baseline = min(row["model_cycles_second"] for row in rows) // 1000 * 1000
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    axes[0].plot(
        heads, [row["model_cycles_first"] - cycle_baseline for row in rows], "o", color="#3569a8", label="first"
    )
    axes[0].plot(
        heads, [row["model_cycles_second"] - cycle_baseline for row in rows], "x", color="#e38c3b", label="second"
    )
    axes[0].set(xlabel="GQA query head", ylabel=f"Model cycles above {cycle_baseline:,}", ylim=(0, 300))
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].bar(
        [head - 0.18 for head in heads],
        [100 * row["mxu0_peak_fraction"] for row in rows],
        width=0.36,
        label="MXU0 peak",
        color="#3569a8",
    )
    axes[1].bar(
        [head + 0.18 for head in heads],
        [100 * row["resource_bound_utilization"] for row in rows],
        width=0.36,
        label="DRAM bound",
        color="#e38c3b",
    )
    axes[1].set(xlabel="GQA query head", ylabel="Percent of measured cycles / peak")
    axes[1].legend(frameon=False, fontsize=8)
    for field, label, color in (
        ("source_error_rms", "Device vs source", "#3569a8"),
        ("format_only_source_error_rms", "E4M3 only vs source", "#e38c3b"),
        ("model_format_error_rms", "Device vs E4M3 dot", "#698f62"),
    ):
        axes[2].plot(
            heads, [100 * row[field] / row["source_rms"] for row in rows], marker="o", label=label, color=color
        )
    axes[2].set(xlabel="GQA query head", ylabel="RMS error / source RMS (%)")
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks(heads)
    fig.suptitle(
        "π₀.₅ expert Q·Kᵀ: eight real-operand score GEMMs from one source layer\n"
        "E4M3, E8M0=127 diagnostic; calibrated npu_model RTL numerics; no composed attention"
    )
    fig.tight_layout()
    save(fig, out / "29_pi05_real_attention_score_heads")


def real_value_product_rows(data: dict, evidence_root: Path, checksums: dict) -> list[dict]:
    """Bind measured softmax output to eight source-backed P·V model runs."""
    top = data["pi_value_product_operands"]
    factors = data["pi_value_product_factors"]
    if (
        top["schema"] != "merlin.atlas_pi05_value_product_operands.v1"
        or top["matrix_shape_each_head"] != [50, 256, 1018]
        or len(top["heads"]) != 8
        or top["generated_host_c_input_conversion_checked_heads"] != 8
        or top["device_execution"]
        or top["composed_attention_executed"]
        or top["source_prepare_sha256"] != checksums["pi_expert_softmax_prepare"]["sha256"]
        or top["measured_softmax_profile_sha256"] != checksums["pi_measured_score_softmax_profile"]["sha256"]
        or top["measured_softmax_verification_sha256"] != checksums["pi_measured_score_softmax_verification"]["sha256"]
        or factors["schema"] != "merlin.pi05_value_product_factor_analysis.v1"
        or factors["value_product_operand_receipt_sha256"] != checksums["pi_value_product_operands"]["sha256"]
        or factors["hypothetical_shifts_compiled_or_measured"]
        or len(factors["rows"]) != 8
    ):
        raise ValueError("real value-product provenance differs")

    def checked(relative: str, expected: str, *, size: int | None = None) -> bytes:
        raw = (evidence_root / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected or (size is not None and len(raw) != size):
            raise ValueError(f"real value-product evidence differs: {relative}")
        checksums[f"pi_value_product:{relative}"] = {"path": relative, "sha256": expected}
        return raw

    checked("pi05-value-product-region124-program-v1.bin", top["program_sha256"])
    checked("pi05-value-product-region124-host-v1.c", top["generated_host_c_sha256"])
    application = json.loads(
        checked("pi05-value-product-compiled-application-manifest-v1.json", top["application_manifest_sha256"])
    )
    segment = next(item for item in application["segments"] if item["path"] == "segments/region_124")
    compiled = json.loads(checked("pi05-value-product-region124-manifest-v1.json", segment["manifest_sha256"]))
    if compiled["binary_sha256"] != top["program_sha256"]:
        raise ValueError("value-product program differs")
    checked("pi05-value-product-region124-execution-plan-v1.json", compiled["execution_plan_sha256"])
    source_projection = json.loads(
        checked("pi05-value-product-source-projection-manifest-v1.json", top["projection_fixture_sha256"])
    )
    source_application = json.loads(
        checked("pi05-value-product-source-application-manifest-v1.json", factors["application_fixture_sha256"])
    )
    if source_projection["application_input_fixture_sha256"] != factors["application_fixture_sha256"]:
        raise ValueError("source application fixture differs")
    checked("pi05-value-product-source-v-f32-v1.bin", factors["source_value_sha256"], size=50 * 256 * 4)
    checked("pi05-value-product-source-prefix-v-f32-v1.bin", factors["source_prefix_value_sha256"], size=968 * 256 * 4)
    checked(
        "pi05-value-product-source-o-input-f32-v1.bin",
        top["source_output_projection_activation_sha256"],
        size=50 * 2048 * 4,
    )
    if (
        source_projection["rows"]["self_attn.v_proj"]["source-output"]["sha256"] != factors["source_value_sha256"]
        or source_projection["rows"]["self_attn.o_proj"]["activation"]["sha256"]
        != top["source_output_projection_activation_sha256"]
        or source_application["inputs"][16]["sha256"] != factors["source_prefix_value_sha256"]
    ):
        raise ValueError("source value or output projection input differs")
    if (
        factors["measured_softmax_output_sha256"] != top["measured_softmax_output_sha256"]
        or factors["original_source_scores_sha256"]
        != data["pi_expert_softmax_prepare"]["files"]["source-scores-f32.bin"]["sha256"]
        or factors["original_source_mask_sha256"]
        != data["pi_expert_softmax_prepare"]["files"]["source-mask-f32.bin"]["sha256"]
        or top["measured_softmax_output_sha256"] != data["pi_measured_score_softmax_profile"]["output_sha256"]
    ):
        raise ValueError("value-product measured probability provenance differs")
    rows = []
    for head in range(8):
        item = top["heads"][head]
        root = f"pi05-value-product-operands-v1/head-{head:02d}"
        manifest = json.loads(checked(f"{root}/manifest.json", item["manifest_sha256"]))
        if (
            item["head"] != head
            or manifest["matrix_shape"] != [50, 256, 1018]
            or manifest["head_index"] != head
            or manifest["files"] != item["files"]
            or manifest["program_sha256"] != top["program_sha256"]
            or manifest["measured_softmax_output_sha256"] != top["measured_softmax_output_sha256"]
            or manifest["activation_e8m0_code"] != 127
            or manifest["weight_e8m0_code"] != 127
        ):
            raise ValueError("value-product operand contract differs")
        for name, record in item["files"].items():
            checked(f"{root}/{name}", record["sha256"], size=record["bytes"])
        profile = data[f"pi_value_product_head_{head}_profile"]
        verified = data[f"pi_value_product_head_{head}_verification"]
        factor = factors["rows"][head]
        if (
            profile["schema"] != "atlas.real_source_matrix_profile.v1"
            or profile["source_shape"] != [50, 256, 1018]
            or profile["real_operand_manifest_sha256"] != item["manifest_sha256"]
            or profile["program_sha256"] != top["program_sha256"]
            or profile["model_revision"] != "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
            or profile["memory_contract"]["backend"] != "CurveMemoryBackend"
            or profile["memory_contract"]["numerics"] != "rtl"
            or profile["memory_contract"]["curve_sha256"]
            != "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
            or len(profile["samples"]) != 2
            or verified["schema"] != "atlas.real_source_matrix_verification.v1"
            or verified["receipt_sha256"] != checksums[f"pi_value_product_head_{head}_profile"]["sha256"]
            or verified["operand_manifest_sha256"] != item["manifest_sha256"]
            or verified["program_sha256"] != top["program_sha256"]
            or verified["rtl_fma_sampled_mac_checks"] < 4
            or factor["head"] != head
            or abs(factor["selected_scale0_error"]["rms"] - verified["format_only_vs_source_f32"]["rms"]) > 1e-5
        ):
            raise ValueError("value-product model receipt or factor analysis differs")
        for index, sample in enumerate(profile["samples"]):
            checked(
                f"pi05-value-product-head{head:02d}-output-v1/sample-{index:02d}.bin",
                sample["output_sha256"],
                size=32768,
            )
        cycles = [sample["device_cycles"] for sample in profile["samples"]]
        if (
            verified["model_cycles"] != cycles
            or verified["output_sha256"] != profile["samples"][0]["output_sha256"]
            or verified["cycle_repeatability_criterion_passed"] != profile["repeatability"]["passed"]
        ):
            raise ValueError("value-product verified output differs")
        sample = profile["samples"][0]
        rows.append(
            {
                "head": head,
                "M": 50,
                "N": 256,
                "K": 1018,
                "model_cycles_first": cycles[0],
                "model_cycles_second": cycles[1],
                "strict_repeatability_passed": verified["cycle_repeatability_criterion_passed"],
                "dma_load_bytes": sample["dma_load_bytes"],
                "dma_store_bytes": sample["dma_store_bytes"],
                "mxu0_peak_fraction": sample["mxu0_peak_fraction"],
                "resource_bound_utilization": sample["resource_bound_utilization"],
                "source_rms": verified["source_rms_f32"],
                "device_source_error_rms": verified["error_vs_source_f32"]["rms"],
                "device_format_error_rms": verified["error_vs_format_only_f32"]["rms"],
                "upstream_probability_error_rms": factor["upstream_measured_probability_error"]["rms"],
                "value_only_format_error_rms": factor["value_only_e4m3_error"]["rms"],
                "selected_format_error_rms": factor["selected_scale0_error"]["rms"],
                "hypothetical_shift8_format_error_rms": factor["shifts"][8]["format_only_error_vs_source"]["rms"],
                "selected_nonzero_probability_fraction": factor["shifts"][0]["nonzero_probability_fraction"],
                "hypothetical_shift8_nonzero_probability_fraction": factor["shifts"][8]["nonzero_probability_fraction"],
                "output_sha256": verified["output_sha256"],
            }
        )
    if len({item["files"]["weight-e4m3.bin"]["sha256"] for item in top["heads"]}) != 1:
        raise ValueError("GQA shared V operand differs across heads")
    return rows


def real_value_product_figure(rows: list[dict], out: Path) -> None:
    heads = [row["head"] for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    baseline = min(row["model_cycles_second"] for row in rows) // 1000 * 1000
    axes[0].plot(heads, [row["model_cycles_first"] - baseline for row in rows], "o", label="first", color="#3569a8")
    axes[0].plot(heads, [row["model_cycles_second"] - baseline for row in rows], "x", label="second", color="#e38c3b")
    axes[0].set(xlabel="GQA query head", ylabel=f"Model cycles above {baseline:,}")
    axes[0].legend(frameon=False, fontsize=8)
    for field, label, color in (
        ("upstream_probability_error_rms", "Measured P, F32 V", "#698f62"),
        ("value_only_format_error_rms", "Source P, E4M3 V", "#6c5b7b"),
        ("selected_format_error_rms", "Selected scale 0, format only", "#e38c3b"),
        ("device_source_error_rms", "Selected scale 0, model", "#3569a8"),
        ("hypothetical_shift8_format_error_rms", "Shift +8, format only", "#b65f73"),
    ):
        axes[1].plot(heads, [row[field] for row in rows], marker="o", label=label, color=color)
    axes[1].set(xlabel="GQA query head", ylabel="RMS error versus source P·V")
    axes[1].legend(frameon=False, fontsize=7)
    axes[2].plot(
        heads,
        [100 * row["selected_nonzero_probability_fraction"] for row in rows],
        "o",
        color="#e38c3b",
        label="Selected scale 0",
    )
    axes[2].plot(
        heads,
        [100 * row["hypothetical_shift8_nonzero_probability_fraction"] for row in rows],
        "x",
        color="#b65f73",
        label="Shift +8, format only",
    )
    axes[2].set(xlabel="GQA query head", ylabel="Nonzero E4M3 probability codes (%)")
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks(heads)
    fig.suptitle(
        "π₀.₅ expert P·V: eight measured value GEMMs from staged softmax probabilities\n"
        "Selected E8M0=127 measured on calibrated npu_model; shift +8 is an uncompiled format-only proposal"
    )
    fig.tight_layout()
    save(fig, out / "31_pi05_staged_attention_value_product")


def application_projection_scale_rows(data: dict, evidence_root: Path, checksums: dict) -> list[dict]:
    """Audit every selected generated C projection scale against source fixtures."""
    report = data["pi_application_scale_audit"]
    if (
        report["schema"] != "merlin.pi05_application_projection_scale_audit.v1"
        or report["selected_generated_c_conversion_checked_regions"] != 7
        or report["selected_application_executed"]
        or len(report["rows"]) != 7
        or report["compiled_application_manifest_sha256"]
        != data["pi_value_product_operands"]["application_manifest_sha256"]
        or report["projection_fixture_sha256"] != data["pi_value_product_operands"]["projection_fixture_sha256"]
        or report["application_input_fixture_sha256"] != data["pi_value_product_factors"]["application_fixture_sha256"]
    ):
        raise ValueError("application projection-scale audit provenance differs")

    def checked(relative: str, expected: str) -> None:
        raw = (evidence_root / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"application scale evidence differs: {relative}")
        checksums[f"pi_application_scale:{relative}"] = {"path": relative, "sha256": expected}

    projection = json.loads((evidence_root / "pi05-value-product-source-projection-manifest-v1.json").read_text())
    application = json.loads((evidence_root / "pi05-value-product-source-application-manifest-v1.json").read_text())
    names = (
        ("q", "self_attn.q_proj", 41, 2),
        ("k", "self_attn.k_proj", 50, 3),
        ("v", "self_attn.v_proj", 59, 4),
        ("o", "self_attn.o_proj", 133, 5),
        ("gate", "mlp.gate_proj", 160, 8),
        ("up", "mlp.up_proj", 167, 9),
        ("down", "mlp.down_proj", 174, 10),
    )
    rows = []
    for row, (short, name, index, weight_index) in zip(report["rows"], names, strict=True):
        native = f"region_{index:03d}"
        isolated_key = "pi_expert_q_operands" if short == "q" else f"pi_expert_{short}_operands"
        weight_record = application["inputs"][weight_index]
        if (
            row["projection"] != short
            or row["native_segment"] != f"segments/{native}"
            or row["selected_conversion_policy"]
            != "f32-to-e4m3-finite-normal-rne-flush-subnormal-positive-zero-scale-0"
            or row["isolated_operand_manifest_sha256"] != checksums[isolated_key]["sha256"]
            or row["generated_c_input_conversion_checked_elements"][1] * 4 != weight_record["bytes"]
            or row["generated_c_input_conversion_checked_elements"][0] * 4
            != projection["rows"][name]["activation"]["bytes"]
            or data[isolated_key]["format_error_rms"] != row["isolated_format_only_error_rms"]
            or data[isolated_key]["activation_e8m0_code"] != row["isolated_bf16_to_fp8_activation_e8m0_code"]
            or data[isolated_key]["weight_e8m0_code"] != row["isolated_bf16_to_fp8_weight_e8m0_code"]
        ):
            raise ValueError(f"application scale audit row differs: {short}")
        checked(f"pi05-expert-application-inputs-v1/{weight_record['filename']}", weight_record["sha256"])
        checked(f"pi05-application-scale-region{index:03d}-host-v1.c", row["selected_generated_c_sha256"])
        checked(f"pi05-application-scale-region{index:03d}-program-v1.bin", row["selected_program_sha256"])
        rows.append(
            {
                "projection": short,
                "M": row["source_shape"][0],
                "N": row["source_shape"][1],
                "K": row["source_shape"][2],
                "source_output_rms": row["source_output_rms"],
                "selected_scale_zero_format_error_rms": row["selected_format_only_error_rms"],
                "isolated_scaled_format_error_rms": row["isolated_format_only_error_rms"],
                "selected_to_isolated_error_ratio": row["selected_to_isolated_error_ratio"],
                "selected_activation_zero_fraction": row["selected_activation_zero_fraction"],
                "selected_weight_zero_fraction": row["selected_weight_zero_fraction"],
                "isolated_activation_e8m0_code": row["isolated_bf16_to_fp8_activation_e8m0_code"],
                "isolated_weight_e8m0_code": row["isolated_bf16_to_fp8_weight_e8m0_code"],
                "generated_c_activation_elements_checked": row["generated_c_input_conversion_checked_elements"][0],
                "generated_c_weight_elements_checked": row["generated_c_input_conversion_checked_elements"][1],
            }
        )
    return rows


def application_projection_scale_figure(rows: list[dict], out: Path) -> None:
    import numpy as np

    labels = [
        row["projection"].upper() if row["projection"] in ("q", "k", "v", "o") else row["projection"] for row in rows
    ]
    indices = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7))
    axes[0].bar(
        indices - 0.2,
        [row["selected_scale_zero_format_error_rms"] for row in rows],
        width=0.4,
        color="#e38c3b",
        label="Selected app scale 0",
    )
    axes[0].bar(
        indices + 0.2,
        [row["isolated_scaled_format_error_rms"] for row in rows],
        width=0.4,
        color="#3569a8",
        label="Isolated scaled probe",
    )
    axes[0].set(ylabel="Format-only RMS error vs source", xticks=indices, xticklabels=labels)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].bar(indices, [row["selected_to_isolated_error_ratio"] for row in rows], color="#b65f73")
    axes[1].set(ylabel="Selected / isolated RMS error", xticks=indices, xticklabels=labels)
    axes[2].bar(indices, [100 * row["selected_weight_zero_fraction"] for row in rows], color="#698f62")
    axes[2].set(ylabel="Selected E4M3 weight codes zero (%)", xticks=indices, xticklabels=labels)
    fig.suptitle(
        "π₀.₅ expert projection quantization: generated application C versus isolated scaled probes\n"
        "Different converter/input domains; format-only on one seeded layer, no seven-region application run"
    )
    fig.tight_layout()
    save(fig, out / "32_pi05_application_projection_quantization_gap")


def global_projection_scale_rows(data: dict, evidence_root: Path, checksums: dict) -> tuple[list[dict], list[dict]]:
    """Check selected-domain loss in isolated codes and global format-only candidates."""
    import numpy as np

    report = data["pi_global_scale_candidates"]
    audit = data["pi_application_scale_audit"]
    if (
        report["schema"] != "merlin.pi05_global_projection_scale_candidates.v2"
        or report["alternative_scales_compiled_or_measured"]
        or report["selected_audit_sha256"] != checksums["pi_application_scale_audit"]["sha256"]
        or report["compiled_application_manifest_sha256"] != audit["compiled_application_manifest_sha256"]
        or report["projection_fixture_sha256"] != audit["projection_fixture_sha256"]
        or report["application_input_fixture_sha256"] != audit["application_input_fixture_sha256"]
        or report["global_pairs"] != [[0, 0], [7, 11], [6, 10], [3, 11], [6, 11], [7, 10]]
        or len(report["rows"]) != 7
    ):
        raise ValueError("global projection scale candidate scope differs")
    source_manifest = evidence_root / "pi05-one-expert-layer-balanced-softmax-manifest-v1.json"
    if hashlib.sha256(source_manifest.read_bytes()).hexdigest() != report["compiled_application_manifest_sha256"]:
        raise ValueError("global scale application manifest differs")
    projection_manifest_relative = "pi05-expert-projection-source-v1/manifest.json"
    projection_manifest_raw = (evidence_root / projection_manifest_relative).read_bytes()
    if hashlib.sha256(projection_manifest_raw).hexdigest() != report["projection_fixture_sha256"]:
        raise ValueError("global scale source projection manifest differs")
    checksums[f"pi_global_scale:{projection_manifest_relative}"] = {
        "path": projection_manifest_relative,
        "sha256": report["projection_fixture_sha256"],
    }
    projection_manifest = json.loads(projection_manifest_raw)
    application_manifest_relative = "pi05-expert-application-inputs-v1/manifest.json"
    application_manifest_raw = (evidence_root / application_manifest_relative).read_bytes()
    if hashlib.sha256(application_manifest_raw).hexdigest() != report["application_input_fixture_sha256"]:
        raise ValueError("global scale source application fixture differs")
    checksums[f"pi_global_scale:{application_manifest_relative}"] = {
        "path": application_manifest_relative,
        "sha256": report["application_input_fixture_sha256"],
    }
    rows, domains = [], []
    for row, audit_row in zip(report["rows"], audit["rows"], strict=True):
        short = audit_row["projection"]
        if (
            row["projection"] != short
            or row["source_shape"] != audit_row["source_shape"]
            or row["selected_program_sha256"] != audit_row["selected_program_sha256"]
            or len(row["candidates"]) != 7
            or row["candidates"][0]["policy"] != "global_0_0"
            or row["candidates"][-1]["policy"] != "mapped_isolated_codes"
            or abs(row["candidates"][0]["format_only_error_rms"] - audit_row["selected_format_only_error_rms"]) > 1e-6
        ):
            raise ValueError(f"global scale row differs: {short}")
        source_name = f"self_attn.{short}_proj" if short in ("q", "k", "v", "o") else f"mlp.{short}_proj"
        for role in ("activation", "source-output"):
            record = projection_manifest["rows"][source_name][role]
            relative = f"pi05-expert-projection-source-v1/{record['filename']}"
            if hashlib.sha256((evidence_root / relative).read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"global scale {short} source {role} differs")
            checksums[f"pi_global_scale:{relative}"] = {"path": relative, "sha256": record["sha256"]}
        isolated_root = f"pi05-expert-{short}-real-operands-v1"
        isolated = data["pi_expert_q_operands" if short == "q" else f"pi_expert_{short}_operands"]
        isolated_manifest_relative = f"{isolated_root}/manifest.json"
        isolated_manifest_raw = (evidence_root / isolated_manifest_relative).read_bytes()
        if hashlib.sha256(isolated_manifest_raw).hexdigest() != audit_row["isolated_operand_manifest_sha256"]:
            raise ValueError(f"isolated {short} manifest differs")
        checksums[f"pi_global_scale:{isolated_manifest_relative}"] = {
            "path": isolated_manifest_relative,
            "sha256": audit_row["isolated_operand_manifest_sha256"],
        }
        for role in ("activation", "weight"):
            relative = f"{isolated_root}/{role}-e4m3.bin"
            raw = (evidence_root / relative).read_bytes()
            expected = isolated["files"][f"{role}-e4m3.bin"]["sha256"]
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"isolated {short} {role} codes differ")
            checksums[f"pi_global_scale:{relative}"] = {"path": relative, "sha256": expected}
            codes = np.frombuffer(raw, dtype=np.uint8)
            outside = ((codes != 0) & ((codes < 8) | ((codes > 119) & (codes < 136)) | (codes > 247))).sum()
            domain = row["isolated_code_domain"][role]
            if (
                domain["elements"] != codes.size
                or domain["outside_selected_application_domain"] != outside
                or domain["exponent_15"] != int((((codes >> 3) & 15) == 15).sum())
            ):
                raise ValueError(f"isolated {short} {role} selected-domain count differs")
            domains.append(
                {
                    "projection": short,
                    "operand": role,
                    "elements": int(codes.size),
                    "outside_selected_domain": int(outside),
                    "exponent_15": domain["exponent_15"],
                }
            )
        for index, candidate in enumerate(row["candidates"]):
            expected_pair = (
                report["global_pairs"][index]
                if index < len(report["global_pairs"])
                else row["application_exponents_mapped_from_isolated_e8m0_codes"]
            )
            if candidate["input_exponents"] != expected_pair or candidate["format_only_error_rms"] < 0:
                raise ValueError(f"global scale candidate differs: {short}")
            rows.append(
                {
                    "projection": short,
                    "policy": candidate["policy"],
                    "activation_exponent": candidate["input_exponents"][0],
                    "weight_exponent": candidate["input_exponents"][1],
                    "format_only_error_rms": candidate["format_only_error_rms"],
                    "relative_error": candidate["relative_error"],
                    "activation_zero_fraction": candidate["activation_zero_fraction"],
                    "weight_zero_fraction": candidate["weight_zero_fraction"],
                }
            )
    return rows, domains


def global_projection_scale_figure(rows: list[dict], domains: list[dict], out: Path) -> None:
    import numpy as np

    projections = ("q", "k", "v", "o", "gate", "up", "down")
    policies = (
        "global_0_0",
        "global_7_11",
        "global_6_10",
        "global_3_11",
        "global_6_11",
        "global_7_10",
        "mapped_isolated_codes",
    )
    values = np.asarray(
        [
            [
                next(row["relative_error"] for row in rows if row["projection"] == p and row["policy"] == q)
                for q in policies
            ]
            for p in projections
        ]
    )
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.5), gridspec_kw={"width_ratios": (1.7, 1)})
    image = axes[0].imshow(values, cmap="YlOrRd", norm=LogNorm(vmin=0.005, vmax=0.5), aspect="auto")
    axes[0].set_xticks(
        range(len(policies)), ("0/0", "+7/+11", "+6/+10", "+3/+11", "+6/+11", "+7/+10", "mapped\nisolated")
    )
    axes[0].set_yticks(range(len(projections)), (p.upper() if p in "qkvo" else p for p in projections))
    axes[0].set(xlabel="F32→E4M3 input scale exponents (activation/weight)", ylabel="Projection")
    for y in range(len(projections)):
        for x in range(len(policies)):
            axes[0].text(x, y, f"{100 * values[y, x]:.1f}%", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axes[0], label="Format-only RMS / source RMS")
    a = [
        next(
            row["outside_selected_domain"]
            for row in domains
            if row["projection"] == p and row["operand"] == "activation"
        )
        for p in projections
    ]
    w = [
        next(row["outside_selected_domain"] for row in domains if row["projection"] == p and row["operand"] == "weight")
        for p in projections
    ]
    index = np.arange(len(projections))
    axes[1].bar(index - 0.2, a, 0.4, label="Activation", color="#3569a8")
    axes[1].bar(index + 0.2, w, 0.4, label="Weight", color="#e38c3b")
    axes[1].set(
        xticks=index,
        xticklabels=(p.upper() if p in "qkvo" else p for p in projections),
        ylabel="Isolated E4M3 codes outside selected input domain",
    )
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "π₀.₅ expert projection scales: six global format-only candidates and isolated-code admission\n"
        "Six-pair sweep is format-only; +3/+11 compiled separately; isolated FP8Pack has out-of-domain codes"
    )
    fig.tight_layout()
    save(fig, out / "35_pi05_global_projection_scale_candidates")


def compiled_global_scale_rows(data: dict, evidence_root: Path, checksums: dict) -> list[dict]:
    report = data["pi_compiled_global_scale"]
    if (
        report["schema"] != "merlin.pi05_compiled_global_scale_diagnostic.v1"
        or report["scope"] != "two_separate_captured_projection_matrix_bodies_from_compiled_global_3_11_application"
        or report["compiled_application_programs"] != 48
        or report["model_revision"] != "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
        or report["memory_curve_sha256"] != "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
        or report["numerics"] != "rtl"
        or report["complete_layer_executed"]
        or report["rtl_simulated"]
        or report["model_quality_qualified"]
        or [row["projection"] for row in report["rows"]] != ["q", "down"]
        or report["q_mxu1"]["semantic_mxu1_selected"]
        or not report["q_mxu1"]["same_physical_e4m3_input_bytes"]
        or report["q_mxu1"]["rtl_arithmetic_cells_checked"] != 640
    ):
        raise ValueError("compiled global scale diagnostic scope differs")
    for relative, expected in report["files"].items():
        raw = (evidence_root / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"compiled global scale evidence differs: {relative}")
        checksums[f"pi_compiled_global_scale:{relative}"] = {"path": relative, "sha256": expected}
    if (
        report["files"]["pi05-global311-application-v4/manifest.json"]
        != data["pi_scaled_application_operands"]["compiled_application_manifest_sha256"]
    ):
        raise ValueError("compiled global scale application binding differs")
    rows = []
    for row in report["rows"]:
        if (
            len(row["model_cycles"]) != 2
            or (max(row["model_cycles"]) - min(row["model_cycles"])) / min(row["model_cycles"]) > 1e-5
            or row["rtl_fma_sampled_mac_checks"] < 4
        ):
            raise ValueError("compiled global scale profile differs")
        rows.append(
            {
                "projection": row["projection"],
                "source_shape": "x".join(map(str, row["source_shape"])),
                "model_cycles_first": row["model_cycles"][0],
                "model_cycles_second": row["model_cycles"][1],
                "format_only_error_rms": row["format_only_error_rms"],
                "model_error_rms": row["model_error_rms"],
                "model_vs_format_error_rms": row["model_vs_format_error_rms"],
                "format_only_relative_rms": row["format_only_relative_rms"],
                "model_relative_rms": row["model_relative_rms"],
                "program_sha256": row["program_sha256"],
                "output_sha256": row["output_sha256"],
                "mxu1_model_cycles": report["q_mxu1"]["model_cycles"][0] if row["projection"] == "q" else None,
                "mxu1_model_error_rms": report["q_mxu1"]["model_error_rms"] if row["projection"] == "q" else None,
                "mxu1_model_relative_rms": report["q_mxu1"]["model_relative_rms"] if row["projection"] == "q" else None,
            }
        )
    return rows


def compiled_global_scale_figure(rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.3, 5.2))
    labels = [row["projection"].upper() if row["projection"] == "q" else row["projection"] for row in rows]
    index = range(len(rows))
    ax.bar(
        [x - 0.22 for x in index],
        [100 * r["format_only_relative_rms"] for r in rows],
        0.22,
        color="#e38c3b",
        label="E4M3 format only",
    )
    ax.bar(
        [x for x in index],
        [100 * r["model_relative_rms"] for r in rows],
        0.22,
        color="#3569a8",
        label="Compiled MXU0 on npu_model",
    )
    ax.bar(
        [index[0] + 0.22],
        [100 * rows[0]["mxu1_model_relative_rms"]],
        0.22,
        color="#628c68",
        label="Hand-scheduled MXU1 Q, same bytes",
    )
    ax.set(xticks=list(index), xticklabels=labels, ylabel="RMS error / source output RMS (%)")
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, legend_labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.84), ncol=3, fontsize=8
    )
    fig.suptitle(
        "π₀.₅ compiled +3/+11: format versus measured MXU0 and MXU1 error",
        y=0.98,
    )
    fig.text(
        0.5,
        0.90,
        "Q and down are separate GEMM bodies; MXU1 Q uses identical bytes; no full layer",
        ha="center",
        va="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.14, top=0.73)
    save(fig, out / "36_pi05_compiled_global_scale_model_error")


def staged_o_projection_row(data: dict, evidence_root: Path, checksums: dict) -> dict:
    """Check measured P·V → selected O projection bytes and factor provenance."""
    top = data["pi_staged_o_operands"]
    profile = data["pi_staged_o_profile"]
    verified = data["pi_staged_o_verification"]
    analysis = data["pi_staged_o_analysis"]
    root = "pi05-staged-o-operands-v1"

    def checked(relative: str, expected: str, *, size: int | None = None) -> bytes:
        raw = (evidence_root / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected or (size is not None and len(raw) != size):
            raise ValueError(f"staged O evidence differs: {relative}")
        checksums[f"pi_staged_o:{relative}"] = {"path": relative, "sha256": expected}
        return raw

    manifest = json.loads(checked(f"{root}/manifest.json", top["operand_manifest_sha256"]))
    if (
        top["schema"] != "merlin.atlas_pi05_staged_o_projection_operands.v1"
        or top["device_execution"]
        or top["composed_attention_executed"]
        or top["host_conversion_checked_elements"] != [102400, 2097152]
        or manifest["schema"] != "merlin.atlas_real_matrix_operands.v1"
        or manifest["matrix_shape"] != [50, 1024, 2048]
        or manifest["activation_e8m0_code"] != 127
        or manifest["weight_e8m0_code"] != 127
        or manifest["value_product_operand_receipt_sha256"] != checksums["pi_value_product_operands"]["sha256"]
        or manifest["generated_host_c_sha256"] != top["generated_host_c_sha256"]
        or manifest["compiled_application_manifest_sha256"]
        != data["pi_value_product_operands"]["application_manifest_sha256"]
        or profile["schema"] != "atlas.real_source_matrix_profile.v1"
        or profile["real_operand_manifest_sha256"] != top["operand_manifest_sha256"]
        or profile["program_sha256"] != manifest["program_sha256"]
        or profile["source_shape"] != [50, 1024, 2048]
        or profile["model_revision"] != "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
        or profile["memory_contract"]["backend"] != "CurveMemoryBackend"
        or profile["memory_contract"]["numerics"] != "rtl"
        or profile["memory_contract"]["curve_sha256"]
        != "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
        or verified["schema"] != "atlas.real_source_matrix_verification.v1"
        or verified["receipt_sha256"] != checksums["pi_staged_o_profile"]["sha256"]
        or verified["operand_manifest_sha256"] != top["operand_manifest_sha256"]
        or verified["rtl_fma_sampled_mac_checks"] < 4
        or analysis["schema"] != "merlin.pi05_staged_o_projection_analysis.v1"
        or analysis["operand_manifest_sha256"] != top["operand_manifest_sha256"]
        or analysis["operand_receipt_sha256"] != checksums["pi_staged_o_operands"]["sha256"]
        or analysis["profile_sha256"] != checksums["pi_staged_o_profile"]["sha256"]
        or analysis["verification_sha256"] != checksums["pi_staged_o_verification"]["sha256"]
        or analysis["hypothetical_isolated_scales_compiled_or_measured_on_staged_input"]
        or analysis["composed_attention_or_layer_executed"]
    ):
        raise ValueError("staged output-projection model or analysis provenance differs")
    for name, record in manifest["files"].items():
        checked(f"{root}/{name}", record["sha256"], size=record["bytes"])
    checked(f"{root}/staged-activation-f32.bin", manifest["staged_pv_activation_sha256"], size=50 * 2048 * 4)
    if (
        manifest["staged_pv_activation_sha256"] != top["staged_activation_sha256"]
        or manifest["staged_pv_activation_sha256"] != analysis["staged_activation_sha256"]
        or manifest["source_pv_activation_sha256"] != top["source_activation_sha256"]
        or manifest["files"]["source-output-f32.bin"]["sha256"] != top["source_output_sha256"]
        or manifest["application_fixture_sha256"] != analysis["source_application_fixture_sha256"]
        or manifest["projection_fixture_sha256"] != analysis["source_projection_fixture_sha256"]
        or analysis["isolated_o_operand_manifest_sha256"] != checksums["pi_expert_o_operands"]["sha256"]
    ):
        raise ValueError("staged O source or isolated scale binding differs")
    application = json.loads((evidence_root / "pi05-value-product-compiled-application-manifest-v1.json").read_text())
    segment = next(item for item in application["segments"] if item["path"] == "segments/region_133")
    checked("pi05-staged-o-region133-manifest-v1.json", segment["manifest_sha256"])
    checked("pi05-staged-o-region133-execution-plan-v1.json", profile["execution_plan_sha256"])
    checked("pi05-application-scale-region133-program-v1.bin", top["program_sha256"])
    checked("pi05-application-scale-region133-host-v1.c", top["generated_host_c_sha256"])
    if len(profile["samples"]) != 2 or verified["model_cycles"] != [x["device_cycles"] for x in profile["samples"]]:
        raise ValueError("staged O repeated samples differ")
    for index, sample in enumerate(profile["samples"]):
        checked(f"pi05-staged-o-output-v1/sample-{index:02d}.bin", sample["output_sha256"], size=131072)
    if (
        profile["samples"][0]["output_sha256"] != profile["samples"][1]["output_sha256"]
        or profile["samples"][0]["output_sha256"] != verified["output_sha256"]
        or profile["samples"][0]["output_sha256"] != analysis["model_output_sha256"]
        or not verified["cycle_repeatability_criterion_passed"]
        or abs(
            analysis["results"]["selected_e4m3_both_operands_npu_model"]["rms"] - verified["error_vs_source_f32"]["rms"]
        )
        > 1e-6
    ):
        raise ValueError("staged O raw output or error differs")
    first = profile["samples"][0]
    return {
        "M": 50,
        "N": 1024,
        "K": 2048,
        "model_cycles_first": first["device_cycles"],
        "model_cycles_second": profile["samples"][1]["device_cycles"],
        "strict_repeatability_passed": verified["cycle_repeatability_criterion_passed"],
        "dma_load_bytes": first["dma_load_bytes"],
        "dma_store_bytes": first["dma_store_bytes"],
        "mxu0_peak_fraction": first["mxu0_peak_fraction"],
        "resource_bound_utilization": first["resource_bound_utilization"],
        "source_output_rms": verified["source_rms_f32"],
        **{key + "_rms": value["rms"] for key, value in analysis["results"].items()},
        "model_output_sha256": verified["output_sha256"],
    }


def staged_o_projection_figure(row: dict, out: Path) -> None:
    keys = (
        ("measured_pv_with_f32_o_weight_rms", "Measured P·V, F32 W", "#698f62"),
        ("selected_e4m3_o_activation_with_f32_weight_rms", "E4M3 A, F32 W", "#6c5b7b"),
        ("measured_pv_with_selected_e4m3_o_weight_rms", "F32 A, E4M3 W", "#e38c3b"),
        ("selected_e4m3_both_operands_format_only_rms", "Selected format only", "#c06c84"),
        ("selected_e4m3_both_operands_npu_model_rms", "Selected model run", "#3569a8"),
        ("isolated_scaled_bf16_to_fp8_both_operands_format_only_rms", "Scaled candidate, format only", "#b65f73"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    axes[0].barh(
        [item[1] for item in reversed(keys)],
        [row[item[0]] for item in reversed(keys)],
        color=[item[2] for item in reversed(keys)],
    )
    axes[0].set(xlabel="RMS error versus source O output")
    axes[1].bar(
        ["MXU0 useful peak", "DRAM resource charge"],
        [100 * row["mxu0_peak_fraction"], 100 * row["resource_bound_utilization"]],
        color=["#3569a8", "#e38c3b"],
    )
    axes[1].set(ylabel="Percent", ylim=(0, 100))
    axes[1].text(
        0.5,
        0.95,
        f"{row['model_cycles_first']:,} first-sample model cycles\n"
        f"{row['dma_load_bytes']:,} B load; {row['dma_store_bytes']:,} B store",
        transform=axes[1].transAxes,
        ha="center",
        va="top",
        fontsize=9,
    )
    fig.suptitle(
        "π₀.₅ staged P·V → O projection: selected application conversion and model run\n"
        "Separate device programs with Python staging; scaled candidate is format only; no composed attention"
    )
    fig.tight_layout()
    save(fig, out / "33_pi05_staged_attention_output_projection")


def staged_attention_rows(data: dict, evidence_root: Path, checksums: dict) -> list[dict]:
    """Check the measured score → scale → softmax byte chain and return per-head error."""
    assembly = data["pi_measured_score_assembly"]
    scale = data["pi_measured_score_scale_profile"]
    scale_verified = data["pi_measured_score_scale_verification"]
    prepare = data["pi_measured_score_softmax_prepare"]
    softmax = data["pi_measured_score_softmax_profile"]
    repeat = data["pi_measured_score_softmax_repeat"]
    verified = data["pi_measured_score_softmax_verification"]
    direct = data["pi_expert_balanced_verification"]

    def checked(relative: str, expected: str, *, size: int | None = None) -> bytes:
        raw = (evidence_root / relative).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected or (size is not None and len(raw) != size):
            raise ValueError(f"staged attention evidence differs: {relative}")
        checksums[f"pi_attention_stage:{relative}"] = {"path": relative, "sha256": actual}
        return raw

    if (
        assembly["schema"] != "merlin.pi05_measured_attention_scores.v1"
        or assembly["operand_receipt_sha256"] != checksums["pi_attention_score_operands"]["sha256"]
        or assembly["shape"] != [1, 8, 50, 1018]
        or len(assembly["heads"]) != 8
        or scale["schema"] != "atlas.real_pointwise_application_region_profile.v1"
        or scale["region"] != "region_116"
        or scale["input0_sha256"] != assembly["score_sha256"]
        or scale["input1_sha256"] != assembly["scale_constant_sha256"]
        or scale["numerics"] != "rtl"
        or scale["memory_curve_sha256"] != "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
        or scale["model_revision"] != "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
        or not scale["full_output_matches_independent_bf16_multiply"]
        or scale_verified["schema"] != "atlas.real_pointwise_application_region_verification.v1"
        or scale_verified["profile_sha256"] != checksums["pi_measured_score_scale_profile"]["sha256"]
        or scale_verified["program_sha256"] != scale["program_sha256"]
        or scale_verified["input0_sha256"] != scale["input0_sha256"]
        or scale_verified["input1_sha256"] != scale["input1_sha256"]
        or scale_verified["checked_cells"] != 407200
        or prepare["schema"] != "merlin.atlas_pi05_measured_score_softmax_prepare.v1"
        or prepare["score_assembly_sha256"] != checksums["pi_measured_score_assembly"]["sha256"]
        or prepare["scale_profile_sha256"] != checksums["pi_measured_score_scale_profile"]["sha256"]
        or prepare["source_prepare_sha256"] != checksums["pi_expert_balanced_prepare"]["sha256"]
        or prepare["checked_score_cells"] != 407200
        or not prepare["generated_host_prepare_accepted"]
        or softmax["host_prepare_sha256"] != checksums["pi_measured_score_softmax_prepare"]["sha256"]
        or softmax["score_origin"] != prepare["score_origin"]
        or softmax["program_sha256"] != data["pi_expert_balanced_profile"]["program_sha256"]
        or softmax["numerics"] != "rtl"
        or softmax["memory_curve_sha256"] != scale["memory_curve_sha256"]
        or repeat["output_sha256"] != softmax["output_sha256"]
        or repeat["host_prepare_sha256"] != softmax["host_prepare_sha256"]
        or repeat["device_model_cycles"] != softmax["device_model_cycles"]
        or verified["profile_sha256"] != checksums["pi_measured_score_softmax_profile"]["sha256"]
        or verified["repeat_profile_sha256"] != checksums["pi_measured_score_softmax_repeat"]["sha256"]
        or not verified["generated_c_packed_input_matches_model_image"]
        or not verified["generated_c_scattered_output_matches_saved_output"]
        or not verified["repeated_cold_run_matches_cycles_and_output"]
        or verified["checked_output_cells"] != 407200
        or verified["masked_nonzero_cells"] != 0
        or verified["model_vs_original_source_f32"] is None
    ):
        raise ValueError("staged attention score-to-softmax chain differs")
    checked("pi05-measured-attention-scores-v2.bin", assembly["score_sha256"], size=407200 * 4)
    checked("pi05-score-scale-constant-v1.bin", assembly["scale_constant_sha256"], size=407200 * 4)
    checked("pi05-score-scale-application-source-request-v1.json", assembly["application_source_request_sha256"])
    application = data["pi_expert_balanced_application"]
    if application["status"] != "emitted_diagnostic":
        raise ValueError("selected application no longer emitted")
    app_manifest = json.loads(
        checked(
            "pi05-one-expert-layer-balanced-softmax-manifest-v1.json",
            data["pi_attention_score_operands"]["application_manifest_sha256"],
        )
    )
    segment = next(item for item in app_manifest["segments"] if item["path"] == "segments/region_116")
    if scale["compiled_manifest_sha256"] != segment["manifest_sha256"]:
        raise ValueError("score scale compiled manifest differs")
    checked("pi05-score-scale-region116-program-v1.bin", scale["program_sha256"])
    checked("pi05-score-scale-region116-host-v1.c", scale["generated_c_sha256"])
    checked("pi05-score-scale-region116-manifest-v1.json", segment["manifest_sha256"])
    checked("pi05-score-scale-region116-execution-plan-v1.json", scale["execution_plan_sha256"])
    if len(scale["samples"]) != 2 or scale_verified["model_cycles"] != [
        item["device_model_cycles"] for item in scale["samples"]
    ]:
        raise ValueError("repeated score scale model runs differ")
    for sample in scale["samples"]:
        checked(
            f"pi05-measured-score-scale-output-v2/{sample['output_file']}", sample["output_sha256"], size=407200 * 2
        )
    if scale["samples"][0]["output_sha256"] != prepare["measured_scaled_score_sha256"]:
        raise ValueError("scaled score output differs from softmax input")
    if scale_verified["output_sha256"] != scale["samples"][0]["output_sha256"]:
        raise ValueError("independent scaled output differs")
    for name, record in prepare["files"].items():
        checked(f"pi05-measured-score-softmax-prepare-v1/{name}", record["sha256"], size=record["bytes"])
    if prepare["generated_host_c_sha256"] != data["pi_expert_balanced_prepare"]["extracted_c_sha256"]:
        raise ValueError("softmax host admission C differs")
    for version, profile in (("v1", softmax), ("v2", repeat)):
        checked(f"pi05-measured-score-softmax-output-{version}.bin", profile["output_sha256"], size=407200 * 2)
        checked(
            f"pi05-measured-score-softmax-physical-{version}.bin",
            profile["output_physical_sha256"],
            size=13 * 32 * 2048,
        )
    checked("pi05-measured-score-softmax-verifier-packing-v1.c", verified["generated_c_packing_sha256"])
    if len(verified["per_row_original_source_error_rms"]) != 400 or len(direct["per_row_source_error_rms"]) != 400:
        raise ValueError("attention probability row diagnostics differ")
    rows = []
    for head in range(8):
        start, end = head * 50, (head + 1) * 50
        staged = verified["per_row_original_source_error_rms"][start:end]
        baseline = direct["per_row_source_error_rms"][start:end]
        rows.append(
            {
                "head": head,
                "source_score_balanced_softmax_rms": math.sqrt(sum(value * value for value in baseline) / 50),
                "measured_score_staged_softmax_rms": math.sqrt(sum(value * value for value in staged) / 50),
                "score_gemm_cycles_per_head": data[f"pi_attention_score_head_{head}_profile"]["samples"][0][
                    "device_cycles"
                ],
                "score_scale_cycles_all_heads": scale["samples"][0]["device_model_cycles"],
                "softmax_cycles_all_heads": softmax["device_model_cycles"],
            }
        )
    return rows


def staged_attention_figure(rows: list[dict], out: Path) -> None:
    heads = [row["head"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    axes[0].plot(
        heads,
        [row["source_score_balanced_softmax_rms"] * 1e3 for row in rows],
        marker="o",
        label="Softmax on source scores",
        color="#3569a8",
    )
    axes[0].plot(
        heads,
        [row["measured_score_staged_softmax_rms"] * 1e3 for row in rows],
        marker="o",
        label="Measured Q·Kᵀ → scale → softmax",
        color="#e38c3b",
    )
    axes[0].set(xlabel="GQA query head", ylabel="Probability RMS error vs source (×10⁻³)")
    axes[0].set_xticks(heads)
    axes[0].legend(frameon=False, fontsize=8)
    labels = ("Q·Kᵀ, one head", "Scale, all heads", "Softmax, all heads")
    cycles = (
        rows[0]["score_gemm_cycles_per_head"],
        rows[0]["score_scale_cycles_all_heads"],
        rows[0]["softmax_cycles_all_heads"],
    )
    axes[1].bar(labels, [value / 1e6 for value in cycles], color=("#3569a8", "#698f62", "#e38c3b"))
    axes[1].set(ylabel="Millions of npu_model cycles, separate runs")
    axes[1].tick_params(axis="x", labelrotation=13)
    fig.suptitle(
        "π₀.₅ expert score path: actual device outputs propagated between three programs\n"
        "Independent invocations under calibrated RTL-mode npu_model; no host-ISA or complete attention timing"
    )
    fig.tight_layout()
    save(fig, out / "30_pi05_staged_attention_score_softmax")


def measured_qkv_propagation_rows(data: dict, evidence_root: Path, checksums: dict) -> list[dict]:
    report = data["pi_measured_qkv_propagation"]
    if (
        report["schema"] != "merlin.pi05_measured_qkv_source_attention_propagation.v2"
        or report["complete_attention_or_layer_executed"]
        or report["downstream_ops_compiled_or_measured_with_these_qkv"]
        or [item["measured_projections"] for item in report["cases"]]
        != ["q", "k", "v", "qk", "qv", "kv", "qkv", "q_mxu1", "q_mxu1_kv"]
    ):
        raise ValueError("measured QKV source-math propagation scope differs")

    def checked(relative: str, expected: str) -> bytes:
        raw = (evidence_root / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"measured QKV evidence differs: {relative}")
        checksums[f"pi_measured_qkv:{relative}"] = {"path": relative, "sha256": expected}
        return raw

    projection = json.loads(
        checked("pi05-expert-projection-source-v1/manifest.json", report["projection_fixture_sha256"])
    )
    application = json.loads(
        checked("pi05-expert-application-inputs-v1/manifest.json", report["application_fixture_sha256"])
    )
    if (
        projection["application_input_fixture_sha256"] != report["application_fixture_sha256"]
        or report["softmax_prepare_sha256"] != checksums["pi_expert_softmax_prepare"]["sha256"]
    ):
        raise ValueError("measured QKV source fixture binding differs")
    for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
        for role in ("source-output", "activation") if name == "self_attn.o_proj" else ("source-output",):
            record = projection["rows"][name][role]
            checked(f"pi05-expert-projection-source-v1/{record['filename']}", record["sha256"])
    for index in (5, 11, 12, 14, 15, 16):
        record = application["inputs"][index]
        checked(f"pi05-expert-application-inputs-v1/{record['filename']}", record["sha256"])
    for name, expected in (
        ("source-scores-f32.bin", report["source_score_sha256"]),
        ("source-mask-f32.bin", report["source_mask_sha256"]),
    ):
        checked(f"pi05-expert-softmax-prepare-v3/{name}", expected)
    for name in "qkv":
        receipt = report["measured_projection_receipts"][name]
        profile = json.loads(checked(f"pi05-expert-{name}-real-profile-v1.json", receipt["profile_sha256"]))
        manifest = json.loads(
            checked(f"pi05-expert-{name}-real-operands-v1/manifest.json", receipt["operand_manifest_sha256"])
        )
        if (
            profile["real_operand_manifest_sha256"] != receipt["operand_manifest_sha256"]
            or profile["samples"][0]["output_sha256"] != receipt["physical_output_sha256"]
            or profile["samples"][0]["numerical_comparison"]["scaled_output_sha256"] != receipt["scaled_output_sha256"]
            or receipt["model_cycles"] != [sample["device_cycles"] for sample in profile["samples"]]
            or receipt["scale_codes"] != [manifest["activation_e8m0_code"], manifest["weight_e8m0_code"]]
        ):
            raise ValueError(f"measured {name.upper()} projection binding differs")
        for sample in profile["samples"]:
            checked(f"pi05-expert-{name}-real-profile-output-v1/{sample['output_file']}", sample["output_sha256"])
    mxu1 = report["measured_projection_receipts"]["q_mxu1"]
    mxu1_matrix = data["pi_expert_q_mxu1_full"]
    if (
        mxu1["matrix_receipt_sha256"] != checksums["pi_expert_q_mxu1_full"]["sha256"]
        or mxu1["physical_output_sha256"] != mxu1_matrix["mxu1_output_sha256"]
        or mxu1["model_cycles"] != mxu1_matrix["aggregate_model_cycles"]
        or not mxu1["same_physical_e4m3_input_bytes_as_q_mxu0"]
        or mxu1["semantic_mxu1_selected"]
    ):
        raise ValueError("measured MXU1 Q source-math propagation differs")
    for repeat in range(2):
        checked(f"pi05-expert-q-mxu1-full-v1/full-output-sample-{repeat:02d}.bin", mxu1["physical_output_sha256"])
    rows = []
    for case in report["cases"]:
        if not case["finite"]:
            raise ValueError("measured QKV propagation is nonfinite")
        row = {"measured_projections": case["measured_projections"]}
        for stage, key in (
            ("score", "scores"),
            ("probability", "probabilities"),
            ("context", "context"),
            ("o_output", "o_output"),
        ):
            row[f"{stage}_error_rms"] = case[f"{stage}_error"]["rms"]
            row[f"{stage}_relative_error"] = case[f"{stage}_error"]["rms"] / report["source_output_rms"][key]
        rows.append(row)
    return rows


def measured_qkv_propagation_figure(rows: list[dict], out: Path) -> None:
    labels = [
        {"q_mxu1": "Q1", "q_mxu1_kv": "Q1KV"}.get(row["measured_projections"], row["measured_projections"].upper())
        for row in rows
    ]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.3))
    indices = list(range(len(rows)))
    for axis, stages in zip(axes, (("score", "probability"), ("context", "o_output")), strict=True):
        for offset, stage, color, title in (
            (-0.17, stages[0], "#3569a8", stages[0].replace("_", " ").title()),
            (0.17, stages[1], "#e38c3b", stages[1].replace("_", " ").title()),
        ):
            axis.bar(
                [index + offset for index in indices],
                [100 * row[f"{stage}_relative_error"] for row in rows],
                0.34,
                label=title,
                color=color,
            )
        axis.set_xticks(indices, labels)
        axis.set(ylabel="RMS error / source RMS (%)", xlabel="Measured projection outputs substituted")
        axis.legend(loc="upper left", bbox_to_anchor=(0, 1.10), ncol=2, frameon=False, fontsize=8)
    fig.suptitle(
        "π₀.₅ expert: measured Q/K/V projection errors propagated through source attention math\n"
        "Q1 = hand-scheduled MXU1 Q; downstream rotary, mask, softmax, P·V and O are PyTorch F32"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, out / "34_pi05_measured_qkv_source_attention_propagation")


def profile_figure(data: dict, out: Path) -> None:
    profiles = (data["gemma_projection"], data["pi_projection"])
    labels = ("Gemma decode gate", "π₀.₅ expert gate")
    warm = [p["samples"][1] for p in profiles]
    if any(len(p["samples"]) != 2 for p in profiles):
        raise ValueError("expected first and warm samples")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    x = list(range(2))
    cycles = [s["device_cycles"] / 1e6 for s in warm]
    bounds = [s["resource_bound_cycles"] / 1e6 for s in warm]
    axes[0].bar(x, cycles, color="#3569a8", label="Observed model cycles")
    axes[0].bar(x, bounds, color="#e38c3b", label="DRAM resource bound")
    axes[0].set_ylabel("Millions of npu_model cycles")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].bar(x, [s["dma_load_bytes"] / 1e6 for s in warm], color="#3569a8", label="Load")
    axes[1].bar(
        x,
        [s["dma_store_bytes"] / 1e6 for s in warm],
        bottom=[s["dma_load_bytes"] / 1e6 for s in warm],
        color="#e38c3b",
        label="Store",
    )
    axes[1].set_ylabel("Actual DMA bytes (MB)")
    axes[1].legend(frameon=False, fontsize=8)
    axes[2].bar(
        [i - 0.18 for i in x],
        [100 * s["resource_bound_utilization"] for s in warm],
        0.35,
        color="#e38c3b",
        label="Resource bound / cycles",
    )
    axes[2].bar(
        [i + 0.18 for i in x],
        [100 * s["mxu0_peak_fraction"] for s in warm],
        0.35,
        color="#3569a8",
        label="Useful MXU0 peak",
    )
    axes[2].set_ylabel("Fraction (%)")
    axes[2].set_title("Orange: DRAM bound · blue: useful MXU0 peak", fontsize=9)
    for i, sample in enumerate(warm):
        bound_pct = 100 * sample["resource_bound_utilization"]
        mxu_pct = 100 * sample["mxu0_peak_fraction"]
        axes[2].text(i - 0.18, bound_pct + 0.7, f"{bound_pct:.2f}%", ha="center", fontsize=8)
        axes[2].text(i + 0.18, max(mxu_pct + 1.5, 2.0), f"{mxu_pct:.3f}%", ha="center", fontsize=8)
    axes[2].set_ylim(0, 88)
    for ax in axes:
        ax.set_xticks(x, labels, rotation=20, ha="right")
    fig.suptitle(
        "Complete-shape diagnostic projections on pinned npu_model\n"
        "Synthetic E4M3 inputs; warm sample; calibrated curve; no host/RTL cycles"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out / "07_measured_projection_profiles")


def measured_sweep_rows(data: dict) -> list[dict]:
    baseline = data["pi_projection"]
    rows = []
    for axis, keys in MEASURED_SWEEP.items():
        for key in ("pi_projection", *keys):
            profile = data[key]
            warm = profile["samples"][1]
            rows.append(
                {
                    "axis": axis,
                    "dimension": profile["source_shape"]["MNK".index(axis)],
                    "source_shape": "x".join(str(v) for v in profile["source_shape"]),
                    "body_shape": "x".join(str(v) for v in profile["body_shape"]),
                    "baseline": key == "pi_projection",
                    "launches": len(warm["launches"]),
                    "launch_grid": "x".join(str(v) for v in profile["launch_counts"]),
                    "physical_output_tiles_per_launch": math.ceil(profile["body_shape"][0] / 32)
                    * math.ceil(profile["body_shape"][1] / 32),
                    "first_model_cycles": profile["samples"][0]["device_cycles"],
                    "model_cycles": warm["device_cycles"],
                    "dma_load_bytes": warm["dma_load_bytes"],
                    "dma_store_bytes": warm["dma_store_bytes"],
                    "activation_load_bytes": warm["dma_bytes_by_operand"]["activation_load"],
                    "weight_load_bytes": warm["dma_bytes_by_operand"]["weight_load"],
                    "output_store_bytes": warm["dma_bytes_by_operand"]["output_store"],
                    "resource_bound_cycles": warm["resource_bound_cycles"],
                    "resource_bound_fraction": warm["resource_bound_utilization"],
                    "useful_mxu0_peak_fraction": warm["mxu0_peak_fraction"],
                    "program_sha256": profile["program_sha256"],
                    "source_operand_kind": profile["operand_kind"],
                    "model_revision": profile["model_revision"],
                    "memory_curve_sha256": profile["memory_contract"]["curve_sha256"],
                    "numeric_mode": profile["memory_contract"]["numerics"],
                    "rtl_status": profile["rtl_status"],
                }
            )
    if baseline["source_shape"] != [50, 4096, 1024]:
        raise ValueError("measured sweep anchor changed")
    return rows


def measured_sweep_figure(rows: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(17, 10), squeeze=False)
    metrics = (
        ("model_cycles", "Model cycles / anchor (%)", True),
        ("dma_load_bytes", "DMA load / anchor (%)", True),
        ("useful_mxu0_peak_fraction", "Useful MXU0 peak (%)", False),
        ("resource_bound_fraction", "DRAM bound / cycles (%)", False),
    )
    for i, axis in enumerate("MNK"):
        selected = sorted((r for r in rows if r["axis"] == axis), key=lambda r: r["dimension"])
        positions = list(range(len(selected)))
        anchor = next(r for r in selected if r["baseline"])
        for j, (metric, title, normalize) in enumerate(metrics):
            ax = axes[i][j]
            values = [100 * r[metric] / anchor[metric] if normalize else 100 * r[metric] for r in selected]
            ax.plot(
                positions,
                values,
                color="#3569a8",
                linewidth=1.6,
                zorder=1,
            )
            for position, row, value in zip(positions, selected, values, strict=True):
                ax.scatter(
                    position,
                    value,
                    color="#e38c3b" if row["baseline"] else "#3569a8",
                    s=45,
                    zorder=2,
                )
            if normalize:
                ax.axhline(100, color="#e38c3b", linestyle="--", linewidth=0.8)
                spread = max(values) - min(values)
                padding = max(0.4, spread * 0.16)
                ax.set_ylim(min(values) - padding, max(values) + padding)
            elif metric == "resource_bound_fraction":
                ax.set_ylim(0, 100)
            else:
                ax.set_ylim(0, max(values) * 1.15)
            tick_labels = [
                f"{r['dimension']}\n{r['launches']} launches" if j == 0 else str(r["dimension"]) for r in selected
            ]
            ax.set_xticks(positions, tick_labels)
            ax.set_xlim(-0.3, len(positions) - 0.7)
            ax.set_xlabel(f"{axis} dimension")
            ax.set_ylabel(title)
    fig.suptitle(
        "π₀.₅ expert gate one-axis measured shape sweep · anchor (50,4096,1024) in orange\n"
        "Discrete selected shapes; warm npu_model cycles; synthetic E4M3; calibrated DMA; no host/RTL timing"
    )
    fig.tight_layout()
    save(fig, out / "12_measured_gemm_shape_sweep")


def score_probe_rows(data: dict) -> list[dict]:
    gemma = data["gemma_score_body"]
    pi = data["pi_score_projection"]
    return [
        {
            "model": "Gemma 2 2B decode",
            "scope": "QK score matrix only; no mask, softcap, softmax or value product",
            "operand_kind": "deterministic synthetic admitted E4M3; scale one; not model accuracy",
            "source_shape_mnk": "1x160x256",
            "launches": 1,
            "checked_warmups": 0,
            "model_cycles": gemma["device_cycles"][1],
            "dma_load_bytes": None,
            "dma_store_bytes": None,
            "program_sha256": gemma["program_sha256"],
            "model_revision": gemma["model_revision"],
            "curve_sha256": gemma["memory_contract"]["curve_sha256"],
            "numeric_mode": gemma["memory_contract"]["numerics"],
            "rtl_status": "unverified",
        },
        {
            "model": "π₀.₅ expert denoise",
            "scope": "QK score matrix only; no mask, softmax or value product",
            "operand_kind": pi["operand_kind"],
            "source_shape_mnk": "50x1018x256",
            "launches": 2,
            "checked_warmups": pi["warmup_complete_shapes"],
            "model_cycles": pi["samples"][1]["device_cycles"],
            "dma_load_bytes": pi["samples"][1]["dma_load_bytes"],
            "dma_store_bytes": pi["samples"][1]["dma_store_bytes"],
            "program_sha256": pi["program_sha256"],
            "model_revision": pi["model_revision"],
            "curve_sha256": pi["memory_contract"]["curve_sha256"],
            "numeric_mode": pi["memory_contract"]["numerics"],
            "rtl_status": pi["rtl_status"],
        },
    ]


def measured_attention_rows(data: dict, evidence_root: Path) -> list[dict]:
    rows = []
    cases = data["attention_ablation"]["cases"]
    for index, key in ATTENTION_MEASURED.items():
        case, profile = cases[index], data[key]
        streamed = "samples" in profile
        sample = profile["samples"][1] if streamed else None
        rows.append(
            {
                "case": f"case-{index:03d}",
                "anchor": case["anchor"],
                "axis": case["axis"],
                "shape_m": case["shape"][0],
                "shape_n": case["shape"][1],
                "shape_k": case["shape"][2],
                "launches": case["launch_count"],
                "warmup_complete_shapes": profile["warmup_complete_shapes"] if streamed else 0,
                "model_cycles": sample["device_cycles"] if streamed else profile["device_cycles"][1],
                "dma_load_bytes": sample["dma_load_bytes"] if streamed else None,
                "dma_store_bytes": sample["dma_store_bytes"] if streamed else None,
                "useful_mxu0_peak_fraction": sample["mxu0_peak_fraction"] if streamed else None,
                "scope": "QK score matrix body only; no full attention or layer",
                "program_sha256": profile["program_sha256"],
                "receipt_sha256": hashlib.sha256((evidence_root / INPUTS[key]).read_bytes()).hexdigest(),
                "model_revision": profile["model_revision"],
                "memory_curve_sha256": profile["memory_contract"]["curve_sha256"],
                "numeric_mode": profile["memory_contract"]["numerics"],
                "rtl_status": profile.get("rtl_status", "unverified"),
            }
        )
    return rows


def measured_attention_figure(rows: list[dict], out: Path) -> None:
    anchors = (
        ("gemma_decode_score", "Gemma decode Q·Kᵀ"),
        ("pi05_expert_score", "π₀.₅ expert Q·Kᵀ"),
        ("pi05_vision_score", "π₀.₅ vision Q·Kᵀ"),
    )
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), squeeze=False)
    for i, (anchor_name, label) in enumerate(anchors):
        baseline = next(row for row in rows if row["anchor"] == anchor_name and row["axis"] == "baseline")
        for j, axis in enumerate("MNK"):
            ax = axes[i][j]
            selected = sorted(
                (row for row in rows if row["anchor"] == anchor_name and row["axis"] in (axis, "baseline")),
                key=lambda row: row[f"shape_{axis.lower()}"],
            )
            if len(selected) == 1:
                ax.text(0.5, 0.5, "No measured variants", ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"{label} · {axis}")
                continue
            values = [100 * row["model_cycles"] / baseline["model_cycles"] for row in selected]
            ax.plot(range(len(selected)), values, color="#3569a8", linewidth=1.5)
            for position, row, value in zip(range(len(selected)), selected, values, strict=True):
                ax.scatter(position, value, color="#e38c3b" if row is baseline else "#3569a8", s=46, zorder=2)
            ax.axhline(100, color="#e38c3b", linestyle="--", linewidth=0.8)
            ax.set_xticks(range(len(selected)), [str(row[f"shape_{axis.lower()}"]) for row in selected])
            ax.set_xlim(-0.35, len(selected) - 0.65)
            ax.set_ylim(
                min(values) - max(1, (max(values) - min(values)) * 0.18),
                max(values) + max(1, (max(values) - min(values)) * 0.18),
            )
            ax.set_xlabel(f"Source {axis}")
            ax.set_ylabel("Model cycles / anchor (%)")
            ax.set_title(f"{label} · {axis}")
    fig.suptitle(
        "Measured Q·Kᵀ score bodies · discrete selected shapes · orange is source anchor\n"
        "Pinned npu_model, RTL numerics, calibrated DMA; synthetic E4M3; no softmax, value product, host or RTL time"
    )
    fig.tight_layout()
    save(fig, out / "13_measured_attention_score_shape_sweep")


def coverage_matrix_rows(data: dict) -> list[dict]:
    """Keep structural demand separate from diagnostic bodies and full operators."""
    measured = {
        ("gemma/decode", "gemm"): (1, 0),
        ("pi05/denoise_step", "gemm"): (1, 7),
        ("gemma/decode", "attention"): (1, 7),
        ("pi05/denoise_step", "attention"): (1, 6),
        ("pi05/prefix", "attention"): (1, 2),
        ("pi05/prefix", "conv_patch"): (1, len(PATCH_MEASURED_VARIANTS)),
    }
    statuses = {}
    for demand in data["demand"]["rows"]:
        statuses.setdefault((demand["phase"], demand["family"]), set()).add(demand["kernel_library_coverage"])
    rows = []
    for family in data["matrix"]["family_matrix"]:
        name = family["family"]
        for phase in PHASES:
            item = family["phases"].get(phase)
            if not item or not item["calls"]:
                continue
            anchor, variants = measured.get((phase, name), (0, 0))
            diagnostic = (
                "compiled_matrix_body_only"
                if name == "gemm"
                else "compiled_qk_score_body_only"
                if name == "attention"
                else "flattened_matrix_body_compiled;full_conv_unsupported"
                if name == "conv_patch"
                else "no_same_shape_diagnostic_measurement"
            )
            rows.append(
                {
                    "phase": phase,
                    "family": name,
                    "planned_workload_calls": item["calls"],
                    "distinct_source_geometries": item["distinct_geometries"],
                    "source_dtypes": "|".join(item["source_dtypes"]),
                    "known_source_flops": item["known_flops"],
                    "calls_without_flop_formula": item["unknown_flop_calls"],
                    "source_logical_bytes": item["known_logical_bytes"],
                    "calls_without_logical_byte_formula": item["unknown_byte_calls"],
                    "kernel_library_coverage": "|".join(sorted(statuses.get((phase, name), ()))),
                    "diagnostic_compiler_status": diagnostic,
                    "npu_model_measured_anchor_shapes": anchor,
                    "npu_model_measured_one_axis_variants": variants,
                    "npu_model_measured_real_operand_panels": (
                        12 if (phase, name) == ("pi05/prefix", "conv_patch") else 0
                    ),
                    "npu_model_measured_real_operand_first_panel_scale_variants": (
                        len(PATCH_SCALE_VARIANTS) if (phase, name) == ("pi05/prefix", "conv_patch") else 0
                    ),
                    "npu_model_measured_mxu1_real_output_tiles": (
                        288 if (phase, name) == ("pi05/prefix", "conv_patch") else 0
                    ),
                    "npu_model_measured_mxu1_real_matrix_body": ((phase, name) == ("pi05/prefix", "conv_patch")),
                    "full_operator_source_equivalent_npu_model_measured": False,
                    "full_layer_source_equivalent_npu_model_measured": False,
                    "rtl_same_program_measured": False,
                }
            )
    if len(rows) != 43:
        raise ValueError("family/phase coverage matrix changed")
    for family, expected in (
        ("gemm", 9),
        ("attention", len(ATTENTION_MEASURED)),
        ("conv_patch", 1 + len(PATCH_MEASURED_VARIANTS)),
    ):
        observed = sum(
            row["npu_model_measured_anchor_shapes"] + row["npu_model_measured_one_axis_variants"]
            for row in rows
            if row["family"] == family
        )
        if observed != expected:
            raise ValueError(f"{family} diagnostic measurement count changed")
    return rows


def diagnostic_flop_rows(data: dict) -> list[dict]:
    """Count source-known arithmetic behind compiled diagnostic body shapes."""
    demand = {
        phase: sum(row["flops"] or 0 for row in data["demand"]["rows"] if row["phase"] == phase) for phase in PHASES
    }
    rows = []
    for phase in PHASES:
        observed = [op for op in data["ledger"]["operations"] if op["phase"] == phase]
        known = sum(
            op["source_flops_per_call"] * op["workload_repetitions"]
            for op in observed
            if op["source_flops_per_call"] is not None
        )
        compiled = sum(
            op["source_flops_per_call"] * op["workload_repetitions"]
            for op in observed
            if op["source_flops_per_call"] is not None
            and op["compiler_body_evidence"]["status"] == "compiled_diagnostic"
        )
        if known != demand[phase] or not 0 <= compiled <= known:
            raise ValueError("diagnostic source arithmetic differs from shape demand")
        rows.append(
            {
                "phase": phase,
                "source_known_workload_flops": known,
                "compiled_diagnostic_body_source_flops": compiled,
                "known_flops_without_compiled_diagnostic_body": known - compiled,
                "compiled_diagnostic_fraction_of_known_flops": compiled / known if known else None,
                "observed_fx_calls": len(observed),
                "observed_fx_compiled_diagnostic_calls": sum(
                    op["compiler_body_evidence"]["status"] == "compiled_diagnostic" for op in observed
                ),
                "observed_fx_calls_without_flop_formula": sum(op["source_flops_per_call"] is None for op in observed),
                "source_equivalent_full_layers_measured": sum(
                    layer["full_layer_latency_cycles"] is not None
                    for layer in data["ledger"]["layers"]
                    if layer["phase"] == phase
                ),
                "scope": "source-derived known FLOPs behind diagnostic body compilation; no full operator timing",
            }
        )
    known_total = sum(row["source_known_workload_flops"] for row in rows)
    compiled_total = sum(row["compiled_diagnostic_body_source_flops"] for row in rows)
    rows.append(
        {
            "phase": "total",
            "source_known_workload_flops": known_total,
            "compiled_diagnostic_body_source_flops": compiled_total,
            "known_flops_without_compiled_diagnostic_body": known_total - compiled_total,
            "compiled_diagnostic_fraction_of_known_flops": compiled_total / known_total,
            "observed_fx_calls": sum(row["observed_fx_calls"] for row in rows),
            "observed_fx_compiled_diagnostic_calls": sum(row["observed_fx_compiled_diagnostic_calls"] for row in rows),
            "observed_fx_calls_without_flop_formula": sum(
                row["observed_fx_calls_without_flop_formula"] for row in rows
            ),
            "source_equivalent_full_layers_measured": sum(
                row["source_equivalent_full_layers_measured"] for row in rows
            ),
            "scope": "source-derived known FLOPs behind diagnostic body compilation; no full operator timing",
        }
    )
    if (
        known_total != 5865490743296
        or compiled_total != 5839989112832
        or rows[-1]["observed_fx_compiled_diagnostic_calls"] != 1324
        or rows[-1]["observed_fx_calls"] != 11247
    ):
        raise ValueError("source arithmetic coverage changed from pinned ledger")
    return rows


def patch_matrix_rows(data: dict) -> list[dict]:
    rows = []
    for index, case in enumerate(data["patch_matrix_ablation"]["cases"]):
        rows.append(
            {
                "case": f"case-{index:03d}",
                "axis": case["axis"],
                "factor": case["factor"],
                "shape_m": case["shape"][0],
                "shape_n": case["shape"][1],
                "shape_k": case["shape"][2],
                "planned_launches": case["launch_count"],
                "per_launch_footprint_bytes": case["per_launch_footprint_bytes"],
                "program_sha256": "|".join(case["binary_sha256"]),
                "status": case["status"],
                "scope": "flattened matrix body; excludes patch extraction, bias, quantization and full convolution",
            }
        )
    return rows


def patch_matrix_figure(rows: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, axis in zip(axes, "MNK", strict=True):
        selected = sorted(
            (row for row in rows if row["axis"] in (axis, "baseline")), key=lambda row: row[f"shape_{axis.lower()}"]
        )
        values = [row["planned_launches"] for row in selected]
        ax.plot(range(len(selected)), values, color="#3569a8", linewidth=1.5)
        for position, row, value in zip(range(len(selected)), selected, values, strict=True):
            color = "#e38c3b" if row["axis"] == "baseline" else "#698f62" if "local" not in row["factor"] else "#3569a8"
            ax.scatter(position, value, color=color, s=50, zorder=2)
        ax.set_xticks(range(len(selected)), [str(row[f"shape_{axis.lower()}"]) for row in selected])
        ax.set_xlim(-0.35, len(selected) - 0.65)
        ax.set_ylim(0, max(values) * 1.25)
        ax.set_xlabel(f"Flattened {axis} dimension")
        ax.set_ylabel("Compiler-planned device launches")
        ax.set_title(f"{axis} factor")
    fig.suptitle(
        "π₀.₅ SigLIP patch convolution → flattened matrix body · discrete selected factors\n"
        "Orange: source shape (256,1152,588); green: valid conv size factor; blue: local matrix boundary. "
        "Launches are a plan, not measured convolution time."
    )
    fig.tight_layout()
    save(fig, out / "14_patch_conv_matrix_factor_ablation")


def patch_mac_precision_figure(data: dict, out: Path) -> None:
    probe = data["patch_mac_prefix"]
    rows = probe["rows"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(
        [row["k_prefix"] for row in rows],
        [row["rms_error_scaled"] for row in rows],
        color="#b54c4c",
        marker="o",
        label="MXU0 · RTL MAC after each K prefix",
    )
    alternative = probe["mxu1_anchor_accumulate_arithmetic_only"]["rms_error_scaled"]
    ax.scatter([588], [alternative], marker="D", s=78, color="#3569a8", label="MXU1 math only · K=588")
    ax.set_yscale("log")
    ax.set_xticks([row["k_prefix"] for row in rows])
    ax.set_xlabel("Reduction terms K")
    ax.set_ylabel("Scaled RMS error versus ideal FP8 dot product")
    ax.set_title("π₀.₅ patch: BF16 accumulation error grows with K")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left")
    fig.text(
        0.5,
        0.005,
        "65 selected real-operand lanes; full-K MXU0 matches compiled output bit for bit. "
        "MXU1 point is npu_model arithmetic only, with no compiled program or cycles.",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    save(fig, out / "15_patch_mac_precision_vs_k")


def patch_scale_rows(data: dict) -> list[dict]:
    factors = {row["name"]: row for row in data["patch_matrix_scale_prepare"]["matrix_scale_variants"]}
    rows = []
    for name in ("baseline", *PATCH_SCALE_VARIANTS):
        receipt = data["patch_matrix_real_first" if name == "baseline" else f"patch_scale_{name}_profile"]
        check = data[
            "patch_matrix_real_first_verification" if name == "baseline" else f"patch_scale_{name}_verification"
        ]
        factor = factors[name]
        rows.append(
            {
                "variant": name,
                "image_e8m0_code": factor["image_e8m0_code"],
                "weight_e8m0_code": factor["weight_e8m0_code"],
                "model_cycles": receipt["samples"][0]["device_cycles"],
                "rms_vs_source_f32": check["error_vs_source_f32"]["rms"],
                "rms_vs_format_only_f32": check["error_vs_format_only_f32"]["rms"],
                "format_only_rms_vs_source_f32": check["format_only_vs_source_f32"]["rms"],
                "max_abs_vs_source_f32": check["error_vs_source_f32"]["max_abs"],
                "program_sha256": receipt["program_sha256"],
                "operand_manifest_sha256": receipt["real_operand_manifest_sha256"],
                "scope": "one real camera; first (128,192,588) matrix panel only; not representative calibration",
            }
        )
    return rows


def patch_scale_figure(rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    x = range(len(rows))
    width = 0.36
    ax.bar(
        [i - width / 2 for i in x],
        [row["rms_vs_source_f32"] for row in rows],
        width,
        color="#3569a8",
        label="Compiled MXU0 matrix body vs source FP32",
    )
    ax.bar(
        [i + width / 2 for i in x],
        [row["format_only_rms_vs_source_f32"] for row in rows],
        width,
        color="#e38c3b",
        label="Ideal FP8 matrix dot vs source FP32",
    )
    ax.set_xticks(list(x), [row["variant"].replace("-", "\n") for row in rows])
    ax.set_ylabel("RMS output error")
    ax.set_title("π₀.₅ patch first panel: one-step E8M0 scale sensitivity")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper right")
    fig.text(
        0.5,
        0.005,
        "One public camera and checkpoint patch weight; same compiled program and model cycles in every bar. "
        "Excludes patch extraction, bias launch, and vision encoder; not calibration guidance.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    save(fig, out / "16_patch_real_scale_sensitivity")


def patch_measured_rows(data: dict) -> list[dict]:
    cases = (("source", "patch_matrix_synthetic", 0), *PATCH_MEASURED_VARIANTS)
    rows = []
    for label, key, case_index in cases:
        profile = data[key]
        sample = profile["samples"][0]
        rows.append(
            {
                "factor": label,
                "shape_m": profile["source_shape"][0],
                "shape_n": profile["source_shape"][1],
                "shape_k": profile["source_shape"][2],
                "launches": len(sample["launches"]),
                "model_cycles": sample["device_cycles"],
                "dma_load_bytes": sample["dma_load_bytes"],
                "dma_store_bytes": sample["dma_store_bytes"],
                "mxu0_useful_peak_fraction": sample["mxu0_peak_fraction"],
                "dram_resource_bound_fraction": sample["resource_charges"]["DRAM"] / sample["device_cycles"],
                "program_sha256": profile["program_sha256"],
                "compiler_case": f"case-{case_index:03d}",
                "scope": "synthetic E4M3 flattened matrix body; no patch extraction, bias, or full convolution",
            }
        )
    return rows


def patch_measured_figure(rows: list[dict], out: Path) -> None:
    labels = ["source\n256×1152×588", "M=289", "N=1280", "K=784"]
    colors = ["#e38c3b", "#698f62", "#698f62", "#698f62"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
    axes[0].bar(labels, [row["model_cycles"] / 1e6 for row in rows], color=colors)
    axes[0].set_ylabel("npu_model cycles (millions)")
    axes[0].set_title("Complete matrix body · latency")
    axes[0].grid(axis="y", alpha=0.2)
    x = range(len(rows))
    width = 0.35
    axes[1].bar(
        [i - width / 2 for i in x],
        [100 * row["mxu0_useful_peak_fraction"] for row in rows],
        width,
        color="#3569a8",
        label="Useful FLOPs / MXU0 peak",
    )
    axes[1].bar(
        [i + width / 2 for i in x],
        [100 * row["dram_resource_bound_fraction"] for row in rows],
        width,
        color="#c06c84",
        label="DRAM lower bound / cycles",
    )
    axes[1].set_xticks(list(x), labels)
    axes[1].set_ylabel("Percent")
    axes[1].set_title("Model-derived resource ratios")
    axes[1].legend(loc="center left", bbox_to_anchor=(0.05, 0.63))
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle("π₀.₅ patch matrix body: measured one-axis shape factors")
    fig.text(
        0.5,
        0.005,
        "Pinned npu_model with RTL numerics and calibrated DMA; admitted synthetic E4M3 operands. "
        "Includes all body launches, excludes patch extraction, quantization, bias, and full convolution.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    save(fig, out / "17_measured_patch_matrix_shape_factors")


def patch_real_panel_rows(data: dict) -> list[dict]:
    return [
        {
            "m_panel": row["m_panel"],
            "n_panel": row["n_panel"],
            "model_cycles": row["device_cycles"],
            "dma_load_bytes": row["dma_load_bytes"],
            "dma_store_bytes": row["dma_store_bytes"],
            "rms_vs_source_f32": row["error_vs_source_f32"]["rms"],
            "max_abs_vs_source_f32": row["error_vs_source_f32"]["max_abs"],
            "rms_vs_format_only_f32": row["error_vs_format_only_f32"]["rms"],
            "scope": "one real camera; compiled flattened matrix panel, offline rescale+bias; no full convolution",
        }
        for row in data["patch_matrix_real_full_verification"]["panel_rows"]
    ]


def patch_real_panel_figure(rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    x = range(len(rows))
    width = 0.36
    ax.bar(
        [i - width / 2 for i in x],
        [row["rms_vs_source_f32"] for row in rows],
        width,
        color="#3569a8",
        label="Versus source FP32 convolution",
    )
    ax.bar(
        [i + width / 2 for i in x],
        [row["rms_vs_format_only_f32"] for row in rows],
        width,
        color="#e38c3b",
        label="Versus ideal FP8 matrix dot",
    )
    ax.set_xticks(list(x), [f"{row['m_panel']},{row['n_panel']}" for row in rows])
    ax.set_xlabel("(M panel, N panel)")
    ax.set_ylabel("RMS output error after offline scale and bias")
    ax.set_title("π₀.₅ real patch matrix: error across every compiled panel")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper right")
    fig.text(
        0.5,
        0.005,
        "One public camera and checkpoint patch weight; 12 panels cover (256,1152,588). "
        "Device body only; excludes quantization, patch extraction, and bias timing.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    save(fig, out / "18_real_patch_panel_error")


def patch_mxu_rows(data: dict) -> list[dict]:
    probe = data["patch_mxu_comparison"]
    check = data["patch_mxu_comparison_verification"]
    rows = []
    for unit, profile in (("MXU0", probe["mxu0_same_tile_model"]), ("MXU1", probe)):
        sample = profile["samples"][0]
        key = unit.lower()
        rows.append(
            {
                "unit": unit,
                "program_route": "native semantic diagnostic" if unit == "MXU0" else "hand-scheduled diagnostic",
                "model_cycles": sample["device_cycles"],
                "activation_load_bytes": sample["dma_bytes_by_operand"]["activation_load"],
                "weight_load_bytes": sample["dma_bytes_by_operand"]["weight_load"],
                "output_store_bytes": sample["dma_bytes_by_operand"]["store"],
                "dram_resource_bound_fraction": sample["resource_charges"]["DRAM"] / sample["device_cycles"],
                "useful_peak_fraction": sample[f"useful_{key}_peak_fraction"],
                "rms_vs_source_f32": check[f"{key}_error_vs_source_f32"]["rms"],
                "rms_vs_ideal_fp8": check[f"{key}_error_vs_format_only_f32"]["rms"],
                "max_abs_vs_source_f32": check[f"{key}_error_vs_source_f32"]["max_abs"],
                "program_sha256": probe["mxu0_same_tile_program_sha256"] if unit == "MXU0" else probe["program_sha256"],
                "operand_manifest_sha256": probe["operand_manifest_sha256"],
                "scope": (
                    "same 32x32 real output tile, identical physical E4M3 bytes and DMA; no RTL run or full convolution"
                ),
            }
        )
    return rows


def patch_mxu_figure(rows: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4))
    x = range(2)
    width = 0.35
    axes[0].bar(
        [i - width / 2 for i in x],
        [row["rms_vs_source_f32"] for row in rows],
        width,
        color="#3569a8",
        label="Versus source FP32",
    )
    axes[0].bar(
        [i + width / 2 for i in x],
        [row["rms_vs_ideal_fp8"] for row in rows],
        width,
        color="#e38c3b",
        label="Versus ideal FP8 dot",
    )
    axes[0].set_xticks(list(x), [row["unit"] for row in rows])
    axes[0].set_ylabel("RMS output error after offline scale and bias")
    axes[0].set_title("Numeric error · same real bytes")
    axes[0].legend(loc="upper right")
    axes[1].bar([row["unit"] for row in rows], [row["model_cycles"] for row in rows], color=["#3569a8", "#698f62"])
    axes[1].set_ylabel("npu_model device cycles")
    axes[1].set_title("One complete 32×32 output tile")
    for position, row in enumerate(rows):
        axes[1].text(position, row["model_cycles"] + 250, f"{row['model_cycles']:,}", ha="center", fontsize=9)
    axes[1].set_ylim(0, max(row["model_cycles"] for row in rows) * 1.12)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("π₀.₅ patch K=588: MXU0 vs MXU1 on one output tile")
    fig.text(
        0.5,
        0.005,
        "Identical head-padded E4M3 bytes and DMA. MXU0: native diagnostic; MXU1: hand-scheduled 19-step K chain. "
        "Pinned model with RTL numerics and calibrated DMA; no RTL or full convolution.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    save(fig, out / "19_real_patch_mxu_accumulation_comparison")


def patch_mxu_full_rows(data: dict) -> list[dict]:
    mxu0 = data["patch_matrix_real_full"]
    mxu0_check = data["patch_matrix_real_full_verification"]
    mxu1_check = data["patch_mxu1_real_matrix_verification"]
    mxu0_sample = mxu0["samples"][0]
    mxu1_dma = mxu1_check["aggregate_dma_bytes_by_operand"]
    return [
        {
            "unit": "MXU0",
            "route": "native semantic matrix-body diagnostic",
            "device_launches": 12,
            "core_lifetime": "persistent across launches",
            "model_cycles": mxu0_sample["device_cycles"],
            "activation_load_bytes": mxu0_sample["dma_bytes_by_operand"]["activation_load"],
            "weight_load_bytes": mxu0_sample["dma_bytes_by_operand"]["weight_load"],
            "output_store_bytes": mxu0_sample["dma_bytes_by_operand"]["output_store"],
            "rms_vs_source_f32": mxu0_check["error_vs_source_f32"]["rms"],
            "rms_vs_ideal_fp8": mxu0_check["error_vs_format_only_f32"]["rms"],
            "max_abs_vs_source_f32": mxu0_check["error_vs_source_f32"]["max_abs"],
            "output_cells": 256 * 1152,
            "timing_scope": "device-body only; distinct launch schedules prevent isolated unit-speed attribution",
        },
        {
            "unit": "MXU1",
            "route": "hand-scheduled repeated output-tile diagnostic",
            "device_launches": 288,
            "core_lifetime": "fresh per output tile",
            "model_cycles": mxu1_check["aggregate_model_cycles"],
            "activation_load_bytes": mxu1_dma["activation_load"],
            "weight_load_bytes": mxu1_dma["weight_load"],
            "output_store_bytes": mxu1_dma["store"],
            "rms_vs_source_f32": mxu1_check["error_vs_source_f32"]["rms"],
            "rms_vs_ideal_fp8": mxu1_check["error_vs_format_only_f32"]["rms"],
            "max_abs_vs_source_f32": mxu1_check["error_vs_source_f32"]["max_abs"],
            "output_cells": 256 * 1152,
            "timing_scope": "device-body only; distinct launch schedules prevent isolated unit-speed attribution",
        },
    ]


def patch_camera_rows(data: dict) -> list[dict]:
    rows = []
    for camera, format_key, body_key, verify_key, operand_key in (
        (
            "cam_high",
            "patch_matrix_real_prepare",
            "patch_mxu1_real_matrix",
            "patch_mxu1_real_matrix_verification",
            "patch_mxu1_real_operand_manifest",
        ),
        (
            "cam_left_wrist",
            "patch_left_format",
            "patch_left_mxu1",
            "patch_left_mxu1_verification",
            "patch_left_operand_manifest",
        ),
        (
            "cam_right_wrist",
            "patch_right_format",
            "patch_right_mxu1",
            "patch_right_mxu1_verification",
            "patch_right_operand_manifest",
        ),
    ):
        fmt, body, check, operands = (data[key] for key in (format_key, body_key, verify_key, operand_key))
        dma = check["aggregate_dma_bytes_by_operand"]
        rows.append(
            {
                "camera": camera,
                "image_sha256": fmt["camera_sha256"],
                "image_e8m0_code": operands["image_e8m0_code"],
                "weight_e8m0_code": operands["weight_e8m0_code"],
                "ideal_fp8_rms_vs_source_f32": fmt["format_only_output_error"]["rms"],
                "mxu1_rms_vs_source_f32": check["error_vs_source_f32"]["rms"],
                "mxu1_rms_vs_ideal_fp8": check["error_vs_format_only_f32"]["rms"],
                "mxu1_max_abs_vs_source_f32": check["error_vs_source_f32"]["max_abs"],
                "model_cycles": check["aggregate_model_cycles"],
                "activation_load_bytes": dma["activation_load"],
                "weight_load_bytes": dma["weight_load"],
                "output_store_bytes": dma["store"],
                "output_bf16_cells": check["output_bf16_cells_checked"],
                "program_sha256": body["tile_program_sha256"],
                "operand_manifest_sha256": body["operand_manifest_sha256"],
                "scope": (
                    "one public observation; complete device matrix body only; "
                    "no patch extraction, quantization, bias or RTL timing"
                ),
            }
        )
    return rows


def patch_camera_figure(rows: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), gridspec_kw={"width_ratios": [1.7, 1]})
    x = range(len(rows))
    width = 0.38
    axes[0].bar(
        [i - width / 2 for i in x],
        [r["ideal_fp8_rms_vs_source_f32"] for r in rows],
        width,
        color="#e38c3b",
        label="Ideal FP8 dot",
    )
    axes[0].bar(
        [i + width / 2 for i in x],
        [r["mxu1_rms_vs_source_f32"] for r in rows],
        width,
        color="#698f62",
        label="Measured MXU1 body",
    )
    axes[0].set_xticks(list(x), [r["camera"].replace("cam_", "") for r in rows])
    axes[0].set_ylabel("RMS output error versus source FP32")
    axes[0].legend()
    axes[0].set_title("Same checkpoint weights, three camera operands")
    axes[1].bar([r["camera"].replace("cam_", "") for r in rows], [r["model_cycles"] for r in rows], color="#3569a8")
    axes[1].set_ylabel("npu_model device cycles")
    axes[1].set_title("Same 288-tile program and DMA")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("π₀.₅ patch matrix body · real public camera inputs")
    fig.text(
        0.5,
        0.005,
        "One dataset row, not representative calibration. RTL numerics and pinned VCS DMA curve; "
        "device matrix body only, no full convolution or RTL run.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save(fig, out / "21_real_patch_camera_operand_variation")


def patch_mxu_full_figure(data: dict, out: Path) -> None:
    mxu0 = data["patch_matrix_real_full_verification"]["panel_rows"]
    mxu1 = data["patch_mxu1_real_matrix_verification"]["panel_rows"]
    rows = patch_mxu_full_rows(data)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.5), gridspec_kw={"width_ratios": [2.1, 1]})
    x = range(12)
    labels = []
    old = []
    new = []
    for baseline, candidate in zip(mxu0, mxu1, strict=True):
        if (baseline["m_panel"], baseline["n_panel"]) != (candidate["m_panel"], candidate["n_panel"]):
            raise ValueError("MXU0/MXU1 real patch panels differ in order")
        labels.append(f"{baseline['m_panel']},{baseline['n_panel']}")
        old.append(baseline["error_vs_source_f32"]["rms"])
        new.append(candidate["rms_vs_source_f32"])
    width = 0.38
    axes[0].bar([i - width / 2 for i in x], old, width, color="#3569a8", label="MXU0")
    axes[0].bar([i + width / 2 for i in x], new, width, color="#698f62", label="MXU1")
    axes[0].set_xticks(list(x), labels)
    axes[0].set_xlabel("(M panel, N panel)")
    axes[0].set_ylabel("RMS error versus source FP32")
    axes[0].set_title("Every real patch matrix panel")
    axes[0].legend(loc="upper right")
    axes[1].bar(
        [0, 1],
        [row["rms_vs_source_f32"] for row in rows],
        width=0.38,
        color=["#3569a8", "#698f62"],
    )
    axes[1].set_xticks([0, 1], [row["unit"] for row in rows])
    axes[1].set_ylabel("Full output RMS error versus source FP32")
    axes[1].set_title("All 294,912 BF16 output cells")
    for index, row in enumerate(rows):
        axes[1].text(index, row["rms_vs_source_f32"] + 0.001, f"{row['rms_vs_source_f32']:.5f}", ha="center")
    axes[1].set_ylim(0, max(row["rms_vs_source_f32"] for row in rows) * 1.17)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("π₀.₅ real patch matrix body: numerical error by accumulation unit")
    fig.text(
        0.5,
        0.005,
        "Same camera, weights, E4M3 bytes, scales and DMA. MXU0 uses 12 native panels; "
        "MXU1 uses 288 hand-scheduled tiles. Device bodies only; no RTL or complete convolution.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    save(fig, out / "20_real_patch_mxu_full_matrix_error")


def readiness_figure(data: dict, out: Path) -> None:
    cases = data["matrix"]["compiler_cases"]
    rows = [
        (
            "GEMM geometries",
            f"{cases['gemm_source_derived']}/{cases['gemm_source_derived']}",
            "Diagnostic body compilation",
        ),
        (
            "Q·Kᵀ matrix geometries",
            f"{cases['attention_matrix_observed']}/{cases['attention_matrix_observed']}",
            "Diagnostic score body only",
        ),
        ("π₀.₅ patch convolution", "0/1", cases["patch_convolution"]),
    ]
    for name, key in (
        ("Gemma prefill application", "gemma_prefill_application"),
        ("Gemma decode application", "gemma_decode_application"),
        ("π₀.₅ application", "pi_application"),
        ("Gemma one-layer model", "gemma_one_layer_application"),
        ("π₀.₅ expert layer", "pi_one_layer_application"),
    ):
        rows.append((name, "0/1", data[key]["status"]))
    layers = data["ledger"]["layers"]
    measured = sum(row["full_layer_latency_cycles"] is not None for row in layers)
    rows.append(("Measured composed layers", f"{measured}/{len(layers)}", "Source-equivalent cycles + utilization"))
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=("Evidence stage", "Accepted / total", "Meaning or first status"),
        cellLoc="left",
        colLoc="left",
        colWidths=(0.39, 0.17, 0.44),
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.75)
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor("#ccd3db")
        cell.set_facecolor("#355c7d" if r == 0 else "#f1f4f7" if r % 2 else "white")
        if r == 0:
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
    fig.suptitle(
        "Atlas model readiness: different denominators and evidence tiers\nCompilation is not execution", y=0.98
    )
    fig.tight_layout()
    save(fig, out / "09_compiler_and_layer_readiness")


def operand_figure(operand_csv: Path, out: Path) -> int:
    bins = ("<1 KiB", "1–64 KiB", "64 KiB–1 MiB", "1–64 MiB", "≥64 MiB", "unknown")
    by_phase_and_size = Counter()
    by_phase_and_dtype = Counter()
    rows = 0
    with operand_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            rows += 1
            if row["phase"] not in PHASES:
                raise ValueError(f"unexpected operand phase: {row['phase']}")
            weight = int(row["workload_repetitions"])
            if row["logical_bytes_per_call"]:
                size = int(row["logical_bytes_per_call"])
                slot = 0 if size < 1024 else 1 if size < 65536 else 2 if size < 1048576 else 3 if size < 67108864 else 4
            else:
                slot = 5
            by_phase_and_size[(row["phase"], bins[slot])] += weight
            by_phase_and_dtype[(row["phase"], row["dtype"])] += weight
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    x = list(range(len(PHASES)))
    bottom = [0] * len(PHASES)
    colors = ("#33658a", "#86bbd8", "#758e4f", "#f6ae2d", "#f26419", "#888888")
    for size_bin, color in zip(bins, colors):
        vals = [by_phase_and_size[(p, size_bin)] for p in PHASES]
        axes[0].bar(x, vals, bottom=bottom, label=size_bin, color=color)
        bottom = [a + b for a, b in zip(bottom, vals)]
    axes[0].set_ylabel("Input/output edges × workload repetitions")
    axes[0].set_title("Source operand size per call")
    axes[0].legend(frameon=False, fontsize=8)
    bottom = [0] * len(PHASES)
    dtypes = sorted({dtype for _, dtype in by_phase_and_dtype})
    for dtype, color in zip(dtypes, ("#355c7d", "#c06c84", "#f67280", "#6c5b7b", "#698f62", "#e38c3b")):
        vals = [by_phase_and_dtype[(p, dtype)] for p in PHASES]
        axes[1].bar(x, vals, bottom=bottom, label=dtype, color=color)
        bottom = [a + b for a, b in zip(bottom, vals)]
    axes[1].set_ylabel("Input/output edges × workload repetitions")
    axes[1].set_title("Source operand dtype")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks(x, PHASE_LABELS, rotation=22, ha="right")
    fig.suptitle(
        "Observed FX operand edges; views and reused weights count repeatedly\n"
        "Source logical extents are not measured device DMA traffic"
    )
    fig.tight_layout()
    save(fig, out / "08_operand_size_and_dtype")
    return rows


def write_csvs(
    data: dict,
    out: Path,
    evidence_root: Path,
    sweep_rows: list[dict],
    attention_rows: list[dict],
    coverage_rows: list[dict],
) -> None:
    with (out / "shape_demand.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "phase",
                "family",
                "role",
                "calls",
                "geometry_json",
                "source_dtype",
                "known_flops",
                "source_logical_bytes",
                "kernel_library_coverage",
            )
        )
        for r in data["demand"]["rows"]:
            writer.writerow(
                (
                    r["phase"],
                    r["family"],
                    r["role"],
                    r["calls"],
                    json.dumps(r["geometry"], sort_keys=True),
                    r["source_dtype"],
                    r["flops"],
                    r["source_logical_bytes"],
                    r["kernel_library_coverage"],
                )
            )
    with (out / "layers.csv").open("w", newline="") as f:
        fields = list(data["ledger"]["layers"][0])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data["ledger"]["layers"])
    operation_fields = (
        "model",
        "phase",
        "fx_call_index",
        "layer",
        "module_path",
        "module_role",
        "target",
        "family",
        "workload_repetitions",
        "geometry_json",
        "inputs_json",
        "outputs_json",
        "source_flops_per_call",
        "known_workload_flops",
        "source_logical_bytes_per_call",
        "source_workload_logical_bytes",
        "diagnostic_body_status",
        "full_operator_npu_model_cycles",
        "missing_measurement_reason",
    )
    with (out / "operations.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=operation_fields)
        writer.writeheader()
        for op in data["ledger"]["operations"]:
            repeats = op["workload_repetitions"]
            flops = op["source_flops_per_call"]
            logical_bytes = op["source_logical_tensor_bytes_per_call"]
            writer.writerow(
                {
                    "model": op["model"],
                    "phase": op["phase"],
                    "fx_call_index": op["fx_call_index"],
                    "layer": op["layer"],
                    "module_path": op["module_path"],
                    "module_role": op["module_role"],
                    "target": op["target"],
                    "family": op["family"],
                    "workload_repetitions": repeats,
                    "geometry_json": json.dumps(op["geometry"], sort_keys=True),
                    "inputs_json": json.dumps(op["inputs"], sort_keys=True),
                    "outputs_json": json.dumps(op["outputs"], sort_keys=True),
                    "source_flops_per_call": flops,
                    "known_workload_flops": None if flops is None else flops * repeats,
                    "source_logical_bytes_per_call": logical_bytes,
                    "source_workload_logical_bytes": None if logical_bytes is None else logical_bytes * repeats,
                    "diagnostic_body_status": op["compiler_body_evidence"]["status"],
                    "full_operator_npu_model_cycles": op["full_operator_npu_model_cycles"],
                    "missing_measurement_reason": op["missing_measurement_reason"],
                }
            )
    shutil.copyfile(evidence_root / "latency-utilization-ledger-v4/operands.csv", out / "operands.csv")
    with (out / "measured_shape_sweep.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0]))
        writer.writeheader()
        writer.writerows(sweep_rows)
    score_rows = score_probe_rows(data)
    with (out / "attention_score_probes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(score_rows[0]))
        writer.writeheader()
        writer.writerows(score_rows)
    with (out / "measured_attention_score_sweep.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(attention_rows[0]))
        writer.writeheader()
        writer.writerows(attention_rows)
    with (out / "coverage_matrix.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(coverage_rows[0]))
        writer.writeheader()
        writer.writerows(coverage_rows)
    flop_rows = diagnostic_flop_rows(data)
    with (out / "diagnostic_flop_coverage.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flop_rows[0]))
        writer.writeheader()
        writer.writerows(flop_rows)
    patch_rows = patch_matrix_rows(data)
    with (out / "patch_matrix_factor_sweep.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(patch_rows[0]))
        writer.writeheader()
        writer.writerows(patch_rows)
    with (out / "patch_mac_prefix.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data["patch_mac_prefix"]["rows"][0]))
        writer.writeheader()
        writer.writerows(data["patch_mac_prefix"]["rows"])
    scale_rows = patch_scale_rows(data)
    with (out / "patch_real_scale_sweep.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scale_rows[0]))
        writer.writeheader()
        writer.writerows(scale_rows)
    measured_patch = patch_measured_rows(data)
    with (out / "measured_patch_matrix_shape_factors.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(measured_patch[0]))
        writer.writeheader()
        writer.writerows(measured_patch)
    real_panels = patch_real_panel_rows(data)
    with (out / "real_patch_matrix_panels.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(real_panels[0]))
        writer.writeheader()
        writer.writerows(real_panels)
    mxu_rows = patch_mxu_rows(data)
    with (out / "patch_mxu_same_tile.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(mxu_rows[0]))
        writer.writeheader()
        writer.writerows(mxu_rows)
    mxu_full_rows = patch_mxu_full_rows(data)
    with (out / "patch_mxu_full_matrix.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(mxu_full_rows[0]))
        writer.writeheader()
        writer.writerows(mxu_full_rows)
    camera_rows = patch_camera_rows(data)
    with (out / "patch_camera_operand_variation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(camera_rows[0]))
        writer.writeheader()
        writer.writerows(camera_rows)


def write_index(out: Path) -> None:
    captions = (
        ("01_workload_composition", "Source-derived workload composition"),
        ("02_gemm_shape_distribution", "GEMM M/N shape distribution"),
        ("03_attention_and_convolution_shapes", "Attention and patch-convolution shapes"),
        ("04_gemm_ablation", "Diagnostic GEMM launch boundaries"),
        ("05_attention_ablation", "Diagnostic attention-score launch boundaries"),
        ("06_operand_scale_sensitivity", "Format-only operand-scale sensitivity"),
        ("07_measured_projection_profiles", "Synthetic complete-shape npu_model projections"),
        ("08_operand_size_and_dtype", "Source operand-edge distribution"),
        ("09_compiler_and_layer_readiness", "Compiler and layer readiness"),
        ("10_gemm_axis_distribution", "GEMM M/N/K distribution"),
        ("11_attention_axis_distribution", "Attention query/key/head distribution"),
        ("12_measured_gemm_shape_sweep", "Measured synthetic GEMM M/N/K sensitivity"),
        ("13_measured_attention_score_shape_sweep", "Measured synthetic attention-score M/N/K sensitivity"),
        ("14_patch_conv_matrix_factor_ablation", "Compiled patch-convolution matrix-body factor sensitivity"),
        ("15_patch_mac_precision_vs_k", "Real π₀.₅ operand accumulation error versus reduction length"),
        ("16_patch_real_scale_sensitivity", "Real π₀.₅ first-panel E8M0 scale sensitivity"),
        ("17_measured_patch_matrix_shape_factors", "Measured π₀.₅ matrix-body shape sensitivity"),
        ("18_real_patch_panel_error", "Real π₀.₅ matrix-body error across all panels"),
        ("19_real_patch_mxu_accumulation_comparison", "Real π₀.₅ one-tile MXU0/MXU1 comparison"),
        ("20_real_patch_mxu_full_matrix_error", "Real π₀.₅ full matrix-body MXU0/MXU1 numerical error"),
        ("21_real_patch_camera_operand_variation", "Real π₀.₅ camera operand variation on the MXU1 matrix body"),
        ("22_pi05_expert_checkpoint_scale_sensitivity", "Real-weight π₀.₅ expert projection format sensitivity"),
        ("23_pi05_expert_q_real_device", "Real-weight π₀.₅ expert Q projection: model cycles and numerical error"),
        ("24_pi05_expert_q_mxu1_tile_error", "Real-weight π₀.₅ expert Q: MXU0/MXU1 source error by output tile"),
        (
            "25_pi05_expert_real_projections",
            "Real-weight π₀.₅ expert: all seven projection cycles, utilization, and error",
        ),
        ("26_pi05_expert_real_softmax", "Source-derived π₀.₅ expert softmax: row sums and source error"),
        (
            "27_pi05_expert_softmax_denominator",
            "π₀.₅ softmax denominator: exact replay and uncompiled reduction estimates",
        ),
        ("28_pi05_balanced_softmax_device", "π₀.₅ softmax: measured left-to-right and balanced Atlas programs"),
        ("29_pi05_real_attention_score_heads", "π₀.₅ real Q·Kᵀ score GEMM: eight GQA heads"),
        ("30_pi05_staged_attention_score_softmax", "π₀.₅ staged score GEMM, scale, and softmax"),
        ("31_pi05_staged_attention_value_product", "π₀.₅ staged softmax output through eight P·V GEMMs"),
        ("32_pi05_application_projection_quantization_gap", "π₀.₅ generated application projection scale gap"),
        ("33_pi05_staged_attention_output_projection", "π₀.₅ measured P·V through selected O projection"),
        (
            "34_pi05_measured_qkv_source_attention_propagation",
            "π₀.₅ measured Q/K/V and MXU1 Q output error through source attention math",
        ),
        (
            "35_pi05_global_projection_scale_candidates",
            "π₀.₅ global projection scale candidates and isolated-code admission",
        ),
        (
            "36_pi05_compiled_global_scale_model_error",
            "π₀.₅ compiled +3/+11 Q/down format error versus MXU0 model error",
        ),
    )
    lines = [
        "# Atlas model bringup meeting package",
        "",
        "Gemma 2 2B and π₀.₅; see `manifest.json` for exact source and artifact SHA-256 hashes.",
        "Figures distinguish source plans, diagnostic compilation, format-only probes, and measured model cycles.",
        "No full-layer or full-model performance is claimed.",
        "",
        "## Figures",
        "",
    ]
    lines.extend(f"- [{title}]({stem}.svg) ([PNG]({stem}.png))" for stem, title in captions)
    lines.extend(
        (
            "",
            "## Tables",
            "",
            "- [Shape demand](shape_demand.csv) — weighted source-family rows and geometries.",
            "- [Coverage matrix](coverage_matrix.csv) — every demanded family/phase and its evidence tier.",
            "- [Diagnostic FLOP coverage](diagnostic_flop_coverage.csv) — weighted known source arithmetic "
            "behind compiled body shapes; no full operators or layers executed.",
            "- [Layers](layers.csv) — all layer/phase rows and missing performance fields.",
            "- [Operations](operations.csv) — every observed FX call and weighted known work.",
            "- [Operands](operands.csv) — every observed FX input/output edge.",
            "- [Measured shape sweep](measured_shape_sweep.csv) — synthetic π₀.₅ expert gate M/N/K variants.",
            "- [Attention score probes](attention_score_probes.csv) — Q·Kᵀ bodies only, not full attention.",
            "- [Measured attention-score sweep](measured_attention_score_sweep.csv) — Q·Kᵀ body M/N/K variants.",
            "- [Patch matrix factors](patch_matrix_factor_sweep.csv) — compiled im2col matrix body only.",
            "- [Patch MAC K-prefix arithmetic](patch_mac_prefix.csv) — 65 real lanes; MXU1 is arithmetic only.",
            "- [Real patch scale sweep](patch_real_scale_sweep.csv) — one camera, first panel, one-step E8M0 changes.",
            "- [π₀.₅ checkpoint expert scale sweep](pi05_expert_checkpoint_scale_sweep.csv) — "
            "seven source projections, real weights, seeded synthetic activations, format only.",
            "- [π₀.₅ expert Q measured projection](pi05_expert_q_real_projection.csv) — "
            "checkpoint weight, seeded source activation, model cycles and numerical error.",
            "- [π₀.₅ expert Q tile comparison](pi05_expert_q_mxu1_tiles.csv) — "
            "all 128 output tiles, identical physical operands; distinct launch schedules.",
            "- [π₀.₅ seven real-weight projections](pi05_expert_real_projections.csv) — "
            "Q/K/V/O and gate/up/down device-model bodies from one source expert layer; no complete layer.",
            "- [π₀.₅ real expert softmax rows](pi05_expert_real_softmax_rows.csv) — "
            "400 source-derived rows, generated host C input packing and device-model output; no complete layer.",
            "- [π₀.₅ softmax denominator analysis](evidence/pi05-expert-real-softmax-denominator-analysis-v1.json) — "
            "bit-exact arithmetic replay; balanced and FP32 reductions are uncompiled estimates.",
            "- [π₀.₅ compiled softmax policy comparison](pi05_expert_balanced_softmax_rows.csv) — "
            "two measured device programs on the same captured scores; no complete layer.",
            "- [π₀.₅ eight real score GEMMs](pi05_real_attention_score_heads.csv) — "
            "source-derived Q/K operands, generated C E4M3 conversion, repeated npu_model timing, and numerical error; "
            "each GEMM is measured separately.",
            "- [π₀.₅ staged score-to-softmax path](pi05_staged_attention_score_softmax.csv) — "
            "measured score outputs passed through separately measured scale and balanced softmax programs; "
            "no host-ISA or complete attention timing.",
            "- [π₀.₅ staged value product](pi05_staged_attention_value_product.csv) — "
            "measured softmax probabilities passed to eight separately measured P·V GEMMs; "
            "selected E8M0=127 versus an uncompiled format-only probability scale sweep.",
            "- [π₀.₅ application projection scales](pi05_application_projection_quantization.csv) — "
            "seven generated C scale-zero boundaries checked against source and isolated scaled probes; "
            "format-only gap, no composed layer run.",
            "- [π₀.₅ staged O projection](pi05_staged_attention_output_projection.csv) — "
            "measured P·V outputs passed to the selected application O projection, repeated on npu_model; "
            "no composed attention or layer timing.",
            "- [π₀.₅ measured Q/K/V propagation](pi05_measured_qkv_source_attention_propagation.csv) — "
            "measured MXU0 Q/K/V or MXU1 Q outputs substituted into source F32 rotary, softmax, P·V, and O math; "
            "downstream programs not rerun on these values.",
            "- [π₀.₅ global projection scale candidates](pi05_global_projection_scale_candidates.csv) and "
            "[isolated-code admission](pi05_isolated_projection_code_domain.csv) — six uncompiled format-only "
            "scale pairs and counts of isolated FP8 codes rejected by the selected application boundary.",
            "- [π₀.₅ compiled +3/+11 Q/down model error](pi05_compiled_global_scale_model_error.csv) — "
            "two captured MXU0 GEMM bodies plus one hand-scheduled same-byte MXU1 Q body, "
            "exact generated C conversion, repeated calibrated `npu_model` output, "
            "and independent verification; no complete layer.",
            "- [Measured patch matrix factors](measured_patch_matrix_shape_factors.csv) — synthetic matrix body only.",
            "- [Real patch matrix panels](real_patch_matrix_panels.csv) — all 12 device-body panels, one camera.",
            "- [Same-tile MXU0/MXU1 comparison](patch_mxu_same_tile.csv) — "
            "one real 32×32 output tile, identical E4M3 input bytes and DMA.",
            "- [Full patch matrix-body MXU0/MXU1 comparison](patch_mxu_full_matrix.csv) — "
            "same real operands and DMA, distinct launch schedules; no full convolution timing.",
            "- [Camera operand variation](patch_camera_operand_variation.csv) — three real public images "
            "from one observation, identical patch weights and MXU1 program; device body only.",
            "- [Profile verification](evidence/meeting-profile-verification-v1.json) — "
            "receipt, program, and fixture checks.",
            "- [Host ISA diagnostic](evidence/host-isa-diagnostic-v1.json) — QEMU host to npu_model, "
            "one first GEMM panel per model.",
            "- [Gemma one-layer counterfactual](evidence/gemma-one-layer-counterfactual-emit-v1.json) — "
            "70 emitted device regions with hypothetical host tanhf and symbolic memory; no model run.",
            "- [π₀.₅ one-layer finite mask](evidence/pi05-one-expert-layer-finite-mask-emit-v1.json) — "
            "48 emitted device regions; bounded mask admission, no model run.",
            "- [Attention sweep verification](evidence/attention-sweep-verification-v1.json) — "
            "compiled programs, model receipts, and staged fixture checks.",
            "- [π₀.₅ source mask probe](evidence/pi05-mask-sentinel-probe-v1.json) — "
            "finite sentinel and fully excluded row behavior.",
            "- [π₀.₅ denoise mask construction](evidence/pi05-denoise-mask-domain-v1.json) — "
            "all 50 suffix columns remain allowed for model-generated masks.",
            "- [π₀.₅ checkpoint expert-layer source run](evidence/pi05-expert-checkpoint-source-v1.json) — "
            "real public weights and seeded synthetic inputs; no Atlas layer execution.",
            "- [π₀.₅ compiled application input ABI](evidence/pi05-expert-application-c-v1.json) and "
            "[18-input fixture manifest](evidence/pi05-expert-application-input-fixture-v1.json) — "
            "96,792,288 staged bytes, no application run.",
            "- [π₀.₅ generated RV64 object](evidence/pi05-expert-rv64-object-v1.json) — "
            "C codegen passes; math and libc symbols remain unbound, no host ELF run.",
            "- [π₀.₅ real-weight expert Q operands](evidence/pi05-expert-q-real-operands-v1.json) — "
            "source-derived activation and checkpoint weight in E4M3; "
            "[full projection model profile](evidence/pi05-expert-q-real-profile-v1.json), "
            "[independent verification](evidence/pi05-expert-q-real-verification-v1.json), "
            "and [operand/output bytes](evidence/pi05-expert-q-real-operands-v1/activation-e4m3.bin). "
            "This is one projection, with no RTL or complete-layer run.",
            "- [π₀.₅ expert Q full MXU1 diagnostic](evidence/pi05-expert-q-mxu1-full-v1/matrix-body.json), "
            "[independent verification](evidence/pi05-expert-q-mxu1-full-verification-v1.json), "
            "and [full output bytes](evidence/pi05-expert-q-mxu1-full-v1/full-output-sample-00.bin) — "
            "128 fresh hand-scheduled tiles with native MXU0 physical inputs; no semantic MXU1 selection or RTL run.",
            "- [π₀.₅ seven-projection source fixture](evidence/pi05-expert-projection-source-v1.json) — "
            "checkpoint weights and source-derived seeded activations. "
            "The six added model profiles and independent verifications are embedded in `evidence/`.",
            "- [π₀.₅ generated softmax host preparation](evidence/pi05-expert-softmax-prepare-v3.json) — "
            "source scores accepted by compiled C with finite-mask guards; no device softmax or layer run.",
            "- [π₀.₅ real expert softmax device profile](evidence/pi05-expert-real-softmax-v6.json) and "
            "[independent C-packing/output check](evidence/pi05-expert-real-softmax-verification-v1.json) — "
            "400 source-derived rows on calibrated npu_model; no complete-layer or RTL run.",
            "- [π₀.₅ exact softmax arithmetic replay]"
            "(evidence/pi05-expert-real-softmax-denominator-analysis-v1.json) — "
            "all output cells match; the three alternative reductions are arithmetic estimates without device timing.",
            "- [π₀.₅ balanced softmax diagnostic application]"
            "(evidence/pi05-one-expert-layer-balanced-softmax-emit-v1.json), "
            "[device profile](evidence/pi05-expert-balanced-softmax-profile-v1.json), and "
            "[independent verifier](evidence/pi05-expert-balanced-softmax-verification-v1.json) — "
            "48 regions emitted, one softmax region measured twice; no complete-layer or RTL run.",
            "- [Patch-conv source matrix identity](evidence/pi05-patch-matrix-source-identity-v1.json) and "
            "[compiler ablation](evidence/pi05-patch-matrix-ablation-v2.json).",
            "- [Patch matrix model profile](evidence/pi05-patch-matrix-complete-v1.json), "
            "[real first-panel verification](evidence/pi05-patch-matrix-real-first-panel-verification-v5.json), "
            "and [K-prefix arithmetic](evidence/pi05-patch-rtl-mac-prefix-v2.json).",
            "- [Complete real patch matrix profile](evidence/pi05-patch-matrix-real-complete-v1.json) and "
            "[independent output verification](evidence/pi05-patch-matrix-real-complete-verification-v1.json).",
            "- [Real E8M0 scale preparation](evidence/pi05-patch-matrix-real-scale-prepare-v1.json) and "
            "[M variant](evidence/pi05-patch-matrix-m289-complete-v1.json), "
            "[N variant](evidence/pi05-patch-matrix-n1280-complete-v1.json), "
            "[K variant](evidence/pi05-patch-matrix-k784-complete-v1.json) receipts.",
            "- [Real patch RTL fixture audit](evidence/pi05-patch-real-rtl-fixture-audit-v1.json) — "
            "same program and model output bytes prepared; no RTL run.",
            "- [Same-tile MXU0/MXU1 probe](evidence/pi05-patch-mxu-comparison-v3/probe.json) and "
            "[independent output verification](evidence/pi05-patch-mxu-comparison-verification-v3.json). "
            "Exact replay programs and operands are in the probe directory; no RTL run.",
            "- [Full real MXU1 matrix-body receipt](evidence/pi05-patch-mxu1-real-matrix-v1/matrix-body.json), "
            "[independent verification](evidence/pi05-patch-mxu1-real-matrix-verification-v1.json), "
            "[physical input equivalence](evidence/pi05-patch-mxu1-native-input-equivalence-v1.json), "
            "and [pinned operand manifest](evidence/pi05-patch-mxu1-real-matrix-v1/operands/manifest.json). "
            "Both repeated full BF16 outputs and real E4M3 and reference bytes are embedded alongside them.",
            "- [Left-wrist](evidence/pi05-patch-left-mxu1-full-v1/matrix-body.json) and "
            "[right-wrist](evidence/pi05-patch-right-mxu1-full-v1/matrix-body.json) full MXU1 matrix-body receipts. "
            "Their independent verifications, operand manifests, and repeated output bytes are embedded.",
            "",
            "## First composed-layer refusals",
            "",
            "- [Gemma one-layer Linalg](blockers/gemma-one-layer.mlir) and "
            "[application report](blockers/gemma-one-layer-application.json).",
            "- [π₀.₅ expert-layer Linalg](blockers/pi05-expert-layer.mlir) and "
            "[application report](blockers/pi05-expert-layer-application.json).",
            "- The matching `*-source-request.json` files preserve the exact semantic request.",
            "",
            "## Regeneration",
            "",
            "The `evidence/` directory embeds every input report and operand CSV used by this generator.",
            "Pass that directory as `--evidence-root` to `build_meeting_package.py` with a fresh output path.",
            "The manifest records input SHA-256 hashes so a rebuilt package can verify its source bytes.",
            "",
            "Source logical bytes are not measured device DMA bytes. Most projection cycles use synthetic E4M3 "
            "inputs; expert Q uses a source-derived seeded activation and checkpoint weight.",
            "",
        )
    )
    (out / "INDEX.md").write_text("\n".join(lines))


def copy_blocker_evidence(evidence_root: Path, out: Path, checksums: dict) -> None:
    selected = {
        "gemma-one-layer.mlir": "gemma-one-layer-decode-frontend-v1.mlir",
        "gemma-one-layer-frontend.json": "gemma-one-layer-decode-frontend-v1.json",
        "gemma-one-layer-application.json": "gemma-one-layer-decode-app-v1.json",
        "gemma-one-layer-source-request.json": "gemma-one-layer-decode-app-attempt-v1/source-request.json",
        "pi05-expert-layer.mlir": "pi05-one-expert-layer-frontend-v1.mlir",
        "pi05-expert-layer-frontend.json": "pi05-one-expert-layer-frontend-v1.json",
        "pi05-expert-layer-application.json": "pi05-one-expert-layer-app-v1.json",
        "pi05-expert-layer-source-request.json": "pi05-one-expert-layer-app-attempt-v1/source-request.json",
    }
    destination = out / "blockers"
    destination.mkdir()
    for name, relative in selected.items():
        raw = (evidence_root / relative).read_bytes()
        (destination / name).write_bytes(raw)
        checksums["blocker:" + name] = {"path": relative, "sha256": hashlib.sha256(raw).hexdigest()}


def embed_evidence(evidence_root: Path, out: Path, checksums: dict) -> None:
    for relative in sorted({record["path"] for record in checksums.values()}):
        raw = (evidence_root / relative).read_bytes()
        expected = next(record["sha256"] for record in checksums.values() if record["path"] == relative)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"evidence changed while building the package: {relative}")
        destination = out / "evidence" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="Empty output directory; omit for a versioned presentation product")
    args = parser.parse_args()
    data, checksums = read_inputs(args.evidence_root)
    operand_csv = args.evidence_root / "latency-utilization-ledger-v4/operands.csv"
    expected_operand_edges = validate_ledger_tables(data, operand_csv)
    real_score_rows = real_attention_score_rows(data, args.evidence_root, checksums)
    staged_score_rows = staged_attention_rows(data, args.evidence_root, checksums)
    value_product_rows = real_value_product_rows(data, args.evidence_root, checksums)
    application_scale_rows = application_projection_scale_rows(data, args.evidence_root, checksums)
    global_scale_rows, isolated_domain_rows = global_projection_scale_rows(data, args.evidence_root, checksums)
    compiled_scale_rows = compiled_global_scale_rows(data, args.evidence_root, checksums)
    staged_o_row = staged_o_projection_row(data, args.evidence_root, checksums)
    measured_qkv_rows = measured_qkv_propagation_rows(data, args.evidence_root, checksums)
    product = None
    if args.out is None:
        from merlin.common.artifacts import new_product

        product = new_product(
            "presentation",
            version=1,
            target="atlas",
            sources=[
                {
                    "path": "examples/atlas/whole-model/build_meeting_package.py",
                    "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                }
            ],
            notes="Gemma 2 2B and pi0.5 meeting package; source plan and diagnostic evidence, not model performance",
        )
        out = product.path
    else:
        out = args.out.resolve()
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"output directory must be empty: {out}")
        out.mkdir(parents=True, exist_ok=True)
    style()
    workload_figure(data, out)
    shape_figure(data, out)
    axis_distribution_figure(data, out)
    ablation_figure(data["gemm_ablation"]["cases"], "GEMM M/N/K shape boundaries", "04_gemm_ablation", out)
    ablation_figure(
        data["attention_ablation"]["cases"], "Attention score matrix M/N/K boundaries", "05_attention_ablation", out
    )
    scale_figure(data, out)
    expert_checkpoint_scale_figure(data, out)
    expert_q_real_figure(data, out)
    expert_q_mxu1_figure(data, out)
    expert_rows = expert_projection_rows(data)
    expert_projections_figure(expert_rows, out)
    expert_softmax_figure(data["pi_expert_real_softmax_verification"], out)
    expert_softmax_denominator_figure(data["pi_expert_real_softmax_denominator"], out)
    expert_balanced_softmax_figure(
        data["pi_expert_real_softmax_profile"],
        data["pi_expert_balanced_profile"],
        data["pi_expert_real_softmax_verification"],
        data["pi_expert_balanced_verification"],
        out,
    )
    real_attention_score_figure(real_score_rows, out)
    staged_attention_figure(staged_score_rows, out)
    real_value_product_figure(value_product_rows, out)
    application_projection_scale_figure(application_scale_rows, out)
    global_projection_scale_figure(global_scale_rows, isolated_domain_rows, out)
    compiled_global_scale_figure(compiled_scale_rows, out)
    staged_o_projection_figure(staged_o_row, out)
    measured_qkv_propagation_figure(measured_qkv_rows, out)
    profile_figure(data, out)
    sweep_rows = measured_sweep_rows(data)
    measured_sweep_figure(sweep_rows, out)
    attention_rows = measured_attention_rows(data, args.evidence_root)
    measured_attention_figure(attention_rows, out)
    coverage_rows = coverage_matrix_rows(data)
    flop_rows = diagnostic_flop_rows(data)
    patch_matrix_figure(patch_matrix_rows(data), out)
    patch_mac_precision_figure(data, out)
    patch_scale_figure(patch_scale_rows(data), out)
    patch_measured_figure(patch_measured_rows(data), out)
    patch_real_panel_figure(patch_real_panel_rows(data), out)
    patch_mxu_figure(patch_mxu_rows(data), out)
    patch_mxu_full_figure(data, out)
    patch_camera_figure(patch_camera_rows(data), out)
    readiness_figure(data, out)
    operand_edges = operand_figure(operand_csv, out)
    if operand_edges != expected_operand_edges:
        raise ValueError("operand figure row count disagrees with ledger")
    write_csvs(data, out, args.evidence_root, sweep_rows, attention_rows, coverage_rows)
    q_sample = data["pi_expert_q_profile"]["samples"][0]
    q_check = data["pi_expert_q_verification"]
    with (out / "pi05_expert_q_real_projection.csv").open("w", newline="") as f:
        row = {
            "model": "pi05",
            "layer": 0,
            "projection": "self_attn.q_proj",
            "M": 50,
            "N": 2048,
            "K": 1024,
            "device_model_cycles": q_sample["device_cycles"],
            "dma_activation_load_bytes": q_sample["dma_bytes_by_operand"]["activation_load"],
            "dma_weight_load_bytes": q_sample["dma_bytes_by_operand"]["weight_load"],
            "dma_output_store_bytes": q_sample["dma_bytes_by_operand"]["output_store"],
            "mxu0_peak_fraction": q_sample["mxu0_peak_fraction"],
            "dram_bound_fraction": q_sample["resource_bound_utilization"],
            "format_only_error_rms": q_check["format_only_vs_source_f32"]["rms"],
            "model_error_rms": q_check["model_vs_source_f32"]["rms"],
            "source_output_rms": q_check["source_rms_f32"],
        }
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    q_tile_rows = data["pi_expert_q_mxu1_verification"]["tile_comparisons"]
    with (out / "pi05_expert_q_mxu1_tiles.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(q_tile_rows[0]))
        writer.writeheader()
        writer.writerows(q_tile_rows)
    with (out / "pi05_expert_real_projections.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(expert_rows[0]))
        writer.writeheader()
        writer.writerows(expert_rows)
    softmax_verified = data["pi_expert_real_softmax_verification"]
    with (out / "pi05_expert_real_softmax_rows.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("row", "source_probability_sum", "device_probability_sum", "device_vs_source_rms"))
        writer.writerows(
            (index, source_sum, model_sum, row_error)
            for index, (source_sum, model_sum, row_error) in enumerate(
                zip(
                    softmax_verified["source_row_sums"],
                    softmax_verified["model_row_sums"],
                    softmax_verified["per_row_source_error_rms"],
                    strict=True,
                )
            )
        )
    balanced_verified = data["pi_expert_balanced_verification"]
    with (out / "pi05_expert_balanced_softmax_rows.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "row",
                "source_probability_sum",
                "left_to_right_device_sum",
                "balanced_device_sum",
                "left_to_right_source_error_rms",
                "balanced_source_error_rms",
            )
        )
        writer.writerows(
            (
                index,
                source_sum,
                old_sum,
                new_sum,
                old_error,
                new_error,
            )
            for index, (source_sum, old_sum, new_sum, old_error, new_error) in enumerate(
                zip(
                    softmax_verified["source_row_sums"],
                    softmax_verified["model_row_sums"],
                    balanced_verified["model_row_sums"],
                    softmax_verified["per_row_source_error_rms"],
                    balanced_verified["per_row_source_error_rms"],
                    strict=True,
                )
            )
        )
    with (out / "pi05_real_attention_score_heads.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(real_score_rows[0]))
        writer.writeheader()
        writer.writerows(real_score_rows)
    with (out / "pi05_staged_attention_score_softmax.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(staged_score_rows[0]))
        writer.writeheader()
        writer.writerows(staged_score_rows)
    with (out / "pi05_staged_attention_value_product.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(value_product_rows[0]))
        writer.writeheader()
        writer.writerows(value_product_rows)
    with (out / "pi05_application_projection_quantization.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(application_scale_rows[0]))
        writer.writeheader()
        writer.writerows(application_scale_rows)
    with (out / "pi05_global_projection_scale_candidates.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(global_scale_rows[0]))
        writer.writeheader()
        writer.writerows(global_scale_rows)
    with (out / "pi05_isolated_projection_code_domain.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(isolated_domain_rows[0]))
        writer.writeheader()
        writer.writerows(isolated_domain_rows)
    with (out / "pi05_compiled_global_scale_model_error.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(compiled_scale_rows[0]))
        writer.writeheader()
        writer.writerows(compiled_scale_rows)
    with (out / "pi05_staged_attention_output_projection.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(staged_o_row))
        writer.writeheader()
        writer.writerow(staged_o_row)
    with (out / "pi05_measured_qkv_source_attention_propagation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(measured_qkv_rows[0]))
        writer.writeheader()
        writer.writerows(measured_qkv_rows)
    checksums["operands"] = {
        "path": "latency-utilization-ledger-v4/operands.csv",
        "sha256": hashlib.sha256(operand_csv.read_bytes()).hexdigest(),
    }
    copy_blocker_evidence(args.evidence_root, out, checksums)
    for name, expected in data["patch_mxu_comparison"]["replay_files_sha256"].items():
        relative = f"pi05-patch-mxu-comparison-v3/{name}"
        raw = (args.evidence_root / relative).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"MXU replay file changed: {relative}")
        checksums[f"patch_mxu_replay:{name}"] = {"path": relative, "sha256": actual}
    mxu_full = data["patch_mxu1_real_matrix"]
    operand_manifest = data["patch_mxu1_real_operand_manifest"]
    for name in ("full-output-sample-00.bin", "full-output-sample-01.bin"):
        relative = f"pi05-patch-mxu1-real-matrix-v1/{name}"
        raw = (args.evidence_root / relative).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != mxu_full["output_sha256"] or len(raw) != 256 * 1152 * 2:
            raise ValueError(f"full MXU1 output changed: {relative}")
        checksums[f"patch_mxu1_full_output:{name}"] = {"path": relative, "sha256": actual}
    for name, record in operand_manifest["files"].items():
        relative = f"pi05-patch-mxu1-real-matrix-v1/operands/{name}"
        raw = (args.evidence_root / relative).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != record["sha256"]:
            raise ValueError(f"real MXU1 operand changed: {relative}")
        checksums[f"patch_mxu1_real_operand:{name}"] = {"path": relative, "sha256": actual}
    native_root = args.evidence_root / "pi05-patch-mxu1-real-matrix-v1/native_mxu0_full_compilation"
    native_files = sorted(path for path in native_root.iterdir() if path.is_file())
    if len(native_files) != 9:
        raise ValueError("native MXU0 full-panel compilation file set changed")
    for path in native_files:
        relative = f"pi05-patch-mxu1-real-matrix-v1/native_mxu0_full_compilation/{path.name}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if (
            path.name == "manifest.json"
            and actual != data["patch_mxu1_native_input_equivalence"]["native_full_compiled_manifest_sha256"]
        ) or (
            path.name == "program.bin"
            and actual != data["patch_mxu1_native_input_equivalence"]["native_full_program_sha256"]
        ):
            raise ValueError(f"native MXU0 full-panel artifact changed: {relative}")
        checksums[f"patch_mxu1_native_full:{path.name}"] = {"path": relative, "sha256": actual}
    for side in ("left", "right"):
        body = data[f"patch_{side}_mxu1"]
        operands = data[f"patch_{side}_operand_manifest"]
        for name in ("full-output-sample-00.bin", "full-output-sample-01.bin"):
            relative = f"pi05-patch-{side}-mxu1-full-v1/{name}"
            raw = (args.evidence_root / relative).read_bytes()
            actual = hashlib.sha256(raw).hexdigest()
            if actual != body["output_sha256"] or len(raw) != 256 * 1152 * 2:
                raise ValueError(f"{side} full MXU1 output changed: {relative}")
            checksums[f"patch_{side}_output:{name}"] = {"path": relative, "sha256": actual}
        for name, record in operands["files"].items():
            relative = f"pi05-patch-{side}-operands-v1/{name}"
            raw = (args.evidence_root / relative).read_bytes()
            actual = hashlib.sha256(raw).hexdigest()
            if actual != record["sha256"]:
                raise ValueError(f"{side} real MXU1 operand changed: {relative}")
            checksums[f"patch_{side}_operand:{name}"] = {"path": relative, "sha256": actual}
    q_operands = data["pi_expert_q_operands"]
    for name, record in q_operands["files"].items():
        relative = f"pi05-expert-q-real-operands-v1/{name}"
        raw = (args.evidence_root / relative).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != record["sha256"] or len(raw) != record["bytes"]:
            raise ValueError(f"expert Q operand changed: {relative}")
        checksums[f"pi_expert_q_operand:{name}"] = {"path": relative, "sha256": actual}
    for name in ("sample-00.bin", "sample-01.bin"):
        relative = f"pi05-expert-q-real-profile-output-v1/{name}"
        raw = (args.evidence_root / relative).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != data["pi_expert_q_verification"]["output_sha256"] or len(raw) != 262_144:
            raise ValueError(f"expert Q device output changed: {relative}")
        checksums[f"pi_expert_q_output:{name}"] = {"path": relative, "sha256": actual}
    relative = "pi05-expert-q-real-program-v1.bin"
    raw = (args.evidence_root / relative).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != data["pi_expert_q_profile"]["program_sha256"]:
        raise ValueError("expert Q program changed")
    checksums["pi_expert_q_program"] = {"path": relative, "sha256": actual}
    q_mxu1_verify = data["pi_expert_q_mxu1_verification"]
    q_mxu1_root = "pi05-expert-q-mxu1-full-v1"
    for name, expected in (
        ("program.bin", q_mxu1_verify["mxu1_program_sha256"]),
        ("native-activation-tiles.bin", q_mxu1_verify["native_activation_tiles_sha256"]),
        ("native-weight-tiles.bin", q_mxu1_verify["native_weight_tiles_sha256"]),
        ("full-output-sample-00.bin", q_mxu1_verify["mxu1_output_sha256"]),
        ("full-output-sample-01.bin", q_mxu1_verify["mxu1_output_sha256"]),
    ):
        relative = f"{q_mxu1_root}/{name}"
        raw = (args.evidence_root / relative).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"expert Q MXU1 replay file changed: {relative}")
        checksums[f"pi_expert_q_mxu1_replay:{name}"] = {"path": relative, "sha256": actual}
    from probe_patch_mxu1_continuation import program as mxu1_tile_program

    q_mlir, q_assembly = mxu1_tile_program(32)
    for name, expected in (("mxu1-expert-q-tile.mlir", q_mlir), ("mxu1-expert-q-tile.S", q_assembly)):
        relative = f"{q_mxu1_root}/{name}"
        raw = (args.evidence_root / relative).read_bytes()
        if raw != expected.encode():
            raise ValueError(f"expert Q MXU1 source differs: {relative}")
        checksums[f"pi_expert_q_mxu1_replay:{name}"] = {"path": relative, "sha256": hashlib.sha256(raw).hexdigest()}
    source_fixture = data["pi_expert_projection_source"]
    for source_name, files in source_fixture["rows"].items():
        for kind, record in files.items():
            relative = f"pi05-expert-projection-source-v1/{record['filename']}"
            raw = (args.evidence_root / relative).read_bytes()
            actual = hashlib.sha256(raw).hexdigest()
            if len(raw) != record["bytes"] or actual != record["sha256"]:
                raise ValueError(f"expert source projection file changed: {relative}")
            checksums[f"pi_expert_source:{source_name}:{kind}"] = {"path": relative, "sha256": actual}
    softmax_c_relative = "pi05-expert-softmax-prepare-v3/region_117_softmax_prepare.c"
    softmax_c = (args.evidence_root / softmax_c_relative).read_bytes()
    if hashlib.sha256(softmax_c).hexdigest() != data["pi_expert_softmax_prepare"]["extracted_c_sha256"]:
        raise ValueError("generated softmax C excerpt changed")
    checksums["pi_expert_softmax_prepare_c"] = {
        "path": softmax_c_relative,
        "sha256": hashlib.sha256(softmax_c).hexdigest(),
    }
    for filename, record in data["pi_expert_softmax_prepare"]["files"].items():
        relative = f"pi05-expert-softmax-prepare-v3/{filename}"
        raw = (args.evidence_root / relative).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if len(raw) != record["bytes"] or actual != record["sha256"]:
            raise ValueError(f"source softmax input or packed output changed: {relative}")
        checksums[f"pi_expert_softmax_prepare:{filename}"] = {"path": relative, "sha256": actual}
    softmax_profile = data["pi_expert_real_softmax_profile"]
    softmax_verify = data["pi_expert_real_softmax_verification"]
    softmax_compiled = json.loads((args.evidence_root / "pi05-expert-real-softmax-manifest-v1.json").read_text())
    softmax_extra = {
        "pi05-expert-real-softmax-program-v1.bin": softmax_profile["program_sha256"],
        "pi05-expert-real-softmax-execution-plan-v1.json": softmax_profile["execution_plan_sha256"],
        "pi05-expert-real-softmax-manifest-v1.json": softmax_profile["compiled_manifest_sha256"],
        "pi05-expert-real-softmax-row-softmax-plan-v1.json": softmax_compiled["stage_artifacts"][
            "row-softmax-plan.json"
        ],
        "pi05-expert-real-softmax-verifier-packing-v1.c": softmax_verify["generated_c_packing_sha256"],
        "pi05-expert-real-softmax-output-v6.bin": softmax_profile["output_sha256"],
        "pi05-expert-real-softmax-physical-output-v6.bin": softmax_profile["output_physical_sha256"],
        "pi05-expert-real-softmax-output-v5.bin": data["pi_expert_real_softmax_repeat"]["output_sha256"],
    }
    for relative, expected in softmax_extra.items():
        raw = (args.evidence_root / relative).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"real source softmax program or output changed: {relative}")
        checksums[f"pi_expert_real_softmax:{relative}"] = {"path": relative, "sha256": actual}
    balanced_app_manifest_relative = "pi05-one-expert-layer-balanced-softmax-manifest-v1.json"
    balanced_app_manifest_raw = (args.evidence_root / balanced_app_manifest_relative).read_bytes()
    balanced_app_manifest = json.loads(balanced_app_manifest_raw)
    balanced_compiled = data["pi_expert_balanced_profile"]
    if (
        balanced_app_manifest["schema"] != "merlin.semantic_application.v1"
        or len(balanced_app_manifest["segments"]) != 48
        or balanced_app_manifest["request_digest"] != data["pi_expert_balanced_application"]["semantic_request_digest"]
        or balanced_app_manifest["stage_artifacts"]["segments/region_117/program.bin"]
        != balanced_compiled["program_sha256"]
        or balanced_app_manifest["stage_artifacts"]["c-package/combined/full_model_probe_combined.c"]
        != data["pi_expert_balanced_prepare"]["combined_c_sha256"]
    ):
        raise ValueError("balanced softmax application artifact changed identity")
    checksums["pi_expert_balanced_application_manifest"] = {
        "path": balanced_app_manifest_relative,
        "sha256": hashlib.sha256(balanced_app_manifest_raw).hexdigest(),
    }
    balanced_host_dir = "pi05-balanced-softmax-prepare-v1"
    balanced_host = data["pi_expert_balanced_prepare"]
    balanced_host_c = f"{balanced_host_dir}/region_117_softmax_prepare.c"
    balanced_extra = {
        "pi05-expert-balanced-softmax-combined-v1.c": balanced_host["combined_c_sha256"],
        balanced_host_c: balanced_host["extracted_c_sha256"],
        "pi05-expert-balanced-softmax-program-v1.bin": balanced_compiled["program_sha256"],
        "pi05-expert-balanced-softmax-execution-plan-v1.json": balanced_compiled["execution_plan_sha256"],
        "pi05-expert-balanced-softmax-manifest-v1.json": balanced_compiled["compiled_manifest_sha256"],
        "pi05-expert-balanced-softmax-output-v1.bin": balanced_compiled["output_sha256"],
        "pi05-expert-balanced-softmax-physical-output-v1.bin": balanced_compiled["output_physical_sha256"],
        "pi05-expert-balanced-softmax-repeat-output-v1.bin": data["pi_expert_balanced_repeat"]["output_sha256"],
        "pi05-expert-balanced-softmax-verifier-packing-v1.c": data["pi_expert_balanced_verification"][
            "generated_c_packing_sha256"
        ],
    }
    balanced_row_manifest = json.loads(
        (args.evidence_root / "pi05-expert-balanced-softmax-manifest-v1.json").read_text()
    )
    for filename in ("row-softmax-plan.json", "source-request.json"):
        balanced_extra[f"pi05-expert-balanced-softmax-{filename.removesuffix('.json')}-v1.json"] = (
            balanced_row_manifest["stage_artifacts"][filename]
        )
    for filename, record in balanced_host["files"].items():
        balanced_extra[f"{balanced_host_dir}/{filename}"] = record["sha256"]
    for relative, expected in balanced_extra.items():
        raw = (args.evidence_root / relative).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"balanced softmax artifact differs: {relative}")
        checksums[f"pi_expert_balanced_softmax:{relative}"] = {"path": relative, "sha256": actual}
    for name in EXPERT_ADDITIONAL:
        operand_manifest = data[f"pi_expert_{name}_operands"]
        profile = data[f"pi_expert_{name}_profile"]
        for filename, record in operand_manifest["files"].items():
            relative = f"pi05-expert-{name}-real-operands-v1/{filename}"
            raw = (args.evidence_root / relative).read_bytes()
            actual = hashlib.sha256(raw).hexdigest()
            if len(raw) != record["bytes"] or actual != record["sha256"]:
                raise ValueError(f"expert {name} operand changed: {relative}")
            checksums[f"pi_expert_{name}_operand:{filename}"] = {"path": relative, "sha256": actual}
        output_version = "v2" if name in ("k", "v") else "v1"
        shape = EXPERT_PROJECTIONS[name][1]
        output_bytes = ((shape[0] + 31) // 32) * ((shape[1] + 31) // 32) * 2048
        for index, sample in enumerate(profile["samples"]):
            relative = f"pi05-expert-{name}-real-profile-output-{output_version}/sample-{index:02d}.bin"
            raw = (args.evidence_root / relative).read_bytes()
            actual = hashlib.sha256(raw).hexdigest()
            if len(raw) != output_bytes or actual != sample["output_sha256"]:
                raise ValueError(f"expert {name} model output changed: {relative}")
            checksums[f"pi_expert_{name}_output:{index}"] = {"path": relative, "sha256": actual}
        relative = f"pi05-expert-{name}-real-program-v1.bin"
        raw = (args.evidence_root / relative).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != profile["program_sha256"]:
            raise ValueError(f"expert {name} program changed")
        checksums[f"pi_expert_{name}_program"] = {"path": relative, "sha256": actual}
    embed_evidence(args.evidence_root, out, checksums)
    write_index(out)
    manifest = {
        "schema": "merlin.atlas_meeting_package.v1",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_version": sys.version.split()[0],
        "matplotlib_version": matplotlib.__version__,
        "source_contract_sha256": data["ledger"]["source_contract_sha256"],
        "atlas_compiler_revision": data["gemm_ablation"]["atlas_commit"],
        "patch_compiler_revision": data["patch_matrix_ablation"]["atlas_commit"],
        "npu_model_revision": data["gemma_projection"]["model_revision"],
        "memory_curve_sha256": data["gemma_projection"]["memory_contract"]["curve_sha256"],
        "evidence": checksums,
        "scope": (
            "source-derived decomposition, diagnostic compiler shapes, format-only scale probes, "
            "nine synthetic complete-shape npu_model projections, including seven one-axis variants; "
            "18 measured score-body shapes, four synthetic complete patch matrix shapes, "
            "one real complete patch matrix body with four first-panel scale variants, "
            "one same-tile real MXU0/MXU1 model comparison and three complete real MXU1 matrix-body diagnostics, "
            "seven real-checkpoint expert projections with seeded source activations, "
            "eight source-derived expert Q-K score GEMMs with identical GQA K and varying Q operands, "
            "one stagewise measured Q-K score, pointwise scale, balanced softmax, eight P-V heads, "
            "and one separately measured O projection with Python staging; seven selected projection "
            "scale-zero format audits, "
            "six format-only global projection scale candidates and isolated E4M3 admission counts, "
            "two compiled +3/+11 MXU0 projection GEMM model measurements and same-byte MXU1 Q diagnostic, "
            "one generated real-value expert softmax device region with independently checked C packing, "
            "one format-only propagation of measured Q/K/V projection outputs through source F32 attention math, "
            "one full hand-scheduled MXU1 Q matrix diagnostic on the same physical operand bytes, "
            "and two first-panel QEMU-host/npu_model diagnostics"
        ),
        "observed_fx_calls": len(data["ledger"]["operations"]),
        "observed_fx_diagnostic_bodies_compiled": 1324,
        "observed_fx_diagnostic_bodies_unsupported": 3,
        "source_known_workload_flops": flop_rows[-1]["source_known_workload_flops"],
        "source_known_workload_flops_with_compiled_diagnostic_body": flop_rows[-1][
            "compiled_diagnostic_body_source_flops"
        ],
        "source_known_workload_diagnostic_body_fraction": flop_rows[-1]["compiled_diagnostic_fraction_of_known_flops"],
        "observed_operand_edges": operand_edges,
        "layer_phase_rows": len(data["ledger"]["layers"]),
        "measured_complete_layer_rows": sum(
            r["full_layer_latency_cycles"] is not None for r in data["ledger"]["layers"]
        ),
        "pi_expert_q_native_model_cycles": data["pi_expert_q_profile"]["samples"][0]["device_cycles"],
        "pi_expert_real_projection_bodies_measured": len(EXPERT_PROJECTIONS),
        "pi_expert_real_attention_score_heads_measured": len(real_score_rows),
        "pi_expert_real_value_product_heads_measured": len(value_product_rows),
        "pi_expert_application_projection_scale_regions_audited": len(application_scale_rows),
        "pi_expert_global_projection_scale_candidate_pairs": len(data["pi_global_scale_candidates"]["global_pairs"]),
        "pi_expert_compiled_global_scale_projection_bodies_measured": len(compiled_scale_rows),
        "pi_expert_isolated_e4m3_codes_outside_selected_domain": sum(
            row["outside_selected_domain"] for row in isolated_domain_rows
        ),
        "pi_expert_staged_o_projection_model_cycles": staged_o_row["model_cycles_first"],
        "pi_expert_staged_o_projection_source_error_rms": staged_o_row["selected_e4m3_both_operands_npu_model_rms"],
        "pi_expert_measured_qkv_mxu0_source_attention_o_error_rms": measured_qkv_rows[6]["o_output_error_rms"],
        "pi_expert_measured_qkv_mxu1_source_attention_o_error_rms": measured_qkv_rows[-1]["o_output_error_rms"],
        "pi_expert_real_value_product_strict_cycle_repeatability_passed": all(
            row["strict_repeatability_passed"] for row in value_product_rows
        ),
        "pi_expert_measured_score_scale_model_cycles": data["pi_measured_score_scale_profile"]["samples"][0][
            "device_model_cycles"
        ],
        "pi_expert_measured_score_softmax_model_cycles": data["pi_measured_score_softmax_profile"][
            "device_model_cycles"
        ],
        "pi_expert_staged_score_softmax_source_probability_rms": data["pi_measured_score_softmax_verification"][
            "model_vs_original_source_f32"
        ]["rms"],
        "pi_expert_real_attention_score_strict_cycle_repeatability_passed": all(
            row["strict_repeatability_passed"] for row in real_score_rows
        ),
        "pi_expert_real_softmax_device_model_cycles": data["pi_expert_real_softmax_profile"]["device_model_cycles"],
        "pi_expert_real_softmax_output_rows": len(data["pi_expert_real_softmax_verification"]["model_row_sums"]),
        "pi_expert_real_softmax_max_probability_row_sum": data["pi_expert_real_softmax_verification"][
            "model_row_sum_range"
        ][1],
        "pi_expert_q_mxu1_aggregate_model_cycles": data["pi_expert_q_mxu1_full"]["aggregate_model_cycles"][0],
        "pi_expert_q_mxu1_tiles_measured": data["pi_expert_q_mxu1_full"]["tiles_measured"],
        "pi_expert_q_mxu1_lower_error_tiles": data["pi_expert_q_mxu1_verification"]["tiles_with_mxu1_lower_source_rms"],
        "pi_expert_q_mxu1_source_rms_reduction_fraction": data["pi_expert_q_mxu1_verification"][
            "mxu1_source_rms_reduction_fraction"
        ],
        "source_shape_rows": len(data["demand"]["rows"]),
        "coverage_family_phase_rows": len(coverage_rows),
        "patch_matrix_factor_cases": len(data["patch_matrix_ablation"]["cases"]),
        "patch_matrix_synthetic_model_cycles": data["patch_matrix_synthetic"]["samples"][0]["device_cycles"],
        "patch_matrix_real_first_panel_model_cycles": data["patch_matrix_real_first"]["samples"][0]["device_cycles"],
        "patch_real_first_panel_error_rms": data["patch_matrix_real_first_verification"]["error_vs_source_f32"]["rms"],
        "patch_real_scale_variants": len(PATCH_SCALE_VARIANTS),
        "patch_matrix_shapes_measured": 1 + len(PATCH_MEASURED_VARIANTS),
        "patch_matrix_real_full_model_cycles": data["patch_matrix_real_full"]["samples"][0]["device_cycles"],
        "patch_real_full_matrix_error_rms": data["patch_matrix_real_full_verification"]["error_vs_source_f32"]["rms"],
        "patch_mxu1_real_output_tiles_measured": 1,
        "patch_mxu1_same_tile_model_cycles": data["patch_mxu_comparison"]["samples"][0]["device_cycles"],
        "patch_mxu0_same_tile_model_cycles": data["patch_mxu_comparison"]["mxu0_same_tile_model"]["samples"][0][
            "device_cycles"
        ],
        "patch_mxu1_source_rms_reduction_fraction": data["patch_mxu_comparison_verification"][
            "mxu1_source_rms_reduction_fraction"
        ],
        "patch_mxu1_full_real_output_tiles_measured": data["patch_mxu1_real_matrix"]["tiles_measured"],
        "patch_mxu1_full_real_model_cycles": data["patch_mxu1_real_matrix_verification"]["aggregate_model_cycles"],
        "patch_mxu1_full_real_error_rms": data["patch_mxu1_real_matrix_verification"]["error_vs_source_f32"]["rms"],
        "patch_mxu1_full_real_rtl_arithmetic_mirror_cells_checked": data["patch_mxu1_real_matrix_verification"][
            "rtl_arithmetic_mirror_cells_checked"
        ],
        "patch_mxu1_public_camera_matrix_bodies_measured": 3,
        "patch_real_rtl_fixture_status": data["patch_real_rtl_fixture_audit"]["rtl_status"],
        "gemm_ablation_cases": len(data["gemm_ablation"]["cases"]),
        "attention_ablation_cases": len(data["attention_ablation"]["cases"]),
        "projection_shapes_measured": 9,
        "measured_shape_sweep_rows": len(sweep_rows),
        "attention_score_probe_rows": 2,
        "measured_attention_score_rows": len(attention_rows),
        "attention_sweep_independent_receipts": data["attention_sweep_verification"]["independent_complete_receipts"],
        "qemu_host_model_diagnostic_panels": len(data["host_isa_diagnostic"]["entries"]),
        "pi05_mask_sentinel_f32_bits": data["pi_mask_probe"]["mask_sentinel_f32_bits"],
        "complete_receipts_independently_verified": data["profile_verification"][
            "complete_receipts_independently_verified"
        ],
        "gemma_one_layer_application_status": data["gemma_one_layer_application"]["status"],
        "pi_one_layer_application_status": data["pi_one_layer_application"]["status"],
        "gemma_one_layer_first_refusal": data["gemma_one_layer_application"]["reason"],
        "pi_one_layer_first_refusal": data["pi_one_layer_application"]["reason"],
        "numeric_mode": "rtl",
        "rtl_cycles_measured": False,
        "full_model_latency_measured": False,
    }
    manifest["artifacts"] = {
        path.relative_to(out).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(out.rglob("*"))
        if path.is_file() and path.name != "manifest.yaml"
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if product is not None:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.name != "manifest.yaml":
                product.add_artifact(path.relative_to(out).as_posix())
        product.write_manifest()
    print(f"Package: {out}")
    print(json.dumps({k: v for k, v in manifest.items() if k != "evidence"}, indent=2))


if __name__ == "__main__":
    main()
