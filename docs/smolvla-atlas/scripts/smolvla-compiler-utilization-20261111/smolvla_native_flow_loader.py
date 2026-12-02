"""Task-local pinned native-view loader for flow-stage compiler admission."""

import hashlib
import json
from pathlib import Path

import torch
from atlas_m2m_adapter.preapplied_e8m0 import build_manifest, manifest_digest
from atlas_mlir_native.source_normalize import normalize
from loader import get_model_and_inputs as load_smolvla
from m2m.capture.atlas_native_e8m0 import native_view
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization
from m2m.capture.trace import snapshot_exported_program

PLAN = Path(
    "/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/model2mlir/workloads/smolvla/fixtures/full_session_seed0/plan.json"
)
SELECTED_NATIVE_GRAPH_SHA256 = "5cbb0759bbbd3747d567207fede05568794aa1148291e0425e267e15fbdd7c30"
SELECTED_MANIFEST_SHA256 = "d4a133a3d3523c73d8d8c8d1cbf9bfec43c6b153714287c5625a49ff0e0e18da"
_MANIFEST = None


def get_model_and_inputs(*, split_bias=False):
    global _MANIFEST
    torch.manual_seed(0)
    torch.set_num_threads(8)
    plan_bytes = PLAN.read_bytes()
    plan = json.loads(plan_bytes)
    if (
        plan["schema"] != "smolvla.atlas_e8m0_quantization_plan.v1"
        or plan["schedule"] != {"prefix_encode": 1, "flow_denoise": 10, "action_decode": 1}
        or plan["selected_linear_count"] != 302
    ):
        raise ValueError("full-session quantization plan changed")
    capture, _ = load_smolvla()
    if not capture.full_checkpoint:
        raise ValueError("not complete pinned checkpoint")
    config = QuantizationConfig(
        scheme="atlas_e8m0_fp8_linear",
        extra_args={
            "scale_codes_by_module": plan["selected_scale_codes"],
            "unselected_modules": plan["unselected_linear_sites"],
        },
    )
    capture.model = apply_quantization(capture.model, config)
    source_weight = native_view(capture.model, plan["selected_scale_codes"], split_bias=split_bias)
    session = capture.external_runtime_session()
    if tuple(stage.name for stage in session.programs) != ("prefix_encode", "flow_denoise", "action_decode"):
        raise ValueError("SmolVLA stage schedule changed")
    stage = session.programs[1]
    inputs = tuple(stage.inputs)
    exported = torch.export.export(stage.module.eval(), inputs)
    graph_sha = snapshot_exported_program(exported, stage="original")["sha256"]
    if not split_bias and SELECTED_NATIVE_GRAPH_SHA256 and graph_sha != SELECTED_NATIVE_GRAPH_SHA256:
        raise ValueError("native graph differs from selected digest")
    selected = {f"model.{name}": codes for name, codes in plan["selected_scale_codes"].items()}
    weight_sha = {f"model.{name}": row["weight_fp8_sha256"] for name, row in source_weight.items()}
    print("native graph", graph_sha, "state sample", list(exported.state_dict)[:3], flush=True)
    _MANIFEST = build_manifest(
        exported,
        selected_scale_codes=selected,
        source_weight_sha256=weight_sha,
        source_export_sha256=graph_sha,
        quantization_id=plan["quantization_id"],
        quantization_plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
    )
    if not split_bias and manifest_digest(_MANIFEST) != SELECTED_MANIFEST_SHA256:
        raise ValueError("native manifest differs from selected digest")
    manifest_name = "native-flow-split-bias-manifest.json" if split_bias else "native-flow-manifest.json"
    Path("/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp", manifest_name).write_text(
        json.dumps(_MANIFEST, sort_keys=True, indent=2) + "\n"
    )
    print("native manifest", manifest_digest(_MANIFEST), "calls", len(_MANIFEST["atlas"]["calls"]), flush=True)
    exported.session_provenance = {
        "checkpoint": plan["source"]["checkpoint"],
        "checkpoint_revision": plan["source"]["revision"],
        "quantization_id": plan["quantization_id"],
        "quantization_plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "source_export_sha256": graph_sha,
        "normalization_manifest_sha256": manifest_digest(_MANIFEST),
        "linear_bias_route": "separate_f32_add" if split_bias else "native_qlinear_bias",
        "source_input_provenance": "synthetic_random",
        "paper_ready": False,
        "stage": "flow_denoise",
        "stage_steps": 10,
        "capture_scope": "one native-view flow-stage module on first-step inputs; session continuity unclaimed",
    }
    return exported, inputs


def normalize_capture(module, _external_manifest):
    if _MANIFEST is None:
        raise ValueError("native E8M0 manifest was not prepared")
    return normalize(module, _MANIFEST)


def get_normalization_manifest():
    if _MANIFEST is None:
        raise ValueError("native E8M0 manifest was not prepared")
    return _MANIFEST
