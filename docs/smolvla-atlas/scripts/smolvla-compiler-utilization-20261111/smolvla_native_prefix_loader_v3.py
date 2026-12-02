"""Pinned 302-site TorchAO prefix stage, using the generic native-view adapter."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from atlas_m2m_adapter.preapplied_e8m0 import build_manifest, manifest_digest
from atlas_mlir_native.source_normalize import normalize
from loader import get_model_and_inputs as load_smolvla
from m2m.capture.atlas_native_e8m0 import native_view
from m2m.capture.constant_masks import reexport_static_mask_view
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization
from m2m.capture.trace import snapshot_exported_program

TASK = Path("/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111")
PLAN = Path(
    "/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/model2mlir/workloads/smolvla/fixtures/full_session_seed0/plan.json"
)
ARCHIVE = Path(
    "/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/.tmp/quant-capture-v2/session/stages/prefix_encode/inputs.npz"
)
SELECTED_GRAPH_SHA256 = "7c4c6b440a9409b8a6a7106b684bcd883c7b9f1598278ffe87fb84a430add8ca"
SELECTED_MANIFEST_SHA256 = "e904e1d92b779d514d459d84f3c0d96165826f9780199ff36a3ab5bff8a0b8a7"
_MANIFEST = None


def get_model_and_inputs():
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
        raise ValueError("full-session quantization policy changed")
    capture, _ = load_smolvla()
    if not capture.full_checkpoint:
        raise ValueError("pinned complete checkpoint is required")
    capture.model = apply_quantization(
        capture.model,
        QuantizationConfig(
            scheme="atlas_e8m0_fp8_linear",
            extra_args={
                "scale_codes_by_module": plan["selected_scale_codes"],
                "unselected_modules": plan["unselected_linear_sites"],
            },
        ),
    )
    source_weight = native_view(capture.model, plan["selected_scale_codes"], split_bias=True)
    session = capture.external_runtime_session()
    if tuple(stage.name for stage in session.programs) != ("prefix_encode", "flow_denoise", "action_decode"):
        raise ValueError("SmolVLA source stage order changed")
    stage = session.programs[0]
    inputs = tuple(stage.inputs)
    with np.load(ARCHIVE, allow_pickle=False) as saved:
        if len(saved.files) != len(inputs):
            raise ValueError("prefix source input count changed")
        for index, tensor in enumerate(inputs):
            expected = np.ascontiguousarray(tensor.detach().cpu().numpy())
            if not np.array_equal(expected, saved[f"in{index}"]):
                raise ValueError(f"prefix input {index} differs from pinned source session")
    exported = torch.export.export(stage.module.eval(), inputs)
    graph_sha = snapshot_exported_program(exported, stage="original")["sha256"]
    if SELECTED_GRAPH_SHA256 and graph_sha != SELECTED_GRAPH_SHA256:
        raise ValueError("prefix exported graph differs from pinned digest")
    source_output = exported.module()(*inputs)
    exported, mask_rewrite = reexport_static_mask_view(exported, inputs, expected_rewrites=1)
    target_output = exported.module()(*inputs)
    if any(not torch.equal(expected, actual) for expected, actual in zip(source_output, target_output, strict=True)):
        raise ValueError("static mask view changed pinned prefix output")
    target_graph_sha = mask_rewrite["target_export_sha256"]
    selected = {f"model.{name}": codes for name, codes in plan["selected_scale_codes"].items()}
    weights = {f"model.{name}": row["weight_fp8_sha256"] for name, row in source_weight.items()}
    _MANIFEST = build_manifest(
        exported,
        selected_scale_codes=selected,
        source_weight_sha256=weights,
        source_export_sha256=target_graph_sha,
        quantization_id=plan["quantization_id"],
        quantization_plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
    )
    digest = manifest_digest(_MANIFEST)
    (TASK / ".tmp/native-prefix-mask-v3-manifest.json").write_text(
        json.dumps(_MANIFEST, indent=2, sort_keys=True) + "\n"
    )
    (TASK / ".tmp/native-prefix-mask-v3-rewrite.json").write_text(
        json.dumps(mask_rewrite, indent=2, sort_keys=True) + "\n"
    )
    exported.session_provenance = {
        "checkpoint": plan["source"]["checkpoint"],
        "checkpoint_revision": plan["source"]["revision"],
        "quantization_id": plan["quantization_id"],
        "quantization_plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "source_export_sha256": graph_sha,
        "target_export_sha256": target_graph_sha,
        "static_mask_rewrite": mask_rewrite,
        "normalization_manifest_sha256": digest,
        "source_input_provenance": "synthetic_random",
        "paper_ready": False,
        "stage": "prefix_encode",
        "stage_steps": 1,
        "capture_scope": "full pinned TorchAO prefix native-view intake; Atlas execution unclaimed",
    }
    print(
        "prefix native graph",
        graph_sha,
        "target graph",
        target_graph_sha,
        "manifest",
        digest,
        "calls",
        len(_MANIFEST["atlas"]["calls"]),
        flush=True,
    )
    return exported, inputs


def normalize_capture(module, _external_manifest):
    if _MANIFEST is None:
        raise ValueError("native prefix manifest missing")
    return normalize(module, _MANIFEST)


def get_normalization_manifest():
    if _MANIFEST is None:
        raise ValueError("native prefix manifest missing")
    return _MANIFEST
