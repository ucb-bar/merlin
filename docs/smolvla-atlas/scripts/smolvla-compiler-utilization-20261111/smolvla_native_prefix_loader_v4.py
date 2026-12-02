"""Pinned 302-site TorchAO prefix with native Linear, patch Conv2d and attention views.

Normalizations, in order, all generic model2MLIR/Atlas adapter passes:
1. TorchAO Linear native view (split bias), byte-preserving FP8 weights.
2. Patch Conv2d view: exact receptive fields + qlinear; separate pinned policy.
3. Static all-true mask gather/scatter reexport; whole-prefix outputs must stay
   byte exact across this step.
4. Native attention view (text QK/PV matmul pairs and vision SDPA); separate
   pinned policy calibrated on the original TorchAO prefix run.
Steps 2 and 4 are new FP8 arithmetic decisions outside the TorchAO plan.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from atlas_m2m_adapter.preapplied_e8m0 import build_manifest, manifest_digest
from atlas_mlir_native.source_normalize import normalize
from loader import get_model_and_inputs as load_smolvla
from m2m.capture.atlas_native_e8m0 import native_attention_view, native_patch_conv_view, native_view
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
ATTENTION_POLICY = TASK / ".tmp/prefix-attention-policy-v1.json"
PATCH_POLICY = TASK / ".tmp/prefix-patch-conv-policy-v1.json"
SELECTED_ATTENTION_POLICY_SHA256 = "6325c8d6da45c141e0a493116ca67ff0a1493b596e2f5de851d7f3d3533fe948"
SELECTED_PATCH_POLICY_SHA256 = "96be2f753bd2c9304250f1c6ac65145c765e28f3f69292fb9f43f47540fcd37b"
SELECTED_TARGET_GRAPH_SHA256 = "d879bbd9ca6f6c96e60d2a25cb8d1bc886872fa612000a25ce682af80a4e671b"
SELECTED_MANIFEST_SHA256 = "8663c7125a74f810fbbc632c49f0d615b36cc436256bf29eb23c8a920fc0a574"
_MANIFEST = None


def _pinned(path, digest):
    data = path.read_bytes()
    observed = hashlib.sha256(data).hexdigest()
    if digest and observed != digest:
        raise ValueError(f"{path.name} differs from selected bytes")
    return json.loads(data), observed


def _attention_sites(rows):
    sites = {}
    for row in rows:
        site = sites.setdefault(row["site"], {})
        if row["kind"] == "sdpa":
            site.update(row["codes"])
        else:
            left, right = ("q", "k") if row["kind"] == "qk" else ("p", "v")
            site[left], site[right] = row["lhs_code"], row["rhs_code"]
    return sites


def get_model_and_inputs():
    global _MANIFEST
    torch.manual_seed(0)
    torch.set_num_threads(8)
    plan_bytes = PLAN.read_bytes()
    plan = json.loads(plan_bytes)
    plan_sha = hashlib.sha256(plan_bytes).hexdigest()
    if (
        plan["schema"] != "smolvla.atlas_e8m0_quantization_plan.v1"
        or plan["schedule"] != {"prefix_encode": 1, "flow_denoise": 10, "action_decode": 1}
        or plan["selected_linear_count"] != 302
    ):
        raise ValueError("full-session quantization policy changed")
    attention, attention_sha = _pinned(ATTENTION_POLICY, SELECTED_ATTENTION_POLICY_SHA256)
    patch, patch_sha = _pinned(PATCH_POLICY, SELECTED_PATCH_POLICY_SHA256)
    for policy in (attention, patch):
        if (
            policy["quantization_id"] != plan["quantization_id"]
            or policy["quantization_plan_sha256"] != plan_sha
            or policy["stage"] != "prefix_encode"
            or policy["source_input_archive_sha256"] != hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
        ):
            raise ValueError("prefix native policy is bound to a different plan, stage or input")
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
    patch_site = patch["site"].removeprefix("model.")
    patch_receipt = native_patch_conv_view(capture.model, {patch_site: patch["codes"]}, split_bias=True)
    if patch_receipt[patch_site] != patch["receipt"]:
        raise ValueError("patch convolution view differs from selected policy receipt")
    session = capture.external_runtime_session()
    if tuple(stage.name for stage in session.programs) != ("prefix_encode", "flow_denoise", "action_decode"):
        raise ValueError("SmolVLA source stage order changed")
    stage = session.programs[0]
    inputs = tuple(stage.inputs)
    with np.load(ARCHIVE, allow_pickle=False) as saved:
        if len(saved.files) != len(inputs) or any(
            not np.array_equal(np.ascontiguousarray(t.detach().cpu().numpy()), saved[f"in{i}"])
            for i, t in enumerate(inputs)
        ):
            raise ValueError("prefix inputs differ from pinned source session")
    exported = torch.export.export(stage.module.eval(), inputs)
    native_sha = snapshot_exported_program(exported, stage="original")["sha256"]
    if native_sha != attention["native_view_export_sha256"]:
        raise ValueError("native Linear/patch prefix graph differs from the calibrated graph")
    native_output = exported.module()(*inputs)
    exported, mask_rewrite = reexport_static_mask_view(exported, inputs, expected_rewrites=1)
    mask_output = exported.module()(*inputs)
    if any(not torch.equal(a, b) for a, b in zip(native_output, mask_output, strict=True)):
        raise ValueError("static mask view changed pinned prefix output")
    if mask_rewrite["target_export_sha256"] != attention["source_export_sha256"]:
        raise ValueError("mask-normalized prefix graph differs from attention policy source graph")
    target = native_attention_view(
        exported, source_export_sha256=attention["source_export_sha256"], policy=attention["source_matmuls"]
    )
    target_sha = target["target_export_sha256"]
    if SELECTED_TARGET_GRAPH_SHA256 and target_sha != SELECTED_TARGET_GRAPH_SHA256:
        raise ValueError("native prefix target graph differs from selected SHA")
    target_output = exported.module()(*inputs)
    quality = [
        {
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            **(
                {
                    "max_abs_diff_vs_pre_attention_view": float((a - b).abs().max()),
                    "relative_l2": float((a - b).norm() / a.norm()),
                }
                if a.is_floating_point()
                else {"byte_equal": bool(torch.equal(a, b))}
            ),
        }
        for a, b in zip(native_output, target_output, strict=True)
    ]
    selected = {f"model.{name}": codes for name, codes in plan["selected_scale_codes"].items()}
    weights = {f"model.{name}": row["weight_fp8_sha256"] for name, row in source_weight.items()}
    _MANIFEST = build_manifest(
        exported,
        selected_scale_codes=selected,
        source_weight_sha256=weights,
        source_export_sha256=target_sha,
        quantization_id=plan["quantization_id"],
        quantization_plan_sha256=plan_sha,
        attention_sites=_attention_sites(attention["source_matmuls"]),
        attention_policy_sha256=attention_sha,
        attention_source_export_sha256=attention["source_export_sha256"],
        patch_sites={
            patch["site"]: {"codes": patch["codes"], "weight_fp8_sha256": patch["receipt"]["weight_fp8_sha256"]}
        },
        patch_policy_sha256=patch_sha,
    )
    digest = manifest_digest(_MANIFEST)
    if SELECTED_MANIFEST_SHA256 and digest != SELECTED_MANIFEST_SHA256:
        raise ValueError("native prefix manifest differs from selected SHA")
    (TASK / ".tmp/native-prefix-v4-manifest.json").write_text(json.dumps(_MANIFEST, indent=2, sort_keys=True) + "\n")
    (TASK / ".tmp/native-prefix-v4-quality.json").write_text(
        json.dumps(
            {
                "outputs": quality,
                "scope": "FP8 attention/patch view vs native Linear view on pinned input; diagnostic only",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    exported.session_provenance = {
        "checkpoint": plan["source"]["checkpoint"],
        "checkpoint_revision": plan["source"]["revision"],
        "quantization_id": plan["quantization_id"],
        "quantization_plan_sha256": plan_sha,
        "source_export_sha256": target_sha,
        "native_view_export_sha256": native_sha,
        "mask_normalized_export_sha256": mask_rewrite["target_export_sha256"],
        "static_mask_rewrite": mask_rewrite,
        "attention_policy_sha256": attention_sha,
        "patch_conv_policy_sha256": patch_sha,
        "normalization_manifest_sha256": digest,
        "source_input_provenance": "synthetic_random",
        "paper_ready": False,
        "stage": "prefix_encode",
        "stage_steps": 1,
        "capture_scope": "full pinned TorchAO prefix with native Linear/patch/attention views; Atlas execution unclaimed",
    }
    print(
        "prefix native",
        native_sha,
        "mask",
        mask_rewrite["target_export_sha256"],
        "target",
        target_sha,
        "manifest",
        digest,
        "calls",
        len(_MANIFEST["atlas"]["calls"]),
        "attention_policy",
        attention_sha,
        "patch_policy",
        patch_sha,
        "quality",
        quality,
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


if __name__ == "__main__":
    get_model_and_inputs()
