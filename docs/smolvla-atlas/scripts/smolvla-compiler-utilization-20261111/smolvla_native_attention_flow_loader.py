"""Selected first-flow TorchAO source with native Linear and QK/PV views."""

import hashlib
import json
from pathlib import Path

import smolvla_native_flow_loader as linear_loader
from atlas_m2m_adapter.preapplied_e8m0 import build_manifest, manifest_digest
from atlas_mlir_native.source_normalize import normalize
from m2m.capture.atlas_native_e8m0 import native_attention_view

POLICY = Path(
    "/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/native-attention-policy-v1.json"
)
SELECTED_POLICY_SHA256 = "d1f2bff1241b0c94fb5975b6c419c706a0bfee05d45102788e6c13185447939c"
SELECTED_TARGET_GRAPH_SHA256 = "bd5bdc7064256a2ed20d8ad69ea7e2a6e31590ede8e189f47adb3e2fe82eb373"
SELECTED_MANIFEST_SHA256 = "31f3babd0452aa96a2eb8c5285127fdb2602eb5c04fb45f4d1b476697dfa8c94"
_MANIFEST = None


def get_model_and_inputs():
    global _MANIFEST
    program, inputs = linear_loader.get_model_and_inputs()
    policy_bytes = POLICY.read_bytes()
    if hashlib.sha256(policy_bytes).hexdigest() != SELECTED_POLICY_SHA256:
        raise ValueError("attention source policy differs from selected bytes")
    policy = json.loads(policy_bytes)
    if (
        policy["schema"] != "atlas.preapplied_source_attention_policy.v1"
        or policy["quantization_id"] != program.session_provenance["quantization_id"]
        or policy["source_export_sha256"] != program.session_provenance["source_export_sha256"]
        or len(policy["source_matmuls"]) != 32
    ):
        raise ValueError("attention source policy identity or census differs")
    target = native_attention_view(
        program,
        source_export_sha256=policy["source_export_sha256"],
        policy=policy["source_matmuls"],
    )
    if SELECTED_TARGET_GRAPH_SHA256 and target["target_export_sha256"] != SELECTED_TARGET_GRAPH_SHA256:
        raise ValueError("native attention target graph differs from selected SHA")
    source_manifest = linear_loader.get_normalization_manifest()
    selected = {
        f"model.{name}": tuple(codes)
        for name, codes in json.loads(linear_loader.PLAN.read_bytes())["selected_scale_codes"].items()
    }
    attention_sites = {}
    for row in policy["source_matmuls"]:
        site = attention_sites.setdefault(row["site"], {})
        left, right = ("q", "k") if row["kind"] == "qk" else ("p", "v")
        site[left], site[right] = row["lhs_code"], row["rhs_code"]
    _MANIFEST = build_manifest(
        program,
        selected_scale_codes=selected,
        source_weight_sha256=source_manifest["atlas"]["source_weight_fp8_sha256"],
        source_export_sha256=target["target_export_sha256"],
        quantization_id=program.session_provenance["quantization_id"],
        quantization_plan_sha256=program.session_provenance["quantization_plan_sha256"],
        attention_sites=attention_sites,
        attention_policy_sha256=SELECTED_POLICY_SHA256,
        attention_source_export_sha256=policy["source_export_sha256"],
    )
    digest = manifest_digest(_MANIFEST)
    if SELECTED_MANIFEST_SHA256 and digest != SELECTED_MANIFEST_SHA256:
        raise ValueError("native attention manifest differs from selected SHA")
    Path(
        "/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp/native-attention-flow-manifest.json"
    ).write_text(json.dumps(_MANIFEST, sort_keys=True, indent=2) + "\n")
    program.session_provenance.update(
        {
            "source_export_sha256": target["target_export_sha256"],
            "source_torchao_graph_sha256": target["source_export_sha256"],
            "attention_policy_sha256": SELECTED_POLICY_SHA256,
            "attention_source_receipt_sha256": policy["source_attention_receipt_sha256"],
            "normalization_manifest_sha256": digest,
            "capture_scope": "first-flow native Linear and attention view; Atlas target execution unclaimed",
        }
    )
    print(
        "attention target graph",
        target["target_export_sha256"],
        "manifest",
        digest,
        "calls",
        len(_MANIFEST["atlas"]["calls"]),
        flush=True,
    )
    return program, inputs


def normalize_capture(module, _external_manifest):
    if _MANIFEST is None:
        raise ValueError("native attention manifest missing")
    return normalize(module, _MANIFEST)


def get_normalization_manifest():
    if _MANIFEST is None:
        raise ValueError("native attention manifest missing")
    return _MANIFEST
