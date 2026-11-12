#!/usr/bin/env python3
"""Propagate measured expert Q/K/V projection outputs through source attention math."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from probe_pi05_expert_softmax_prepare import checked_file
from transformers.models.gemma.configuration_gemma import GemmaConfig
from transformers.models.gemma.modeling_gemma import GemmaRotaryEmbedding, apply_rotary_pos_emb, repeat_kv
from verify_real_expert_q_receipt import logical_output
from verify_real_matrix_receipt import error, unpack_output

MODEL_REVISION = "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
CURVE_SHA256 = "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def measured_projection(root: Path, name: str, source: np.ndarray) -> tuple[np.ndarray, dict]:
    profile_raw = (root / f"pi05-expert-{name}-real-profile-v1.json").read_bytes()
    profile = json.loads(profile_raw)
    operand_root = root / f"pi05-expert-{name}-real-operands-v1"
    manifest_raw = (operand_root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    output_root = root / f"pi05-expert-{name}-real-profile-output-v1"
    m, n, _ = manifest["matrix_shape"]
    if (
        profile["model_revision"] != MODEL_REVISION
        or profile["memory_contract"]["curve_sha256"] != CURVE_SHA256
        or profile["memory_contract"]["numerics"] != "rtl"
        or profile["real_operand_manifest_sha256"] != sha(manifest_raw)
        or (m, n) != source.shape
        or manifest["files"]["source-output-f32.bin"]["sha256"] != sha(source.tobytes())
        or len(profile["samples"]) != 2
    ):
        raise ValueError(f"{name} measured projection provenance differs")
    raw = []
    for sample in profile["samples"]:
        payload = (output_root / sample["output_file"]).read_bytes()
        if sha(payload) != sample["output_sha256"]:
            raise ValueError(f"{name} physical output differs")
        raw.append(payload)
    if raw[0] != raw[1]:
        raise ValueError(f"{name} repeated projection outputs differ")
    factor = 2.0 ** (manifest["activation_e8m0_code"] + manifest["weight_e8m0_code"] - 254)
    result = unpack_output(raw[0], m, n) * factor
    if sha(result.tobytes()) != profile["samples"][0]["numerical_comparison"]["scaled_output_sha256"]:
        raise ValueError(f"{name} scaled output hash differs")
    observed = error(result, source)
    reported = profile["samples"][0]["numerical_comparison"]["error_vs_source_f32"]
    if any(not math.isclose(observed[key], reported[key], rel_tol=1e-5, abs_tol=1e-7) for key in observed):
        raise ValueError(f"{name} source error differs")
    return result, {
        "profile_sha256": sha(profile_raw),
        "operand_manifest_sha256": sha(manifest_raw),
        "physical_output_sha256": sha(raw[0]),
        "scaled_output_sha256": sha(result.tobytes()),
        "scale_codes": [manifest["activation_e8m0_code"], manifest["weight_e8m0_code"]],
        "model_cycles": [item["device_cycles"] for item in profile["samples"]],
        "source_error": observed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection-fixture", type=Path, required=True)
    parser.add_argument("--application-fixture", type=Path, required=True)
    parser.add_argument("--softmax-prepare", type=Path, required=True)
    parser.add_argument("--softmax-files", type=Path, required=True)
    parser.add_argument("--profiles-root", type=Path, required=True)
    parser.add_argument("--mxu1-q-matrix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    torch.set_num_threads(1)
    projection_raw = (args.projection_fixture / "manifest.json").read_bytes()
    application_raw = (args.application_fixture / "manifest.json").read_bytes()
    softmax_raw = args.softmax_prepare.read_bytes()
    projection, application, softmax = map(json.loads, (projection_raw, application_raw, softmax_raw))
    if (
        projection["application_input_fixture_sha256"] != sha(application_raw)
        or softmax["projection_fixture_sha256"] != sha(projection_raw)
        or softmax["application_fixture_sha256"] != sha(application_raw)
    ):
        raise ValueError("source fixtures differ")

    def projection_file(name: str, role: str) -> np.ndarray:
        return checked_file(args.projection_fixture, projection["rows"][name][role], "<f4")

    source_qkv = {short: projection_file(f"self_attn.{short}_proj", "source-output") for short in "qkv"}
    measured, measured_receipts = {}, {}
    for short in "qkv":
        measured[short], measured_receipts[short] = measured_projection(args.profiles_root, short, source_qkv[short])
    mxu1_receipt_raw = (args.mxu1_q_matrix / "matrix-body.json").read_bytes()
    mxu1_receipt = json.loads(mxu1_receipt_raw)
    mxu1_raw = (args.mxu1_q_matrix / "full-output-sample-00.bin").read_bytes()
    mxu1_repeat = (args.mxu1_q_matrix / "full-output-sample-01.bin").read_bytes()
    q_manifest = json.loads((args.profiles_root / "pi05-expert-q-real-operands-v1/manifest.json").read_bytes())
    if (
        mxu1_receipt["schema"] != "merlin.atlas_pi05_real_expert_q_mxu1_matrix.v1"
        or not mxu1_receipt["complete"]
        or mxu1_receipt["tiles_measured"] != 128
        or mxu1_receipt["source_shape"] != [50, 2048, 1024]
        or mxu1_receipt["model_revision"] != MODEL_REVISION
        or mxu1_receipt["memory_contract"]["curve_sha256"] != CURVE_SHA256
        or mxu1_receipt["memory_contract"]["numerics"] != "rtl"
        or not mxu1_receipt["same_physical_e4m3_input_bytes"]
        or not mxu1_receipt["compiled_timing_checked"]
        or mxu1_receipt["operand_manifest_sha256"] != measured_receipts["q"]["operand_manifest_sha256"]
        or mxu1_receipt["native_output_sha256"] != measured_receipts["q"]["physical_output_sha256"]
        or sha(mxu1_raw) != mxu1_receipt["mxu1_output_sha256"]
        or mxu1_raw != mxu1_repeat
    ):
        raise ValueError("measured MXU1 Q matrix differs")
    q_factor = 2.0 ** (q_manifest["activation_e8m0_code"] + q_manifest["weight_e8m0_code"] - 254)
    measured["q_mxu1"] = logical_output(mxu1_raw, 50, 2048) * q_factor
    measured_receipts["q_mxu1"] = {
        "matrix_receipt_sha256": sha(mxu1_receipt_raw),
        "physical_output_sha256": sha(mxu1_raw),
        "scaled_output_sha256": sha(measured["q_mxu1"].tobytes()),
        "model_cycles": mxu1_receipt["aggregate_model_cycles"],
        "source_error": error(measured["q_mxu1"], source_qkv["q"]),
        "same_physical_e4m3_input_bytes_as_q_mxu0": True,
        "semantic_mxu1_selected": False,
    }
    if not math.isclose(
        measured_receipts["q_mxu1"]["source_error"]["rms"],
        mxu1_receipt["mxu1_error_vs_source_f32"]["rms"],
        rel_tol=1e-6,
        abs_tol=1e-7,
    ):
        raise ValueError("measured MXU1 Q source error differs")

    def application_arg(index: int, dtype: str) -> torch.Tensor:
        return torch.from_numpy(checked_file(args.application_fixture, application["inputs"][index], dtype))

    hidden, positions = application_arg(12, "<f4"), application_arg(14, "<i8")
    prefix_k, prefix_v = application_arg(15, "<f4"), application_arg(16, "<f4")
    config = GemmaConfig(
        hidden_size=1024,
        intermediate_size=4096,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=256,
        num_hidden_layers=18,
        hidden_activation="gelu_pytorch_tanh",
        use_adarms=True,
        adarms_cond_dim=1024,
    )
    rotary = GemmaRotaryEmbedding(config)
    if sha(rotary.inv_freq.numpy().tobytes()) != application["inputs"][11]["sha256"]:
        raise ValueError("source rotary frequency differs")
    cosine, sine = rotary(hidden, positions)
    score_raw = (args.softmax_files / "source-scores-f32.bin").read_bytes()
    mask_raw = (args.softmax_files / "source-mask-f32.bin").read_bytes()
    for name, raw in (("source-scores-f32.bin", score_raw), ("source-mask-f32.bin", mask_raw)):
        record = softmax["files"][name]
        if len(raw) != record["bytes"] or sha(raw) != record["sha256"]:
            raise ValueError(f"captured {name} differs")
    source_scores = np.frombuffer(score_raw, dtype="<f4").reshape(1, 8, 50, 1018)
    mask = torch.from_numpy(np.frombuffer(mask_raw, dtype="<f4").reshape(1, 1, 50, 1018).copy())
    source_context = projection_file("self_attn.o_proj", "activation").reshape(1, 50, 2048)
    source_o = projection_file("self_attn.o_proj", "source-output")
    weight_record = application["inputs"][5]
    if weight_record["source_name"] != "self_attn.o_proj.weight":
        raise ValueError("source O weight differs")
    weight = application_arg(5, "<f4")

    def propagate(selected: frozenset[str], *, q_variant: str = "q") -> dict:
        inputs = {
            name: measured[q_variant if name == "q" else name] if name in selected else source_qkv[name]
            for name in "qkv"
        }
        q, k = apply_rotary_pos_emb(
            torch.from_numpy(inputs["q"].copy()).reshape(1, 50, 8, 256).transpose(1, 2),
            torch.from_numpy(inputs["k"].copy()).reshape(1, 50, 1, 256).transpose(1, 2),
            cosine,
            sine,
        )
        all_k = repeat_kv(torch.cat((prefix_k, k), dim=2), 8)
        all_v = repeat_kv(
            torch.cat((prefix_v, torch.from_numpy(inputs["v"].copy()).reshape(1, 50, 1, 256).transpose(1, 2)), dim=2),
            8,
        )
        scores = torch.matmul(q, all_k.transpose(2, 3)) * (1.0 / math.sqrt(256))
        probabilities = torch.softmax(scores + mask, -1)
        context = torch.matmul(probabilities, all_v).transpose(1, 2).reshape(50, 2048)
        o_output = torch.matmul(context, weight.T)
        return {
            "scores": scores.numpy(),
            "probabilities": probabilities.numpy(),
            "context": context.numpy(),
            "o_output": o_output.numpy(),
        }

    baseline = propagate(frozenset())
    if (
        baseline["scores"].tobytes() != source_scores.tobytes()
        or baseline["context"].tobytes() != source_context.tobytes()
        or baseline["o_output"].tobytes() != source_o.tobytes()
    ):
        raise ValueError("source attention reconstruction differs from capture")
    cases = []
    for label, selected, q_variant in (
        ("q", "q", "q"),
        ("k", "k", "q"),
        ("v", "v", "q"),
        ("qk", "qk", "q"),
        ("qv", "qv", "q"),
        ("kv", "kv", "q"),
        ("qkv", "qkv", "q"),
        ("q_mxu1", "q", "q_mxu1"),
        ("q_mxu1_kv", "qkv", "q_mxu1"),
    ):
        result = propagate(frozenset(selected), q_variant=q_variant)
        cases.append(
            {
                "measured_projections": label,
                "score_error": error(result["scores"], baseline["scores"]),
                "probability_error": error(result["probabilities"], baseline["probabilities"]),
                "context_error": error(result["context"], baseline["context"]),
                "o_output_error": error(result["o_output"], baseline["o_output"]),
                "finite": all(np.isfinite(value).all() for value in result.values()),
            }
        )
    if not all(case["finite"] for case in cases):
        raise ValueError("measured projection propagation contains nonfinite values")
    report = {
        "schema": "merlin.pi05_measured_qkv_source_attention_propagation.v2",
        "scope": (
            "measured_qkv_projection_outputs_through_source_f32_rotary_mask_softmax_pv_o; no downstream_device_run"
        ),
        "projection_fixture_sha256": sha(projection_raw),
        "application_fixture_sha256": sha(application_raw),
        "softmax_prepare_sha256": sha(softmax_raw),
        "source_score_sha256": sha(score_raw),
        "source_mask_sha256": sha(mask_raw),
        "source_context_sha256": sha(source_context.tobytes()),
        "source_o_output_sha256": sha(source_o.tobytes()),
        "measured_projection_receipts": measured_receipts,
        "source_output_rms": {
            name: float(np.sqrt(np.mean(value.astype(np.float64) ** 2))) for name, value in baseline.items()
        },
        "cases": cases,
        "downstream_ops_compiled_or_measured_with_these_qkv": False,
        "complete_attention_or_layer_executed": False,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "cases": len(cases),
                "qkv_mxu0_o_output_error_rms": cases[6]["o_output_error"]["rms"],
                "qkv_mxu1_o_output_error_rms": cases[-1]["o_output_error"]["rms"],
            }
        )
    )


if __name__ == "__main__":
    main()
