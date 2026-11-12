#!/usr/bin/env python3
"""Stage real π₀.₅ expert Q·Kᵀ operands for the compiled score GEMM.

Each of the eight heads is an independent 50×1018×256 matrix contraction.
The source Q/K projections and prefix KV come from a seeded public checkpoint
layer. The selected E4M3 conversion has explicit zero E8M0 exponents; this
fixture does not qualify that scale choice for a full model.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from probe_pi05_expert_softmax_prepare import checked_file
from transformers.models.gemma.configuration_gemma import GemmaConfig
from transformers.models.gemma.modeling_gemma import GemmaRotaryEmbedding, apply_rotary_pos_emb, repeat_kv

from merlin.runtime.fp8_formats import codes_to_f32
from merlin.semantic_compiler.precision_values import FloatBoundarySpec


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def generated_host_encoder(c_source: Path, temporary_parent: Path, *, region_name="region_113"):
    """Compile the selected application's source boundary as a small host oracle."""
    temporary = tempfile.TemporaryDirectory(prefix="pi05-score-host-", dir=temporary_parent)
    root = Path(temporary.name)
    harness = root / "encoder.c"
    library = root / "encoder.so"
    harness.write_text(
        f'#include "{c_source.resolve()}"\n'
        '__attribute__((visibility("default"))) int encode_q(const float *source, uint8_t *output) '
        f"{{ return {region_name}_encode_source_0(source, output); }}\n"
        '__attribute__((visibility("default"))) int encode_k(const float *source, uint8_t *output) '
        f"{{ return {region_name}_encode_source_1(source, output); }}\n"
    )
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-fPIC",
            "-shared",
            "-fvisibility=hidden",
            "-ffunction-sections",
            "-fdata-sections",
            "-Wl,--gc-sections",
            "-I",
            str(c_source.parent),
            str(harness),
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    compiled = ctypes.CDLL(str(library))
    for name in ("encode_q", "encode_k"):
        function = getattr(compiled, name)
        function.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8)]
        function.restype = ctypes.c_int
    return temporary, compiled


def checked_host_encode(function, source: np.ndarray, expected: np.ndarray) -> None:
    encoded = np.empty(expected.shape, dtype=np.uint8)
    status = function(
        source.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        encoded.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    if status != 0 or not np.array_equal(encoded, expected):
        raise ValueError("generated C input conversion differs from selected E4M3 fixture")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection-fixture", type=Path, required=True)
    parser.add_argument("--application-fixture", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--softmax-prepare", type=Path, required=True)
    parser.add_argument("--softmax-prepare-files", type=Path, required=True)
    parser.add_argument("--compiled-application", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists() or args.out.exists():
        parser.error("fresh output paths required")
    torch.set_num_threads(1)
    source_raw = args.source_report.read_bytes()
    projection_raw = (args.projection_fixture / "manifest.json").read_bytes()
    application_raw = (args.application_fixture / "manifest.json").read_bytes()
    softmax_raw = args.softmax_prepare.read_bytes()
    source, projection, application, softmax = map(
        json.loads, (source_raw, projection_raw, application_raw, softmax_raw)
    )
    if (
        projection["source_report_sha256"] != sha(source_raw)
        or projection["application_input_fixture_sha256"] != sha(application_raw)
        or softmax["source_report_sha256"] != sha(source_raw)
        or softmax["projection_fixture_sha256"] != sha(projection_raw)
        or softmax["application_fixture_sha256"] != sha(application_raw)
    ):
        raise ValueError("source fixture binding differs")
    app_manifest_raw = (args.compiled_application / "manifest.json").read_bytes()
    app_manifest = json.loads(app_manifest_raw)
    region = next(row for row in app_manifest["regions"] if row["id"] == "region_113")
    if region["description"]["kind"] != "contraction" or region["placement"] != "accelerator":
        raise ValueError("compiled attention score region differs")
    conversion = region["description"]["precision_plan"]["inputs"]
    spec_record = conversion[0]["matrix_conversion"]["conversion_spec"]
    if conversion[1]["matrix_conversion"]["conversion_spec"] != spec_record:
        raise ValueError("score GEMM operands select different E4M3 boundaries")
    spec = FloatBoundarySpec(
        spec_record["policy"],
        spec_record["format"],
        spec_record["direction"],
        max_normal_exponent_code=spec_record["max_normal_exponent_code"],
        flush_below_normal=spec_record["flush_below_normal"],
        admitted_code_ranges=tuple(map(tuple, spec_record["admitted_code_ranges"])),
        canonicalize_negative_zero=spec_record["canonicalize_negative_zero"],
    )
    if spec.record() != spec_record:
        raise ValueError("selected E4M3 boundary could not be reconstructed")
    q = torch.from_numpy(
        checked_file(args.projection_fixture, projection["rows"]["self_attn.q_proj"]["source-output"], "<f4")
    )
    k = torch.from_numpy(
        checked_file(args.projection_fixture, projection["rows"]["self_attn.k_proj"]["source-output"], "<f4")
    )

    def arg(index: int, dtype: str) -> torch.Tensor:
        record = application["inputs"][index]
        if record["index"] != index or record["filename"] != f"arg{index:02d}.bin":
            raise ValueError(f"application input {index} differs")
        return torch.from_numpy(checked_file(args.application_fixture, record, dtype))

    hidden, positions, prefix = arg(12, "<f4"), arg(14, "<i8"), arg(15, "<f4")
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
    q, k = apply_rotary_pos_emb(
        q.reshape(1, 50, 8, 256).transpose(1, 2),
        k.reshape(1, 50, 1, 256).transpose(1, 2),
        cosine,
        sine,
    )
    all_keys = repeat_kv(torch.cat((prefix, k), dim=2), 8)
    scores = torch.matmul(q, all_keys.transpose(2, 3)).contiguous()
    source_scores = (scores * (1 / math.sqrt(256))).contiguous().numpy().astype("<f4", copy=False)
    recorded = checked_file(
        args.softmax_prepare_files,
        {"filename": "source-scores-f32.bin", **softmax["files"]["source-scores-f32.bin"], "shape": [1, 8, 50, 1018]},
        "<f4",
    )
    if source_scores.tobytes() != recorded.tobytes():
        raise ValueError("score GEMM reconstruction differs from authenticated source softmax scores")
    if list(scores.shape) != [1, 8, 50, 1018] or list(all_keys.shape) != [1, 8, 1018, 256]:
        raise ValueError("attention score shape differs")
    program = (args.compiled_application / "segments/region_113/program.bin").read_bytes()
    selected_region = next(item for item in app_manifest["segments"] if item["path"] == "segments/region_113")
    if sha(program) != selected_region["binary_sha256"]:
        raise ValueError("attention score program differs from application")
    c_source = args.compiled_application / "c-package/regions/region_113/region_113_batch.c"
    c_source_hash = sha(c_source.read_bytes())
    temporary, host_encoder = generated_host_encoder(c_source, args.out_dir.parent)
    args.out_dir.mkdir(parents=True)
    heads = []
    try:
        for head in range(8):
            folder = args.out_dir / f"head-{head:02d}"
            folder.mkdir()
            a = np.ascontiguousarray(q[0, head].numpy(), dtype="<f4")
            w = np.ascontiguousarray(all_keys[0, head].numpy(), dtype="<f4")
            a_code, w_code = spec.encode(a), spec.encode(w)
            checked_host_encode(host_encoder.encode_q, a, a_code)
            checked_host_encode(host_encoder.encode_k, np.ascontiguousarray(w.T, dtype="<f4"), w_code)
            decoded_a = codes_to_f32(a_code, "fp8_e4m3")
            decoded_w = codes_to_f32(w_code, "fp8_e4m3")
            format_score = torch.matmul(torch.from_numpy(decoded_a), torch.from_numpy(decoded_w.T.copy())).numpy()
            source_score = np.ascontiguousarray(scores[0, head].numpy(), dtype="<f4")
            payloads = {
                "activation-e4m3.bin": a_code.tobytes(),
                "weight-e4m3.bin": w_code.tobytes(),
                "source-output-f32.bin": source_score.tobytes(),
                "format-output-f32.bin": np.ascontiguousarray(format_score, dtype="<f4").tobytes(),
            }
            files = {}
            for name, payload in payloads.items():
                (folder / name).write_bytes(payload)
                files[name] = {"filename": name, "bytes": len(payload), "sha256": sha(payload)}
            manifest = {
                "schema": "merlin.atlas_real_matrix_operands.v1",
                "scope": f"pi05_expert_layer_0_attention_score_head_{head}",
                "operand_kind": "seeded_public_pi05_expert_rotary_q_and_prefix_extended_k_e4m3; scale_zero_diagnostic",
                "scale_contract": "E8M0 code 127 for each operand; no dynamic scale; zero bias",
                "matrix_shape": [50, 1018, 256],
                "activation_e8m0_code": 127,
                "weight_e8m0_code": 127,
                "head_index": head,
                "program_sha256": sha(program),
                "source_report_sha256": sha(source_raw),
                "softmax_prepare_sha256": sha(softmax_raw),
                "application_manifest_sha256": sha(app_manifest_raw),
                "input_conversion_spec": spec_record,
                "files": files,
            }
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            heads.append(
                {"head": head, "manifest_sha256": sha((folder / "manifest.json").read_bytes()), "files": files}
            )
    finally:
        temporary.cleanup()
    receipt = {
        "schema": "merlin.atlas_pi05_attention_score_operands.v1",
        "scope": "eight_source_derived_attention_score_matrices_one_expert_layer",
        "source_report_sha256": sha(source_raw),
        "softmax_prepare_sha256": sha(softmax_raw),
        "application_manifest_sha256": sha(app_manifest_raw),
        "program_sha256": sha(program),
        "generated_host_c_sha256": c_source_hash,
        "generated_host_c_input_conversion_checked_heads": 8,
        "source_score_sha256": sha(recorded.tobytes()),
        "matrix_shape_each_head": [50, 1018, 256],
        "heads": heads,
        "device_execution": False,
        "composed_attention_executed": False,
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"heads": len(heads), "shape": receipt["matrix_shape_each_head"]}))


if __name__ == "__main__":
    main()
