#!/usr/bin/env python3
"""Check generated finite-mask host packing on source π₀.₅ expert scores.

This executes only the generated C admission/packing functions for region 117.
It does not dispatch the device region or execute the composed layer.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers.models.gemma.configuration_gemma import GemmaConfig
from transformers.models.gemma.modeling_gemma import GemmaRotaryEmbedding, apply_rotary_pos_emb, repeat_kv


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def checked_file(root: Path, record: dict, dtype: str) -> np.ndarray:
    raw = (root / record["filename"]).read_bytes()
    if len(raw) != record["bytes"] or sha(raw) != record["sha256"]:
        raise ValueError(f"source fixture changed: {record['filename']}")
    return np.frombuffer(raw, dtype=dtype).copy().reshape(record["shape"])


def c_function(source: str, name: str) -> str:
    start = source.find(f"static int {name}(")
    if start < 0:
        start = source.find(f"static size_t {name}(")
    if start < 0:
        raise ValueError(f"generated function missing: {name}")
    opened = source.index("{", start)
    depth = 0
    for index in range(opened, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start : index + 1]
    raise ValueError(f"generated function incomplete: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection-fixture", type=Path, required=True)
    parser.add_argument("--application-fixture", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--combined-c", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out_dir.exists():
        parser.error("fresh output paths required")
    torch.set_num_threads(1)
    source_raw = args.source_report.read_bytes()
    report = json.loads(source_raw)
    projection_raw = (args.projection_fixture / "manifest.json").read_bytes()
    projection = json.loads(projection_raw)
    application_raw = (args.application_fixture / "manifest.json").read_bytes()
    application = json.loads(application_raw)
    if (
        projection["schema"] != "merlin.atlas_pi05_expert_projection_source_fixture.v1"
        or projection["source_report_sha256"] != sha(source_raw)
        or projection["application_input_fixture_sha256"] != sha(application_raw)
        or application["schema"] != "merlin.atlas_pi05_expert_application_input_fixture.v1"
        or application["source_output_sha256"] != report["output_sha256"]
    ):
        raise ValueError("source fixture binding differs")
    rows = projection["rows"]
    q = torch.from_numpy(checked_file(args.projection_fixture, rows["self_attn.q_proj"]["source-output"], "<f4"))
    k = torch.from_numpy(checked_file(args.projection_fixture, rows["self_attn.k_proj"]["source-output"], "<f4"))

    def arg(index: int, dtype: str) -> torch.Tensor:
        record = application["inputs"][index]
        if record["index"] != index or record["filename"] != f"arg{index:02d}.bin":
            raise ValueError(f"application arg{index} differs")
        return torch.from_numpy(checked_file(args.application_fixture, record, dtype))

    hidden, mask, positions, prefix = arg(12, "<f4"), arg(13, "<f4"), arg(14, "<i8"), arg(15, "<f4")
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
        raise ValueError("source rotary frequencies differ")
    cos, sin = rotary(hidden, positions)
    q, k = apply_rotary_pos_emb(
        q.reshape(1, 50, 8, 256).transpose(1, 2), k.reshape(1, 50, 1, 256).transpose(1, 2), cos, sin
    )
    all_keys = repeat_kv(torch.cat((prefix, k), dim=2), 8)
    scores = (torch.matmul(q, all_keys.transpose(2, 3)) * (1 / math.sqrt(256))).contiguous()
    if list(scores.shape) != [1, 8, 50, 1018] or list(mask.shape) != [1, 1, 50, 1018]:
        raise ValueError("source attention shapes differ")
    score_range = [float(scores.min()), float(scores.max())]
    rounded = scores.to(torch.bfloat16).float()
    rounding_max = float((scores - rounded).abs().max())
    source_probs = torch.softmax(scores + mask, dim=-1, dtype=torch.float32)
    rounded_probs = torch.softmax(rounded.masked_fill(mask != 0, float("-inf")), dim=-1)
    probability_max = float((source_probs - rounded_probs).abs().max())
    probability_rms = float((source_probs - rounded_probs).square().mean().sqrt())
    if (
        score_range != report["source_score_range_f32"]
        or rounding_max != report["bf16_score_rounding_max_abs"]
        or probability_max != report["bf16_score_rounding_softmax_proxy_max_abs"]
        or probability_rms != report["bf16_score_rounding_softmax_proxy_rms"]
    ):
        raise ValueError("reconstructed source attention differs")
    source_c_raw = args.combined_c.read_bytes()
    source_c = source_c_raw.decode()
    names = ("region_117_masked_encode", "region_117_masked_mask_index", "region_117_masked_prepare")
    extracted = "\n\n".join(c_function(source_c, name) for name in names)
    if "bits!=0u && bits!=0xff333332u" not in extracted or "row<400u" not in extracted:
        raise ValueError("generated finite-mask admission changed")
    harness = (
        "#include <float.h>\n#include <stddef.h>\n#include <stdint.h>\n"
        + extracted
        + "\nint probe(const float *s,const float *m,uint8_t *e,uint8_t *k) {"
        "return region_117_masked_prepare(s,m,e,k);}\n"
    )
    args.out_dir.mkdir(parents=True)
    c_path = args.out_dir / "region_117_softmax_prepare.c"
    so_path = args.out_dir / "region_117_softmax_prepare.so"
    c_path.write_text(harness)
    subprocess.run(
        ["cc", "-std=c11", "-O2", "-fPIC", "-shared", "-Werror", "-o", str(so_path), str(c_path)], check=True
    )
    library = ctypes.CDLL(str(so_path.resolve()))
    library.probe.argtypes = [ctypes.c_void_p] * 4
    library.probe.restype = ctypes.c_int
    score_array = np.ascontiguousarray(scores.numpy(), dtype="<f4")
    mask_array = np.ascontiguousarray(mask.numpy(), dtype="<f4")
    encoded = np.zeros(score_array.size * 2, dtype=np.uint8)
    keep = np.zeros_like(encoded)

    def run(s: np.ndarray, m: np.ndarray) -> int:
        return library.probe(s.ctypes.data, m.ctypes.data, encoded.ctypes.data, keep.ctypes.data)

    if run(score_array, mask_array) != 0:
        raise ValueError("generated host admission rejected source scores or mask")
    allowed = np.broadcast_to(mask_array == 0, score_array.shape).reshape(-1)
    codes = encoded.view("<u2")
    expected = scores.to(torch.bfloat16).view(torch.int16).numpy().view("<u2").reshape(-1)
    if not np.array_equal(codes[allowed], expected[allowed]) or not np.all(codes[~allowed] == 0xC200):
        raise ValueError("generated score packing differs from BF16 source reference")
    if not np.all(keep.view("<u2")[allowed] == 0x3F80) or not np.all(keep.view("<u2")[~allowed] == 0):
        raise ValueError("generated keep packing differs")
    encoded_hash, keep_hash = sha(encoded.tobytes()), sha(keep.tobytes())
    invalid_mask = mask_array.copy()
    invalid_mask.reshape(-1)[0] = 1.0
    empty_row = mask_array.copy()
    empty_row.reshape(-1)[:1018] = np.float32(-2.3819763e38)
    nan_scores = score_array.copy()
    nan_scores.reshape(-1)[0] = np.nan
    rejected = {
        "invalid_mask_value": run(score_array, invalid_mask) != 0,
        "fully_excluded_row": run(score_array, empty_row) != 0,
        "nan_score": run(nan_scores, mask_array) != 0,
    }
    if not all(rejected.values()):
        raise ValueError("generated host admission accepted invalid input")
    if sha(encoded.tobytes()) != encoded_hash or sha(keep.tobytes()) != keep_hash:
        raise ValueError("rejected input modified a successful packing result")
    files = {}
    for filename, payload in (
        ("source-scores-f32.bin", score_array.tobytes()),
        ("source-mask-f32.bin", mask_array.tobytes()),
        ("encoded-scores-bf16.bin", encoded.tobytes()),
        ("encoded-keep-bf16.bin", keep.tobytes()),
    ):
        (args.out_dir / filename).write_bytes(payload)
        files[filename] = {"bytes": len(payload), "sha256": sha(payload)}
    receipt = {
        "schema": "merlin.atlas_pi05_expert_softmax_host_prepare_probe.v1",
        "scope": "generated_region_117_host_admission_and_bf16_packing_only",
        "source_report_sha256": sha(source_raw),
        "projection_fixture_sha256": sha(projection_raw),
        "application_fixture_sha256": sha(application_raw),
        "combined_c_sha256": sha(source_c_raw),
        "extracted_c_sha256": sha(c_path.read_bytes()),
        "scores_shape": list(score_array.shape),
        "score_range_f32": score_range,
        "source_mask_codes": [f"0x{code:08x}" for code in sorted(np.unique(mask_array.view("<u4")))],
        "allowed_per_row": sorted(int(value) for value in np.unique((mask_array == 0).sum(axis=-1))),
        "source_bf16_score_rounding_max_abs": rounding_max,
        "source_vs_bf16_masked_softmax_proxy_max_abs": probability_max,
        "source_vs_bf16_masked_softmax_proxy_rms": probability_rms,
        "generated_host_prepare_accepted": True,
        "encoded_scores_sha256": encoded_hash,
        "encoded_keep_sha256": keep_hash,
        "files": files,
        "checked_score_cells": int(score_array.size),
        "rejected_mutations": rejected,
        "device_region_executed": False,
        "composed_layer_executed": False,
        "rtl_executed": False,
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"accepted": True, "score_cells": score_array.size, "rejected_mutations": rejected}))


if __name__ == "__main__":
    main()
