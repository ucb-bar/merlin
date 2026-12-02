#!/usr/bin/env python3
"""Pass measured score-scale output through the generated softmax host boundary."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def checked(root: Path, record: dict, name: str) -> bytes:
    raw = (root / name).read_bytes()
    if len(raw) != record["bytes"] or digest(raw) != record["sha256"]:
        raise ValueError(f"softmax source file differs: {name}")
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale-profile", type=Path, required=True)
    parser.add_argument("--scale-output-dir", type=Path, required=True)
    parser.add_argument("--score-assembly", type=Path, required=True)
    parser.add_argument("--source-prepare", type=Path, required=True)
    parser.add_argument("--source-prepare-files", type=Path, required=True)
    parser.add_argument("--generated-c", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out_dir.exists():
        parser.error("fresh output paths required")
    scale_raw = args.scale_profile.read_bytes()
    scale = json.loads(scale_raw)
    assembly_raw = args.score_assembly.read_bytes()
    assembly = json.loads(assembly_raw)
    source_raw = args.source_prepare.read_bytes()
    source = json.loads(source_raw)
    if (
        scale["schema"] != "atlas.real_pointwise_application_region_profile.v1"
        or scale["region"] != "region_116"
        or scale["shape"] != [400, 1018]
        or not scale["full_output_matches_independent_bf16_multiply"]
        or assembly["schema"] != "merlin.pi05_measured_attention_scores.v1"
        or scale["input0_sha256"] != assembly["score_sha256"]
        or scale["input1_sha256"] != assembly["scale_constant_sha256"]
        or source["schema"] != "merlin.atlas_pi05_expert_softmax_host_prepare_probe.v1"
        or not source["generated_host_prepare_accepted"]
        or source["scores_shape"] != [1, 8, 50, 1018]
    ):
        raise ValueError("measured score or source softmax provenance differs")
    samples = scale["samples"]
    if len(samples) < 2 or len({sample["output_sha256"] for sample in samples}) != 1:
        raise ValueError("repeated score scale output differs")
    output = (args.scale_output_dir / samples[0]["output_file"]).read_bytes()
    if len(output) != 407200 * 2 or digest(output) != samples[0]["output_sha256"]:
        raise ValueError("measured scale output bytes differ")
    codes = np.frombuffer(output, dtype="<u2")
    scores = (codes.astype("<u4") << 16).view("<f4").reshape(1, 8, 50, 1018)
    if not np.isfinite(scores).all():
        raise ValueError("measured scaled scores are not finite")
    mask_raw = checked(args.source_prepare_files, source["files"]["source-mask-f32.bin"], "source-mask-f32.bin")
    mask = np.frombuffer(mask_raw, dtype="<f4").reshape(1, 1, 50, 1018)
    source_score_raw = checked(
        args.source_prepare_files, source["files"]["source-scores-f32.bin"], "source-scores-f32.bin"
    )
    source_scores = np.frombuffer(source_score_raw, dtype="<f4").reshape(1, 8, 50, 1018)
    c_raw = args.generated_c.read_bytes()
    if digest(c_raw) != source["extracted_c_sha256"]:
        raise ValueError("generated softmax C differs from source-prepared boundary")
    args.out_dir.mkdir(parents=True)
    library_path = args.out_dir / "host_prepare.so"
    subprocess.run(
        ["cc", "-std=c11", "-O2", "-fPIC", "-shared", "-Werror", "-o", str(library_path), str(args.generated_c)],
        check=True,
        capture_output=True,
        text=True,
    )
    library = ctypes.CDLL(str(library_path.resolve()))
    library.probe.argtypes = [ctypes.c_void_p] * 4
    library.probe.restype = ctypes.c_int
    score_contiguous = np.ascontiguousarray(scores)
    mask_contiguous = np.ascontiguousarray(mask)
    encoded = np.zeros(407200 * 2, dtype=np.uint8)
    keep = np.zeros_like(encoded)
    if library.probe(
        score_contiguous.ctypes.data,
        mask_contiguous.ctypes.data,
        encoded.ctypes.data,
        keep.ctypes.data,
    ):
        raise ValueError("generated softmax C rejected measured scaled scores")
    allowed = np.broadcast_to(mask == 0, scores.shape).reshape(-1)
    encoded_bits = encoded.view("<u2")
    keep_bits = keep.view("<u2")
    if (
        not np.array_equal(encoded_bits[allowed], codes[allowed])
        or not np.all(encoded_bits[~allowed] == 0xC200)
        or not np.all(keep_bits[allowed] == 0x3F80)
        or not np.all(keep_bits[~allowed] == 0)
    ):
        raise ValueError("generated softmax C packing differs from measured scale output")
    torch.set_num_threads(1)
    original_probability = torch.softmax(
        torch.from_numpy(source_scores.copy()) + torch.from_numpy(mask.copy()), dim=-1, dtype=torch.float32
    ).numpy()
    measured_score_probability = torch.softmax(
        torch.from_numpy(scores.copy()) + torch.from_numpy(mask.copy()), dim=-1, dtype=torch.float32
    ).numpy()

    def error(actual, expected) -> dict:
        delta = actual.astype(np.float64) - expected.astype(np.float64)
        return {"rms": float(np.sqrt(np.mean(delta * delta))), "max_abs": float(np.max(np.abs(delta)))}

    files = {}
    for name, payload in (
        ("source-scores-f32.bin", score_contiguous.tobytes()),
        ("source-mask-f32.bin", mask_raw),
        ("encoded-scores-bf16.bin", encoded.tobytes()),
        ("encoded-keep-bf16.bin", keep.tobytes()),
    ):
        (args.out_dir / name).write_bytes(payload)
        files[name] = {"bytes": len(payload), "sha256": digest(payload)}
    receipt = {
        "schema": "merlin.atlas_pi05_measured_score_softmax_prepare.v1",
        "scope": "generated_region_117_host_packing_of_measured_region_116_output",
        "score_origin": "eight_measured_region_113_qk_outputs_then_measured_region_116_scale",
        "scale_profile_sha256": digest(scale_raw),
        "score_assembly_sha256": digest(assembly_raw),
        "source_prepare_sha256": digest(source_raw),
        "generated_host_c_sha256": digest(c_raw),
        "scores_shape": [1, 8, 50, 1018],
        "measured_scaled_score_sha256": digest(output),
        "score_error_vs_original_source_f32": error(scores, source_scores),
        "probability_proxy_error_vs_original_source_f32": error(measured_score_probability, original_probability),
        "generated_host_prepare_accepted": True,
        "checked_score_cells": 407200,
        "files": files,
        "device_region_113_executed": True,
        "device_region_116_executed": True,
        "device_region_117_executed": False,
        "composed_layer_executed": False,
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "prepared": 407200,
                "source_probability_proxy_rms": receipt["probability_proxy_error_vs_original_source_f32"]["rms"],
            }
        )
    )


if __name__ == "__main__":
    main()
