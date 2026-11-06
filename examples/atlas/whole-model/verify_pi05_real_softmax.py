#!/usr/bin/env python3
"""Verify real π₀.₅ softmax bytes against generated C packing and source math."""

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


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def function(source: str, name: str) -> str:
    start = source.find(f"static void {name}(")
    require(start >= 0, f"generated C function missing: {name}")
    opened = source.index("{", start)
    depth = 0
    for index in range(opened, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start : index + 1]
    raise ValueError(f"generated C function incomplete: {name}")


def error(actual: np.ndarray, expected: np.ndarray) -> dict:
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    return {"rms": float(np.sqrt(np.mean(delta * delta))), "max_abs": float(np.max(np.abs(delta)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-prepare", type=Path, required=True)
    parser.add_argument("--host-prepare-files", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--logical-output", type=Path, required=True)
    parser.add_argument("--physical-output", type=Path, required=True)
    parser.add_argument("--repeat-profile", type=Path, required=True)
    parser.add_argument("--repeat-output", type=Path, required=True)
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--combined-c", type=Path, required=True)
    parser.add_argument("--host-c", type=Path, help="generated host admission C for measured-score inputs")
    parser.add_argument("--original-source-prepare", type=Path)
    parser.add_argument("--original-source-prepare-files", type=Path)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.work_dir.exists():
        parser.error("fresh output paths required")
    torch.set_num_threads(1)
    host_raw, profile_raw = args.host_prepare.read_bytes(), args.profile.read_bytes()
    host, profile = json.loads(host_raw), json.loads(profile_raw)
    repeat = json.loads(args.repeat_profile.read_text())
    combined_raw = args.combined_c.read_bytes()
    source = combined_raw.decode()
    program = (args.compiled / "program.bin").read_bytes()
    execution_raw = (args.compiled / "execution_plan.json").read_bytes()
    execution = json.loads(execution_raw)
    measured_score_input = host["schema"] == "merlin.atlas_pi05_measured_score_softmax_prepare.v1"
    require(
        host["schema"]
        in (
            "merlin.atlas_pi05_expert_softmax_host_prepare_probe.v1",
            "merlin.atlas_pi05_measured_score_softmax_prepare.v1",
        ),
        "host receipt differs",
    )
    require(profile["schema"] == "merlin.atlas_pi05_expert_real_softmax_profile.v1", "profile schema differs")
    require(profile["host_prepare_sha256"] == sha(host_raw), "host receipt binding differs")
    if measured_score_input:
        require(
            args.host_c is not None
            and args.original_source_prepare is not None
            and args.original_source_prepare_files is not None
            and host["generated_host_c_sha256"] == sha(args.host_c.read_bytes()),
            "measured-score generated host admission differs",
        )
    else:
        require(host["combined_c_sha256"] == sha(combined_raw), "combined C differs")
    require(profile["program_sha256"] == sha(program), "compiled program differs")
    require(profile["execution_plan_sha256"] == sha(execution_raw), "compiled plan differs")
    require(profile["model_revision"] == "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5", "model revision differs")
    require(profile["memory_backend"] == "CurveMemoryBackend", "memory backend differs")
    require(
        profile["memory_curve_sha256"] == "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
        and profile["numerics"] == "rtl",
        "memory or numeric mode differs",
    )
    require(execution["shape"] == [400, 1018] and execution["groups"] == 13, "row-loop shape differs")
    require(profile["score_shape"] == [1, 8, 50, 1018], "source score shape differs")
    files = {}
    for name, record in host["files"].items():
        payload = (args.host_prepare_files / name).read_bytes()
        require(len(payload) == record["bytes"] and sha(payload) == record["sha256"], f"host file differs: {name}")
        files[name] = payload
    require(
        set(files)
        == {"source-scores-f32.bin", "source-mask-f32.bin", "encoded-scores-bf16.bin", "encoded-keep-bf16.bin"},
        "host file set differs",
    )
    scores = np.frombuffer(files["source-scores-f32.bin"], dtype="<f4").reshape(1, 8, 50, 1018)
    mask = np.frombuffer(files["source-mask-f32.bin"], dtype="<f4").reshape(1, 1, 50, 1018)
    encoded = np.frombuffer(files["encoded-scores-bf16.bin"], dtype="<u2").reshape(400, 1018)
    keep = np.frombuffer(files["encoded-keep-bf16.bin"], dtype="<u2").reshape(400, 1018)
    names = ("region_117_pack_row_tile", "region_117_pack_keep_tile", "region_117_scatter_row_tile")
    excerpt = "\n\n".join(function(source, name) for name in names)
    require("physical+(c/16u)*1024u+(row*16u+c%16u)*2u" in source, "C physical tile mapping changed")
    harness = (
        "#include <stddef.h>\n#include <stdint.h>\n"
        + excerpt
        + "\nvoid pack_score(uint8_t *o,const uint8_t *s,size_t r,size_t c){region_117_pack_row_tile(o,s,r,c);}\n"
        + "void pack_keep(uint8_t *o,const uint8_t *s,size_t r,size_t c){region_117_pack_keep_tile(o,s,r,c);}\n"
        + "void scatter(uint8_t *o,const uint8_t *t,size_t r,size_t c){region_117_scatter_row_tile(o,t,r,c);}\n"
    )
    args.work_dir.mkdir(parents=True)
    harness_c, harness_so = args.work_dir / "packing.c", args.work_dir / "packing.so"
    harness_c.write_text(harness)
    subprocess.run(
        ["cc", "-std=c11", "-O2", "-fPIC", "-shared", "-Werror", "-o", str(harness_so), str(harness_c)], check=True
    )
    library = ctypes.CDLL(str(harness_so.resolve()))
    for name in ("pack_score", "pack_keep", "scatter"):
        getattr(library, name).argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    base = execution["readonly_base"] - 64
    end = execution["output_base"] + 13 * execution["output_stride_bytes"] + 64
    initial = bytearray((index * 13 + 71) % 256 for index in range(end - base))
    logical_tile = np.empty(2048, dtype=np.uint8)
    for group in range(13):
        for col in range(32):
            for kind, source_array, offset in (
                ("pack_score", encoded, 0),
                ("pack_keep", keep, 65536),
            ):
                getattr(library, kind)(logical_tile.ctypes.data, source_array.ctypes.data, group * 32, col)
                physical = logical_tile.view("<u2").reshape(32, 2, 16).transpose(1, 0, 2).copy().tobytes()
                address = execution["readonly_base"] + group * execution["readonly_stride_bytes"] + col * 2048 + offset
                initial[address - base : address - base + 2048] = physical
    require(profile["input_image_bytes"] == len(initial), "staged input size differs")
    require(profile["input_image_sha256"] == sha(initial), "generated C packed inputs differ from model image")
    physical = args.physical_output.read_bytes()
    logical = args.logical_output.read_bytes()
    require(len(physical) == 13 * 32 * 2048 == profile["output_physical_bytes"], "physical output size differs")
    require(sha(physical) == profile["output_physical_sha256"], "physical output hash differs")
    require(len(logical) == 400 * 1018 * 2 == profile["output_bytes"], "logical output size differs")
    require(sha(logical) == profile["output_sha256"], "logical output hash differs")
    scattered = np.zeros(400 * 1018 * 2, dtype=np.uint8)
    for group in range(13):
        for col in range(32):
            tile = np.frombuffer(physical, dtype="<u2", count=1024, offset=(group * 32 + col) * 2048)
            logical_tile = np.ascontiguousarray(tile.reshape(2, 32, 16).transpose(1, 0, 2)).reshape(-1).view(np.uint8)
            library.scatter(scattered.ctypes.data, logical_tile.ctypes.data, group * 32, col)
    require(scattered.tobytes() == logical, "generated C output scatter differs from saved logical output")
    actual = (np.frombuffer(logical, dtype="<u2").astype("<u4") << 16).view("<f4").reshape(1, 8, 50, 1018)
    require(np.isfinite(actual).all(), "device probabilities are nonfinite")
    allowed = np.broadcast_to(mask == 0, actual.shape)
    require(np.count_nonzero(actual[~allowed]) == 0, "masked device probability is nonzero")
    source_probs = torch.softmax(
        torch.from_numpy(scores.copy()) + torch.from_numpy(mask.copy()), dim=-1, dtype=torch.float32
    ).numpy()
    rounded = torch.from_numpy(scores.copy()).to(torch.bfloat16).float()
    rounded_probs = torch.softmax(
        rounded.masked_fill(torch.from_numpy(mask.copy()) != 0, float("-inf")), dim=-1
    ).numpy()
    source_error = error(actual, source_probs)
    proxy_error = error(actual, rounded_probs)
    require(
        all(
            math.isclose(source_error[key], profile["error_vs_source_f32"][key], rel_tol=1e-8, abs_tol=1e-8)
            for key in source_error
        )
        and all(
            math.isclose(proxy_error[key], profile["error_vs_bf16_score_proxy"][key], rel_tol=1e-8, abs_tol=1e-8)
            for key in proxy_error
        ),
        "model error differs from saved output",
    )
    row_sums = actual.sum(axis=-1)
    source_row_sums = source_probs.sum(axis=-1)
    per_row_error = np.sqrt(np.mean((actual.astype(np.float64) - source_probs.astype(np.float64)) ** 2, axis=-1))
    observed_range = [float(row_sums.min()), float(row_sums.max())]
    require(np.allclose(observed_range, profile["output_row_sums_range"], rtol=0, atol=1e-7), "row sums differ")
    require(repeat["program_sha256"] == profile["program_sha256"], "repeated program differs")
    require(repeat["input_image_sha256"] == profile["input_image_sha256"], "repeated input image differs")
    require(repeat["output_sha256"] == profile["output_sha256"], "repeated output hash differs")
    require(repeat["device_model_cycles"] == profile["device_model_cycles"], "repeated model cycles differ")
    require(sha(args.repeat_output.read_bytes()) == profile["output_sha256"], "repeated output bytes differ")
    original_source_error = None
    original_source_row_error = None
    worst_original_source_cell = None
    if measured_score_input:
        original_raw = args.original_source_prepare.read_bytes()
        original = json.loads(original_raw)
        require(host["source_prepare_sha256"] == sha(original_raw), "original source receipt differs")
        original_score_file = args.original_source_prepare_files / "source-scores-f32.bin"
        original_score_raw = original_score_file.read_bytes()
        require(
            len(original_score_raw) == original["files"]["source-scores-f32.bin"]["bytes"]
            and sha(original_score_raw) == original["files"]["source-scores-f32.bin"]["sha256"]
            and sha((args.original_source_prepare_files / "source-mask-f32.bin").read_bytes())
            == host["files"]["source-mask-f32.bin"]["sha256"],
            "original source scores or mask differ",
        )
        original_scores = np.frombuffer(original_score_raw, dtype="<f4").reshape(1, 8, 50, 1018)
        original_probs = torch.softmax(
            torch.from_numpy(original_scores.copy()) + torch.from_numpy(mask.copy()), dim=-1, dtype=torch.float32
        ).numpy()
        original_source_error = error(actual, original_probs)
        original_source_row_error = np.sqrt(
            np.mean((actual.astype(np.float64) - original_probs.astype(np.float64)) ** 2, axis=-1)
        )
        worst = np.unravel_index(np.abs(actual - original_probs).argmax(), actual.shape)
        worst_original_source_cell = {
            "index": list(map(int, worst)),
            "device_probability": float(actual[worst]),
            "source_probability": float(original_probs[worst]),
            "measured_scaled_score": float(scores[worst]),
            "source_scaled_score": float(original_scores[worst]),
        }
    receipt = {
        "schema": "merlin.atlas_pi05_expert_real_softmax_verification.v1",
        "profile_sha256": sha(profile_raw),
        "repeat_profile_sha256": sha(args.repeat_profile.read_bytes()),
        "host_prepare_sha256": sha(host_raw),
        "generated_c_packing_sha256": sha(harness_c.read_bytes()),
        "generated_c_packed_input_matches_model_image": True,
        "generated_c_scattered_output_matches_saved_output": True,
        "repeated_cold_run_matches_cycles_and_output": True,
        "checked_output_cells": int(actual.size),
        "masked_nonzero_cells": 0,
        "model_row_sum_range": observed_range,
        "model_row_sum_mean": float(row_sums.mean()),
        "model_row_sums": [float(value) for value in row_sums.reshape(-1)],
        "source_row_sums": [float(value) for value in source_row_sums.reshape(-1)],
        "per_row_source_error_rms": [float(value) for value in per_row_error.reshape(-1)],
        "rows_with_sum_above_1_05": int(np.count_nonzero(row_sums > 1.05)),
        "model_vs_source_f32": source_error,
        "model_vs_bf16_score_proxy": proxy_error,
        "model_vs_original_source_f32": original_source_error,
        "worst_original_source_cell": worst_original_source_cell,
        "per_row_original_source_error_rms": (
            [float(value) for value in original_source_row_error.reshape(-1)]
            if original_source_row_error is not None
            else None
        ),
        "score_origin": profile.get("score_origin"),
        "rtl_timing_measured": False,
        "composed_layer_executed": False,
    }
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "cycles": profile["device_model_cycles"],
                "row_sums": observed_range,
                "source_rms_error": source_error["rms"],
            }
        )
    )


if __name__ == "__main__":
    main()
