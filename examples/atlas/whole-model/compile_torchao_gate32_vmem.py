#!/usr/bin/env python3
"""Bridge one source-derived TorchAO Linear to a selected VMEM-only Atlas tile.

This is a deliberately pinned, one-site precision selection. The captured
TorchAO F32 matmul is the source reference. The target request selects MXU1
ordered BF16 accumulation and VPU BF16 output scaling. The emitted stream is
the reviewed VMEM-only machine template, bound by exact hashes and checked on
the pinned npu_model twice. No host numerical intermediate is part of runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch
from atlas_mlir_native.reference import mxu1_cap448_lane
from atlas_mlir_native.resident_graph import is_staged_mixed
from compile_smolvla_gate32_resident import resident_request
from compile_smolvla_gate32_torchao import checked_panel
from m2m.api import convert
from m2m.capture.atlas_torchao import AtlasE8M0Linear, atlas_fp8pack_tensor
from m2m.capture.torchao_pipeline import QuantizationConfig
from torch import nn

from merlin.semantic_compiler.rtl_fp8pack import rtl_fp8pack_codes

MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"
FIXTURE_SHA256 = "e4f2e6c5900f3ebb8a4a050f58f924511da6068935eb251cc120345548c39b6f"
CAPTURE_SHA256 = "b3c2a1fd3d8c5a5bc743697c6cd467400a3bc52b9b80ad5b434c608166393200"
MACHINE_SHA256 = "2cdf366b704dcdfd52733308695a5e9063e7e8b62dc83fb72ea379d01696842b"
PROGRAM_SHA256 = "87788057c060dcd31b9fa0ad0940e715da760502e483d127c96fd3116da6a65c"
SELECTION = "mxu1-ordered-bf16-vpu-scale-v1"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def source_panel(arrays: dict[str, np.ndarray], activation_code: int, weight_code: int):
    """Capture the exact one-Linear source and return its F32 reference output."""
    source = (
        torch.from_numpy(arrays["source_activation_bf16_words"].copy())
        .view(torch.bfloat16)
        .float()
    )
    weight = (
        torch.from_numpy(arrays["source_weight_bf16_words"].copy())
        .view(torch.bfloat16)
        .float()
    )
    model = nn.Linear(32, 32, bias=False).eval()
    with torch.no_grad():
        model.weight.copy_(weight)
    converted = convert(
        model,
        (source,),
        quantization=QuantizationConfig(
            scheme="atlas_e8m0_fp8_linear",
            extra_args={"scale_codes_by_module": {"": [activation_code, weight_code]}},
        ),
        backend="fx_importer",
        capture_trace=True,
    )
    if sha(converted.mlir_text.encode()) != CAPTURE_SHA256:
        raise ValueError(
            "TorchAO one-Linear Linalg topology differs from the reviewed source capture"
        )
    selected = AtlasE8M0Linear(model, activation_code, weight_code)
    activation_codes = (
        atlas_fp8pack_tensor(source, activation_code).view(torch.uint8).numpy()
    )
    weight_codes = selected.weight_fp8.view(torch.uint8).numpy()
    if not np.array_equal(activation_codes, arrays["activation_fp8"]):
        raise ValueError(
            "source TorchAO activation codes differ from the pinned gate32 fixture"
        )
    if not np.array_equal(weight_codes, arrays["weight_fp8"]):
        raise ValueError(
            "source TorchAO weight codes differ from the pinned gate32 fixture"
        )
    for original, code, expected in (
        (source.numpy(), activation_code, activation_codes),
        (weight.numpy(), weight_code, weight_codes),
    ):
        if not np.array_equal(
            rtl_fp8pack_codes(np.asarray(original, dtype=np.float32), code), expected
        ):
            raise ValueError(
                "TorchAO codes differ from Merlin's pinned RTL FP8Pack oracle"
            )
    with torch.no_grad():
        f32_output = selected(source).detach().numpy().copy()
    return converted.mlir_text, f32_output


def target_reference(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Independent finite-input MXU1 oracle followed by exact 2^-16 BF16 scale."""
    activation, weight = arrays["activation_fp8"], arrays["weight_fp8"]
    dot_words = np.array(
        [
            mxu1_cap448_lane(
                tuple(map(int, activation[row])), tuple(map(int, weight[col]))
            )
            for row in range(32)
            for col in range(32)
        ],
        dtype="<u2",
    ).reshape(32, 32)
    exponent = (dot_words >> 7) & 255
    if not np.all((exponent >= 17) & (exponent <= 254)):
        raise ValueError("MXU1 output falls outside exact BF16 2^-16 scale domain")
    scaled_words = (dot_words.astype(np.int32) - 0x800).astype("<u2")
    scaled_f32 = (
        torch.from_numpy(scaled_words.copy())
        .view(torch.bfloat16)
        .float()
        .numpy()
        .copy()
    )
    return scaled_words, scaled_f32


def emit_checked_machine(
    source: Path, atlas_bin: Path, out: Path
) -> tuple[bytes, dict]:
    raw = source.read_bytes()
    if sha(raw) != MACHINE_SHA256:
        raise ValueError(
            "VMEM machine template differs from the reviewed one-site route"
        )
    (out / "machine.mlir").write_bytes(raw)
    subprocess.run(
        [
            str(atlas_bin / "atlas-opt"),
            "--verify-atlas-machine-stream",
            str(out / "machine.mlir"),
            "-o",
            os.devnull,
        ],
        check=True,
    )
    words = subprocess.check_output(
        [str(atlas_bin / "atlas-emit"), str(out / "machine.mlir")], text=True
    ).splitlines()
    image = b"".join(struct.pack("<I", int(word, 16)) for word in words)
    if sha(image) != PROGRAM_SHA256 or not 0 < len(image) <= 65536:
        raise ValueError(
            "emitted VMEM program differs from the reviewed selected-variant image"
        )
    program = json.loads(
        subprocess.check_output(
            [
                str(atlas_bin / "atlas-emit"),
                "--program-json",
                str(out / "machine.mlir"),
            ],
            text=True,
        )
    )
    operations = [row["operation"] for row in program["instructions"]]
    if (
        any("dma" in operation for operation in operations)
        or operations.count("atlas.vpu_pack") != 1
        or operations.count("atlas.mxu_matmul") != 1
        or operations.count("atlas.vpu_binary") != 1
        or operations[-1] != "atlas.trap"
        or any(
            row["fields"].get("unit") != 1
            for row in program["instructions"]
            if row["operation"].startswith("atlas.mxu_")
        )
    ):
        raise ValueError(
            "VMEM program does not implement one pack, MXU1 dot, and VPU scale"
        )
    (out / "program.bin").write_bytes(image)
    (out / "program.json").write_text(
        json.dumps(program, indent=2, sort_keys=True) + "\n"
    )
    return image, program


def compile_selected(args: argparse.Namespace) -> dict:
    if args.selected_precision != SELECTION:
        raise ValueError(
            "the one-site bridge requires explicit MXU1 ordered-BF16 precision selection"
        )
    if args.out.exists():
        raise ValueError("output directory must be fresh")
    receipt, arrays = checked_panel(args.fixture, args.fixture_receipt)
    if (
        receipt["fixture_sha256"] != FIXTURE_SHA256
        or (receipt["activation_e8m0_code"], receipt["weight_e8m0_code"]) != (122, 116)
        or receipt["target_domain"] != "mxu0_capped"
    ):
        raise ValueError(
            "one-site bridge requires the pinned source-derived gate32 fixture"
        )
    capture, f32_output = source_panel(arrays, 122, 116)
    request = resident_request(arrays["weight_fp8"].tobytes(), 122, 116)
    if [node.op for node in request.nodes] != [
        "input",
        "constant",
        "constant",
        "pack_fp8",
        "matmul",
        "mul_bf16_zero",
    ]:
        raise ValueError("Merlin selected-precision request changed")
    if (
        request.node("dot").type.numerical_policy
        != "mxu1-model47-e4m3-cap448-anchor-bf16-seeded-ordered-v1"
    ):
        raise ValueError("Merlin request lost the selected MXU1 ordered-BF16 policy")
    if not is_staged_mixed(request):
        raise ValueError(
            "Atlas target no longer admits the selected Merlin pack-MXU1-scale graph"
        )
    constants = {
        binding.node_id: bytes.fromhex(binding.data_hex)
        for binding in request.constants
    }
    if constants != {
        "weight": arrays["weight_fp8"].tobytes(),
        "scale": bytes.fromhex("8037") * 1024,
    }:
        raise ValueError(
            "Merlin request constants differ from source FP8 weight or exact BF16 2^-16 scale"
        )
    output_words, output_f32 = target_reference(arrays)
    if not np.isfinite(f32_output).all() or not np.isfinite(output_f32).all():
        raise ValueError("source or selected target output is nonfinite")
    drift = np.abs(f32_output.astype(np.float64) - output_f32.astype(np.float64))
    args.out.mkdir(parents=True)
    (args.out / "captured-source.mlir").write_text(capture)
    (args.out / "merlin-request.json").write_text(
        json.dumps(request.record(), indent=2, sort_keys=True) + "\n"
    )
    source = Path(__file__).with_name("gate32_runtime_pack_mxu1_vmem.mlir")
    image, program = emit_checked_machine(source, args.atlas_bin, args.out)
    activation_raw = (
        arrays["source_activation_bf16_words"].astype("<u2", copy=False).tobytes()
    )
    weight_raw = arrays["weight_fp8"].tobytes()
    if len(activation_raw) != 2048 or len(weight_raw) != 1024:
        raise ValueError("one-site VMEM input byte counts changed")
    (args.out / "activation-bf16-rowmajor.bin").write_bytes(activation_raw)
    (args.out / "weight-fp8.bin").write_bytes(weight_raw)
    stage = {
        "activation": {
            "address": 0x1000,
            "bytes": len(activation_raw),
            "sha256": sha(activation_raw),
        },
        "weight": {
            "address": 0x1800,
            "bytes": len(weight_raw),
            "sha256": sha(weight_raw),
        },
        "output": {"address": 0x1C00, "bytes": 2048},
        "packed_activation": {"address": 0x2400, "bytes": 1024},
        "vmem_end_exclusive": 0x2800,
    }
    (args.out / "staging.json").write_text(
        json.dumps(stage, indent=2, sort_keys=True) + "\n"
    )
    model_receipt = args.out / "model-receipt.json"
    model_env = os.environ.copy()
    model_env["PYTHONPATH"] = os.pathsep.join(
        (str(args.model_root.resolve()), model_env.get("PYTHONPATH", ""))
    )
    subprocess.run(
        [
            str(args.model_python),
            str(Path(__file__).with_name("profile_gate32_vmem.py")),
            "--fixture-npz",
            str(args.fixture),
            "--fixture-receipt",
            str(args.fixture_receipt),
            "--atlas-source",
            str(args.atlas_source),
            "--atlas-bin",
            str(args.atlas_bin),
            "--model-root",
            str(args.model_root),
            "--model-git-dir",
            str(args.model_git_dir),
            "--model-revision",
            MODEL_REVISION,
            "--runtime-pack",
            "--mxu1",
            "--machine-mlir",
            str(args.out / "machine.mlir"),
            "--out",
            str(model_receipt),
        ],
        check=True,
        env=model_env,
    )
    model = json.loads(model_receipt.read_text())
    physical_output = (
        output_words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    )
    samples = model["samples"]
    if (
        model["model_source"]["revision"] != MODEL_REVISION
        or model["model_source"]["source_check"] != "complete_git_tree"
        or model["source_sha256"] != MACHINE_SHA256
        or model["program_sha256"] != sha(image)
        or model["fixture_sha256"] != FIXTURE_SHA256
        or model["requires_dram"] is not False
        or len(samples) != 2
        or samples[0] != samples[1]
        or any(
            sample["output_sha256"] != sha(physical_output)
            or sample["packed_activation_sha256"]
            != sha(arrays["activation_fp8"].tobytes())
            or sample["dma_bytes"] != 0
            or sample["instruction_csr_delta"] <= 0
            or sample["cycle_csr_delta"] <= 0
            or sample["unit_busy_cycles"]["MatrixExecutionUnitInner"] <= 0
            or sample["unit_busy_cycles"]["VectorExecutionUnit"] <= 0
            for sample in samples
        )
    ):
        raise ValueError(
            "pinned model run, memory guards, counters, or independent MXU1 output differs"
        )
    result = {
        "schema": "merlin.torchao_selected_gate32_vmem.v1",
        "status": "verified_selected_precision_on_pinned_model",
        "source_module": receipt["source_module"],
        "fixture_sha256": FIXTURE_SHA256,
        "captured_source_mlir_sha256": sha(capture.encode()),
        "merlin_request_digest": request.digest(),
        "precision_selection": {
            "name": SELECTION,
            "selection_source": "required_cli_parameter",
            "source": "TorchAO FP8-dequantized F32 linear",
            "target": request.node("dot").type.numerical_policy,
            "source_equivalent": False,
            "e8m0_codes": [122, 116],
            "torchao_fp8_bytes_equal_rtl_pack": True,
            "activation_fp8_sha256": sha(arrays["activation_fp8"].tobytes()),
            "weight_fp8_sha256": sha(arrays["weight_fp8"].tobytes()),
            "host_numerical_intermediate_bytes": 0,
        },
        "scope": "one pinned source-derived gate32 Linear; not a general TorchAO converter",
        "machine_emission": "reviewed hand-scheduled Atlas VMEM template bound to Merlin semantic request",
        "machine_mlir_sha256": MACHINE_SHA256,
        "program_sha256": sha(image),
        "program_bytes": len(image),
        "input_stage": stage,
        "program_operations": [row["operation"] for row in program["instructions"]],
        "target_output_physical_sha256": sha(physical_output),
        "source_f32_output_sha256": sha(f32_output.astype("<f4").tobytes()),
        "drift": {
            "elements": int(drift.size),
            "mean_absolute": float(np.mean(drift)),
            "max_absolute": float(np.max(drift)),
            "rms": float(np.sqrt(np.mean(np.square(drift)))),
            "nonzero_elements": int(np.count_nonzero(drift)),
        },
        "model_receipt_sha256": sha(model_receipt.read_bytes()),
        "model_source": model["model_source"],
        "vmem_window_bytes": model["vmem_window_bytes"],
        "vmem_guard_bytes": model["vmem_guard_bytes"],
        "requires_dram": False,
        "board_runs": 0,
        "samples": samples,
    }
    (args.out / "bridge-receipt.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument(
        "--model-python",
        type=Path,
        required=True,
        help="Python >=3.14 with pinned npu_model dependencies",
    )
    parser.add_argument("--selected-precision", choices=(SELECTION,), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compile_selected(args), sort_keys=True))


if __name__ == "__main__":
    main()
