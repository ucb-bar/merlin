#!/usr/bin/env python3
"""Prepare a source-bound, reversible profiled patch Conv board runner offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from emit_patch768_raw_strip_virtual import checked_arrays
from emit_patch768_virtual import format_only_oracle, physical_bf16
from npu_model.configs.numerics import RtlNumerics
from npu_model.configs.rtl_math import fma_bits

HERE = Path(__file__).resolve().parent
TASK_TMP = HERE.parents[3] / ".tmp"
SOURCE = HERE / "fixtures" / "patch_virtual_k768_raw_strip"
PROFILED = HERE / "fixtures" / "patch_virtual_k768_raw_strip_profiled"
FIXTURE_SHA = "cb996a05e27dc7acd8f509a63a9059e191482504138f1c4c95329ab1eb45ddca"
VIRTUAL_SHA = "d587268e8e9b47cecb337d32e97bb459700d8eeea2982a9e9fa826d3e39435bf"
IMAGE_SHA = "72efc46ed94e0770e779d81bc3102554789f47bb4a5e044f2be1e2b2671ba1e2"
RTL_REVISION = "0079c0541111197741a231c002e3843fa6f545b2"
MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"
VMEM_INPUT_START = 0x84000
VMEM_INPUT_BYTES = 77824
VMEM_GUARD_START = VMEM_INPUT_START - 4
VMEM_SAVE_BYTES = VMEM_INPUT_BYTES + 8
IMEM_BYTES = 2504


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def source_payload(fixture: Path, receipt: Path) -> tuple[dict, bytes, bytes, bytes]:
    capture = json.loads(receipt.read_text())
    source = json.loads((SOURCE / "source_receipt.json").read_text())
    arrays = checked_arrays(fixture, capture)
    if (
        sha(fixture.read_bytes()) != FIXTURE_SHA
        or source["schema"] != "merlin.smolvla_patch768_raw_strip_source.v1"
        or source["fixture_sha256"] != FIXTURE_SHA
        or source["virtual_sha256"] != VIRTUAL_SHA
        or sha((SOURCE / "virtual.mlir").read_bytes()) != VIRTUAL_SHA
        or source["panel_alias_count"] != 24
        or source["raw_strip_bytes"] != 49152
        or source["raw_strip_vmem_range"] != [VMEM_INPUT_START, VMEM_INPUT_START + 49152]
        or source["requires_dram"]
    ):
        raise ValueError("patch raw-strip source identity or no-DRAM contract differs")
    slots = source["slots_word"]
    if len(slots) != 50 or slots["bias"] != 153600 or slots["output"] != 154112:
        raise ValueError("patch bias/output slots differ")
    for panel in range(24):
        if slots[f"activation_{panel}"] != 135168 + 512 * panel or slots[f"weight_{panel}"] != 147456 + 256 * panel:
            raise ValueError(f"patch panel {panel} is not a contiguous raw-strip alias")

    raw = arrays["full_image_strip_bf16_words"].astype("<u2").tobytes()
    panels = arrays["full_activation_bf16_words"]
    physical_panels = b"".join(physical_bf16(panel) for panel in panels)
    weights = arrays["full_weight_fp8"].tobytes()
    bias = physical_bf16(arrays["bias_broadcast_bf16_words"])
    if (
        raw != physical_panels
        or sha(raw) != source["raw_strip_staging_sha256"]
        or [sha(raw[i * 2048 : (i + 1) * 2048]) for i in range(24)] != source["panel_alias_bytes_sha256"]
        or sha(weights) != source["weight_staging_sha256"]
        or sha(bias) != source["bias_staging_sha256"]
    ):
        raise ValueError("raw strip, panel aliases, weight or bias bytes differ")
    format_raw, format_biased = format_only_oracle(
        arrays["full_activation_fp8"], arrays["full_weight_fp8"], arrays["bias_broadcast_bf16_words"]
    )
    if (
        not np.array_equal(format_biased, arrays["expected_biased_bf16_words"])
        or sha(physical_bf16(format_raw)) != source["format_only_raw_sha256"]
        or sha(physical_bf16(format_biased)) != source["format_only_biased_sha256"]
    ):
        raise ValueError("source format-only Conv reference differs")

    # Independent ordered RTL arithmetic, separate from the Core execution.
    a_fp8 = arrays["full_activation_fp8"]
    w_fp8 = arrays["full_weight_fp8"]
    acc = np.empty((32, 32), dtype=np.uint16)
    for row in range(32):
        for col in range(32):
            value = 0
            for panel in range(24):
                for k in range(32):
                    value = fma_bits(int(a_fp8[panel, row, k]), int(w_fp8[panel, col, k]), value)
            acc[row, col] = value
    acc_bf16 = torch.from_numpy(acc.view(np.int16).copy()).view(torch.bfloat16)
    factor = torch.tensor(2.0**-18, dtype=torch.bfloat16)
    restored = RtlNumerics.mul(acc_bf16, factor.expand_as(acc_bf16))
    bias_bf16 = torch.from_numpy(arrays["bias_broadcast_bf16_words"].view(np.int16).copy()).view(torch.bfloat16)
    target = RtlNumerics.add(restored, bias_bf16).view(torch.int16).numpy().view(np.uint16).copy()
    output = physical_bf16(target)
    payload = raw + weights + bias + b"\xa5" * 2048
    expected = payload[:-2048] + output
    if (
        len(raw) != 49152
        or len(weights) != 24576
        or len(bias) != 2048
        or len(output) != 2048
        or len(payload) != VMEM_INPUT_BYTES
        or len(expected) != VMEM_INPUT_BYTES
    ):
        raise ValueError("patch physical payload dimensions differ")
    return source, payload, expected, output


def build(args: argparse.Namespace) -> dict:
    out = args.out.resolve()
    if not out.is_relative_to(TASK_TMP.resolve()) or out.exists():
        raise ValueError("output must be a fresh directory in this task's .tmp")
    source, payload, expected, output = source_payload(args.fixture, args.fixture_receipt)
    original = json.loads((PROFILED / "compile_receipt.json").read_text())
    model_path = PROFILED / "model_receipt.json"
    model = json.loads(model_path.read_text())
    sample = model["samples"][0]
    if (
        original["program_sha256"] != IMAGE_SHA
        or original["virtual_sha256"] != VIRTUAL_SHA
        or original["selected_rtl_revision"] != RTL_REVISION
        or original["dma_instruction_count"] != 0
        or original["requires_dram"]
        or original["kernel_cycle_profile"]["schema"] != "atlas.dbg1_c00_delta32.v1"
        or model["schema"] != "merlin.smolvla_patch768_raw_strip_compiled_model.v1"
        or model["program_sha256"] != IMAGE_SHA
        or model["compiler_receipt_sha256"] != sha((PROFILED / "compile_receipt.json").read_bytes())
        or model["model_source"]["revision"] != MODEL_REVISION
        or model["requires_dram"]
        or model["dma_bytes"] != 0
        or model["vmem_capacity_bytes"] != 1048576
        or model["imem_capacity_bytes"] != 65536
        or len(model["samples"]) != 2
        or model["samples"][0] != model["samples"][1]
        or sample["output_sha256"] != sha(output)
        or sample["completion_dbg0"] != 1
        or sample["kernel_cycle_delta32_dbg1"] < 1
        or sample["instruction_csr_delta"] < 1
        or model["kernel_cycle_profile"]["schema"] != "atlas.dbg1_c00_delta32.v1"
    ):
        raise ValueError("profiled compiler/model receipt differs from pinned Conv tile")

    out.mkdir(parents=True)
    compile_out = out / "compile"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "src")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "merlin.compile_cli",
            "--atlas-bringup-no-dram",
            "--bringup-profile-kernel-cycles",
            "--workload",
            "smolvla-patch-conv-k768-raw-strip",
            "--bringup-compiler-bin",
            str(args.atlas_bin),
            "--bringup-compiler-source",
            str(args.atlas_source),
            "--output",
            str(compile_out),
            "--json",
        ],
        cwd=HERE.parents[2],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    fresh = json.loads((compile_out / "receipt.json").read_text())
    program = (compile_out / "program.bin").read_bytes()
    machine = (compile_out / "compiled.mlir").read_text()
    metadata = json.loads(
        subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), "--program-json", str(compile_out / "compiled.mlir")], text=True
        )
    )
    if (
        program != (PROFILED / "program.bin").read_bytes()
        or len(program) != IMEM_BYTES
        or sha(program) != IMAGE_SHA
        or fresh["compiler_pass"] != "--atlas-compile=program-size-limit-bytes=65536 profile-kernel-cycles=true"
        or fresh["program_sha256"] != IMAGE_SHA
        or fresh["virtual_sha256"] != VIRTUAL_SHA
        or fresh["selected_rtl_revision"] != RTL_REVISION
        or fresh["vmem_bytes"] != 1048576
        or fresh["imem_bytes"] != 65536
        or fresh["dma_instruction_count"] != 0
        or fresh["requires_dram"]
        or fresh["kernel_cycle_profile"]["schema"] != "atlas.dbg1_c00_delta32.v1"
        or metadata["selected_rtl_revision"] != RTL_REVISION
        or any(row["operation"].startswith("atlas.dma") for row in metadata["instructions"])
        or metadata["instructions"][-1]["operation"] != "atlas.trap"
        or "atlas.virtual_dma_contract = []" not in machine
        or "atlas.resident_vmem" not in machine
        or 'atlas.kernel_cycle_profile = "dbg1-c00-delta32-v1"' not in machine
    ):
        raise ValueError("fresh profiled Conv compiler image differs or violates no-DRAM contract")
    assets = {"vmem-input.bin": payload, "vmem-expected.bin": expected, "imem-program.bin": program}
    for name, raw in assets.items():
        (out / name).write_bytes(raw)
    hashes = {name: sha(raw) for name, raw in assets.items()}
    template = (HERE / "compiled_patch_k768_raw_strip_profiled_bulk_runner.openocd.tcl.in").read_text()
    replacements = {
        "@@VMEM_INPUT_SHA@@": hashes["vmem-input.bin"],
        "@@VMEM_EXPECTED_SHA@@": hashes["vmem-expected.bin"],
        "@@PROGRAM_SHA@@": hashes["imem-program.bin"],
        "@@MODEL_RECEIPT_SHA@@": sha(model_path.read_bytes()),
        "@@MODEL_CYCLES@@": str(sample["kernel_cycle_delta32_dbg1"]),
        "@@MODEL_INSTRET@@": str(sample["instruction_csr_delta"]),
    }
    for token, value in replacements.items():
        if template.count(token) != 1:
            raise ValueError(f"runner token count differs: {token}")
        template = template.replace(token, value)
    if "@@" in template:
        raise ValueError("runner has unresolved token")
    (out / "run.openocd.tcl").write_text(template)
    prepared = {
        "schema": "merlin.compiler_patch_k768_raw_strip_profiled_bulk_board_preparation.v1",
        "mode_flag": "--atlas-bringup-no-dram",
        "profile_flag": "--bringup-profile-kernel-cycles",
        "source_workload": "smolvla-patch-conv-k768-raw-strip",
        "fixture_sha256": FIXTURE_SHA,
        "virtual_sha256": VIRTUAL_SHA,
        "model_receipt_sha256": sha(model_path.read_bytes()),
        "fresh_compile_receipt_sha256": sha((compile_out / "receipt.json").read_bytes()),
        "selected_rtl_revision": RTL_REVISION,
        "program_sha256": IMAGE_SHA,
        "program_bytes": len(program),
        "vmem_input_cpu_address": "0x20084000",
        "vmem_guard_cpu_address": "0x20083ffc",
        "vmem_staged_bytes": VMEM_INPUT_BYTES,
        "vmem_saved_bytes": VMEM_SAVE_BYTES,
        "imem_cpu_address": "0x00020000",
        "imem_saved_bytes": len(program),
        "asset_sha256": hashes,
        "runner_sha256": sha(template.encode()),
        "target_output_sha256": sha(output),
        "model_kernel_cycle_delta32": sample["kernel_cycle_delta32_dbg1"],
        "model_instret": sample["instruction_csr_delta"],
        "vmem_capacity_bytes": 1048576,
        "practical_imem_cap_bytes": 65536,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_ready": True,
        "board_executed": False,
    }
    (out / "preparation.json").write_text(json.dumps(prepared, indent=2) + "\n")
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(build(parser.parse_args())))


if __name__ == "__main__":
    main()
