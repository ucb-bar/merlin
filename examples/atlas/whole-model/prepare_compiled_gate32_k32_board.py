#!/usr/bin/env python3
"""Prepare a reversible board runner for the registered-compiler gate K32 image.

This script compiles and checks artifacts offline; it never opens JTAG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from atlas_bringup_gate import mxu0_target_oracle

HERE = Path(__file__).resolve().parent
TASK_TMP = HERE.parents[3] / ".tmp"
FIXTURE_SHA = "6db9e01bd81058b2413cc5040a727bb823ad35e4f072839084da3e38675cd1bb"
VIRTUAL_SHA = "db9781f574a040b0991072af84e3e12af801faa8793d9f8973fa59cdd69eab4c"
IMAGE_SHA = "8a63013966ab7ec9a146bf054167434a0970353289b67168e246202cf6904d8a"
PROFILE_IMAGE_SHA = "ed63e3e00061fb15e27f9ccbf2c3fcdf61b9979dbd24db7f1b07538d466bfaf6"
MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"
RTL_REVISION = "0079c0541111197741a231c002e3843fa6f545b2"
VMEM_BASE = 0x20000000


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def words(raw: bytes) -> list[str]:
    if len(raw) % 4:
        raise ValueError("word array is not four-byte aligned")
    return [f"{value:08x}" for (value,) in struct.iter_unpack("<I", raw)]


def check_source(fixture_path: Path, receipt_path: Path, source_dir: Path) -> tuple[dict, bytes, bytes, bytes]:
    capture = json.loads(receipt_path.read_text())
    source = json.loads((source_dir / "source_receipt.json").read_text())
    if (
        sha(fixture_path.read_bytes()) != FIXTURE_SHA
        or capture["schema"] != "smolvla.atlas_gate32_full_k_tile.v1"
        or capture["fixture_sha256"] != FIXTURE_SHA
        or capture["tile_mnk"] != [32, 32, 720]
        or capture["bias_present"]
        or source["schema"] != "merlin.smolvla_gate_virtual_source.v1"
        or source["fixture_sha256"] != FIXTURE_SHA
        or source["k_panels"] != 1
        or source["virtual_sha256"] != VIRTUAL_SHA
        or sha((source_dir / "virtual.mlir").read_bytes()) != VIRTUAL_SHA
    ):
        raise ValueError("gate K32 source/fixture provenance differs")
    with np.load(fixture_path, allow_pickle=False) as fixture:
        for name, recorded in capture["arrays"].items():
            array = fixture[name]
            if (
                list(array.shape) != recorded["shape"]
                or str(array.dtype) != recorded["dtype"]
                or sha(array.tobytes()) != recorded["sha256"]
            ):
                raise ValueError(f"source array differs: {name}")
        activation_bf16 = fixture["source_activation_bf16_words"][0].copy()
        activation_fp8 = fixture["activation_fp8"][:1].copy()
        weight_fp8 = fixture["weight_fp8"][:1].copy()
    activation = activation_bf16.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    weight = weight_fp8.tobytes()
    oracle = mxu0_target_oracle(activation_fp8, weight_fp8)
    output = oracle.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    if (
        sha(activation) != source["bf16_input_staging_sha256"]
        or sha(weight) != source["fp8_weight_staging_sha256"]
        or sha(oracle.astype("<u2").tobytes()) != source["target_oracle_words_sha256"]
        or sha(output) != source["target_oracle_vmem_bytes_sha256"]
        or source["slots_word"]
        != {
            "activation_0": 135168,
            "weight_0": 135680,
            "gate_output": 135936,
        }
    ):
        raise ValueError("source staging, arithmetic or resident slots changed")
    return source, activation, weight, output


def build(args: argparse.Namespace) -> dict:
    profile = bool(getattr(args, "profile_kernel_cycles", False))
    expected_sha = PROFILE_IMAGE_SHA if profile else IMAGE_SHA
    expected_bytes = 188 if profile else 164
    expected_dir = HERE / "fixtures" / "gate_virtual_k32_profiled" if profile else args.source_dir
    out = args.out.resolve()
    if not out.is_relative_to(TASK_TMP.resolve()) or out.exists():
        raise ValueError("output must be a fresh directory in this task's .tmp")
    source, activation, weight, output = check_source(args.fixture, args.fixture_receipt, args.source_dir)
    if len(activation) != 2048 or len(weight) != 1024 or len(output) != 2048:
        raise ValueError("unexpected K32 operand/output byte lengths")
    first = min(source["slots_word"].values()) * 4 - 4
    last = (source["slots_word"]["gate_output"] + 512) * 4 + 4
    save_words = (last - first) // 4
    if first != 0x83FFC or last != 0x85404 or save_words != 1282 or last > 1048576 or expected_bytes > 65536:
        raise ValueError("compiler-gate physical VMEM/IMEM admission changed")

    original_compiled = json.loads((expected_dir / "compile_receipt.json").read_text())
    model_path = expected_dir / "model_receipt.json"
    model = json.loads(model_path.read_text())
    if (
        original_compiled["program_sha256"] != expected_sha
        or original_compiled["virtual_sha256"] != VIRTUAL_SHA
        or original_compiled["selected_rtl_revision"] != RTL_REVISION
        or original_compiled["dma_instruction_count"] != 0
        or original_compiled["requires_dram"]
        or model["schema"] != "merlin.smolvla_gate_virtual_compiled_model.v1"
        or model["program_sha256"] != expected_sha
        or model["compiler_receipt_sha256"] != sha((expected_dir / "compile_receipt.json").read_bytes())
        or model["model_source"]["revision"] != MODEL_REVISION
        or not model["exact_target_oracle"]
        or model["checked_vmem_start"] != 0
        or model["checked_vmem_end"] != 1048576
        or model["staged_window_start"] != first
        or model["staged_window_end"] != last
        or model["dma_bytes"] != 0
        or len(model["samples"]) != 2
        or model["samples"][0] != model["samples"][1]
        or model["samples"][0]["output_sha256"] != sha(output)
        or (
            profile
            and (
                model["samples"][0].get("kernel_cycle_delta32_dbg1", 0) < 1
                or model["samples"][0].get("completion_dbg0") != 1
            )
        )
    ):
        raise ValueError("pinned compiler/model evidence differs")

    out.mkdir(parents=True)
    compile_out = out / "compile"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "src")
    compile_command = [
        sys.executable,
        "-m",
        "merlin.compile_cli",
        "--atlas-bringup-no-dram",
        *(["--bringup-profile-kernel-cycles"] if profile else []),
        "--workload",
        "smolvla-gate32-k32",
        "--bringup-compiler-bin",
        str(args.atlas_bin),
        "--bringup-compiler-source",
        str(args.atlas_source),
        "--output",
        str(compile_out),
        "--json",
    ]
    subprocess.run(
        compile_command,
        cwd=HERE.parents[2],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    compiled = json.loads((compile_out / "receipt.json").read_text())
    image = (compile_out / "program.bin").read_bytes()
    machine = (compile_out / "compiled.mlir").read_text()
    metadata = json.loads(
        subprocess.check_output(
            [str(args.atlas_bin / "atlas-emit"), "--program-json", str(compile_out / "compiled.mlir")], text=True
        )
    )
    if (
        image != (expected_dir / "program.bin").read_bytes()
        or sha(image) != expected_sha
        or len(image) != expected_bytes
        or compiled["compiler_pass"]
        != (
            "--atlas-compile=program-size-limit-bytes=65536 profile-kernel-cycles=true"
            if profile
            else "--atlas-compile=program-size-limit-bytes=65536"
        )
        or compiled["program_sha256"] != expected_sha
        or compiled["selected_rtl_revision"] != RTL_REVISION
        or compiled["vmem_bytes"] != 1048576
        or compiled["imem_bytes"] != 65536
        or compiled["dma_instruction_count"] != 0
        or compiled["requires_dram"]
        or compiled["virtual_sha256"] != VIRTUAL_SHA
        or metadata["selected_rtl_revision"] != RTL_REVISION
        or any(row["operation"].startswith("atlas.dma") for row in metadata["instructions"])
        or metadata["instructions"][-1]["operation"] != "atlas.trap"
        or "atlas.virtual_dma_contract = []" not in machine
        or "atlas.resident_vmem" not in machine
        or (profile and 'atlas.kernel_cycle_profile = "dbg1-c00-delta32-v1"' not in machine)
    ):
        raise ValueError("fresh one-flag compiler image violated pinned no-DRAM contract")

    image_words = words(image)
    sample = model["samples"][0]
    template = (HERE / "compiled_gate32_k32_runner.openocd.tcl.in").read_text()
    cycle_report = (
        '  echo "MODEL_CYCLES_REFERENCE=$model_cycle_csr BOARD_KERNEL_CYCLES=DBG1_SNAPSHOT"'
        if profile
        else '  echo "MODEL_CYCLES_REFERENCE=$model_cycle_csr BOARD_KERNEL_CYCLES=UNAVAILABLE"'
    )
    profile_assertions = (
        "  checkhex DBG0_COMPLETION [readhex 0x00040010] 00000001\n"
        "  scan [readhex 0x00040014] %x kernel_cycles\n"
        '  if {$kernel_cycles < 1 || $kernel_cycles > 10000000} { error "invalid kernel cycle delta $kernel_cycles" }\n'
        '  echo "ATLAS_KERNEL_CYCLES_SAMPLED=$kernel_cycles MODEL_KERNEL_CYCLES=$model_cycle_csr"'
        if profile
        else ""
    )
    replacements = {
        "@@CASE_NAME@@": "compiler_gate32_k32_profiled" if profile else "compiler_gate32_k32",
        "@@ACTIVATION_WORDS@@": " ".join(words(activation)),
        "@@WEIGHT_WORDS@@": " ".join(words(weight)),
        "@@EXPECTED_WORDS@@": " ".join(words(output)),
        "@@IMAGE_WORDS@@": " ".join(image_words),
        "@@SAVE_WORD_COUNT@@": str(save_words),
        "@@OUTPUT_WORD_COUNT@@": "512",
        "@@FIXTURE_SHA256@@": FIXTURE_SHA,
        "@@IMAGE_SHA256@@": expected_sha,
        "@@MODEL_RECEIPT_SHA256@@": sha(model_path.read_bytes()),
        "@@MODEL_CYCLE_CSR@@": str(sample["kernel_cycle_delta32_dbg1"] if profile else sample["cycle_csr"]),
        "@@MODEL_INSTRET_CSR@@": str(sample["instruction_csr"]),
        "@@CYCLE_REPORT@@": cycle_report,
        "@@PROFILE_ASSERTIONS@@": profile_assertions,
    }
    for token, value in replacements.items():
        if template.count(token) != 1:
            raise ValueError(f"runner token count differs: {token}")
        template = template.replace(token, value)
    if "@@" in template:
        raise ValueError("unresolved runner template token")
    prepared = {
        "schema": "merlin.compiler_gate32_k32_board_preparation.v1",
        "source_workload": "smolvla-gate32-k32",
        "mode_flag": "--atlas-bringup-no-dram",
        "fixture_sha256": FIXTURE_SHA,
        "virtual_sha256": VIRTUAL_SHA,
        "model_receipt_sha256": sha(model_path.read_bytes()),
        "fresh_compile_receipt_sha256": sha((compile_out / "receipt.json").read_bytes()),
        "program_sha256": expected_sha,
        "program_bytes": len(image),
        "output_sha256": sha(output),
        "vmem_guard_start_cpu_address": f"0x{VMEM_BASE + first:08x}",
        "vmem_guard_end_cpu_address": f"0x{VMEM_BASE + last:08x}",
        "vmem_save_words": save_words,
        "imem_save_words": len(image_words),
        "selected_rtl_revision": RTL_REVISION,
        "model_cycles": sample["cycle_csr"],
        "model_instret": sample["instruction_csr"],
        "vmem_capacity_bytes": 1048576,
        "practical_imem_cap_bytes": 65536,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_ready": True,
        "board_executed": False,
    }
    if profile:
        prepared["kernel_cycle_profile"] = {
            "schema": "atlas.dbg1_c00_delta32.v1",
            "model_delta32": sample["kernel_cycle_delta32_dbg1"],
            "board_counter_register": "DBG1/C11",
        }
    (out / "preparation.json").write_text(json.dumps(prepared, indent=2) + "\n")
    (out / "program.bin").write_bytes(image)
    (out / "run.openocd.tcl").write_text(template)
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile-kernel-cycles", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args)))


if __name__ == "__main__":
    main()
