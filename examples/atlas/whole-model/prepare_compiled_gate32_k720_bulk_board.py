#!/usr/bin/env python3
"""Prepare the source-derived K720 bulk JTAG runner without touching hardware."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from atlas_bringup_gate import mxu0_target_oracle

HERE = Path(__file__).resolve().parent
TASK_TMP = HERE.parents[3] / ".tmp"
FIXTURE_SHA = "6db9e01bd81058b2413cc5040a727bb823ad35e4f072839084da3e38675cd1bb"
VIRTUAL_SHA = "0185e1d95cfbfacf623ad50ef37caef6d10f84860f584d84fc8be45a892512c9"
IMAGE_SHA = "cb377d8e3d7a73ea560cad3040b9c7afdf61862449ebc49b3eb6d9b777faf0f3"
MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"
RTL_REVISION = "0079c0541111197741a231c002e3843fa6f545b2"
VMEM_BASE = 0x20000000
VMEM_INPUT_START = 0x84000
VMEM_INPUT_BYTES = 72704
VMEM_GUARD_START = VMEM_INPUT_START - 4
VMEM_SAVE_BYTES = VMEM_INPUT_BYTES + 8
IMEM_START = 0x20000
IMEM_BYTES = 2336


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_fixture(fixture_path: Path, capture_path: Path, source_dir: Path) -> tuple[dict, bytes, bytes]:
    capture = json.loads(capture_path.read_text())
    source = json.loads((source_dir / "source_receipt.json").read_text())
    if (
        sha(fixture_path.read_bytes()) != FIXTURE_SHA
        or capture["schema"] != "smolvla.atlas_gate32_full_k_tile.v1"
        or capture["fixture_sha256"] != FIXTURE_SHA
        or capture["tile_mnk"] != [32, 32, 720]
        or capture["bias_present"]
        or source["schema"] != "merlin.smolvla_gate_virtual_source.v1"
        or source["fixture_sha256"] != FIXTURE_SHA
        or source["k_panels"] != 23
        or source["virtual_sha256"] != VIRTUAL_SHA
        or sha((source_dir / "virtual.mlir").read_bytes()) != VIRTUAL_SHA
        or source["target_oracle"] != "mxu0_ordered_bf16_fma_then_vpu_mul_2^-16"
    ):
        raise ValueError("K720 source fixture or virtual provenance differs")
    slots = source["slots_word"]
    for panel in range(23):
        if (
            slots.get(f"activation_{panel}") != 135168 + panel * 768
            or slots.get(f"weight_{panel}") != 135680 + panel * 768
        ):
            raise ValueError(f"K720 panel {panel} is not in the admitted contiguous VMEM layout")
    if slots.get("gate_output") != 152832 or len(slots) != 47:
        raise ValueError("K720 output slot or slot count differs")

    with np.load(fixture_path, allow_pickle=False) as fixture:
        for name, recorded in capture["arrays"].items():
            array = fixture[name]
            if (
                list(array.shape) != recorded["shape"]
                or str(array.dtype) != recorded["dtype"]
                or sha(array.tobytes()) != recorded["sha256"]
            ):
                raise ValueError(f"source array differs: {name}")
        activation_words = fixture["source_activation_bf16_words"][:23].copy()
        activation_fp8 = fixture["activation_fp8"][:23].copy()
        weight_fp8 = fixture["weight_fp8"][:23].copy()
    activation = activation_words.reshape(23, 32, 2, 16).transpose(0, 2, 1, 3).astype("<u2").tobytes()
    weight = weight_fp8.tobytes()
    oracle = mxu0_target_oracle(activation_fp8, weight_fp8)
    output = oracle.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
    if (
        len(activation) != 23 * 2048
        or len(weight) != 23 * 1024
        or len(output) != 2048
        or sha(activation) != source["bf16_input_staging_sha256"]
        or sha(weight) != source["fp8_weight_staging_sha256"]
        or sha(oracle.astype("<u2").tobytes()) != source["target_oracle_words_sha256"]
        or sha(output) != source["target_oracle_vmem_bytes_sha256"]
    ):
        raise ValueError("K720 source staging or independent target oracle differs")
    input_payload = bytearray(b"\xa5" * VMEM_INPUT_BYTES)
    for panel in range(23):
        a_at = slots[f"activation_{panel}"] * 4 - VMEM_INPUT_START
        w_at = slots[f"weight_{panel}"] * 4 - VMEM_INPUT_START
        input_payload[a_at : a_at + 2048] = activation[panel * 2048 : (panel + 1) * 2048]
        input_payload[w_at : w_at + 1024] = weight[panel * 1024 : (panel + 1) * 1024]
    expected_payload = bytearray(input_payload)
    out_at = slots["gate_output"] * 4 - VMEM_INPUT_START
    expected_payload[out_at : out_at + 2048] = output
    if len(input_payload) != VMEM_INPUT_BYTES or len(expected_payload) != VMEM_INPUT_BYTES:
        raise ValueError("K720 payload lengths changed")
    return source, bytes(input_payload), bytes(expected_payload)


def build(args: argparse.Namespace) -> dict:
    out = args.out.resolve()
    if not out.is_relative_to(TASK_TMP.resolve()) or out.exists():
        raise ValueError("output must be a fresh directory inside this task's .tmp")
    source, input_payload, expected_payload = read_fixture(args.fixture, args.fixture_receipt, args.source_dir)
    original_compiled = json.loads((args.source_dir / "compile_receipt.json").read_text())
    model_path = args.source_dir / "model_receipt.json"
    model = json.loads(model_path.read_text())
    if (
        original_compiled["program_sha256"] != IMAGE_SHA
        or original_compiled["virtual_sha256"] != VIRTUAL_SHA
        or original_compiled["selected_rtl_revision"] != RTL_REVISION
        or original_compiled["dma_instruction_count"] != 0
        or original_compiled["requires_dram"]
        or model["schema"] != "merlin.smolvla_gate_virtual_compiled_model.v1"
        or model["program_sha256"] != IMAGE_SHA
        or model["compiler_receipt_sha256"] != sha((args.source_dir / "compile_receipt.json").read_bytes())
        or model["model_source"]["revision"] != MODEL_REVISION
        or not model["exact_target_oracle"]
        or model["checked_vmem_start"] != 0
        or model["checked_vmem_end"] != 1048576
        or model["staged_window_start"] != VMEM_GUARD_START
        or model["staged_window_end"] != VMEM_GUARD_START + VMEM_SAVE_BYTES
        or model["dma_bytes"] != 0
        or len(model["samples"]) != 2
        or model["samples"][0] != model["samples"][1]
        or model["samples"][0]["output_sha256"] != sha(expected_payload[-2048:])
    ):
        raise ValueError("pinned K720 compiler/model evidence differs")

    out.mkdir(parents=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "src")
    compile_out = out / "compile"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "merlin.compile_cli",
            "--atlas-bringup-no-dram",
            "--workload",
            "smolvla-gate32-k720",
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
        program != (args.source_dir / "program.bin").read_bytes()
        or sha(program) != IMAGE_SHA
        or len(program) != IMEM_BYTES
        or fresh["compiler_pass"] != "--atlas-compile=program-size-limit-bytes=65536"
        or fresh["program_sha256"] != IMAGE_SHA
        or fresh["selected_rtl_revision"] != RTL_REVISION
        or fresh["vmem_bytes"] != 1048576
        or fresh["imem_bytes"] != 65536
        or fresh["dma_instruction_count"] != 0
        or fresh["requires_dram"]
        or fresh["virtual_sha256"] != VIRTUAL_SHA
        or metadata["selected_rtl_revision"] != RTL_REVISION
        or any(row["operation"].startswith("atlas.dma") for row in metadata["instructions"])
        or metadata["instructions"][-1]["operation"] != "atlas.trap"
        or "atlas.virtual_dma_contract = []" not in machine
        or "atlas.resident_vmem" not in machine
    ):
        raise ValueError("fresh no-DRAM compiler output differs from pinned model image")
    assets = {
        "vmem-input.bin": input_payload,
        "vmem-expected.bin": expected_payload,
        "imem-program.bin": program,
    }
    for name, raw in assets.items():
        (out / name).write_bytes(raw)
    asset_hashes = {name: sha(raw) for name, raw in assets.items()}
    template = (HERE / "compiled_gate32_k720_bulk_runner.openocd.tcl.in").read_text()
    replacements = {
        "@@VMEM_INPUT_SHA@@": asset_hashes["vmem-input.bin"],
        "@@VMEM_EXPECTED_SHA@@": asset_hashes["vmem-expected.bin"],
        "@@PROGRAM_SHA@@": asset_hashes["imem-program.bin"],
        "@@MODEL_RECEIPT_SHA@@": sha(model_path.read_bytes()),
        "@@MODEL_CYCLES@@": str(model["samples"][0]["cycle_csr"]),
        "@@MODEL_INSTRET@@": str(model["samples"][0]["instruction_csr"]),
    }
    for token, value in replacements.items():
        if template.count(token) != 1:
            raise ValueError(f"runner token count differs: {token}")
        template = template.replace(token, value)
    if "@@" in template:
        raise ValueError("runner contains unresolved template token")
    (out / "run.openocd.tcl").write_text(template)
    prepared = {
        "schema": "merlin.compiler_gate32_k720_bulk_board_preparation.v1",
        "mode_flag": "--atlas-bringup-no-dram",
        "source_workload": "smolvla-gate32-k720",
        "fixture_sha256": FIXTURE_SHA,
        "virtual_sha256": VIRTUAL_SHA,
        "model_receipt_sha256": sha(model_path.read_bytes()),
        "fresh_compile_receipt_sha256": sha((compile_out / "receipt.json").read_bytes()),
        "selected_rtl_revision": RTL_REVISION,
        "program_sha256": IMAGE_SHA,
        "program_bytes": IMEM_BYTES,
        "vmem_input_cpu_address": f"0x{VMEM_BASE + VMEM_INPUT_START:08x}",
        "vmem_guard_cpu_address": f"0x{VMEM_BASE + VMEM_GUARD_START:08x}",
        "vmem_staged_bytes": VMEM_INPUT_BYTES,
        "vmem_saved_bytes": VMEM_SAVE_BYTES,
        "imem_cpu_address": f"0x{IMEM_START:08x}",
        "imem_saved_bytes": IMEM_BYTES,
        "asset_sha256": asset_hashes,
        "runner_sha256": sha(template.encode()),
        "target_output_sha256": source["target_oracle_vmem_bytes_sha256"],
        "model_cycles": model["samples"][0]["cycle_csr"],
        "model_instret": model["samples"][0]["instruction_csr"],
        "vmem_capacity_bytes": 1048576,
        "practical_imem_cap_bytes": 65536,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_ready": True,
        "board_executed": False,
        "kernel_cycles_measured_by_unprofiled_image": False,
    }
    (out / "preparation.json").write_text(json.dumps(prepared, indent=2) + "\n")
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args)))


if __name__ == "__main__":
    main()
