#!/usr/bin/env python3
"""Prepare a distinct profiled K720 bulk runner; never opens JTAG."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from prepare_compiled_gate32_k720_bulk_board import (
    FIXTURE_SHA,
    HERE,
    IMEM_START,
    MODEL_REVISION,
    RTL_REVISION,
    TASK_TMP,
    VIRTUAL_SHA,
    VMEM_BASE,
    VMEM_GUARD_START,
    VMEM_INPUT_BYTES,
    VMEM_INPUT_START,
    VMEM_SAVE_BYTES,
    read_fixture,
    sha,
)

PROFILE_IMAGE_SHA = "179c2211dc2782edfa8e6ed28cadf342aa62e5bb0ac3e0de47c3bea0c481f023"
PROFILE_IMAGE_BYTES = 2360
PROFILE_MODEL_CYCLES = 3582
PROFILE_MODEL_INSTRET = 589
PROFILE_MODEL_DELTA = 3575
PROFILE_SCHEMA = "atlas.dbg1_c00_delta32.v1"


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"profiled runner template expected exactly one {old!r}")
    return source.replace(old, new)


def build(args: argparse.Namespace) -> dict:
    out = args.out.resolve()
    if not out.is_relative_to(TASK_TMP.resolve()) or out.exists():
        raise ValueError("output must be a fresh directory inside this task's .tmp")
    source, input_payload, expected_payload = read_fixture(args.fixture, args.fixture_receipt, args.source_dir)
    profile_dir = HERE / "fixtures" / "gate_virtual_k720_profiled"
    pinned_compile_path = profile_dir / "compile_receipt.json"
    pinned_model_path = profile_dir / "model_receipt.json"
    pinned_compile = json.loads(pinned_compile_path.read_text())
    model = json.loads(pinned_model_path.read_text())
    baseline_model = json.loads((args.source_dir / "model_receipt.json").read_text())
    if (
        pinned_compile["program_sha256"] != PROFILE_IMAGE_SHA
        or pinned_compile["program_bytes"] != PROFILE_IMAGE_BYTES
        or pinned_compile["selected_rtl_revision"] != RTL_REVISION
        or pinned_compile["compiler_pass"]
        != "--atlas-compile=program-size-limit-bytes=65536 profile-kernel-cycles=true"
        or pinned_compile["virtual_sha256"] != VIRTUAL_SHA
        or pinned_compile["dma_instruction_count"] != 0
        or pinned_compile["requires_dram"]
        or pinned_compile["kernel_cycle_profile"]["schema"] != PROFILE_SCHEMA
        or sha((profile_dir / "program.bin").read_bytes()) != PROFILE_IMAGE_SHA
        or model["schema"] != "merlin.smolvla_gate_virtual_compiled_model.v1"
        or model["compiler_receipt_sha256"] != sha(pinned_compile_path.read_bytes())
        or model["program_sha256"] != PROFILE_IMAGE_SHA
        or model["model_source"]["revision"] != MODEL_REVISION
        or model["kernel_cycle_profile"]["schema"] != PROFILE_SCHEMA
        or not model["exact_target_oracle"]
        or model["requires_dram"]
        or model["dma_bytes"] != 0
        or model["checked_vmem_start"] != 0
        or model["checked_vmem_end"] != 1048576
        or model["staged_window_start"] != VMEM_GUARD_START
        or model["staged_window_end"] != VMEM_GUARD_START + VMEM_SAVE_BYTES
        or len(model["samples"]) != 2
        or model["samples"][0] != model["samples"][1]
        or model["samples"][0]["device_cycles"] != PROFILE_MODEL_CYCLES
        or model["samples"][0]["instruction_csr"] != PROFILE_MODEL_INSTRET
        or model["samples"][0]["kernel_cycle_delta32_dbg1"] != PROFILE_MODEL_DELTA
        or model["samples"][0]["completion_dbg0"] != 1
        or model["samples"][0]["output_sha256"] != source["target_oracle_vmem_bytes_sha256"]
        or model["samples"][0]["output_sha256"] != baseline_model["samples"][0]["output_sha256"]
        or model["samples"][0]["checked_full_vmem_sha256"] != baseline_model["samples"][0]["checked_full_vmem_sha256"]
    ):
        raise ValueError("pinned profiled K720 image/model/source contract differs")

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
            "--bringup-profile-kernel-cycles",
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
        program != (profile_dir / "program.bin").read_bytes()
        or sha(program) != PROFILE_IMAGE_SHA
        or len(program) != PROFILE_IMAGE_BYTES
        or fresh["compiler_pass"] != pinned_compile["compiler_pass"]
        or fresh["selected_rtl_revision"] != RTL_REVISION
        or fresh["vmem_bytes"] != 1048576
        or fresh["imem_bytes"] != 65536
        or fresh["dma_instruction_count"] != 0
        or fresh["requires_dram"]
        or fresh["virtual_sha256"] != VIRTUAL_SHA
        or fresh["kernel_cycle_profile"]["schema"] != PROFILE_SCHEMA
        or fresh["kernel_cycle_profile"]["cycle_register"] != "DBG1/C11"
        or metadata["selected_rtl_revision"] != RTL_REVISION
        or any(row["operation"].startswith("atlas.dma") for row in metadata["instructions"])
        or metadata["instructions"][-1]["operation"] != "atlas.trap"
        or 'atlas.kernel_cycle_profile = "dbg1-c00-delta32-v1"' not in machine
        or "atlas.virtual_dma_contract = []" not in machine
        or "atlas.resident_vmem" not in machine
    ):
        raise ValueError("fresh profiled no-DRAM compiler output differs from pinned model image")
    assets = {
        "vmem-input.bin": input_payload,
        "vmem-expected.bin": expected_payload,
        "imem-program.bin": program,
    }
    for name, raw in assets.items():
        (out / name).write_bytes(raw)
    asset_hashes = {name: sha(raw) for name, raw in assets.items()}
    template = (HERE / "compiled_gate32_k720_bulk_runner.openocd.tcl.in").read_text()
    template = replace_once(
        template, 'set case_name "compiler_gate32_k720_bulk"', 'set case_name "compiler_gate32_k720_profiled_bulk"'
    )
    template = replace_once(template, "set profile_cycles 0", "set profile_cycles 1")
    template = replace_once(template, "set imem_bytes 2336", f"set imem_bytes {PROFILE_IMAGE_BYTES}")
    template = replace_once(template, '"gate-k720-[clock seconds]-[pid]"', '"gate-k720-profiled-[clock seconds]-[pid]"')
    template = replace_once(
        template,
        "checkhex EXEC_AFTER_ECALL [readhex 0x00040018] 00000000",
        "checkhex EXEC_AFTER_ECALL [readhex 0x00040018] 00000000\n"
        "  checkhex PROFILE_COMPLETION_DBG0 [readhex 0x00040010] 00000001",
    )
    template = replace_once(
        template,
        'echo "ATLAS_KERNEL_CYCLES=$cycles MODEL_CYCLES_REFERENCE=$model_cycles"',
        f'echo "ATLAS_KERNEL_CYCLES=$cycles MODEL_PROFILE_DELTA_REFERENCE={PROFILE_MODEL_DELTA} '
        'MODEL_TOTAL_CYCLES_REFERENCE=$model_cycles"',
    )
    replacements = {
        "@@VMEM_INPUT_SHA@@": asset_hashes["vmem-input.bin"],
        "@@VMEM_EXPECTED_SHA@@": asset_hashes["vmem-expected.bin"],
        "@@PROGRAM_SHA@@": asset_hashes["imem-program.bin"],
        "@@MODEL_RECEIPT_SHA@@": sha(pinned_model_path.read_bytes()),
        "@@MODEL_CYCLES@@": str(PROFILE_MODEL_CYCLES),
        "@@MODEL_INSTRET@@": str(PROFILE_MODEL_INSTRET),
    }
    for token, value in replacements.items():
        template = replace_once(template, token, value)
    if "@@" in template:
        raise ValueError("profiled runner contains unresolved template token")
    (out / "run.openocd.tcl").write_text(template)
    prepared = {
        "schema": "merlin.compiler_gate32_k720_profiled_bulk_board_preparation.v1",
        "mode_flag": "--atlas-bringup-no-dram",
        "profile_flag": "--bringup-profile-kernel-cycles",
        "source_workload": "smolvla-gate32-k720",
        "fixture_sha256": FIXTURE_SHA,
        "virtual_sha256": VIRTUAL_SHA,
        "model_receipt_sha256": sha(pinned_model_path.read_bytes()),
        "fresh_compile_receipt_sha256": sha((compile_out / "receipt.json").read_bytes()),
        "selected_rtl_revision": RTL_REVISION,
        "program_sha256": PROFILE_IMAGE_SHA,
        "program_bytes": PROFILE_IMAGE_BYTES,
        "vmem_input_cpu_address": f"0x{VMEM_BASE + VMEM_INPUT_START:08x}",
        "vmem_guard_cpu_address": f"0x{VMEM_BASE + VMEM_GUARD_START:08x}",
        "vmem_staged_bytes": VMEM_INPUT_BYTES,
        "vmem_saved_bytes": VMEM_SAVE_BYTES,
        "imem_cpu_address": f"0x{IMEM_START:08x}",
        "imem_saved_bytes": PROFILE_IMAGE_BYTES,
        "asset_sha256": asset_hashes,
        "runner_sha256": sha(template.encode()),
        "target_output_sha256": source["target_oracle_vmem_bytes_sha256"],
        "model_total_cycles": PROFILE_MODEL_CYCLES,
        "model_instret": PROFILE_MODEL_INSTRET,
        "model_in_program_cycle_delta": PROFILE_MODEL_DELTA,
        "vmem_capacity_bytes": 1048576,
        "practical_imem_cap_bytes": 65536,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_ready": True,
        "board_executed": False,
        "kernel_cycles_measured_by_program": True,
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
