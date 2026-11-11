#!/usr/bin/env python3
"""Prepare a guarded board bundle for the compiled mixed SmolVLA gate slice.

This prepares assets and replays the image in the pinned model. It never opens
JTAG. The emitted OpenOCD script makes backups before writing either memory.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
from atlas_bringup_gate import mxu0_target_oracle
from independent_mxu1_ipt_oracle import mxu1_accumulate, scale_to_bf16

HERE = Path(__file__).resolve().parent
TASK_TMP = HERE.parents[3] / ".tmp"
RTL_REVISION = "0079c0541111197741a231c002e3843fa6f545b2"
MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"
VMEM_BASE = 0x20000000
IMEM_BASE = 0x00020000


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_json(path: Path) -> tuple[bytes, dict]:
    raw = path.read_bytes()
    return raw, json.loads(raw)


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"runner anchor changed: {old}")
    return text.replace(old, new)


def build(args: argparse.Namespace) -> dict:
    out = args.out.resolve()
    if not out.is_relative_to(TASK_TMP.resolve()) or out.exists():
        raise ValueError("output must be a fresh directory in this task's .tmp")
    fixture_raw = args.fixture_npz.read_bytes()
    capture_raw, capture = read_json(args.fixture_receipt)
    source_raw, source = read_json(args.source_dir / "source_receipt.json")
    compile_raw, compiled = read_json(args.compiled_dir / "receipt.json")
    model_raw, model = read_json(args.model_receipt)
    virtual = (args.source_dir / "virtual.mlir").read_bytes()
    ir = (args.compiled_dir / "compiled.mlir").read_bytes()
    image = (args.compiled_dir / "program.bin").read_bytes()
    if (
        capture["schema"] != "smolvla.atlas_gate_full_layer.v1"
        or capture["tile_mnk"] != [50, 2048, 720]
        or capture["bias_present"]
        or sha(fixture_raw) != capture["fixture_sha256"]
        or source["schema"] != "merlin.smolvla_gate_m64n64_mixed_virtual_source.v1"
        or source["fixture_sha256"] != capture["fixture_sha256"]
        or source["output_units"] != [0, 1, 0, 1]
        or tuple(source[key] for key in ("logical_m", "padded_m", "n", "k")) != (50, 64, 64, 720)
        or source["virtual_sha256"] != sha(virtual)
        or compiled["schema"] != "merlin.atlas_resident_virtual_compile.v1"
        or compiled["mode_flag"] != "--atlas-bringup-no-dram"
        or compiled["selected_rtl_revision"] != RTL_REVISION
        or compiled["vmem_bytes"] != 1048576
        or compiled["imem_bytes"] != 65536
        or compiled["virtual_sha256"] != sha(virtual)
        or compiled["source_receipt_sha256"] != sha(source_raw)
        or compiled["program_sha256"] != sha(image)
        or compiled["compiled_ir_sha256"] != sha(ir)
        or compiled["program_bytes"] != len(image)
        or not 0 < len(image) <= 65536
        or compiled["requires_dram"]
        or compiled["dma_instruction_count"]
        or compiled.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
        or compiled["kernel_cycle_profile"]["cycle_register"] != "DBG1/C11"
        or (args.compiled_dir / "virtual.mlir").read_bytes() != virtual
        or b"atlas.resident_vmem" not in ir
        or b"atlas.virtual_dma_contract = []" not in ir
    ):
        raise ValueError("source, fixture, or profiled no-DRAM compiler contract differs")
    if (
        not all(
            re.search(rb'"atlas\.mxu_matmul"[^\n]*unit = ' + str(unit).encode() + rb" : i32", ir) for unit in (0, 1)
        )
        or b'"atlas.vpu_pack"' not in ir
    ):
        raise ValueError("compiled image lacks mixed-unit work")
    slots = source["slots_word"]
    first = min(slots.values()) * 4 - 4
    external_end = (slots["gate_output_1_1"] + 512) * 4
    last = external_end + 4
    frame = re.search(rb"frame_words_used = (\d+) : i32", ir)
    if first < 0 or last > 1048576 or frame is None or 0x84000 + 4 * int(frame.group(1)) != external_end:
        raise ValueError("program has an unadmitted private spill or VMEM extent")

    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        for name in ("source_activation_bf16_words", "activation_fp8", "weight_fp8"):
            row = fixture[name]
            record = capture["arrays"][name]
            if (
                list(row.shape) != record["shape"]
                or str(row.dtype) != record["dtype"]
                or sha(row.tobytes()) != record["sha256"]
            ):
                raise ValueError(f"fixture array differs: {name}")
        a_words = fixture["source_activation_bf16_words"].copy()
        a_fp8 = fixture["activation_fp8"].copy()
        w_fp8 = fixture["weight_fp8"][:2].copy()
    if a_words.shape != (2, 23, 32, 32) or a_fp8.shape != (2, 23, 32, 32) or w_fp8.shape != (2, 23, 32, 32):
        raise ValueError("source panel geometry differs")
    if np.any(a_words[1, :, 18:]) or np.any(a_fp8[1, :, 18:]):
        raise ValueError("M50 padding differs")
    staged_a = a_words.reshape(2, 23, 32, 2, 16).transpose(0, 1, 3, 2, 4).astype("<u2").tobytes()
    staged_w = [w_fp8[n].tobytes() for n in range(2)]
    if (
        sha(staged_a) != source["input_staging_sha256"]
        or [sha(raw) for raw in staged_w] != source["weight_staging_sha256"]
    ):
        raise ValueError("source staging differs")
    output = []
    for m in range(2):
        for n in range(2):
            words = (
                mxu0_target_oracle(a_fp8[m], w_fp8[n])
                if n == 0
                else scale_to_bf16(mxu1_accumulate(a_fp8[m], w_fp8[n], 23))
            )
            if m == 1 and np.any(words[18:]):
                raise ValueError("padded output is not zero")
            output.append(words.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes())
    if [sha(raw) for raw in output] != source["target_oracle_vmem_bytes_sha256"]:
        raise ValueError("independent output oracle differs")

    initial = bytearray((index * 13 + 71) % 256 for index in range(last - first))
    for m in range(2):
        for panel in range(23):
            at = slots[f"activation_{m}_{panel}"] * 4 - first
            src = (m * 23 + panel) * 2048
            initial[at : at + 2048] = staged_a[src : src + 2048]
    for n in range(2):
        for panel in range(23):
            at = slots[f"weight_{n}_{panel}"] * 4 - first
            initial[at : at + 1024] = staged_w[n][panel * 1024 : (panel + 1) * 1024]
    expected = bytearray(initial)
    for m in range(2):
        for n in range(2):
            at = slots[f"gate_output_{m}_{n}"] * 4 - first
            initial[at : at + 2048] = b"\xa5" * 2048
            expected[at : at + 2048] = output[m * 2 + n]
    full_expected = bytearray(b"\xcd" * 1048576)
    full_expected[first:last] = expected
    sample = model["samples"][0]
    busy = sample["unit_busy_cycles"]
    if (
        model["schema"] != "merlin.smolvla_gate_m64n64_mixed_virtual_compiled_model.v1"
        or model["execution_tier"] != "npu_model_only"
        or model["board_runs"]
        or model["model_source"]["revision"] != MODEL_REVISION
        or model["model_source"]["source_check"] != "complete_git_tree"
        or model["compiler_receipt_sha256"] != sha(compile_raw)
        or model["program_sha256"] != sha(image)
        or model["request_digest"] != source["request_digest"]
        or model["output_units"] != [0, 1, 0, 1]
        or not model["exact_target_oracle"]
        or model["private_spill_range"] != [external_end, external_end]
        or model["checked_vmem_bytes"] != 1048576
        or model["requires_dram"]
        or model["dma_bytes"]
        or len(model["samples"]) != 2
        or sample != model["samples"][1]
        or sample["full_vmem_sha256"] != sha(full_expected)
        or sample["output_sha256"] != [sha(raw) for raw in output]
        or busy["DmaExecutionUnit"]
        or min(
            busy[name] for name in ("MatrixExecutionUnitSystolic", "MatrixExecutionUnitInner", "VectorExecutionUnit")
        )
        <= 0
        or sample["mxu0_mxu1_concurrent_busy_cycles"] <= 0
        or sample["instruction_csr"] <= 0
    ):
        raise ValueError("exact mixed-unit two-run model evidence differs")

    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    if model_source_identity(args) != model["model_source"]:
        raise ValueError("selected model source tree differs")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if inventory["selected_sources"]["rtl_revision"] != RTL_REVISION:
        raise ValueError("selected Atlas RTL differs")
    decoded = decode_binary(inventory, image)["instructions"]
    matrix_counts = Counter(row["fields"]["unit"] for row in decoded if row["operation"] == "atlas.mxu_matmul")
    if matrix_counts != {0: 46, 1: 46}:
        raise ValueError(f"mixed useful matmul count differs: {matrix_counts}")
    instructions = [model_instruction(row, inventory, isa) for row in decoded]
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
    core.load_program(InstantiableProgram(instructions))
    core.arch_state.vmem.fill_(0xCD)
    core.arch_state.write_vmem(first, 0, torch.frombuffer(bytearray(initial), dtype=torch.uint8))
    core.arch_state.halted = False
    begin = core.cycle_count
    while not core.is_finished() and core.cycle_count - begin < 300000:
        core.tick()
    if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
        raise RuntimeError("profiled mixed image did not halt and drain")
    core.stop()
    if core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes() != full_expected:
        raise ValueError("profiled replay full VMEM differs")
    kernel_cycles = core.arch_state.read_csrf(0xC11)
    if (
        core.cycle_count - begin != sample["device_cycles"]
        or core.arch_state.read_csrf(0xC01) != sample["instruction_csr"]
        or core.arch_state.read_csrf(0xC10) != 1
        or not 1 <= kernel_cycles <= sample["device_cycles"]
    ):
        raise ValueError("profiled cycle/instret contract differs")
    assets = {
        "vmem-input.bin": bytes(initial[4:-4]),
        "vmem-expected.bin": bytes(expected[4:-4]),
        "imem-program.bin": image,
    }
    script = (HERE / "compiled_gate32_k720_bulk_runner.openocd.tcl.in").read_text()
    replacements = {
        'set case_name "compiler_gate32_k720_bulk"': 'set case_name "compiler_mixed_m50n64_profiled"',
        "set profile_cycles 0": "set profile_cycles 1",
        "set vmem_guard_address 0x20083ffc": f"set vmem_guard_address 0x{VMEM_BASE + first:08x}",
        "set vmem_input_address 0x20084000": f"set vmem_input_address 0x{VMEM_BASE + first + 4:08x}",
        "set vmem_guard_after_address 0x20095c00": f"set vmem_guard_after_address 0x{VMEM_BASE + last - 4:08x}",
        "set vmem_save_bytes 72712": f"set vmem_save_bytes {last - first}",
        "set vmem_payload_bytes 72704": f"set vmem_payload_bytes {last - first - 8}",
        "set imem_bytes 2336": f"set imem_bytes {len(image)}",
        '"gate-k720-[clock seconds]-[pid]"': '"mixed-m50n64-[clock seconds]-[pid]"',
        "@@VMEM_INPUT_SHA@@": sha(assets["vmem-input.bin"]),
        "@@VMEM_EXPECTED_SHA@@": sha(assets["vmem-expected.bin"]),
        "@@PROGRAM_SHA@@": sha(image),
        "@@MODEL_RECEIPT_SHA@@": sha(model_raw),
        "@@MODEL_CYCLES@@": str(kernel_cycles),
        "@@MODEL_INSTRET@@": str(sample["instruction_csr"]),
    }
    for old, new in replacements.items():
        script = replace_once(script, old, new)
    if "@@" in script:
        raise ValueError("runner token unresolved")
    out.mkdir(parents=True)
    for name, raw in assets.items():
        (out / name).write_bytes(raw)
    for name, raw in (
        ("source-receipt.json", source_raw),
        ("compile-receipt.json", compile_raw),
        ("model-receipt.json", model_raw),
        ("fixture-receipt.json", capture_raw),
    ):
        (out / name).write_bytes(raw)
    (out / "run.openocd.tcl").write_text(script)
    prepared = {
        "schema": "merlin.smolvla_mixed_m50n64_profiled_board_preparation.v1",
        "source_receipt_sha256": sha(source_raw),
        "compiler_receipt_sha256": sha(compile_raw),
        "model_receipt_sha256": sha(model_raw),
        "fixture_receipt_sha256": sha(capture_raw),
        "program_sha256": sha(image),
        "program_bytes": len(image),
        "vmem_guard_cpu_address": f"0x{VMEM_BASE + first:08x}",
        "vmem_payload_cpu_address": f"0x{VMEM_BASE + first + 4:08x}",
        "vmem_guard_after_cpu_address": f"0x{VMEM_BASE + last - 4:08x}",
        "vmem_saved_bytes": last - first,
        "vmem_payload_bytes": last - first - 8,
        "imem_cpu_address": f"0x{IMEM_BASE:08x}",
        "imem_saved_bytes": len(image),
        "asset_sha256": {name: sha(raw) for name, raw in assets.items()},
        "runner_sha256": sha(script.encode()),
        "model_kernel_cycles_reference": kernel_cycles,
        "model_instret_reference": sample["instruction_csr"],
        "model_mxu0_mxu1_overlap_cycles": sample["mxu0_mxu1_concurrent_busy_cycles"],
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_ready": True,
        "board_executed": False,
    }
    (out / "preparation.json").write_text(json.dumps(prepared, indent=2) + "\n")
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--compiled-dir", type=Path, required=True)
    parser.add_argument("--model-receipt", type=Path, required=True)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(build(parser.parse_args())))


if __name__ == "__main__":
    main()
