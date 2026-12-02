#!/usr/bin/env python3
"""Prepare a guarded profiled head-0 attention slice; never opens JTAG."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from profile_attention32_pretrained_vmem import bf16_to_e4m3_words
from profile_attention_fullkeys_q0_n64_virtual import slots_from_source
from profile_attention_k32_masked_virtual import physical_bf16

HERE = Path(__file__).resolve().parent
TASK_TMP = HERE.parents[3] / ".tmp"
SOURCE = HERE / "attention_fullkeys_q0_n64_virtual.mlir"
SOURCE_RECEIPT = HERE / "fixtures/attention_head0_all_queries/attention.source_receipt.json"
BASELINE_IMAGE = HERE / "fixtures/attention_head0_all_queries/attention.bin"
BASELINE_RECEIPT = HERE / "attention_fullkeys_q0_n64_virtual_optimized_receipt.json"
FIXTURE = HERE / "fixtures/attention_all_v/full_head/full_head.npz"
FIXTURE_RECEIPT = HERE / "fixtures/attention_all_v/full_head/receipt.json"
TARGET = HERE / "attention_fullkeys_q0_n64_virtual_target.bin"
RTL_REVISION = "0079c0541111197741a231c002e3843fa6f545b2"
MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"
VMEM_START = 0x84000
VMEM_END = 0x93800
VMEM_BYTES = VMEM_END - VMEM_START
VMEM_BASE = 0x20000000


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def source_payload() -> tuple[bytes, bytes, bytes, dict]:
    virtual = SOURCE.read_bytes()
    capture = json.loads(FIXTURE_RECEIPT.read_text())
    source_receipt = json.loads(SOURCE_RECEIPT.read_text())
    baseline = json.loads(BASELINE_RECEIPT.read_text())
    if (
        capture["schema"] != "smolvla.atlas_attention_full_head_source.v1"
        or sha(FIXTURE.read_bytes()) != capture["fixture_sha256"]
        or source_receipt["virtual_sha256"] != sha(virtual)
        or source_receipt["full_head_fixture_sha256"] != capture["fixture_sha256"]
        or baseline["source_sha256"] != sha(virtual)
        or baseline["program_sha256"] != sha(BASELINE_IMAGE.read_bytes())
        or baseline["target_sha256"] != sha(TARGET.read_bytes())
        or baseline["selected_rtl_revision"] != RTL_REVISION
        or baseline["requires_dram"]
        or not all(
            s["independent_p_pack_exact"]
            and s["independent_pv_scale_exact"]
            and s["independent_hand_stream_p_pv_first_tile_exact"]
            for s in baseline["samples"]
        )
    ):
        raise ValueError("attention source, baseline model or independent target differs")
    slots = slots_from_source(virtual.decode())
    spans = sorted((address, address + size) for address, size in slots.values())
    if spans[0][0] != VMEM_START or spans[-1][1] != VMEM_END or sum(b - a for a, b in spans) != VMEM_BYTES:
        raise ValueError("attention resident slots no longer fill admitted VMEM window")
    if any(a[1] != b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("attention resident slots have a gap")
    with np.load(FIXTURE, allow_pickle=False) as fixture:
        for name, spec in capture["arrays"].items():
            value = fixture[name]
            if (
                ("shape" in spec and list(value.shape) != spec["shape"])
                or str(value.dtype) != spec["dtype"]
                or sha(value.tobytes()) != spec["sha256"]
            ):
                raise ValueError(f"source array {name} differs")
        q_words = fixture["q_source_bf16_words"][:32, :].copy()
        q_fp8 = fixture["q_fp8"][:32, :].copy()
        kt = fixture["kt_fp8"].copy()
        v = fixture["v_fp8"][:, :64].copy()
        mask = fixture["mask"][:32, :].copy()
    if not np.array_equal(mask, np.arange(163)[None, :] < 114 + np.arange(32)[:, None]):
        raise ValueError("source attention mask differs")
    if not np.array_equal(bf16_to_e4m3_words(q_words, 121), q_fp8):
        raise ValueError("Q BF16 to FP8 capture differs")
    payload = bytearray(b"\xcd" * VMEM_BYTES)

    def stage(name: str, raw: bytes) -> None:
        address, size = slots[name]
        if len(raw) != size:
            raise ValueError(f"{name} has {len(raw)} bytes, expected {size}")
        payload[address - VMEM_START : address - VMEM_START + size] = raw

    kt_pad = np.pad(kt, ((0, 0), (0, 29)))
    v_pad = np.pad(v, ((0, 29), (0, 0)))
    mask_pad = np.pad(mask, ((0, 0), (0, 29)))
    for half in range(2):
        stage(f"q{half}", physical_bf16(q_words[:, half * 32 : (half + 1) * 32]))
    for tile in range(6):
        for half in range(2):
            panel = kt_pad[half * 32 : (half + 1) * 32, tile * 32 : (tile + 1) * 32]
            stage(f"k{tile}_{half}", panel.T.tobytes())
        additive = np.where(mask_pad[:, tile * 32 : (tile + 1) * 32], 0, 0xFF80).astype("<u2")
        stage(f"mask{tile}", physical_bf16(additive))
        for output in range(2):
            panel = v_pad[tile * 32 : (tile + 1) * 32, output * 32 : (output + 1) * 32]
            stage(f"v{output}_{tile}", panel.T.tobytes())
        stage(f"p{tile}", b"\xa5" * 1024)
        stage(f"p_bf16_{tile}", b"\xa5" * 2048)
    for output in range(2):
        stage(f"out{output}", b"\xa5" * 2048)
    input_payload = bytes(payload)
    target = TARGET.read_bytes()
    if len(target) != 22528:
        raise ValueError("attention P/PV independent target length differs")
    offset = 0
    for tile in range(6):
        for name in (f"p{tile}", f"p_bf16_{tile}"):
            size = slots[name][1]
            stage(name, target[offset : offset + size])
            offset += size
    for output in range(2):
        name = f"out{output}"
        size = slots[name][1]
        stage(name, target[offset : offset + size])
        offset += size
    if offset != len(target):
        raise ValueError("attention target layout differs")
    initial = bytearray(b"\xcd" * 1048576)
    initial[VMEM_START:VMEM_END] = input_payload
    return bytes(initial), input_payload, bytes(payload), baseline


def model_identity(root: Path, git_dir: Path) -> None:
    git = ["git", "--git-dir", str(git_dir), "--work-tree", str(root)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()
    if revision != MODEL_REVISION or dirty:
        raise ValueError("pinned npu_model revision or clean state differs")


def run_model(image: bytes, initial: bytes, *, seed: int, atlas_source: Path) -> tuple[bytes, dict]:
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram

    sys.path.insert(0, str(atlas_source))
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction

    inventory = json.loads((atlas_source / "docs/selected-variant-inventory.json").read_text())
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, image)["instructions"]]
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
    )
    torch.set_num_threads(1)
    core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
    core.load_program(InstantiableProgram(instructions))
    core.arch_state.write_vmem(0, 0, torch.frombuffer(bytearray(initial), dtype=torch.uint8))
    core.arch_state.halted = False
    start = core.cycle_count
    while not core.is_finished() and core.cycle_count - start < 100000:
        core.tick()
    if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
        raise ValueError("attention image did not halt and drain")
    core.stop()
    observed = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
    result = {
        "device_cycles": core.cycle_count - start,
        "instret": core.arch_state.read_csrf(0xC01),
        "completion_dbg0": core.arch_state.read_csrf(0xC10),
        "kernel_cycle_delta32_dbg1": core.arch_state.read_csrf(0xC11),
        "full_vmem_sha256": sha(observed),
    }
    return observed, result


def prepare(args: argparse.Namespace) -> dict:
    out = args.out.resolve()
    if not out.is_relative_to(TASK_TMP.resolve()) or out.exists():
        raise ValueError("output must be a fresh directory in the task .tmp")
    model_identity(args.model_root, args.model_git_dir)
    if subprocess.check_output(["git", "-C", str(args.atlas_source), "status", "--porcelain"], text=True).strip():
        raise ValueError("Atlas source checkout is dirty")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    if inventory["selected_sources"]["rtl_revision"] != RTL_REVISION:
        raise ValueError("selected RTL revision differs")
    initial, input_payload, expected_payload, baseline = source_payload()
    out.mkdir(parents=True)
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
            "smolvla-head0-attention",
            "--bringup-virtual-ir",
            str(SOURCE),
            "--bringup-source-receipt",
            str(SOURCE_RECEIPT),
            "--bringup-compiler-bin",
            str(args.atlas_bin),
            "--bringup-compiler-source",
            str(args.atlas_source),
            "--output",
            str(out / "compile"),
            "--json",
        ],
        cwd=HERE.parents[2],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    compiled = json.loads((out / "compile/receipt.json").read_text())
    image = (out / "compile/program.bin").read_bytes()
    if (
        compiled["program_sha256"] != sha(image)
        or len(image) > 65536
        or compiled["vmem_bytes"] != 1048576
        or compiled["imem_bytes"] != 65536
        or compiled["selected_rtl_revision"] != RTL_REVISION
        or compiled["dma_instruction_count"]
        or compiled["requires_dram"]
        or compiled["virtual_sha256"] != sha(SOURCE.read_bytes())
        or compiled["source_receipt_sha256"] != sha(SOURCE_RECEIPT.read_bytes())
        or compiled["kernel_cycle_profile"]["schema"] != "atlas.dbg1_c00_delta32.v1"
        or compiled["compiler_pass"] != "--atlas-compile=program-size-limit-bytes=65536 profile-kernel-cycles=true"
    ):
        raise ValueError("profiled compiler image violates source/no-DRAM contract")
    plain = BASELINE_IMAGE.read_bytes()
    samples = []
    for seed in (317, 719):
        baseline_observed, baseline_sample = run_model(plain, initial, seed=seed, atlas_source=args.atlas_source)
        profiled_observed, profile_sample = run_model(image, initial, seed=seed, atlas_source=args.atlas_source)
        if (
            baseline_observed != profiled_observed
            or profiled_observed[VMEM_START:VMEM_END] != expected_payload
            or profile_sample["completion_dbg0"] != 1
            or profile_sample["kernel_cycle_delta32_dbg1"] < 1
            or profile_sample["instret"] != baseline_sample["instret"] + 6
        ):
            raise ValueError(f"profiled attention model/target differs for seed {seed}")
        samples.append({"seed": seed, "baseline": baseline_sample, "profiled": profile_sample})
    if samples[0]["profiled"] != samples[1]["profiled"]:
        raise ValueError("profiled attention differs across randomized model seeds")
    model = {
        "schema": "merlin.attention_q0_n64_profiled_board_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "program_sha256": sha(image),
        "baseline_program_sha256": sha(plain),
        "source_virtual_sha256": sha(SOURCE.read_bytes()),
        "fixture_sha256": sha(FIXTURE.read_bytes()),
        "independent_target_sha256": sha(TARGET.read_bytes()),
        "independent_model_receipt_sha256": sha(BASELINE_RECEIPT.read_bytes()),
        "input_payload_sha256": sha(input_payload),
        "expected_payload_sha256": sha(expected_payload),
        "full_vmem_bytes_checked": 1048576,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "softmax_oracle_limit": "BF16 softmax P has FP32 drift/mask and exact FP8 pack checks, but no independent bit-exact RTL oracle",
        "samples": samples,
    }
    (out / "model_receipt.json").write_text(json.dumps(model, indent=2) + "\n")
    model_delta = samples[0]["profiled"]["kernel_cycle_delta32_dbg1"]
    model_instret = samples[0]["profiled"]["instret"]
    template = (HERE / "attention_q0_n64_profiled_bulk_runner.openocd.tcl.in").read_text()
    replacements = {
        "@@VMEM_INPUT_SHA@@": sha(input_payload),
        "@@VMEM_EXPECTED_SHA@@": sha(expected_payload),
        "@@PROGRAM_SHA@@": sha(image),
        "@@MODEL_RECEIPT_SHA@@": sha((out / "model_receipt.json").read_bytes()),
        "@@MODEL_CYCLES@@": str(model_delta),
        "@@MODEL_INSTRET@@": str(model_instret),
        "@@IMEM_BYTES@@": str(len(image)),
    }
    for token, value in replacements.items():
        if template.count(token) != 1:
            raise ValueError(f"runner token {token} count differs")
        template = template.replace(token, value)
    if "@@" in template:
        raise ValueError("unresolved board runner token")
    (out / "vmem-input.bin").write_bytes(input_payload)
    (out / "vmem-expected.bin").write_bytes(expected_payload)
    (out / "imem-program.bin").write_bytes(image)
    (out / "run.openocd.tcl").write_text(template)
    preparation = {
        "schema": "merlin.attention_q0_n64_profiled_board_preparation.v1",
        "source_scope": "first 32 head-0 queries, full 163 keys, 64 PV columns; captured source Q/K/V staged",
        "mode_flag": "--atlas-bringup-no-dram",
        "profile_flag": "--bringup-profile-kernel-cycles",
        "program_sha256": sha(image),
        "program_bytes": len(image),
        "source_virtual_sha256": sha(SOURCE.read_bytes()),
        "source_receipt_sha256": sha(SOURCE_RECEIPT.read_bytes()),
        "fixture_sha256": sha(FIXTURE.read_bytes()),
        "independent_target_sha256": sha(TARGET.read_bytes()),
        "model_receipt_sha256": sha((out / "model_receipt.json").read_bytes()),
        "vmem_input_sha256": sha(input_payload),
        "vmem_expected_sha256": sha(expected_payload),
        "vmem_payload_bytes": VMEM_BYTES,
        "vmem_backup_bytes": VMEM_BYTES + 8,
        "imem_backup_bytes": len(image),
        "model_kernel_cycles_dbg1": model_delta,
        "model_instret": model_instret,
        "selected_rtl_revision": RTL_REVISION,
        "vmem_capacity_bytes": 1048576,
        "imem_practical_limit_bytes": 65536,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_ready": True,
        "board_executed": False,
    }
    (out / "preparation.json").write_text(json.dumps(preparation, indent=2) + "\n")
    print(json.dumps({"program_sha256": sha(image), "model_cycles_dbg1": model_delta, "model_instret": model_instret}))
    return preparation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
