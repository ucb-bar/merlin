#!/usr/bin/env python3
"""Model-check compiled K2..K5 against coherent source and independent RTL arithmetic."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from build_k_projection_remaining_virtual import SOURCE_CODES, build, source_kinds
from profile_attention32_pretrained_vmem import bf16_to_e4m3_words, bf16_to_float
from profile_attention32_vmem import model_instruction
from profile_attention_k32_masked_virtual import physical_bf16
from profile_kqv_projection_attention_k1_connected import bf16_round, bf16_trunc, bf16_words, ordered_mxu0


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def slots_from_virtual(source: str) -> dict[str, tuple[int, int]]:
    pattern = re.compile(
        r'%([A-Za-z0-9_]+)_slot = "atlas.virtual_slot"\(\) '
        r'\{kind = "(?:bf16|fp8)", words = (\d+) : i32, '
        r'slot_word = (\d+) : i32, purpose = "(?:input|output|scratch)"'
    )
    slots = {name: (int(word) * 4, int(words) * 4) for name, words, word in pattern.findall(source)}
    spans = sorted((address, address + size) for address, size in slots.values())
    if not spans or spans[0][0] < 4096 or spans[-1][1] > 1048576:
        raise ValueError("K producer has a slot outside full-resident VMEM")
    if any(end > following for (_, end), (following, _) in zip(spans, spans[1:])):
        raise ValueError("K producer slots overlap")
    return slots


def block_operands(source: dict[str, np.ndarray], block: int) -> dict[str, np.ndarray]:
    start = block * 32
    end = min(start + 32, 163)
    result: dict[str, np.ndarray] = {}
    cosine = np.zeros((32, 32), dtype=np.uint16)
    sine = np.zeros((32, 32), dtype=np.uint16)
    for tag in source_kinds(block):
        panels = SOURCE_CODES[tag][0]
        a_words = np.zeros((panels, 32, 32), dtype=np.uint16)
        a_fp8 = np.zeros((panels, 32, 32), dtype=np.uint8)
        tag_start, tag_end = (0, 113) if tag == "prefix" else (113, 163)
        lo, hi = max(start, tag_start), min(end, tag_end)
        src = slice(lo - tag_start, hi - tag_start)
        dst = slice(lo - start, hi - start)
        a_words[:, dst] = source[f"{tag}_activation_bf16_words"][:, src]
        a_fp8[:, dst] = source[f"{tag}_activation_fp8"][:, src]
        cosine[dst] = source[f"{tag}_cos_bf16_words"][src]
        sine[dst] = source[f"{tag}_sin_bf16_words"][src]
        result[f"{tag}_a_words"] = a_words
        result[f"{tag}_a_fp8"] = a_fp8
        result[f"{tag}_w_fp8"] = source[f"{tag}_weight_fp8"]
    result["cos_words"] = cosine
    result["sin_words"] = sine
    return result


def target_oracle(operands: dict[str, np.ndarray], block: int, torch) -> dict[str, np.ndarray]:
    pre = []
    prefix_last = None
    for half in range(2):
        branches = []
        for tag in source_kinds(block):
            exponent = -SOURCE_CODES[tag][3]
            words = ordered_mxu0(
                operands[f"{tag}_a_fp8"],
                operands[f"{tag}_w_fp8"][:, half * 32 : (half + 1) * 32],
                exponent,
                torch,
            )
            branches.append(bf16_to_float(words))
            if tag == "prefix":
                prefix_last = words
        value = branches[0] if len(branches) == 1 else bf16_trunc(branches[0] + branches[1])
        pre.append(bf16_words(value, torch))
    x0, x1 = (bf16_to_float(words) for words in pre)
    cosine = bf16_to_float(operands["cos_words"])
    sine = bf16_to_float(operands["sin_words"])
    k0 = bf16_words(bf16_trunc(bf16_round(x0 * cosine, torch) - bf16_round(x1 * sine, torch)), torch)
    k1 = bf16_words(bf16_trunc(bf16_round(x1 * cosine, torch) + bf16_round(x0 * sine, torch)), torch)
    result = {
        "pre0": pre[0],
        "pre1": pre[1],
        "k0_target": bf16_to_e4m3_words(k0, 121),
        "k1_target": bf16_to_e4m3_words(k1, 121),
    }
    if prefix_last is not None and len(source_kinds(block)) == 2:
        result["prefix_tmp"] = prefix_last
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--virtual-dir", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output receipt must be fresh")
    receipt = json.loads(args.receipt.read_text())
    if sha(args.fixture.read_bytes()) != receipt["fixture_sha256"]:
        raise ValueError("K source fixture differs from capture receipt")
    with np.load(args.fixture, allow_pickle=False) as source_file:
        source = {name: source_file[name].copy() for name in source_file.files}
    for name, array in source.items():
        if sha(array.tobytes()) != receipt["arrays"][name]["sha256"]:
            raise ValueError(f"K source array differs: {name}")
    import npu_model
    import torch
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram

    atlas_root = Path(__file__).resolve().parents[4] / "atlas-mlir"
    sys.path.insert(0, str(atlas_root))
    from tools.check_program_decode import decode_binary

    revision = subprocess.check_output(["git", "-C", str(args.model_root), "rev-parse", "HEAD"], text=True).strip()
    if (
        revision != "74982e7c68bd28ba6505b4df37290f198102ccce"
        or subprocess.check_output(["git", "-C", str(args.model_root), "status", "--porcelain"])
        or not Path(npu_model.__file__).resolve().is_relative_to(args.model_root.resolve())
    ):
        raise ValueError("wrong pinned npu_model")
    inventory = json.loads((atlas_root / "docs/selected-variant-inventory.json").read_text())
    programs = []
    images = []
    slots = []
    virtual_shas = []
    machine_shas = []
    temporary = TemporaryDirectory(dir=Path(__file__).resolve().parents[4] / ".tmp")
    for block in (2, 3, 4, 5):
        virtual = args.virtual_dir / f"k{block}.mlir"
        if virtual.read_text() != build(receipt, block):
            raise ValueError(f"K{block} virtual source differs from builder")
        virtual_shas.append(sha(virtual.read_bytes()))
        machine = Path(temporary.name) / f"k{block}.compiled.mlir"
        subprocess.run(
            [
                str(args.atlas_bin / "atlas-opt"),
                "--atlas-compile=program-size-limit-bytes=65536",
                str(virtual),
                "-o",
                str(machine),
            ],
            check=True,
        )
        machine_shas.append(sha(machine.read_bytes()))
        words = subprocess.check_output([str(args.atlas_bin / "atlas-emit"), str(machine)], text=True).splitlines()
        image = b"".join(struct.pack("<I", int(word, 16)) for word in words)
        if image != (args.virtual_dir / f"k{block}.bin").read_bytes() or len(image) > 65536:
            raise ValueError(f"K{block} emitted image differs or exceeds IMEM")
        metadata = json.loads(
            subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(machine)], text=True)
        )
        if (
            any(item["operation"].startswith("atlas.dma") for item in metadata["instructions"])
            or metadata["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]
        ):
            raise ValueError(f"K{block} contains DMA or uses wrong RTL")
        programs.append(
            InstantiableProgram(
                [model_instruction(item, inventory, isa) for item in decode_binary(inventory, image)["instructions"]]
            )
        )
        images.append(image)
        slots.append(slots_from_virtual(virtual.read_text()))
    temporary.cleanup()
    torch.set_num_threads(1)
    operand_sets = [block_operands(source, block) for block in (2, 3, 4, 5)]
    oracles = [target_oracle(operands, block, torch) for block, operands in zip((2, 3, 4, 5), operand_sets)]
    source_error = []
    for block, oracle in zip((2, 3, 4, 5), oracles):
        valid = min(32, 163 - block * 32)
        packed = np.concatenate((oracle["k0_target"], oracle["k1_target"]), axis=1)[:valid]
        error = float(
            np.max(
                np.abs(
                    np.stack(
                        [
                            torch.from_numpy(half).view(torch.float8_e4m3fn).float().numpy()
                            for half in (oracle["k0_target"], oracle["k1_target"])
                        ],
                        axis=1,
                    ).reshape(32, 64)[:valid]
                    * (2.0**-6)
                    - source["source_k_fp32"][block * 32 : block * 32 + valid]
                )
            )
        )
        if not np.isfinite(error) or error > 2.0:
            raise ValueError(f"K{block} target error exceeds bound: {error}")
        if packed.shape != (valid, 64):
            raise ValueError("bad K output shape")
        source_error.append(error)
    runs = []
    for seed in (317, 719):
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        expected = bytearray(b"\xcd" * 1048576)
        core.arch_state.write_vmem(0, 0, torch.frombuffer(expected, dtype=torch.uint8))
        phases = []
        for block, program, slot_map, operands, oracle in zip((2, 3, 4, 5), programs, slots, operand_sets, oracles):

            def stage(name: str, data: bytes) -> None:
                address, size = slot_map[name]
                if len(data) != size:
                    raise ValueError(f"K{block} slot {name} has wrong size")
                expected[address : address + size] = data
                core.arch_state.write_vmem(0, address, torch.frombuffer(data, dtype=torch.uint8))

            for tag in source_kinds(block):
                for panel in range(SOURCE_CODES[tag][0]):
                    stage(f"{tag}_a{panel}", physical_bf16(operands[f"{tag}_a_words"][panel]))
                    for half in range(2):
                        stage(
                            f"{tag}_w{half}_{panel}",
                            operands[f"{tag}_w_fp8"][panel, half * 32 : (half + 1) * 32].tobytes(),
                        )
            stage("cos", physical_bf16(operands["cos_words"]))
            stage("sin", physical_bf16(operands["sin_words"]))
            if bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()) != expected:
                raise ValueError(f"K{block} immutable upload changed unexpected memory")
            core.load_program(program)
            core.ifu.reset()
            core._reset_s1()
            core.arch_state.pc = 0
            core.arch_state.halted = False
            core.arch_state.in_delay_slot = False
            before_cycle = core.cycle_count
            before_instret = core.arch_state.read_csrf(0xC01)
            busy_before = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
            while not core.is_finished() and core.cycle_count - before_cycle < 100000:
                core.tick()
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError(f"K{block} did not halt and drain")
            for name, value in oracle.items():
                kind = "fp8" if name.endswith("target") else "bf16"
                address, size = slot_map[name]
                data = value.tobytes() if kind == "fp8" else physical_bf16(value)
                if len(data) != size:
                    raise ValueError(f"K{block} expected {name} size differs")
                expected[address : address + size] = data
            actual = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
            if actual[2048:] != expected[2048:]:
                first = next(index for index in range(2048, 1048576) if actual[index] != expected[index])
                raise ValueError(f"K{block} full-resident non-PACK VMEM differs at byte {first}")
            phases.append(
                {
                    "block": block,
                    "cycles": core.cycle_count - before_cycle,
                    "instret": core.arch_state.read_csrf(0xC01) - before_instret,
                    "busy": {
                        type(unit).__name__: unit.busy_cycles - busy_before.get(type(unit).__name__, 0)
                        for unit in core.exus
                        if hasattr(unit, "busy_cycles")
                    },
                    "checked_vmem_bytes": 1048576 - 2048,
                    "vmem_sha256": sha(actual),
                    "target_sha256": [sha(oracle[f"k{half}_target"].tobytes()) for half in range(2)],
                }
            )
            expected[:2048] = actual[:2048]
        runs.append({"seed": seed, "phases": phases})
    if any(
        first["vmem_sha256"] != second["vmem_sha256"] for first, second in zip(runs[0]["phases"], runs[1]["phases"])
    ):
        raise ValueError("full 1 MiB VMEM hashes differ between independent seeds")
    result = {
        "schema": "merlin.smolvla_remaining_k_projection_model.v1",
        "execution_tier": "four_registered_compiler_images_sequential_pinned_model",
        "board_runs": 0,
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_capture_receipt_sha256": sha(args.receipt.read_bytes()),
        "model_revision": revision,
        "compiler_tool_sha256": {
            "atlas_opt": sha((args.atlas_bin / "atlas-opt").read_bytes()),
            "atlas_emit": sha((args.atlas_bin / "atlas-emit").read_bytes()),
        },
        "selected_rtl_revision": inventory["selected_sources"]["rtl_revision"],
        "vmem_bytes": 1048576,
        "practical_imem_limit_bytes": 65536,
        "program_sha256": [sha(image) for image in images],
        "program_bytes": [len(image) for image in images],
        "virtual_sha256": virtual_shas,
        "compiled_ir_sha256": machine_shas,
        "source_fp32_max_abs_by_block": source_error,
        "full_vmem_hashes_identical_between_seeds": True,
        "checked_vmem_bytes_per_phase": 1048576 - 2048,
        "excluded_compiler_pack_scratch_bytes": [0, 2048],
        "requires_dram": False,
        "dma_instruction_count": 0,
        "host_numerical_intermediate": False,
        "runs": runs,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"images": result["program_sha256"], "cycles": [p["cycles"] for p in runs[0]["phases"]]}))


if __name__ == "__main__":
    main()
