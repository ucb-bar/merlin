#!/usr/bin/env python3
"""Check one compiled Atlas unit tile and measure busy cycles in npu_model."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def bf16(value: float) -> bytes:
    import struct

    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return struct.pack("<H", (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16)


def fixture(case: str, sources: tuple[str, ...]) -> tuple[dict[str, bytes], bytes]:
    # Every FP8 matrix operand is +1; BF16 inputs are selected exactly.
    fp8 = bytes([0x38]) * 1024
    plus_one = bf16(1.0) * 1024
    plus_two = bf16(2.0) * 1024
    minus_one = bf16(-1.0) * 1024
    if case == "mxu1_32x32x32":
        return dict.fromkeys(sources, fp8), bf16(32.0) * 1024
    if case == "mxu0_mxu0_vpu_add":
        return dict.fromkeys(sources, fp8), bf16(64.0) * 1024
    if case == "mxu0_vpu_add":
        return {"a": fp8, "w": fp8, "b": plus_one}, bf16(33.0) * 1024
    if case == "mxu0_vpu_mul":
        return {"a": fp8, "w": fp8, "b": plus_two}, bf16(64.0) * 1024
    if case == "mxu0_vpu_relu":
        return dict.fromkeys(sources, fp8), bf16(32.0) * 1024
    if case == "vpu_add_1tile":
        return {"a": plus_one, "b": plus_two}, bf16(3.0) * 1024
    if case == "vpu_mul_1tile":
        return {"a": plus_one, "b": plus_two}, bf16(2.0) * 1024
    if case == "vpu_relu_1tile":
        return {"a": minus_one}, bf16(0.0) * 1024
    raise ValueError("case has no qualified independent witness")


def measure(args) -> dict:
    import torch
    from atlas_mlir_native.binding import check_io_memory_manifest
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.hardware.dma import DmaExecutionUnit
    from npu_model.hardware.memory_backend import CurveMemoryBackend
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    from merlin.semantic_compiler.model import KernelRequest

    identity = model_source_identity(args)
    root = args.compiled.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    check_io_memory_manifest(manifest)
    request = KernelRequest.from_record(json.loads((root / "source-request.json").read_text()))
    binary = (root / "program.bin").read_bytes()
    if sha(binary) != manifest["binary_sha256"]:
        raise ValueError("compiled image differs from manifest")
    execution = json.loads((root / "execution_plan.json").read_text())
    inventory = json.loads((args.atlas_mlir_root / "docs/selected-variant-inventory.json").read_text())
    decoded = decode_binary(inventory, binary)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    sources = tuple(node.id for node in request.nodes if node.effect in {"input", "constant"})
    real_panel = args.fixture_npz is not None
    if real_panel:
        import numpy as np

        if sources not in {("lhs", "rhs"), ("x", "w", "scale")} or args.fixture_receipt is None:
            raise ValueError("real panel requires the admitted MXU request and fixture receipt")
        fixture_record = json.loads(args.fixture_receipt.read_text())
        if fixture_record["schema"] != "smolvla.atlas_gate_panel.v1" or fixture_record["panel_mnk"] != [32, 32, 32]:
            raise ValueError("fixture is not the pinned SmolVLA gate panel")
        with np.load(args.fixture_npz) as panel:
            arrays = {key: panel[key].copy() for key in ("activation_fp8", "weight_fp8", "expected_bf16_words")}
        for key, array in arrays.items():
            if array.shape != (32, 32) or sha(array.tobytes()) != fixture_record["arrays"][key]["sha256"]:
                raise ValueError("real panel array differs from receipt")
        payloads = {sources[0]: arrays["activation_fp8"].tobytes(), sources[1]: arrays["weight_fp8"].tobytes()}
        expected = arrays["expected_bf16_words"].astype("<u2").tobytes()
        if args.device_scaled:
            if sources != ("x", "w", "scale") or len(manifest["constant_inputs"]) != 1:
                raise ValueError("device-scaled panel requires one declared BF16 constant")
            constant = manifest["constant_inputs"][0]
            payloads["scale"] = (root / constant["path"]).read_bytes()
            if sha(payloads["scale"]) != constant["sha256"] or len(payloads["scale"]) != 2048:
                raise ValueError("device scale constant differs from checked publication")
            if payloads["scale"] != bf16(2.0 ** fixture_record["output_exponent"]) * 1024:
                raise ValueError("device scale constant differs from the fixture's exact exponent")
            expected_physical = (
                arrays["expected_bf16_words"].reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()
            )
        restore_exponent = fixture_record["output_exponent"]
        if restore_exponent != sum(fixture_record[key] - 127 for key in ("activation_e8m0_code", "weight_e8m0_code")):
            raise ValueError("fixture E8M0 exponent fields disagree")
    else:
        payloads, expected = fixture(args.case, sources)
    addresses = execution["input_addresses"]
    output_address = execution["output_addresses"][0]
    if len(addresses) != len(sources) or set(payloads) != set(sources):
        raise ValueError("compiled source ABI differs from fixture")
    base = min(*addresses, output_address) - 64
    end = (
        max(
            *(address + len(payloads[key]) for key, address in zip(sources, addresses, strict=True)),
            output_address + len(expected),
        )
        + 64
    )
    if any(
        address < base + 64 or address + len(payloads[key]) > end - 64
        for key, address in zip(sources, addresses, strict=True)
    ):
        raise ValueError("fixture leaves guard window")
    initial = bytearray((index * 13 + 71) % 256 for index in range(end - base))
    for key, address in zip(sources, addresses, strict=True):
        initial[address - base : address - base + len(payloads[key])] = payloads[key]
    output_start = output_address - base
    output_end = output_start + len(expected)
    if any(
        not (output_end <= address - base or address - base + len(payloads[key]) <= output_start)
        for key, address in zip(sources, addresses, strict=True)
    ):
        raise ValueError("output aliases a source input")
    reference = bytearray(initial)
    if not real_panel or args.device_scaled:
        reference[output_start:output_end] = expected_physical if args.device_scaled else expected
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    if config.dma_memory_backend != "curve" or config.dma_memory_params != {"curves": "ee290sim_vcs_probe.json"}:
        raise ValueError("model memory backend differs from pinned curve")
    torch.set_num_threads(1)
    samples = []
    for _ in range(args.repetitions):
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_dram(base, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        before_cycle_csr = core.arch_state.read_csrf(0xC00)
        before_instruction_csr = core.arch_state.read_csrf(0xC01)
        before = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        start = core.cycle_count
        dma = next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit))
        dma_load_beats = dma_store_beats = 0
        while not core.is_finished() and core.cycle_count - start < args.max_cycles:
            core.tick()
            beat = dma.last_cycle.a
            if beat is not None:
                if beat[2]:
                    dma_store_beats += 1
                else:
                    dma_load_beats += 1
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("model program did not halt and drain")
        core.stop()
        observed = bytes(core.arch_state.read_dram(base, len(initial)).numpy().tobytes())
        if real_panel and not args.device_scaled:
            if observed[:output_start] != initial[:output_start] or observed[output_end:] != initial[output_end:]:
                raise ValueError("real panel input or guard changed")
            raw = np.frombuffer(observed[output_start:output_end], dtype="<u2").reshape(2, 32, 16)
            logical = raw.transpose(1, 0, 2).reshape(32, 32)
            from atlas_mlir_native.already_quantized import restore_bf16

            restored = restore_bf16(logical, np.int32(restore_exponent), np.int32(0))
            matches_fixture = restored.tobytes() == expected
            restored_sha = sha(restored.tobytes())
        else:
            if observed != reference:
                first = next(i for i, (a, b) in enumerate(zip(observed, reference, strict=True)) if a != b)
                raise ValueError(f"output or guard differs at {base + first:#x}")
        cycles = core.cycle_count - start
        busy = {
            type(unit).__name__: unit.busy_cycles - before[type(unit).__name__]
            for unit in core.exus
            if hasattr(unit, "busy_cycles")
        }
        if any(not 0 <= value <= cycles for value in busy.values()):
            raise ValueError("busy cycles exceed complete device interval")
        if not isinstance(dma.backend, CurveMemoryBackend):
            raise ValueError("model did not use the selected curve backend")
        csr_cycles = (core.arch_state.read_csrf(0xC00) - before_cycle_csr) & 0xFFFFFFFF
        csr_instructions = (core.arch_state.read_csrf(0xC01) - before_instruction_csr) & 0xFFFFFFFF
        if csr_cycles != cycles:
            raise ValueError("modeled cycle CSR differs from core interval")
        samples.append(
            {
                "device_cycles": cycles,
                "unit_busy_cycles": busy,
                "cycle_csr_delta": csr_cycles,
                "instruction_csr_delta": csr_instructions,
                "unit_busy_fraction": {key: value / cycles for key, value in busy.items()},
                "output_sha256": sha(observed[output_start:output_end]),
                "dma_load_bytes": dma_load_beats * config.dma_beat_bytes,
                "dma_store_bytes": dma_store_beats * config.dma_beat_bytes,
                **(
                    {
                        "diagnostic_host_restored_sha256": restored_sha,
                        "matches_fixture_after_host_restore": matches_fixture,
                    }
                    if real_panel and not args.device_scaled
                    else {}
                ),
                **({"device_output_exact": True} if args.device_scaled else {}),
            }
        )
    return {
        "schema": "merlin.atlas_unit_tile_model_profile.v1",
        "case": args.case,
        "execution_tier": "npu_model_only",
        "model_source": identity,
        "program_sha256": sha(binary),
        "input_sha256": {key: sha(data) for key, data in payloads.items()},
        "expected_output_sha256": sha(expected),
        "correctness": (
            "exact pretrained fixture output, inputs, constant, and guards"
            if args.device_scaled
            else "inputs and guards exact; fixture match recorded separately after diagnostic host exponent restoration"
            if real_panel
            else "exact output, inputs, and guards"
        ),
        "real_panel": real_panel,
        "host_restoration": "diagnostic only; no device scaling emitted"
        if real_panel and not args.device_scaled
        else None,
        "placement": (
            "all tested arithmetic executes in compiled Atlas code; "
            "host only stages inputs and checks the independent oracle"
        ),
        "transfer_scope": (
            "explicit input DMA loads and output DMA store per launch; "
            "no host arithmetic between accelerator operations"
        ),
        "samples": samples,
        "board_runs": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--fixture-npz", type=Path)
    parser.add_argument("--fixture-receipt", type=Path)
    parser.add_argument("--device-scaled", action="store_true")
    parser.add_argument("--atlas-mlir-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--max-cycles", type=int, default=100000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repetitions < 1 or args.max_cycles < 1 or args.out.exists():
        parser.error("positive repetitions/cycle limit and fresh output required")
    if args.device_scaled and (args.fixture_npz is None or args.fixture_receipt is None):
        parser.error("device-scaled mode requires the pinned NPZ and receipt")
    receipt = measure(args)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"case": args.case, "cycles": [x["device_cycles"] for x in receipt["samples"]]}))


if __name__ == "__main__":
    main()
