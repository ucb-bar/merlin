#!/usr/bin/env python3
"""Model-check a native staged gate32 image and its BF16 input byte ABI.

Physical BF16 pair-halves input is the selected native ABI. The row-major
diagnostic records the known wrong staging behavior with --record-mismatch.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def physical_bf16(logical) -> bytes:
    return logical.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled", type=Path, required=True)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--input-layout", choices=("physical", "row-major"), default="physical")
    parser.add_argument("--record-mismatch", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output receipt must be fresh")

    import numpy as np
    import torch
    from atlas_mlir_native.layout import pack_bf16_pair_halves
    from atlas_mlir_native.reference import mxu1_cap448_lane
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.hardware import Core
    from npu_model.hardware.dma import DmaExecutionUnit
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    folder = args.compiled.resolve()
    manifest = json.loads((folder / "manifest.json").read_text())
    plan = json.loads((folder / "execution_plan.json").read_text())
    binary = (folder / "program.bin").read_bytes()
    if (
        manifest["binary_sha256"] != sha(binary)
        or manifest["schema"] != "atlas.native_resident_graph_compilation.v1"
        or plan["operation"] != "mixed_tile_staged"
        or plan["launches_per_invocation"] != 1
        or [row["nodes"] for row in plan["regions"]] != [["packed"], ["dot"], ["output"]]
    ):
        raise ValueError("unexpected native resident image")
    fixture = json.loads(args.fixture_receipt.read_text())
    if (
        fixture["schema"] != "smolvla.atlas_gate_panel.v1"
        or fixture["panel_mnk"] != [32, 32, 32]
        or (fixture["activation_e8m0_code"], fixture["weight_e8m0_code"]) != (122, 116)
        or sha(args.fixture_npz.read_bytes()) != fixture["fixture_sha256"]
    ):
        raise ValueError("wrong pinned pretrained fixture")
    with np.load(args.fixture_npz, allow_pickle=False) as panel:
        arrays = {
            key: panel[key].copy()
            for key in ("source_activation_bf16_words", "activation_fp8", "weight_fp8", "expected_bf16_words")
        }
    for key in ("activation_fp8", "weight_fp8", "expected_bf16_words"):
        if arrays[key].shape != (32, 32) or sha(arrays[key].tobytes()) != fixture["arrays"][key]["sha256"]:
            raise ValueError(f"fixture {key} differs")
    source = arrays["source_activation_bf16_words"]
    if source.shape != (32, 32) or source.dtype != np.dtype("uint16"):
        raise ValueError("wrong source BF16 activation")
    activation = arrays["activation_fp8"]
    weight = arrays["weight_fp8"]
    source_logical = source.astype("<u2").tobytes()
    source_physical = pack_bf16_pair_halves(source_logical)
    expected_fixture = physical_bf16(arrays["expected_bf16_words"])
    scale_raw = bytes.fromhex("8037") * 1024
    expected_staged_permutation = activation.reshape(2, 32, 16).transpose(1, 0, 2).tobytes()
    constants = {row["node_id"]: (folder / row["path"]).read_bytes() for row in manifest["constant_inputs"]}
    if constants != {"weight": weight.tobytes(), "scale": scale_raw}:
        raise ValueError("native constants differ from TorchAO weight or BF16 scale")
    inputs = {"x": source_physical if args.input_layout == "physical" else source_logical, **constants}
    input_addresses = {row["node"]: row["address"] for row in plan["inputs"]}
    buffers = {row["node"]: row for row in plan["buffers"]}
    if set(inputs) != set(input_addresses) or not {"packed", "dot", "output"} <= set(buffers):
        raise ValueError("unexpected staged region ABI")
    packed_address = buffers["packed"]["address"]
    dot_address = buffers["dot"]["address"]
    output_address = buffers["output"]["address"]
    base = min(row["address"] for row in plan["buffers"]) - 64
    end = max(row["address"] + row["bytes"] for row in plan["buffers"]) + 64
    initial = bytearray((index * 13 + 71) % 256 for index in range(end - base))
    for key, raw in inputs.items():
        address = input_addresses[key] - base
        initial[address : address + len(raw)] = raw
    initial[output_address - base : output_address - base + 2048] = b"\xa5" * 2048

    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    instructions = [model_instruction(row, inventory, isa) for row in decode_binary(inventory, binary)["instructions"]]
    identity = model_source_identity(args)
    config = DefaultHardwareConfig()
    config.arch_state_config = dataclasses.replace(
        config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=317
    )
    torch.set_num_threads(1)
    target_dot_logical = np.array(
        [
            mxu1_cap448_lane(tuple(map(int, activation[row])), tuple(map(int, weight[col])))
            for row in range(32)
            for col in range(32)
        ],
        dtype="<u2",
    ).reshape(32, 32)
    if not np.all((((target_dot_logical >> 7) & 255) >= 17) & (((target_dot_logical >> 7) & 255) <= 254)):
        raise ValueError("independent target MXU1 output outside exact BF16 scale domain")
    target_mxu1_output = physical_bf16((target_dot_logical.astype(np.int32) - 0x800).astype("<u2"))
    samples = []
    for _ in range(2):
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.load_program(InstantiableProgram(instructions))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_dram(base, torch.frombuffer(initial, dtype=torch.uint8))
        core.arch_state.halted = False
        before = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
        dma = next(unit for unit in core.exus if isinstance(unit, DmaExecutionUnit))
        staged = None
        start = core.cycle_count
        while not core.is_finished() and core.cycle_count - start < 100000:
            core.tick()
            beat = dma.last_cycle.a
            if staged is None and beat is not None and beat[2] and beat[1] == dot_address:
                staged = bytes(core.arch_state.read_dram(packed_address, 1024).numpy().tobytes())
        if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
            raise RuntimeError("resident image did not halt and drain")
        core.stop()
        if staged is None:
            raise ValueError("packed boundary was not observed before dot store")
        observed = bytes(core.arch_state.read_dram(base, len(initial)).numpy().tobytes())
        for key, raw in inputs.items():
            offset = input_addresses[key] - base
            if observed[offset : offset + len(raw)] != raw:
                raise ValueError(f"resident input {key} was modified")
        if observed[:64] != initial[:64] or observed[-64:] != initial[-64:]:
            raise ValueError("resident DRAM guard was modified")
        packed_logical = staged == activation.tobytes()
        if not packed_logical and staged != expected_staged_permutation:
            raise ValueError("staged FP8 differs by more than the diagnosed row permutation")
        dot = observed[dot_address - base : dot_address - base + 2048]
        physical_input = np.frombuffer(staged, dtype=np.uint8).reshape(32, 32)
        dot_logical = np.array(
            [
                mxu1_cap448_lane(tuple(map(int, physical_input[row])), tuple(map(int, weight[col])))
                for row in range(32)
                for col in range(32)
            ],
            dtype="<u2",
        ).reshape(32, 32)
        if dot != physical_bf16(dot_logical):
            raise ValueError("dot differs from independent MXU1 oracle on staged bytes")
        dot_exponents = (dot_logical >> 7) & 255
        if not np.all((dot_exponents >= 17) & (dot_exponents <= 254)):
            raise ValueError("dot outside exact BF16 power-of-two scale domain")
        target_output = physical_bf16((dot_logical.astype(np.int32) - 0x800).astype("<u2"))
        actual = observed[output_address - base : output_address - base + 2048]
        if actual != target_output:
            raise ValueError("VPU output differs from independent MXU1 dot and exact scale")
        busy = {
            type(unit).__name__: unit.busy_cycles - before[type(unit).__name__]
            for unit in core.exus
            if hasattr(unit, "busy_cycles")
        }
        samples.append(
            {
                "device_cycles": core.cycle_count - start,
                "cycle_csr_delta": core.arch_state.read_csrf(0xC00),
                "instruction_csr_delta": core.arch_state.read_csrf(0xC01),
                "unit_busy_cycles": busy,
                "packed_stage_sha256": sha(staged),
                "packed_stage_logical_exact": packed_logical,
                "packed_stage_permutation_exact": staged == expected_staged_permutation,
                "dot_sha256": sha(dot),
                "output_sha256": sha(actual),
                "mxu1_on_logical_fp8": packed_logical,
                "output_matches_logical_mxu1_oracle": actual == target_mxu1_output,
                "output_matches_pretrained_mxu0_oracle": actual == expected_fixture,
                "pretrained_oracle_mismatch_bytes": sum(
                    left != right for left, right in zip(actual, expected_fixture, strict=True)
                ),
            }
        )
    if samples[0] != samples[1]:
        raise ValueError("model repetitions differ")
    result = {
        "schema": "merlin.gate32_native_resident_model_diagnostic.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "compiled_manifest_sha256": sha((folder / "manifest.json").read_bytes()),
        "program_sha256": sha(binary),
        "program_bytes": len(binary),
        "fixture_sha256": fixture["fixture_sha256"],
        "model_source": identity,
        "input_layout": args.input_layout,
        "source_activation_logical_sha256": sha(source_logical),
        "source_activation_physical_sha256": sha(source_physical),
        "staged_activation_sha256": sha(inputs["x"]),
        "expected_logical_pack_sha256": sha(activation.tobytes()),
        "expected_permuted_pack_sha256": sha(expected_staged_permutation),
        "pretrained_mxu0_output_sha256": sha(expected_fixture),
        "independent_logical_mxu1_output_sha256": sha(target_mxu1_output),
        "stage_layout_mapping_if_row_major_input": "16-byte chunks 0,32,1,33,...,31,63",
        "mxu1_policy": "mxu1-model47-e4m3-cap448-anchor-bf16-seeded-ordered-v1",
        "numerical_scope": "MXU1 policy differs from the pretrained fixture's ordered MXU0 oracle",
        "samples": samples,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if not samples[0]["packed_stage_logical_exact"] and not args.record_mismatch:
        raise SystemExit("BF16 input staging violates native pair-halves ABI; receipt written")
    if args.input_layout == "physical" and not samples[0]["output_matches_logical_mxu1_oracle"]:
        raise SystemExit("native image differs from independent MXU1 output oracle; receipt written")
    print(
        json.dumps(
            {
                "packed_stage_logical_exact": samples[0]["packed_stage_logical_exact"],
                "device_cycles": samples[0]["device_cycles"],
            }
        )
    )


if __name__ == "__main__":
    main()
