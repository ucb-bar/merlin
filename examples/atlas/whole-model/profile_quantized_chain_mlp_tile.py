#!/usr/bin/env python3
"""Replay one complete TorchAO-chain expert MLP down tile across 65 images."""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from generate_expert_connected_k32 import A_BASE, G_BASE, G_OUT_BASE, S_OUT_BASE, U_BASE, U_OUT_BASE, sha
from profile_expert_connected_k32 import bf16_from_words, model_weighted_dot


def _physical_bf16(value) -> bytes:
    from atlas_mlir_native.layout import pack_bf16_pair_halves

    words = value.contiguous().view(torch.int16).numpy().view(np.uint16).astype("<u2")
    return pack_bf16_pair_halves(words.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "fixture",
        "fixture-receipt",
        "phase-dir",
        "compiled-dir",
        "atlas-source",
        "model-root",
        "model-git-dir",
        "oracle-lib",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--export-state-dir", type=Path, help="Write seed-317 exact 1 MiB VMEM pre/post images for each phase"
    )
    parser.add_argument("--sparse-zero-init", action="store_true")
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("model receipt output must be fresh")
    if args.export_state_dir is not None:
        if args.export_state_dir.exists():
            parser.error("state export directory must be fresh")
        args.export_state_dir.mkdir(parents=True)

    from atlas_mlir_native.pack_lane import pack_bf16_lane
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.configs.numerics import RtlNumerics
    from npu_model.configs.rtl_math import fma_bits
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    torch.set_num_threads(1)
    fixture_receipt = json.loads(args.fixture_receipt.read_text())
    abi = json.loads((args.phase_dir / "abi.json").read_text())
    compiled_manifest = json.loads((args.compiled_dir / "manifest.json").read_text())
    if (
        fixture_receipt.get("schema") != "smolvla.atlas_quantized_chain_expert_mlp_fixture.v1"
        or fixture_receipt.get("quantization_id") != "d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6"
        or sha(args.fixture.read_bytes()) != fixture_receipt["fixture_sha256"]
        or abi.get("schema") != "merlin.smolvla_quantized_chain_mlp_connected_tile.v1"
        or abi["source_fixture_sha256"] != fixture_receipt["fixture_sha256"]
        or abi["source_receipt_sha256"] != sha(args.fixture_receipt.read_bytes())
        or compiled_manifest.get("schema") != "merlin.smolvla_quantized_chain_mlp_compiled_tile.v1"
        or compiled_manifest["source_abi_sha256"] != sha((args.phase_dir / "abi.json").read_bytes())
        or compiled_manifest["phase_names"] != abi["phase_names"]
        or len(abi["phase_names"]) not in (65, 66)
    ):
        raise ValueError("true-chain MLP source or compiled manifest differs")
    with np.load(args.fixture, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    for name, value in arrays.items():
        row = fixture_receipt["arrays"][name]
        if (
            list(value.shape) != row["shape"]
            or str(value.dtype) != row["dtype"]
            or sha(value.tobytes()) != row["sha256"]
        ):
            raise ValueError(f"MLP source array changed: {name}")
    names = abi["phase_names"]
    resident_prepack = abi.get("resident_activation_prepack", False)
    wanted_names = (
        (["prepack_m0_activation"] if resident_prepack else [])
        + [f"producer_m0_k{k:02d}" for k in range(64)]
        + ["down_m0_n00_k2048"]
    )
    if names != wanted_names:
        raise ValueError("MLP phase order differs")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    programs, images, operation_counts = [], [], []
    for i, name in enumerate(names):
        directory = args.compiled_dir / name
        compiler_receipt = json.loads((directory / "receipt.json").read_text())
        source_receipt = json.loads((args.phase_dir / f"{name}.source-receipt.json").read_text())
        image = (directory / "program.bin").read_bytes()
        if (
            compiler_receipt.get("schema") != "merlin.atlas_resident_virtual_compile.v1"
            or compiler_receipt["source_receipt_sha256"]
            != sha((args.phase_dir / f"{name}.source-receipt.json").read_bytes())
            or compiler_receipt["virtual_sha256"] != source_receipt["virtual_sha256"]
            or compiler_receipt["program_sha256"] != sha(image)
            or sha(image) != compiled_manifest["images"][name]["program_sha256"]
            or len(image) > 65536
            or compiler_receipt["selected_rtl_revision"] != inventory["selected_sources"]["rtl_revision"]
            or compiler_receipt["requires_dram"]
            or compiler_receipt["dma_instruction_count"]
            or compiler_receipt.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
        ):
            raise ValueError(f"compiled phase {name} differs or exceeds no-DRAM admission")
        decoded = decode_binary(inventory, image)["instructions"]
        counts = Counter(row["operation"] for row in decoded)
        stage = i - int(resident_prepack)
        expected_matmuls = 0 if stage < 0 else 46 if stage < 64 else 64
        if counts["atlas.mxu_matmul"] != expected_matmuls or any(
            count for operation, count in counts.items() if operation.startswith("atlas.dma")
        ):
            raise ValueError(f"compiled phase {name} lost tile MACs or added DMA")
        programs.append(InstantiableProgram([model_instruction(row, inventory, isa) for row in decoded]))
        images.append(image)
        operation_counts.append(dict(sorted(counts.items())))

    library = ctypes.CDLL(str(args.oracle_lib.resolve(strict=True)))
    library.atlas_ordered_fma.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16]
    library.atlas_ordered_fma.restype = ctypes.c_uint16
    library.atlas_ordered_dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    rng = random.Random(317)
    triples = [(rng.randrange(256), rng.randrange(256), rng.randrange(65536)) for _ in range(20000)]
    triples += [
        (a, b, c)
        for a in (0, 8, 119, 120, 121, 122, 248, 249, 255)
        for b in (0, 8, 119, 120, 121, 122, 248, 249, 255)
        for c in (0, 1, 0x3F80, 0x7F80)
    ]
    if any(library.atlas_ordered_fma(a, b, c) != fma_bits(a, b, c) for a, b, c in triples):
        raise ValueError("native ordered-FMA oracle differs from pinned model RTL")

    def dot(a: np.ndarray, w: np.ndarray, panels: int) -> np.ndarray:
        left = np.ascontiguousarray(a, dtype=np.uint8)
        right = np.ascontiguousarray(w, dtype=np.uint8)
        out = np.empty((32, 32), dtype=np.uint16)
        library.atlas_ordered_dot(left.ctypes.data, right.ctypes.data, panels, out.ctypes.data)
        return out

    rng_np = np.random.default_rng(719)
    for panels in (1, 23, 64):
        left = rng_np.integers(0, 256, size=(panels, 32, 32), dtype=np.uint8)
        right = rng_np.integers(0, 256, size=(panels, 32, 32), dtype=np.uint8)
        if not np.array_equal(dot(left, right, panels), model_weighted_dot(left, right, panels)):
            raise ValueError("native ordered dot differs from pinned Python RTL oracle")
    padded = np.zeros((32, 736), dtype="<u2")
    padded[:, :720] = arrays["activation_bf16_words"][:32]
    panels = padded.reshape(32, 23, 32).transpose(1, 0, 2).copy()
    activation_fp8 = np.fromiter(
        (pack_bf16_lane(int(x), 121) for x in panels.flat), dtype=np.uint8, count=23 * 1024
    ).reshape(23, 32, 32)
    captured_fp8 = np.pad(arrays["activation_fp8"][:32], ((0, 0), (0, 16))).reshape(32, 23, 32).transpose(1, 0, 2)
    if not np.array_equal(activation_fp8, captured_fp8):
        raise ValueError("source MLP activation differs from independent Atlas BF16 lane pack")
    prepacked_cache = np.ascontiguousarray(captured_fp8).tobytes()
    cache_base = abi["activation_fp8_cache_base_byte"] if resident_prepack else None
    if resident_prepack and (
        cache_base != 0xC0800 or abi["activation_fp8_cache_end_exclusive"] != cache_base + len(prepacked_cache)
    ):
        raise ValueError("resident activation FP8 cache extent differs")
    gate_weights = (
        np.pad(arrays["gate_weight_fp8"], ((0, 0), (0, 16))).reshape(64, 32, 23, 32).transpose(0, 2, 1, 3).copy()
    )
    up_weights = np.pad(arrays["up_weight_fp8"], ((0, 0), (0, 16))).reshape(64, 32, 23, 32).transpose(0, 2, 1, 3).copy()
    down_weights = arrays["down_weight_fp8"][:32].reshape(32, 64, 32).transpose(1, 0, 2).copy()
    factor = torch.tensor(2.0**-18, dtype=torch.bfloat16)
    half = torch.tensor(0.5, dtype=torch.bfloat16)
    one = torch.tensor(1.0, dtype=torch.bfloat16)
    expected_gate, expected_up, expected_product, packed_product = [], [], [], []
    source_errors = {name: [] for name in ("gate", "up", "product")}
    for k in range(64):
        gate = RtlNumerics.mul(bf16_from_words(dot(activation_fp8, gate_weights[k], 23)), factor.expand(32, 32))
        up = RtlNumerics.mul(bf16_from_words(dot(activation_fp8, up_weights[k], 23)), factor.expand(32, 32))
        gh = RtlNumerics.mul(gate, half.expand(32, 32))
        product = RtlNumerics.mul(
            RtlNumerics.mul(gh, RtlNumerics.add(one.expand(32, 32), RtlNumerics.unary("tanh", gh))), up
        )
        words = product.contiguous().view(torch.int16).numpy().view(np.uint16)
        independent = np.fromiter((pack_bf16_lane(int(x), 121) for x in words.flat), dtype=np.uint8, count=1024)
        selected = RtlNumerics.to_fp8(product, 121).contiguous().view(torch.uint8).numpy().copy().reshape(-1)
        if not np.array_equal(independent, selected):
            raise ValueError(f"down input FP8 pack differs at hidden tile {k}")
        for name, value in (("gate", gate), ("up", up), ("product", product)):
            reference = arrays[f"{name}_output_fp32" if name != "product" else "product_fp32"][
                :32, k * 32 : (k + 1) * 32
            ]
            delta = value.float().numpy() - reference
            source_errors[name].append(float(np.mean(np.abs(delta))))
        expected_gate.append(_physical_bf16(gate))
        expected_up.append(_physical_bf16(up))
        expected_product.append(_physical_bf16(product))
        packed_product.append(selected.reshape(32, 32))
    down = RtlNumerics.mul(bf16_from_words(dot(np.stack(packed_product), down_weights, 64)), factor.expand(32, 32))
    expected_down = _physical_bf16(down)
    reference_down = arrays["down_output_fp32"][:32, :32]
    down_delta = down.float().numpy() - reference_down
    if not np.isfinite(down_delta).all():
        raise ValueError("connected source/model down output is nonfinite")
    initial = bytearray(1048576) if args.sparse_zero_init else bytearray(b"\xcd" * 1048576)
    for k in range(23):
        initial[A_BASE * 4 + k * 2048 : A_BASE * 4 + (k + 1) * 2048] = _physical_bf16(bf16_from_words(panels[k]))
        initial[G_BASE * 4 + k * 1024 : G_BASE * 4 + (k + 1) * 1024] = gate_weights[0, k].tobytes()
        initial[U_BASE * 4 + k * 1024 : U_BASE * 4 + (k + 1) * 1024] = up_weights[0, k].tobytes()
    initial[G_OUT_BASE * 4 : G_OUT_BASE * 4 + 2048] = b"\xa5" * 2048
    initial[U_OUT_BASE * 4 : U_OUT_BASE * 4 + 2048] = b"\xa5" * 2048
    initial[S_OUT_BASE * 4 : S_OUT_BASE * 4 + 64 * 2048] = b"\xa5" * (64 * 2048)
    output_base = abi["output_base_byte"]
    initial[output_base : output_base + 2048] = b"\xa5" * 2048
    if resident_prepack:
        initial[cache_base : cache_base + len(prepacked_cache)] = b"\xa5" * len(prepacked_cache)
    runs = []
    exported_states = []
    for seed in (317, 719):
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.arch_state.vmem.fill_(0 if args.sparse_zero_init else 0xCD)
        core.arch_state.write_vmem(0, 0, torch.frombuffer(bytearray(initial), dtype=torch.uint8))
        expected = bytearray(initial)
        phases = []
        for i, program in enumerate(programs):
            stage = i - int(resident_prepack)
            uploads = []
            if 0 < stage < 64:
                for k in range(23):
                    uploads.extend(
                        (
                            (G_BASE * 4 + k * 1024, gate_weights[stage, k].tobytes()),
                            (U_BASE * 4 + k * 1024, up_weights[stage, k].tobytes()),
                        )
                    )
            elif stage == 64:
                for k in range(64):
                    uploads.append((A_BASE * 4 + k * 1024, down_weights[k].tobytes()))
            for address, raw in uploads:
                core.arch_state.write_vmem(0, address, torch.frombuffer(bytearray(raw), dtype=torch.uint8))
                expected[address : address + len(raw)] = raw
            prelaunch_sha = sha(expected)
            if core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes() != expected:
                raise ValueError(f"phase {i} host staging changed other VMEM bytes")
            if seed == 317 and args.export_state_dir is not None:
                pre_path = args.export_state_dir / f"{i:03d}_{names[i]}.pre.vmem.bin"
                pre_path.write_bytes(expected)
            core.load_program(program)
            core.ifu.reset()
            core._reset_s1()
            core.arch_state.pc = 0
            core.arch_state.halted = False
            core.arch_state.in_delay_slot = False
            start = core.cycle_count
            c0 = core.arch_state.read_csrf(0xC00)
            i0 = core.arch_state.read_csrf(0xC01)
            busy0 = {type(unit).__name__: unit.busy_cycles for unit in core.exus if hasattr(unit, "busy_cycles")}
            engines = {type(unit).__name__: unit for unit in core.exus if hasattr(unit, "busy_cycles")}
            compute_histogram = {f"{mask:03b}": 0 for mask in range(8)}
            for _ in range(300000):
                if core.is_finished():
                    break
                before = {name: unit.busy_cycles for name, unit in engines.items()}
                compute_before = {
                    name: any(op.kind == "compute" for op in engines[name]._ops)
                    for name in ("MatrixExecutionUnitSystolic", "MatrixExecutionUnitInner")
                }
                core.tick()
                compute_after = {
                    name: any(op.kind == "compute" for op in engines[name]._ops) for name in compute_before
                }
                m0 = compute_before["MatrixExecutionUnitSystolic"] or compute_after["MatrixExecutionUnitSystolic"]
                m1 = compute_before["MatrixExecutionUnitInner"] or compute_after["MatrixExecutionUnitInner"]
                vpu = engines["VectorExecutionUnit"].busy_cycles > before["VectorExecutionUnit"]
                compute_histogram[f"{int(m0)}{int(m1)}{int(vpu)}"] += 1
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError(f"phase {i} failed to halt and drain")
            if stage < 0:
                address, value = cache_base, prepacked_cache
            elif stage < 64:
                expected[G_OUT_BASE * 4 : G_OUT_BASE * 4 + 2048] = expected_gate[stage]
                expected[U_OUT_BASE * 4 : U_OUT_BASE * 4 + 2048] = expected_up[stage]
                address, value = S_OUT_BASE * 4 + stage * 2048, expected_product[stage]
            else:
                address, value = output_base, expected_down
            expected[address : address + len(value)] = value
            observed = core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()
            if observed != expected:
                first = next(j for j, (got, want) in enumerate(zip(observed, expected, strict=True)) if got != want)
                raise ValueError(
                    f"phase {i} exact full-VMEM mismatch at {first:#x}: "
                    f"{observed[first : first + 16].hex()} != {expected[first : first + 16].hex()}"
                )
            if seed == 317 and args.export_state_dir is not None:
                post_path = args.export_state_dir / f"{i:03d}_{names[i]}.post.vmem.bin"
                post_path.write_bytes(observed)
                exported_states.append(
                    {
                        "phase": names[i],
                        "program_sha256": sha(images[i]),
                        "prelaunch_path": pre_path.name,
                        "prelaunch_sha256": prelaunch_sha,
                        "postlaunch_path": post_path.name,
                        "postlaunch_sha256": sha(observed),
                    }
                )
            cycles = core.cycle_count - start
            cdelta = (core.arch_state.read_csrf(0xC00) - c0) & 0xFFFFFFFF
            idelta = (core.arch_state.read_csrf(0xC01) - i0) & 0xFFFFFFFF
            kernel_cycles = core.arch_state.read_csrf(0xC11)
            busy = {
                type(unit).__name__: unit.busy_cycles - busy0[type(unit).__name__]
                for unit in core.exus
                if hasattr(unit, "busy_cycles")
            }
            if (
                cycles - cdelta != 2
                or idelta <= 0
                or busy["DmaExecutionUnit"]
                or core.arch_state.read_csrf(0xC10) != 1
                or not cycles - 16 <= kernel_cycles <= cycles
                or sum(compute_histogram.values()) != cycles
            ):
                raise ValueError(f"phase {i} C00/C01/DBG1 or no-DMA contract failed")
            phases.append(
                {
                    "phase": names[i],
                    "program_sha256": sha(images[i]),
                    "prelaunch_full_vmem_sha256": prelaunch_sha,
                    "full_vmem_sha256": sha(observed),
                    "output_sha256": sha(value),
                    "immutable_upload_bytes": sum(len(raw) for _, raw in uploads),
                    "target_cycles_dbg1": kernel_cycles,
                    "program_cycles": cycles,
                    "cycle_csr_delta32": cdelta,
                    "instret": idelta,
                    "unit_busy_cycles": busy,
                    "mxu_compute_only_vpu_busy_histogram_program_window": compute_histogram,
                }
            )
            if (i + 1) % 16 == 0 or i + 1 == len(programs):
                print(f"seed {seed}: {i + 1}/{len(programs)} connected phases exact", flush=True)
        core.stop()
        runs.append(phases)
    if runs[0] != runs[1]:
        raise ValueError("two seeded connected MLP runs differ")
    if args.export_state_dir is not None:
        state_manifest = {
            "schema": "merlin.smolvla_quantized_chain_mlp_full_vmem_states.v1",
            "source_abi_sha256": sha((args.phase_dir / "abi.json").read_bytes()),
            "compiled_manifest_sha256": sha((args.compiled_dir / "manifest.json").read_bytes()),
            "source_fixture_sha256": fixture_receipt["fixture_sha256"],
            "seed": 317,
            "vmem_bytes_per_image": 1048576,
            "phase_states": exported_states,
        }
        (args.export_state_dir / "manifest.json").write_text(json.dumps(state_manifest, indent=2) + "\n")
    target_cycles = sum(row["target_cycles_dbg1"] for row in runs[0])
    program_cycles = sum(row["program_cycles"] for row in runs[0])
    source_useful_macs = 2 * 32 * 2048 * 720 + 32 * 32 * 2048
    result = {
        "schema": "merlin.smolvla_quantized_chain_mlp_connected_tile_model.v1",
        "scope": "first_flow_step_expert_layer0_m0_down_n0_full_k2048",
        "workload_scope": "diagnostic",
        "diagnostic_kind": "connected_source_tile",
        "resident_activation_prepack": resident_prepack,
        "initial_vmem_fill_byte": 0 if args.sparse_zero_init else 0xCD,
        "interleave_gate_up": abi.get("interleave_gate_up", False),
        "prefetch_up_weight": abi.get("prefetch_up_weight", False),
        "quantization_id": abi["quantization_id"],
        "source_fixture_sha256": fixture_receipt["fixture_sha256"],
        "source_abi_sha256": sha((args.phase_dir / "abi.json").read_bytes()),
        "compiled_manifest_sha256": sha((args.compiled_dir / "manifest.json").read_bytes()),
        "measurement_window_id": "atlas.dbg1_c00_delta32.v1_per_phase",
        "aggregate_window_id": f"sum_of_{len(names)}_atlas.dbg1_c00_delta32.v1_intervals",
        "memory_path_id": "npu_model.pinned_74982e7c_vmem_only.v1",
        "model_source": model_source_identity(args),
        "oracle_library_sha256": sha(args.oracle_lib.read_bytes()),
        "oracle_differential_triples": len(triples),
        "program_sha256": [sha(image) for image in images],
        "program_bytes": [len(image) for image in images],
        "operation_counts": operation_counts,
        "random_init_seeds": [317, 719],
        "runs": runs,
        "target_cycles_sum_excluding_uploads": target_cycles,
        "program_cycles_sum_excluding_uploads": program_cycles,
        "source_useful_mac_count": source_useful_macs,
        "source_unique_activation_pack_elements": 32 * 720,
        "issued_producer_activation_pack_elements_including_padding": 0 if resident_prepack else 2 * 64 * 32 * 736,
        "issued_resident_activation_prepack_elements_including_padding": 23 * 32 * 32 if resident_prepack else 0,
        "issued_down_product_pack_elements": 64 * 32 * 32,
        "issued_vpu_pack_instructions": sum(row.get("atlas.vpu_pack", 0) for row in operation_counts),
        "source_useful_mac_per_target_cycle": source_useful_macs / target_cycles,
        "peak_basis": "structural_nominal",
        "nominal_mxu0_mac_per_cycle": 1024,
        "source_useful_mxu0_peak_fraction": source_useful_macs / (1024 * target_cycles),
        "aggregate_mxu0_all_operation_busy_cycles": sum(
            row["unit_busy_cycles"]["MatrixExecutionUnitSystolic"] for row in runs[0]
        ),
        "compute_only_histogram_window_id": "npu_model.program_start_to_drained_ecall.v1_per_phase",
        "aggregate_mxu0_compute_only_program_cycles": sum(
            count
            for row in runs[0]
            for state, count in row["mxu_compute_only_vpu_busy_histogram_program_window"].items()
            if state[0] == "1"
        ),
        "aggregate_vpu_all_operation_busy_cycles": sum(
            row["unit_busy_cycles"]["VectorExecutionUnit"] for row in runs[0]
        ),
        "immutable_upload_bytes_between_phases": sum(row["immutable_upload_bytes"] for row in runs[0]),
        "initial_activation_and_weight_upload_bytes": 23 * 2048 + 2 * 23 * 1024,
        "host_numerical_intermediate_bytes": 0,
        "output_tile_sha256": sha(expected_down),
        "torchao_source_mae": {name: float(np.mean(value)) for name, value in source_errors.items()},
        "torchao_down_mae": float(np.mean(np.abs(down_delta))),
        "torchao_down_max_abs_error": float(np.max(np.abs(down_delta))),
        "vmem_capacity_bytes": 1048576,
        "max_program_bytes": max(map(len, images)),
        "imem_limit_bytes": 65536,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_runs": 0,
        "physical_upload_transport_qualified": False,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "target_cycles": target_cycles,
                "output_sha256": result["output_tile_sha256"],
                "source_useful_mxu0_peak_fraction": result["source_useful_mxu0_peak_fraction"],
            }
        )
    )


if __name__ == "__main__":
    main()
