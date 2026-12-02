#!/usr/bin/env python3
"""Exact model replay for source-derived expert M50 and selected full-K down N tiles."""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import os
import random
import struct
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from generate_expert_connected_k32 import A_BASE, G_BASE, G_OUT_BASE, S_OUT_BASE, U_BASE, U_OUT_BASE, sha
from generate_expert_full_layer_phases import INPUT_M1_BYTE, OUTPUT_BYTE
from profile_expert_connected_k32 import bf16_from_words, model_weighted_dot


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "phase-dir",
        "gate-up-fixture",
        "gate-up-receipt",
        "down-fixture",
        "down-receipt",
        "activation-fixture",
        "activation-receipt",
        "atlas-source",
        "atlas-bin",
        "model-root",
        "model-git-dir",
        "out",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    p.add_argument("--oracle-lib", type=Path, help="optional differential-checked native ordered FMA accelerator")
    p.add_argument(
        "--export-state-dir",
        type=Path,
        help="fresh directory for seed-317 full VMEM states before and after every phase",
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("output must be fresh")
    if args.export_state_dir is not None:
        if args.export_state_dir.exists():
            p.error("state export directory must be fresh")
        args.export_state_dir.mkdir(parents=True)
    import torch
    from atlas_mlir_native.layout import pack_bf16_pair_halves
    from atlas_mlir_native.pack_lane import pack_bf16_lane
    from npu_model.configs import isa_definition as isa
    from npu_model.configs.hardware.default import DefaultHardwareConfig
    from npu_model.configs.numerics import RtlNumerics
    from npu_model.hardware import Core
    from npu_model.logging import Logger, LoggerConfig
    from npu_model.software.program import InstantiableProgram
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction
    from tools.profile_looped_model import model_source_identity

    torch.set_num_threads(1)
    oracle_meta = {"implementation": "pinned npu_model Python fma_bits"}
    dot = model_weighted_dot
    if args.oracle_lib is not None:
        from npu_model.configs.rtl_math import fma_bits

        library = ctypes.CDLL(str(args.oracle_lib.resolve(strict=True)))
        library.atlas_ordered_fma.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16]
        library.atlas_ordered_fma.restype = ctypes.c_uint16
        library.atlas_ordered_dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        triples = [
            (a, b, c)
            for a in range(256)
            for b in (0, 1, 7, 8, 15, 16, 127, 128, 255)
            for c in (0, 1, 0x7F80, 0xFF80, 0xFFFF)
        ]
        rng = random.Random(317)
        triples.extend((rng.randrange(256), rng.randrange(256), rng.randrange(65536)) for _ in range(100000))
        for a, b, c in triples:
            if library.atlas_ordered_fma(a, b, c) != fma_bits(a, b, c):
                raise ValueError(f"native oracle differs from pinned Python FMA: {a},{b},{c}")

        def native_dot(a: np.ndarray, w: np.ndarray, panels: int) -> np.ndarray:
            if a.shape != (panels, 32, 32) or w.shape != (panels, 32, 32):
                raise ValueError("native dot geometry mismatch")
            ac = np.ascontiguousarray(a, dtype=np.uint8)
            wc = np.ascontiguousarray(w, dtype=np.uint8)
            out = np.empty((32, 32), dtype=np.uint16)
            library.atlas_ordered_dot(ac.ctypes.data, wc.ctypes.data, panels, out.ctypes.data)
            return out

        rng_np = np.random.default_rng(719)
        for panels in (1, 2, 23, 64):
            a = rng_np.integers(0, 256, size=(panels, 32, 32), dtype=np.uint8)
            w = rng_np.integers(0, 256, size=(panels, 32, 32), dtype=np.uint8)
            if not np.array_equal(native_dot(a, w, panels), model_weighted_dot(a, w, panels)):
                raise ValueError(f"native dot differs from pinned Python oracle for K{panels * 32}")
        dot = native_dot
        oracle_source = Path(__file__).with_name("ordered_fma_oracle.cpp")
        oracle_meta = {
            "implementation": "native FMA port differential-checked against pinned npu_model",
            "source_sha256": sha(oracle_source.read_bytes()),
            "library_sha256": sha(args.oracle_lib.read_bytes()),
            "differential_triples": len(triples),
            "differential_dot_panels": [1, 2, 23, 64],
        }

    abi = json.loads((args.phase_dir / "abi.json").read_text())
    if (
        abi["schema"] != "merlin.expert_full_layer_phases.v1"
        or abi["m_blocks"] not in (1, 2)
        or not 1 <= abi["n_tiles"] <= 23
    ):
        raise ValueError("unsupported bounded phase manifest")
    receipts = {
        key: json.loads(path.read_text())
        for key, path in (
            ("gate_up", args.gate_up_receipt),
            ("down", args.down_receipt),
            ("activation", args.activation_receipt),
        )
    }
    paths = {"gate_up": args.gate_up_fixture, "down": args.down_fixture, "activation": args.activation_fixture}
    for key, receipt in receipts.items():
        abi_key = "source_activation_fixture_sha256" if key == "activation" else key + "_fixture_sha256"
        if sha(paths[key].read_bytes()) != receipt["fixture_sha256"] or abi[abi_key] != receipt["fixture_sha256"]:
            raise ValueError(f"{key} source fixture hash mismatch")
    if (
        len(
            {
                r.get("checkpoint_safetensors_sha256", r.get("checkpoint_safetensors_sha256_metadata"))
                for r in receipts.values()
            }
        )
        != 1
        or len({r["checkpoint"] for r in receipts.values()}) != 1
    ):
        raise ValueError("checkpoint drift")
    arrays = {}
    for key, path in paths.items():
        with np.load(path, allow_pickle=False) as z:
            arrays[key] = {name: z[name].copy() for name in z.files}
        for name, value in arrays[key].items():
            recorded = receipts[key]["arrays"][name]
            if list(value.shape) != recorded["shape"] or sha(value.tobytes()) != recorded["sha256"]:
                raise ValueError(f"{key}/{name} source array mismatch")
    gw = arrays["gate_up"]["gate_weight_fp8"]
    uw = arrays["gate_up"]["up_weight_fp8"]
    dw = arrays["down"]["weight_fp8"]
    source = arrays["activation"]["source_activation_bf16_words"]
    if (
        gw.shape != (64, 23, 32, 32)
        or uw.shape != gw.shape
        or dw.shape != (23, 64, 32, 32)
        or source.shape != (50, 720)
    ):
        raise ValueError("expert source geometry mismatch")
    if receipts["gate_up"]["weight_e8m0_code"] != 116 or receipts["down"]["weight_e8m0_code"] != 116:
        raise ValueError("unsupported weight quantization")
    atlas_revision = subprocess.check_output(
        ["git", "-C", str(args.atlas_source), "rev-parse", "HEAD"], text=True
    ).strip()
    if subprocess.check_output(["git", "-C", str(args.atlas_source), "status", "--porcelain"], text=True).strip():
        raise ValueError("compiler source must be clean")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    names = []
    for m in range(abi["m_blocks"]):
        names.extend(f"producer_m{m}_k{k:02d}" for k in range(64))
        names.extend(f"down_m{m}_n{n:02d}_k2048" for n in range(abi["n_tiles"]))
    programs = []
    images = []
    machine_sha = []
    ops = []
    profiled_images = []
    for i, name in enumerate(names):
        virtual = args.phase_dir / (name + ".mlir")
        machine = args.phase_dir / (name + ".compiled.mlir")
        profiled_images.append('atlas.kernel_cycle_profile = "dbg1-c00-delta32-v1"' in machine.read_text())
        if sha(virtual.read_bytes()) != abi["sources_sha256"][virtual.name]:
            raise ValueError("virtual source differs from ABI")
        subprocess.run(
            [
                str(args.atlas_bin / "atlas-opt"),
                "--verify-atlas-machine-stream",
                "--verify-atlas-timing",
                "--verify-atlas-generated-schedule",
                str(machine),
                "-o",
                os.devnull,
            ],
            check=True,
        )
        raw = b"".join(
            struct.pack("<I", int(word, 16))
            for word in subprocess.check_output(
                [str(args.atlas_bin / "atlas-emit"), str(machine)], text=True
            ).splitlines()
        )
        dec = json.loads(
            subprocess.check_output([str(args.atlas_bin / "atlas-emit"), "--program-json", str(machine)], text=True)
        )
        count = Counter(x["operation"] for x in dec["instructions"])
        phase = i % (64 + abi["n_tiles"])
        if (
            len(raw) > 65536
            or count["atlas.dma"]
            or count["atlas.dma_wait"]
            or count["atlas.mxu_matmul"] != (46 if phase < 64 else 64)
        ):
            raise ValueError(f"program admission failed for {name}")
        programs.append(
            InstantiableProgram(
                [model_instruction(row, inventory, isa) for row in decode_binary(inventory, raw)["instructions"]]
            )
        )
        images.append(raw)
        machine_sha.append(sha(machine.read_bytes()))
        ops.append(dict(sorted(count.items())))
    if len(set(profiled_images)) != 1:
        raise ValueError("phase manifest mixes profiled and unprofiled images")
    profiled = profiled_images[0]
    print(f"verified {len(programs)} compiled zero-DMA images", flush=True)
    physical = lambda x: pack_bf16_pair_halves(
        x.contiguous().view(torch.int16).numpy().view(np.uint16).astype("<u2").tobytes()
    )
    padded = np.zeros((2, 32, 736), dtype=np.uint16)
    padded[0, :, :720] = source[:32]
    padded[1, :18, :720] = source[32:]
    panels = padded.reshape(2, 32, 23, 32).transpose(0, 2, 1, 3).copy()
    packed_a = [
        np.fromiter((pack_bf16_lane(int(x), 122) for x in panels[m].flat), dtype=np.uint8, count=23 * 1024).reshape(
            23, 32, 32
        )
        for m in range(abi["m_blocks"])
    ]
    factor = torch.tensor(2.0**-16, dtype=torch.bfloat16)
    half = torch.tensor(0.5, dtype=torch.bfloat16)
    one = torch.tensor(1.0, dtype=torch.bfloat16)
    expected_gate = []
    expected_up = []
    expected_product = []
    expected_down = []
    source_error = []
    for m in range(abi["m_blocks"]):
        gate_m = []
        up_m = []
        product_m = []
        packed_product = []
        for k in range(64):
            gate = RtlNumerics.mul(bf16_from_words(dot(packed_a[m], gw[k], 23)), factor.expand(32, 32))
            up = RtlNumerics.mul(bf16_from_words(dot(packed_a[m], uw[k], 23)), factor.expand(32, 32))
            gh = RtlNumerics.mul(gate, half.expand(32, 32))
            product = RtlNumerics.mul(
                RtlNumerics.mul(gh, RtlNumerics.add(one.expand(32, 32), RtlNumerics.unary("tanh", gh))), up
            )
            words = product.contiguous().view(torch.int16).numpy().view(np.uint16)
            independent = np.fromiter(
                (pack_bf16_lane(int(x), 122) for x in words.flat), dtype=np.uint8, count=1024
            ).reshape(32, 32)
            selected = RtlNumerics.to_fp8(product, 122).contiguous().view(torch.uint8).numpy().copy()
            if not np.array_equal(independent, selected):
                raise ValueError(f"product pack mismatch m{m}/k{k}")
            gate_m.append(physical(gate))
            up_m.append(physical(up))
            product_m.append(physical(product))
            packed_product.append(selected)
        down_m = []
        error_m = []
        for n in range(abi["n_tiles"]):
            ordered = dot(np.stack(packed_product), dw[n], 64)
            down = RtlNumerics.mul(bf16_from_words(ordered), factor.expand(32, 32))
            down_m.append(physical(down))
            rows = 32 if m == 0 else 18
            cols = min(32, 720 - n * 32)
            observed = down[:rows, :cols].float().numpy()
            reference = arrays["activation"]["source_down_output_float32"][
                m * 32 : m * 32 + rows, n * 32 : n * 32 + cols
            ]
            delta = observed - reference
            error_m.append(
                {
                    "m": m,
                    "n": n,
                    "valid_rows": rows,
                    "valid_cols": cols,
                    "source_fp32_mae": float(np.mean(np.abs(delta))),
                    "source_fp32_rmse": float(np.sqrt(np.mean(delta * delta))),
                    "source_fp32_max_abs_error": float(np.max(np.abs(delta))),
                }
            )
        expected_gate.append(gate_m)
        expected_up.append(up_m)
        expected_product.append(product_m)
        expected_down.append(down_m)
        source_error.append(error_m)
        print(f"completed independent ordered oracle for M block {m}", flush=True)
    initial = bytearray(b"\xcd" * 1048576)
    for m in range(2):
        base = A_BASE * 4 if m == 0 else INPUT_M1_BYTE
        for k in range(23):
            start = base + k * 2048
            initial[start : start + 2048] = pack_bf16_pair_halves(panels[m, k].astype("<u2").tobytes())
    for k in range(23):
        initial[G_BASE * 4 + k * 1024 : G_BASE * 4 + (k + 1) * 1024] = gw[0, k].tobytes()
        initial[U_BASE * 4 + k * 1024 : U_BASE * 4 + (k + 1) * 1024] = uw[0, k].tobytes()
    for base in (G_OUT_BASE * 4, U_OUT_BASE * 4):
        initial[base : base + 2048] = b"\xa5" * 2048
    initial[S_OUT_BASE * 4 : S_OUT_BASE * 4 + 64 * 2048] = b"\xa5" * (64 * 2048)
    initial[OUTPUT_BYTE : abi["output_full_end_exclusive"]] = b"\xa5" * (abi["output_full_end_exclusive"] - OUTPUT_BYTE)
    runs = []
    for seed in (317, 719):
        config = DefaultHardwareConfig()
        config.arch_state_config = dataclasses.replace(
            config.arch_state_config, numerics="rtl", randomize_init=True, init_seed=seed
        )
        core = Core(config, Logger(LoggerConfig(filename=os.devnull)))
        core.arch_state.vmem.fill_(0xCD)
        core.arch_state.write_vmem(0, 0, torch.frombuffer(bytearray(initial), dtype=torch.uint8))
        expected = bytearray(initial)
        phases = []
        for i, program in enumerate(programs):
            m = i // (64 + abi["n_tiles"])
            phase = i % (64 + abi["n_tiles"])
            uploads = []
            if phase < 64 and (phase > 0 or m > 0):
                for k in range(23):
                    uploads.extend(
                        (
                            (G_BASE * 4 + k * 1024, gw[phase, k].tobytes()),
                            (U_BASE * 4 + k * 1024, uw[phase, k].tobytes()),
                        )
                    )
            elif phase >= 64:
                n = phase - 64
                for k in range(64):
                    uploads.append((A_BASE * 4 + k * 1024, dw[n, k].tobytes()))
            for addr, raw in uploads:
                if phase < 64 and not (G_BASE * 4 <= addr and addr + len(raw) <= S_OUT_BASE * 4):
                    raise ValueError("bad producer upload")
                if phase >= 64 and not (A_BASE * 4 <= addr and addr + len(raw) <= S_OUT_BASE * 4):
                    raise ValueError("bad down upload")
                core.arch_state.write_vmem(0, addr, torch.frombuffer(bytearray(raw), dtype=torch.uint8))
                expected[addr : addr + len(raw)] = raw
            if bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes()) != expected:
                raise ValueError(f"phase {i} upload changed other VMEM bytes")
            prelaunch_vmem_sha256 = sha(expected)
            if seed == 317 and args.export_state_dir is not None:
                (args.export_state_dir / f"{i:03d}-{names[i]}-prelaunch.vmem.bin").write_bytes(expected)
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
            while not core.is_finished() and core.cycle_count - start < 300000:
                core.tick()
            if not core.is_finished() or any(unit.has_in_flight for unit in core.exus):
                raise RuntimeError(f"phase {i} failed to drain")
            if phase < 64:
                expected[G_OUT_BASE * 4 : G_OUT_BASE * 4 + 2048] = expected_gate[m][phase]
                expected[U_OUT_BASE * 4 : U_OUT_BASE * 4 + 2048] = expected_up[m][phase]
                addr = S_OUT_BASE * 4 + phase * 2048
                value = expected_product[m][phase]
            else:
                n = phase - 64
                addr = OUTPUT_BYTE + (m * 23 + n) * 2048
                value = expected_down[m][n]
            expected[addr : addr + 2048] = value
            observed = bytes(core.arch_state.read_vmem(0, 0, 1048576).numpy().tobytes())
            if observed != expected:
                first = next(j for j, (got, want) in enumerate(zip(observed, expected, strict=True)) if got != want)
                raise ValueError(
                    f"phase {i} full VMEM mismatch at {first:#x}: {observed[first : first + 16].hex()} != {expected[first : first + 16].hex()}"
                )
            if seed == 317 and args.export_state_dir is not None:
                (args.export_state_dir / f"{i:03d}-{names[i]}-postlaunch.vmem.bin").write_bytes(expected)
            cycles = core.cycle_count - start
            cdelta = (core.arch_state.read_csrf(0xC00) - c0) & 0xFFFFFFFF
            idelta = (core.arch_state.read_csrf(0xC01) - i0) & 0xFFFFFFFF
            busy = {
                type(unit).__name__: unit.busy_cycles - busy0[type(unit).__name__]
                for unit in core.exus
                if hasattr(unit, "busy_cycles")
            }
            # A profiled image reads C00 in its entry/exit sequence. In the
            # pinned model the external C00 bracket omits the two ticks spent
            # retiring those reads, while Core.cycle_count includes them.
            expected_counter_offset = 2 if profiled else 0
            if cycles - cdelta != expected_counter_offset or idelta <= 0 or busy["DmaExecutionUnit"]:
                raise ValueError("counter or DMA failure")
            kernel_cycles = core.arch_state.read_csrf(0xC11) if profiled else None
            if profiled and (
                core.arch_state.read_csrf(0xC10) != 1
                or kernel_cycles is None
                or not cycles - 16 <= kernel_cycles <= cycles
            ):
                raise ValueError(f"phase {i} DBG1 kernel-cycle profile failed")
            phases.append(
                {
                    "phase": names[i],
                    "cycles": cycles,
                    "cycle_csr_delta32": cdelta,
                    "instret": idelta,
                    "kernel_cycle_delta32_dbg1": kernel_cycles,
                    "immutable_upload_bytes": sum(len(x) for _, x in uploads),
                    "program_sha256": sha(images[i]),
                    "prelaunch_full_vmem_sha256": prelaunch_vmem_sha256,
                    "unit_busy_cycles": busy,
                    "output_sha256": sha(value),
                    "full_vmem_sha256": sha(observed),
                }
            )
            if (i + 1) % 16 == 0 or i + 1 == len(programs):
                print(f"seed {seed}: replayed {i + 1}/{len(programs)} phases", flush=True)
        core.stop()
        runs.append(phases)
    if runs[0] != runs[1]:
        raise ValueError("seeded runs differ")
    cycles = sum(x["cycles"] for x in runs[0])
    busy_mxu = sum(x["unit_busy_cycles"]["MatrixExecutionUnitSystolic"] for x in runs[0])
    busy_vpu = sum(x["unit_busy_cycles"]["VectorExecutionUnit"] for x in runs[0])
    valid_rows = 32 if abi["m_blocks"] == 1 else 50
    valid_cols = min(abi["n_tiles"] * 32, 720)
    useful = 2 * valid_rows * 2048 * 720 + valid_rows * valid_cols * 2048
    result = {
        "schema": "merlin.expert_full_layer_bounded_model.v1",
        "execution_tier": "npu_model_only",
        "board_runs": 0,
        "output_scope": f"M{valid_rows}, first {valid_cols} N columns, complete connected K2048",
        "checkpoint_safetensors_sha256": receipts["activation"]["checkpoint_safetensors_sha256"],
        "source_fixtures": {k: r["fixture_sha256"] for k, r in receipts.items()},
        "abi_sha256": sha((args.phase_dir / "abi.json").read_bytes()),
        "virtual_sha256": abi["sources_sha256"],
        "machine_sha256": machine_sha,
        "program_sha256": [sha(x) for x in images],
        "program_bytes": [len(x) for x in images],
        "operation_counts": ops,
        "atlas_compiler_revision": atlas_revision,
        "atlas_opt_sha256": sha((args.atlas_bin / "atlas-opt").read_bytes()),
        "atlas_emit_sha256": sha((args.atlas_bin / "atlas-emit").read_bytes()),
        "model_source": model_source_identity(args),
        "random_init_seeds": [317, 719],
        "measurement_window_id": (
            "atlas.dbg1_c00_delta32.v1" if profiled else "npu_model.program_start_to_drained_ecall.v1"
        ),
        "memory_path_id": "npu_model.pinned_74982e7c_vmem_only.v1",
        "state_export": (
            {
                "directory": str(args.export_state_dir.resolve()),
                "seed": 317,
                "prelaunch_name": "{phase_index:03d}-{phase}-prelaunch.vmem.bin",
                "postlaunch_name": "{phase_index:03d}-{phase}-postlaunch.vmem.bin",
                "bytes_per_image": 1048576,
            }
            if args.export_state_dir is not None
            else None
        ),
        "vmem_capacity_bytes": 1048576,
        "vmem_external_end_exclusive": abi["external_end_exclusive"],
        "imem_limit_bytes": 65536,
        "requires_dram": False,
        "dma_instruction_count": 0,
        "host_numerical_intermediate_bytes": 0,
        "physical_upload_transport_qualified": False,
        "memory_check": "every byte of 1 MiB VMEM checked after every upload and every program in two seeds",
        "oracle": "ordered MXU0 RTL fma_bits gate/up K720 and down K2048; BF16 RTL VPU SiLU and FP8 lane pack",
        "ordered_fma_oracle": oracle_meta,
        "quantized_output_vs_source_fp32": source_error,
        "down_output_sha256": [[sha(x) for x in row] for row in expected_down],
        "device_cycles_excluding_uploads": cycles,
        "useful_final_macs": useful,
        "useful_final_macs_per_device_cycle": useful / cycles,
        "aggregate_mxu0_busy_duty": busy_mxu / cycles,
        "aggregate_vpu_busy_duty": busy_vpu / cycles,
        "runs": runs,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "cycles": cycles,
                "down_output_sha256": result["down_output_sha256"],
                "max_image_bytes": max(map(len, images)),
            }
        )
    )


if __name__ == "__main__":
    main()
