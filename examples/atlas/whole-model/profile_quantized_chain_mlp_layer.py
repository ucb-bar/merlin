#!/usr/bin/env python3
"""Replay the complete 176-phase TorchAO-chain expert MLP layer in npu_model.

An independent ordered MXU0 FP8 FMA oracle and the pinned RTL BF16 VPU
numerics produce every expected intermediate. Two randomized-architectural
state replays must match the full 1 MiB VMEM after every phase.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import random
from pathlib import Path

import numpy as np
import torch
from generate_expert_connected_k32 import G_BASE, G_OUT_BASE, S_OUT_BASE, U_BASE, U_OUT_BASE, sha
from generate_quantized_chain_mlp_layer_phases import (
    ACTIVATION_BYTE,
    CACHE_BYTE,
    DOWN_TILES,
    HIDDEN_TILES,
    M_BLOCKS,
    OUTPUT_BYTE,
    PANELS,
    QUANTIZATION_ID,
    SCHEMA,
    phase_names,
)
from layer_phase_replay import (
    MODEL_SCHEMA,
    PhaseSpec,
    Upload,
    default_workers,
    load_programs,
    replay,
    replay_parallel,
    summarize,
    write_state_manifest,
)
from profile_expert_connected_k32 import bf16_from_words, model_weighted_dot

ROWS = 50
FILL = 0xCD
MARK = 0xA5


def physical_bf16(value) -> bytes:
    from atlas_mlir_native.layout import pack_bf16_pair_halves

    words = value.contiguous().view(torch.int16).numpy().view(np.uint16).astype("<u2")
    return pack_bf16_pair_halves(words.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "fixture-receipt", "phase-dir", "compiled-dir", "atlas-source", "model-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("model-git-dir", "oracle-lib", "out", "export-state-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument(
        "--workers", type=int, default=-1, help="parallel per-phase replay workers; 0 = sequential, -1 = load-bounded"
    )
    args = parser.parse_args()
    if args.out.exists() or args.export_state_dir.exists():
        parser.error("model receipt and state export must be fresh")

    from atlas_mlir_native.pack_lane import pack_bf16_lane
    from npu_model.configs.numerics import RtlNumerics
    from npu_model.configs.rtl_math import fma_bits
    from tools.profile_looped_model import model_source_identity

    torch.set_num_threads(1)
    receipt_raw = args.fixture_receipt.read_bytes()
    fixture_receipt = json.loads(receipt_raw)
    abi_raw = (args.phase_dir / "abi.json").read_bytes()
    abi = json.loads(abi_raw)
    names = phase_names()
    if (
        fixture_receipt.get("schema") != "smolvla.atlas_quantized_chain_expert_mlp_fixture.v1"
        or fixture_receipt.get("quantization_id") != QUANTIZATION_ID
        or sha(args.fixture.read_bytes()) != fixture_receipt["fixture_sha256"]
        or abi.get("schema") != SCHEMA
        or abi.get("layer_type") != "smolvla_action_expert_mlp"
        or abi["source_fixture_sha256"] != fixture_receipt["fixture_sha256"]
        or abi["source_receipt_sha256"] != sha(receipt_raw)
        or abi["phase_names"] != names
    ):
        raise ValueError("expert MLP layer source or phase ABI differs")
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
    programs, images, operation_counts = load_programs(args.phase_dir, args.compiled_dir, args.atlas_source)

    library = ctypes.CDLL(str(args.oracle_lib.resolve(strict=True)))
    library.atlas_ordered_fma.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16]
    library.atlas_ordered_fma.restype = ctypes.c_uint16
    library.atlas_ordered_dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    rng = random.Random(317)
    triples = [(rng.randrange(256), rng.randrange(256), rng.randrange(65536)) for _ in range(20000)]
    if any(library.atlas_ordered_fma(a, b, c) != fma_bits(a, b, c) for a, b, c in triples):
        raise ValueError("native ordered-FMA oracle differs from pinned model RTL")

    def dot(a: np.ndarray, w: np.ndarray, panels: int) -> np.ndarray:
        left = np.ascontiguousarray(a, dtype=np.uint8)
        right = np.ascontiguousarray(w, dtype=np.uint8)
        out = np.empty((32, 32), dtype=np.uint16)
        library.atlas_ordered_dot(left.ctypes.data, right.ctypes.data, panels, out.ctypes.data)
        return out

    rng_np = np.random.default_rng(719)
    for panels in (1, 23):
        left = rng_np.integers(0, 256, size=(panels, 32, 32), dtype=np.uint8)
        right = rng_np.integers(0, 256, size=(panels, 32, 32), dtype=np.uint8)
        if not np.array_equal(dot(left, right, panels), model_weighted_dot(left, right, panels)):
            raise ValueError("native ordered dot differs from pinned Python RTL oracle")

    gate_weights = np.pad(arrays["gate_weight_fp8"], ((0, 0), (0, 16))).reshape(64, 32, 23, 32).transpose(0, 2, 1, 3)
    up_weights = np.pad(arrays["up_weight_fp8"], ((0, 0), (0, 16))).reshape(64, 32, 23, 32).transpose(0, 2, 1, 3)
    down_padded = np.pad(arrays["down_weight_fp8"], ((0, DOWN_TILES * 32 - 720), (0, 0)))
    down_weights = [
        np.ascontiguousarray(down_padded[n * 32 : (n + 1) * 32].reshape(32, 64, 32).transpose(1, 0, 2))
        for n in range(DOWN_TILES)
    ]
    gate_weights = np.ascontiguousarray(gate_weights)
    up_weights = np.ascontiguousarray(up_weights)
    factor = torch.tensor(2.0**-18, dtype=torch.bfloat16).expand(32, 32)
    half = torch.tensor(0.5, dtype=torch.bfloat16).expand(32, 32)
    one = torch.tensor(1.0, dtype=torch.bfloat16).expand(32, 32)

    initial = bytearray([FILL]) * 1048576
    block = []
    errors = {name: [] for name in ("gate", "up", "product", "down")}
    down_max_error = 0.0
    for m in range(M_BLOCKS):
        rows = slice(32 * m, min(ROWS, 32 * (m + 1)))
        valid = rows.stop - rows.start
        padded = np.zeros((32, PANELS * 32), dtype="<u2")
        padded[:valid, :720] = arrays["activation_bf16_words"][rows]
        panels = padded.reshape(32, PANELS, 32).transpose(1, 0, 2).copy()
        activation_fp8 = np.fromiter(
            (pack_bf16_lane(int(x), 121) for x in panels.flat), dtype=np.uint8, count=PANELS * 1024
        ).reshape(PANELS, 32, 32)
        captured = np.zeros((32, PANELS * 32), dtype=np.uint8)
        captured[:valid, :720] = arrays["activation_fp8"][rows]
        if not np.array_equal(activation_fp8, captured.reshape(32, PANELS, 32).transpose(1, 0, 2)):
            raise ValueError(f"source activation block {m} differs from independent Atlas BF16 lane pack")
        for k in range(PANELS):
            start = ACTIVATION_BYTE[m] + k * 2048
            initial[start : start + 2048] = physical_bf16(bf16_from_words(panels[k]))
        gate_out, up_out, product_out, packed = [], [], [], []
        for k in range(HIDDEN_TILES):
            gate = RtlNumerics.mul(bf16_from_words(dot(activation_fp8, gate_weights[k], PANELS)), factor)
            up = RtlNumerics.mul(bf16_from_words(dot(activation_fp8, up_weights[k], PANELS)), factor)
            gh = RtlNumerics.mul(gate, half)
            product = RtlNumerics.mul(RtlNumerics.mul(gh, RtlNumerics.add(one, RtlNumerics.unary("tanh", gh))), up)
            words = product.contiguous().view(torch.int16).numpy().view(np.uint16)
            independent = np.fromiter((pack_bf16_lane(int(x), 121) for x in words.flat), dtype=np.uint8, count=1024)
            selected = RtlNumerics.to_fp8(product, 121).contiguous().view(torch.uint8).numpy().reshape(-1)
            if not np.array_equal(independent, selected):
                raise ValueError(f"down input FP8 pack differs at block {m} hidden tile {k}")
            for name, value, key in (
                ("gate", gate, "gate_output_fp32"),
                ("up", up, "up_output_fp32"),
                ("product", product, "product_fp32"),
            ):
                reference = arrays[key][rows, k * 32 : (k + 1) * 32]
                errors[name].append(float(np.abs(value.float().numpy()[:valid] - reference).sum()))
            gate_out.append(physical_bf16(gate))
            up_out.append(physical_bf16(up))
            product_out.append(physical_bf16(product))
            packed.append(selected.reshape(32, 32))
        stacked = np.ascontiguousarray(np.stack(packed))
        down_out = []
        for n in range(DOWN_TILES):
            down = RtlNumerics.mul(bf16_from_words(dot(stacked, down_weights[n], HIDDEN_TILES)), factor)
            cols = min(32, 720 - n * 32)
            delta = down.float().numpy()[:valid, :cols] - arrays["down_output_fp32"][rows, n * 32 : n * 32 + cols]
            if not np.isfinite(delta).all():
                raise ValueError("connected source/model down output is nonfinite")
            errors["down"].append(float(np.abs(delta).sum()))
            down_max_error = max(down_max_error, float(np.abs(delta).max()))
            down_out.append(physical_bf16(down))
        block.append(
            {
                "cache": np.ascontiguousarray(activation_fp8).tobytes(),
                "gate": gate_out,
                "up": up_out,
                "product": product_out,
                "down": down_out,
            }
        )
    for k in range(PANELS):
        initial[G_BASE * 4 + k * 1024 : G_BASE * 4 + (k + 1) * 1024] = gate_weights[0, k].tobytes()
        initial[U_BASE * 4 + k * 1024 : U_BASE * 4 + (k + 1) * 1024] = up_weights[0, k].tobytes()
    for start, size in (
        (G_OUT_BASE * 4, 2048),
        (U_OUT_BASE * 4, 2048),
        (S_OUT_BASE * 4, HIDDEN_TILES * 2048),
        (CACHE_BYTE[0], PANELS * 1024),
        (CACHE_BYTE[1], PANELS * 1024),
        (OUTPUT_BYTE[0], DOWN_TILES * 2048),
        (OUTPUT_BYTE[1], DOWN_TILES * 2048),
    ):
        initial[start : start + size] = bytes([MARK]) * size

    def gate_up_uploads(k: int) -> tuple[Upload, ...]:
        return (
            Upload(G_BASE * 4, b"".join(gate_weights[k, p].tobytes() for p in range(PANELS))),
            Upload(U_BASE * 4, b"".join(up_weights[k, p].tobytes() for p in range(PANELS))),
        )

    specs = []
    for m in range(M_BLOCKS):
        specs.append(PhaseSpec((), ((CACHE_BYTE[m], block[m]["cache"]),), expected_matmuls=0))
    for m in range(M_BLOCKS):
        for k in range(HIDDEN_TILES):
            specs.append(
                PhaseSpec(
                    () if m == 0 and k == 0 else gate_up_uploads(k),
                    (
                        (G_OUT_BASE * 4, block[m]["gate"][k]),
                        (U_OUT_BASE * 4, block[m]["up"][k]),
                        (S_OUT_BASE * 4 + k * 2048, block[m]["product"][k]),
                    ),
                    expected_matmuls=2 * PANELS,
                )
            )
        for n in range(DOWN_TILES):
            specs.append(
                PhaseSpec(
                    (Upload(ACTIVATION_BYTE[0], down_weights[n].tobytes()),),
                    ((OUTPUT_BYTE[m] + n * 2048, block[m]["down"][n]),),
                    expected_matmuls=HIDDEN_TILES,
                )
            )
    args.export_state_dir.mkdir(parents=True)
    replay_function = replay if args.workers == 0 else replay_parallel
    extra = {} if args.workers == 0 else {"workers": args.workers if args.workers > 0 else default_workers()}
    runs, exported = replay_function(
        **extra,
        names=names,
        programs=programs,
        images=images,
        operation_counts=operation_counts,
        initial=bytes(initial),
        specs=specs,
        initial_fill=FILL,
        export_dir=args.export_state_dir,
    )
    write_state_manifest(
        args.export_state_dir,
        args.phase_dir,
        args.compiled_dir,
        exported,
        source_fixture_sha256=fixture_receipt["fixture_sha256"],
    )
    useful = 2 * ROWS * 2048 * 720 + ROWS * 720 * 2048
    summary = summarize(runs, images)
    target = summary["target_cycles_sum_excluding_uploads"]
    valid_outputs = {"gate": ROWS * 2048, "up": ROWS * 2048, "product": ROWS * 2048, "down": ROWS * 720}
    result = {
        "schema": MODEL_SCHEMA,
        "layer_type": abi["layer_type"],
        "scope": "first_flow_step_expert_layer0_mlp_complete_m50_n720",
        "workload_scope": "diagnostic",
        "diagnostic_kind": "complete_source_sublayer",
        "quantization_id": QUANTIZATION_ID,
        "source_fixture_sha256": fixture_receipt["fixture_sha256"],
        "source_abi_sha256": sha(abi_raw),
        "compiled_manifest_sha256": sha((args.compiled_dir / "manifest.json").read_bytes()),
        "model_source": model_source_identity(args),
        "oracle_library_sha256": sha(args.oracle_lib.read_bytes()),
        "oracle_differential_triples": len(triples),
        "initial_vmem_fill_byte": FILL,
        "initial_marker_byte": MARK,
        "operation_counts": operation_counts,
        "runs": runs,
        **summary,
        "source_useful_mac_count": useful,
        "source_useful_mac_per_target_cycle": useful / target,
        "peak_basis": "structural_nominal",
        "nominal_mxu0_mac_per_cycle": 1024,
        "source_useful_mxu0_peak_fraction": useful / (1024 * target),
        "host_numerical_intermediate_bytes": 0,
        "layer_output_sha256": sha(b"".join(tile for m in range(M_BLOCKS) for tile in block[m]["down"])),
        "torchao_source_mae": {name: sum(errors[name]) / valid_outputs[name] for name in errors},
        "torchao_down_max_abs_error": down_max_error,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "phases": len(names),
                "target_cycles": target,
                "instret": summary["instret_sum"],
                "useful_mxu0_fraction": result["source_useful_mxu0_peak_fraction"],
                "down_mae": result["torchao_source_mae"]["down"],
            }
        )
    )


if __name__ == "__main__":
    main()
