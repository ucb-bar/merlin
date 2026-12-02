#!/usr/bin/env python3
"""Replay the complete SmolLM2 (VLM text) layer-0 TorchAO-chain MLP phases in npu_model.

An independent ordered MXU0 FP8 FMA oracle and the pinned RTL BF16 VPU
numerics produce every expected intermediate from the captured operands and
the per-projection E8M0 codes. Two randomized-architectural-state replays
(parallel per phase from the exact oracle chain) must match the full 1 MiB
VMEM after every phase.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import random
from pathlib import Path

import numpy as np
import torch
from generate_expert_connected_k32 import sha
from generate_quantized_chain_lm_mlp_layer_phases import (
    DOWN_TILES,
    HIDDEN,
    HIDDEN_TILES,
    INTERMEDIATE,
    LAYER_TYPE,
    PANELS,
    QUANTIZATION_ID,
    SCHEMA,
    TILE,
    layout,
    load_fixture,
    m_blocks_for,
    output_scale_bits,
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
from profile_quantized_chain_mlp_layer import physical_bf16

FILL = 0xCD
MARK = 0xA5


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
    receipt_raw, fixture_receipt, arrays = load_fixture(args.fixture, args.fixture_receipt)
    rows = fixture_receipt["prefix_rows"]
    m_blocks = m_blocks_for(rows)
    codes = fixture_receipt["scale_codes"]
    act_code, down_code = codes["gate"][0], codes["down"][0]
    regions = layout(m_blocks)
    byte = {name: row["byte"] for name, row in regions.items()}
    abi_raw = (args.phase_dir / "abi.json").read_bytes()
    abi = json.loads(abi_raw)
    names = phase_names(m_blocks)
    if (
        abi.get("schema") != SCHEMA
        or abi.get("layer_type") != LAYER_TYPE
        or abi["source_fixture_sha256"] != fixture_receipt["fixture_sha256"]
        or abi["source_receipt_sha256"] != sha(receipt_raw)
        or abi["phase_names"] != names
        or abi["vmem_regions"] != regions
        or abi["scale_codes"] != codes
    ):
        raise ValueError("VLM text MLP layer source or phase ABI differs")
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
    for panels in (1, PANELS, HIDDEN_TILES):
        left = rng_np.integers(0, 256, size=(panels, 32, 32), dtype=np.uint8)
        right = rng_np.integers(0, 256, size=(panels, 32, 32), dtype=np.uint8)
        if not np.array_equal(dot(left, right, panels), model_weighted_dot(left, right, panels)):
            raise ValueError("native ordered dot differs from pinned Python RTL oracle")

    def tiles_nk(weight: np.ndarray, n_tiles: int, k_panels: int) -> np.ndarray:
        """[N, K] FP8 -> [n_tile, k_panel, 32 (n), 32 (k)] zero-padded MXU weight panels."""
        padded = np.pad(weight, ((0, n_tiles * TILE - weight.shape[0]), (0, k_panels * TILE - weight.shape[1])))
        return np.ascontiguousarray(padded.reshape(n_tiles, TILE, k_panels, TILE).transpose(0, 2, 1, 3))

    gate_weights = tiles_nk(arrays["gate_weight_fp8"], HIDDEN_TILES, PANELS)
    up_weights = tiles_nk(arrays["up_weight_fp8"], HIDDEN_TILES, PANELS)
    down_weights = tiles_nk(arrays["down_weight_fp8"], DOWN_TILES, HIDDEN_TILES)

    def factor(kind: str) -> torch.Tensor:
        bits = np.array([output_scale_bits(codes[kind])], dtype=np.uint16)
        return bf16_from_words(bits).reshape(()).expand(32, 32)

    gate_factor, up_factor, down_factor = factor("gate"), factor("up"), factor("down")
    half = torch.tensor(0.5, dtype=torch.bfloat16).expand(32, 32)
    one = torch.tensor(1.0, dtype=torch.bfloat16).expand(32, 32)

    initial = bytearray([FILL]) * 1048576
    block = []
    errors = {name: [] for name in ("gate", "up", "product", "down")}
    reference_abs = {name: [] for name in errors}
    down_max_error = 0.0
    for m in range(m_blocks):
        row_slice = slice(TILE * m, min(rows, TILE * (m + 1)))
        valid = row_slice.stop - row_slice.start
        padded = np.zeros((TILE, PANELS * TILE), dtype="<u2")
        padded[:valid, :HIDDEN] = arrays["activation_bf16_words"][row_slice]
        panels = padded.reshape(TILE, PANELS, TILE).transpose(1, 0, 2).copy()
        activation_fp8 = np.fromiter(
            (pack_bf16_lane(int(x), act_code) for x in panels.flat), dtype=np.uint8, count=PANELS * 1024
        ).reshape(PANELS, 32, 32)
        captured = np.zeros((TILE, PANELS * TILE), dtype=np.uint8)
        captured[:valid, :HIDDEN] = arrays["activation_fp8"][row_slice]
        if not np.array_equal(activation_fp8, captured.reshape(TILE, PANELS, TILE).transpose(1, 0, 2)):
            raise ValueError(f"source activation block {m} differs from independent Atlas BF16 lane pack")
        for k in range(PANELS):
            start = byte[f"activation_bf16_m{m}"] + k * 2048
            initial[start : start + 2048] = physical_bf16(bf16_from_words(panels[k]))
        gate_out, up_out, product_out, packed = [], [], [], []
        for k in range(HIDDEN_TILES):
            gate = RtlNumerics.mul(bf16_from_words(dot(activation_fp8, gate_weights[k], PANELS)), gate_factor)
            up = RtlNumerics.mul(bf16_from_words(dot(activation_fp8, up_weights[k], PANELS)), up_factor)
            gh = RtlNumerics.mul(gate, half)
            product = RtlNumerics.mul(RtlNumerics.mul(gh, RtlNumerics.add(one, RtlNumerics.unary("tanh", gh))), up)
            words = product.contiguous().view(torch.int16).numpy().view(np.uint16)
            independent = np.fromiter(
                (pack_bf16_lane(int(x), down_code) for x in words.flat), dtype=np.uint8, count=1024
            )
            selected = RtlNumerics.to_fp8(product, down_code).contiguous().view(torch.uint8).numpy().reshape(-1)
            if not np.array_equal(independent, selected):
                raise ValueError(f"down input FP8 pack differs at block {m} hidden tile {k}")
            for name, value, key in (
                ("gate", gate, "gate_output_fp32"),
                ("up", up, "up_output_fp32"),
                ("product", product, "product_fp32"),
            ):
                reference = arrays[key][row_slice, k * TILE : (k + 1) * TILE]
                errors[name].append(float(np.abs(value.float().numpy()[:valid] - reference).sum()))
                reference_abs[name].append(float(np.abs(reference).sum()))
            gate_out.append(physical_bf16(gate))
            up_out.append(physical_bf16(up))
            product_out.append(physical_bf16(product))
            packed.append(selected.reshape(32, 32))
        stacked = np.ascontiguousarray(np.stack(packed))
        down_out = []
        for n in range(DOWN_TILES):
            down = RtlNumerics.mul(bf16_from_words(dot(stacked, down_weights[n], HIDDEN_TILES)), down_factor)
            cols = min(TILE, HIDDEN - n * TILE)
            reference = arrays["down_output_fp32"][row_slice, n * TILE : n * TILE + cols]
            delta = down.float().numpy()[:valid, :cols] - reference
            if not np.isfinite(delta).all():
                raise ValueError("connected source/model down output is nonfinite")
            errors["down"].append(float(np.abs(delta).sum()))
            reference_abs["down"].append(float(np.abs(reference).sum()))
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
    initial[byte["gate_weight"] : byte["gate_weight"] + PANELS * 1024] = gate_weights[0].tobytes()
    initial[byte["up_weight"] : byte["up_weight"] + PANELS * 1024] = up_weights[0].tobytes()
    marked = ["gate_output", "up_output", "product"]
    marked += [f"activation_fp8_m{m}" for m in range(m_blocks)] + [f"output_m{m}" for m in range(m_blocks)]
    for name in marked:
        initial[byte[name] : byte[name] + regions[name]["bytes"]] = bytes([MARK]) * regions[name]["bytes"]

    def gate_up_uploads(k: int) -> tuple[Upload, ...]:
        return (
            Upload(byte["gate_weight"], gate_weights[k].tobytes()),
            Upload(byte["up_weight"], up_weights[k].tobytes()),
        )

    specs = []
    for m in range(m_blocks):
        specs.append(PhaseSpec((), ((byte[f"activation_fp8_m{m}"], block[m]["cache"]),), expected_matmuls=0))
    for m in range(m_blocks):
        for k in range(HIDDEN_TILES):
            specs.append(
                PhaseSpec(
                    () if m == 0 and k == 0 else gate_up_uploads(k),
                    (
                        (byte["gate_output"], block[m]["gate"][k]),
                        (byte["up_output"], block[m]["up"][k]),
                        (byte["product"] + k * 2048, block[m]["product"][k]),
                    ),
                    expected_matmuls=2 * PANELS,
                )
            )
        for n in range(DOWN_TILES):
            specs.append(
                PhaseSpec(
                    (Upload(byte["down_weight"], down_weights[n].tobytes()),),
                    ((byte[f"output_m{m}"] + n * 2048, block[m]["down"][n]),),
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
    useful = 2 * rows * INTERMEDIATE * HIDDEN + rows * HIDDEN * INTERMEDIATE
    summary = summarize(runs, images)
    target = summary["target_cycles_sum_excluding_uploads"]
    valid_outputs = {"gate": rows * INTERMEDIATE, "up": rows * INTERMEDIATE, "product": rows * INTERMEDIATE}
    valid_outputs["down"] = rows * HIDDEN
    result = {
        "schema": MODEL_SCHEMA,
        "layer_type": abi["layer_type"],
        "scope": f"prefix_vlm_text_layer0_mlp_complete_m{rows}_n{HIDDEN}",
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
        "source_rows": rows,
        "m_blocks": m_blocks,
        "padded_rows": m_blocks * TILE,
        "scale_codes": codes,
        "output_scale_bits": {kind: output_scale_bits(codes[kind]) for kind in ("gate", "up", "down")},
        "operation_counts": operation_counts,
        "runs": runs,
        **summary,
        "source_useful_mac_count": useful,
        "source_useful_mac_per_target_cycle": useful / target,
        "peak_basis": "structural_nominal",
        "nominal_mxu0_mac_per_cycle": 1024,
        "source_useful_mxu0_peak_fraction": useful / (1024 * target),
        "padded_mxu0_mac_count": 3 * m_blocks * TILE * INTERMEDIATE * HIDDEN,
        "host_numerical_intermediate_bytes": 0,
        "layer_output_sha256": sha(b"".join(tile for m in range(m_blocks) for tile in block[m]["down"])),
        "torchao_source_mae": {name: sum(errors[name]) / valid_outputs[name] for name in errors},
        "torchao_source_mean_abs_reference": {name: sum(reference_abs[name]) / valid_outputs[name] for name in errors},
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
