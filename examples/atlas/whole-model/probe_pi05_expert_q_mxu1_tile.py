"""Compare one real expert Q tile on a hand-scheduled MXU1 continuation.

The native semantic application uses MXU0. This probe uses identical physical
E4M3 inputs for a 32x32 output tile, then checks all MXU1 result cells against
the pinned RTL arithmetic mirror. It does not measure a complete projection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from probe_patch_mxu1_continuation import BASE, TILE_BYTES, measure_candidate, program, run_checked

K_TILES = 32
TILE_WIDTH = 32
TILE_MATRIX_BYTES = K_TILES * TILE_BYTES


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def decode_output(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    bits = np.frombuffer(raw, dtype="<u2").reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32)
    values = (bits.astype("<u4") << 16).view("<f4")
    return bits, values


def error(actual: np.ndarray, reference: np.ndarray) -> dict:
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    return {
        "rms": float(np.sqrt(np.mean(delta * delta))),
        "mean_abs": float(np.mean(np.abs(delta))),
        "max_abs": float(np.max(np.abs(delta))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--native-compiled", type=Path, required=True)
    parser.add_argument("--native-output", type=Path, required=True)
    parser.add_argument("--n-start", type=int, default=0, help="source output column, aligned to 32")
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--merlin-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="47b8599d8ffbe5ddd96059ffe2b5be2427a410f5")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--max-cycles", type=int, default=2_000_000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.repetitions != 2 or args.warmup < 0:
        parser.error("fresh output directory and two repetitions required")
    if args.n_start not in range(0, 2048, 32):
        parser.error("n-start must select a complete 32-column tile")
    args.out.mkdir(parents=True)
    manifest_bytes = (args.operands / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if (
        manifest["schema"] != "merlin.atlas_real_projection_operands.v1"
        or manifest["matrix_shape"] != [50, 2048, 1024]
        or manifest["npu_model_revision"] != args.model_revision
    ):
        raise ValueError("expert Q operand contract differs")
    files = {}
    for name, record in manifest["files"].items():
        raw = (args.operands / name).read_bytes()
        if len(raw) != record["bytes"] or digest(raw) != record["sha256"]:
            raise ValueError(f"expert Q operand differs: {name}")
        files[name] = raw
    a_source = np.frombuffer(files["activation-e4m3.bin"], dtype=np.uint8).reshape(50, 1024)
    w_source = np.frombuffer(files["weight-e4m3.bin"], dtype=np.uint8).reshape(2048, 1024)
    activation = a_source[:32].reshape(32, K_TILES, 32).transpose(1, 0, 2).tobytes()
    weight = w_source[args.n_start : args.n_start + 32].reshape(32, K_TILES, 32).transpose(1, 0, 2).tobytes()
    if len(activation) != len(weight) or len(weight) != TILE_MATRIX_BYTES:
        raise ValueError("expert Q physical tile size differs")

    sys.path.insert(0, str(args.merlin_root / "src"))
    sys.path.insert(0, str(args.atlas_source / "python"))
    sys.path.insert(0, str(args.atlas_source))
    from atlas_mlir_native.looped_tiling import prepare_execution_plan

    from merlin.semantic_compiler.codegen import CodegenOptions, codegen_options
    from merlin.semantic_compiler.model import KernelRequest
    from merlin.semantic_compiler.ordered_mnk_tiling import materialize_looped_mnk_inputs

    request = KernelRequest.from_record(json.loads((args.native_compiled / "source-request.json").read_text()))
    with codegen_options(CodegenOptions(io_memory_bytes=67_108_864)):
        full, body, stream = prepare_execution_plan(request)
        if full.extents != (50, 2048, 1024) or body.extents != full.extents or stream is not None:
            raise ValueError("native Q projection plan differs")
        packed = materialize_looped_mnk_inputs(
            body, {request.nodes[0].id: files["activation-e4m3.bin"], request.nodes[1].id: files["weight-e4m3.bin"]}
        )
    if (
        packed[0][:TILE_MATRIX_BYTES] != activation
        or packed[1][args.n_start * 1024 : (args.n_start + 32) * 1024] != weight
    ):
        raise ValueError("MXU1 tile inputs differ from native MXU0 physical bytes")

    mlir, assembly = program(K_TILES)
    (args.out / "mxu1-expert-q-tile.mlir").write_text(mlir)
    (args.out / "mxu1-expert-q-tile.S").write_text(assembly)
    run_checked([str(args.atlas_bin / "atlas-opt"), "--verify-atlas-timing", "-"], input_text=mlir)
    encoded = json.loads(run_checked([str(args.atlas_bin / "atlas-emit"), "--program-json", "-"], input_text=mlir))
    binary = b"".join(row["word_u32"].to_bytes(4, "little") for row in encoded["instructions"])
    sys.path.insert(0, str(args.model_root))
    from npu_model.configs import isa_definition as isa
    from tools.check_program_decode import decode_binary
    from tools.model_instructions import model_instruction

    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    decoded = decode_binary(inventory, binary)
    instructions = [model_instruction(row, inventory, isa) for row in decoded["instructions"]]
    if tuple(insn.to_bytecode() for insn in instructions) != tuple(row["word_u32"] for row in encoded["instructions"]):
        raise ValueError("atlas-emit and pinned model assembler words differ")
    (args.out / "program.bin").write_bytes(binary)
    (args.out / "activation-tiles.bin").write_bytes(activation)
    (args.out / "weight-tiles.bin").write_bytes(weight)

    scale = 2.0 ** (manifest["activation_e8m0_code"] + manifest["weight_e8m0_code"] - 254)
    source = np.frombuffer(files["source-output-f32.bin"], dtype="<f4").reshape(50, 2048)[
        :32, args.n_start : args.n_start + 32
    ]
    formatted = np.frombuffer(files["format-output-f32.bin"], dtype="<f4").reshape(50, 2048)[
        :32, args.n_start : args.n_start + 32
    ]

    def tile_metrics(raw: bytes, _m: int, _n: int) -> dict:
        _, values = decode_output(raw)
        actual = values * scale
        return {"error_vs_source_f32": error(actual, source), "error_vs_format_only_f32": error(actual, formatted)}

    measured = measure_candidate(
        args,
        binary,
        activation,
        weight,
        input_addresses=(BASE, BASE + TILE_MATRIX_BYTES),
        output_address=BASE + 2 * TILE_MATRIX_BYTES,
        output_prefix="mxu1",
        reduction_k=1024,
        metrics_fn=tile_metrics,
    )
    native_raw = args.native_output.read_bytes()[(args.n_start // 32) * 2048 : (args.n_start // 32 + 1) * 2048]
    if len(native_raw) != 2048:
        raise ValueError("native full projection output is missing its first tile")
    native_metrics = tile_metrics(native_raw, 0, 0)
    mxu1_raw = (args.out / "mxu1-sample-00.bin").read_bytes()
    mxu1_bits, _ = decode_output(mxu1_raw)
    a_bits = np.frombuffer(activation, dtype=np.uint8).reshape(K_TILES, 32, 32)
    w_bits = np.frombuffer(weight, dtype=np.uint8).reshape(K_TILES, 32, 32)
    for name, values in (("activation", a_bits), ("weight", w_bits)):
        exponent, mantissa = (values >> 3) & 15, values & 7
        if np.any((exponent == 0) & (mantissa != 0)) or np.any((exponent == 15) & (mantissa == 7)):
            raise ValueError(f"{name} leaves the finite-normal-or-zero MXU1 source domain")
    sys.path.insert(0, str(args.atlas_source / "test"))
    from mxu1_anchor_source_model import mxu1_reset_lane
    from test_mxu_numerics import bf16, fp8, round_bf16

    for row in range(TILE_WIDTH):
        for col in range(TILE_WIDTH):
            bits, _ = mxu1_reset_lane(w_bits[0, col].tobytes(), a_bits[0, row].tobytes())
            for k_tile in range(1, K_TILES):
                product_sum = sum(
                    (
                        fp8(int(left)) * fp8(int(right))
                        for left, right in zip(w_bits[k_tile, col], a_bits[k_tile, row], strict=True)
                    ),
                    start=0,
                )
                bits = round_bf16(bf16(bits) + product_sum)
            if bits != mxu1_bits[row, col]:
                raise ValueError(f"MXU1 RTL arithmetic mirror differs at {(row, col)}")
    report = {
        "schema": "merlin.atlas_pi05_real_expert_q_mxu1_tile.v1",
        "scope": "one_32x32_expert_q_output_tile_hand_scheduled_mxu1_not_semantic_selection",
        "source_shape": [50, 2048, 1024],
        "tile_shape": [32, 32, 1024],
        "tile_origin": [0, args.n_start],
        "operand_manifest_sha256": digest(manifest_bytes),
        "native_program_sha256": digest((args.native_compiled / "program.bin").read_bytes()),
        "native_output_sha256": digest(args.native_output.read_bytes()),
        "native_first_tile_sha256": digest(native_raw),
        "native_first_tile_error": native_metrics,
        "same_physical_e4m3_input_bytes": True,
        "activation_tile_sha256": digest(activation),
        "weight_tile_sha256": digest(weight),
        "mxu1_program_sha256": digest(binary),
        "program_words": len(encoded["instructions"]),
        "compiled_timing_checked": True,
        "npu_model_words_equal": True,
        "rtl_arithmetic_mirror_cells_checked": TILE_WIDTH * TILE_WIDTH,
        "mxu1_output_sha256": digest(mxu1_raw),
        "mxu1_error": measured["samples"][0]["output_metrics"],
        "mxu1_measured": measured,
        "rtl_simulated": False,
        "source_layer_equivalence_qualified": False,
    }
    report["replay_files_sha256"] = {
        name: digest((args.out / name).read_bytes())
        for name in (
            "mxu1-expert-q-tile.mlir",
            "mxu1-expert-q-tile.S",
            "program.bin",
            "activation-tiles.bin",
            "weight-tiles.bin",
            "mxu1-sample-00.bin",
            "mxu1-sample-01.bin",
        )
    }
    (args.out / "probe.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "mxu1_cycles": [s["device_cycles"] for s in measured["samples"]],
                "mxu1_error_rms": report["mxu1_error"]["error_vs_source_f32"]["rms"],
                "native_tile_error_rms": native_metrics["error_vs_source_f32"]["rms"],
            }
        )
    )


if __name__ == "__main__":
    main()
