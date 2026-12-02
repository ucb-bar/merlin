"""Independently check the full real expert-Q MXU1 diagnostic and sampled RTL arithmetic."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from probe_pi05_expert_q_mxu1_tile import decode_output, error
from verify_real_expert_q_receipt import logical_output

M, N, K = 50, 2048, 1024
M_TILES, N_TILES = 2, 64
K_TILES = 32
INPUT_TILE_BYTES, OUTPUT_TILE_BYTES = 32 * K, 2048
MODEL_REVISION = "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
CURVE_SHA256 = "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def check_error(actual: dict, expected: dict, context: str) -> None:
    for key, value in expected.items():
        require(math.isclose(actual[key], value, rel_tol=1e-6, abs_tol=1e-7), f"{context} {key} differs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--native-compiled", type=Path, required=True)
    parser.add_argument("--native-profile", type=Path, required=True)
    parser.add_argument("--native-output", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh report path required")
    report_bytes = (args.matrix / "matrix-body.json").read_bytes()
    report = json.loads(report_bytes)
    manifest_bytes = (args.operands / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    native_profile_bytes = args.native_profile.read_bytes()
    native_profile = json.loads(native_profile_bytes)
    native_output = args.native_output.read_bytes()
    require(report["schema"] == "merlin.atlas_pi05_real_expert_q_mxu1_matrix.v1", "matrix schema differs")
    require(report["complete"] and report["tiles_measured"] == M_TILES * N_TILES, "incomplete matrix")
    require(report["source_shape"] == [M, N, K] and report["tile_shape"] == [32, 32, K], "shape differs")
    require(report["operand_manifest_sha256"] == digest(manifest_bytes), "operand manifest differs")
    scaled_application = (
        manifest["schema"] == "merlin.atlas_real_matrix_operands.v1"
        and manifest["scope"] == "pi05_expert_layer_0_q_compiled_diagnostic_global_scale_3_11"
        and manifest["activation_e8m0_code"] == 124
        and manifest["weight_e8m0_code"] == 116
    )
    require(
        manifest["matrix_shape"] == [M, N, K]
        and (scaled_application or manifest["npu_model_revision"] == MODEL_REVISION),
        "operand identity differs",
    )
    require(report["model_revision"] == native_profile["model_revision"] == MODEL_REVISION, "model revision differs")
    require(report["memory_contract"]["curve_sha256"] == CURVE_SHA256, "memory curve differs")
    require(report["memory_contract"]["numerics"] == "rtl", "numeric mode differs")
    require(report["memory_contract"]["backend"] == "CurveMemoryBackend", "memory backend differs")
    require(report["compiled_timing_checked"] and report["npu_model_words_equal"], "program gates missing")
    require(report["same_physical_e4m3_input_bytes"] and not report["rtl_simulated"], "scope differs")
    require(not report["source_layer_equivalence_qualified"], "layer scope differs")
    require(
        report["native_program_sha256"] == digest((args.native_compiled / "program.bin").read_bytes()),
        "native program differs",
    )
    require(report["native_program_sha256"] == native_profile["program_sha256"], "native profile program differs")
    require(
        report["native_output_sha256"] == native_profile["samples"][0]["output_sha256"] == digest(native_output),
        "native output differs",
    )
    require(report["mxu1_program_sha256"] == digest((args.matrix / "program.bin").read_bytes()), "MXU1 program differs")
    files = {}
    for name, row in manifest["files"].items():
        raw = (args.operands / name).read_bytes()
        require(len(raw) == row["bytes"] and digest(raw) == row["sha256"], f"operand differs: {name}")
        files[name] = raw
    a = np.frombuffer(files["activation-e4m3.bin"], dtype=np.uint8).reshape(M, K)
    w = np.frombuffer(files["weight-e4m3.bin"], dtype=np.uint8).reshape(N, K)
    for name, values in (("activation", a), ("weight", w)):
        exponent, mantissa = (values >> 3) & 15, values & 7
        require(not np.any((exponent == 0) & (mantissa != 0)), f"{name} contains FP8 subnormal")
        require(not np.any((exponent == 15) & (mantissa == 7)), f"{name} contains FP8 NaN")
    source = np.frombuffer(files["source-output-f32.bin"], dtype="<f4").reshape(M, N)
    formatted = np.frombuffer(files["format-output-f32.bin"], dtype="<f4").reshape(M, N)
    native_a = (args.matrix / "native-activation-tiles.bin").read_bytes()
    native_w = (args.matrix / "native-weight-tiles.bin").read_bytes()
    require(len(native_a) == M_TILES * INPUT_TILE_BYTES, "native activation tile size differs")
    require(len(native_w) == N_TILES * INPUT_TILE_BYTES, "native weight tile size differs")
    scale = 2.0 ** (manifest["activation_e8m0_code"] + manifest["weight_e8m0_code"] - 254)
    outputs = [(args.matrix / f"full-output-sample-{repeat:02d}.bin").read_bytes() for repeat in range(2)]
    require(outputs[0] == outputs[1], "full repeated outputs differ")
    require(len(outputs[0]) == M_TILES * N_TILES * OUTPUT_TILE_BYTES, "full output size differs")
    require(report["mxu1_output_sha256"] == digest(outputs[0]), "full output hash differs")
    sys.path.insert(0, str(args.atlas_source / "test"))
    from mxu1_anchor_source_model import mxu1_reset_lane
    from test_mxu_numerics import bf16, fp8, round_bf16

    mirror_source_sha256 = digest((args.atlas_source / "test/mxu1_anchor_source_model.py").read_bytes())
    row_count = 0
    checked_cells = 0
    cycles = 0
    traffic = {"activation_load": 0, "weight_load": 0, "store": 0}
    tile_comparisons = []
    for row in report["tiles"]:
        index = row["tile_index"]
        m_tile, n_tile = divmod(index, N_TILES)
        m_start, n_start = m_tile * 32, n_tile * 32
        valid_m = min(32, M - m_start)
        require(index == row_count and row["m_start"] == m_start and row["n_start"] == n_start, "tile order differs")
        activation = (
            np.pad(a[m_start : m_start + valid_m], ((0, 32 - valid_m), (0, 0)))
            .reshape(32, K_TILES, 32)
            .transpose(1, 0, 2)
            .tobytes()
        )
        weight = w[n_start : n_start + 32].reshape(32, K_TILES, 32).transpose(1, 0, 2).tobytes()
        require(
            activation == native_a[m_tile * INPUT_TILE_BYTES : (m_tile + 1) * INPUT_TILE_BYTES],
            "native activation bytes differ",
        )
        require(
            weight == native_w[n_tile * INPUT_TILE_BYTES : (n_tile + 1) * INPUT_TILE_BYTES],
            "native weight bytes differ",
        )
        tile_dir = args.matrix / f"tile-m{m_start:02d}-n{n_start:04d}"
        tile0 = (tile_dir / "mxu1-sample-00.bin").read_bytes()
        tile1 = (tile_dir / "mxu1-sample-01.bin").read_bytes()
        require(tile0 == tile1 and len(tile0) == OUTPUT_TILE_BYTES, "tile repeated output differs")
        require(digest(tile0) == row["output_sha256"], "tile output hash differs")
        require(
            tile0 == outputs[0][index * OUTPUT_TILE_BYTES : (index + 1) * OUTPUT_TILE_BYTES], "assembled output differs"
        )
        bits, values = decode_output(tile0)
        actual = values[:valid_m] * scale
        check_error(
            error(actual, source[m_start : m_start + valid_m, n_start : n_start + 32]),
            row["error_vs_source_f32"],
            "tile source error",
        )
        check_error(
            error(actual, formatted[m_start : m_start + valid_m, n_start : n_start + 32]),
            row["error_vs_format_only_f32"],
            "tile format error",
        )
        native_tile = native_output[index * OUTPUT_TILE_BYTES : (index + 1) * OUTPUT_TILE_BYTES]
        _, native_values = decode_output(native_tile)
        native_error = error(
            native_values[:valid_m] * scale, source[m_start : m_start + valid_m, n_start : n_start + 32]
        )
        tile_comparisons.append(
            {
                "tile_index": index,
                "m_start": m_start,
                "n_start": n_start,
                "native_mxu0_source_error_rms": native_error["rms"],
                "diagnostic_mxu1_source_error_rms": row["error_vs_source_f32"]["rms"],
            }
        )
        a_tiles = np.frombuffer(activation, dtype=np.uint8).reshape(K_TILES, 32, 32)
        w_tiles = np.frombuffer(weight, dtype=np.uint8).reshape(K_TILES, 32, 32)
        selected = {(0, 0), (0, 31), (valid_m - 1, 31), (valid_m // 2, 16), (1, 1)}
        for local_m, local_n in selected:
            expected, _ = mxu1_reset_lane(w_tiles[0, local_n].tobytes(), a_tiles[0, local_m].tobytes())
            for k_tile in range(1, K_TILES):
                product_sum = sum(
                    (
                        fp8(int(left)) * fp8(int(right))
                        for left, right in zip(w_tiles[k_tile, local_n], a_tiles[k_tile, local_m], strict=True)
                    ),
                    start=0,
                )
                expected = round_bf16(bf16(expected) + product_sum)
            require(
                expected == bits[local_m, local_n], f"RTL arithmetic differs: {m_start + local_m},{n_start + local_n}"
            )
            checked_cells += 1
        require(
            row["dma_bytes_by_operand"]
            == {"activation_load": INPUT_TILE_BYTES, "weight_load": INPUT_TILE_BYTES, "store": OUTPUT_TILE_BYTES},
            "tile DMA differs",
        )
        require(row["model_cycles"] > 0, "tile cycles missing")
        cycles += row["model_cycles"]
        for name in traffic:
            traffic[name] += row["dma_bytes_by_operand"][name]
        row_count += 1
    require(row_count == M_TILES * N_TILES, "missing output tile")
    require(report["aggregate_model_cycles"] == [cycles, cycles], "aggregate cycles differ")
    require(report["aggregate_dma_bytes_by_operand"] == [traffic, traffic], "aggregate DMA differs")
    actual = logical_output(outputs[0], M, N) * scale
    native = logical_output(native_output, M, N) * scale
    mxu1_source = error(actual, source)
    mxu1_format = error(actual, formatted)
    native_source = error(native, source)
    check_error(mxu1_source, report["mxu1_error_vs_source_f32"], "full MXU1 source error")
    check_error(mxu1_format, report["mxu1_error_vs_format_only_f32"], "full MXU1 format error")
    check_error(native_source, report["native_error_vs_source_f32"], "full native source error")
    result = {
        "schema": "merlin.atlas_pi05_real_expert_q_mxu1_verification.v1",
        "matrix_receipt_sha256": digest(report_bytes),
        "operand_manifest_sha256": digest(manifest_bytes),
        "native_profile_sha256": digest(native_profile_bytes),
        "native_output_sha256": digest(native_output),
        "mxu1_output_sha256": digest(outputs[0]),
        "mxu1_program_sha256": report["mxu1_program_sha256"],
        "native_activation_tiles_sha256": digest(native_a),
        "native_weight_tiles_sha256": digest(native_w),
        "rtl_arithmetic_mirror_sha256": mirror_source_sha256,
        "rtl_arithmetic_cells_checked": checked_cells,
        "tiles_checked": row_count,
        "same_physical_e4m3_input_bytes": True,
        "aggregate_model_cycles": cycles,
        "aggregate_dma_bytes_by_operand": traffic,
        "mxu1_error_vs_source_f32": mxu1_source,
        "mxu1_error_vs_format_only_f32": mxu1_format,
        "native_mxu0_error_vs_source_f32": native_source,
        "mxu1_source_rms_reduction_fraction": 1 - mxu1_source["rms"] / native_source["rms"],
        "tile_comparisons": tile_comparisons,
        "tiles_with_mxu1_lower_source_rms": sum(
            row["diagnostic_mxu1_source_error_rms"] < row["native_mxu0_source_error_rms"] for row in tile_comparisons
        ),
        "rtl_simulated": False,
        "semantic_mxu1_selected": False,
        "source_layer_equivalence_qualified": False,
    }
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "tiles_checked": row_count,
                "rtl_arithmetic_cells_checked": checked_cells,
                "mxu1_error_rms": mxu1_source["rms"],
                "native_error_rms": native_source["rms"],
            }
        )
    )


if __name__ == "__main__":
    main()
