"""Independently verify every real MXU1 patch output tile and sampled RTL arithmetic."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def error(actual, reference) -> dict:
    import numpy as np

    delta = actual.astype(np.float64) - reference.astype(np.float64)
    return {
        "rms": float(np.sqrt(np.mean(delta * delta))),
        "mean_abs": float(np.mean(np.abs(delta))),
        "max_abs": float(np.max(np.abs(delta))),
    }


def main() -> None:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--observation-report", type=Path)
    parser.add_argument("--tile-bundle", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output path required")
    receipt_path = args.probe / "matrix-body.json"
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    operand_manifest_bytes = (args.operands / "manifest.json").read_bytes()
    manifest = json.loads(operand_manifest_bytes)
    bundle_bytes = (args.tile_bundle / "probe.json").read_bytes()
    bundle = json.loads(bundle_bytes)
    if receipt["operand_manifest_sha256"] == bundle["operand_manifest_sha256"]:
        if args.observation_report is not None or receipt.get("observation_report_sha256") is not None:
            raise ValueError("baseline matrix must use its sealed first-tile observation")
    else:
        if args.observation_report is None:
            raise ValueError("new camera matrix requires its pinned observation report")
        observation_report_bytes = args.observation_report.read_bytes()
        observation_report = json.loads(observation_report_bytes)
        if (
            receipt.get("observation_report_sha256") != digest(observation_report_bytes)
            or observation_report["schema"] != "merlin.atlas_pi05_public_vision_format_probe.v1"
            or observation_report["matrix_operands"]["manifest_sha256"] != digest(operand_manifest_bytes)
            or observation_report["npu_model_revision"] != bundle["model_revision"]
            or observation_report["camera"] not in ("cam_left_wrist", "cam_right_wrist")
        ):
            raise ValueError("new camera matrix observation identity changed")
    if (
        receipt["schema"] != "merlin.atlas_pi05_real_patch_mxu1_matrix_body.v1"
        or receipt["scope"] != "hand-scheduled MXU1 real patch matrix body, not full convolution or semantic selection"
        or receipt["complete"] is not True
        or receipt["matrix_shape"] != [256, 1152, 588]
        or receipt["tile_shape"] != [32, 32, 588]
        or receipt["tiles_measured"] != 288
        or len(receipt["tiles"]) != 288
        or receipt["tile_program_sha256"] != bundle["program_sha256"]
        or receipt["tile_probe_sha256"] != digest(bundle_bytes)
        or receipt["operand_manifest_sha256"] != digest(operand_manifest_bytes)
        or receipt["model_revision"] != bundle["model_revision"]
        or receipt["memory_contract"] != bundle["memory_contract"]
        or receipt["warmup_per_tile"] != 0
        or receipt["repetitions_per_tile"] != 2
        or receipt["rtl_measured"] is not False
    ):
        raise ValueError("full MXU1 matrix receipt has changed shape, numeric, memory or provenance contract")
    if manifest["matrix_shape"] != [256, 1152, 588]:
        raise ValueError("real operand matrix shape changed")
    for name in (
        "patches-e4m3.bin",
        "weights-e4m3.bin",
        "source-output-f32.bin",
        "format-output-f32.bin",
        "bias-f32.bin",
    ):
        payload = (args.operands / name).read_bytes()
        if digest(payload) != manifest["files"][name]["sha256"]:
            raise ValueError(f"real operand bytes changed: {name}")
    raw = [(args.probe / f"full-output-sample-{repeat:02d}.bin").read_bytes() for repeat in range(2)]
    if len(raw[0]) != 256 * 1152 * 2 or raw[0] != raw[1] or digest(raw[0]) != receipt["output_sha256"]:
        raise ValueError("full matrix BF16 output bytes or repeatability differ")
    output = np.frombuffer(raw[0], dtype="<u2").reshape(256, 1152)
    activation = np.frombuffer((args.operands / "patches-e4m3.bin").read_bytes(), dtype=np.uint8).reshape(256, 588)
    weight = np.frombuffer((args.operands / "weights-e4m3.bin").read_bytes(), dtype=np.uint8).reshape(1152, 588)
    for name, values in (("activation", activation), ("weight", weight)):
        exponent = (values >> 3) & 15
        mantissa = values & 7
        if np.any((exponent == 0) & (mantissa != 0)) or np.any((exponent == 15) & (mantissa == 7)):
            raise ValueError(f"{name} leaves the finite-normal or zero MXU1 source domain")
    source = np.frombuffer((args.operands / "source-output-f32.bin").read_bytes(), dtype="<f4").reshape(256, 1152)
    format_only = np.frombuffer((args.operands / "format-output-f32.bin").read_bytes(), dtype="<f4").reshape(256, 1152)
    bias = np.frombuffer((args.operands / "bias-f32.bin").read_bytes(), dtype="<f4")
    scale = 2.0 ** (manifest["image_e8m0_code"] + manifest["weight_e8m0_code"] - 254)
    actual = (output.astype("<u4") << 16).view("<f4") * scale + bias[None, :]
    source_error = error(actual, source)
    format_error = error(actual, format_only)
    for name, expected in (("error_vs_source_f32", source_error), ("error_vs_format_only_f32", format_error)):
        if any(abs(expected[key] - receipt[name][key]) > 1e-12 for key in expected):
            raise ValueError(f"whole matrix {name} differs from independent calculation")
    sys.path.insert(0, str(args.atlas_source / "test"))
    from mxu1_anchor_source_model import mxu1_reset_lane
    from test_mxu_numerics import bf16, fp8, round_bf16

    cycle_sum = 0
    transfer_sum = {"activation_load": 0, "weight_load": 0, "store": 0}
    mismatches = []
    sampled_cells = 0
    panel_rows = []
    sample_lanes = ((0, 0), (0, 31), (15, 15), (31, 0), (31, 31))
    for tile_index, row in enumerate(receipt["tiles"]):
        m_start = 32 * (tile_index // 36)
        n_start = 32 * (tile_index % 36)
        if (row["tile_index"], row["m_start"], row["n_start"]) != (tile_index, m_start, n_start):
            raise ValueError("full matrix tile order or position changed")
        cells = output[m_start : m_start + 32, n_start : n_start + 32]
        tile_bytes = cells.reshape(32, 2, 16).transpose(1, 0, 2).tobytes()
        if digest(tile_bytes) != row["output_sha256"]:
            raise ValueError(f"matrix tile output hash changed: {tile_index}")
        if row["dma_bytes_by_operand"] != {"activation_load": 19456, "weight_load": 19456, "store": 2048}:
            raise ValueError(f"matrix tile DMA changed: {tile_index}")
        tile_source_error = error(
            actual[m_start : m_start + 32, n_start : n_start + 32],
            source[m_start : m_start + 32, n_start : n_start + 32],
        )
        tile_format_error = error(
            actual[m_start : m_start + 32, n_start : n_start + 32],
            format_only[m_start : m_start + 32, n_start : n_start + 32],
        )
        for name, expected in (
            ("error_vs_source_f32", tile_source_error),
            ("error_vs_format_only_f32", tile_format_error),
        ):
            if any(abs(expected[key] - row[name][key]) > 1e-12 for key in expected):
                raise ValueError(f"matrix tile numerical metric changed: {tile_index}")
        cycle_sum += row["model_cycles"]
        for key in transfer_sum:
            transfer_sum[key] += row["dma_bytes_by_operand"][key]
        a = np.pad(activation[m_start : m_start + 32], ((0, 0), (20, 0))).reshape(32, 19, 32).transpose(1, 0, 2)
        w = np.pad(weight[n_start : n_start + 32], ((0, 0), (20, 0))).reshape(32, 19, 32).transpose(1, 0, 2)
        for local_m, local_n in sample_lanes:
            bits, _ = mxu1_reset_lane(w[0, local_n].tobytes(), a[0, local_m].tobytes())
            for k_tile in range(1, 19):
                product_sum = sum(
                    (
                        fp8(int(left)) * fp8(int(right))
                        for left, right in zip(w[k_tile, local_n], a[k_tile, local_m], strict=True)
                    ),
                    start=0,
                )
                bits = round_bf16(bf16(bits) + product_sum)
            sampled_cells += 1
            if bits != cells[local_m, local_n]:
                mismatches.append((tile_index, local_m, local_n, bits, int(cells[local_m, local_n])))
    if mismatches:
        raise ValueError(f"MXU1 matrix differs from RTL arithmetic mirror on {len(mismatches)} sampled cells")
    if (
        receipt["aggregate_model_cycles"] != [cycle_sum, cycle_sum]
        or receipt["aggregate_dma_bytes_by_operand"] != {key: [value, value] for key, value in transfer_sum.items()}
    ):
        raise ValueError("full matrix sums or first-tile anchor changed")
    if args.observation_report is None and (
        output[:32, :32].reshape(32, 2, 16).transpose(1, 0, 2).tobytes()
        != (args.tile_bundle / "mxu1-sample-00.bin").read_bytes()
    ):
        raise ValueError("baseline first-tile anchor changed")
    for m_panel in range(2):
        for n_panel in range(6):
            m_slice = slice(m_panel * 128, (m_panel + 1) * 128)
            n_slice = slice(n_panel * 192, (n_panel + 1) * 192)
            panel_rows.append(
                {
                    "m_panel": m_panel,
                    "n_panel": n_panel,
                    "rms_vs_source_f32": error(actual[m_slice, n_slice], source[m_slice, n_slice])["rms"],
                    "rms_vs_format_only_f32": error(actual[m_slice, n_slice], format_only[m_slice, n_slice])["rms"],
                }
            )
    report = {
        "schema": "merlin.atlas_pi05_real_patch_mxu1_matrix_verification.v1",
        "status": "verified_complete_model_body_and_sampled_rtl_arithmetic_mirror",
        "receipt_sha256": digest(receipt_bytes),
        "output_sha256": digest(raw[0]),
        "tile_program_sha256": receipt["tile_program_sha256"],
        "operand_manifest_sha256": receipt["operand_manifest_sha256"],
        "model_revision": receipt["model_revision"],
        "memory_contract": receipt["memory_contract"],
        "tiles_checked": 288,
        "output_bf16_cells_checked": 256 * 1152,
        "rtl_arithmetic_mirror_cells_checked": sampled_cells,
        "rtl_arithmetic_mirror_mismatches": 0,
        "aggregate_model_cycles": cycle_sum,
        "aggregate_dma_bytes_by_operand": transfer_sum,
        "error_vs_source_f32": source_error,
        "error_vs_format_only_f32": format_error,
        "panel_rows": panel_rows,
        "rtl_measured": False,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "aggregate_model_cycles",
                    "error_vs_source_f32",
                    "rtl_arithmetic_mirror_cells_checked",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
