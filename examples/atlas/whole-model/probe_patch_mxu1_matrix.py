"""Measure a real π₀.₅ patch matrix body with repeated MXU1 output tiles.

The tile program is hand scheduled. This is a diagnostic body, not a selected
semantic lowering or a complete convolution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from probe_patch_mxu1_continuation import BASE, K_TILES, TILE_BYTES, measure_candidate, program, tile_operands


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
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--observation-report", type=Path)
    parser.add_argument("--tile-bundle", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="47b8599d8ffbe5ddd96059ffe2b5be2427a410f5")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--max-cycles", type=int, default=1500000)
    parser.add_argument("--max-tiles", type=int, default=288)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.repetitions != 2 or not 1 <= args.max_tiles <= 288 or args.warmup < 0:
        parser.error("fresh output directory, two repetitions, and 1..288 tiles required")
    args.out.mkdir(parents=True)
    bundle = args.tile_bundle
    receipt_bytes = (bundle / "probe.json").read_bytes()
    tile_receipt = json.loads(receipt_bytes)
    if (
        tile_receipt["schema"] != "merlin.atlas_pi05_patch_mxu1_continuation_probe.v1"
        or tile_receipt["model_revision"] != args.model_revision
        or tile_receipt["memory_contract"]["numerics"] != "rtl"
        or not tile_receipt["compiled_timing_checked"]
        or not tile_receipt["npu_model_words_equal"]
    ):
        raise ValueError("same-tile MXU1 source bundle has a changed contract")
    binary = (bundle / "program.bin").read_bytes()
    mlir, assembly = program()
    if (
        digest(binary) != tile_receipt["program_sha256"]
        or mlir.encode() != (bundle / "mxu1-patch-tile.mlir").read_bytes()
        or assembly.encode() != (bundle / "mxu1-patch-tile.S").read_bytes()
    ):
        raise ValueError("MXU1 tile program or generator changed")
    for name, expected in tile_receipt["replay_files_sha256"].items():
        if digest((bundle / name).read_bytes()) != expected:
            raise ValueError(f"same-tile replay input changed: {name}")
    operand_manifest_bytes = (args.operands / "manifest.json").read_bytes()
    operand_manifest_sha256 = digest(operand_manifest_bytes)
    if operand_manifest_sha256 != tile_receipt["operand_manifest_sha256"]:
        if args.observation_report is None:
            raise ValueError("new camera operands require a pinned observation report")
        observation_report = json.loads(args.observation_report.read_text())
        if (
            observation_report["schema"] != "merlin.atlas_pi05_public_vision_format_probe.v1"
            or observation_report["matrix_operands"]["manifest_sha256"] != operand_manifest_sha256
            or observation_report["npu_model_revision"] != args.model_revision
            or observation_report["camera"] not in ("cam_left_wrist", "cam_right_wrist")
        ):
            raise ValueError("new camera operands differ from pinned observation report")
    elif args.observation_report is not None:
        raise ValueError("baseline operands must use the sealed first-tile receipt")
    operand_manifest = json.loads(operand_manifest_bytes)
    if operand_manifest["matrix_shape"] != [256, 1152, 588]:
        raise ValueError("source patch shape changed")
    for name in (
        "patches-e4m3.bin",
        "weights-e4m3.bin",
        "source-output-f32.bin",
        "format-output-f32.bin",
        "bias-f32.bin",
    ):
        payload = (args.operands / name).read_bytes()
        if digest(payload) != operand_manifest["files"][name]["sha256"]:
            raise ValueError(f"source or format reference changed: {name}")
    sys.path.insert(0, str(args.atlas_source))
    sys.path.insert(0, str(args.model_root))
    # Every loop iteration uses one 32×32 tile of the same real matrix body.
    # The nested order is row major, so the combined output is unambiguous.
    output_bits = [np.zeros((256, 1152), dtype="<u2") for _ in range(2)]
    rows = []
    summary = {"cycles": [0, 0], "activation_load": [0, 0], "weight_load": [0, 0], "store": [0, 0]}
    for tile_index in range(args.max_tiles):
        m_start = 32 * (tile_index // 36)
        n_start = 32 * (tile_index % 36)
        activation, weight, _ = tile_operands(args.operands, m_start, n_start)
        prefix = f"mxu1-m{m_start:03d}-n{n_start:04d}"
        measured = measure_candidate(
            args,
            binary,
            activation,
            weight,
            input_addresses=(BASE, BASE + K_TILES * TILE_BYTES),
            output_address=BASE + 2 * K_TILES * TILE_BYTES,
            output_prefix=prefix,
            m_start=m_start,
            n_start=n_start,
        )
        if measured["memory_contract"] != tile_receipt["memory_contract"]:
            raise ValueError("matrix tile used another model or memory contract")
        if any(sample["device_cycles"] != measured["samples"][0]["device_cycles"] for sample in measured["samples"]):
            raise ValueError("matrix tile model cycles are not repeatable")
        first = None
        for repeat in range(2):
            sample = measured["samples"][repeat]
            raw = (args.out / f"{prefix}-sample-{repeat:02d}.bin").read_bytes()
            if len(raw) != 2048 or digest(raw) != sample["output_sha256"]:
                raise ValueError("matrix tile output differs from model receipt")
            bits = np.frombuffer(raw, dtype="<u2").reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32)
            output_bits[repeat][m_start : m_start + 32, n_start : n_start + 32] = bits
            summary["cycles"][repeat] += sample["device_cycles"]
            for key in ("activation_load", "weight_load", "store"):
                summary[key][repeat] += sample["dma_bytes_by_operand"][key]
            if first is None:
                first = raw
            elif raw != first:
                raise ValueError("matrix tile outputs differ across repetitions")
        if (
            tile_index == 0
            and args.observation_report is None
            and (
                first != (bundle / "mxu1-sample-00.bin").read_bytes()
                or measured["samples"][0]["device_cycles"] != tile_receipt["samples"][0]["device_cycles"]
            )
        ):
            raise ValueError("first matrix tile differs from sealed comparison")
        rows.append(
            {
                "tile_index": tile_index,
                "m_start": m_start,
                "n_start": n_start,
                "output_sha256": digest(first),
                "model_cycles": measured["samples"][0]["device_cycles"],
                "dma_bytes_by_operand": measured["samples"][0]["dma_bytes_by_operand"],
                "error_vs_source_f32": measured["samples"][0]["output_metrics"]["error_vs_source_f32"],
                "error_vs_format_only_f32": measured["samples"][0]["output_metrics"]["error_vs_format_only_f32"],
            }
        )
        if tile_index % 12 == 0 or tile_index + 1 == args.max_tiles:
            print(f"MXU1 real patch tile {tile_index + 1}/{args.max_tiles}: {prefix}", flush=True)
    if summary["cycles"][0] != summary["cycles"][1] or output_bits[0].tobytes() != output_bits[1].tobytes():
        raise ValueError("full MXU1 matrix body is not repeatable")
    report = {
        "schema": "merlin.atlas_pi05_real_patch_mxu1_matrix_body.v1",
        "scope": "hand-scheduled MXU1 real patch matrix body, not full convolution or semantic selection",
        "complete": args.max_tiles == 288,
        "matrix_shape": [256, 1152, 588],
        "tile_shape": [32, 32, 588],
        "tiles_measured": len(rows),
        "tile_program_sha256": digest(binary),
        "tile_probe_sha256": digest(receipt_bytes),
        "operand_manifest_sha256": digest(operand_manifest_bytes),
        "observation_report_sha256": digest(args.observation_report.read_bytes()) if args.observation_report else None,
        "model_revision": args.model_revision,
        "memory_contract": tile_receipt["memory_contract"],
        "warmup_per_tile": args.warmup,
        "repetitions_per_tile": 2,
        "aggregate_model_cycles": summary["cycles"],
        "aggregate_dma_bytes_by_operand": {key: summary[key] for key in ("activation_load", "weight_load", "store")},
        "tiles": rows,
        "rtl_measured": False,
    }
    if report["complete"]:
        scale = 2.0 ** (operand_manifest["image_e8m0_code"] + operand_manifest["weight_e8m0_code"] - 254)
        bias = np.frombuffer((args.operands / "bias-f32.bin").read_bytes(), dtype="<f4")
        source = np.frombuffer((args.operands / "source-output-f32.bin").read_bytes(), dtype="<f4").reshape(256, 1152)
        format_only = np.frombuffer((args.operands / "format-output-f32.bin").read_bytes(), dtype="<f4").reshape(
            256, 1152
        )
        actual = (output_bits[0].astype("<u4") << 16).view("<f4") * scale + bias[None, :]
        report["error_vs_source_f32"] = error(actual, source)
        report["error_vs_format_only_f32"] = error(actual, format_only)
        report["output_sha256"] = digest(output_bits[0].tobytes())
        for repeat in range(2):
            (args.out / f"full-output-sample-{repeat:02d}.bin").write_bytes(output_bits[repeat].tobytes())
    (args.out / "matrix-body.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "complete": report["complete"],
                "tiles_measured": report["tiles_measured"],
                "aggregate_model_cycles": report["aggregate_model_cycles"],
                "error_vs_source_f32": report.get("error_vs_source_f32"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
