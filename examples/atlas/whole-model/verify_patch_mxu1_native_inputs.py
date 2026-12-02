"""Compare every MXU1 real patch tile input with native MXU0 materialization."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from probe_patch_mxu1_continuation import tile_operands


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--native-compiled", type=Path, required=True)
    parser.add_argument("--tile-bundle", type=Path, required=True)
    parser.add_argument("--mxu0-full-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output path required")
    sys.path.insert(0, str(args.atlas_source / "python"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    from atlas_mlir_native.looped_tiling import prepare_execution_plan

    from merlin.semantic_compiler.model import KernelRequest
    from merlin.semantic_compiler.ordered_mnk_tiling import materialize_looped_mnk_inputs

    compiled = args.native_compiled
    native_receipt = json.loads(args.mxu0_full_receipt.read_text())
    tile_receipt = json.loads((args.tile_bundle / "probe.json").read_text())
    binary = (compiled / "program.bin").read_bytes()
    if digest(binary) != native_receipt["program_sha256"]:
        raise ValueError("native full-panel program differs from its model receipt")
    request = KernelRequest.from_record(json.loads((compiled / "source-request.json").read_text()))
    full, body, stream = prepare_execution_plan(request)
    if (
        full.extents != (256, 1152, 588)
        or body.extents != (128, 192, 588)
        or body.counts != (4, 6, 19)
        or stream is None
    ):
        raise ValueError("native full-panel plan no longer has twelve 128x192 panels")
    manifest_path = args.operands / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest["matrix_shape"] != [256, 1152, 588]
        or digest(manifest_path.read_bytes()) != tile_receipt["operand_manifest_sha256"]
    ):
        raise ValueError("real patch operand manifest differs")
    patches = (args.operands / "patches-e4m3.bin").read_bytes()
    weights = (args.operands / "weights-e4m3.bin").read_bytes()
    if (
        digest(patches) != manifest["files"]["patches-e4m3.bin"]["sha256"]
        or digest(weights) != manifest["files"]["weights-e4m3.bin"]["sha256"]
    ):
        raise ValueError("real E4M3 operands differ")
    matches = 0
    for m_panel in range(2):
        for n_panel in range(6):
            m_begin = m_panel * 128
            n_begin = n_panel * 192
            a = patches[m_begin * 588 : (m_begin + 128) * 588]
            w = weights[n_begin * 588 : (n_begin + 192) * 588]
            packed_a, packed_w = materialize_looped_mnk_inputs(
                body, {body.source.nodes[0].id: a, body.source.nodes[1].id: w}
            )
            for local_m in range(4):
                for local_n in range(6):
                    m_start = m_begin + local_m * 32
                    n_start = n_begin + local_n * 32
                    candidate_a, candidate_w, _ = tile_operands(args.operands, m_start, n_start)
                    native_a = packed_a[local_m * 19 * 1024 : (local_m + 1) * 19 * 1024]
                    native_w = packed_w[local_n * 19 * 1024 : (local_n + 1) * 19 * 1024]
                    if (candidate_a, candidate_w) != (native_a, native_w):
                        raise ValueError(f"MXU1 physical E4M3 tile differs from native MXU0: {m_start},{n_start}")
                    matches += 1
    if matches != 288:
        raise ValueError("not all real output tiles were checked")
    report = {
        "schema": "merlin.atlas_pi05_patch_mxu1_native_input_equivalence.v1",
        "status": "all_real_patch_tiles_match_native_mxu0_physical_bytes",
        "native_full_compiled_manifest_sha256": digest((compiled / "manifest.json").read_bytes()),
        "native_full_program_sha256": digest(binary),
        "native_full_receipt_sha256": digest(args.mxu0_full_receipt.read_bytes()),
        "operand_manifest_sha256": digest(manifest_path.read_bytes()),
        "mxu1_tile_probe_sha256": digest((args.tile_bundle / "probe.json").read_bytes()),
        "native_panel_shape": [128, 192, 588],
        "output_tiles_checked": matches,
        "activation_bytes_compared": matches * 19 * 1024,
        "weight_bytes_compared": matches * 19 * 1024,
        "same_physical_e4m3_bytes": True,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": report["status"], "tiles": matches}, indent=2))


if __name__ == "__main__":
    main()
