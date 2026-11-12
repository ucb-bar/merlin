"""Measure the full real expert Q matrix as independent hand-scheduled MXU1 tiles.

This tests numerical sensitivity using the same physical E4M3 operands as the
native MXU0 application. Every tile is a separate model launch, so its summed
cycles do not isolate an MXU1 speed advantage over the persistent MXU0 program.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from probe_patch_mxu1_continuation import BASE, TILE_BYTES, measure_candidate, program, run_checked
from probe_pi05_expert_q_mxu1_tile import decode_output, error
from verify_real_expert_q_receipt import logical_output

M, N, K = 50, 2048, 1024
K_TILES = K // 32
TILE_BYTES_FULL_K = K_TILES * TILE_BYTES
M_TILES, N_TILES = (M + 31) // 32, N // 32


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operands", type=Path, required=True)
    parser.add_argument("--native-compiled", type=Path, required=True)
    parser.add_argument("--native-output", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--merlin-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="47b8599d8ffbe5ddd96059ffe2b5be2427a410f5")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--max-cycles", type=int, default=2_000_000)
    parser.add_argument("--max-tiles", type=int, default=M_TILES * N_TILES)
    parser.add_argument("--progress-every", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.repetitions != 2 or args.warmup != 0 or not 1 <= args.max_tiles <= M_TILES * N_TILES:
        parser.error("fresh output directory, two repetitions, zero warmup, and 1..128 tiles required")
    args.out.mkdir(parents=True)
    manifest_bytes = (args.operands / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    supported = manifest["schema"] == "merlin.atlas_real_projection_operands.v1" or (
        manifest["schema"] == "merlin.atlas_real_matrix_operands.v1"
        and manifest["scope"] == "pi05_expert_layer_0_q_compiled_diagnostic_global_scale_3_11"
        and manifest["activation_e8m0_code"] == 124
        and manifest["weight_e8m0_code"] == 116
    )
    if (
        not supported
        or manifest["matrix_shape"] != [M, N, K]
        or manifest.get("npu_model_revision", args.model_revision) != args.model_revision
    ):
        raise ValueError("expert Q operand contract differs")
    files = {}
    for name, record in manifest["files"].items():
        raw = (args.operands / name).read_bytes()
        if len(raw) != record["bytes"] or digest(raw) != record["sha256"]:
            raise ValueError(f"expert Q operand differs: {name}")
        files[name] = raw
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
        if full.extents != (M, N, K) or body.extents != full.extents or stream is not None:
            raise ValueError("native Q plan differs")
        a_packed, w_packed = materialize_looped_mnk_inputs(
            body, {request.nodes[0].id: files["activation-e4m3.bin"], request.nodes[1].id: files["weight-e4m3.bin"]}
        )
    if len(a_packed) != M_TILES * TILE_BYTES_FULL_K or len(w_packed) != N_TILES * TILE_BYTES_FULL_K:
        raise ValueError("native physical operand sizes differ")
    (args.out / "native-activation-tiles.bin").write_bytes(a_packed)
    (args.out / "native-weight-tiles.bin").write_bytes(w_packed)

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
        raise ValueError("atlas-emit words differ from pinned model assembler")
    (args.out / "program.bin").write_bytes(binary)

    source = np.frombuffer(files["source-output-f32.bin"], dtype="<f4").reshape(M, N)
    formatted = np.frombuffer(files["format-output-f32.bin"], dtype="<f4").reshape(M, N)
    a_source = np.frombuffer(files["activation-e4m3.bin"], dtype=np.uint8).reshape(M, K)
    w_source = np.frombuffer(files["weight-e4m3.bin"], dtype=np.uint8).reshape(N, K)
    scale = 2.0 ** (manifest["activation_e8m0_code"] + manifest["weight_e8m0_code"] - 254)
    outputs = [bytearray(M_TILES * N_TILES * 2048) for _ in range(2)]
    rows = []
    cycle_sum = [0, 0]
    traffic_sum = [{"activation_load": 0, "weight_load": 0, "store": 0} for _ in range(2)]
    memory_contract = None
    for index in range(args.max_tiles):
        m_tile, n_tile = divmod(index, N_TILES)
        m_start, n_start = m_tile * 32, n_tile * 32
        valid_m = min(32, M - m_start)
        a_panel = np.pad(a_source[m_start : m_start + valid_m], ((0, 32 - valid_m), (0, 0)))
        w_panel = w_source[n_start : n_start + 32]
        activation = a_panel.reshape(32, K_TILES, 32).transpose(1, 0, 2).tobytes()
        weight = w_panel.reshape(32, K_TILES, 32).transpose(1, 0, 2).tobytes()
        if (
            activation != a_packed[m_tile * TILE_BYTES_FULL_K : (m_tile + 1) * TILE_BYTES_FULL_K]
            or weight != w_packed[n_tile * TILE_BYTES_FULL_K : (n_tile + 1) * TILE_BYTES_FULL_K]
        ):
            raise ValueError(f"MXU1 and native MXU0 physical input bytes differ: {m_start},{n_start}")

        def tile_metrics(raw: bytes, _m: int, _n: int) -> dict:
            _, values = decode_output(raw)
            actual = values[:valid_m] * scale
            return {
                "error_vs_source_f32": error(actual, source[m_start : m_start + valid_m, n_start : n_start + 32]),
                "error_vs_format_only_f32": error(
                    actual, formatted[m_start : m_start + valid_m, n_start : n_start + 32]
                ),
            }

        tile_dir = args.out / f"tile-m{m_start:02d}-n{n_start:04d}"
        tile_dir.mkdir()
        tile_args = SimpleNamespace(**vars(args))
        tile_args.out = tile_dir
        measured = measure_candidate(
            tile_args,
            binary,
            activation,
            weight,
            input_addresses=(BASE, BASE + TILE_BYTES_FULL_K),
            output_address=BASE + 2 * TILE_BYTES_FULL_K,
            output_prefix="mxu1",
            reduction_k=K,
            metrics_fn=tile_metrics,
        )
        if memory_contract is None:
            memory_contract = measured["memory_contract"]
        elif measured["memory_contract"] != memory_contract:
            raise ValueError("model or memory contract changed across Q tiles")
        for repeat, sample in enumerate(measured["samples"]):
            raw = (tile_dir / f"mxu1-sample-{repeat:02d}.bin").read_bytes()
            if digest(raw) != sample["output_sha256"]:
                raise ValueError("MXU1 tile output differs from receipt")
            outputs[repeat][index * 2048 : (index + 1) * 2048] = raw
            cycle_sum[repeat] += sample["device_cycles"]
            for name in traffic_sum[repeat]:
                traffic_sum[repeat][name] += sample["dma_bytes_by_operand"][name]
        if measured["samples"][0]["output_sha256"] != measured["samples"][1]["output_sha256"]:
            raise ValueError("MXU1 tile output differs across repetitions")
        rows.append(
            {
                "tile_index": index,
                "m_start": m_start,
                "n_start": n_start,
                "output_sha256": measured["samples"][0]["output_sha256"],
                "model_cycles": measured["samples"][0]["device_cycles"],
                "dma_bytes_by_operand": measured["samples"][0]["dma_bytes_by_operand"],
                "error_vs_source_f32": measured["samples"][0]["output_metrics"]["error_vs_source_f32"],
                "error_vs_format_only_f32": measured["samples"][0]["output_metrics"]["error_vs_format_only_f32"],
            }
        )
        if (index + 1) % args.progress_every == 0 or index + 1 == args.max_tiles:
            print(f"MXU1 expert Q tile {index + 1}/{args.max_tiles}: m={m_start}, n={n_start}", flush=True)
    if outputs[0] != outputs[1] or cycle_sum[0] != cycle_sum[1]:
        raise ValueError("MXU1 matrix output or cycles differ across repeated tiles")
    report = {
        "schema": "merlin.atlas_pi05_real_expert_q_mxu1_matrix.v1",
        "scope": "hand_scheduled_mxu1_matrix_body_not_semantic_selection_or_complete_layer",
        "source_shape": [M, N, K],
        "tile_shape": [32, 32, K],
        "complete": args.max_tiles == M_TILES * N_TILES,
        "tiles_measured": args.max_tiles,
        "operand_manifest_sha256": digest(manifest_bytes),
        "native_program_sha256": digest((args.native_compiled / "program.bin").read_bytes()),
        "native_output_sha256": digest(args.native_output.read_bytes()),
        "mxu1_program_sha256": digest(binary),
        "npu_model_words_equal": True,
        "compiled_timing_checked": True,
        "same_physical_e4m3_input_bytes": True,
        "model_revision": args.model_revision,
        "memory_contract": memory_contract,
        "repetitions_per_tile": 2,
        "aggregate_model_cycles": cycle_sum,
        "aggregate_dma_bytes_by_operand": traffic_sum,
        "tiles": rows,
        "rtl_simulated": False,
        "source_layer_equivalence_qualified": False,
    }
    if report["complete"]:
        actual = logical_output(bytes(outputs[0]), M, N) * scale
        report["mxu1_error_vs_source_f32"] = error(actual, source)
        report["mxu1_error_vs_format_only_f32"] = error(actual, formatted)
        report["mxu1_output_sha256"] = digest(bytes(outputs[0]))
        report["native_error_vs_source_f32"] = error(
            logical_output(args.native_output.read_bytes(), M, N) * scale, source
        )
        for repeat, payload in enumerate(outputs):
            (args.out / f"full-output-sample-{repeat:02d}.bin").write_bytes(payload)
    (args.out / "matrix-body.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "complete": report["complete"],
                "tiles_measured": report["tiles_measured"],
                "aggregate_model_cycles": cycle_sum,
                "mxu1_error_vs_source_f32": report.get("mxu1_error_vs_source_f32"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
