#!/usr/bin/env python3
"""Bind a compiler-produced quantized-chain gate to exact full-VMEM model states."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

VMEM_BYTES = 1048576
IMEM_LIMIT = 65536


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checked(path: Path, digest: str, size: int | None = None) -> bytes:
    data = path.read_bytes()
    if sha(data) != digest or (size is not None and len(data) != size):
        raise ValueError(f"size or SHA-256 differs: {path.name}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("baseline", "lookahead"), required=True)
    parser.add_argument("--paired-dir", type=Path, required=True)
    parser.add_argument("--sparse-dir", type=Path, required=True)
    parser.add_argument("--compiled-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("output directory must be fresh")

    paired_raw = (args.paired_dir / "manifest.json").read_bytes()
    paired = json.loads(paired_raw)
    sparse_raw = (args.sparse_dir / "manifest.json").read_bytes()
    sparse = json.loads(sparse_raw)
    selected = paired.get("models", {}).get(args.variant, {})
    if (
        paired.get("schema") != "merlin.quantized_chain_gate_paired_full_vmem.v1"
        or paired.get("measurement_window_id") != "atlas.dbg1_c00_delta32.v1"
        or paired.get("bytes_per_image") != VMEM_BYTES
        or paired.get("initial_fill_byte") != 0xCD
        or paired.get("board_runs") != 0
        or sparse.get("schema") != "merlin.atlas_sparse_resident_loader.v1"
        or sparse.get("scope") != "quantized_chain_gate_output"
        or sparse.get("board_runs") != 0
        or sparse.get("program_sha256") != selected.get("program_sha256")
        or sparse.get("model_prelaunch_full_vmem_sha256") != paired.get("prelaunch_sha256")
        or selected.get("prelaunch_full_vmem_sha256") != paired.get("prelaunch_sha256")
        or selected.get("postlaunch_full_vmem_sha256") != paired.get("postlaunch_sha256")
    ):
        raise ValueError("paired model state and sparse loader disagree")

    prelaunch = checked(args.paired_dir / paired["prelaunch_file"], paired["prelaunch_sha256"], VMEM_BYTES)
    postlaunch = checked(args.paired_dir / paired["postlaunch_file"], paired["postlaunch_sha256"], VMEM_BYTES)
    model_raw = checked(args.paired_dir / selected["model_receipt_file"], selected["model_receipt_sha256"])
    model = json.loads(model_raw)
    compile_raw = checked(args.compiled_dir / "compile_receipt.json", model["compiler_receipt_sha256"])
    compiled = json.loads(compile_raw)
    program = checked(
        args.sparse_dir / sparse["program_file"],
        sparse["program_sha256"],
        4 * sparse["program_imem_words"],
    )
    if (
        model.get("schema") != "merlin.smolvla_gate_m64n128_mixed_virtual_compiled_model.v1"
        or model.get("quantized_chain_activation") is not True
        or model.get("quantization_id") != sparse.get("quantization_id")
        or model.get("model_source", {}).get("revision") != "74982e7c68bd28ba6505b4df37290f198102ccce"
        or model.get("measurement_window_id") != "atlas.dbg1_c00_delta32.v1"
        or model.get("random_init_seeds") != [317, 719]
        or len(model.get("samples", [])) != 2
        or model["samples"][0] != model["samples"][1]
        or model.get("board_runs") != 0
        or model.get("requires_dram") is not False
        or model.get("dma_bytes") != 0
        or model.get("program_sha256") != sha(program)
        or model["samples"][0]["prelaunch_full_vmem_sha256"] != sha(prelaunch)
        or model["samples"][0]["full_vmem_sha256"] != sha(postlaunch)
        or model["samples"][0]["kernel_cycle_delta32_dbg1"] != selected["target_cycles_dbg1"]
        or compiled.get("program_sha256") != sha(program)
        or compiled.get("program_bytes") != len(program)
        or compiled.get("mode_flag") != "--atlas-bringup-no-dram"
        or compiled.get("compiler_pass") != "--atlas-compile=program-size-limit-bytes=65536 profile-kernel-cycles=true"
        or compiled.get("requires_dram") is not False
        or compiled.get("dma_instruction_count") != 0
        or compiled.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
        or len(program) > IMEM_LIMIT
        or program != (args.compiled_dir / "program.bin").read_bytes()
    ):
        raise ValueError("compiler program and two-seed model receipt disagree")

    regions = sparse["input_regions"]
    if [region.get("purpose") for region in regions] != ["activation", "weight"]:
        raise ValueError("expected one activation region and one weight region")
    for region in regions:
        start = region["vmem_byte_address"]
        size = 4 * region["word_count"]
        if start % 4 or start + size > VMEM_BYTES:
            raise ValueError("input region outside aligned VMEM")
        payload = checked(args.sparse_dir / region["file"], region["sha256"], size)
        if prelaunch[start : start + size] != payload:
            raise ValueError("full prelaunch state differs from exact sparse input")
    output = sparse["expected_output_region"]
    out_start = output["vmem_byte_address"]
    out_size = 4 * output["word_count"]
    expected_output = checked(args.sparse_dir / output["file"], output["sha256"], out_size)
    if postlaunch[out_start : out_start + out_size] != expected_output:
        raise ValueError("full postlaunch state differs from exact sparse output")

    args.out_dir.mkdir(parents=True)
    for filename, data in (
        ("paired_manifest.json", paired_raw),
        ("sparse_manifest.json", sparse_raw),
        ("model_receipt.json", model_raw),
        ("compile-receipt-000.json", compile_raw),
        ("upload-000-000.bin", prelaunch),
        ("expected-000.bin", postlaunch),
        ("program-000.bin", program),
    ):
        (args.out_dir / filename).write_bytes(data)
    phase = {
        "index": 0,
        "name": "gate_n128",
        "program_file": "program-000.bin",
        "program_bytes": len(program),
        "program_sha256": sha(program),
        "compiler_receipt_file": "compile-receipt-000.json",
        "compiler_receipt_bytes": len(compile_raw),
        "compiler_receipt_sha256": sha(compile_raw),
        "expected_file": "expected-000.bin",
        "expected_sha256": sha(postlaunch),
        "staged_vmem_sha256": sha(prelaunch),
        "model_profile_cycles": selected["target_cycles_dbg1"],
        "model_cycles": model["samples"][0]["device_cycles"],
        "model_instret": model["samples"][0]["instruction_csr"],
        "uploads": [
            {
                "kind": "initial_state",
                "category": "initial_state",
                "byte": 0,
                "bytes": VMEM_BYTES,
                "file": "upload-000-000.bin",
                "sha256": sha(prelaunch),
            }
        ],
    }
    manifest = {
        "schema": "merlin.atlas_connected_board_episode.v1",
        "workload": f"smolvla_gate_{args.variant}",
        "gate_variant": args.variant,
        "quantization_id": model["quantization_id"],
        "mode_flag": "--atlas-bringup-no-dram",
        "profile_flag": "--bringup-profile-kernel-cycles",
        "vmem_bytes": VMEM_BYTES,
        "imem_limit_bytes": IMEM_LIMIT,
        "requires_dram": False,
        "dma_bytes": 0,
        "phase_count": 1,
        "model_receipt_sha256": sha(model_raw),
        "paired_manifest_bytes": len(paired_raw),
        "paired_manifest_sha256": sha(paired_raw),
        "sparse_manifest_bytes": len(sparse_raw),
        "sparse_manifest_sha256": sha(sparse_raw),
        "phases": [phase],
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "variant": args.variant,
                "program_sha256": sha(program),
                "model_cycles_dbg1": phase["model_profile_cycles"],
                "model_instret": phase["model_instret"],
                "prelaunch_sha256": sha(prelaunch),
                "postlaunch_sha256": sha(postlaunch),
            }
        )
    )


if __name__ == "__main__":
    main()
