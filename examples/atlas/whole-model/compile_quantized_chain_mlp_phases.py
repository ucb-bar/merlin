#!/usr/bin/env python3
"""Compile every connected expert MLP phase through Merlin's no-DRAM mode."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from generate_expert_connected_k32 import sha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.out_dir.exists() or not 1 <= args.workers <= 12:
        parser.error("output must be fresh and workers in [1,12]")
    abi = json.loads((args.phase_dir / "abi.json").read_text())
    layer_sequence = abi.get("schema") == "merlin.atlas_layer_phase_sequence.v1"
    if not layer_sequence and (
        abi.get("schema") != "merlin.smolvla_quantized_chain_mlp_connected_tile.v1"
        or len(abi["phase_names"]) not in (65, 66)
    ):
        raise ValueError("not the pinned 65/66-phase connected MLP schedule")
    if layer_sequence and (
        not abi["phase_names"]
        or len(set(abi["phase_names"])) != len(abi["phase_names"])
        or abi.get("requires_dram") is not False
        or abi.get("dma_bytes") != 0
    ):
        raise ValueError("layer phase sequence is not an admitted no-DRAM schedule")
    for name in abi["phase_names"]:
        virtual = args.phase_dir / f"{name}.mlir"
        source = args.phase_dir / f"{name}.source-receipt.json"
        if (
            sha(virtual.read_bytes()) != abi["sources_sha256"][virtual.name]
            or sha(source.read_bytes()) != abi["source_receipt_sha256_by_phase"][name]
        ):
            raise ValueError(f"phase {name} source differs from ABI")
    args.out_dir.mkdir(parents=True)

    def compile_one(name: str) -> tuple[str, dict]:
        command = [
            sys.executable,
            "-m",
            "merlin.compile_cli",
            "--atlas-bringup-no-dram",
            "--bringup-profile-kernel-cycles",
            "--workload",
            f"smolvla-chain-mlp-{name}",
            "--bringup-virtual-ir",
            str(args.phase_dir / f"{name}.mlir"),
            "--bringup-source-receipt",
            str(args.phase_dir / f"{name}.source-receipt.json"),
            "--bringup-compiler-bin",
            str(args.atlas_bin),
            "--bringup-compiler-source",
            str(args.atlas_source),
            "--output",
            str(args.out_dir / name),
            "--json",
        ]
        process = subprocess.run(command, capture_output=True, text=True, env=os.environ.copy(), check=False)
        if process.returncode:
            raise RuntimeError(f"{name} Merlin CLI failed: {process.stderr[-2000:]} {process.stdout[-2000:]}")
        result = json.loads(process.stdout)
        if result.get("status") != "compiled":
            raise RuntimeError(f"{name} {result}")
        return name, result

    compiled = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(compile_one, name): name for name in abi["phase_names"]}
        for future in as_completed(futures):
            name, result = future.result()
            compiled[name] = result
    images = {}
    for name in abi["phase_names"]:
        directory = args.out_dir / name
        receipt = json.loads((directory / "receipt.json").read_text())
        image = (directory / "program.bin").read_bytes()
        if (
            sha(image) != receipt["program_sha256"]
            or len(image) > 65536
            or receipt["requires_dram"]
            or receipt["dma_instruction_count"]
            or receipt["source_receipt_sha256"] != abi["source_receipt_sha256_by_phase"][name]
            or receipt.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
        ):
            raise ValueError(f"phase {name} compilation contract failed")
        images[name] = {
            "program_sha256": receipt["program_sha256"],
            "program_bytes": len(image),
            "compile_receipt_sha256": sha((directory / "receipt.json").read_bytes()),
        }
    manifest = {
        "schema": "merlin.atlas_layer_phase_sequence_compiled.v1"
        if layer_sequence
        else "merlin.smolvla_quantized_chain_mlp_compiled_tile.v1",
        "source_abi_sha256": sha((args.phase_dir / "abi.json").read_bytes()),
        "quantization_id": abi["quantization_id"],
        "source_fixture_sha256": abi["source_fixture_sha256"],
        "phase_names": abi["phase_names"],
        "images": images,
        "max_program_bytes": max(row["program_bytes"] for row in images.values()),
        "requires_dram": False,
        "dma_instruction_count": 0,
        "board_runs": 0,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"compiled": len(images), "max_program_bytes": manifest["max_program_bytes"]}))


if __name__ == "__main__":
    main()
