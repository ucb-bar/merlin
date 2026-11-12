#!/usr/bin/env python3
"""Compile all 32 resident N64 subgroups of the pretrained SmolVLA gate."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from atlas_bringup_gate import digest
from emit_gate_full_phase_virtual import PHASE_N_TILES

SELECTED_RTL = "0079c0541111197741a231c002e3843fa6f545b2"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--compiler-bin", type=Path, required=True)
    parser.add_argument("--compiler-source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--mixed-units", action="store_true")
    parser.add_argument("--profile-kernel-cycles", action="store_true")
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("output directory must be fresh")
    if not 1 <= args.jobs <= 4:
        parser.error("--jobs must be 1..4")
    root = Path(__file__).resolve().parents[3]
    fixture = args.fixture_npz.resolve()
    receipt = args.fixture_receipt.resolve()
    compiler_bin = args.compiler_bin.resolve()
    compiler_source = args.compiler_source.resolve()
    output = args.out_dir.resolve()
    output.mkdir(parents=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")

    def compile_group(phase: int, group: int) -> dict:
        stem = f"p{phase}g{group:02d}"
        source_dir = output / f"{stem}_source"
        compiled_dir = output / f"{stem}_compiled"
        emit = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("emit_gate_full_phase_virtual.py")),
                "--fixture-npz",
                str(fixture),
                "--fixture-receipt",
                str(receipt),
                "--phase",
                str(phase),
                "--group",
                str(group),
                *(["--mixed-units"] if args.mixed_units else []),
                "--out-dir",
                str(source_dir),
            ],
            cwd=root,
            env=env,
            text=True,
            capture_output=True,
        )
        if emit.returncode:
            raise RuntimeError(f"{stem} semantic/virtual emission failed: {emit.stderr}")
        compile_result = subprocess.run(
            [
                sys.executable,
                "-m",
                "merlin.compile_cli",
                "--atlas-bringup-no-dram",
                *(["--bringup-profile-kernel-cycles"] if args.profile_kernel_cycles else []),
                "--workload",
                "smolvla-gate-full-phase-n64-mixed" if args.mixed_units else "smolvla-gate-full-phase-n64",
                "--bringup-virtual-ir",
                str(source_dir / "virtual.mlir"),
                "--bringup-source-receipt",
                str(source_dir / "receipt.json"),
                "--bringup-compiler-bin",
                str(compiler_bin),
                "--bringup-compiler-source",
                str(compiler_source),
                "--output",
                str(compiled_dir),
                "--run",
                "none",
                "--json",
            ],
            cwd=root,
            env=env,
            text=True,
            capture_output=True,
        )
        if compile_result.returncode:
            raise RuntimeError(f"{stem} registered Atlas compile failed: {compile_result.stderr}")
        compiled = json.loads((compiled_dir / "receipt.json").read_text())
        source = json.loads((source_dir / "receipt.json").read_text())
        image = (compiled_dir / "program.bin").read_bytes()
        if (
            compiled["mode_flag"] != "--atlas-bringup-no-dram"
            or compiled["selected_rtl_revision"] != SELECTED_RTL
            or compiled["requires_dram"]
            or compiled["dma_instruction_count"]
            or compiled["program_bytes"] != len(image)
            or len(image) > 65536
            or digest(image) != compiled["program_sha256"]
            or compiled["virtual_sha256"] != source["virtual_sha256"]
            or not source["resident_full_vmem"]
            or source["schema"]
            != (
                "merlin.smolvla_gate_full_phase_n64_mixed_virtual_source.v1"
                if args.mixed_units
                else "merlin.smolvla_gate_full_phase_n64_virtual_source.v1"
            )
            or source.get("output_units") != ([0, 1, 0, 1] if args.mixed_units else None)
            or (
                compiled.get("kernel_cycle_profile", {}).get("schema") != "atlas.dbg1_c00_delta32.v1"
                if args.profile_kernel_cycles
                else compiled.get("kernel_cycle_profile") is not None
            )
        ):
            raise ValueError(f"{stem} violates pinned bringup compilation contract")
        return {
            "phase": phase,
            "group": group,
            "global_n_tile_start": source["global_n_tile_start"],
            "source_dir": source_dir.name,
            "compiled_dir": compiled_dir.name,
            "request_digest": source["request_digest"],
            "virtual_sha256": source["virtual_sha256"],
            "program_sha256": compiled["program_sha256"],
            "program_bytes": len(image),
            "kernel_cycle_profile": compiled.get("kernel_cycle_profile"),
            "output_oracle_hashes": source["target_oracle_vmem_bytes_sha256"],
            **(
                {
                    "source_receipt_sha256": digest((source_dir / "receipt.json").read_bytes()),
                    "source_request_sha256": digest((source_dir / "request.json").read_bytes()),
                }
                if args.mixed_units
                else {}
            ),
        }

    cases = [(phase, group) for phase, tiles in enumerate(PHASE_N_TILES) for group in range(tiles // 2)]
    entries = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(compile_group, phase, group): (phase, group) for phase, group in cases}
        for future in as_completed(pending):
            entry = future.result()
            entries.append(entry)
            print(
                json.dumps(
                    {
                        "phase": entry["phase"],
                        "group": entry["group"],
                        "program_bytes": entry["program_bytes"],
                    }
                ),
                flush=True,
            )
    entries.sort(key=lambda entry: (entry["phase"], entry["group"]))
    if [entry["global_n_tile_start"] for entry in entries] != list(range(0, 64, 2)):
        raise ValueError("phase groups do not cover every N32 tile exactly once")
    first = json.loads((output / entries[0]["compiled_dir"] / "receipt.json").read_text())
    manifest = {
        "schema": (
            "merlin.smolvla_gate_full_three_phase_mixed_compile.v1"
            if args.mixed_units
            else "merlin.smolvla_gate_full_three_phase_compile.v1"
        ),
        **({"output_units_per_group": [0, 1, 0, 1]} if args.mixed_units else {}),
        "source_fixture_sha256": digest(fixture.read_bytes()),
        "compiler_source_revision": first["compiler_source_revision"],
        "compiler_tool_sha256": first["compiler_tool_sha256"],
        "selected_rtl_revision": SELECTED_RTL,
        "mode_flag": "--atlas-bringup-no-dram",
        "profile_flag": "--bringup-profile-kernel-cycles" if args.profile_kernel_cycles else None,
        "vmem_bytes": 1048576,
        "practical_program_cap_bytes": 65536,
        "phase_n_tiles": list(PHASE_N_TILES),
        "phase_weight_upload_bytes": [tiles * 23 * 1024 for tiles in PHASE_N_TILES],
        "total_images": len(entries),
        "largest_program_bytes": max(entry["program_bytes"] for entry in entries),
        "requires_dram": False,
        "dma_instruction_count": 0,
        "entries": entries,
        "model_verified": False,
        "board_runs": 0,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"images": len(entries), "largest_program_bytes": manifest["largest_program_bytes"]}))


if __name__ == "__main__":
    main()
