#!/usr/bin/env python3
"""Regenerate the profiled attention runner and exercise its offline cleanup paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from prepare_attention_q0_n64_profiled_board import HERE, TASK_TMP, prepare


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(TASK_TMP.resolve()) or out.exists():
        parser.error("output must be a fresh directory in the task .tmp")
    prepared = prepare(args)
    committed = HERE / "board_runners/attention_q0_n64_profiled"
    assets = (
        "vmem-input.bin",
        "vmem-expected.bin",
        "imem-program.bin",
        "run.openocd.tcl",
        "model_receipt.json",
        "preparation.json",
    )
    hashes = {}
    for name in assets:
        generated = (out / name).read_bytes()
        if generated != (committed / name).read_bytes():
            raise ValueError(f"committed {name} differs from fresh source/compile/model output")
        hashes[name] = sha(generated)
    if (
        not prepared["board_ready"]
        or prepared["board_executed"]
        or prepared["requires_dram"]
        or prepared["dma_instruction_count"]
        or prepared["imem_backup_bytes"] > 65536
        or prepared["vmem_backup_bytes"] > 1048576
    ):
        raise ValueError("attention runner admission differs")
    scenarios = (
        "pass",
        "wrong_misa",
        "wrong_status",
        "counter_zero",
        "cycle_zero",
        "output_corrupt",
        "timeout",
        "stage_partial",
        "backup_verify_failure",
        "stop_failure",
        "vm_restore_failure",
        "im_restore_failure",
    )
    for scenario in scenarios:
        process = subprocess.run(
            [
                "tclsh",
                str(HERE / "dry_run_attention_q0_n64_profiled_bulk_runner.tcl"),
                scenario,
                str(out / "run.openocd.tcl"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        marker = f"DRY_RUN_PASS case=compiler_attention_q0_n64_profiled_bulk scenario={scenario}"
        if marker not in process.stdout:
            raise ValueError(f"dry-run {scenario} did not reach expected result")
    verification = {
        "schema": "merlin.attention_q0_n64_profiled_board_dryrun.v1",
        "board_executed": False,
        "program_sha256": prepared["program_sha256"],
        "artifact_sha256": hashes,
        "scenarios": list(scenarios),
    }
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps({"program_sha256": prepared["program_sha256"], "scenarios": len(scenarios)}))


if __name__ == "__main__":
    main()
