#!/usr/bin/env python3
"""Regenerate the compiler gate K32 board runner and dry-run all cleanup paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from prepare_compiled_gate32_k32_board import HERE, TASK_TMP, build


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--profile-kernel-cycles", action="store_true")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if not out.is_relative_to(TASK_TMP.resolve()) or out.exists():
        parser.error("output must be a fresh directory in this task's .tmp")
    prepared = build(argparse.Namespace(**vars(args), out=out))
    case_name = "compiler_gate32_k32_profiled" if args.profile_kernel_cycles else "compiler_gate32_k32"
    committed = HERE / "board_runners" / case_name
    hashes = {}
    for name in ("program.bin", "run.openocd.tcl"):
        raw = (out / name).read_bytes()
        if raw != (committed / name).read_bytes():
            raise ValueError(f"committed board {name} differs from freshly generated artifact")
        hashes[name] = sha(raw)
    committed_prep = json.loads((committed / "preparation.json").read_text())
    varying = {"fresh_compile_receipt_sha256"}
    if {key: value for key, value in prepared.items() if key not in varying} != {
        key: value for key, value in committed_prep.items() if key not in varying
    }:
        raise ValueError("committed preparation contract differs from regenerated one")
    if not prepared["board_ready"] or prepared["board_executed"] or prepared["requires_dram"]:
        raise ValueError("prepared candidate is not a no-DRAM offline board runner")
    scenarios = {}
    requested_scenarios = [
        "pass",
        "wrong_misa",
        "wrong_status",
        "counter_zero",
        "corrupt",
        "timeout",
        "stop_failure",
        "vm_restore_failure",
        "im_restore_failure",
    ]
    if args.profile_kernel_cycles:
        requested_scenarios.insert(4, "cycle_zero")
    for scenario in requested_scenarios:
        process = subprocess.run(
            ["tclsh", str(HERE / "dry_run_compiled_gate32_k32_runner.tcl"), scenario, str(out / "run.openocd.tcl")],
            check=True,
            capture_output=True,
            text=True,
        )
        log = process.stdout
        preflight = scenario in {"wrong_misa", "wrong_status"}
        safe = scenario in {"pass", "counter_zero", "cycle_zero", "corrupt", "timeout"}
        result = "PASS" if scenario == "pass" else "FAIL"
        if f"DRY_RUN_PASS case={case_name} scenario={scenario}" not in log or f"RUN_RESULT={result}" not in log:
            raise ValueError(f"dry-run {scenario} did not reach expected result")
        if safe and (
            "VMEM_RESTORED=1282 WORDS" not in log
            or f"IMEM_RESTORED={prepared['imem_save_words']} WORDS" not in log
            or "HOST_RESUME_RC=0" not in log
        ):
            raise ValueError(f"dry-run {scenario} did not restore and resume")
        if preflight and ("HOST_RESUME_RC=0" not in log or "VMEM_RESTORED=" in log or "IMEM_RESTORED=" in log):
            raise ValueError(f"dry-run {scenario} did not fail before memory writes and resume")
        if not safe and not preflight and ("HOST_HELD_HALTED_FOR_RECOVERY=1" not in log or "HOST_RESUME_RC=0" in log):
            raise ValueError(f"dry-run {scenario} resumed after unsafe restoration")
        (out / f"dry-run-{scenario}.log").write_text(log)
        scenarios[scenario] = {"result": result, "log_sha256": sha(log.encode())}
    verification = {
        "schema": "merlin.compiler_gate32_k32_board_dryrun.v1",
        "board_executed": False,
        "program_sha256": prepared["program_sha256"],
        "artifact_sha256": hashes,
        "scenarios": scenarios,
    }
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps({"program_sha256": prepared["program_sha256"], "scenarios": list(scenarios)}))


if __name__ == "__main__":
    main()
