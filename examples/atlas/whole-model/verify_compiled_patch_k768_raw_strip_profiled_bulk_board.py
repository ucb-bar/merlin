#!/usr/bin/env python3
"""Regenerate the profiled Conv bulk runner and exercise offline recovery."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from prepare_compiled_patch_k768_raw_strip_profiled_bulk_board import HERE, TASK_TMP, build


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if not out.is_relative_to(TASK_TMP.resolve()) or out.exists():
        parser.error("output must be a fresh directory inside this task's .tmp")
    prepared = build(argparse.Namespace(**vars(args), out=out))
    committed = HERE / "board_runners" / "compiler_patch_k768_raw_strip_profiled"
    asset_names = ("run.openocd.tcl", "vmem-input.bin", "vmem-expected.bin", "imem-program.bin")
    for name in asset_names:
        if (out / name).read_bytes() != (committed / name).read_bytes():
            raise ValueError(f"committed {name} differs from fresh source/compiler output")
    pinned_preparation = json.loads((committed / "preparation.json").read_text())
    varying = {"fresh_compile_receipt_sha256"}
    if {k: v for k, v in prepared.items() if k not in varying} != {
        k: v for k, v in pinned_preparation.items() if k not in varying
    }:
        raise ValueError("committed preparation contract differs from regeneration")
    if not prepared["board_ready"] or prepared["board_executed"] or prepared["requires_dram"]:
        raise ValueError("candidate is not offline-ready, resident, no-DRAM")
    scenarios = {}
    for scenario in (
        "pass",
        "wrong_misa",
        "wrong_status",
        "counter_zero",
        "cycle_zero",
        "completion_zero",
        "output_corrupt",
        "timeout",
        "stage_partial",
        "backup_verify_failure",
        "stop_failure",
        "vm_restore_failure",
        "im_restore_failure",
    ):
        process = subprocess.run(
            [
                "tclsh",
                str(HERE / "dry_run_compiled_patch_k768_raw_strip_profiled_bulk_runner.tcl"),
                scenario,
                str(out / "run.openocd.tcl"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        log = process.stdout
        result = "PASS" if scenario == "pass" else "FAIL"
        if (
            f"DRY_RUN_PASS case=compiler_patch_k768_raw_strip_profiled_bulk scenario={scenario}" not in log
            or f"RUN_RESULT={result}" not in log
        ):
            raise ValueError(f"dry-run {scenario} missed expected cleanup/result")
        (out / f"dry-run-{scenario}.log").write_text(log)
        scenarios[scenario] = {"result": result, "log_sha256": sha(log.encode())}

    # Real OpenOCD/Jim must reject asset tampering before JTAG initialization.
    tampered = out / "tampered-assets"
    tampered.mkdir()
    for name in asset_names:
        shutil.copyfile(out / name, tampered / name)
    image = bytearray((tampered / "imem-program.bin").read_bytes())
    image[0] ^= 1
    (tampered / "imem-program.bin").write_bytes(image)
    process = subprocess.run(
        ["openocd", "-f", str(tampered / "run.openocd.tcl")],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    tamper_log = process.stdout + process.stderr
    if (
        "asset SHA-256 mismatch" not in tamper_log
        or "RUN_RESULT=FAIL" not in tamper_log
        or "BACKUP_DIR=" in tamper_log
        or "HOST_MISA=" in tamper_log
    ):
        raise ValueError("real OpenOCD did not reject tampered Conv program before JTAG init")
    (out / "real-openocd-tampered-preflight.log").write_text(tamper_log)
    verification = {
        "schema": "merlin.compiler_patch_k768_raw_strip_profiled_bulk_board_dryrun.v1",
        "board_executed": False,
        "program_sha256": prepared["program_sha256"],
        "runner_sha256": prepared["runner_sha256"],
        "asset_sha256": prepared["asset_sha256"],
        "scenarios": scenarios,
        "real_openocd_tampered_preflight_log_sha256": sha(tamper_log.encode()),
    }
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps({"program_sha256": prepared["program_sha256"], "scenarios": list(scenarios)}))


if __name__ == "__main__":
    main()
