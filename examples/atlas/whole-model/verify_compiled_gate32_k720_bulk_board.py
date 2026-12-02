#!/usr/bin/env python3
"""Regenerate the compiler K720 bulk runner and exercise offline recovery paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from prepare_compiled_gate32_k720_bulk_board import HERE, TASK_TMP, build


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
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if not out.is_relative_to(TASK_TMP.resolve()) or out.exists():
        parser.error("output must be a fresh directory inside this task's .tmp")
    prepared = build(argparse.Namespace(**vars(args), out=out))
    committed = HERE / "board_runners" / "compiler_gate32_k720_bulk"
    for name in ("run.openocd.tcl", "vmem-input.bin", "vmem-expected.bin", "imem-program.bin"):
        if (out / name).read_bytes() != (committed / name).read_bytes():
            raise ValueError(f"committed {name} differs from fresh source/compiler output")
    committed_prepared = json.loads((committed / "preparation.json").read_text())
    varying = {"fresh_compile_receipt_sha256"}
    if {k: v for k, v in prepared.items() if k not in varying} != {
        k: v for k, v in committed_prepared.items() if k not in varying
    }:
        raise ValueError("committed preparation contract differs from regenerated one")
    if not prepared["board_ready"] or prepared["board_executed"] or prepared["requires_dram"]:
        raise ValueError("prepared candidate is not offline-ready, resident, no-DRAM")

    scenarios = {}
    runner = out / "run.openocd.tcl"
    for scenario in (
        "pass",
        "wrong_misa",
        "wrong_status",
        "counter_zero",
        "output_corrupt",
        "timeout",
        "stage_partial",
        "backup_verify_failure",
        "stop_failure",
        "vm_restore_failure",
        "im_restore_failure",
    ):
        process = subprocess.run(
            ["tclsh", str(HERE / "dry_run_compiled_gate32_k720_bulk_runner.tcl"), scenario, str(runner)],
            check=True,
            capture_output=True,
            text=True,
        )
        log = process.stdout
        result = "PASS" if scenario == "pass" else "FAIL"
        if (
            f"DRY_RUN_PASS case=compiler_gate32_k720_bulk scenario={scenario}" not in log
            or f"RUN_RESULT={result}" not in log
        ):
            raise ValueError(f"dry-run {scenario} missed expected cleanup/result")
        (out / f"dry-run-{scenario}.log").write_text(log)
        scenarios[scenario] = {"result": result, "log_sha256": sha(log.encode())}

    # The real OpenOCD/Jim interpreter must reject a tampered image before init.
    tampered = out / "tampered-assets"
    tampered.mkdir()
    for name in ("run.openocd.tcl", "vmem-input.bin", "vmem-expected.bin", "imem-program.bin"):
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
        raise ValueError("real OpenOCD did not reject tampered image before JTAG init")
    (out / "real-openocd-tampered-preflight.log").write_text(tamper_log)
    probe_scenarios = {}
    probe_path = committed / "probe_bulk.openocd.tcl"
    probe_env = dict(os.environ)
    probe_env["ATLAS_RUN_SCRATCH_DIR"] = str(out / "probe-dryrun-scratch")
    for scenario in (
        "pass",
        "wrong_misa",
        "backup_failure",
        "load_partial",
        "bulk_restore_failure",
        "fallback_failure",
    ):
        probe_process = subprocess.run(
            ["tclsh", str(HERE / "dry_run_gate_k720_bulk_probe.tcl"), scenario, str(probe_path)],
            check=True,
            capture_output=True,
            text=True,
            env=probe_env,
        )
        probe_log = probe_process.stdout
        if f"DRY_RUN_PASS case=bulk_transport_probe scenario={scenario}" not in probe_log:
            raise ValueError(f"bulk transport probe dry-run {scenario} did not pass")
        (out / f"probe-dry-run-{scenario}.log").write_text(probe_log)
        probe_scenarios[scenario] = sha(probe_log.encode())
    verification = {
        "schema": "merlin.compiler_gate32_k720_bulk_board_dryrun.v1",
        "board_executed": False,
        "program_sha256": prepared["program_sha256"],
        "runner_sha256": prepared["runner_sha256"],
        "asset_sha256": prepared["asset_sha256"],
        "scenarios": scenarios,
        "bulk_probe_sha256": sha(probe_path.read_bytes()),
        "bulk_probe_scenarios": probe_scenarios,
        "real_openocd_tampered_preflight_log_sha256": sha(tamper_log.encode()),
    }
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps({"program_sha256": prepared["program_sha256"], "scenarios": list(scenarios)}))


if __name__ == "__main__":
    main()
