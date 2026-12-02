#!/usr/bin/env python3
"""Recompile, model-replay, and fault-test the profiled K720 bulk runner offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from prepare_compiled_gate32_k720_profiled_board import HERE, TASK_TMP, build


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-git-dir", type=Path, required=True)
    parser.add_argument("--model-python", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if not out.is_relative_to(TASK_TMP.resolve()) or out.exists():
        parser.error("output must be a fresh directory inside this task's .tmp")
    prepared = build(argparse.Namespace(**vars(args), out=out))
    committed = HERE / "board_runners" / "compiler_gate32_k720_profiled_bulk"
    for name in ("run.openocd.tcl", "vmem-input.bin", "vmem-expected.bin", "imem-program.bin"):
        if (out / name).read_bytes() != (committed / name).read_bytes():
            raise ValueError(f"committed profiled {name} differs from fresh compiler/source output")
    committed_prepared = json.loads((committed / "preparation.json").read_text())
    varying = {"fresh_compile_receipt_sha256"}
    if {k: v for k, v in prepared.items() if k not in varying} != {
        k: v for k, v in committed_prepared.items() if k not in varying
    }:
        raise ValueError("committed profiled preparation contract differs")
    if not prepared["board_ready"] or prepared["board_executed"] or prepared["requires_dram"]:
        raise ValueError("profiled candidate is not offline-ready, resident, no-DRAM")

    model_out = out / "model-replay.json"
    model_env = dict(os.environ)
    model_env["PYTHONPATH"] = ":".join((str(HERE.parents[2] / "src"), str(args.atlas_source), str(args.model_root)))
    model_env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        [
            str(args.model_python),
            str(HERE / "profile_gate_virtual_compiled.py"),
            "--compiled-dir",
            str(out / "compile"),
            "--fixture-npz",
            str(args.fixture),
            "--atlas-source",
            str(args.atlas_source),
            "--model-root",
            str(args.model_root),
            "--model-git-dir",
            str(args.model_git_dir),
            "--out",
            str(model_out),
        ],
        cwd=HERE.parents[2],
        env=model_env,
        check=True,
        capture_output=True,
        text=True,
    )
    observed_model = json.loads(model_out.read_text())
    expected_model = json.loads((HERE / "fixtures" / "gate_virtual_k720_profiled" / "model_receipt.json").read_text())
    if (
        observed_model["program_sha256"] != expected_model["program_sha256"]
        or observed_model["samples"] != expected_model["samples"]
        or observed_model["kernel_cycle_profile"] != expected_model["kernel_cycle_profile"]
        or not observed_model["exact_target_oracle"]
        or observed_model["dma_bytes"] != 0
        or observed_model["requires_dram"]
    ):
        raise ValueError("fresh profiled model replay differs from pinned evidence")

    scenarios = {}
    runner = out / "run.openocd.tcl"
    for scenario in (
        "pass",
        "wrong_misa",
        "wrong_status",
        "counter_zero",
        "profile_zero",
        "profile_missing_completion",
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
            f"DRY_RUN_PASS case=compiler_gate32_k720_profiled_bulk scenario={scenario}" not in log
            or f"RUN_RESULT={result}" not in log
        ):
            raise ValueError(f"profiled dry-run {scenario} missed expected cleanup/result")
        (out / f"dry-run-{scenario}.log").write_text(log)
        scenarios[scenario] = {"result": result, "log_sha256": sha(log.encode())}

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
        raise ValueError("real OpenOCD did not reject tampered profiled image before JTAG init")
    (out / "real-openocd-tampered-preflight.log").write_text(tamper_log)
    verification = {
        "schema": "merlin.compiler_gate32_k720_profiled_bulk_board_dryrun.v1",
        "board_executed": False,
        "program_sha256": prepared["program_sha256"],
        "runner_sha256": prepared["runner_sha256"],
        "asset_sha256": prepared["asset_sha256"],
        "model_replay_sha256": sha(model_out.read_bytes()),
        "model_in_program_cycle_delta": observed_model["samples"][0]["kernel_cycle_delta32_dbg1"],
        "scenarios": scenarios,
        "real_openocd_tampered_preflight_log_sha256": sha(tamper_log.encode()),
    }
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps({"program_sha256": prepared["program_sha256"], "scenarios": list(scenarios)}))


if __name__ == "__main__":
    main()
