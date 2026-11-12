#!/usr/bin/env python3
"""Reproduce three gate runners and exercise their in-memory Tcl cleanup paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from prepare_gate32_reversible_runner import CASES, HERE, TASK_TMP, build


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
    args.out_dir = args.out_dir.resolve()
    if not args.out_dir.is_relative_to(TASK_TMP.resolve()) or args.out_dir.exists():
        parser.error("output must be a fresh directory in this managed task's .tmp")
    args.out_dir.mkdir(parents=True)
    verification = {"schema": "merlin.gate32_reversible_board_dryrun.v1", "board_executed": False, "cases": {}}
    for case in CASES:
        prepared = args.out_dir / case
        build(
            SimpleNamespace(
                case=case,
                fixture=args.fixture,
                fixture_receipt=args.fixture_receipt,
                atlas_source=args.atlas_source,
                atlas_bin=args.atlas_bin,
                out=prepared,
            )
        )
        committed = HERE / "board_runners" / case
        hashes = {}
        for filename in ("preparation.json", "program.bin", "run.openocd.tcl"):
            generated = (prepared / filename).read_bytes()
            if generated != (committed / filename).read_bytes():
                raise ValueError(f"committed {case}/{filename} differs from regenerated artifact")
            hashes[filename] = sha(generated)
        receipt = json.loads((committed / "preparation.json").read_text())
        if not receipt["board_ready"] or receipt["board_executed"] or receipt["requires_dram"]:
            raise ValueError(f"{case} is not an offline no-DMA candidate")
        scenarios = {}
        for scenario in (
            "pass",
            "corrupt",
            "timeout",
            "stop_failure",
            "vm_restore_failure",
            "im_restore_failure",
        ):
            run = subprocess.run(
                ["tclsh", str(HERE / "dry_run_gate32_runner.tcl"), scenario, str(committed / "run.openocd.tcl")],
                check=True,
                capture_output=True,
                text=True,
            )
            log = run.stdout
            expected_result = "RUN_RESULT=PASS" if scenario == "pass" else "RUN_RESULT=FAIL"
            safe_cleanup = scenario in ("pass", "corrupt", "timeout")
            if f"DRY_RUN_PASS case={case} scenario={scenario}" not in log or expected_result not in log:
                raise ValueError(f"{case}/{scenario} did not meet cleanup contract")
            if safe_cleanup and (
                f"VMEM_RESTORED={receipt['vmem_save_words']} WORDS" not in log
                or f"IMEM_RESTORED={receipt['imem_save_words']} WORDS" not in log
                or "HOST_RESUME_RC=0" not in log
            ):
                raise ValueError(f"{case}/{scenario} did not restore and resume")
            if not safe_cleanup and ("HOST_HELD_HALTED_FOR_RECOVERY=1" not in log or "HOST_RESUME_RC=0" in log):
                raise ValueError(f"{case}/{scenario} resumed host after unsafe cleanup")
            (prepared / f"dry-run-{scenario}.log").write_text(log)
            scenarios[scenario] = {"expected_runner_result": expected_result, "log_sha256": sha(log.encode())}
        verification["cases"][case] = {"artifact_sha256": hashes, "scenarios": scenarios}
    (args.out_dir / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps({case: list(row["scenarios"]) for case, row in verification["cases"].items()}))


if __name__ == "__main__":
    main()
