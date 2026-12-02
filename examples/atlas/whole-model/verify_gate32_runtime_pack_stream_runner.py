#!/usr/bin/env python3
"""Regenerate the admitted runtime-pack runner and dry-run seven Tcl paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from prepare_gate32_runtime_pack_stream_runner import HERE, TASK, prepare

CASE = "mxu0_runtime_pack_32"
SOURCE = HERE / "gate32_runtime_pack_32_overlapped.mlir"
MODEL = HERE / "evidence/smolvla-gate32-runtime-pack-stream-model-v1.json"
COMMITTED = HERE / "board_runners" / CASE
SCENARIOS = (
    "pass",
    "corrupt",
    "timeout",
    "stop_failure",
    "vm_restore_failure",
    "im_restore_failure",
    "identity_mismatch",
)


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
    if args.out_dir.exists() or not args.out_dir.is_relative_to((TASK / ".tmp").resolve()):
        parser.error("output must be fresh and within the managed task .tmp")
    args.out_dir.mkdir(parents=True)
    generated = args.out_dir / CASE
    prep = prepare(
        SimpleNamespace(
            panels=32,
            fixture=args.fixture,
            fixture_receipt=args.fixture_receipt,
            source=SOURCE,
            model_receipt=MODEL,
            atlas_source=args.atlas_source,
            atlas_bin=args.atlas_bin,
            out=generated,
        )
    )
    if not prep["board_ready"] or prep["board_executed"] or prep["requires_dram"]:
        raise ValueError("runner admission contract differs")
    hashes = {}
    for filename in ("preparation.json", "program.bin", "run.openocd.tcl"):
        raw = (generated / filename).read_bytes()
        if raw != (COMMITTED / filename).read_bytes():
            raise ValueError(f"committed {filename} differs from regenerated artifact")
        hashes[filename] = sha(raw)
    scenarios = {}
    for scenario in SCENARIOS:
        run = subprocess.run(
            [
                "tclsh",
                str(HERE / "dry_run_gate32_runtime_pack_stream_runner.tcl"),
                scenario,
                str(COMMITTED / "run.openocd.tcl"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        log = run.stdout
        expected = "RUN_RESULT=PASS" if scenario == "pass" else "RUN_RESULT=FAIL"
        if f"DRY_RUN_PASS case={CASE} scenario={scenario}" not in log or expected not in log:
            raise ValueError(f"{scenario}: wrong dry-run result")
        if scenario in ("pass", "corrupt", "timeout"):
            if (
                f"VMEM_RESTORED={prep['vmem_save_words']} WORDS" not in log
                or f"IMEM_RESTORED={prep['imem_save_words']} WORDS" not in log
                or "HOST_RESUME_RC=0" not in log
            ):
                raise ValueError(f"{scenario}: safe path did not fully restore and resume")
        elif "HOST_HELD_HALTED_FOR_RECOVERY=1" not in log or "HOST_RESUME_RC=0" in log:
            raise ValueError(f"{scenario}: unsafe path resumed host")
        (args.out_dir / f"dry-run-{scenario}.log").write_text(log)
        scenarios[scenario] = {"result": expected, "log_sha256": sha(log.encode())}
    result = {
        "schema": "merlin.gate32_runtime_pack_stream_board_dryrun.v1",
        "board_executed": False,
        "candidate": CASE,
        "artifact_sha256": hashes,
        "scenarios": scenarios,
    }
    (args.out_dir / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"candidate": CASE, "scenarios": list(scenarios)}))


if __name__ == "__main__":
    main()
