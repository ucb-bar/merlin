"""Seal a real patch-panel fixture and report prerequisites for same-byte RTL comparison."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--rtl-root", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--dependency-classpath-file", type=Path)
    parser.add_argument("--scalatest-classpath-file", type=Path)
    parser.add_argument("--scala-compiler", type=Path)
    parser.add_argument("--chisel-plugin", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output path required")

    receipt = json.loads(args.receipt.read_text())
    verification = json.loads(args.verification.read_text())
    spec = importlib.util.spec_from_file_location("atlas_rtl_fixture_runner", args.runner)
    if spec is None or spec.loader is None:
        raise ValueError("RTL fixture runner cannot be imported")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    name, input_count, _, expected_cells, fixture_hash = runner.fixture_identity(args.fixture)

    output_hash = sha(args.fixture / "expected.bin")
    program_hash = sha(args.fixture / "program.bin")
    if (
        receipt["scope"] != "one_real_camera_first_matrix_panel"
        or receipt["rtl_fixture"]["program_sha256"] != program_hash
        or receipt["rtl_fixture"]["output_sha256"] != output_hash
        or receipt["rtl_fixture"]["input_count"] != input_count
        or program_hash != receipt["program_sha256"]
        or program_hash != verification["program_sha256"]
        or output_hash != verification["output_sha256"]
        or verification["receipt_sha256"] != sha(args.receipt)
        or verification["device_cycles"] != [row["device_cycles"] for row in receipt["samples"]]
        or expected_cells != 24576
        or input_count != 95
    ):
        raise ValueError("real patch RTL fixture differs from the verified model execution")

    revision = subprocess.run(
        ["git", "-C", str(args.rtl_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    submodules = subprocess.run(
        ["git", "-C", str(args.rtl_root), "submodule", "status"], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    missing = []
    if shutil.which("verilator") is None:
        missing.append("verilator executable")
    for label, path in (
        ("Scala dependency classpath", args.dependency_classpath_file),
        ("ScalaTest classpath", args.scalatest_classpath_file),
        ("Scala compiler", args.scala_compiler),
        ("Chisel compiler plugin", args.chisel_plugin),
    ):
        if path is None or not path.is_file():
            missing.append(label)
    uninitialized = [line.split()[1] for line in submodules if line.startswith("-")]
    if uninitialized:
        missing.append("initialized RTL submodules")
    report = {
        "schema": "merlin.atlas_real_patch_rtl_fixture_audit.v1",
        "scope": "one real camera first matrix panel; same program and bytes prepared for standalone RTL",
        "fixture_name": name,
        "fixture_schema": "atlas.rtl_tile_fixture.v3",
        "fixture_tree_sha256": fixture_hash,
        "fixture_manifest_sha256": sha(args.fixture / "manifest.properties"),
        "fixture_input_chunks": input_count,
        "expected_bf16_cells": expected_cells,
        "expected_output_sha256": output_hash,
        "program_sha256": program_hash,
        "model_receipt_sha256": sha(args.receipt),
        "model_verification_sha256": sha(args.verification),
        "model_revision": receipt["model_revision"],
        "model_cycles": verification["device_cycles"],
        "memory_curve_sha256": receipt["memory_contract"]["curve_sha256"],
        "model_numeric_mode": receipt["memory_contract"]["numerics"],
        "rtl_root_revision": revision,
        "rtl_runner_sha256": sha(args.runner),
        "rtl_cycles": None,
        "rtl_output_sha256": None,
        "rtl_status": "not_run_missing_dependencies" if missing else "not_run_ready",
        "missing_dependencies": missing,
        "uninitialized_submodules": uninitialized,
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"rtl_status": report["rtl_status"], "missing_dependencies": missing}, indent=2))


if __name__ == "__main__":
    main()
