#!/usr/bin/env python3
"""Recheck pinned Atlas candidates against the no-DRAM board admission cap.

This read-only audit compiles and decodes committed machine streams. It does
not run the board, QEMU, or npu_model; the receipts bind earlier two-run model
checks and this audit rejects changed sources or DMA instructions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
TASK_TMP = HERE.parents[3] / ".tmp"
MODEL_REVISION = "74982e7c68bd28ba6505b4df37290f198102ccce"
SELECTED_RTL_REVISION = "0079c0541111197741a231c002e3843fa6f545b2"
IMEM_LIMIT = 64 * 1024
VMEM_LIMIT = 1024 * 1024
CASES = (
    ("gate_mxu0", "gate32_runtime_pack_vmem.mlir", "smolvla-gate32-runtime-pack-vmem-model-v1.json", None),
    (
        "gate_mxu1",
        "gate32_runtime_pack_mxu1_vmem.mlir",
        "smolvla-gate32-runtime-pack-mxu1-vmem-model-v1.json",
        None,
    ),
    ("patch_k32", "patch32_runtime_pack_vmem.mlir", "smolvla-patch32-mxu0-vmem-model-v1.json", None),
    (
        "attention32_guarded",
        "attention32_scaled_guarded_vmem.mlir",
        "attention32-pretrained-guarded-vmem-model-v1.json",
        None,
    ),
    (
        "gate_mxu0_8",
        "gate32_reuse_8_interleaved.mlir",
        "smolvla-gate32-reuse-sweep-model-v1.json",
        "8-interleaved",
    ),
    (
        "gate_mxu1_8",
        "gate32_reuse_mxu1_8_interleaved.mlir",
        "smolvla-gate32-reuse-mxu1-sweep-model-v1.json",
        "8-interleaved",
    ),
    (
        "gate_mxu0_runtime_pack_32",
        "gate32_runtime_pack_32_overlapped.mlir",
        "smolvla-gate32-runtime-pack-stream-model-v1.json",
        "32",
    ),
    (
        "gate_mixed_pair",
        "gate32_mixed_mxu0_mxu1_vmem.mlir",
        "smolvla-gate32-mixed-mxu0-mxu1-model-v1.json",
        None,
    ),
    (
        "gate_two_panel_interleaved",
        "gate32_two_panel_interleaved.mlir",
        "smolvla-gate32-two-panel-overlap-model-v1.json",
        "interleaved",
    ),
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_case(
    name: str, source_name: str, receipt_name: str, case_name: str | None, atlas_bin: Path, rtl: str
) -> dict:
    source = HERE / source_name
    receipt = json.loads((EVIDENCE / receipt_name).read_text())
    entry = receipt["cases"][case_name] if case_name else receipt
    model_revision = receipt.get("model_revision", receipt.get("model_source", {}).get("revision"))
    if model_revision != MODEL_REVISION or receipt.get("requires_dram") is not False:
        raise ValueError(f"{name}: wrong model revision or DRAM contract")
    if sha(source.read_bytes()) != entry["source_sha256"]:
        raise ValueError(f"{name}: source changed after model qualification")
    subprocess.run(
        [str(atlas_bin / "atlas-opt"), "--verify-atlas-machine-stream", str(source), "-o", os.devnull],
        check=True,
    )
    emitted = subprocess.check_output([str(atlas_bin / "atlas-emit"), str(source)], text=True).splitlines()
    image = b"".join(struct.pack("<I", int(word, 16)) for word in emitted)
    program = json.loads(
        subprocess.check_output([str(atlas_bin / "atlas-emit"), "--program-json", str(source)], text=True)
    )
    operations = [row["operation"] for row in program["instructions"]]
    if (
        sha(image) != entry["program_sha256"]
        or len(image) != entry["program_bytes"]
        or len(image) > IMEM_LIMIT
        or program["selected_rtl_revision"] != rtl
        or any(operation.startswith("atlas.dma") for operation in operations)
        or operations[-1] != "atlas.trap"
    ):
        raise ValueError(f"{name}: changed image, DMA, or target")
    window = entry.get("vmem_window_bytes", receipt.get("vmem_window_bytes", receipt.get("vmem_touched_bytes")))
    guards = receipt.get("vmem_guard_bytes")
    if not isinstance(window, int) or guards != 8 or 0x1000 + window + 4 > VMEM_LIMIT:
        raise ValueError(f"{name}: VMEM cap or guard contract differs")
    if name == "attention32_guarded" and receipt.get("vmem_snapshot_base") != 0x0FFC:
        raise ValueError("attention32_guarded: expected board-safe VMEM base and guards")
    samples = entry["samples"]
    if len(samples) != 2 or samples[0] != samples[1]:
        raise ValueError(f"{name}: two identical model runs required")
    sample = samples[0]
    busy = sample["unit_busy_cycles"]
    cycles = sample["device_cycles"]
    if (
        sample.get("dma_bytes", 0) != 0
        or busy["DmaExecutionUnit"] != 0
        or cycles <= 0
        or sample["cycle_csr_delta"] <= 0
        or sample["instruction_csr_delta"] <= 0
    ):
        raise ValueError(f"{name}: DMA, cycle, or instruction evidence differs")
    return {
        "name": name,
        "source_sha256": entry["source_sha256"],
        "program_sha256": entry["program_sha256"],
        "program_bytes": len(image),
        "vmem_bytes_with_guards": window + guards,
        "model_cycles": cycles,
        "model_cycle_csr_delta": sample["cycle_csr_delta"],
        "model_instret_csr_delta": sample["instruction_csr_delta"],
        "mxu0_busy_fraction": busy["MatrixExecutionUnitSystolic"] / cycles,
        "mxu1_busy_fraction": busy["MatrixExecutionUnitInner"] / cycles,
        "vpu_busy_fraction": busy["VectorExecutionUnit"] / cycles,
        "dma_busy_cycles": busy["DmaExecutionUnit"],
        "model_receipt": receipt_name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-source", type=Path, required=True)
    parser.add_argument("--atlas-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or not args.out.resolve().is_relative_to(TASK_TMP.resolve()):
        parser.error("output must be fresh and task-local")
    inventory = json.loads((args.atlas_source / "docs/selected-variant-inventory.json").read_text())
    rtl = inventory["selected_sources"]["rtl_revision"]
    if rtl != SELECTED_RTL_REVISION:
        raise ValueError("selected RTL revision differs from qualified target")
    rows = [check_case(*spec, args.atlas_bin, rtl) for spec in CASES]
    report = {
        "schema": "merlin.smolvla_no_dram_candidate_audit.v2",
        "status": "all_committed_candidates_admitted",
        "audit_hardware_access": False,
        "model_revision": MODEL_REVISION,
        "selected_rtl_revision": rtl,
        "imem_limit_bytes": IMEM_LIMIT,
        "vmem_limit_bytes": VMEM_LIMIT,
        "cases": rows,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "cases": len(rows)}))


if __name__ == "__main__":
    main()
