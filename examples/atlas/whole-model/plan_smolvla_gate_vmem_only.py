#!/usr/bin/env python3
"""Size a no-DRAM, immutable-weight-banked SmolVLA gate projection.

This is a capacity plan, not an executable or a host/Atlas transport claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

VMEM_BYTES = 1024 * 1024
VMEM_START = 0x1000
ALIGN = 1024
TILE = 32
SCRATCH_BYTES = 32 * 1024


def align_up(value: int) -> int:
    return (value + ALIGN - 1) // ALIGN * ALIGN


def place(cursor: int, name: str, size: int) -> tuple[dict, int]:
    start = align_up(cursor)
    allocated = align_up(size)
    return {
        "name": name,
        "address": start,
        "logical_bytes": size,
        "allocated_bytes": allocated,
        "end_exclusive": start + allocated,
    }, start + allocated


def plan(first_cases: Path, bank_n: int) -> dict:
    source_bytes = first_cases.read_bytes()
    inventory = json.loads(source_bytes)
    if inventory.get("schema") != "smolvla.atlas_first_cases.v1":
        raise ValueError("source case schema differs")
    cases = [row for row in inventory["first_cases"] if row["id"] == "expert_gate_projection"]
    if len(cases) != 1:
        raise ValueError("expected exactly one expert gate source case")
    case = cases[0]
    m, n, k = case["source"]["mnk"]
    if (
        (m, n, k) != (50, 2048, 720)
        or case["source"]["module"] != "vlm_with_expert.lm_expert.layers.0.mlp.gate_proj"
        or bank_n <= 0
        or bank_n % TILE
        or bank_n > n
    ):
        raise ValueError("source geometry or N bank alignment differs")
    padded_k = (k + TILE - 1) // TILE * TILE  # K32 panel geometry
    phases = []
    for first_n in range(0, n, bank_n):
        columns = min(bank_n, n - first_n)
        phases.append(
            {
                "first_output_column": first_n,
                "columns": columns,
                "fp8_weight_bytes": columns * padded_k,
                "immutable_weight_only": True,
            }
        )
    largest_weight = max(row["fp8_weight_bytes"] for row in phases)
    regions = []
    cursor = VMEM_START
    for name, size in (
        ("bf16_activation_padded_k", m * padded_k * 2),
        ("bf16_output_all_columns", m * n * 2),
        ("fp8_weight_one_n_bank", largest_weight),
        ("reserved_constants", n * 4),
        ("device_scratch", SCRATCH_BYTES),
    ):
        row, cursor = place(cursor, name, size)
        regions.append(row)
    if cursor + 4 > VMEM_BYTES:
        raise ValueError(f"weight bank {bank_n} needs {cursor + 4:,} VMEM bytes, above 1 MiB")
    if any(left["end_exclusive"] > right["address"] for left, right in zip(regions, regions[1:])):
        raise ValueError("VMEM regions overlap")
    return {
        "schema": "merlin.smolvla_gate_vmem_banking_plan.v1",
        "status": "capacity_only_no_executable",
        "board_ready": False,
        "requires_dram": False,
        "dma_bytes": 0,
        "source_first_cases_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "checkpoint_revision": inventory["checkpoint_revision"],
        "source_module": case["source"]["module"],
        "source_mnk": [m, n, k],
        "padded_k": padded_k,
        "k_panels": padded_k // TILE,
        "n_bank_columns": bank_n,
        "phases": phases,
        "vmem_limit_bytes": VMEM_BYTES,
        "vmem_regions": regions,
        "guard_before_address": VMEM_START - 4,
        "guard_after_address": cursor,
        "vmem_peak_end_exclusive_with_guard": cursor + 4,
        "vmem_headroom_bytes": VMEM_BYTES - (cursor + 4),
        "host_numeric_intermediate_bytes": 0,
        "transport_gap": "immutable FP8 weight bank load via UART/JTAG between phases not implemented",
        "compute_gap": "source-derived full-K720 accumulation, bias, and all-M/N tiling not executed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-cases", type=Path, required=True)
    parser.add_argument("--bank-n", type=int, default=896)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output must be fresh")
    result = plan(args.first_cases, args.bank_n)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("status", "n_bank_columns", "vmem_peak_end_exclusive_with_guard", "vmem_headroom_bytes")
            }
        )
    )


if __name__ == "__main__":
    main()
