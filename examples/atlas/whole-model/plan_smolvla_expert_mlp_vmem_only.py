#!/usr/bin/env python3
"""Bound a padded, VMEM-only SmolVLA expert MLP phase schedule.

This proves byte capacity only. It does not lower SiLU, transport weights, or
execute the complete layer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

VMEM_BYTES = 1 << 20
START = 0x1000
ALIGN = 1024
M_PADDED = 64
GATE_K_PADDED = 736
HIDDEN = 2048
DOWN_N_PADDED = 736
GATE_SCRATCH = 16 << 10
CONSTANTS = 4 << 10
KEY_PREFIX = "model.vlm_with_expert.lm_expert.layers.0.mlp."


def align(value: int) -> int:
    return (value + ALIGN - 1) // ALIGN * ALIGN


def align32(value: int) -> int:
    return (value + 31) // 32 * 32


def safetensors_shapes(path: Path) -> tuple[dict[str, list[int]], str]:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        length_bytes = source.read(8)
        if len(length_bytes) != 8:
            raise ValueError("truncated safetensors header length")
        header_bytes = source.read(struct.unpack("<Q", length_bytes)[0])
        header = json.loads(header_bytes)
        digest.update(length_bytes)
        digest.update(header_bytes)
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    shapes = {
        key: value["shape"] for key, value in header.items() if key.startswith(KEY_PREFIX) and key.endswith(".weight")
    }
    biases = [key for key in header if key.startswith(KEY_PREFIX) and key.endswith(".bias")]
    expected = {
        KEY_PREFIX + "gate_proj.weight": [2048, 720],
        KEY_PREFIX + "up_proj.weight": [2048, 720],
        KEY_PREFIX + "down_proj.weight": [720, 2048],
    }
    if shapes != expected or biases:
        raise ValueError(f"expert MLP pretrained shapes or bias policy differ: {shapes}, {biases}")
    return shapes, digest.hexdigest()


def layout(regions: list[tuple[str, int]]) -> dict:
    cursor = START
    placed = []
    for name, size in regions:
        cursor = align(cursor)
        allocated = align(size)
        placed.append(
            {
                "name": name,
                "start": cursor,
                "logical_bytes": size,
                "allocated_bytes": allocated,
                "end_exclusive": cursor + allocated,
            }
        )
        cursor += allocated
    if cursor + 4 > VMEM_BYTES:
        raise ValueError(f"phase needs {cursor + 4:,} bytes, over 1 MiB")
    return {
        "regions": placed,
        "guard_before": START - 4,
        "guard_after": cursor,
        "peak_end_exclusive_with_guard": cursor + 4,
        "headroom_bytes": VMEM_BYTES - cursor - 4,
    }


def phases(total: int, bank: int) -> list[dict]:
    return [
        {
            "first_column": first,
            "valid_columns": min(bank, total - first),
            "padded_columns": align32(min(bank, total - first)),
        }
        for first in range(0, total, bank)
    ]


def plan(checkpoint: Path, gate_bank: int, down_bank: int) -> dict:
    if gate_bank <= 0 or gate_bank % 32 or down_bank <= 0 or down_bank % 32:
        raise ValueError("bank columns must be positive multiples of 32")
    if gate_bank > HIDDEN or down_bank > 720:
        raise ValueError("bank exceeds source width")
    shapes, checkpoint_sha = safetensors_shapes(checkpoint)
    gate_layout = layout(
        [
            ("padded_m64_k736_bf16_input", M_PADDED * GATE_K_PADDED * 2),
            ("padded_m64_n2048_bf16_fused_intermediate", M_PADDED * HIDDEN * 2),
            ("padded_m64_gate_phase_bf16", M_PADDED * gate_bank * 2),
            ("one_gate_or_up_fp8_weight_bank", gate_bank * GATE_K_PADDED),
            ("reserved_vpu_constants", CONSTANTS),
            ("device_scratch", GATE_SCRATCH),
        ]
    )
    down_layout = layout(
        [
            ("padded_m64_k2048_bf16_fused_intermediate", M_PADDED * HIDDEN * 2),
            ("padded_m64_n736_bf16_down_output", M_PADDED * DOWN_N_PADDED * 2),
            ("one_down_fp8_weight_bank", down_bank * HIDDEN),
            ("reserved_vpu_constants", CONSTANTS),
            ("device_scratch", GATE_SCRATCH),
        ]
    )
    gate_phases = phases(HIDDEN, gate_bank)
    down_phases = phases(720, down_bank)
    return {
        "schema": "merlin.smolvla_expert_mlp_vmem_capacity.v1",
        "status": "capacity_only_no_executable",
        "board_ready": False,
        "requires_dram": False,
        "dma_bytes": 0,
        "checkpoint_safetensors_sha256": checkpoint_sha,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "pretrained_shapes": shapes,
        "source_m": 50,
        "padded_m": M_PADDED,
        "gate_and_up_bank_columns": gate_bank,
        "gate_and_up_phases": gate_phases,
        "gate_and_up_layout": gate_layout,
        "down_bank_columns": down_bank,
        "down_phases": down_phases,
        "down_layout": down_layout,
        "weight_load_sequence": [f"{kind}:{p['first_column']}" for p in gate_phases for kind in ("gate", "up")]
        + [f"down:{p['first_column']}" for p in down_phases],
        "runtime_numeric_host_roundtrip_bytes": 0,
        "unproven": [
            "source-derived M64 tail-safe executable schedule",
            "on-device SiLU and gate-times-up numerical policy",
            "immutable FP8 bank transport via UART/JTAG",
            "padding handoff from previous and to next device layers",
            "end-to-end target arithmetic and latency",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gate-bank", type=int, default=704)
    parser.add_argument("--down-bank", type=int, default=256)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output must be fresh")
    result = plan(args.checkpoint, args.gate_bank, args.down_bank)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "gate_headroom": result["gate_and_up_layout"]["headroom_bytes"],
                "down_headroom": result["down_layout"]["headroom_bytes"],
                "weight_loads": len(result["weight_load_sequence"]),
            }
        )
    )


if __name__ == "__main__":
    main()
