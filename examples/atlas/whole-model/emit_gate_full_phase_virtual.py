#!/usr/bin/env python3
"""Emit one source-derived N64 subgroup in the full resident gate layout."""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
from pathlib import Path

import numpy as np
from atlas_bringup_gate import digest, mxu0_target_oracle
from emit_gate_m64n64_virtual import emit_virtual, source_request
from independent_mxu1_ipt_oracle import mxu1_accumulate, scale_to_bf16

from merlin.semantic_compiler.model import KernelRequest

PHASE_N_TILES = (28, 28, 8)
K_PANELS = 23
M_BLOCKS = 2
N_TILES_PER_GROUP = 2
INPUT_WORD = 0x1000 // 4
WEIGHT_WORD = 0x18000 // 4
OUTPUT_WORD = 0xB9000 // 4
SPILL_WORD = 0xF9000 // 4


def layout(phase: int, group: int) -> tuple[int, dict[str, int]]:
    if phase not in range(3) or group not in range(PHASE_N_TILES[phase] // N_TILES_PER_GROUP):
        raise ValueError("phase or N64 subgroup is outside the three-phase gate")
    global_n = sum(PHASE_N_TILES[:phase]) + group * N_TILES_PER_GROUP
    words: dict[str, int] = {}
    for m in range(M_BLOCKS):
        for panel in range(K_PANELS):
            words[f"activation_{m}_{panel}"] = INPUT_WORD + (m * K_PANELS + panel) * 512
    for n in range(N_TILES_PER_GROUP):
        for panel in range(K_PANELS):
            words[f"weight_{n}_{panel}"] = WEIGHT_WORD + ((group * N_TILES_PER_GROUP + n) * K_PANELS + panel) * 256
    for m in range(M_BLOCKS):
        for n in range(N_TILES_PER_GROUP):
            words[f"gate_output_{m}_{n}"] = OUTPUT_WORD + (m * 64 + global_n + n) * 512
    spans = sorted((word, word + (256 if name.startswith("weight_") else 512), name) for name, word in words.items())
    if spans[0][0] < INPUT_WORD or spans[-1][1] > SPILL_WORD:
        raise ValueError("subgroup slot reaches PACK prefix or private spill tail")
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:], strict=False)):
        raise ValueError("subgroup slots overlap")
    return global_n, words


def resident_virtual(request: KernelRequest, slot_words: dict[str, int], *, mixed_units: bool = False) -> str:
    virtual, old_words = emit_virtual(request, mixed_units=mixed_units)
    if set(old_words) != set(slot_words):
        raise ValueError("semantic graph and full-VMEM slots differ")
    marker = "attributes {atlas.resident_vmem}"
    if virtual.count(marker) != 1:
        raise ValueError("virtual source lost resident mode marker")
    virtual = virtual.replace(marker, "attributes {atlas.resident_vmem, atlas.resident_full_vmem}")

    def replace_slot(match: re.Match[str]) -> str:
        name, line = match.group(1), match.group(0)
        if name not in old_words:
            raise ValueError(f"unexpected virtual slot: {name}")
        old = f"slot_word = {old_words[name]} : i32"
        if line.count(old) != 1:
            raise ValueError(f"virtual slot address changed: {name}")
        return line.replace(old, f"slot_word = {slot_words[name]} : i32")

    virtual, count = re.subn(
        r'^    %(\w+)_slot = "atlas.virtual_slot"\(\).*$', replace_slot, virtual, flags=re.MULTILINE
    )
    if count != len(slot_words):
        raise ValueError("not every virtual slot was relocated")
    return virtual


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-npz", type=Path, required=True)
    parser.add_argument("--fixture-receipt", type=Path, required=True)
    parser.add_argument("--phase", type=int, required=True)
    parser.add_argument("--group", type=int, required=True)
    parser.add_argument("--mixed-units", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("output directory must be fresh")
    capture = json.loads(args.fixture_receipt.read_text())
    if (
        capture["schema"] != "smolvla.atlas_gate_full_layer.v1"
        or capture["tile_mnk"] != [50, 2048, 720]
        or capture["bias_present"]
        or digest(args.fixture_npz.read_bytes()) != capture["fixture_sha256"]
    ):
        raise ValueError("not the pinned full pretrained gate capture")
    with np.load(args.fixture_npz, allow_pickle=False) as fixture:
        arrays = {}
        for name, recorded in capture["arrays"].items():
            value = fixture[name]
            if list(value.shape) != recorded["shape"] or str(value.dtype) != recorded["dtype"]:
                raise ValueError(f"source array shape or dtype changed: {name}")
            if digest(value.tobytes()) != recorded["sha256"]:
                raise ValueError(f"source array bytes changed: {name}")
            arrays[name] = value.copy()
    if np.any(arrays["source_activation_bf16_words"][1, :, 18:]) or np.any(arrays["activation_fp8"][1, :, 18:]):
        raise ValueError("M50 padded activation rows changed")
    global_n, words = layout(args.phase, args.group)
    selected_w = arrays["weight_fp8"][global_n : global_n + N_TILES_PER_GROUP]
    if selected_w.shape != (2, K_PANELS, 32, 32) or np.array_equal(selected_w[0], selected_w[1]):
        raise ValueError("source-derived N32 weight tiles are missing or identical")
    base = source_request(args.fixture_npz, capture, mixed_units=args.mixed_units)
    request = KernelRequest.from_record(
        dataclasses.replace(
            base,
            source_identity=f"{base.source_identity}:phase{args.phase}:group{args.group}:N{global_n}",
        ).record()
    )
    virtual = resident_virtual(request, words, mixed_units=args.mixed_units)
    a_words = arrays["source_activation_bf16_words"]
    staged_a = a_words.reshape(2, 23, 32, 2, 16).transpose(0, 1, 3, 2, 4).astype("<u2")
    oracle_hashes = []
    for m in range(M_BLOCKS):
        for n in range(N_TILES_PER_GROUP):
            oracle = (
                scale_to_bf16(mxu1_accumulate(arrays["activation_fp8"][m], selected_w[n], K_PANELS))
                if args.mixed_units and n % 2
                else mxu0_target_oracle(arrays["activation_fp8"][m], selected_w[n])
            )
            if m == 1 and np.any(oracle[18:]):
                raise ValueError("M50 padded output rows are not zero")
            oracle_hashes.append(digest(oracle.reshape(32, 2, 16).transpose(1, 0, 2).astype("<u2").tobytes()))
    args.out_dir.mkdir(parents=True)
    (args.out_dir / "request.json").write_text(json.dumps(request.record(), indent=2) + "\n")
    (args.out_dir / "virtual.mlir").write_text(virtual)
    (args.out_dir / "receipt.json").write_text(
        json.dumps(
            {
                "schema": (
                    "merlin.smolvla_gate_full_phase_n64_mixed_virtual_source.v1"
                    if args.mixed_units
                    else "merlin.smolvla_gate_full_phase_n64_virtual_source.v1"
                ),
                **({"output_units": [0, 1, 0, 1]} if args.mixed_units else {}),
                "fixture_sha256": capture["fixture_sha256"],
                "request_digest": request.digest(),
                "virtual_sha256": digest(virtual.encode()),
                "phase": args.phase,
                "group": args.group,
                "global_n_tile_start": global_n,
                "logical_m": 50,
                "padded_m": 64,
                "n": 64,
                "k": 720,
                "slot_words": words,
                "activation_staging_sha256": digest(staged_a.tobytes()),
                "weight_staging_sha256": [digest(selected_w[n].tobytes()) for n in range(2)],
                "target_oracle_vmem_bytes_sha256": oracle_hashes,
                "phase_upload_weight_bytes": PHASE_N_TILES[args.phase] * 23 * 1024,
                "resident_full_vmem": True,
                "requires_dram": False,
                "compiler_validated": False,
                "board_runs": 0,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"phase": args.phase, "group": args.group, "request_digest": request.digest()}))


if __name__ == "__main__":
    main()
