#!/usr/bin/env python3
"""Generate a source-bound, full-resident M50 expert MLP phase schedule.

Each phase computes one gate/up channel tile or one complete-K down output tile.
Only weights and programs change between phases. The input and all numerical
intermediates are placed in disjoint external VMEM slots.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from generate_expert_connected_k32 import A_BASE, G_BASE, S_OUT_BASE, U_BASE, sha
from generate_expert_mlp_phases import producer, reducer

OUTPUT_BYTE = 0xC0000
OUTPUT_WORD = OUTPUT_BYTE // 4
INPUT_M1_BYTE = OUTPUT_BYTE + 2 * 23 * 2048
INPUT_M1_WORD = INPUT_M1_BYTE // 4
EXTERNAL_END = 0xF9000


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--m-blocks", type=int, choices=(1, 2), default=1)
    p.add_argument("--n-tiles", type=int, choices=range(1, 24), default=2)
    p.add_argument("--gate-up-fixture-sha", required=True)
    p.add_argument("--down-fixture-sha", required=True)
    p.add_argument("--activation-fixture-sha", required=True)
    a = p.parse_args()
    if a.out_dir.exists():
        p.error("output directory must be fresh")
    if not (
        INPUT_M1_BYTE + 23 * 2048 <= EXTERNAL_END
        and OUTPUT_BYTE + 2 * 23 * 2048 <= INPUT_M1_BYTE
        and (S_OUT_BASE + 64 * 512) * 4 <= OUTPUT_BYTE
        and A_BASE * 4 + 64 * 1024 <= S_OUT_BASE * 4
        and (U_BASE + 23 * 256) * 4 <= S_OUT_BASE * 4
    ):
        raise ValueError("full resident VMEM admission failed")
    a.out_dir.mkdir(parents=True)
    sources = {}

    def write_phase(name: str, value: str) -> None:
        path = a.out_dir / name
        path.write_text(value)
        digest = sha(value.encode())
        sources[name] = digest
        path.with_suffix(".source-receipt.json").write_text(
            json.dumps(
                {
                    "schema": "merlin.expert_full_layer_phase_source.v1",
                    "virtual_sha256": digest,
                    "source_activation_fixture_sha256": a.activation_fixture_sha,
                    "gate_up_fixture_sha256": a.gate_up_fixture_sha,
                    "down_fixture_sha256": a.down_fixture_sha,
                },
                indent=2,
            )
            + "\n"
        )

    for m in range(a.m_blocks):
        for k in range(64):
            name = f"producer_m{m}_k{k:02d}.mlir"
            value = producer(
                k,
                a.gate_up_fixture_sha,
                activation_word=A_BASE if m == 0 else INPUT_M1_WORD,
                full_resident=m == 1,
                m_block=m,
            )
            write_phase(name, value)
        for n in range(a.n_tiles):
            name = f"down_m{m}_n{n:02d}_k2048.mlir"
            value = reducer(
                64,
                a.down_fixture_sha,
                output_word=OUTPUT_WORD + (m * 23 + n) * 512,
                full_resident=True,
                m_block=m,
                n_tile=n,
            )
            write_phase(name, value)
    abi = {
        "schema": "merlin.expert_full_layer_phases.v1",
        "m_blocks": a.m_blocks,
        "n_tiles": a.n_tiles,
        "source_activation_fixture_sha256": a.activation_fixture_sha,
        "gate_up_fixture_sha256": a.gate_up_fixture_sha,
        "down_fixture_sha256": a.down_fixture_sha,
        "sources_sha256": sources,
        "vmem_bytes": 1048576,
        "imem_limit_bytes": 65536,
        "m0_input_byte": A_BASE * 4,
        "m1_input_byte": INPUT_M1_BYTE,
        "input_bytes_per_m_block": 23 * 2048,
        "gate_weight_byte": G_BASE * 4,
        "up_weight_byte": U_BASE * 4,
        "product_base_byte": S_OUT_BASE * 4,
        "product_end_exclusive": (S_OUT_BASE + 64 * 512) * 4,
        "output_base_byte": OUTPUT_BYTE,
        "output_full_end_exclusive": OUTPUT_BYTE + 2 * 23 * 2048,
        "external_end_exclusive": EXTERNAL_END,
        "zero_dma": True,
        "requires_dram": False,
        "phase_order": "for each M block: 64 producer K channel tiles, then selected complete-K2048 down N tiles",
        "upload_policy": "initial BF16 source input staging; thereafter only immutable FP8 weight and program uploads after halt/drain; numerical values stay in VMEM",
    }
    (a.out_dir / "abi.json").write_text(json.dumps(abi, indent=2) + "\n")
    print(
        json.dumps(
            {
                "sources": len(sources),
                "output_full_end_exclusive": abi["output_full_end_exclusive"],
                "m1_input_end_exclusive": INPUT_M1_BYTE + 23 * 2048,
            }
        )
    )


if __name__ == "__main__":
    main()
