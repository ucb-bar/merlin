#!/usr/bin/env python3
"""Generate the complete M50xN720 TorchAO-chain expert MLP as no-DRAM phases.

The schedule extends the qualified first output tile to the whole source
layer: both M32 row blocks, all 64 gate/up/SiLU x up producers per block, and
all 23 complete-K2048 down output tiles per block. Every numerical
intermediate stays in VMEM. Between halted phases the host writes only
immutable FP8 weight panels and the next program.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from generate_expert_connected_k32 import A_BASE, G_BASE, G_OUT_BASE, S_OUT_BASE, U_BASE, U_OUT_BASE, sha
from generate_expert_mlp_phases import producer, reducer
from generate_quantized_chain_mlp_phases import ACTIVATION_FP8_CACHE_BYTE, SCALE_BITS, prepack_virtual

QUANTIZATION_ID = "d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6"
SCHEMA = "merlin.atlas_layer_phase_sequence.v1"
VMEM_BYTES = 1048576
VMEM_SAFE_END = 0xF9000
M_BLOCKS = 2
HIDDEN_TILES = 64
DOWN_TILES = 23
PANELS = 23
# Byte layout. Block 0 keeps the qualified tile's activation/cache addresses.
ACTIVATION_BYTE = (A_BASE * 4, 0x10000)
CACHE_BYTE = (ACTIVATION_FP8_CACHE_BYTE, ACTIVATION_FP8_CACHE_BYTE + PANELS * 1024)
OUTPUT_BYTE = (0xCC000, 0xCC000 + DOWN_TILES * 2048)


def phase_names() -> list[str]:
    names = [f"prepack_m{m}_activation" for m in range(M_BLOCKS)]
    for m in range(M_BLOCKS):
        names += [f"producer_m{m}_k{k:02d}" for k in range(HIDDEN_TILES)]
        names += [f"down_m{m}_n{n:02d}_k2048" for n in range(DOWN_TILES)]
    return names


def layout() -> dict:
    regions = {
        "activation_bf16_m0": (ACTIVATION_BYTE[0], PANELS * 2048),
        "activation_bf16_m1": (ACTIVATION_BYTE[1], PANELS * 2048),
        "gate_weight": (G_BASE * 4, PANELS * 1024),
        "up_weight": (U_BASE * 4, PANELS * 1024),
        "gate_output": (G_OUT_BASE * 4, 2048),
        "up_output": (U_OUT_BASE * 4, 2048),
        "product": (S_OUT_BASE * 4, HIDDEN_TILES * 2048),
        "activation_fp8_m0": (CACHE_BYTE[0], PANELS * 1024),
        "activation_fp8_m1": (CACHE_BYTE[1], PANELS * 1024),
        "output_m0": (OUTPUT_BYTE[0], DOWN_TILES * 2048),
        "output_m1": (OUTPUT_BYTE[1], DOWN_TILES * 2048),
    }
    # The down weight bank reuses the consumed BF16/gate/up input region.
    spans = sorted((start, start + size, name) for name, (start, size) in regions.items())
    for (_, end, left), (start, _, right) in zip(spans, spans[1:], strict=False):
        if end > start:
            raise ValueError(f"VMEM regions overlap: {left} and {right}")
    if spans[-1][1] > VMEM_SAFE_END or A_BASE * 4 + HIDDEN_TILES * 1024 > S_OUT_BASE * 4:
        raise ValueError("MLP layer VMEM admission failed")
    return {name: {"byte": start, "bytes": size} for name, (start, size) in regions.items()} | {
        "down_weight": {"byte": A_BASE * 4, "bytes": HIDDEN_TILES * 1024}
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("phase output directory must be fresh")
    receipt_raw = args.receipt.read_bytes()
    receipt = json.loads(receipt_raw)
    if (
        receipt.get("schema") != "smolvla.atlas_quantized_chain_expert_mlp_fixture.v1"
        or receipt.get("quantization_id") != QUANTIZATION_ID
        or any(pair != [121, 115] for pair in receipt["scale_codes"].values())
        or sha(args.fixture.read_bytes()) != receipt["fixture_sha256"]
    ):
        raise ValueError("not the pinned true-chain expert MLP fixture")
    with np.load(args.fixture, allow_pickle=False) as arrays:
        for name in ("activation_bf16_words", "gate_weight_fp8", "up_weight_fp8", "down_weight_fp8"):
            if sha(arrays[name].tobytes()) != receipt["arrays"][name]["sha256"]:
                raise ValueError(f"source fixture array changed: {name}")
        if arrays["activation_bf16_words"].shape != (50, 720) or arrays["down_weight_fp8"].shape != (720, 2048):
            raise ValueError("expert MLP source shape differs")
    regions = layout()
    args.out_dir.mkdir(parents=True)
    fixture_sha = receipt["fixture_sha256"]
    common = {
        "source_fixture_sha256": fixture_sha,
        "source_receipt_sha256": sha(receipt_raw),
        "quantization_id": QUANTIZATION_ID,
        "requires_dram": False,
        "dma_instruction_count": 0,
    }
    sources, source_receipts = {}, {}

    def emit(name: str, content: str, record: dict) -> None:
        path = args.out_dir / f"{name}.mlir"
        path.write_text(content)
        sources[path.name] = sha(content.encode())
        record = {
            "schema": "merlin.smolvla_quantized_chain_mlp_phase_source.v1",
            "phase": name,
            **record,
            "virtual_sha256": sources[path.name],
            **common,
        }
        record_path = args.out_dir / f"{name}.source-receipt.json"
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        source_receipts[name] = sha(record_path.read_bytes())

    for m in range(M_BLOCKS):
        emit(
            f"prepack_m{m}_activation",
            prepack_virtual(fixture_sha, m_block=m, input_word=ACTIVATION_BYTE[m] // 4, cache_word=CACHE_BYTE[m] // 4),
            {"kind": "device_resident_bf16_to_fp8_activation_prepack", "m_block": m, "activation_e8m0_code": 121},
        )
    for m in range(M_BLOCKS):
        for k in range(HIDDEN_TILES):
            emit(
                f"producer_m{m}_k{k:02d}",
                producer(
                    k,
                    fixture_sha,
                    activation_code=121,
                    output_scale_bits=SCALE_BITS,
                    full_resident=True,
                    m_block=m,
                    activation_fp8_word=CACHE_BYTE[m] // 4,
                    interleave_gate_up=True,
                    prefetch_up_weight=True,
                ),
                {
                    "kind": "gate_up_silu_product",
                    "m_block": m,
                    "hidden_tile": k,
                    "resident_activation_prepack": True,
                    "interleave_gate_up": True,
                    "prefetch_up_weight": True,
                    "activation_e8m0_code": 121,
                    "weight_e8m0_code": 115,
                    "output_scale_bits": SCALE_BITS,
                },
            )
        for n in range(DOWN_TILES):
            emit(
                f"down_m{m}_n{n:02d}_k2048",
                reducer(
                    HIDDEN_TILES,
                    fixture_sha,
                    output_word=(OUTPUT_BYTE[m] + n * 2048) // 4,
                    full_resident=True,
                    m_block=m,
                    n_tile=n,
                    activation_code=121,
                    output_scale_bits=SCALE_BITS,
                ),
                {
                    "kind": "full_k2048_down_output_tile",
                    "m_block": m,
                    "output_tile": n,
                    "activation_e8m0_code": 121,
                    "weight_e8m0_code": 115,
                    "output_scale_bits": SCALE_BITS,
                },
            )
    names = phase_names()
    if sorted(names) != sorted(source_receipts):
        raise AssertionError("phase emission order differs")
    abi = {
        "schema": SCHEMA,
        "layer_type": "smolvla_action_expert_mlp",
        "source_module": "vlm_with_expert.lm_expert.layers.0.mlp",
        "source_invocation": "first_flow_step",
        "quantization_id": QUANTIZATION_ID,
        "source_fixture_sha256": fixture_sha,
        "source_receipt_sha256": sha(receipt_raw),
        "phase_names": names,
        "sources_sha256": sources,
        "source_receipt_sha256_by_phase": source_receipts,
        "source_shape_mnk": {"gate": [50, 2048, 720], "up": [50, 2048, 720], "down": [50, 720, 2048]},
        "m_blocks": M_BLOCKS,
        "hidden_tiles": HIDDEN_TILES,
        "down_tiles": DOWN_TILES,
        "vmem_regions": regions,
        "vmem_capacity_bytes": VMEM_BYTES,
        "practical_imem_limit_bytes": 65536,
        "phase_order": "two on-device FP8 activation prepacks, then per M32 block 64 gate/up/SiLUxup "
        "producers followed by 23 complete-K2048 down output tiles",
        "upload_policy": "only program and immutable FP8 weight panels upload between halted/drained phases; "
        "all numerical intermediates remain in VMEM",
        "requires_dram": False,
        "dma_bytes": 0,
        "board_runs": 0,
    }
    (args.out_dir / "abi.json").write_text(json.dumps(abi, indent=2) + "\n")
    print(json.dumps({"phase_count": len(names), "regions": len(regions)}))


if __name__ == "__main__":
    main()
