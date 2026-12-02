#!/usr/bin/env python3
"""Generate the complete SmolLM2 (VLM text) layer-0 TorchAO-chain MLP as no-DRAM phases.

Source: ``vlm_with_expert.vlm.model.text_model.layers.0.mlp`` over the prefix
tokens (gate/up 960->2560, SiLU x up, down 2560->960). The rows are split into
M32 blocks (the last block's padding rows are zero). The schedule follows the
expert MLP layer: one on-device BF16->FP8 activation prepack per block, then
per block 80 gate/up/SiLU x up producers (K960 = 30 panels each) followed by
30 complete-K2560 down output tiles. Every numerical intermediate stays in
VMEM; between halted phases the host writes only immutable FP8 weight panels
and the next program. Projection scale codes come from the capture receipt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from generate_expert_connected_k32 import sha
from generate_expert_mlp_phases import producer, reducer
from generate_quantized_chain_mlp_phases import prepack_virtual

QUANTIZATION_ID = "d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6"
FIXTURE_SCHEMA = "smolvla.atlas_quantized_chain_lm_mlp_fixture.v1"
SCHEMA = "merlin.atlas_layer_phase_sequence.v1"
LAYER_TYPE = "smolvla_vlm_text_mlp"
SOURCE_MODULE = "vlm_with_expert.vlm.model.text_model.layers.0.mlp"
VMEM_BYTES = 1048576
# Full-resident external slot window of the pinned Atlas compiler: the first
# 4 KiB hold the PACK buffers and [0xF9000, 1 MiB) is compiler spill.
EXTERNAL_BEGIN = 0x1000
VMEM_SAFE_END = 0xF9000
HIDDEN = 960
INTERMEDIATE = 2560
TILE = 32
PANELS = HIDDEN // TILE
HIDDEN_TILES = INTERMEDIATE // TILE
DOWN_TILES = HIDDEN // TILE
BF16_TILE_BYTES = TILE * TILE * 2
FP8_TILE_BYTES = TILE * TILE


def m_blocks_for(rows: int) -> int:
    return -(-rows // TILE)


def output_scale_bits(codes: list[int]) -> int:
    """BF16 bits of 2**((activation - 127) + (weight - 127)), the exact TorchAO dequant product."""
    exponent_field = codes[0] + codes[1] - 127
    if not 1 <= exponent_field <= 254:
        raise ValueError(f"E8M0 pair {codes} has no normal BF16 output scale")
    return exponent_field << 7


def layout(m_blocks: int) -> dict[str, dict[str, int]]:
    """Allocate disjoint 2 KiB-aligned VMEM regions inside the compiler's external window."""
    order = (
        [(f"activation_bf16_m{m}", PANELS * BF16_TILE_BYTES) for m in range(m_blocks)]
        + [(f"activation_fp8_m{m}", PANELS * FP8_TILE_BYTES) for m in range(m_blocks)]
        + [
            ("gate_weight", PANELS * FP8_TILE_BYTES),
            ("up_weight", PANELS * FP8_TILE_BYTES),
            ("gate_output", BF16_TILE_BYTES),
            ("up_output", BF16_TILE_BYTES),
            ("product", HIDDEN_TILES * BF16_TILE_BYTES),
            ("down_weight", HIDDEN_TILES * FP8_TILE_BYTES),
        ]
        + [(f"output_m{m}", DOWN_TILES * BF16_TILE_BYTES) for m in range(m_blocks)]
    )
    regions, cursor = {}, EXTERNAL_BEGIN
    for name, size in order:
        regions[name] = {"byte": cursor, "bytes": size}
        cursor += size
    spans = sorted((row["byte"], row["byte"] + row["bytes"], name) for name, row in regions.items())
    for (_, end, left), (start, _, right) in zip(spans, spans[1:], strict=False):
        if end > start:
            raise ValueError(f"VMEM regions overlap: {left} and {right}")
    if (
        spans[0][0] < EXTERNAL_BEGIN
        or spans[-1][1] > VMEM_SAFE_END
        or any(row["byte"] % 2048 for row in regions.values())
    ):
        raise ValueError("LM MLP layer VMEM admission failed")
    return regions


def phase_names(m_blocks: int) -> list[str]:
    names = [f"prepack_m{m}_activation" for m in range(m_blocks)]
    for m in range(m_blocks):
        names += [f"producer_m{m}_k{k:02d}" for k in range(HIDDEN_TILES)]
        names += [f"down_m{m}_n{n:02d}_k{INTERMEDIATE}" for n in range(DOWN_TILES)]
    return names


def load_fixture(fixture: Path, receipt_path: Path) -> tuple[bytes, dict, dict[str, np.ndarray]]:
    receipt_raw = receipt_path.read_bytes()
    receipt = json.loads(receipt_raw)
    codes = receipt.get("scale_codes", {})
    if (
        receipt.get("schema") != FIXTURE_SCHEMA
        or receipt.get("quantization_id") != QUANTIZATION_ID
        or receipt.get("source_modules", {}).get("gate") != f"{SOURCE_MODULE}.gate_proj"
        or receipt.get("scale_code_order") != ["activation", "weight"]
        or set(codes) != {"gate", "up", "down"}
        or codes["gate"][0] != codes["up"][0]
        or sha(fixture.read_bytes()) != receipt["fixture_sha256"]
    ):
        raise ValueError("not the pinned true-chain VLM text MLP fixture")
    rows = receipt["prefix_rows"]
    expected = {
        "activation_bf16_words": (rows, HIDDEN),
        "activation_fp8": (rows, HIDDEN),
        "gate_weight_fp8": (INTERMEDIATE, HIDDEN),
        "up_weight_fp8": (INTERMEDIATE, HIDDEN),
        "down_weight_fp8": (HIDDEN, INTERMEDIATE),
        "gate_output_fp32": (rows, INTERMEDIATE),
        "up_output_fp32": (rows, INTERMEDIATE),
        "product_fp32": (rows, INTERMEDIATE),
        "down_output_fp32": (rows, HIDDEN),
    }
    with np.load(fixture, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    for name, value in arrays.items():
        row = receipt["arrays"][name]
        if (
            list(value.shape) != row["shape"]
            or str(value.dtype) != row["dtype"]
            or sha(value.tobytes()) != row["sha256"]
        ):
            raise ValueError(f"source fixture array changed: {name}")
    if any(arrays[name].shape != shape for name, shape in expected.items()):
        raise ValueError("VLM text MLP source shape differs")
    return receipt_raw, receipt, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("phase output directory must be fresh")
    receipt_raw, receipt, _ = load_fixture(args.fixture, args.receipt)
    rows = receipt["prefix_rows"]
    m_blocks = m_blocks_for(rows)
    codes = receipt["scale_codes"]
    scale_bits = {kind: output_scale_bits(codes[kind]) for kind in ("gate", "up", "down")}
    regions = layout(m_blocks)
    word = {name: row["byte"] // 4 for name, row in regions.items()}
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

    for m in range(m_blocks):
        emit(
            f"prepack_m{m}_activation",
            prepack_virtual(
                fixture_sha,
                m_block=m,
                input_word=word[f"activation_bf16_m{m}"],
                cache_word=word[f"activation_fp8_m{m}"],
                panels=PANELS,
                scale_code=codes["gate"][0],
                producers=HIDDEN_TILES,
                label="lm",
            ),
            {
                "kind": "device_resident_bf16_to_fp8_activation_prepack",
                "m_block": m,
                "valid_rows": min(TILE, rows - TILE * m),
                "activation_e8m0_code": codes["gate"][0],
            },
        )
    for m in range(m_blocks):
        for k in range(HIDDEN_TILES):
            emit(
                f"producer_m{m}_k{k:02d}",
                producer(
                    k,
                    fixture_sha,
                    activation_code=codes["gate"][0],
                    output_scale_bits=scale_bits["gate"],
                    up_output_scale_bits=scale_bits["up"],
                    full_resident=True,
                    m_block=m,
                    activation_fp8_word=word[f"activation_fp8_m{m}"],
                    interleave_gate_up=True,
                    prefetch_up_weight=True,
                    panels=PANELS,
                    gate_weight_word=word["gate_weight"],
                    up_weight_word=word["up_weight"],
                    gate_output_word=word["gate_output"],
                    up_output_word=word["up_output"],
                    product_word=word["product"],
                    label="lm",
                ),
                {
                    "kind": "gate_up_silu_product",
                    "m_block": m,
                    "hidden_tile": k,
                    "resident_activation_prepack": True,
                    "interleave_gate_up": True,
                    "prefetch_up_weight": True,
                    "activation_e8m0_code": codes["gate"][0],
                    "gate_weight_e8m0_code": codes["gate"][1],
                    "up_weight_e8m0_code": codes["up"][1],
                    "gate_output_scale_bits": scale_bits["gate"],
                    "up_output_scale_bits": scale_bits["up"],
                },
            )
        for n in range(DOWN_TILES):
            emit(
                f"down_m{m}_n{n:02d}_k{INTERMEDIATE}",
                reducer(
                    HIDDEN_TILES,
                    fixture_sha,
                    output_word=word[f"output_m{m}"] + n * BF16_TILE_BYTES // 4,
                    full_resident=True,
                    m_block=m,
                    n_tile=n,
                    activation_code=codes["down"][0],
                    output_scale_bits=scale_bits["down"],
                    product_word=word["product"],
                    weight_word=word["down_weight"],
                    label="lm",
                ),
                {
                    "kind": f"full_k{INTERMEDIATE}_down_output_tile",
                    "m_block": m,
                    "output_tile": n,
                    "activation_e8m0_code": codes["down"][0],
                    "weight_e8m0_code": codes["down"][1],
                    "output_scale_bits": scale_bits["down"],
                },
            )
    names = phase_names(m_blocks)
    if sorted(names) != sorted(source_receipts):
        raise AssertionError("phase emission order differs")
    abi = {
        "schema": SCHEMA,
        "layer_type": LAYER_TYPE,
        "source_module": SOURCE_MODULE,
        "source_invocation": "prefix_encode",
        "quantization_id": QUANTIZATION_ID,
        "source_fixture_sha256": fixture_sha,
        "source_receipt_sha256": sha(receipt_raw),
        "phase_names": names,
        "sources_sha256": sources,
        "source_receipt_sha256_by_phase": source_receipts,
        "source_rows": rows,
        "source_shape_mnk": {
            "gate": [rows, INTERMEDIATE, HIDDEN],
            "up": [rows, INTERMEDIATE, HIDDEN],
            "down": [rows, HIDDEN, INTERMEDIATE],
        },
        "scale_codes": codes,
        "output_scale_bits": scale_bits,
        "m_blocks": m_blocks,
        "k_panels": PANELS,
        "hidden_tiles": HIDDEN_TILES,
        "down_tiles": DOWN_TILES,
        "vmem_regions": regions,
        "vmem_capacity_bytes": VMEM_BYTES,
        "vmem_external_window_bytes": [EXTERNAL_BEGIN, VMEM_SAFE_END],
        "practical_imem_limit_bytes": 65536,
        "phase_order": f"{m_blocks} on-device FP8 activation prepacks, then per M32 block {HIDDEN_TILES} "
        f"gate/up/SiLUxup producers followed by {DOWN_TILES} complete-K{INTERMEDIATE} down output tiles",
        "upload_policy": "only program and immutable FP8 weight panels upload between halted/drained phases; "
        "all numerical intermediates remain in VMEM",
        "requires_dram": False,
        "dma_bytes": 0,
        "board_runs": 0,
    }
    (args.out_dir / "abi.json").write_text(json.dumps(abi, indent=2) + "\n")
    end = max(row["byte"] + row["bytes"] for row in regions.values())
    print(json.dumps({"phase_count": len(names), "rows": rows, "m_blocks": m_blocks, "vmem_end": hex(end)}))


if __name__ == "__main__":
    main()
