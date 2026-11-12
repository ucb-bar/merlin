#!/usr/bin/env python3
"""Generate the first connected TorchAO-chain expert MLP output tile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from generate_expert_connected_k32 import A_BASE, G_BASE, S_OUT_BASE, U_BASE, sha
from generate_expert_mlp_phases import producer, reducer

OUTPUT_BYTE = 0xC0000
ACTIVATION_FP8_CACHE_BYTE = OUTPUT_BYTE + 2048
SCALE_BITS = (127 - 18) << 7


def prepack_virtual(
    fixture_sha: str,
    *,
    m_block: int = 0,
    input_word: int = A_BASE,
    cache_word: int = ACTIVATION_FP8_CACHE_BYTE // 4,
    panels: int = 23,
    scale_code: int = 121,
    producers: int = 64,
    label: str = "expert",
) -> str:
    """Emit one resident BF16->FP8 activation prepack; defaults reproduce the expert K720 block."""
    lines = [
        f"// One on-device BF16 to FP8 conversion shared by all {producers} {label} producers.",
        f"// True-chain MLP fixture SHA256 {fixture_sha}",
        "module {",
        f"  func.func @{label}_m{m_block}_activation_prepack() -> !atlas.virtual_state attributes "
        "{atlas.resident_vmem, atlas.resident_full_vmem} {",
        '    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state',
    ]
    for panel in range(panels):
        lines.append(
            f'    %a_slot_{panel} = "atlas.virtual_slot"() '
            f'{{kind = "bf16", words = 512 : i32, slot_word = {input_word + 512 * panel} : i32, '
            'purpose = "input", pinned = true} : () -> !atlas.virtual_spill'
        )
        lines.append(
            f'    %p_slot_{panel} = "atlas.virtual_slot"() '
            f'{{kind = "fp8", words = 256 : i32, slot_word = {cache_word + 256 * panel} : i32, '
            'purpose = "output", pinned = true} : () -> !atlas.virtual_spill'
        )
    state = 0
    for panel in range(panels):
        state += 1
        lines.append(
            f'    %s{state}, %a{panel} = "atlas.virtual_restore"(%s{state - 1}, %a_slot_{panel}) '
            ": (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)"
        )
        lines.append(
            f'    %p{panel} = "atlas.virtual_pack_fp8"(%a{panel}) {{scale_code = {scale_code} : i32}} '
            ": (!atlas.virtual_bf16) -> !atlas.virtual_fp8"
        )
        state += 1
        lines.append(
            f'    %s{state} = "atlas.virtual_save"(%s{state - 1}, %p_slot_{panel}, %p{panel}) '
            ": (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state"
        )
    lines.extend((f"    return %s{state} : !atlas.virtual_state", "  }", "}", ""))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resident-activation-prepack", action="store_true")
    parser.add_argument("--interleave-gate-up", action="store_true")
    parser.add_argument("--prefetch-up-weight", action="store_true")
    args = parser.parse_args()
    if args.interleave_gate_up and not args.resident_activation_prepack:
        parser.error("gate/up interleave requires --resident-activation-prepack")
    if args.prefetch_up_weight and not args.interleave_gate_up:
        parser.error("up-weight prefetch requires --interleave-gate-up")
    if args.out_dir.exists():
        parser.error("phase output directory must be fresh")
    receipt = json.loads(args.receipt.read_text())
    if (
        receipt.get("schema") != "smolvla.atlas_quantized_chain_expert_mlp_fixture.v1"
        or receipt.get("quantization_id") != "d7d39a3e531496b9fcc3c94bf52dad952854ec839e6a152756e1e2335b597ce6"
        or any(pair != [121, 115] for pair in receipt["scale_codes"].values())
        or sha(args.fixture.read_bytes()) != receipt["fixture_sha256"]
    ):
        raise ValueError("not the pinned true-chain expert MLP fixture")
    with np.load(args.fixture, allow_pickle=False) as arrays:
        expected = {
            "activation_bf16_words": [50, 720],
            "activation_fp8": [50, 720],
            "gate_weight_fp8": [2048, 720],
            "up_weight_fp8": [2048, 720],
            "down_weight_fp8": [720, 2048],
        }
        for name, shape in expected.items():
            value = arrays[name]
            if list(value.shape) != shape or sha(value.tobytes()) != receipt["arrays"][name]["sha256"]:
                raise ValueError(f"source fixture array changed: {name}")
    product_end = (S_OUT_BASE + 64 * 512) * 4
    if not (
        A_BASE * 4 == 0x84000
        and (A_BASE + 23 * 512) * 4 <= G_BASE * 4
        and (G_BASE + 23 * 256) * 4 <= U_BASE * 4
        and (U_BASE + 23 * 256) * 4 <= S_OUT_BASE * 4
        and product_end <= OUTPUT_BYTE
        and OUTPUT_BYTE + 2048 <= 0xF9000
        and ACTIVATION_FP8_CACHE_BYTE + 23 * 1024 <= 0xF9000
    ):
        raise ValueError("connected expert MLP no-DRAM VMEM admission failed")
    args.out_dir.mkdir(parents=True)
    sources = {}
    source_receipt_hashes = {}
    names = []
    if args.resident_activation_prepack:
        name = "prepack_m0_activation"
        content = prepack_virtual(receipt["fixture_sha256"])
        names.append(name)
        path = args.out_dir / f"{name}.mlir"
        path.write_text(content)
        sources[path.name] = sha(content.encode())
        source_record = {
            "schema": "merlin.smolvla_quantized_chain_mlp_phase_source.v1",
            "phase": name,
            "kind": "device_resident_bf16_to_fp8_activation_prepack",
            "m_block": 0,
            "virtual_sha256": sources[path.name],
            "source_fixture_sha256": receipt["fixture_sha256"],
            "source_receipt_sha256": sha(args.receipt.read_bytes()),
            "quantization_id": receipt["quantization_id"],
            "activation_e8m0_code": 121,
            "requires_dram": False,
            "dma_instruction_count": 0,
        }
        record_path = args.out_dir / f"{name}.source-receipt.json"
        record_path.write_text(json.dumps(source_record, indent=2) + "\n")
        source_receipt_hashes[name] = sha(record_path.read_bytes())
    for k in range(64):
        name = f"producer_m0_k{k:02d}"
        content = producer(
            k,
            receipt["fixture_sha256"],
            activation_code=121,
            output_scale_bits=SCALE_BITS,
            full_resident=args.resident_activation_prepack,
            activation_fp8_word=ACTIVATION_FP8_CACHE_BYTE // 4 if args.resident_activation_prepack else None,
            interleave_gate_up=args.interleave_gate_up,
            prefetch_up_weight=args.prefetch_up_weight,
        )
        names.append(name)
        path = args.out_dir / f"{name}.mlir"
        path.write_text(content)
        sources[path.name] = sha(content.encode())
        source_record = {
            "schema": "merlin.smolvla_quantized_chain_mlp_phase_source.v1",
            "phase": name,
            "kind": "gate_up_silu_product",
            "resident_activation_prepack": args.resident_activation_prepack,
            **({"interleave_gate_up": True} if args.interleave_gate_up else {}),
            **({"prefetch_up_weight": True} if args.prefetch_up_weight else {}),
            "m_block": 0,
            "hidden_tile": k,
            "virtual_sha256": sources[path.name],
            "source_fixture_sha256": receipt["fixture_sha256"],
            "source_receipt_sha256": sha(args.receipt.read_bytes()),
            "quantization_id": receipt["quantization_id"],
            "activation_e8m0_code": 121,
            "weight_e8m0_code": 115,
            "output_scale_bits": SCALE_BITS,
            "requires_dram": False,
            "dma_instruction_count": 0,
        }
        record_path = args.out_dir / f"{name}.source-receipt.json"
        record_path.write_text(json.dumps(source_record, indent=2) + "\n")
        source_receipt_hashes[name] = sha(record_path.read_bytes())
    name = "down_m0_n00_k2048"
    content = reducer(
        64,
        receipt["fixture_sha256"],
        output_word=OUTPUT_BYTE // 4,
        full_resident=True,
        m_block=0,
        n_tile=0,
        activation_code=121,
        output_scale_bits=SCALE_BITS,
    )
    names.append(name)
    path = args.out_dir / f"{name}.mlir"
    path.write_text(content)
    sources[path.name] = sha(content.encode())
    source_record = {
        "schema": "merlin.smolvla_quantized_chain_mlp_phase_source.v1",
        "phase": name,
        "kind": "full_k2048_down_output_tile",
        "m_block": 0,
        "output_tile": 0,
        "virtual_sha256": sources[path.name],
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_receipt_sha256": sha(args.receipt.read_bytes()),
        "quantization_id": receipt["quantization_id"],
        "activation_e8m0_code": 121,
        "weight_e8m0_code": 115,
        "output_scale_bits": SCALE_BITS,
        "requires_dram": False,
        "dma_instruction_count": 0,
    }
    record_path = args.out_dir / f"{name}.source-receipt.json"
    record_path.write_text(json.dumps(source_record, indent=2) + "\n")
    source_receipt_hashes[name] = sha(record_path.read_bytes())
    abi = {
        "schema": "merlin.smolvla_quantized_chain_mlp_connected_tile.v1",
        "quantization_id": receipt["quantization_id"],
        "source_fixture_sha256": receipt["fixture_sha256"],
        "source_receipt_sha256": sha(args.receipt.read_bytes()),
        "source_gate_fixture_sha256": receipt["source_gate_fixture_sha256"],
        "phase_names": names,
        "resident_activation_prepack": args.resident_activation_prepack,
        **({"interleave_gate_up": True} if args.interleave_gate_up else {}),
        **({"prefetch_up_weight": True} if args.prefetch_up_weight else {}),
        "activation_fp8_cache_base_byte": ACTIVATION_FP8_CACHE_BYTE if args.resident_activation_prepack else None,
        "activation_fp8_cache_end_exclusive": ACTIVATION_FP8_CACHE_BYTE + 23 * 1024
        if args.resident_activation_prepack
        else None,
        "sources_sha256": sources,
        "source_receipt_sha256_by_phase": source_receipt_hashes,
        "source_shape_mnk": {"gate": [50, 2048, 720], "up": [50, 2048, 720], "down": [50, 32, 2048]},
        "vmem_capacity_bytes": 1048576,
        "practical_imem_limit_bytes": 65536,
        "input_base_byte": A_BASE * 4,
        "gate_weight_upload_base_byte": G_BASE * 4,
        "up_weight_upload_base_byte": U_BASE * 4,
        "down_weight_upload_base_byte": A_BASE * 4,
        "product_base_byte": S_OUT_BASE * 4,
        "product_end_exclusive": product_end,
        "output_base_byte": OUTPUT_BYTE,
        "output_end_exclusive": OUTPUT_BYTE + 2048,
        "phase_order": ("one on-device FP8 activation prepack, then " if args.resident_activation_prepack else "")
        + "64 gate/up/SiLU×up producers, then one full-K2048 down tile",
        "upload_policy": "only program and immutable FP8 weight tiles upload between halted/drained phases; all numerical intermediates remain in VMEM",
        "requires_dram": False,
        "dma_bytes": 0,
        "board_runs": 0,
    }
    (args.out_dir / "abi.json").write_text(json.dumps(abi, indent=2) + "\n")
    print(json.dumps({"phase_count": len(names), "product_end": product_end, "output_end": OUTPUT_BYTE + 2048}))


if __name__ == "__main__":
    main()
