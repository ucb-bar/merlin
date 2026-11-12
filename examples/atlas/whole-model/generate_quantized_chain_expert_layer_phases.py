#!/usr/bin/env python3
"""Compose the complete TorchAO-chain expert layer 0 as one resident phase sequence.

The 80-phase attention half and the 176-phase MLP are reused unchanged. Two
glue phases run post_attention_layernorm on the device attention-half output
(writing the BF16 MLP activation into the MLP's own slots and keeping a copy
of the attention-half output in VMEM the MLP never touches), and one final
phase adds that copy to the MLP down output. The whole layer is therefore
one VMEM chain: no numerical intermediate crosses the host between the
halves.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from generate_quantized_chain_attention_layer_phases import (
    EXPERT,
    QUANTIZATION_ID,
    SCHEMA,
    VMEM_EXTERNAL,
    Layout,
    Program,
    inverse_rms,
    sha,
)
from generate_quantized_chain_attention_layer_phases import phase_names as attention_phase_names
from generate_quantized_chain_mlp_layer_phases import ACTIVATION_BYTE, DOWN_TILES, M_BLOCKS, OUTPUT_BYTE, PANELS
from generate_quantized_chain_mlp_layer_phases import layout as mlp_layout
from generate_quantized_chain_mlp_layer_phases import phase_names as mlp_phase_names

GLUE_SCHEMA = "smolvla.atlas_quantized_chain_expert_layer_glue_fixture.v1"
TILE_BYTES = M_BLOCKS * PANELS * 2048
SAVED_BYTE = 0x1C000  # attention-half output copy, untouched by the MLP
LAYER_OUTPUT_BYTE = SAVED_BYTE + TILE_BYTES


def saved_byte(m: int, tile: int) -> int:
    return SAVED_BYTE + (m * PANELS + tile) * 2048


def layer_output_byte(m: int, tile: int) -> int:
    return LAYER_OUTPUT_BYTE + (m * PANELS + tile) * 2048


def phase_names() -> list[str]:
    return [
        *attention_phase_names(EXPERT),
        *(f"post_norm_m{m}" for m in range(M_BLOCKS)),
        *mlp_phase_names(),
        "mlp_residual",
    ]


def glue_regions() -> dict:
    regions = {
        "glue.attention_half_output_copy_bf16": {"byte": SAVED_BYTE, "bytes": TILE_BYTES},
        "glue.layer_output_bf16": {"byte": LAYER_OUTPUT_BYTE, "bytes": TILE_BYTES},
    }
    busy = [(row["byte"], row["byte"] + row["bytes"]) for row in mlp_layout().values()]
    attention_out = Layout(EXPERT).out(0, 0), Layout(EXPERT).out(M_BLOCKS - 1, PANELS - 1) + 2048
    for row in regions.values():
        start, end = row["byte"], row["byte"] + row["bytes"]
        if start < VMEM_EXTERNAL[0] or end > VMEM_EXTERNAL[1] or start % 2048:
            raise ValueError("glue region leaves the full-resident window")
        if any(start < b and a < end for a, b in [*busy, attention_out]):
            raise ValueError("glue region overlaps an MLP region or the attention-half output")
    return regions


def post_norm_phase(m: int) -> str:
    lay = Layout(EXPERT)
    p = Program(
        f"smolvla_expert_layer_post_norm_m{m}",
        (
            f"Expert layer-0 post_attention_layernorm rows {EXPERT.rows(m)} (unit weight), BF16 VPU.",
            "Writes the BF16 MLP activation into the MLP slots and keeps the attention-half output.",
        ),
    )
    for t in range(PANELS):
        p.at(f"o{t}", "bf16", lay.out(m, t), "input")
        p.at(f"a{t}", "bf16", ACTIVATION_BYTE[m] + t * 2048, "output")
        p.at(f"s{t}", "bf16", saved_byte(m, t), "output")
    inverse = inverse_rms(p, [f"o{t}" for t in range(PANELS)], EXPERT.one_over_hidden)
    for t in range(PANELS):
        value = p.load(f"o{t}", "bf16")
        p.save(f"s{t}", value, "bf16")
        p.save(f"a{t}", p.binary(f"normed{t}", value, inverse, "mul"), "bf16")
    return p.finish()


def mlp_residual_phase() -> str:
    p = Program(
        "smolvla_expert_layer_mlp_residual",
        (
            "Expert layer-0 MLP residual: attention-half output + down output, BF16 VPU.",
            "Writes the complete layer-0 output (input of expert layer 1).",
        ),
    )
    for m in range(M_BLOCKS):
        for n in range(DOWN_TILES):
            p.at(f"s{m}_{n}", "bf16", saved_byte(m, n), "input")
            p.at(f"d{m}_{n}", "bf16", OUTPUT_BYTE[m] + n * 2048, "input")
            p.at(f"y{m}_{n}", "bf16", layer_output_byte(m, n), "output")
    for m in range(M_BLOCKS):
        for n in range(DOWN_TILES):
            total = p.binary(f"layer{m}_{n}", p.load(f"s{m}_{n}", "bf16"), p.load(f"d{m}_{n}", "bf16"), "add")
            p.save(f"y{m}_{n}", total, "bf16")
    return p.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("attention-phase-dir", "mlp-phase-dir", "glue-fixture", "glue-receipt", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("phase output directory must be fresh")
    glue_raw = args.glue_receipt.read_bytes()
    glue = json.loads(glue_raw)
    if (
        glue.get("schema") != GLUE_SCHEMA
        or glue.get("quantization_id") != QUANTIZATION_ID
        or sha(args.glue_fixture.read_bytes()) != glue["fixture_sha256"]
        or glue["rms_norm_eps"] != 1e-05
    ):
        raise ValueError("not the pinned expert layer-0 glue fixture")
    halves = {}
    for tag, directory, names, layer_type in (
        ("attention", args.attention_phase_dir, attention_phase_names(EXPERT), "smolvla_action_expert_attention"),
        ("mlp", args.mlp_phase_dir, mlp_phase_names(), "smolvla_action_expert_mlp"),
    ):
        abi = json.loads((directory / "abi.json").read_text())
        if abi.get("schema") != SCHEMA or abi["layer_type"] != layer_type or abi["phase_names"] != names:
            raise ValueError(f"{tag} phase ABI differs")
        if tag == "attention" and abi["source_fixture_sha256"] != glue["attention_fixture_sha256"]:
            raise ValueError("attention half is not the glue fixture's provenance chain")
        if tag == "mlp" and abi["source_fixture_sha256"] != glue["mlp_fixture_sha256"]:
            raise ValueError("MLP is not the glue fixture's provenance chain")
        halves[tag] = (directory, abi)
    regions = glue_regions()
    args.out_dir.mkdir(parents=True)
    sources, source_receipts = {}, {}
    for directory, abi in halves.values():
        for name in abi["phase_names"]:
            for suffix in (".mlir", ".source-receipt.json"):
                shutil.copyfile(directory / f"{name}{suffix}", args.out_dir / f"{name}{suffix}")
            if (
                sha((args.out_dir / f"{name}.mlir").read_bytes()) != abi["sources_sha256"][f"{name}.mlir"]
                or sha((args.out_dir / f"{name}.source-receipt.json").read_bytes())
                != abi["source_receipt_sha256_by_phase"][name]
            ):
                raise ValueError(f"reused phase {name} differs from its ABI")
            sources[f"{name}.mlir"] = abi["sources_sha256"][f"{name}.mlir"]
            source_receipts[name] = abi["source_receipt_sha256_by_phase"][name]
    common = {
        "source_fixture_sha256": glue["fixture_sha256"],
        "source_receipt_sha256": sha(glue_raw),
        "quantization_id": QUANTIZATION_ID,
        "requires_dram": False,
        "dma_instruction_count": 0,
    }
    for name, content, record in (
        *(
            (f"post_norm_m{m}", post_norm_phase(m), {"kind": "post_attention_rmsnorm_into_mlp_slots", "m_block": m})
            for m in range(M_BLOCKS)
        ),
        ("mlp_residual", mlp_residual_phase(), {"kind": "mlp_residual_add"}),
    ):
        (args.out_dir / f"{name}.mlir").write_text(content)
        sources[f"{name}.mlir"] = sha(content.encode())
        record_path = args.out_dir / f"{name}.source-receipt.json"
        record = {
            "schema": "merlin.smolvla_quantized_chain_expert_layer_glue_phase_source.v1",
            "phase": name,
            **record,
            "virtual_sha256": sources[f"{name}.mlir"],
            **common,
        }
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        source_receipts[name] = sha(record_path.read_bytes())
    names = phase_names()
    if sorted(names) != sorted(source_receipts):
        raise AssertionError("phase composition differs")
    attention_abi, mlp_abi = halves["attention"][1], halves["mlp"][1]
    abi = {
        "schema": SCHEMA,
        "layer_type": "smolvla_action_expert_layer",
        "source_module": "vlm_with_expert.lm_expert.layers.0",
        "source_invocation": "first_flow_step",
        "quantization_id": QUANTIZATION_ID,
        "source_fixture_sha256": glue["fixture_sha256"],
        "source_receipt_sha256": sha(glue_raw),
        "component_fixture_sha256": {
            "attention": attention_abi["source_fixture_sha256"],
            "mlp": mlp_abi["source_fixture_sha256"],
            "glue": glue["fixture_sha256"],
        },
        "component_abi_sha256": {
            "attention": sha((halves["attention"][0] / "abi.json").read_bytes()),
            "mlp": sha((halves["mlp"][0] / "abi.json").read_bytes()),
        },
        "phase_names": names,
        "phase_groups": {
            "attention": [0, len(attention_abi["phase_names"])],
            "glue_post_norm": [len(attention_abi["phase_names"]), len(attention_abi["phase_names"]) + M_BLOCKS],
            "mlp": [len(attention_abi["phase_names"]) + M_BLOCKS, len(names) - 1],
            "glue_mlp_residual": [len(names) - 1, len(names)],
        },
        "sources_sha256": sources,
        "source_receipt_sha256_by_phase": source_receipts,
        "vmem_regions": {
            **{f"attention.{k}": v for k, v in attention_abi["vmem_regions"].items()},
            **{f"mlp.{k}": v for k, v in mlp_abi["vmem_regions"].items()},
            **regions,
        },
        "vmem_capacity_bytes": 1048576,
        "practical_imem_limit_bytes": 65536,
        "phase_order": "80 attention-half phases, 2 post_attention_layernorm phases writing the MLP activation "
        "slots, 176 MLP phases, 1 MLP residual phase",
        "upload_policy": "initial image holds the attention source residual input, RoPE tables and mask; between "
        "halted phases only programs, immutable FP8 weight panels and the cached prefix K/V rows of the next KV "
        "head upload; every numerical intermediate, including the attention-to-MLP handoff, remains in VMEM",
        "requires_dram": False,
        "dma_bytes": 0,
        "board_runs": 0,
    }
    (args.out_dir / "abi.json").write_text(json.dumps(abi, indent=2) + "\n")
    print(json.dumps({"phase_count": len(names), "glue_regions": regions}))


if __name__ == "__main__":
    main()
