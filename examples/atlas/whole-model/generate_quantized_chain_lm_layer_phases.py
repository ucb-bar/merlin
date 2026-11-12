#!/usr/bin/env python3
"""Compose the complete TorchAO-chain SmolLM2 (VLM text) layer 0 as one resident chain.

The 119-phase attention half and the 444-phase MLP are reused unchanged. The
MLP layout spans 0x1000-0xE3000, so the residual stream (the attention-half
output, 245,760 B for 113 padded rows) has no region the whole MLP leaves
untouched. Instead it moves through regions that are dead at each point:

1. Four post_attention_layernorm phases read the attention-half output and
   write the BF16 MLP activation into the MLP's activation slots and a copy
   of the residual stream into the MLP output slots (unused until the down
   tiles).
2. The MLP's four FP8 prepacks run unchanged.
3. One park phase moves the residual copy into the activation slots, which
   are dead after the prepacks and untouched by the remaining MLP phases.
4. The remaining 440 MLP phases run unchanged.
5. One residual phase adds the parked copy to the down output and writes the
   layer output over the dead product and down-weight regions.

No numerical intermediate crosses the host.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from generate_quantized_chain_attention_layer_phases import (
    LM,
    QUANTIZATION_ID,
    SCHEMA,
    VMEM_EXTERNAL,
    Layout,
    Program,
    inverse_rms,
    sha,
)
from generate_quantized_chain_attention_layer_phases import phase_names as attention_phase_names
from generate_quantized_chain_lm_mlp_layer_phases import DOWN_TILES, PANELS
from generate_quantized_chain_lm_mlp_layer_phases import layout as mlp_layout
from generate_quantized_chain_lm_mlp_layer_phases import phase_names as mlp_phase_names

GLUE_SCHEMA = "smolvla.atlas_quantized_chain_lm_layer_glue_fixture.v1"
M_BLOCKS = LM.m_blocks
MLP = mlp_layout(M_BLOCKS)
NORM_WEIGHT_BYTE = max(row["byte"] + row["bytes"] for row in MLP.values())  # above every MLP region
LAYER_OUTPUT_BYTE = MLP["product"]["byte"]  # product + down weight, dead after the last down tile


def activation_byte(m: int, tile: int) -> int:
    return MLP[f"activation_bf16_m{m}"]["byte"] + tile * 2048


def staged_byte(m: int, tile: int) -> int:
    """Residual copy while the activation slots still hold the MLP input: the MLP output slots."""
    return MLP[f"output_m{m}"]["byte"] + tile * 2048


def mlp_output_byte(m: int, tile: int) -> int:
    return MLP[f"output_m{m}"]["byte"] + tile * 2048


def layer_output_byte(m: int, tile: int) -> int:
    return LAYER_OUTPUT_BYTE + (m * DOWN_TILES + tile) * 2048


def phase_names() -> list[str]:
    mlp = mlp_phase_names(M_BLOCKS)
    return [
        *attention_phase_names(LM),
        *(f"post_norm_m{m}" for m in range(M_BLOCKS)),
        *mlp[:M_BLOCKS],
        "park_residual",
        *mlp[M_BLOCKS:],
        "mlp_residual",
    ]


def phase_groups(names: list[str]) -> dict[str, list[list[int]]]:
    attention = len(attention_phase_names(LM))
    mlp = len(mlp_phase_names(M_BLOCKS))
    park = attention + 2 * M_BLOCKS
    return {
        "attention": [[0, attention]],
        "glue_post_norm": [[attention, attention + M_BLOCKS]],
        "mlp": [[attention + M_BLOCKS, park], [park + 1, park + 1 + mlp - M_BLOCKS]],
        "glue_park_residual": [[park, park + 1]],
        "glue_mlp_residual": [[len(names) - 1, len(names)]],
    }


def glue_regions() -> dict:
    tile_bytes = M_BLOCKS * PANELS * 2048
    regions = {
        "glue.post_norm_weight_bf16": {"byte": NORM_WEIGHT_BYTE, "bytes": PANELS * 2048},
        "glue.layer_output_bf16": {"byte": LAYER_OUTPUT_BYTE, "bytes": tile_bytes},
    }
    dead_at_end = (MLP["product"]["byte"], MLP["down_weight"]["byte"] + MLP["down_weight"]["bytes"])
    if dead_at_end[1] - dead_at_end[0] != tile_bytes:
        raise ValueError("product and down-weight regions do not exactly hold the layer output")
    weight = regions["glue.post_norm_weight_bf16"]
    if weight["byte"] + weight["bytes"] > VMEM_EXTERNAL[1]:
        raise ValueError("post-norm weight does not fit above the MLP regions")
    attention_out = (Layout(LM).out(0, 0), Layout(LM).out(M_BLOCKS - 1, PANELS - 1) + 2048)
    for m in range(M_BLOCKS):
        for start in (activation_byte(m, 0), staged_byte(m, 0)):
            if start < attention_out[1] and attention_out[0] < start + PANELS * 2048:
                raise ValueError("post-norm outputs overlap the attention-half output they read")
    return regions


def post_norm_phase(m: int) -> str:
    lay = Layout(LM)
    p = Program(
        f"smolvla_lm_layer_post_norm_m{m}",
        (
            f"SmolLM2 layer-0 post_attention_layernorm rows {LM.rows(m)}, BF16 VPU with BF16 weight.",
            "Writes the BF16 MLP activation into the MLP slots and stages the residual stream.",
        ),
    )
    for t in range(PANELS):
        p.at(f"o{t}", "bf16", lay.out(m, t), "input")
        p.at(f"w{t}", "bf16", NORM_WEIGHT_BYTE + t * 2048, "input")
        p.at(f"a{t}", "bf16", activation_byte(m, t), "output")
        p.at(f"s{t}", "bf16", staged_byte(m, t), "output")
    inverse = inverse_rms(p, [f"o{t}" for t in range(PANELS)], LM.one_over_hidden)
    for t in range(PANELS):
        value = p.load(f"o{t}", "bf16")
        p.save(f"s{t}", value, "bf16")
        normed = p.binary(f"normed{t}", value, inverse, "mul")
        p.save(f"a{t}", p.binary(f"weighted{t}", normed, p.load(f"w{t}", "bf16"), "mul"), "bf16")
    return p.finish()


def park_phase() -> str:
    p = Program(
        "smolvla_lm_layer_park_residual",
        (
            "SmolLM2 layer-0 residual stream: move the staged copy into the activation slots,",
            "which are dead after the FP8 prepacks and untouched by the remaining MLP phases.",
        ),
    )
    for m in range(M_BLOCKS):
        for t in range(PANELS):
            p.at(f"s{m}_{t}", "bf16", staged_byte(m, t), "input")
            p.at(f"r{m}_{t}", "bf16", activation_byte(m, t), "output")
    for m in range(M_BLOCKS):
        for t in range(PANELS):
            p.save(f"r{m}_{t}", p.load(f"s{m}_{t}", "bf16"), "bf16")
    return p.finish()


def mlp_residual_phase() -> str:
    p = Program(
        "smolvla_lm_layer_mlp_residual",
        (
            "SmolLM2 layer-0 MLP residual: attention-half output + down output, BF16 VPU.",
            "Writes the complete layer-0 output (input of text layer 1).",
        ),
    )
    for m in range(M_BLOCKS):
        for n in range(DOWN_TILES):
            p.at(f"r{m}_{n}", "bf16", activation_byte(m, n), "input")
            p.at(f"d{m}_{n}", "bf16", mlp_output_byte(m, n), "input")
            p.at(f"y{m}_{n}", "bf16", layer_output_byte(m, n), "output")
    for m in range(M_BLOCKS):
        for n in range(DOWN_TILES):
            total = p.binary(f"layer{m}_{n}", p.load(f"r{m}_{n}", "bf16"), p.load(f"d{m}_{n}", "bf16"), "add")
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
        raise ValueError("not the pinned SmolLM2 layer-0 glue fixture")
    halves = {}
    for tag, directory, names, layer_type in (
        ("attention", args.attention_phase_dir, attention_phase_names(LM), LM.layer_type),
        ("mlp", args.mlp_phase_dir, mlp_phase_names(M_BLOCKS), "smolvla_vlm_text_mlp"),
    ):
        abi = json.loads((directory / "abi.json").read_text())
        if abi.get("schema") != SCHEMA or abi["layer_type"] != layer_type or abi["phase_names"] != names:
            raise ValueError(f"{tag} phase ABI differs")
        expected = glue["attention_fixture_sha256" if tag == "attention" else "mlp_fixture_sha256"]
        if abi["source_fixture_sha256"] != expected:
            raise ValueError(f"{tag} is not the glue fixture's provenance chain")
        if tag == "mlp" and abi["vmem_regions"] != MLP:
            raise ValueError("MLP layout differs from the composed layout")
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
    glue_phases = [
        (f"post_norm_m{m}", post_norm_phase(m), {"kind": "post_attention_rmsnorm_into_mlp_slots", "m_block": m})
        for m in range(M_BLOCKS)
    ]
    glue_phases += [
        ("park_residual", park_phase(), {"kind": "residual_stream_move_into_dead_activation_slots"}),
        ("mlp_residual", mlp_residual_phase(), {"kind": "mlp_residual_add"}),
    ]
    for name, content, record in glue_phases:
        (args.out_dir / f"{name}.mlir").write_text(content)
        sources[f"{name}.mlir"] = sha(content.encode())
        record_path = args.out_dir / f"{name}.source-receipt.json"
        record = {
            "schema": "merlin.smolvla_quantized_chain_lm_layer_glue_phase_source.v1",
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
        "layer_type": "smolvla_vlm_text_layer",
        "source_module": "vlm_with_expert.vlm.model.text_model.layers.0",
        "source_invocation": "prefix_encode",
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
        "phase_groups": phase_groups(names),
        "sources_sha256": sources,
        "source_receipt_sha256_by_phase": source_receipts,
        "vmem_regions": {
            **{f"attention.{k}": v for k, v in attention_abi["vmem_regions"].items()},
            **{f"mlp.{k}": v for k, v in mlp_abi["vmem_regions"].items()},
            **regions,
        },
        "residual_stream_residency": "attention output alias -> MLP output slots (post-norm) -> MLP activation "
        "slots (park, after the FP8 prepacks) -> layer output over product+down weight (final residual)",
        "vmem_capacity_bytes": 1048576,
        "practical_imem_limit_bytes": 65536,
        "phase_order": "119 attention-half phases, 4 post_attention_layernorm phases, 4 MLP FP8 prepacks, "
        "1 residual park, 440 MLP producer/down phases, 1 MLP residual phase",
        "upload_policy": "initial image holds the attention source residual input, both BF16 norm weights, RoPE "
        "tables and mask; between halted phases only programs and immutable FP8 weight panels upload; every "
        "numerical intermediate, including the residual stream, remains in VMEM",
        "requires_dram": False,
        "dma_bytes": 0,
        "board_runs": 0,
    }
    (args.out_dir / "abi.json").write_text(json.dumps(abi, indent=2) + "\n")
    print(json.dumps({"phase_count": len(names), "glue_regions": regions}))


if __name__ == "__main__":
    main()
