#!/usr/bin/env python3
"""Replay the complete 569-phase TorchAO-chain SmolLM2 layer 0 as one VMEM chain.

The attention-half oracle (``build_oracle``) predicts the first 119 phases.
The glue oracle runs the weighted post_attention_layernorm on the device
attention-half output, the MLP oracle (the same ordered MXU0 FP8 FMA library
and RTL BF16 numerics as the 444-phase SmolLM2 MLP receipt) runs on that
device activation, the park phase moves the residual stream, and the final
phase adds it to the down output. Two randomized-architectural replays must
equal the predicted full 1 MiB VMEM after every phase.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from generate_quantized_chain_attention_layer_phases import LM, QUANTIZATION_ID, SCHEMA, check_fixture, sha
from generate_quantized_chain_lm_layer_phases import (
    GLUE_SCHEMA,
    MLP,
    NORM_WEIGHT_BYTE,
    activation_byte,
    layer_output_byte,
    mlp_output_byte,
    phase_names,
    staged_byte,
)
from generate_quantized_chain_lm_mlp_layer_phases import (
    DOWN_TILES,
    HIDDEN,
    HIDDEN_TILES,
    INTERMEDIATE,
    PANELS,
    TILE,
    output_scale_bits,
)
from generate_quantized_chain_lm_mlp_layer_phases import load_fixture as load_mlp_fixture
from layer_phase_replay import (
    MODEL_SCHEMA,
    PhaseSpec,
    Upload,
    default_workers,
    load_programs,
    replay_parallel,
    summarize,
    write_state_manifest,
)
from profile_quantized_chain_attention_layer import (
    FILL,
    ORACLE_COMPONENTS,
    OracleContext,
    attention_errors,
    bf16_words_of,
    build_oracle,
    phase_kind_totals,
    physical,
    rms_norm,
    stats,
    tensor_words,
    useful_macs,
    words_tensor,
)

M_BLOCKS = LM.m_blocks


def load_glue(path: Path, receipt_path: Path) -> tuple[dict, bytes, dict[str, np.ndarray]]:
    raw = receipt_path.read_bytes()
    receipt = json.loads(raw)
    if receipt.get("schema") != GLUE_SCHEMA or sha(path.read_bytes()) != receipt["fixture_sha256"]:
        raise ValueError("glue fixture differs from its receipt")
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    for name, value in arrays.items():
        if sha(np.ascontiguousarray(value).tobytes()) != receipt["arrays"][name]["sha256"]:
            raise ValueError(f"glue fixture array changed: {name}")
    weight = arrays["post_attention_norm_weight_fp32"]
    if not np.array_equal(weight.view(np.uint32) & 0xFFFF, np.zeros_like(weight.view(np.uint32))):
        raise ValueError("post_attention_layernorm weight is not BF16-exact")
    return receipt, raw, arrays


def tiles_nk(weight: np.ndarray, n_tiles: int, k_panels: int) -> np.ndarray:
    """[N, K] FP8 -> [n_tile, k_panel, 32 (n), 32 (k)] zero-padded MXU weight panels."""
    padded = np.pad(weight, ((0, n_tiles * TILE - weight.shape[0]), (0, k_panels * TILE - weight.shape[1])))
    return np.ascontiguousarray(padded.reshape(n_tiles, TILE, k_panels, TILE).transpose(0, 2, 1, 3))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("attention-fixture", "attention-receipt", "mlp-fixture", "mlp-receipt", "glue-fixture"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("glue-receipt", "phase-dir", "compiled-dir", "atlas-source", "model-root", "model-git-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("oracle-lib", "out", "export-state-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mlp-model-receipt", type=Path, help="validated 444-phase MLP receipt to compare cycles")
    parser.add_argument("--attention-model-receipt", type=Path, help="validated attention receipt to compare")
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--oracle-workers", type=int, default=8)
    args = parser.parse_args()
    if args.out.exists() or args.export_state_dir.exists():
        parser.error("model receipt and state export must be fresh")
    from tools.profile_looped_model import model_source_identity

    torch.set_num_threads(1)
    _, _, attention = check_fixture(args.attention_fixture, args.attention_receipt, LM)
    _, mlp_receipt, mlp = load_mlp_fixture(args.mlp_fixture, args.mlp_receipt)
    glue_receipt, glue_raw, glue = load_glue(args.glue_fixture, args.glue_receipt)
    rows = mlp_receipt["prefix_rows"]
    abi_raw = (args.phase_dir / "abi.json").read_bytes()
    abi = json.loads(abi_raw)
    names = phase_names()
    if (
        abi.get("schema") != SCHEMA
        or abi.get("layer_type") != "smolvla_vlm_text_layer"
        or abi["phase_names"] != names
        or abi["source_fixture_sha256"] != glue_receipt["fixture_sha256"]
        or abi["source_receipt_sha256"] != sha(glue_raw)
        or abi["component_fixture_sha256"]["mlp"] != mlp_receipt["fixture_sha256"]
        or rows != LM.queries
    ):
        raise ValueError("SmolLM2 layer phase ABI or fixture chain differs")
    programs, images, operation_counts = load_programs(args.phase_dir, args.compiled_dir, args.atlas_source)
    ctx = OracleContext(args.oracle_lib)
    R, dot, pack = ctx.R, ctx.dot, ctx.pack
    oracle = build_oracle(LM, attention, ctx, args.oracle_workers)
    by_name = dict(zip(oracle["names"], oracle["specs"], strict=True))
    attention_out = oracle["layer_words"]  # [m][tile] device attention-half output words
    initial = bytearray(oracle["initial"])
    weight_words = np.broadcast_to(bf16_words_of(glue["post_attention_norm_weight_fp32"][None]), (32, HIDDEN))
    for t in range(PANELS):
        initial[NORM_WEIGHT_BYTE + t * 2048 : NORM_WEIGHT_BYTE + (t + 1) * 2048] = physical(
            weight_words[:, t * 32 : (t + 1) * 32]
        )

    # ---- glue: weighted post_attention_layernorm into the MLP activation slots ----
    activation = np.zeros((M_BLOCKS * 32, PANELS * 32), dtype=np.uint16)
    for m in range(M_BLOCKS):
        out_tiles = [words_tensor(attention_out[m, t]) for t in range(PANELS)]
        inverse = rms_norm(R, out_tiles, LM.one_over_hidden)
        writes = []
        for t in range(PANELS):
            normed = R.mul(R.mul(out_tiles[t], inverse), words_tensor(weight_words[:, t * 32 : (t + 1) * 32]))
            activation[m * 32 : (m + 1) * 32, t * 32 : (t + 1) * 32] = tensor_words(normed)
            writes += [(activation_byte(m, t), physical(normed)), (staged_byte(m, t), physical(out_tiles[t]))]
        by_name[f"post_norm_m{m}"] = PhaseSpec((), tuple(writes), expected_matmuls=0)
    device_activation = words_tensor(activation).float().numpy()
    diagnostics = dict(oracle["diagnostics"])
    diagnostics["post_norm_bf16_words_differing_from_torchao_mlp_activation"] = int(
        np.count_nonzero(activation[:rows, :HIDDEN] != mlp["activation_bf16_words"])
    )
    diagnostics["post_norm_bf16_words_total"] = rows * HIDDEN
    by_name["park_residual"] = PhaseSpec(
        (),
        tuple((activation_byte(m, t), physical(attention_out[m, t])) for m in range(M_BLOCKS) for t in range(PANELS)),
        expected_matmuls=0,
    )

    # ---- MLP on the device activation (same arithmetic as the 444-phase SmolLM2 MLP oracle) ----
    codes = mlp_receipt["scale_codes"]
    act_code, down_code = codes["gate"][0], codes["down"][0]
    gate_weights = tiles_nk(mlp["gate_weight_fp8"], HIDDEN_TILES, PANELS)
    up_weights = tiles_nk(mlp["up_weight_fp8"], HIDDEN_TILES, PANELS)
    down_weights = tiles_nk(mlp["down_weight_fp8"], DOWN_TILES, HIDDEN_TILES)

    def factor(kind: str) -> torch.Tensor:
        return words_tensor(np.full((32, 32), output_scale_bits(codes[kind]), dtype=np.uint16))

    gate_factor, up_factor, down_factor = factor("gate"), factor("up"), factor("down")
    half = torch.tensor(0.5, dtype=torch.bfloat16).expand(32, 32)
    one = torch.tensor(1.0, dtype=torch.bfloat16).expand(32, 32)
    device = {
        name: np.zeros((M_BLOCKS * 32, cols), dtype=np.float32)
        for name, cols in (
            ("gate", INTERMEDIATE),
            ("up", INTERMEDIATE),
            ("product", INTERMEDIATE),
            ("down", DOWN_TILES * 32),
            ("layer", DOWN_TILES * 32),
        )
    }
    down_words = np.zeros((M_BLOCKS, DOWN_TILES, 32, 32), dtype=np.uint16)
    fp8_differing = 0
    for m in range(M_BLOCKS):
        panels = activation[m * 32 : (m + 1) * 32].reshape(32, PANELS, 32).transpose(1, 0, 2)
        activation_fp8 = np.stack([pack(words_tensor(panels[k]), act_code) for k in range(PANELS)])
        valid = min(rows, 32 * (m + 1)) - 32 * m
        rows_fp8 = activation_fp8.transpose(1, 0, 2).reshape(32, -1)
        fp8_differing += int(
            np.count_nonzero(rows_fp8[:valid, :HIDDEN] != mlp["activation_fp8"][32 * m : 32 * m + valid])
        )
        by_name[f"prepack_m{m}_activation"] = PhaseSpec(
            (),
            ((MLP[f"activation_fp8_m{m}"]["byte"], np.ascontiguousarray(activation_fp8).tobytes()),),
            expected_matmuls=0,
        )
        packed = []
        for k in range(HIDDEN_TILES):
            gate = R.mul(dot(activation_fp8, gate_weights[k]), gate_factor)
            up = R.mul(dot(activation_fp8, up_weights[k]), up_factor)
            gh = R.mul(gate, half)
            product = R.mul(R.mul(gh, R.add(one, R.unary("tanh", gh))), up)
            packed.append(pack(product, down_code))
            for name, value in (("gate", gate), ("up", up), ("product", product)):
                device[name][m * 32 : (m + 1) * 32, k * 32 : (k + 1) * 32] = value.float().numpy()
            by_name[f"producer_m{m}_k{k:02d}"] = PhaseSpec(
                (
                    Upload(MLP["gate_weight"]["byte"], gate_weights[k].tobytes()),
                    Upload(MLP["up_weight"]["byte"], up_weights[k].tobytes()),
                ),
                (
                    (MLP["gate_output"]["byte"], physical(gate)),
                    (MLP["up_output"]["byte"], physical(up)),
                    (MLP["product"]["byte"] + k * 2048, physical(product)),
                ),
                expected_matmuls=2 * PANELS,
            )
        stacked = np.ascontiguousarray(np.stack(packed))
        for n in range(DOWN_TILES):
            down = R.mul(dot(stacked, down_weights[n]), down_factor)
            down_words[m, n] = tensor_words(down)
            device["down"][m * 32 : (m + 1) * 32, n * 32 : (n + 1) * 32] = down.float().numpy()
            by_name[f"down_m{m}_n{n:02d}_k{INTERMEDIATE}"] = PhaseSpec(
                (Upload(MLP["down_weight"]["byte"], down_weights[n].tobytes()),),
                ((mlp_output_byte(m, n), physical(down)),),
                expected_matmuls=HIDDEN_TILES,
            )
    diagnostics["mlp_activation_fp8_bytes_differing_from_torchao"] = fp8_differing
    writes = []
    for m in range(M_BLOCKS):
        for n in range(DOWN_TILES):
            total = R.add(words_tensor(attention_out[m, n]), words_tensor(down_words[m, n]))
            device["layer"][m * 32 : (m + 1) * 32, n * 32 : (n + 1) * 32] = total.float().numpy()
            writes.append((layer_output_byte(m, n), physical(total)))
    by_name["mlp_residual"] = PhaseSpec((), tuple(writes), expected_matmuls=0)
    specs = [by_name[name] for name in names]

    args.export_state_dir.mkdir(parents=True)
    runs, exported = replay_parallel(
        workers=args.workers if args.workers > 0 else default_workers(),
        names=names,
        programs=programs,
        images=images,
        operation_counts=operation_counts,
        initial=bytes(initial),
        specs=specs,
        initial_fill=FILL,
        export_dir=args.export_state_dir,
    )
    write_state_manifest(
        args.export_state_dir,
        args.phase_dir,
        args.compiled_dir,
        exported,
        source_fixture_sha256=glue_receipt["fixture_sha256"],
    )
    summary = summarize(runs, images)
    target = summary["target_cycles_sum_excluding_uploads"]
    rows_run = runs[0]
    groups = {}
    for group, ranges in abi["phase_groups"].items():
        selected = [row for start, end in ranges for row in rows_run[start:end]]
        groups[group] = {
            "phases": len(selected),
            "target_cycles": sum(row["target_cycles_dbg1"] for row in selected),
            "instret": sum(row["instret"] for row in selected),
        }
    comparisons = {}
    for tag, path in (("mlp", args.mlp_model_receipt), ("attention", args.attention_model_receipt)):
        if path is None:
            continue
        reference = json.loads(path.read_text())["runs"][0]
        mine = [row for start, end in abi["phase_groups"][tag] for row in rows_run[start:end]]
        comparisons[tag] = {
            "reference_receipt_sha256": sha(path.read_bytes()),
            "same_programs": [r["program_sha256"] for r in mine] == [r["program_sha256"] for r in reference],
            "same_per_phase_dbg1_and_instret": [(r["target_cycles_dbg1"], r["instret"]) for r in mine]
            == [(r["target_cycles_dbg1"], r["instret"]) for r in reference],
        }
    useful = {f"attention_{k}": v for k, v in useful_macs(LM).items()}
    useful |= {
        "mlp_gate": rows * INTERMEDIATE * HIDDEN,
        "mlp_up": rows * INTERMEDIATE * HIDDEN,
        "mlp_down": rows * HIDDEN * INTERMEDIATE,
    }
    mxu1_useful = useful["attention_pv"]
    _, upload_by_category = phase_kind_totals(rows_run)
    valid = (slice(0, rows), slice(0, HIDDEN))
    reference_layer = glue["layer_output_fp32"]
    bf16_floor = np.abs(torch.from_numpy(reference_layer).to(torch.bfloat16).float().numpy() - reference_layer)
    errors = {
        "attention_half": attention_errors(LM, oracle["device"], attention),
        "post_attention_norm": stats(device_activation[valid], glue["post_attention_norm_output_fp32"]),
        "mlp_gate": stats(device["gate"][:rows], mlp["gate_output_fp32"]),
        "mlp_up": stats(device["up"][:rows], mlp["up_output_fp32"]),
        "mlp_product": stats(device["product"][:rows], mlp["product_fp32"]),
        "mlp_down": stats(device["down"][valid], glue["mlp_output_fp32"]),
        "layer_output": stats(device["layer"][valid], reference_layer),
        "layer_output_bf16_representation_floor": {
            "mae": float(bf16_floor.mean()),
            "max_abs": float(bf16_floor.max()),
        },
    }
    result = {
        "schema": MODEL_SCHEMA,
        "layer_type": abi["layer_type"],
        "scope": "prefix_encode_vlm_text_layer0_complete_input_rmsnorm_through_mlp_residual",
        "workload_scope": "diagnostic",
        "diagnostic_kind": "complete_source_layer",
        "quantization_id": QUANTIZATION_ID,
        "source_fixture_sha256": glue_receipt["fixture_sha256"],
        "component_fixture_sha256": abi["component_fixture_sha256"],
        "source_abi_sha256": sha(abi_raw),
        "compiled_manifest_sha256": sha((args.compiled_dir / "manifest.json").read_bytes()),
        "model_source": model_source_identity(args),
        "oracle_library_sha256": sha(args.oracle_lib.read_bytes()),
        "oracle_differential_triples": len(ctx.triples),
        "oracle_components": ORACLE_COMPONENTS,
        "mlp_input": "device post_attention_layernorm output (not the TorchAO activation)",
        "initial_vmem_fill_byte": FILL,
        "initial_image_source_bytes": {
            "residual_input_bf16": M_BLOCKS * PANELS * 2048,
            "input_norm_weight_bf16": PANELS * 2048,
            "post_attention_norm_weight_bf16": PANELS * 2048,
            "rope_tables_bf16": M_BLOCKS * 2 * 2048,
            "mask_bf16": M_BLOCKS * LM.key_tiles * 2048,
        },
        "operation_counts": operation_counts,
        "runs": runs,
        **summary,
        "upload_bytes_between_phases_by_category": upload_by_category,
        "phase_group_totals": groups,
        "component_receipt_comparison": comparisons,
        "source_useful_mac_count": sum(useful.values()),
        "source_useful_mac_breakdown": useful,
        "source_useful_mac_per_target_cycle": sum(useful.values()) / target,
        "peak_basis": "structural_nominal",
        "nominal_mxu0_mac_per_cycle": 1024,
        "nominal_mxu1_mac_per_cycle": 1024,
        "source_useful_mxu0_peak_fraction": (sum(useful.values()) - mxu1_useful) / (1024 * target),
        "source_useful_mxu1_peak_fraction": mxu1_useful / (1024 * target),
        "host_numerical_intermediate_bytes": 0,
        "layer_output_sha256": sha(b"".join(value for _, value in specs[-1].writes)),
        "torchao_fp32_error": errors,
        "diagnostics": diagnostics,
        "mxu0_operand_bytes_outside_conservative_set": ctx.admission,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "phases": len(names),
                "target_cycles": target,
                "instret": summary["instret_sum"],
                "groups": groups,
                "comparisons": comparisons,
                "max_program_bytes": summary["max_program_bytes"],
                "upload_bytes": summary["immutable_upload_bytes_between_phases"],
                "useful_macs": sum(useful.values()),
                "mxu0_fraction": result["source_useful_mxu0_peak_fraction"],
                "post_norm_word_mismatch": diagnostics["post_norm_bf16_words_differing_from_torchao_mlp_activation"],
                "layer_output_mae": errors["layer_output"]["mae"],
            }
        )
    )


if __name__ == "__main__":
    main()
