#!/usr/bin/env python3
"""Replay the complete 259-phase TorchAO-chain expert layer 0 as one VMEM chain.

The attention-half oracle (``build_oracle``) predicts the first 80 phases. The
glue oracle runs post_attention_layernorm on the device attention-half output,
the MLP oracle (the same ordered MXU0 FP8 FMA library and RTL BF16 numerics as
the 176-phase MLP receipt) runs on that device activation instead of the
TorchAO one, and the final phase adds the attention-half copy to the down
output. Two randomized-architectural replays must equal the predicted full
1 MiB VMEM after every phase.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from generate_expert_connected_k32 import G_BASE, G_OUT_BASE, S_OUT_BASE, U_BASE, U_OUT_BASE
from generate_quantized_chain_attention_layer_phases import EXPERT, QUANTIZATION_ID, SCHEMA, check_fixture, sha
from generate_quantized_chain_expert_layer_phases import (
    GLUE_SCHEMA,
    layer_output_byte,
    phase_names,
    saved_byte,
)
from generate_quantized_chain_mlp_layer_phases import (
    ACTIVATION_BYTE,
    CACHE_BYTE,
    DOWN_TILES,
    HIDDEN_TILES,
    M_BLOCKS,
    OUTPUT_BYTE,
    PANELS,
)
from generate_quantized_chain_mlp_phases import SCALE_BITS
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
    build_oracle,
    phase_kind_totals,
    physical,
    rms_norm,
    stats,
    tensor_words,
    useful_macs,
    words_tensor,
)

ROWS, HIDDEN, INTERMEDIATE = 50, 720, 2048
MLP_SCHEMA = "smolvla.atlas_quantized_chain_expert_mlp_fixture.v1"


def load_fixture(path: Path, receipt_path: Path, schema: str) -> tuple[dict, bytes, dict[str, np.ndarray]]:
    raw = receipt_path.read_bytes()
    receipt = json.loads(raw)
    if receipt.get("schema") != schema or sha(path.read_bytes()) != receipt["fixture_sha256"]:
        raise ValueError(f"{path} differs from its receipt")
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    for name, value in arrays.items():
        if sha(np.ascontiguousarray(value).tobytes()) != receipt["arrays"][name]["sha256"]:
            raise ValueError(f"{path} array changed: {name}")
    return receipt, raw, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("attention-fixture", "attention-receipt", "mlp-fixture", "mlp-receipt", "glue-fixture"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("glue-receipt", "phase-dir", "compiled-dir", "atlas-source", "model-root", "model-git-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("oracle-lib", "out", "export-state-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mlp-model-receipt", type=Path, help="validated 176-phase MLP receipt to compare cycles")
    parser.add_argument("--attention-model-receipt", type=Path, help="validated attention receipt to compare")
    parser.add_argument("--model-revision", default="74982e7c68bd28ba6505b4df37290f198102ccce")
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--oracle-workers", type=int, default=8)
    args = parser.parse_args()
    if args.out.exists() or args.export_state_dir.exists():
        parser.error("model receipt and state export must be fresh")
    from tools.profile_looped_model import model_source_identity

    torch.set_num_threads(1)
    _, _, attention = check_fixture(args.attention_fixture, args.attention_receipt, EXPERT)
    mlp_receipt, _, mlp = load_fixture(args.mlp_fixture, args.mlp_receipt, MLP_SCHEMA)
    glue_receipt, glue_raw, glue = load_fixture(args.glue_fixture, args.glue_receipt, GLUE_SCHEMA)
    abi_raw = (args.phase_dir / "abi.json").read_bytes()
    abi = json.loads(abi_raw)
    names = phase_names()
    if (
        abi.get("schema") != SCHEMA
        or abi.get("layer_type") != "smolvla_action_expert_layer"
        or abi["phase_names"] != names
        or abi["source_fixture_sha256"] != glue_receipt["fixture_sha256"]
        or abi["source_receipt_sha256"] != sha(glue_raw)
        or abi["component_fixture_sha256"]["mlp"] != mlp_receipt["fixture_sha256"]
        or not np.all(glue["post_attention_norm_weight_fp32"] == 1.0)
    ):
        raise ValueError("expert layer phase ABI or fixture chain differs")
    programs, images, operation_counts = load_programs(args.phase_dir, args.compiled_dir, args.atlas_source)
    ctx = OracleContext(args.oracle_lib)
    R, dot, pack = ctx.R, ctx.dot, ctx.pack
    oracle = build_oracle(EXPERT, attention, ctx, args.oracle_workers)
    specs = list(oracle["specs"])
    attention_out = oracle["layer_words"]  # [m][tile] device attention-half output words

    # ---- glue: post_attention_layernorm into the MLP activation slots ----
    activation = np.zeros((M_BLOCKS * 32, PANELS * 32), dtype=np.uint16)
    for m in range(M_BLOCKS):
        out_tiles = [words_tensor(attention_out[m, t]) for t in range(PANELS)]
        inverse = rms_norm(R, out_tiles, EXPERT.one_over_hidden)
        writes = []
        for t in range(PANELS):
            normed = R.mul(out_tiles[t], inverse)
            activation[m * 32 : (m + 1) * 32, t * 32 : (t + 1) * 32] = tensor_words(normed)
            writes.append((ACTIVATION_BYTE[m] + t * 2048, physical(normed)))
            writes.append((saved_byte(m, t), physical(out_tiles[t])))
        specs.append(PhaseSpec((), tuple(sorted(writes)), expected_matmuls=0))
    device_activation = words_tensor(activation).float().numpy()
    torchao_activation = mlp["activation_bf16_words"]
    diagnostics = dict(oracle["diagnostics"])
    diagnostics["post_norm_bf16_words_differing_from_torchao_mlp_activation"] = int(
        np.count_nonzero(activation[:ROWS, :HIDDEN] != torchao_activation)
    )
    diagnostics["post_norm_bf16_words_total"] = ROWS * HIDDEN

    # ---- MLP on the device activation (same arithmetic as the 176-phase MLP oracle) ----
    gate_weights = np.ascontiguousarray(
        np.pad(mlp["gate_weight_fp8"], ((0, 0), (0, 16))).reshape(64, 32, 23, 32).transpose(0, 2, 1, 3)
    )
    up_weights = np.ascontiguousarray(
        np.pad(mlp["up_weight_fp8"], ((0, 0), (0, 16))).reshape(64, 32, 23, 32).transpose(0, 2, 1, 3)
    )
    down_padded = np.pad(mlp["down_weight_fp8"], ((0, DOWN_TILES * 32 - HIDDEN), (0, 0)))
    down_weights = [
        np.ascontiguousarray(down_padded[n * 32 : (n + 1) * 32].reshape(32, 64, 32).transpose(1, 0, 2))
        for n in range(DOWN_TILES)
    ]
    factor = torch.tensor(2.0**-18, dtype=torch.bfloat16).expand(32, 32)
    if SCALE_BITS != (127 - 18) << 7:
        raise ValueError("MLP output scale differs")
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
    fp8_differing = 0
    mlp_specs: dict[str, PhaseSpec] = {}
    down_words = np.zeros((M_BLOCKS, DOWN_TILES, 32, 32), dtype=np.uint16)
    for m in range(M_BLOCKS):
        panels = activation[m * 32 : (m + 1) * 32].reshape(32, PANELS, 32).transpose(1, 0, 2)
        activation_fp8 = np.stack([pack(words_tensor(panels[k]), 121) for k in range(PANELS)])
        captured = np.zeros((32, PANELS * 32), dtype=np.uint8)
        valid = min(ROWS, 32 * (m + 1)) - 32 * m
        captured[:valid, :HIDDEN] = mlp["activation_fp8"][32 * m : 32 * m + valid]
        rows_fp8 = activation_fp8.transpose(1, 0, 2).reshape(32, -1)
        fp8_differing += int(np.count_nonzero(rows_fp8[:valid, :HIDDEN] != captured[:valid, :HIDDEN]))
        mlp_specs[f"prepack_m{m}_activation"] = PhaseSpec(
            (), ((CACHE_BYTE[m], np.ascontiguousarray(activation_fp8).tobytes()),), expected_matmuls=0
        )
        packed = []
        for k in range(HIDDEN_TILES):
            gate = R.mul(dot(activation_fp8, gate_weights[k]), factor)
            up = R.mul(dot(activation_fp8, up_weights[k]), factor)
            gh = R.mul(gate, half)
            product = R.mul(R.mul(gh, R.add(one, R.unary("tanh", gh))), up)
            packed.append(pack(product, 121))
            for name, value in (("gate", gate), ("up", up), ("product", product)):
                device[name][m * 32 : (m + 1) * 32, k * 32 : (k + 1) * 32] = value.float().numpy()
            mlp_specs[f"producer_m{m}_k{k:02d}"] = PhaseSpec(
                (
                    Upload(G_BASE * 4, b"".join(gate_weights[k, p].tobytes() for p in range(PANELS))),
                    Upload(U_BASE * 4, b"".join(up_weights[k, p].tobytes() for p in range(PANELS))),
                ),
                (
                    (G_OUT_BASE * 4, physical(gate)),
                    (U_OUT_BASE * 4, physical(up)),
                    (S_OUT_BASE * 4 + k * 2048, physical(product)),
                ),
                expected_matmuls=2 * PANELS,
            )
        stacked = np.ascontiguousarray(np.stack(packed))
        for n in range(DOWN_TILES):
            down = R.mul(dot(stacked, down_weights[n]), factor)
            down_words[m, n] = tensor_words(down)
            device["down"][m * 32 : (m + 1) * 32, n * 32 : (n + 1) * 32] = down.float().numpy()
            mlp_specs[f"down_m{m}_n{n:02d}_k2048"] = PhaseSpec(
                (Upload(ACTIVATION_BYTE[0], down_weights[n].tobytes()),),
                ((OUTPUT_BYTE[m] + n * 2048, physical(down)),),
                expected_matmuls=HIDDEN_TILES,
            )
    diagnostics["mlp_activation_fp8_bytes_differing_from_torchao"] = fp8_differing
    specs += [mlp_specs[name] for name in names[len(specs) : len(names) - 1]]

    # ---- glue: MLP residual ----
    writes = []
    for m in range(M_BLOCKS):
        for n in range(DOWN_TILES):
            total = R.add(words_tensor(attention_out[m, n]), words_tensor(down_words[m, n]))
            device["layer"][m * 32 : (m + 1) * 32, n * 32 : (n + 1) * 32] = total.float().numpy()
            writes.append((layer_output_byte(m, n), physical(total)))
    specs.append(PhaseSpec((), tuple(writes), expected_matmuls=0))
    if len(specs) != len(names):
        raise AssertionError("phase specs differ from the composed ABI")

    args.export_state_dir.mkdir(parents=True)
    runs, exported = replay_parallel(
        workers=args.workers if args.workers > 0 else default_workers(),
        names=names,
        programs=programs,
        images=images,
        operation_counts=operation_counts,
        initial=oracle["initial"],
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
    rows = runs[0]
    groups = {}
    for group, (start, end) in abi["phase_groups"].items():
        groups[group] = {
            "phases": end - start,
            "target_cycles": sum(row["target_cycles_dbg1"] for row in rows[start:end]),
            "instret": sum(row["instret"] for row in rows[start:end]),
        }
    comparisons = {}
    for tag, path in (("mlp", args.mlp_model_receipt), ("attention", args.attention_model_receipt)):
        if path is None:
            continue
        reference = json.loads(path.read_text())["runs"][0]
        start, end = abi["phase_groups"][tag]
        mine = rows[start:end]
        comparisons[tag] = {
            "reference_receipt_sha256": sha(path.read_bytes()),
            "same_programs": [r["program_sha256"] for r in mine] == [r["program_sha256"] for r in reference],
            "same_per_phase_dbg1_and_instret": [(r["target_cycles_dbg1"], r["instret"]) for r in mine]
            == [(r["target_cycles_dbg1"], r["instret"]) for r in reference],
        }
    useful = {f"attention_{k}": v for k, v in useful_macs(EXPERT).items()}
    useful |= {
        "mlp_gate": ROWS * INTERMEDIATE * HIDDEN,
        "mlp_up": ROWS * INTERMEDIATE * HIDDEN,
        "mlp_down": ROWS * HIDDEN * INTERMEDIATE,
    }
    mxu1_useful = useful["attention_pv"]
    _, upload_by_category = phase_kind_totals(rows)
    valid = (slice(0, ROWS), slice(0, HIDDEN))
    errors = {
        "attention_half": attention_errors(EXPERT, oracle["device"], attention),
        "post_attention_norm": stats(device_activation[valid], glue["post_attention_norm_output_fp32"]),
        "mlp_gate": stats(device["gate"][:ROWS], mlp["gate_output_fp32"]),
        "mlp_up": stats(device["up"][:ROWS], mlp["up_output_fp32"]),
        "mlp_product": stats(device["product"][:ROWS], mlp["product_fp32"]),
        "mlp_down": stats(device["down"][valid], glue["mlp_output_fp32"]),
        "layer_output": stats(device["layer"][valid], glue["layer_output_fp32"]),
    }
    result = {
        "schema": MODEL_SCHEMA,
        "layer_type": abi["layer_type"],
        "scope": "first_flow_step_expert_layer0_complete_input_rmsnorm_through_mlp_residual",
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
