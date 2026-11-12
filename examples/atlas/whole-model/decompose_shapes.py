#!/usr/bin/env python3
"""Source-derived Atlas shape demand for Gemma 2 2B and pi0.5.

This is a structural demand model, not a torch.export trace or a kernel result.
It deliberately leaves costs unknown for operations without a sound formula.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

SPEC = Path(__file__).with_name("shape_contracts.json")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_sources(spec: dict, model2mlir: Path) -> None:
    for name, expected in spec["model2mlir_sources"].items():
        actual = _digest(model2mlir / name)
        if actual != expected:
            raise ValueError(f"model2mlir source changed: {name}: {actual} != {expected}")


def _row(
    family: str,
    phase: str,
    role: str,
    count: int,
    geometry: dict,
    *,
    flops: int | None,
    source_bytes: int | None,
    note: str = "",
    source_dtype: str = "f32",
) -> dict:
    if count <= 0:
        raise ValueError("operation count must be positive")
    return dict(
        family=family,
        phase=phase,
        role=role,
        calls=count,
        geometry=geometry,
        source_dtype=source_dtype,
        proposed_device_numeric_contract=(
            "e4m3_data_e8m0_scale_bf16_output" if family in {"gemm", "conv_patch", "attention"} else None
        ),
        flops=flops,
        source_logical_bytes=source_bytes,
        note=note,
    )


def _gemm(phase: str, role: str, count: int, m: int, n: int, k: int) -> dict:
    # Source loaders use float32. Bytes count A+B+C per call, including repeated
    # weight reads; this is a logical tensor extent, not measured DRAM traffic.
    return _row(
        "gemm",
        phase,
        role,
        count,
        dict(M=m, N=n, K=k),
        flops=count * 2 * m * n * k,
        source_bytes=count * 4 * (m * k + k * n + m * n),
    )


def _attention(
    phase: str, role: str, count: int, q: int, kv: int, heads: int, kv_heads: int, d: int, mask: str
) -> dict:
    geometry = dict(query_tokens=q, key_tokens=kv, query_heads=heads, kv_heads=kv_heads, head_dim=d, mask=mask)
    # QK and PV matmul FLOPs only. Softmax, masking, RoPE, and softcap appear
    # separately with unknown work; fused-kernel costs must not claim them as zero.
    return _row(
        "attention",
        phase,
        role,
        count,
        geometry,
        flops=count * 4 * heads * q * kv * d,
        source_bytes=count * 4 * (2 * heads * q * d + 2 * kv_heads * kv * d),
        note="matmul FLOPs and Q/K/V/output logical bytes only",
    )


def _opaque(family: str, phase: str, role: str, count: int, **geometry: int | str) -> dict:
    source_dtype = {
        "embedding_lookup": "i64_indices_f32_table",
        "attention_mask": "bool_to_f32",
        "prefix_mask": "bool",
        "preprocess": "mixed_host_inputs",
    }.get(family, "f32")
    return _row(
        family,
        phase,
        role,
        count,
        geometry,
        flops=None,
        source_bytes=None,
        note="work and traffic require export or an admitted formula",
        source_dtype=source_dtype,
    )


def _gemma(spec: dict) -> list[dict]:
    c = spec["gemma2_2b"]
    h, f, d = c["hidden"], c["ffn"], c["head_dim"]
    nq, nk, layers = c["query_heads"], c["kv_heads"], c["layers"]
    rows: list[dict] = []
    for phase, m, repeat, kv in (
        ("gemma/prefill", c["prefill_tokens"], 1, c["prefill_tokens"]),
        ("gemma/decode", 1, c["decode_steps"], c["prefill_tokens"] + c["decode_steps"]),
    ):
        total = layers * repeat
        rows += [
            _opaque("embedding_lookup", phase, "token embedding", repeat, tokens=m, vocab=c["vocab"], width=h),
            _opaque("embed_scale", phase, "Gemma scale", repeat, tokens=m, width=h),
        ]
        for role, n, k in (
            ("q_proj", nq * d, h),
            ("k_proj", nk * d, h),
            ("v_proj", nk * d, h),
            ("o_proj", h, nq * d),
            ("gate_proj", f, h),
            ("up_proj", f, h),
            ("down_proj", h, f),
        ):
            rows.append(_gemm(phase, role, total, m, n, k))
        for mask in ("sliding_window_4096", "causal_global"):
            rows.append(_attention(phase, mask, layers // 2 * repeat, m, kv, nq, nk, d, mask))
        rows += [
            _opaque("rmsnorm", phase, "four Gemma2 norms per layer", 4 * total, tokens=m, width=h),
            _opaque("rope", phase, "query/key rotary", total, tokens=m, query_heads=nq, kv_heads=nk, head_dim=d),
            _opaque("gelu_tanh_gate", phase, "GeGLU", total, tokens=m, width=f),
            _opaque("softcap", phase, "attention logits", total, query_tokens=m, key_tokens=kv),
            _opaque("residual_add", phase, "two per layer", 2 * total, tokens=m, width=h),
            _opaque("attention_mask", phase, "causal/sliding mask", total, query_tokens=m, key_tokens=kv),
            _opaque("rmsnorm", phase, "final norm", repeat, tokens=m, width=h),
            _gemm(phase, "lm_head", repeat, m, c["vocab"], h),
            _opaque("softcap", phase, "final logits", repeat, tokens=m, vocab=c["vocab"]),
        ]
        if phase == "gemma/decode":
            rows.append(
                _opaque(
                    "kv_cache_update", phase, "functional static cache", total, capacity=kv, kv_heads=nk, head_dim=d
                )
            )
    return rows


def _pi05(spec: dict) -> list[dict]:
    c = spec["pi05"]
    images, patches, tokens, steps = c["images"], c["patches_per_image"], c["text_tokens"], c["steps"]
    vision = c["vision"]
    vlm = c["vlm"]
    expert = c["expert"]
    prefix = images * patches + tokens
    action = c["action_horizon"]
    rows = [
        _row(
            "conv_patch",
            "pi05/prefix",
            "SigLIP patch embed",
            images,
            dict(
                batch=1,
                input_channels=3,
                input_height=224,
                input_width=224,
                output_channels=vision["width"],
                kernel=[14, 14],
                stride=[14, 14],
                output_height=16,
                output_width=16,
            ),
            flops=images * 2 * patches * vision["width"] * 3 * 14 * 14,
            source_bytes=images * 4 * (3 * 224 * 224 + vision["width"] * 3 * 14 * 14 + patches * vision["width"]),
        ),
        _opaque("position_embedding", "pi05/prefix", "vision", images, tokens=patches, width=vision["width"]),
        _opaque("embedding_lookup", "pi05/prefix", "language", 1, tokens=tokens, vocab=c["vocab"], width=vlm["width"]),
        _opaque("prefix_mask", "pi05/prefix", "image+language", 1, tokens=prefix),
    ]
    # Three images use the same SigLIP weights but run as three invocations.
    vcount = images * vision["layers"]
    for role, n, k in (
        ("q_proj", vision["width"], vision["width"]),
        ("k_proj", vision["width"], vision["width"]),
        ("v_proj", vision["width"], vision["width"]),
        ("o_proj", vision["width"], vision["width"]),
        ("ffn_up", vision["ffn"], vision["width"]),
        ("ffn_down", vision["width"], vision["ffn"]),
    ):
        rows.append(_gemm("pi05/prefix", "vision_" + role, vcount, patches, n, k))
    rows += [
        _attention(
            "pi05/prefix",
            "vision_self",
            vcount,
            patches,
            patches,
            vision["heads"],
            vision["heads"],
            vision["width"] // vision["heads"],
            "full",
        ),
        _opaque("layernorm", "pi05/prefix", "SigLIP two per block", 2 * vcount, tokens=patches, width=vision["width"]),
        _opaque("gelu", "pi05/prefix", "SigLIP MLP", vcount, tokens=patches, width=vision["ffn"]),
        _gemm("pi05/prefix", "vision_projector", images, patches, vlm["width"], vision["width"]),
    ]
    for phase, block, m, kv, repeats in (
        ("pi05/prefix", vlm, prefix, prefix, 1),
        ("pi05/denoise_step", expert, action, prefix + action, steps),
    ):
        count = block["layers"] * repeats
        width, ffn, heads, kv_heads, d = (block[x] for x in ("width", "ffn", "heads", "kv_heads", "head_dim"))
        for role, n, k in (
            ("q_proj", heads * d, width),
            ("k_proj", kv_heads * d, width),
            ("v_proj", kv_heads * d, width),
            ("o_proj", width, heads * d),
            ("gate_proj", ffn, width),
            ("up_proj", ffn, width),
            ("down_proj", width, ffn),
        ):
            rows.append(_gemm(phase, role, count, m, n, k))
        rows += [
            _attention(
                phase,
                "GQA",
                count,
                m,
                kv,
                heads,
                kv_heads,
                d,
                "prefix_full" if phase == "pi05/prefix" else "prefix_cache+action_block",
            ),
            _opaque(
                "rope", phase, "query/key rotary", count, tokens=m, query_heads=heads, kv_heads=kv_heads, head_dim=d
            ),
            _opaque("gelu_tanh_gate", phase, "GeGLU", count, tokens=m, width=ffn),
            _opaque("residual_add", phase, "two per block", 2 * count, tokens=m, width=width),
            _opaque("rmsnorm", phase, "two per block plus final", 2 * count + repeats, tokens=m, width=width),
        ]
        if phase == "pi05/denoise_step":
            rows += [
                _gemm(phase, "adaRMS_modulation", 2 * count + repeats, 1, 3 * width, width),
                _opaque(
                    "kv_cache_read",
                    phase,
                    "prefix per expert layer",
                    count,
                    prefix_tokens=prefix,
                    kv_heads=kv_heads,
                    head_dim=d,
                ),
                _opaque("attention_mask", phase, "prefix+action", count, query_tokens=m, key_tokens=kv),
                _opaque(
                    "euler_update",
                    phase,
                    "host action update",
                    repeats,
                    action_tokens=action,
                    action_dim=c["action_dim"],
                ),
            ]
    rows += [
        _gemm("pi05/denoise_step", "action_in_proj", steps, action, expert["width"], c["action_dim"]),
        _gemm("pi05/denoise_step", "time_mlp_in", steps, 1, expert["width"], expert["width"]),
        _gemm("pi05/denoise_step", "time_mlp_out", steps, 1, expert["width"], expert["width"]),
        _gemm("pi05/denoise_step", "action_out_proj", steps, action, c["action_dim"], expert["width"]),
        _opaque("time_embedding", "pi05/denoise_step", "sinusoidal", steps, width=expert["width"]),
        _opaque("preprocess", "pi05/host", "images, masks, tokens, state", 1),
    ]
    return rows


def build(spec: dict) -> dict:
    rows = _gemma(spec) + _pi05(spec)
    for row in rows:
        family = row["family"]
        geometry = row["geometry"]
        if family == "attention" and geometry["head_dim"] != 64:
            row["kernel_library_coverage"] = "known_no_variant:attention_head_dim_64_only"
        elif family == "rmsnorm" and geometry["width"] != 2048:
            row["kernel_library_coverage"] = "known_no_variant:rmsnorm_width_2048_only"
        elif family in {"embedding_lookup", "position_embedding"}:
            row["kernel_library_coverage"] = "no_standalone_family:host_or_fusion"
        elif family in {
            "preprocess",
            "euler_update",
            "prefix_mask",
            "attention_mask",
            "kv_cache_update",
            "kv_cache_read",
        }:
            row["kernel_library_coverage"] = "host_or_fusion_review"
        else:
            row["kernel_library_coverage"] = "shape_unverified"
    groups: dict[str, dict] = {}
    for row in rows:
        key = json.dumps({k: row[k] for k in ("family", "phase", "role", "geometry")}, sort_keys=True)
        if key in groups:
            raise ValueError(f"duplicate generated shape signature: {key}")
        groups[key] = row
    by_phase: dict[str, dict] = defaultdict(lambda: dict(calls=0, known_flops=0, unknown_cost_calls=0))
    for row in rows:
        phase = by_phase[row["phase"]]
        phase["calls"] += row["calls"]
        if row["flops"] is None:
            phase["unknown_cost_calls"] += row["calls"]
        else:
            phase["known_flops"] += row["flops"]
    return {
        "schema": "merlin.atlas_shape_demand.v1",
        "evidence": "source_derived_not_exported",
        "sources": spec["sources"],
        "assumptions": spec["assumptions"],
        "phases": dict(sorted(by_phase.items())),
        "rows": sorted(rows, key=lambda row: (row["phase"], row["family"], row["role"])),
    }


def render(data: dict) -> str:
    lines = [
        "# Atlas full-model structural shape demand",
        "",
        f"Shape contract SHA-256: `{data.get('source_contract_sha256', 'in-memory spec')}`",
        "",
        "Derived from pinned source and configuration; no model export or kernel run is claimed.",
        "FLOPs cover listed GEMM, convolution, and attention matmul work only. Bytes are",
        "float32 logical tensor extents per call (A+B+C or Q+K+V+output), not DRAM traffic.",
        "Unknown costs remain unknown and are excluded from the phase lower bounds.",
        "",
        "| Phase | Family | Role | Calls | Geometry | Known FLOPs | Source logical bytes | Kernel library coverage |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for row in data["rows"]:
        geometry = ", ".join(f"{k}={v}" for k, v in row["geometry"].items())
        flops = "unknown" if row["flops"] is None else f"{row['flops']:,}"
        memory = "unknown" if row["source_logical_bytes"] is None else f"{row['source_logical_bytes']:,}"
        lines.append(
            f"| {row['phase']} | {row['family']} | {row['role']} | {row['calls']} | "
            f"{geometry} | {flops} | {memory} | {row['kernel_library_coverage']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model2mlir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(SPEC.read_text())
    _validate_sources(spec, args.model2mlir)
    data = build(spec)
    data["source_contract_sha256"] = _digest(SPEC)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "shape-demand.json").write_text(json.dumps(data, indent=2) + "\n")
    (args.out_dir / "shape-demand.md").write_text(render(data))
    print(f"wrote {len(data['rows'])} distinct shape signatures to {args.out_dir}")


if __name__ == "__main__":
    main()
