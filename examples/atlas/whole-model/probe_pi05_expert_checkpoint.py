#!/usr/bin/env python3
"""Run one pi0.5 PyTorch expert layer with public checkpoint weights.

Layer inputs and prefix KV are seeded synthetic tensors. This checks the
JAX-to-PyTorch weight layout and source execution, not Atlas accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch
from ablate_operand_scales import sweep_scales
from probe_pi05_weight_quant import MANIFEST, NPU_REVISION, NPU_SHA256, SPEC, _metrics, _scale_code, _sha

CONVERTER_SHA256 = "62980fda1a1b1a09167d413232a2a9295db8370e52b58a70cfba52ef5d88c440"


def _verified_sources(args: argparse.Namespace) -> dict:
    manifest = json.loads(MANIFEST.read_text())
    receipt = json.loads(args.checkpoint_receipt.read_text())
    if (
        receipt["source_manifest_sha256"] != _sha(MANIFEST)
        or not receipt["complete"]
        or set(receipt["verified_objects"]) != {row["name"] for row in manifest["objects"]}
        or receipt["verified_bytes"] != sum(int(row["size"]) for row in manifest["objects"])
    ):
        raise ValueError("complete generation-pinned checkpoint receipt required")
    spec = json.loads(SPEC.read_text())
    for relative, expected in spec["openpi_source_sha256"].items():
        if _sha(args.openpi_source / "src/openpi" / relative) != expected:
            raise ValueError(f"OpenPI source differs from pinned contract: {relative}")
    if _sha(args.openpi_source / "examples/convert_jax_model_to_pytorch.py") != CONVERTER_SHA256:
        raise ValueError("OpenPI JAX-to-PyTorch converter differs from pinned source")
    if importlib.metadata.version("transformers") != spec["sources"]["transformers_pinned_version"]:
        raise ValueError("Transformers version differs from pinned source contract")
    installed = Path(find_spec("transformers").origin).parent
    prefix = "models_pytorch/transformers_replace/"
    for relative, expected in spec["openpi_source_sha256"].items():
        if relative.startswith(prefix) and _sha(installed / relative.removeprefix(prefix)) != expected:
            raise ValueError(f"installed Transformers replacement differs from pinned OpenPI: {relative}")
    for relative, expected in NPU_SHA256.items():
        if _sha(args.npu_model_source / relative) != expected:
            raise ValueError(f"npu_model source differs from pinned revision: {relative}")
    return spec


def _weight_map(params: dict) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    layers = params["PaliGemma"]["llm"]["layers"]
    attn = layers["attn"]
    mlp = layers["mlp_1"]
    q = np.asarray(attn["q_einsum_1"]["w"][0])
    kv = np.asarray(attn["kv_einsum_1"]["w"][0])
    o = np.asarray(attn["attn_vec_einsum_1"]["w"][0])
    gating = np.asarray(mlp["gating_einsum"][0])
    down = np.asarray(mlp["linear"][0])
    pre = layers["pre_attention_norm_1"]["Dense_0"]
    post = layers["pre_ffw_norm_1"]["Dense_0"]
    mapped = {
        "self_attn.q_proj.weight": q.transpose(0, 2, 1).reshape(2048, 1024),
        "self_attn.k_proj.weight": kv[0, 0].T,
        "self_attn.v_proj.weight": kv[1, 0].T,
        "self_attn.o_proj.weight": o.reshape(2048, 1024).T,
        "mlp.gate_proj.weight": gating[0].T,
        "mlp.up_proj.weight": gating[1].T,
        "mlp.down_proj.weight": down.T,
        "input_layernorm.dense.weight": np.asarray(pre["kernel"][0]).T,
        "input_layernorm.dense.bias": np.asarray(pre["bias"][0]),
        "post_attention_layernorm.dense.weight": np.asarray(post["kernel"][0]).T,
        "post_attention_layernorm.dense.bias": np.asarray(post["bias"][0]),
    }
    sources = {"q": q, "kv": kv, "o": o, "gating": gating, "down": down}
    return mapped, sources


def _layout_checks(mapped: dict[str, np.ndarray], source: dict[str, np.ndarray]) -> dict[str, float]:
    rng = np.random.default_rng(17)
    x = rng.standard_normal((3, 1024), dtype=np.float32)
    heads = rng.standard_normal((3, 8, 256), dtype=np.float32)
    mid = rng.standard_normal((3, 4096), dtype=np.float32)
    checks = {
        "q": (x @ mapped["self_attn.q_proj.weight"].T, np.einsum("bd,ndh->bnh", x, source["q"]).reshape(3, 2048)),
        "k": (x @ mapped["self_attn.k_proj.weight"].T, np.einsum("bd,kdh->bkh", x, source["kv"][0]).reshape(3, 256)),
        "v": (x @ mapped["self_attn.v_proj.weight"].T, np.einsum("bd,kdh->bkh", x, source["kv"][1]).reshape(3, 256)),
        "o": (
            heads.reshape(3, 2048) @ mapped["self_attn.o_proj.weight"].T,
            np.einsum("bnh,nhd->bd", heads, source["o"]),
        ),
        "gate": (x @ mapped["mlp.gate_proj.weight"].T, x @ source["gating"][0]),
        "up": (x @ mapped["mlp.up_proj.weight"].T, x @ source["gating"][1]),
        "down": (mid @ mapped["mlp.down_proj.weight"].T, mid @ source["down"]),
    }
    result = {}
    for name, (actual, expected) in checks.items():
        error = float(np.max(np.abs(actual - expected)))
        if not np.allclose(actual, expected, rtol=2e-5, atol=2e-4):
            raise ValueError(f"{name} JAX/PyTorch layout check failed: {error}")
        result[name] = error
    return result


def _stage_application_fixture(
    application_c: Path,
    fixture_out: Path,
    mapped: dict[str, np.ndarray],
    rotary: torch.nn.Module,
    dynamic_inputs: tuple[torch.Tensor, ...],
    output: torch.Tensor,
) -> dict:
    application = json.loads(application_c.read_text())
    names = (
        "input_layernorm.dense.weight",
        "input_layernorm.dense.bias",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "post_attention_layernorm.dense.weight",
        "post_attention_layernorm.dense.bias",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "rotary.inv_freq",
        "hidden",
        "mask",
        "positions",
        "prefix_key",
        "prefix_value",
        "condition",
    )
    values = (
        tuple(mapped[name] for name in names[:11])
        + (rotary.inv_freq.numpy(),)
        + tuple(tensor.numpy() for tensor in dynamic_inputs)
    )
    if len(application["inputs"]) != len(names) or len(application["input_types"]) != len(names):
        raise ValueError("compiled application input arity differs from source layer")
    records = []
    for index, (name, value, compiled_name, spec) in enumerate(
        zip(names, values, application["inputs"], application["input_types"], strict=True)
    ):
        array = np.ascontiguousarray(value)
        dtype = "i64" if array.dtype == np.int64 else "f32" if array.dtype == np.float32 else None
        if compiled_name != f"arg{index}" or spec["shape"] != list(array.shape) or spec["dtype"] != dtype:
            raise ValueError(f"compiled application arg{index} differs: {name}")
        payload = array.tobytes()
        records.append(
            {
                "index": index,
                "compiled_name": compiled_name,
                "source_name": name,
                "shape": list(array.shape),
                "dtype": dtype,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "filename": f"arg{index:02d}.bin",
                "payload": payload,
            }
        )
    if (
        len(application["outputs"]) != 1
        or application["output_types"][0]["shape"] != list(output.shape)
        or application["output_types"][0]["dtype"] != "f32"
    ):
        raise ValueError("compiled application output shape differs from source layer")
    fixture_out.mkdir(parents=True, exist_ok=False)
    for record in records:
        (fixture_out / record["filename"]).write_bytes(record.pop("payload"))
    output_bytes = output.contiguous().numpy().tobytes()
    (fixture_out / "source-output-f32.bin").write_bytes(output_bytes)
    manifest = {
        "schema": "merlin.atlas_pi05_expert_application_input_fixture.v1",
        "application_c_sha256": _sha(application_c),
        "source_output_sha256": hashlib.sha256(output_bytes).hexdigest(),
        "source_output_shape": list(output.shape),
        "inputs": records,
        "atlas_execution": False,
    }
    manifest_path = fixture_out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {
        "manifest_sha256": _sha(manifest_path),
        "application_c_sha256": _sha(application_c),
        "input_count": len(records),
        "input_bytes": sum(item["bytes"] for item in records),
        "source_output_sha256": manifest["source_output_sha256"],
        "atlas_execution": False,
    }


def _stage_projection_fixture(
    destination: Path,
    report_bytes: bytes,
    application_fixture: dict,
    captures: dict[str, torch.Tensor],
    source_outputs: dict[str, torch.Tensor],
    projection_names: tuple[str, ...],
) -> None:
    if application_fixture is None:
        raise ValueError("projection fixture requires compiled application fixture")
    destination.mkdir(parents=True, exist_ok=False)
    rows = {}
    for name in projection_names:
        stem = name.replace(".", "-")
        activation = np.ascontiguousarray(captures[name].float().reshape(-1, captures[name].shape[-1]).numpy())
        source_output = np.ascontiguousarray(source_outputs[name].numpy())
        files = {}
        for kind, array in (("activation", activation), ("source-output", source_output)):
            filename = f"{stem}-{kind}-f32.bin"
            payload = array.tobytes()
            (destination / filename).write_bytes(payload)
            files[kind] = {
                "filename": filename,
                "shape": list(array.shape),
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        rows[name] = files
    manifest = {
        "schema": "merlin.atlas_pi05_expert_projection_source_fixture.v1",
        "source_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "application_input_fixture_sha256": application_fixture["manifest_sha256"],
        "rows": rows,
        "atlas_execution": False,
        "source_layer_equivalence_qualified": False,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def probe(args: argparse.Namespace) -> dict:
    spec = _verified_sources(args)
    sys.path.insert(0, str(args.openpi_source / "src"))
    sys.path.insert(0, str(args.npu_model_source))
    from npu_model.configs.numerics import RtlNumerics
    from openpi.models.model import restore_params
    from transformers.models.gemma.configuration_gemma import GemmaConfig
    from transformers.models.gemma.modeling_gemma import (
        GemmaDecoderLayer,
        GemmaRotaryEmbedding,
        apply_rotary_pos_emb,
        repeat_kv,
    )

    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    params = restore_params(args.checkpoint / "params", restore_type=np.ndarray, dtype="float32")
    mapped, source = _weight_map(params)
    checks = _layout_checks(mapped, source)
    config = GemmaConfig(
        hidden_size=1024,
        intermediate_size=4096,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=256,
        num_hidden_layers=18,
        hidden_activation="gelu_pytorch_tanh",
        use_adarms=True,
        adarms_cond_dim=1024,
    )
    layer = GemmaDecoderLayer(config, 0).eval()
    expected_keys = set(layer.state_dict())
    if set(mapped) != expected_keys:
        raise ValueError(
            f"expert parameter mismatch: missing={expected_keys - set(mapped)}, extra={set(mapped) - expected_keys}"
        )
    for name, array in mapped.items():
        if array.shape != tuple(layer.state_dict()[name].shape) or not np.isfinite(array).all():
            raise ValueError(f"invalid {name} shape or value")
    layer.load_state_dict({name: torch.from_numpy(array.copy()) for name, array in mapped.items()}, strict=True)
    rotary = GemmaRotaryEmbedding(config)
    generator = torch.Generator().manual_seed(29)
    hidden = torch.randn((1, 50, 1024), generator=generator)
    condition = torch.randn((1, 1024), generator=generator)
    prefix_key = torch.randn((1, 1, 968, 256), generator=generator)
    prefix_value = torch.randn((1, 1, 968, 256), generator=generator)
    positions = torch.arange(968, 1018).unsqueeze(0)
    allowed = torch.ones((1, 1, 50, 1018), dtype=torch.bool)
    allowed[..., :968:2] = False
    mask = torch.where(allowed, 0.0, -2.3819763e38)
    captures = {}
    projection_names = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    hooks = [
        layer.get_submodule(name).register_forward_pre_hook(
            lambda _module, inputs, *, name=name: captures.update({name: inputs[0].detach().clone()})
        )
        for name in projection_names
    ]
    with torch.no_grad():
        output = layer(
            hidden,
            attention_mask=mask,
            position_ids=positions,
            past_key_value=[(prefix_key, prefix_value)],
            use_cache=False,
            position_embeddings=rotary(hidden, positions),
            adarms_cond=condition,
        )[0]
        normalized, _ = layer.input_layernorm(hidden, condition)
        q = layer.self_attn.q_proj(normalized).view(1, 50, 8, 256).transpose(1, 2)
        k = layer.self_attn.k_proj(normalized).view(1, 50, 1, 256).transpose(1, 2)
        cos, sin = rotary(hidden, positions)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        all_keys = repeat_kv(torch.cat((prefix_key, k), dim=2), 8)
        scores = torch.matmul(q, all_keys.transpose(2, 3)) * layer.self_attn.scaling
        source_probs = torch.softmax(scores + mask, dim=-1, dtype=torch.float32)
        rounded_scores = scores.to(torch.bfloat16).float()
        rounded_probs = torch.softmax(rounded_scores.masked_fill(~allowed, float("-inf")), dim=-1)
    for hook in hooks:
        hook.remove()
    if output.shape != hidden.shape or not torch.isfinite(output).all():
        raise ValueError("source expert layer produced invalid output")
    if not torch.isfinite(scores).all():
        raise ValueError("source expert scores contain nonfinite values")
    weight_hashes = {
        name: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        for name, value in sorted(mapped.items())
    }
    input_hashes = {
        name: hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
        for name, tensor in (
            ("hidden", hidden),
            ("condition", condition),
            ("prefix_key", prefix_key),
            ("prefix_value", prefix_value),
            ("positions", positions),
            ("mask", mask),
        )
    }
    fixture = None
    if args.application_c is not None:
        fixture = _stage_application_fixture(
            args.application_c,
            args.fixture_out,
            mapped,
            rotary,
            (hidden, mask, positions, prefix_key, prefix_value, condition),
            output,
        )
    format_ablation = {}
    source_outputs = {}
    for name in projection_names:
        module = layer.get_submodule(name)
        activation = captures[name].float().reshape(-1, module.in_features).to(torch.bfloat16)
        weight = module.weight.detach().to(torch.bfloat16)
        source_projection = torch.nn.functional.linear(captures[name].float(), module.weight.float())
        source_projection = source_projection.reshape(-1, module.out_features)
        source_outputs[name] = source_projection
        a_code, w_code = _scale_code(activation), _scale_code(weight)
        rows = sweep_scales(
            activation=activation,
            weight=weight,
            activation_code=a_code,
            weight_code=w_code,
            source_output=source_projection,
            compute=lambda a, w: torch.nn.functional.linear(a, w),
            metrics=_metrics,
            numerics=RtlNumerics,
        )
        format_ablation[name] = {
            "activation_shape": list(captures[name].shape),
            "activation_sha256": hashlib.sha256(captures[name].contiguous().numpy().tobytes()).hexdigest(),
            "weight_shape": list(weight.shape),
            "source_output_rms": float(source_projection.square().mean().sqrt()),
            "rows": rows,
        }
    report = {
        "schema": "merlin.atlas_pi05_expert_checkpoint_probe.v1",
        "scope": "source_pytorch_one_expert_layer_with_real_checkpoint_weights_and_seeded_synthetic_inputs",
        "checkpoint_manifest_sha256": _sha(MANIFEST),
        "checkpoint_receipt_sha256": _sha(args.checkpoint_receipt),
        "openpi_commit": spec["sources"]["openpi_commit"],
        "openpi_converter_sha256": CONVERTER_SHA256,
        "npu_model_revision": NPU_REVISION,
        "npu_source_sha256": NPU_SHA256,
        "weight_shapes": {name: list(value.shape) for name, value in sorted(mapped.items())},
        "weight_sha256": weight_hashes,
        "layout_max_abs": checks,
        "input_seed": 29,
        "input_sha256": input_hashes,
        "application_input_fixture": fixture,
        "mask_allowed_per_row": 534,
        "output_shape": list(output.shape),
        "output_sha256": hashlib.sha256(output.contiguous().numpy().tobytes()).hexdigest(),
        "output_rms": float(output.square().mean().sqrt()),
        "output_max_abs": float(output.abs().max()),
        "source_score_range_f32": [float(scores.min()), float(scores.max())],
        "bf16_score_rounding_max_abs": float((scores - rounded_scores).abs().max()),
        "bf16_score_rounding_softmax_proxy_max_abs": float((source_probs - rounded_probs).abs().max()),
        "bf16_score_rounding_softmax_proxy_rms": float((source_probs - rounded_probs).square().mean().sqrt()),
        "bf16_score_rounding_proxy_is_atlas_execution": False,
        "format_ablation": format_ablation,
        "format_ablation_is_atlas_execution": False,
        "source_layer_executed": True,
        "atlas_layer_executed": False,
        "source_equivalence_qualified": False,
        "model_accuracy_measured": False,
    }
    report_bytes = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    if args.expected_source_report is not None and report_bytes != args.expected_source_report.read_bytes():
        raise ValueError("repeated source expert layer differs from pinned report")
    if args.projection_fixture_out is not None:
        _stage_projection_fixture(
            args.projection_fixture_out, report_bytes, fixture, captures, source_outputs, projection_names
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--checkpoint-receipt", required=True, type=Path)
    parser.add_argument("--openpi-source", required=True, type=Path)
    parser.add_argument("--npu-model-source", required=True, type=Path)
    parser.add_argument("--application-c", type=Path)
    parser.add_argument("--fixture-out", type=Path)
    parser.add_argument("--expected-source-report", type=Path)
    parser.add_argument("--projection-fixture-out", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output path required")
    if (args.application_c is None) != (args.fixture_out is None):
        parser.error("--application-c and --fixture-out must be supplied together")
    if args.fixture_out is not None and args.fixture_out.exists():
        parser.error("fresh fixture directory required")
    if args.projection_fixture_out is not None and args.projection_fixture_out.exists():
        parser.error("fresh projection fixture directory required")
    if args.projection_fixture_out is not None and args.fixture_out is None:
        parser.error("projection fixture requires application fixture")
    report = probe(args)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"source_layer_executed": True, "output_rms": report["output_rms"]}))


if __name__ == "__main__":
    main()
