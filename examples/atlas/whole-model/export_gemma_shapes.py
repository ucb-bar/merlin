#!/usr/bin/env python3
"""Inventory an observed Gemma 2 export with pinned synthetic Meta weights.

The gated checkpoint is not read. This captures the full architecture's traced
operators and tensor geometry, but proves no real-weight quantization or model
accuracy. The disabled-autocast shim only lets PyTorch trace Meta tensors.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import subprocess
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

SPEC = Path(__file__).with_name("shape_contracts.json")
DTYPE_BYTES = {"bool": 1, "uint8": 1, "int32": 4, "int64": 8, "float16": 2, "bfloat16": 2, "float32": 4}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor_records(value) -> list[dict]:
    if isinstance(value, (tuple, list)):
        return [row for item in value for row in _tensor_records(item)]
    if isinstance(value, dict):
        return [row for key in sorted(value) for row in _tensor_records(value[key])]
    if not hasattr(value, "shape") or not hasattr(value, "dtype"):
        return []
    dtype = str(value.dtype).removeprefix("torch.")
    shape = [int(dimension) for dimension in value.shape]
    element_bytes = DTYPE_BYTES.get(dtype)
    return [
        {"shape": shape, "dtype": dtype, "logical_bytes": math.prod(shape) * element_bytes if element_bytes else None}
    ]


def _input_records(value) -> list[dict]:
    from torch.fx import Node

    if isinstance(value, Node):
        return _tensor_records(value.meta.get("val"))
    if isinstance(value, (tuple, list)):
        return [row for item in value for row in _input_records(item)]
    if isinstance(value, dict):
        return [row for key in sorted(value) for row in _input_records(value[key])]
    return []


def _target_name(target) -> str:
    if hasattr(target, "_schema"):
        return str(target)
    module = getattr(target, "__module__", None)
    name = getattr(target, "__qualname__", getattr(target, "__name__", None))
    return f"{module}.{name}" if module and name else str(target)


def _module_role(node) -> tuple[str, int | None]:
    stack = node.meta.get("nn_module_stack") or {}
    if not stack:
        return "<unattributed>", None
    path = list(stack.values())[-1][0]
    parts = path.split(".")
    layer = next(
        (
            int(parts[index + 1])
            for index, part in enumerate(parts[:-1])
            if part == "layers" and parts[index + 1].isdecimal()
        ),
        None,
    )
    normalized = [
        "*" if index > 0 and parts[index - 1] == "layers" and part.isdecimal() else part
        for index, part in enumerate(parts)
    ]
    return ".".join(normalized), layer


def _work(target: str, inputs: list[dict], outputs: list[dict], head_dim: int) -> tuple[str, dict, int | None]:
    if target == "aten.linear.default" and len(inputs) >= 2 and len(outputs) == 1:
        source, weight = inputs[:2]
        if len(source["shape"]) >= 2 and len(weight["shape"]) == 2:
            m, k = math.prod(source["shape"][:-1]), source["shape"][-1]
            n, wk = weight["shape"]
            if k == wk and outputs[0]["shape"][-1] == n:
                return "gemm", {"M": m, "N": n, "K": k}, 2 * m * n * k
    if target == "aten.scaled_dot_product_attention.default" and len(inputs) >= 3 and len(outputs) == 1:
        q, k, v = (item["shape"] for item in inputs[:3])
        if len(q) == len(k) == len(v) == 4 and q[0] == k[0] == v[0] and k[2] == v[2]:
            geometry = {
                "batch": q[0],
                "query_heads": q[1],
                "kv_heads": k[1],
                "query_tokens": q[2],
                "key_tokens": k[2],
                "head_dim": q[3],
            }
            return "attention", geometry, 4 * q[0] * q[1] * q[2] * k[2] * q[3]
    if target == "aten.matmul.default" and len(inputs) >= 2 and len(outputs) == 1:
        left, right, out = (item["shape"] for item in (inputs[0], inputs[1], outputs[0]))
        if len(left) == len(right) == len(out) == 4 and left[:2] == right[:2] == out[:2]:
            if left[3] == right[2] and out[2:] == [left[2], right[3]]:
                if left[3] == head_dim and right[3] == head_dim:
                    return (
                        "attention_matmul_ambiguous",
                        {"batch": left[0], "heads": left[1], "M": left[2], "N": right[3], "K": left[3]},
                        2 * left[0] * left[1] * left[2] * right[3] * left[3],
                    )
                if left[3] == head_dim:
                    family = "attention_score_matmul"
                    query_tokens, key_tokens = left[2], right[3]
                elif right[3] == head_dim:
                    family = "attention_value_matmul"
                    query_tokens, key_tokens = left[2], left[3]
                else:
                    return target, {}, None
                geometry = {
                    "batch": left[0],
                    "expanded_heads": left[1],
                    "query_tokens": query_tokens,
                    "key_tokens": key_tokens,
                    "head_dim": head_dim,
                }
                return family, geometry, 2 * left[0] * left[1] * left[2] * right[3] * left[3]
    return target, {}, None


def inventory(exported, layer_types: list[str], head_dim: int) -> dict:
    rows = []
    groups: dict[str, dict] = {}
    families: dict[str, dict] = defaultdict(lambda: {"calls": 0, "known_flops": 0, "unknown_cost_calls": 0})
    for node in exported.graph.nodes:
        if node.op != "call_function":
            continue
        target = _target_name(node.target)
        role, layer = _module_role(node)
        inputs = _input_records((node.args, node.kwargs))
        outputs = _tensor_records(node.meta.get("val"))
        family, geometry, flops = _work(target, inputs, outputs, head_dim)
        byte_extents = [item["logical_bytes"] for item in (*inputs, *outputs)]
        bytes_ = sum(byte_extents) if byte_extents and all(value is not None for value in byte_extents) else None
        row = {
            "target": target,
            "family": family,
            "module_role": role,
            "layer_index": layer,
            "layer_type": layer_types[layer] if layer is not None else None,
            "inputs": inputs,
            "outputs": outputs,
            "geometry": geometry,
            "flops": flops,
            "logical_tensor_bytes": bytes_,
            "coverage": "unprobed",
        }
        rows.append(row)
        key_fields = ("target", "family", "module_role", "layer_type", "inputs", "outputs", "geometry")
        key = json.dumps({field: row[field] for field in key_fields}, sort_keys=True)
        if key not in groups:
            groups[key] = {field: row[field] for field in key_fields}
            groups[key].update(calls=0, known_flops=0, unknown_cost_calls=0, logical_tensor_bytes=0)
        group = groups[key]
        group["calls"] += 1
        group["known_flops"] += flops or 0
        group["unknown_cost_calls"] += int(flops is None)
        group["logical_tensor_bytes"] = (
            (group["logical_tensor_bytes"] + bytes_)
            if bytes_ is not None and group["logical_tensor_bytes"] is not None
            else None
        )
        summary = families[family]
        summary["calls"] += 1
        summary["known_flops"] += flops or 0
        summary["unknown_cost_calls"] += int(flops is None)
    return {
        "nodes": rows,
        "groups": sorted(
            groups.values(),
            key=lambda row: (row["family"], row["module_role"], json.dumps(row["geometry"], sort_keys=True)),
        ),
        "families": dict(sorted(families.items())),
    }


def export(model2mlir: Path, spec: dict, *, layers: int, sequence: int, phase: str, capacity: int) -> dict:
    import torch
    from transformers import AutoConfig, Gemma2Config

    if importlib.metadata.version("transformers") != spec["sources"]["transformers_pinned_version"]:
        raise ValueError("Transformers version differs from the pinned shape contract")
    revision = subprocess.run(
        ["git", "-C", str(model2mlir), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if revision != spec["sources"]["model2mlir_commit"]:
        raise ValueError("model2mlir commit differs from the pinned shape contract")
    for relative, expected_sha in spec["model2mlir_sources"].items():
        if _digest(model2mlir / relative) != expected_sha:
            raise ValueError("model2mlir source bytes differ from the pinned shape contract: " + relative)
    loader = model2mlir / "workloads/gemma2_2b/loader.py"
    config = Gemma2Config()
    expected = spec["gemma2_2b"]
    for field, value in {
        "hidden_size": expected["hidden"],
        "intermediate_size": expected["ffn"],
        "num_attention_heads": expected["query_heads"],
        "num_key_value_heads": expected["kv_heads"],
        "head_dim": expected["head_dim"],
        "vocab_size": expected["vocab"],
        "num_hidden_layers": expected["layers"],
    }.items():
        if getattr(config, field) != value:
            raise ValueError("local Gemma2Config differs from the pinned model architecture: " + field)
    if not 1 <= layers <= expected["layers"] or sequence <= 0:
        raise ValueError("layers or sequence outside selected diagnostic range")
    if phase == "decode" and (sequence != 1 or capacity < 2):
        raise ValueError("decode export requires one input token and a cache capacity of at least two")
    module_spec = importlib.util.spec_from_file_location("pinned_gemma_loader", loader)
    if module_spec is None or module_spec.loader is None:
        raise ValueError("cannot load pinned Gemma loader")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    original_autocast = torch.autocast

    def metadata_autocast(*args, **kwargs):
        if kwargs.get("device_type") == "meta" and kwargs.get("enabled") is False:
            return nullcontext()
        return original_autocast(*args, **kwargs)

    torch.manual_seed(0)
    torch.set_num_threads(1)
    environment = {
        "M2M_GEMMA_LAYERS": str(layers),
        "M2M_SEQ": str(sequence),
        "M2M_GEMMA_ENTRY": "ids",
        "M2M_GEMMA_SESSION": "",
        "M2M_GEMMA_SLICE_LAYERS": "",
    }
    with patch.dict(os.environ, environment), patch.object(AutoConfig, "from_pretrained", return_value=config):
        with torch.device("meta"):
            model, inputs = module.get_model_and_inputs()
    if phase == "decode":
        from m2m.capture.causal_session import FixedCacheDecodeStep

        with torch.device("meta"):
            model = FixedCacheDecodeStep(model.lm, capacity).eval()
            inputs = (
                torch.empty((1, 1), dtype=torch.long, device="meta"),
                torch.empty((2, layers, 1, config.num_key_value_heads, capacity, config.head_dim), device="meta"),
                torch.empty((layers,), dtype=torch.long, device="meta"),
            )
    with patch.object(torch, "autocast", side_effect=metadata_autocast):
        exported = torch.export.export(model, inputs)
    if next(model.parameters()).device.type != "meta" or inputs[0].device.type != "meta":
        raise ValueError("diagnostic export unexpectedly materialized model values")
    traced = inventory(exported, config.layer_types, config.head_dim)
    score_softcaps = [
        row["layer_index"]
        for row in traced["nodes"]
        if row["target"] == "aten.tanh.default" and row["module_role"].endswith(".self_attn")
    ]
    if sorted(score_softcaps) != list(range(layers)):
        raise ValueError("export lost an attention-score softcap; expected one tanh per layer")
    if sum(row["target"] == "aten.tanh.default" and row["layer_index"] is None for row in traced["nodes"]) != 1:
        raise ValueError("export lost or duplicated Gemma's final-logit softcap")
    return {
        "schema": "merlin.atlas_observed_gemma_export.v1",
        "evidence": "torch_export_observed_shapes_random_init_meta_no_checkpoint",
        "model2mlir_commit": revision,
        "loader_sha256": _digest(loader),
        "causal_session_sha256": spec["model2mlir_sources"]["m2m/capture/causal_session.py"],
        "source_contract_sha256": _digest(SPEC),
        "transformers_version": importlib.metadata.version("transformers"),
        "attention_implementation": "eager",
        "native_kv_heads": config.num_key_value_heads,
        "torch_version": torch.__version__,
        "config_sha256": hashlib.sha256(json.dumps(config.to_dict(), sort_keys=True, default=str).encode()).hexdigest(),
        "layers": layers,
        "phase": phase,
        "sequence": sequence,
        "cache_capacity": capacity if phase == "decode" else None,
        "layer_types": config.layer_types[:layers],
        "input_shapes": [list(value.shape) for value in inputs],
        "limits": [
            "no real checkpoint or input token values",
            "disabled autocast on Meta was replaced with a no-op",
            "source f32 operators only; no Atlas quantization or compiler result",
        ],
        **traced,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Gemma 2 observed PyTorch export inventory",
        "",
        f"Evidence: `{report['evidence']}`. Model2MLIR: `{report['model2mlir_commit']}`. ",
        f"Transformers: `{report['transformers_version']}`. Attention: `{report['attention_implementation']}`.",
        f"Phase: {report['phase']}; layers: {report['layers']}; sequence: {report['sequence']}; "
        f"cache capacity: {report['cache_capacity']}; source operators: {len(report['nodes'])}; "
        f"grouped signatures: {len(report['groups'])}.",
        "",
        "The weights are Meta tensors from a local default config. This report does not establish "
        "checkpoint values, Atlas quantization, device execution, or model accuracy.",
        "The export expands KV heads before attention matmuls; the source model has "
        f"{report['native_kv_heads']} KV heads.",
        "",
        "## Operator families",
        "",
        "| Family | Calls | Known FLOPs | Unknown-cost calls |",
        "| --- | ---: | ---: | ---: |",
    ]
    for family, row in report["families"].items():
        lines.append(f"| `{family}` | {row['calls']} | {row['known_flops']} | {row['unknown_cost_calls']} |")
    lines += [
        "",
        "## GEMM and attention shapes",
        "",
        "| Family | Layer type | Geometry | Calls | Known FLOPs |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for row in report["groups"]:
        if row["family"] not in {
            "gemm",
            "attention_score_matmul",
            "attention_value_matmul",
            "attention_matmul_ambiguous",
        }:
            continue
        geometry = ", ".join(f"{key}={value}" for key, value in row["geometry"].items())
        lines.append(
            f"| `{row['family']}` | {row['layer_type'] or 'output'} | {geometry} | "
            f"{row['calls']} | {row['known_flops']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model2mlir", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=26)
    parser.add_argument("--phase", choices=("prefill", "decode"), default="prefill")
    parser.add_argument("--sequence", type=int, default=128)
    parser.add_argument("--capacity", type=int, default=160)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    markdown = args.out.with_suffix(".md")
    if args.out.exists() or markdown.exists():
        parser.error("fresh report paths required")
    spec = json.loads(SPEC.read_text())
    report = export(
        args.model2mlir.resolve(),
        spec,
        layers=args.layers,
        sequence=args.sequence,
        phase=args.phase,
        capacity=args.capacity,
    )
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    markdown.write_text(render_markdown(report))
    print(f"observed {len(report['nodes'])} calls and {len(report['groups'])} grouped signatures")


if __name__ == "__main__":
    main()
