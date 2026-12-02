"""Model-independent PyTorch FX shape and arithmetic inventory helpers."""

from __future__ import annotations

import json
import math
from collections import defaultdict

DTYPE_BYTES = {"bool": 1, "uint8": 1, "int32": 4, "int64": 8, "float16": 2, "bfloat16": 2, "float32": 4}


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
