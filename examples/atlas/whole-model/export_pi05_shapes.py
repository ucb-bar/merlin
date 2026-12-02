#!/usr/bin/env python3
"""Inventory the pinned pi0.5 prefix and one action-expert step on Meta tensors.

The official openpi source is required, but no checkpoint is read. The pinned
Transformers replacements must be installed in the task-local Python used here.
This is an observed source-operator inventory, not a target or accuracy result.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import subprocess
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import observed_fx as fx
from decompose_shapes import build as source_shape_demand

SPEC = Path(__file__).with_name("shape_contracts.json")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources(model2mlir: Path, openpi: Path, spec: dict) -> dict:
    revision = subprocess.run(
        ["git", "-C", str(model2mlir), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if revision != spec["sources"]["model2mlir_commit"]:
        raise ValueError("model2mlir commit differs from the pinned shape contract")
    for relative, digest in spec["model2mlir_sources"].items():
        if _digest(model2mlir / relative) != digest:
            raise ValueError("model2mlir source bytes differ from the pinned shape contract: " + relative)
    for relative, digest in spec["openpi_source_sha256"].items():
        if _digest(openpi / "src/openpi" / relative) != digest:
            raise ValueError("openpi source bytes differ from the pinned shape contract: " + relative)
    import openpi as imported_openpi
    import transformers

    if not Path(imported_openpi.__file__).resolve().is_relative_to((openpi / "src/openpi").resolve()):
        raise ValueError("imported openpi is not from the pinned source tree")
    if importlib.metadata.version("transformers") != spec["sources"]["transformers_pinned_version"]:
        raise ValueError("Transformers version differs from the pinned shape contract")
    installed = Path(transformers.__file__).resolve().parent
    for relative, digest in spec["openpi_source_sha256"].items():
        prefix = "models_pytorch/transformers_replace/"
        if relative.startswith(prefix) and _digest(installed / relative.removeprefix(prefix)) != digest:
            raise ValueError("installed Transformers replacement differs from pinned openpi: " + relative)
    return {"model2mlir_commit": revision, "openpi_commit": spec["sources"]["openpi_commit"]}


def _module_path(node) -> str:
    stack = node.meta.get("nn_module_stack") or {}
    return list(stack.values())[-1][0] if stack else ""


def _normalized(path: str) -> str:
    parts = path.split(".")
    normalized = []
    for index, part in enumerate(parts):
        if index > 0 and parts[index - 1] == "layers" and part.startswith("slice("):
            continue
        layer_number = part.isdecimal() and (
            (index > 0 and parts[index - 1] == "layers")
            or (index > 1 and parts[index - 2] == "layers" and parts[index - 1].startswith("slice("))
        )
        normalized.append("*" if layer_number else part)
    return ".".join(normalized)


def _subsystem(path: str) -> str:
    if ".vision_tower." in path:
        return "vision"
    if ".language_model." in path:
        return "language_prefix"
    if ".gemma_expert." in path:
        return "action_expert"
    return "phase_glue"


def _work(node, target: str, inputs: list[dict], outputs: list[dict]) -> tuple[str, dict, int | None]:
    if target.startswith("aten.conv2d.") and len(inputs) >= 2 and len(outputs) == 1:
        image, weight, result = (item["shape"] for item in (inputs[0], inputs[1], outputs[0]))
        if len(image) == len(weight) == len(result) == 4 and image[0] == result[0] and weight[0] == result[1]:
            groups = image[1] // weight[1]
            geometry = {
                "batch": image[0],
                "in_channels": image[1],
                "out_channels": result[1],
                "input_hw": image[2:],
                "output_hw": result[2:],
                "kernel": weight[2:],
                "stride": list(node.args[3]) if len(node.args) > 3 else None,
                "groups": groups,
            }
            flops = 2 * image[0] * result[1] * result[2] * result[3] * weight[1] * weight[2] * weight[3]
            return "conv", geometry, flops
    return fx._work(target, inputs, outputs, 256)


def inventory(exported, *, denoise_steps: int) -> dict:
    nodes = [node for node in exported.graph.nodes if node.op == "call_function"]
    starts = [index for index, node in enumerate(nodes) if _module_path(node) == "model.action_in_proj"]
    if len(starts) != 1:
        raise ValueError("cannot identify the prefix to denoising-step boundary")
    boundary = starts[0]
    rows = []
    groups = {}
    family_summary = defaultdict(
        lambda: {"graph_calls": 0, "workload_calls": 0, "known_flops": 0, "unknown_cost_calls": 0}
    )
    for index, node in enumerate(nodes):
        path = _module_path(node)
        phase = "pi05/prefix" if index < boundary else "pi05/denoise_step"
        if phase == "pi05/prefix" and (".gemma_expert." in path or path.startswith(("model.action_", "model.time_"))):
            raise ValueError("expert work appears before the prefix boundary")
        if phase == "pi05/denoise_step" and ".paligemma." in path:
            raise ValueError("prefix work appears after the denoising boundary")
        target = fx._target_name(node.target)
        inputs = fx._input_records((node.args, node.kwargs))
        outputs = fx._tensor_records(node.meta.get("val"))
        family, geometry, flops = _work(node, target, inputs, outputs)
        extents = [item["logical_bytes"] for item in (*inputs, *outputs)]
        byte_extent = sum(extents) if extents and all(value is not None for value in extents) else None
        factor = denoise_steps if phase == "pi05/denoise_step" else 1
        row = {
            "phase": phase,
            "subsystem": _subsystem(path),
            "target": target,
            "family": family,
            "module_path": path,
            "module_role": _normalized(path),
            "inputs": inputs,
            "outputs": outputs,
            "geometry": geometry,
            "flops": flops,
            "logical_tensor_bytes": byte_extent,
            "workload_repetitions": factor,
            "coverage": "unprobed",
        }
        rows.append(row)
        fields = ("phase", "subsystem", "target", "family", "module_role", "inputs", "outputs", "geometry")
        key = json.dumps({field: row[field] for field in fields}, sort_keys=True)
        if key not in groups:
            groups[key] = {field: row[field] for field in fields}
            groups[key].update(graph_calls=0, workload_calls=0, known_flops=0, unknown_cost_calls=0)
        group = groups[key]
        group["graph_calls"] += 1
        group["workload_calls"] += factor
        group["known_flops"] += (flops or 0) * factor
        group["unknown_cost_calls"] += int(flops is None) * factor
        summary = family_summary[(phase, family)]
        summary["graph_calls"] += 1
        summary["workload_calls"] += factor
        summary["known_flops"] += (flops or 0) * factor
        summary["unknown_cost_calls"] += int(flops is None) * factor
    return {
        "nodes": rows,
        "groups": sorted(
            groups.values(),
            key=lambda row: (
                row["phase"],
                row["family"],
                row["module_role"],
                json.dumps(row["geometry"], sort_keys=True),
            ),
        ),
        "families": [
            {"phase": phase, "family": family, **values} for (phase, family), values in sorted(family_summary.items())
        ],
        "phase_boundary_call_index": boundary,
    }


def reconcile_source_plan(traced: dict, spec: dict) -> dict:
    """Require the source plan and exported major operator shapes to agree."""
    from collections import Counter

    source = source_shape_demand(spec)["rows"]
    source_gemm = Counter()
    observed_gemm = Counter()
    source_attention = Counter()
    observed_attention = Counter()
    for row in source:
        if not row["phase"].startswith("pi05/"):
            continue
        geometry = row["geometry"]
        if row["family"] == "gemm":
            source_gemm[(row["phase"], *(geometry[key] for key in ("M", "N", "K")))] += row["calls"]
        elif row["family"] == "attention":
            source_attention[
                (row["phase"], *(geometry[key] for key in ("query_tokens", "key_tokens", "head_dim")))
            ] += row["calls"]
    for row in traced["nodes"]:
        geometry = row["geometry"]
        if row["family"] == "gemm":
            observed_gemm[(row["phase"], *(geometry[key] for key in ("M", "N", "K")))] += row["workload_repetitions"]
        elif row["family"] in {"attention", "attention_score_matmul"}:
            observed_attention[
                (row["phase"], *(geometry[key] for key in ("query_tokens", "key_tokens", "head_dim")))
            ] += row["workload_repetitions"]
    if source_gemm != observed_gemm:
        raise ValueError("source-derived pi0.5 GEMM shapes disagree with the actual export")
    if source_attention != observed_attention:
        raise ValueError("source-derived pi0.5 attention geometry disagrees with the actual export")
    planned_convs = sum(
        row["calls"] for row in source if row["phase"] == "pi05/prefix" and row["family"] == "conv_patch"
    )
    observed_convs = sum(row["family"] == "conv" for row in traced["nodes"])
    if planned_convs != observed_convs:
        raise ValueError("source-derived pi0.5 patch convolutions disagree with the actual export")
    return {
        "gemm_calls": sum(source_gemm.values()),
        "attention_calls": sum(source_attention.values()),
        "patch_convolutions": planned_convs,
    }


def export(
    model2mlir: Path,
    openpi: Path,
    spec: dict,
    *,
    return_program: bool = False,
) -> dict | tuple[dict, object]:
    source = _sources(model2mlir, openpi, spec)
    import torch

    if torch.__version__.split("+")[0] != spec["sources"]["openpi_torch_version"]:
        raise ValueError("PyTorch version differs from pinned openpi requirements")

    loader = model2mlir / "workloads/pi05/loader.py"
    module_spec = importlib.util.spec_from_file_location("pinned_pi05_loader", loader)
    if module_spec is None or module_spec.loader is None:
        raise ValueError("cannot load pinned pi0.5 loader")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    original_autocast = torch.autocast

    def metadata_autocast(*args, **kwargs):
        if kwargs.get("device_type") == "meta" and kwargs.get("enabled") is False:
            return nullcontext()
        return original_autocast(*args, **kwargs)

    torch.manual_seed(0)
    torch.set_num_threads(1)
    with torch.device("meta"):
        model, inputs = module.get_model_and_inputs()
    if len(inputs) != 10 or any(item.device.type != "meta" for item in inputs):
        raise ValueError("pi0.5 loader did not produce the pinned ten Meta inputs")
    with patch.object(torch, "autocast", new=metadata_autocast), torch.device("meta"):
        exported = torch.export.export(model, inputs)
    traced = inventory(exported, denoise_steps=spec["pi05"]["steps"])
    reconciliation = reconcile_source_plan(traced, spec)
    report = {
        "schema": "merlin.atlas_observed_pi05_export.v1",
        "evidence": "torch_export_observed_shapes_random_init_meta_no_checkpoint",
        **source,
        "loader_sha256": _digest(loader),
        "source_contract_sha256": _digest(SPEC),
        "transformers_version": importlib.metadata.version("transformers"),
        "torch_version": torch.__version__,
        "phase_repetitions": {"pi05/prefix": 1, "pi05/denoise_step": spec["pi05"]["steps"]},
        "source_plan_reconciliation": reconciliation,
        "input_shapes": [list(item.shape) for item in inputs],
        "limits": [
            "no real pi05_base checkpoint or robot observations",
            "Meta tensors contain no numerical values; disabled Meta autocast was replaced with a no-op",
            "host preprocessing is outside the exported graph",
            "no Atlas quantization, device execution, or model-accuracy claim",
        ],
        **traced,
    }
    return (report, exported) if return_program else report


def render_markdown(report: dict) -> str:
    lines = [
        "# pi0.5 observed PyTorch export inventory",
        "",
        f"Evidence: `{report['evidence']}`. Openpi: `{report['openpi_commit']}`. "
        f"Model2MLIR: `{report['model2mlir_commit']}`.",
        f"Prefix once; denoising step {report['phase_repetitions']['pi05/denoise_step']} times. "
        f"Source operators in one export: {len(report['nodes'])}; grouped signatures: {len(report['groups'])}.",
        "No checkpoint values, Atlas quantization, device execution, or model accuracy are established.",
        "",
        "## Operator families",
        "",
        "| Phase | Family | Graph calls | Workload calls | Known FLOPs | Unknown-cost calls |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["families"]:
        lines.append(
            f"| {row['phase']} | `{row['family']}` | {row['graph_calls']} | {row['workload_calls']} | "
            f"{row['known_flops']} | {row['unknown_cost_calls']} |"
        )
    lines += [
        "",
        "## Convolution, GEMM, and attention shapes",
        "",
        "| Phase | Subsystem | Family | Geometry | Graph calls | Workload calls |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ]
    for row in report["groups"]:
        if row["family"] not in {
            "conv",
            "gemm",
            "attention",
            "attention_score_matmul",
            "attention_value_matmul",
            "attention_matmul_ambiguous",
        }:
            continue
        geometry = ", ".join(f"{key}={value}" for key, value in row["geometry"].items())
        lines.append(
            f"| {row['phase']} | {row['subsystem']} | `{row['family']}` | {geometry} | "
            f"{row['graph_calls']} | {row['workload_calls']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model2mlir", type=Path, required=True)
    parser.add_argument("--openpi-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    markdown = args.out.with_suffix(".md")
    if args.out.exists() or markdown.exists():
        parser.error("fresh report paths required")
    spec = json.loads(SPEC.read_text())
    report = export(args.model2mlir.resolve(), args.openpi_source.resolve(), spec)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    markdown.write_text(render_markdown(report))
    print(f"observed {len(report['nodes'])} calls and {len(report['groups'])} grouped signatures")


if __name__ == "__main__":
    main()
