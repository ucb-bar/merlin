#!/usr/bin/env python3
"""Build a measurement ledger for every exported Gemma and pi0.5 operation.

The ledger keeps source operand shapes, dtypes and logical extents distinct
from actual Atlas traffic. Missing full-layer latency and utilization are null.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

SPEC = Path(__file__).with_name("shape_contracts.json")
LAYER_PATTERN = re.compile(r"(?:^|\.)layers(?:\.slice\([^)]*\))?\.(\d+)(?:\.|$)")
NPU_REVISION = "47b8599d8ffbe5ddd96059ffe2b5be2427a410f5"
NPU_CURVE_SHA256 = "282d21803ca85445f4fa54eb9c502bf70ead13ad3c8adbb1e89fbe19a7325469"
# Pinned default hardware: one 32x32x32 MXU0 contraction every 32 cycles.
MXU0_PEAK_FLOPS_PER_CYCLE = 2 * 32 * 32 * 32 / 32


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pi05_layer(node: dict) -> str:
    path = node.get("module_path")
    if path is None:
        raise ValueError("pi0.5 export must retain concrete module_path for per-layer accounting")
    match = LAYER_PATTERN.search(path)
    subsystem = node["subsystem"]
    return f"{subsystem}/layer/{int(match.group(1)):02d}" if match else f"{subsystem}/other"


def _profile(path: Path, gemm: dict, sweep_root: Path) -> dict:
    row = json.loads(path.read_text())
    if row["execution_tier"] != "npu_model" or row["probe_scope"] != "one_streamed_body":
        raise ValueError("only isolated npu_model streamed-body profiles are admitted")
    if row["model_revision"] != NPU_REVISION:
        raise ValueError("profile uses a different npu_model revision")
    memory = row.get("memory_contract")
    if not isinstance(memory, dict) or any(
        memory.get(key) != value
        for key, value in {
            "backend": "curve",
            "backend_class": "CurveMemoryBackend",
            "parameters": {"curves": "ee290sim_vcs_probe.json"},
            "curve_sha256": NPU_CURVE_SHA256,
            "curve_latency_mode": "unloaded",
            "numerics": "rtl",
            "dma_beat_bytes": 32,
            "dma_channels": 8,
            "dma_max_in_flight": 64,
            "dma_max_transfer_bytes": 4096,
        }.items()
    ):
        raise ValueError("profile lacks the pinned RTL-numeric VCS-curve memory contract")
    if not row["device_cycles"] or len(set(row["device_cycles"])) != 1:
        raise ValueError("body profile lacks repeatable cycle evidence")
    matching = [
        case
        for case in gemm["cases"]
        if case["shape"] == row["source_shape"] and row["program_sha256"] in case.get("binary_sha256", [])
    ]
    if len(matching) != 1:
        raise ValueError("body profile does not match exactly one source-shape compiler case")
    artifact = matching[0]["artifact"].removeprefix("@sweep/")
    program = sweep_root / artifact / "program.bin"
    if _sha(program) != row["program_sha256"]:
        raise ValueError("body profile binary differs from compiler artifact")
    machine = (sweep_root / artifact / "atlas-machine.mlir").read_text()
    units = set(re.findall(r'"atlas\.mxu_matmul"[^\n]*?unit = (\d+)', machine))
    if units != {"0"}:
        raise ValueError("body peak fraction requires an MXU0-only program")
    m, n, k = row["probe_shape"]
    useful_flops = 2 * m * n * k
    cycles = int(statistics.median(row["device_cycles"]))
    return {
        "receipt_sha256": _sha(path),
        "source_shape": row["source_shape"],
        "probe_shape": row["probe_shape"],
        "program_sha256": row["program_sha256"],
        "npu_model_cycles_per_body": cycles,
        "useful_probe_flops": useful_flops,
        "mxu0_reference_peak_flops_per_cycle": MXU0_PEAK_FLOPS_PER_CYCLE,
        "useful_mxu0_peak_fraction": round(useful_flops / (cycles * MXU0_PEAK_FLOPS_PER_CYCLE), 8),
        "model_revision": row["model_revision"],
        "memory_contract": memory,
        "profiler_sha256": row["profiler_sha256"],
        "scope": "one_streamed_body_useful_flops_over_one_MXU0_peak_not_complete_operator_or_layer",
    }


def _body_evidence(node: dict, gemm: dict, attention: dict) -> dict:
    geometry = node["geometry"]
    if node["family"] == "gemm":
        shape = [geometry[key] for key in ("M", "N", "K")]
        match = next(
            (row for row in gemm["cases"] if row["origin"] == "source_derived" and row["shape"] == shape), None
        )
        return (
            {"scope": "diagnostic_gemm_plan", "status": match["status"]} if match else {"scope": None, "status": None}
        )
    if node["family"] in {"attention_score_matmul", "attention_value_matmul"}:
        stage = "score" if node["family"] == "attention_score_matmul" else "value"
        q, k, d = (geometry[key] for key in ("query_tokens", "key_tokens", "head_dim"))
        shape = [q, k, d] if stage == "score" else [q, d, k]
        match = next(
            (row for row in attention["matrix_bodies"] if row["kind"] == stage and row["shape"] == shape), None
        )
        return (
            {"scope": "diagnostic_attention_matrix_body", "status": match["status"]}
            if match
            else {
                "scope": None,
                "status": None,
            }
        )
    if node["family"] == "conv":
        row = attention["patch_convolution"]
        return {"scope": "source_convolution_request", "status": row["status"]}
    return {"scope": None, "status": None}


def _operand_role(row: dict, direction: str, index: int) -> str:
    if direction == "output":
        return "result" if index == 0 else f"result_{index}"
    family = row["family"]
    target = row["target"]
    if family == "gemm":
        names = ("activation", "weight", "bias") if target == "aten.linear.default" else ("left", "right")
    elif family == "attention_score_matmul":
        names = ("query", "key_transposed")
    elif family == "attention_value_matmul":
        names = ("probabilities", "value")
    elif family == "conv":
        names = ("image", "weight", "bias")
    elif target == "aten.embedding.default":
        names = ("table", "indices")
    else:
        names = ()
    return names[index] if index < len(names) else f"input_{index}"


def build(reports: dict[str, dict], gemm: dict, attention: dict, profiles: list[dict]) -> dict:
    spec = json.loads(SPEC.read_text())
    contract = _sha(SPEC)
    if any(report["source_contract_sha256"] != contract for report in reports.values()):
        raise ValueError("FX exports differ from pinned source contract")
    if gemm["demand_source_contract_sha256"] != contract or attention["source_contract_sha256"] != contract:
        raise ValueError("compiler sweeps differ from pinned source contract")
    rows = []
    layers = defaultdict(
        lambda: {
            "fx_calls": 0,
            "workload_calls": 0,
            "known_workload_flops": 0,
            "unknown_flop_calls": 0,
            "source_logical_tensor_bytes": 0,
            "unknown_byte_calls": 0,
            "diagnostic_body_compiled_calls": 0,
        }
    )
    for name, report in reports.items():
        phase = "gemma/" + report["phase"] if name.startswith("gemma") else None
        for index, node in enumerate(report["nodes"]):
            observed_phase = node.get("phase", phase)
            factor = int(
                node.get(
                    "workload_repetitions",
                    spec["gemma2_2b"]["decode_steps"] if observed_phase == "gemma/decode" else 1,
                )
            )
            if factor <= 0:
                raise ValueError("workload repetitions must be positive")
            layer = (
                f"decoder/layer/{node['layer_index']:02d}"
                if name.startswith("gemma") and node["layer_index"] is not None
                else "graph/other"
                if name.startswith("gemma")
                else _pi05_layer(node)
            )
            evidence = _body_evidence(node, gemm, attention)
            row = {
                "model": name,
                "phase": observed_phase,
                "fx_call_index": index,
                "layer": layer,
                "subsystem": node.get("subsystem"),
                "module_path": node.get("module_path"),
                "module_role": node["module_role"],
                "target": node["target"],
                "family": node["family"],
                "geometry": node["geometry"],
                "inputs": node["inputs"],
                "outputs": node["outputs"],
                "workload_repetitions": factor,
                "source_flops_per_call": node["flops"],
                "source_logical_tensor_bytes_per_call": node["logical_tensor_bytes"],
                "compiler_body_evidence": evidence,
                "full_operator_npu_model_cycles": None,
                "full_operator_rtl_cycles": None,
                "full_operator_board_ns": None,
                "full_operator_speed_of_light_bound_cycles": None,
                "full_operator_resource_utilization": None,
                "missing_measurement_reason": "no source-equivalent complete Atlas operator timing receipt",
            }
            rows.append(row)
            cell = layers[(name, observed_phase, layer)]
            cell["fx_calls"] += 1
            cell["workload_calls"] += factor
            if node["flops"] is None:
                cell["unknown_flop_calls"] += factor
            else:
                cell["known_workload_flops"] += node["flops"] * factor
            if node["logical_tensor_bytes"] is None:
                cell["unknown_byte_calls"] += factor
            else:
                cell["source_logical_tensor_bytes"] += node["logical_tensor_bytes"] * factor
            if evidence["status"] == "compiled_diagnostic":
                cell["diagnostic_body_compiled_calls"] += factor
    layer_rows = [
        {
            "model": model,
            "phase": phase,
            "layer": layer,
            **values,
            "full_layer_latency_cycles": None,
            "full_layer_utilization": None,
            "missing_measurement_reason": "no source-equivalent composed-layer timing receipt",
        }
        for (model, phase, layer), values in sorted(layers.items())
    ]
    expected_layers = {
        ("gemma_prefill", "gemma/prefill", "decoder"): spec["gemma2_2b"]["layers"],
        ("gemma_decode", "gemma/decode", "decoder"): spec["gemma2_2b"]["layers"],
        ("pi05", "pi05/prefix", "vision"): spec["pi05"]["vision"]["layers"],
        ("pi05", "pi05/prefix", "language_prefix"): spec["pi05"]["vlm"]["layers"],
        ("pi05", "pi05/denoise_step", "action_expert"): spec["pi05"]["expert"]["layers"],
    }
    for (model, phase, prefix), count in expected_layers.items():
        actual = {
            row["layer"]
            for row in layer_rows
            if row["model"] == model and row["phase"] == phase and row["layer"].startswith(prefix + "/layer/")
        }
        expected = {f"{prefix}/layer/{index:02d}" for index in range(count)}
        if actual != expected:
            raise ValueError(f"incomplete layer ledger for {model}/{phase}/{prefix}")
    memory_contracts = {json.dumps(profile["memory_contract"], sort_keys=True) for profile in profiles}
    if len(memory_contracts) > 1:
        raise ValueError("mixed npu_model memory contracts in streamed-body profiles")
    return {
        "schema": "merlin.atlas_all_layer_operand_latency_ledger.v1",
        "source_contract_sha256": contract,
        "scope": "all_observed_FX_calls_and_operands_not_full_model_timing",
        "logical_bytes_note": "source extents; repeated weights/views; not DRAM traffic or quantized bytes",
        "utilization_definition": "resource speed-of-light bound cycles / measured complete operator or layer cycles",
        "utilization_status": "unavailable_until_source_equivalent_complete_execution_and_resource_charges",
        "operations": rows,
        "layers": layer_rows,
        "isolated_streamed_body_profiles": profiles,
        "streamed_body_model_memory_contract": profiles[0]["memory_contract"] if profiles else None,
    }


def write_operands(report: dict, path: Path) -> int:
    fields = (
        "model",
        "phase",
        "fx_call_index",
        "layer",
        "module_role",
        "target",
        "family",
        "workload_repetitions",
        "direction",
        "operand_index",
        "shape",
        "dtype",
        "logical_bytes_per_call",
        "workload_logical_bytes",
        "value_role",
        "atlas_dtype",
        "e8m0_scale_code",
        "measured_dram_bytes",
        "residency",
    )
    count = 0
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in report["operations"]:
            for direction, key in (("input", "inputs"), ("output", "outputs")):
                for index, operand in enumerate(row[key]):
                    value = operand["logical_bytes"]
                    writer.writerow(
                        {
                            **{field: row[field] for field in fields[:8]},
                            "direction": direction,
                            "operand_index": index,
                            "shape": json.dumps(operand["shape"], separators=(",", ":")),
                            "dtype": operand["dtype"],
                            "logical_bytes_per_call": value,
                            "workload_logical_bytes": value * row["workload_repetitions"]
                            if value is not None
                            else None,
                            "value_role": _operand_role(row, direction, index),
                            "atlas_dtype": None,
                            "e8m0_scale_code": None,
                            "measured_dram_bytes": None,
                            "residency": None,
                        }
                    )
                    count += 1
    return count


def render(report: dict, operand_count: int) -> str:
    lines = [
        "# Atlas all-layer latency and utilization ledger",
        "",
        f"Observed FX calls: {len(report['operations'])}; operand records: {operand_count}; "
        f"layer/phase rows: {len(report['layers'])}.",
        "All complete-operator and composed-layer latency/utilization fields are null: "
        "no such execution receipt exists.",
        f"The {len(report['isolated_streamed_body_profiles'])} streamed-body profiles are separate partial "
        "evidence and cannot be summed into layer latency.",
        "Source logical bytes count tensor extents, including repeated weights/views; "
        "they are not measured DRAM traffic.",
        "",
        "| Model | Phase | Layer | FX calls | Workload calls | Known workload FLOPs | "
        "Body-compiled calls | Layer cycles | Utilization |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in report["layers"]:
        lines.append(
            f"| {row['model']} | {row['phase']} | {row['layer']} | {row['fx_calls']} | "
            f"{row['workload_calls']} | {row['known_workload_flops']} | "
            f"{row['diagnostic_body_compiled_calls']} | — | — |"
        )
    lines.extend(["", "## Isolated streamed-body profiles", ""])
    lines.extend(
        [
            "| Source M,N,K | Probe M,N,K | npu_model cycles/body | Useful MXU0 peak fraction | Scope |",
            "| --- | --- | ---: | ---: | --- |",
        ]
    )
    for row in report["isolated_streamed_body_profiles"]:
        lines.append(
            f"| {row['source_shape']} | {row['probe_shape']} | {row['npu_model_cycles_per_body']} | "
            f"{row['useful_mxu0_peak_fraction']:.4f} | one streamed body |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemma-prefill", type=Path, required=True)
    parser.add_argument("--gemma-decode", type=Path, required=True)
    parser.add_argument("--pi05", type=Path, required=True)
    parser.add_argument("--gemm-sweep", type=Path, required=True)
    parser.add_argument("--attention-sweep", type=Path, required=True)
    parser.add_argument("--profile", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("fresh output directory required")
    reports = {
        "gemma_prefill": json.loads(args.gemma_prefill.read_text()),
        "gemma_decode": json.loads(args.gemma_decode.read_text()),
        "pi05": json.loads(args.pi05.read_text()),
    }
    gemm = json.loads(args.gemm_sweep.read_text())
    profiles = [_profile(path, gemm, args.gemm_sweep.parent) for path in args.profile]
    report = build(
        reports,
        gemm,
        json.loads(args.attention_sweep.read_text()),
        profiles,
    )
    report["input_sha256"] = {
        "gemma_prefill": _sha(args.gemma_prefill),
        "gemma_decode": _sha(args.gemma_decode),
        "pi05": _sha(args.pi05),
        "gemm_sweep": _sha(args.gemm_sweep),
        "attention_sweep": _sha(args.attention_sweep),
    }
    args.out.mkdir(parents=True)
    (args.out / "ledger.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    operand_count = write_operands(report, args.out / "operands.csv")
    (args.out / "layers.md").write_text(render(report, operand_count))
    print(f"wrote {len(report['operations'])} operations, {operand_count} operands, {len(report['layers'])} layer rows")


if __name__ == "__main__":
    main()
