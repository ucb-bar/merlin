#!/usr/bin/env python3
"""Validate Atlas phase receipts and summarize full-workload coverage.

This intentionally refuses to infer a full SmolVLA latency from a measured
subset. A stage is complete only when every declared invocation and phase has
an output-validated receipt for the same backend and memory scenario.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

WORKLOAD_SCHEMA = "atlas.smolvla.workload.v1"
RECEIPT_SCHEMA = "atlas.smolvla.measurement.v1"
SUMMARY_SCHEMA = "atlas.smolvla.coverage.v1"
MEMORY_SCENARIOS = {
    "board_no_dram",
    "firesim_ddr3",
    "npu_model_no_dram",
    "npu_model_ddr3",
}
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
TRANSFER_KINDS = (
    "initial_state",
    "unclassified_input",
    "activation_in",
    "weights_in",
    "imem_in",
    "output_out",
    "control",
    "restore",
)
INFERENCE_TRANSFER_KINDS = tuple(
    kind for kind in TRANSFER_KINDS if kind not in ("initial_state", "unclassified_input", "restore")
)
WORK_UNITS = {
    "mxu0": ("useful_macs", "peak_macs_per_cycle"),
    "mxu1": ("useful_macs", "peak_macs_per_cycle"),
    "vpu": ("valid_lane_ops", "peak_lane_ops_per_cycle"),
}


def _memory_class(scenario: str) -> str:
    return "no_dram" if scenario.endswith("_no_dram") else "ddr3"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _nonnegative_int(value: Any, name: str) -> int:
    _require(type(value) is int and value >= 0, f"{name} must be a nonnegative integer")
    return value


def _sha(value: Any, name: str) -> str:
    _require(isinstance(value, str) and SHA256.fullmatch(value) is not None, f"{name} must be lowercase SHA-256")
    return value


def validate_workload(workload: dict[str, Any]) -> dict[str, Any]:
    _require(workload.get("schema") == WORKLOAD_SCHEMA, "unknown workload schema")
    _require(isinstance(workload.get("model_revision"), str) and workload["model_revision"], "model_revision required")
    _require(
        isinstance(workload.get("quantization_id"), str) and workload["quantization_id"], "quantization_id required"
    )
    scope = workload.get("workload_scope", "diagnostic")
    _require(scope in ("diagnostic", "action_chunk"), "workload_scope must be diagnostic or action_chunk")
    if scope == "action_chunk":
        _sha(workload.get("source_contract_sha256"), "source_contract_sha256")
    stages = workload.get("stages")
    _require(isinstance(stages, list) and stages, "stages must be nonempty")
    seen: set[str] = set()
    for stage in stages:
        _require(isinstance(stage, dict), "stage must be an object")
        stage_id = stage.get("id")
        _require(
            isinstance(stage_id, str) and stage_id and stage_id not in seen, "stage id must be unique and nonempty"
        )
        seen.add(stage_id)
        _require(
            type(stage.get("invocations")) is int and stage["invocations"] > 0,
            f"{stage_id}: invocations must be positive",
        )
        phases = stage.get("phases")
        _require(
            isinstance(phases, list) and phases and all(isinstance(p, str) and p for p in phases),
            f"{stage_id}: phases required",
        )
        _require(len(set(phases)) == len(phases), f"{stage_id}: duplicate phase")
    if scope == "action_chunk":
        _require(
            [(stage["id"], stage["invocations"]) for stage in stages]
            == [("prefix_encode", 1), ("flow_denoise", 10), ("action_decode", 1)],
            "action_chunk must cover the pinned prefix, ten flow steps, and action decode",
        )
    return workload


def _validate_transfers(receipt: dict[str, Any]) -> dict[str, dict[str, int | float]]:
    transfers = receipt.get("transfers", {})
    _require(isinstance(transfers, dict), "transfers must be an object")
    _require(not (set(transfers) - set(TRANSFER_KINDS)), "unknown transfer category")
    if receipt["backend"] == "board" and receipt["inference_transfer_qualified"]:
        _require(
            set(INFERENCE_TRANSFER_KINDS) <= set(transfers),
            "qualified board inference requires all logical transfer categories",
        )
    normalized: dict[str, dict[str, int | float]] = {}
    for kind in TRANSFER_KINDS:
        item = transfers.get(kind, {"bytes": 0, "seconds": 0.0})
        _require(isinstance(item, dict), f"{kind} must be an object")
        byte_count = _nonnegative_int(item.get("bytes"), f"{kind}.bytes")
        seconds = item.get("seconds")
        _require(type(seconds) in (float, int) and seconds >= 0, f"{kind}.seconds must be nonnegative")
        normalized[kind] = {"bytes": byte_count, "seconds": float(seconds)}
    if receipt["backend"] == "board" and receipt["inference_transfer_qualified"]:
        _require(
            normalized["unclassified_input"]["bytes"] == 0,
            "qualified board inference cannot contain unclassified input",
        )
        for kind in INFERENCE_TRANSFER_KINDS:
            _require(
                normalized[kind]["bytes"] == 0 or normalized[kind]["seconds"] > 0,
                f"qualified board {kind} bytes need measured wall time",
            )
    return normalized


def _validate_histogram(receipt: dict[str, Any]) -> dict[str, Any] | None:
    occupancy = receipt.get("occupancy")
    if occupancy is None:
        return None
    _require(isinstance(occupancy, dict), "occupancy must be an object")
    bins = occupancy.get("bins")
    _require(isinstance(bins, list) and len(bins) == 8, "occupancy.bins must have eight entries")
    bins = [_nonnegative_int(value, f"occupancy.bins[{index}]") for index, value in enumerate(bins)]
    _require(sum(bins) == receipt["target_cycles"], "occupancy bins must sum to target_cycles")
    derived = {
        "mxu0_compute_busy_cycles": sum(value for index, value in enumerate(bins) if index & 1),
        "mxu1_compute_busy_cycles": sum(value for index, value in enumerate(bins) if index & 2),
        "vpu_busy_cycles": sum(value for index, value in enumerate(bins) if index & 4),
        "mxu0_mxu1_overlap_cycles": bins[3] + bins[7],
        "mxu0_vpu_overlap_cycles": bins[5] + bins[7],
        "mxu1_vpu_overlap_cycles": bins[6] + bins[7],
        "triple_overlap_cycles": bins[7],
        "all_idle_cycles": bins[0],
    }
    for key, expected in derived.items():
        if key in occupancy:
            _require(occupancy[key] == expected, f"occupancy.{key} disagrees with bins")
    return {"bins": bins, **derived}


def _validate_work(receipt: dict[str, Any]) -> dict[str, Any]:
    work = receipt.get("work", {})
    _require(isinstance(work, dict), "work must be an object")
    _require(not (set(work) - set(WORK_UNITS)), "unknown work unit")
    normalized: dict[str, Any] = {}
    for unit, (count_key, peak_key) in WORK_UNITS.items():
        item = work.get(unit)
        if item is None:
            normalized[unit] = {
                count_key: None,
                peak_key: None,
                "peak_basis": None,
                "peak_evidence_sha256": None,
                "productive_utilization": None,
            }
            continue
        _require(isinstance(item, dict), f"work.{unit} must be an object")
        _require(
            not (set(item) - {count_key, peak_key, "peak_basis", "peak_evidence_sha256"}),
            f"unknown work.{unit} field",
        )
        count = _nonnegative_int(item.get(count_key), f"work.{unit}.{count_key}")
        peak = item.get(peak_key)
        basis = item.get("peak_basis")
        if item.get("peak_evidence_sha256") is not None:
            _sha(item["peak_evidence_sha256"], f"work.{unit}.peak_evidence_sha256")
        if peak is not None:
            _require(type(peak) is int and peak > 0, f"work.{unit}.{peak_key} must be positive")
            _require(
                basis in ("structural_nominal", "measured_calibrated"),
                f"work.{unit}.peak_basis required for declared peak",
            )
            if basis == "measured_calibrated":
                _sha(item.get("peak_evidence_sha256"), f"work.{unit}.peak_evidence_sha256")
            _require(count <= peak * receipt["target_cycles"], f"work.{unit} exceeds declared peak")
        else:
            _require(
                basis is None and item.get("peak_evidence_sha256") is None, f"work.{unit} peak metadata needs a peak"
            )
        normalized[unit] = {
            count_key: count,
            peak_key: peak,
            "peak_basis": basis,
            "peak_evidence_sha256": item.get("peak_evidence_sha256"),
            "productive_utilization": count / (peak * receipt["target_cycles"]) if peak else None,
        }
    return normalized


def _validate_vpu_classes(receipt: dict[str, Any]) -> dict[str, Any]:
    classes = receipt.get("vpu_operation_classes", {})
    _require(isinstance(classes, dict), "vpu_operation_classes must be an object")
    normalized = {}
    for name, item in classes.items():
        _require(isinstance(name, str) and name and isinstance(item, dict), "invalid VPU operation class")
        allowed = {
            "useful_operations",
            "issued_operations",
            "counting_basis",
            "peak_operations_per_cycle",
            "peak_basis",
            "peak_evidence_sha256",
        }
        _require(not (set(item) - allowed), f"unknown {name} VPU class field")
        count = _nonnegative_int(item.get("useful_operations"), f"{name}.useful_operations")
        basis = item.get("counting_basis")
        _require(isinstance(basis, str) and basis, f"{name}.counting_basis required")
        issued = item.get("issued_operations")
        if issued is not None:
            _nonnegative_int(issued, f"{name}.issued_operations")
            _require(count <= issued, f"{name}: useful work exceeds issued work")
        peak = item.get("peak_operations_per_cycle")
        peak_basis = item.get("peak_basis")
        evidence = item.get("peak_evidence_sha256")
        if evidence is not None:
            _sha(evidence, f"{name}.peak_evidence_sha256")
        if peak is not None:
            _require(type(peak) in (int, float) and math.isfinite(peak) and peak > 0, f"{name}: invalid peak")
            _require(peak_basis in ("structural_nominal", "measured_calibrated"), f"{name}.peak_basis required")
            if peak_basis == "measured_calibrated":
                _sha(evidence, f"{name}.peak_evidence_sha256")
            _require(count <= peak * receipt["target_cycles"], f"{name}: work exceeds declared peak")
        else:
            _require(peak_basis is None and evidence is None, f"{name}: peak metadata needs a peak")
        normalized[name] = {
            "useful_operations": count,
            "issued_operations": issued,
            "counting_basis": basis,
            "peak_operations_per_cycle": peak,
            "peak_basis": peak_basis,
            "peak_evidence_sha256": evidence,
        }
    return normalized


def _summarize_vpu_classes(receipts: list[dict[str, Any]], total_cycles: int) -> dict[str, Any]:
    result = {}
    for name in sorted({name for receipt in receipts for name in receipt["vpu_operation_classes"]}):
        items = [
            receipt["vpu_operation_classes"][name] for receipt in receipts if name in receipt["vpu_operation_classes"]
        ]
        bases = {item["counting_basis"] for item in items}
        _require(len(bases) == 1, f"{name}: incompatible VPU counting bases")
        observed = sum(item["useful_operations"] for item in items)
        complete = len(items) == len(receipts)
        peaks = {
            (item["peak_operations_per_cycle"], item["peak_basis"], item["peak_evidence_sha256"]) for item in items
        }
        peak, peak_basis, evidence = next(iter(peaks)) if len(peaks) == 1 else (None, None, None)
        issued = [item["issued_operations"] for item in items]
        result[name] = {
            "counting_basis": next(iter(bases)),
            "counted_phase_invocations": len(items),
            "missing_work_phase_invocations": len(receipts) - len(items),
            "observed_useful_operations": observed,
            "useful_operations": observed if complete else None,
            "issued_operations": sum(issued) if complete and all(value is not None for value in issued) else None,
            "peak_operations_per_cycle": peak,
            "peak_basis": peak_basis,
            "peak_evidence_sha256": evidence,
            "operations_per_target_cycle": observed / total_cycles if complete else None,
            "utilization": observed / (peak * total_cycles) if complete and peak else None,
        }
    return result


def _validate_system_window(receipt: dict[str, Any]) -> dict[str, Any] | None:
    window = receipt.get("system_window")
    if window is None:
        return None
    _require(isinstance(window, dict), "system_window must be an object")
    for name in ("boundary", "clock_id", "session_id"):
        _require(isinstance(window.get(name), str) and window[name], f"system_window.{name} required")
    for name in ("start_cycle", "end_cycle"):
        _nonnegative_int(window.get(name), f"system_window.{name}")
    _require(window["end_cycle"] > window["start_cycle"], "system window must have positive elapsed cycles")
    for name in ("clock_hz", "atlas_clock_hz"):
        value = window.get(name)
        _require(
            (name == "atlas_clock_hz" and value is None)
            or (type(value) in (int, float) and math.isfinite(value) and value > 0),
            f"system_window.{name} must be a positive frequency",
        )
    expected_basis = {"firesim": "simulated_target", "board": "measured_silicon", "npu_model": "modeled_target"}
    _require(window.get("clock_basis") == expected_basis[receipt["backend"]], "system window clock basis mismatch")
    for name in (
        "inference_qualified",
        "includes_required_transfers",
        "includes_required_host_execution",
        "includes_validation",
    ):
        _require(type(window.get(name)) is bool, f"system_window.{name} must be boolean")
    if window["inference_qualified"]:
        _require(
            window["includes_required_transfers"]
            and window["includes_required_host_execution"]
            and not window["includes_validation"],
            "inference system window must include runtime costs and exclude validation",
        )
        if window.get("atlas_clock_hz"):
            _require(
                receipt["target_cycles"] / window["atlas_clock_hz"]
                <= (window["end_cycle"] - window["start_cycle"]) / window["clock_hz"],
                "qualified system window cannot be shorter than its Atlas interval",
            )
    atlas_clock_key = {
        "board": "measured_atlas_hz",
        "firesim": "simulated_target_clock_hz",
        "npu_model": "modeled_target_clock_hz",
    }[receipt["backend"]]
    if window.get("atlas_clock_hz") is not None and receipt.get(atlas_clock_key) is not None:
        _require(window["atlas_clock_hz"] == receipt[atlas_clock_key], "system/receipt Atlas frequencies disagree")
    _sha(window.get("evidence_sha256"), "system_window.evidence_sha256")
    return dict(window)


def _summarize_system_timing(
    receipts: list[dict[str, Any]], *, complete: bool, scope: str, work: dict[str, Any], vpu: dict[str, Any]
) -> dict[str, Any]:
    windows = [receipt["system_window"] for receipt in receipts if receipt["system_window"] is not None]
    result: dict[str, Any] = {
        "measured_phase_invocations": len(windows),
        "missing_phase_invocations": len(receipts) - len(windows),
        "inference_qualified": False,
        "complete_workload_seconds": None,
        "full_chunk_seconds": None,
        "macs_per_second": {"mxu0": None, "mxu1": None},
        "mac_utilization": {"mxu0": None, "mxu1": None, "both": None},
        "vpu_operation_classes": {},
    }
    if not windows or len(windows) != len(receipts):
        return result
    identity = {
        tuple(
            window.get(key)
            for key in ("boundary", "session_id", "clock_id", "clock_hz", "clock_basis", "atlas_clock_hz")
        )
        for window in windows
    }
    if len(identity) != 1:
        result["reason"] = "different system sessions, boundaries or clocks cannot form one interval"
        return result
    _require(
        all(a["end_cycle"] <= b["start_cycle"] for a, b in zip(windows, windows[1:])),
        "system windows overlap or disagree with source execution order",
    )
    elapsed = windows[-1]["end_cycle"] - windows[0]["start_cycle"]
    seconds = elapsed / windows[0]["clock_hz"]
    qualified = complete and all(window["inference_qualified"] for window in windows)
    result.update(
        {
            "boundary": windows[0]["boundary"],
            "session_id": windows[0]["session_id"],
            "clock_id": windows[0]["clock_id"],
            "clock_hz": windows[0]["clock_hz"],
            "clock_basis": windows[0]["clock_basis"],
            "atlas_clock_hz": windows[0].get("atlas_clock_hz"),
            "observed_span_cycles": elapsed,
            "observed_span_seconds": seconds,
            "interphase_gap_cycles": elapsed - sum(window["end_cycle"] - window["start_cycle"] for window in windows),
            "inference_qualified": qualified,
            "complete_workload_seconds": seconds if qualified else None,
            "full_chunk_seconds": seconds if qualified and scope == "action_chunk" else None,
        }
    )
    if not qualified:
        return result
    atlas_hz = windows[0].get("atlas_clock_hz")
    for unit in ("mxu0", "mxu1"):
        item = work[unit]
        count, peak = item["useful_macs"], item["peak_macs_per_cycle"]
        if count is not None:
            result["macs_per_second"][unit] = count / seconds
            if atlas_hz and peak:
                result["mac_utilization"][unit] = count / (peak * atlas_hz * seconds)
    if atlas_hz and all(result["mac_utilization"][unit] is not None for unit in ("mxu0", "mxu1")):
        if work["mxu0"]["peak_basis"] == work["mxu1"]["peak_basis"]:
            result["mac_utilization"]["both"] = sum(work[unit]["useful_macs"] for unit in ("mxu0", "mxu1")) / (
                sum(work[unit]["peak_macs_per_cycle"] for unit in ("mxu0", "mxu1")) * atlas_hz * seconds
            )
    for name, item in vpu.items():
        count, peak = item["useful_operations"], item["peak_operations_per_cycle"]
        result["vpu_operation_classes"][name] = {
            "counting_basis": item["counting_basis"],
            "operations_per_second": count / seconds if count is not None else None,
            "utilization": count / (peak * atlas_hz * seconds) if count is not None and peak and atlas_hz else None,
            "peak_basis": item["peak_basis"],
        }
    return result


def validate_receipt(receipt: dict[str, Any], workload: dict[str, Any]) -> dict[str, Any]:
    _require(receipt.get("schema") == RECEIPT_SCHEMA, "unknown receipt schema")
    _require(receipt.get("model_revision") == workload["model_revision"], "model revision mismatch")
    _require(receipt.get("quantization_id") == workload["quantization_id"], "quantization mismatch")
    stages = {stage["id"]: stage for stage in workload["stages"]}
    stage_id = receipt.get("stage_id")
    _require(stage_id in stages, f"unknown stage: {stage_id}")
    stage = stages[stage_id]
    invocation = _nonnegative_int(receipt.get("invocation"), "invocation")
    _require(invocation < stage["invocations"], "invocation out of range")
    _require(receipt.get("phase_id") in stage["phases"], "unknown phase")
    _require(receipt.get("backend") in ("board", "firesim", "npu_model"), "unknown backend")
    _require(receipt.get("memory_scenario") in MEMORY_SCENARIOS, "unknown memory scenario")
    _require(receipt["memory_scenario"].startswith(receipt["backend"]), "backend and memory scenario disagree")
    _require(
        isinstance(receipt.get("configuration_id"), str) and receipt["configuration_id"], "configuration_id required"
    )
    _require(isinstance(receipt.get("memory_path_id"), str) and receipt["memory_path_id"], "memory_path_id required")
    _require(isinstance(receipt.get("window_id"), str) and receipt["window_id"], "window_id required")
    _require(receipt.get("output_validated") is True, "output must pass independent validation")
    for key in ("program_sha256", "input_sha256", "output_sha256"):
        _sha(receipt.get(key), key)
    for key in ("target_cycles", "instret", "vmem_high_water_bytes", "imem_bytes", "dram_bytes", "dma_bytes"):
        _nonnegative_int(receipt.get(key), key)
    _require(receipt["target_cycles"] > 0, "target_cycles must be positive")
    if _memory_class(receipt["memory_scenario"]) == "no_dram":
        _require(receipt["vmem_high_water_bytes"] <= 1 << 20, "no-DRAM VMEM admission exceeded")
        _require(receipt["imem_bytes"] <= 1 << 16, "no-DRAM IMEM admission exceeded")
        _require(receipt["dram_bytes"] == receipt["dma_bytes"] == 0, "no-DRAM receipt used DRAM or DMA")
    if receipt["memory_scenario"] == "firesim_ddr3":
        proof = receipt.get("memory_path_proof")
        _require(isinstance(proof, dict), "FireSim DDR3 memory_path_proof required")
        _require(proof.get("model") == "FASED_DDR3", "FireSim DDR3 model must be FASED")
        _require(proof.get("fased_bridge_present") is True, "FireSim DDR3 bridge must be present")
        _require(proof.get("traffic_reaches_bridge") is True, "FireSim DDR3 traffic path must be proven")
        _sha(proof.get("evidence_sha256"), "memory_path_proof.evidence_sha256")
    if receipt["backend"] == "board":
        _require(receipt.get("occupancy") is None, "board has no physical per-unit occupancy counters")
        _require(type(receipt.get("inference_transfer_qualified")) is bool, "board transfer qualification required")
    receipt["transfers"] = _validate_transfers(receipt)
    receipt["occupancy"] = _validate_histogram(receipt)
    receipt["work"] = _validate_work(receipt)
    receipt["vpu_operation_classes"] = _validate_vpu_classes(receipt)
    receipt["system_window"] = _validate_system_window(receipt)
    return receipt


def summarize(workload: dict[str, Any], receipts: list[dict[str, Any]]) -> dict[str, Any]:
    validate_workload(workload)
    groups: dict[tuple[str, str, str, str, str], dict[tuple[str, int, str], dict[str, Any]]] = defaultdict(dict)
    for original in receipts:
        receipt = validate_receipt(dict(original), workload)
        group = (
            receipt["backend"],
            receipt["memory_scenario"],
            receipt["configuration_id"],
            receipt["memory_path_id"],
            receipt["window_id"],
        )
        slot = (receipt["stage_id"], receipt["invocation"], receipt["phase_id"])
        _require(slot not in groups[group], f"duplicate receipt for {group} {slot}")
        groups[group][slot] = receipt

    expected = [
        (stage["id"], invocation, phase)
        for stage in workload["stages"]
        for invocation in range(stage["invocations"])
        for phase in stage["phases"]
    ]
    result: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "model_revision": workload["model_revision"],
        "quantization_id": workload["quantization_id"],
        "source_contract_sha256": workload.get("source_contract_sha256"),
        "source_paper_ready": workload.get("source_paper_ready") is True,
        "source_input_kind": workload.get("source_input_kind", "unknown"),
        "workload_scope": workload.get("workload_scope", "diagnostic"),
        "expected_phase_invocations": len(expected),
        "scenarios": {},
    }
    for (backend, memory_scenario, configuration_id, memory_path_id, window_id), slots in sorted(groups.items()):
        missing = [dict(stage_id=s, invocation=i, phase_id=p) for s, i, p in expected if (s, i, p) not in slots]
        transfer_totals = {
            kind: {
                "bytes": sum(receipt["transfers"][kind]["bytes"] for receipt in slots.values()),
                "seconds": sum(receipt["transfers"][kind]["seconds"] for receipt in slots.values()),
            }
            for kind in TRANSFER_KINDS
        }
        total_cycles = sum(receipt["target_cycles"] for receipt in slots.values())
        scenario: dict[str, Any] = {
            "backend": backend,
            "memory_scenario": memory_scenario,
            "configuration_id": configuration_id,
            "memory_path_id": memory_path_id,
            "window_id": window_id,
            "measured_phase_invocations": len(slots),
            "missing": missing,
            "observed_subset_target_cycles": total_cycles,
            "observed_subset_instret": sum(receipt["instret"] for receipt in slots.values()),
            "transfers": transfer_totals,
            "complete_workload_target_cycles": total_cycles if not missing else None,
            "full_chunk_target_cycles": (
                total_cycles if not missing and result["workload_scope"] == "action_chunk" else None
            ),
        }
        if all(receipt["occupancy"] is not None for receipt in slots.values()):
            bins = [sum(receipt["occupancy"]["bins"][index] for receipt in slots.values()) for index in range(8)]
            scenario["occupancy_bins"] = bins
            scenario["engine_duty"] = {
                "mxu0": sum(value for index, value in enumerate(bins) if index & 1) / total_cycles,
                "mxu1": sum(value for index, value in enumerate(bins) if index & 2) / total_cycles,
                "vpu": sum(value for index, value in enumerate(bins) if index & 4) / total_cycles,
                "mxu0_mxu1_overlap": (bins[3] + bins[7]) / total_cycles,
                "mxu0_vpu_overlap": (bins[5] + bins[7]) / total_cycles,
                "mxu1_vpu_overlap": (bins[6] + bins[7]) / total_cycles,
                "triple_overlap": bins[7] / total_cycles,
                "any_unit_busy": 1 - bins[0] / total_cycles,
            }
        else:
            scenario["occupancy_bins"] = None
            scenario["engine_duty"] = None
        scenario["productive_utilization"] = {}
        for unit, (count_key, peak_key) in WORK_UNITS.items():
            reported_counts = [receipt["work"][unit][count_key] for receipt in slots.values()]
            counts = sum(reported_counts) if all(count is not None for count in reported_counts) else None
            peaks = {receipt["work"][unit][peak_key] for receipt in slots.values()}
            bases = {receipt["work"][unit]["peak_basis"] for receipt in slots.values()}
            evidence = {receipt["work"][unit]["peak_evidence_sha256"] for receipt in slots.values()}
            peak = next(iter(peaks)) if len(peaks) == 1 and len(bases) == 1 and len(evidence) == 1 else None
            scenario["productive_utilization"][unit] = {
                count_key: counts,
                peak_key: peak,
                "peak_basis": next(iter(bases)) if peak else None,
                "peak_evidence_sha256": next(iter(evidence)) if peak else None,
                "fraction": counts / (peak * total_cycles) if peak and counts is not None else None,
            }
        scenario["vpu_operation_classes"] = _summarize_vpu_classes(list(slots.values()), total_cycles)
        mxu0, mxu1 = (scenario["productive_utilization"][unit] for unit in ("mxu0", "mxu1"))
        matching_basis = mxu0["peak_basis"] == mxu1["peak_basis"] and mxu0["peak_basis"] is not None
        counted = all(item["useful_macs"] is not None and item["peak_macs_per_cycle"] for item in (mxu0, mxu1))
        scenario["mac_utilization"] = {
            "mxu0": mxu0["fraction"],
            "mxu1": mxu1["fraction"],
            "both": (
                (mxu0["useful_macs"] + mxu1["useful_macs"])
                / ((mxu0["peak_macs_per_cycle"] + mxu1["peak_macs_per_cycle"]) * total_cycles)
            )
            if counted and matching_basis
            else None,
            "aggregate_peak_basis": mxu0["peak_basis"] if counted and matching_basis else None,
        }
        ordered_receipts = [slots[slot] for slot in expected if slot in slots]
        scenario["system_timing"] = _summarize_system_timing(
            ordered_receipts,
            complete=not missing,
            scope=result["workload_scope"],
            work=scenario["productive_utilization"],
            vpu=scenario["vpu_operation_classes"],
        )
        if backend == "board":
            scenario["observed_subset_debug_transfer_seconds"] = sum(
                transfer_totals[kind]["seconds"] for kind in TRANSFER_KINDS
            )
            kernel_seconds = sum(
                receipt["target_cycles"] / receipt["measured_atlas_hz"]
                for receipt in slots.values()
                if type(receipt.get("measured_atlas_hz")) in (int, float) and receipt["measured_atlas_hz"] > 0
            )
            scenario["observed_subset_kernel_seconds"] = (
                kernel_seconds
                if all(
                    type(receipt.get("measured_atlas_hz")) in (int, float) and receipt["measured_atlas_hz"] > 0
                    for receipt in slots.values()
                )
                else None
            )
            scenario["observed_subset_accounted_debug_seconds"] = (
                kernel_seconds + scenario["observed_subset_debug_transfer_seconds"]
                if scenario["observed_subset_kernel_seconds"] is not None
                else None
            )
            infer_transfer_seconds = sum(transfer_totals[kind]["seconds"] for kind in INFERENCE_TRANSFER_KINDS)
            qualified = all(receipt["inference_transfer_qualified"] for receipt in slots.values())
            scenario["inference_transfer_qualified"] = qualified
            scenario["observed_subset_inference_seconds"] = (
                kernel_seconds + infer_transfer_seconds
                if qualified and scenario["observed_subset_kernel_seconds"] is not None
                else None
            )
            scenario["full_chunk_inference_seconds"] = (
                scenario["observed_subset_inference_seconds"]
                if not missing and result["workload_scope"] == "action_chunk"
                else None
            )
        result["scenarios"][f"{backend}:{memory_scenario}:{configuration_id}:{memory_path_id}:{window_id}"] = scenario
    comparisons: list[dict[str, Any]] = []
    group_items = sorted(groups.items())
    for left_index, (left_key, left_slots) in enumerate(group_items):
        for right_key, right_slots in group_items[left_index + 1 :]:
            for slot in sorted(left_slots.keys() & right_slots.keys()):
                left = left_slots[slot]
                right = right_slots[slot]
                same_program = left["program_sha256"] == right["program_sha256"]
                same_input_output = all(left[key] == right[key] for key in ("input_sha256", "output_sha256"))
                same_artifact = same_program and same_input_output
                same_memory = _memory_class(left_key[1]) == _memory_class(right_key[1])
                same_memory_path = left["memory_path_id"] == right["memory_path_id"]
                same_window = left["window_id"] == right["window_id"]
                comparable = same_input_output and same_memory and same_memory_path and same_window
                comparisons.append(
                    {
                        "stage_id": slot[0],
                        "invocation": slot[1],
                        "phase_id": slot[2],
                        "left": ":".join(left_key),
                        "right": ":".join(right_key),
                        "same_program": same_program,
                        "same_input_output": same_input_output,
                        "same_binary_input_output": same_artifact,
                        "same_memory_scenario": same_memory,
                        "same_memory_path": same_memory_path,
                        "same_window": same_window,
                        "target_cycle_delta": right["target_cycles"] - left["target_cycles"] if comparable else None,
                        "right_vs_left_speedup": left["target_cycles"] / right["target_cycles"] if comparable else None,
                    }
                )
    result["comparisons"] = comparisons
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--receipt", type=Path, action="append", default=[])
    parser.add_argument("--receipts-file", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.receipt and not args.receipts_file:
        parser.error("at least one --receipt or --receipts-file is required")
    workload = json.loads(args.workload.read_text())
    receipts = [json.loads(path.read_text()) for path in args.receipt]
    for path in args.receipts_file:
        batch = json.loads(path.read_text())
        if not isinstance(batch, list) or not all(isinstance(item, dict) for item in batch):
            raise ValueError(f"{path}: expected an array of receipt objects")
        receipts.extend(batch)
    summary = summarize(workload, receipts)
    serialized = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.out is None:
        print(serialized, end="")
    else:
        args.out.write_text(serialized)


if __name__ == "__main__":
    main()
