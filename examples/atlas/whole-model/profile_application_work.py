#!/usr/bin/env python3
"""Bind source work to native application regions without inventing runtime metrics.

This reads compiler JSON and machine instructions, not disassembled text or a
hand-maintained shape list. Dense source MACs are a static census; execution,
mask pruning, numerical quality and target cycles still need runtime receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

CONTRACTIONS = {"atlas.qlinear", "atlas.qk_matmul", "atlas.pv_matmul"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _shape(node: dict[str, Any]) -> tuple[int, ...]:
    shape = node["type"]["shape"]
    _require(
        isinstance(shape, list) and all(type(n) is int and n >= 0 for n in shape),
        f"{node['id']}: static nonnegative shape required",
    )
    return tuple(shape)


def _broadcast(lhs: tuple[int, ...], rhs: tuple[int, ...]) -> tuple[int, ...]:
    result = []
    for index in range(max(len(lhs), len(rhs))):
        a = lhs[-1 - index] if index < len(lhs) else 1
        b = rhs[-1 - index] if index < len(rhs) else 1
        _require(a == b or a == 1 or b == 1, "incompatible contraction batch shapes")
        result.append(b if a == 1 else a)
    return tuple(reversed(result))


def contraction_work(node: dict[str, Any], nodes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Count a typed contraction, checking operand/output dimensions and batch broadcast."""
    _require(node["op"] in CONTRACTIONS, "unsupported contraction semantics")
    _require(len(node["inputs"]) == 4, "typed contraction must have codes/exponents for both operands")
    lhs = _shape(nodes[node["inputs"][0]])
    rhs = _shape(nodes[node["inputs"][2]])
    output = _shape(node)
    _require(len(lhs) >= 2 and len(rhs) >= 2, "matrix operands require rank >= 2")
    transposed = node.get("attrs", {}).get("rhs_transposed")
    _require(transposed in (True, False, "true", "false"), "explicit RHS orientation required")
    k, n = (rhs[-1], rhs[-2]) if transposed in (True, "true") else rhs[-2:]
    _require(lhs[-1] == k, "contraction K dimensions disagree")
    batch = _broadcast(lhs[:-2], rhs[:-2])
    m = lhs[-2]
    _require(output == (*batch, m, n), "contraction output shape disagrees with operands")
    return {
        "node_id": node["id"],
        "operation": node["op"],
        "source_fqn": node.get("attrs", {}).get("prov.fqn"),
        "lhs_shape": list(lhs),
        "rhs_shape": list(rhs),
        "output_shape": list(output),
        "batch_shape": list(batch),
        "m": m,
        "n": n,
        "k": k,
        "dense_source_macs": math.prod(batch) * m * n * k,
    }


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parameter_footprint(parameters: dict[str, Any], active: set[str]) -> dict[str, int] | None:
    """Distinguish the actual published payload from live port spans, including aliases."""
    if not parameters:
        return None
    payload = parameters["payload_bytes"]
    _require(type(payload) is int and payload >= 0, "invalid parameter payload size")
    ports = parameters["ports"]
    spans = []
    logical_bytes = 0
    live_ports = 0
    for port in ports:
        offset, size = port["offset"], port["nbytes"]
        _require(type(offset) is int and type(size) is int and min(offset, size) >= 0, "invalid parameter span")
        _require(offset + size <= payload, "parameter span exceeds payload")
        if port["node_id"] in active:
            live_ports += 1
            logical_bytes += size
            spans.append((offset, offset + size))
    covered = 0
    end = 0
    for start, stop in sorted(spans):
        covered += max(0, stop - max(start, end))
        end = max(end, stop)
    return {
        "published_payload_bytes": payload,
        "published_ports": len(ports),
        "reachable_ports": live_ports,
        "reachable_logical_port_bytes": logical_bytes,
        "reachable_unique_payload_bytes": covered,
        "payload_bytes_not_reached_by_source_outputs": payload - covered,
    }


def audit(application: Path, *, stage: str, invocation: int) -> dict[str, Any]:
    _require(stage in ("prefix_encode", "flow_denoise", "action_decode"), "unknown source stage")
    _require(type(invocation) is int and invocation >= 0, "invalid invocation")
    _require(invocation < (10 if stage == "flow_denoise" else 1), "invocation outside pinned stage schedule")
    raw = {
        name: (application / name).read_bytes()
        for name in ("manifest.json", "selected-plan.json", "source-request.json")
    }
    manifest, plan, request = (json.loads(raw[name]) for name in raw)
    for name in ("selected-plan.json", "source-request.json"):
        _require(manifest.get("stage_artifacts", {}).get(name) == _sha(raw[name]), f"{name}: application hash mismatch")
    records = request["nodes"]
    nodes = {node["id"]: node for node in records}
    _require(len(nodes) == len(records), "duplicate source node IDs")
    active: set[str] = set()
    pending = list(request["outputs"])
    while pending:
        node_id = pending.pop()
        _require(node_id in nodes, f"missing source node {node_id}")
        if node_id not in active:
            active.add(node_id)
            pending.extend(nodes[node_id]["inputs"])

    owners: dict[str, list[dict[str, Any]]] = {}
    for region in plan["selected"]:
        for output in region["outputs"]:
            owners.setdefault(output["buffer"], []).append(region)
    compiled = {region["id"]: region for region in manifest["regions"]}
    machine_cache: dict[str, dict[str, Any]] = {}

    def machine_evidence(region_id: str) -> dict[str, Any]:
        if region_id not in machine_cache:
            region = compiled.get(region_id)
            selected = next(item for item in plan["selected"] if item["id"] == region_id)
            if region:
                _require(
                    set(region["outputs"]) == {item["buffer"] for item in selected["outputs"]},
                    "selected/compiled region output binding mismatch",
                )
            evidence = []
            units: set[int] = set()
            if region:
                for relative in region.get("native_programs", []):
                    directory = (application / relative).resolve()
                    _require(directory.is_relative_to(application.resolve()), "native program escapes application")
                    binary = (directory / "program.bin").read_bytes()
                    native = json.loads((directory / "manifest.json").read_bytes())
                    _require(_sha(binary) == native["binary_sha256"], "native binary hash mismatch")
                    machine_path = directory / "physical-program.json"
                    if machine_path.exists():
                        payload = machine_path.read_bytes()
                        _require(
                            native.get("stage_artifacts", {}).get("physical-program.json") == _sha(payload),
                            "physical program hash mismatch",
                        )
                        machine = json.loads(payload)
                        for instruction in machine["instructions"]:
                            if instruction["operation"] == "atlas.mxu_matmul":
                                unit = instruction["fields"]["unit"]
                                _require(type(unit) is int and unit in (0, 1), "invalid machine MXU unit")
                                units.add(unit)
                        evidence.append(
                            {"path": relative, "binary_sha256": _sha(binary), "machine_sha256": _sha(payload)}
                        )
            machine_cache[region_id] = {
                "machine_units": sorted(units),
                "unit_assignment": f"mxu{next(iter(units))}" if len(units) == 1 else None,
                "program_evidence": evidence,
            }
        return machine_cache[region_id]

    contractions = []
    unknown_contractions = []
    operation_shapes: Counter[tuple[str, str, tuple[int, ...]]] = Counter()
    for node in records:
        if node["id"] not in active:
            continue
        shape = _shape(node)
        if node["op"] not in ("input", "constant"):
            operation_shapes[node["op"], node["type"]["dtype"], shape] += 1
        if node["op"] not in CONTRACTIONS:
            if "matmul" in node["op"] or "contraction" in node["op"]:
                unknown_contractions.append(node["id"])
            continue
        work = contraction_work(node, nodes)
        selected = owners.get(node["id"], [])
        _require(len(selected) <= 1, "source contraction selected by multiple regions")
        region = selected[0] if selected else None
        work.update(
            {"region_id": region["id"] if region else None, "placement": region["placement"] if region else None}
        )
        work.update(
            machine_evidence(region["id"])
            if region and region["placement"] == "accelerator"
            else {"unit_assignment": None}
        )
        contractions.append(work)
    assigned: Counter[str] = Counter()
    for work in contractions:
        assigned[work["unit_assignment"] or "unassigned"] += work["dense_source_macs"]
    return {
        "schema": "atlas.application.static_work.v1",
        "stage_id": stage,
        "invocation": invocation,
        "scope": "one_source_stage_static_census",
        "execution_qualified": False,
        "target_cycles": None,
        "mac_utilization": None,
        "source_request_digest": manifest["request_digest"],
        "artifact_sha256": {name: _sha(data) for name, data in raw.items()},
        "source_nodes": len(records),
        "reachable_source_nodes": len(active),
        "parameters": parameter_footprint(
            manifest.get("application_interface", {}).get("model_parameters", {}), active
        ),
        "selected_region_placement": dict(Counter(region["placement"] for region in plan["selected"])),
        "contraction_count": len(contractions),
        "dense_source_macs": sum(work["dense_source_macs"] for work in contractions),
        "dense_source_macs_by_machine_unit": dict(assigned),
        "unrecognized_contractions": unknown_contractions,
        "contractions": contractions,
        "source_operation_shapes": [
            {
                "operation": op,
                "dtype": dtype,
                "shape": list(shape),
                "sites": count,
                "logical_result_elements": math.prod(shape) * count,
            }
            for (op, dtype, shape), count in sorted(operation_shapes.items())
        ],
        "counting_scope": "dense source contractions before any proven mask/dead-output pruning; machine unit attribution only when region uses one MXU; operation census is not a VPU lane-work count",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--application", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=("prefix_encode", "flow_denoise", "action_decode"))
    parser.add_argument("--invocation", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.application, stage=args.stage, invocation=args.invocation)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
